# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Reverse of spatial tendon armature.

A tendon's armature a adds a * J_i * J_j to M where DOF j is DOF i or its ancestor
(smooth._tendon_armature) and J' * a * (Jdot' qvel) to qfrc_bias (smooth._tendon_bias). A fixed
tendon's J is constant and its Jdot zero; a spatial tendon's J and Jdot depend on the state.

The mass term enters the residual as lam' M qacc - y' M w (the integration correction of
implicit integrators) and adds to the tendon Jacobian residual. The bias term adds its J
residual and reverses smooth._tendon_dot: each site-site segment's points and velocities, and
each chain DOF's Jacobian-derivative term, are differentiated with generated adjoints, and their
cvel, cdof, cdof_dot, inertial-frame and COM cotangents go through equality_adjoint.frame_reverse.
"""

import numpy as np
import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import equality_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import model_cache
from mujoco.mjx.third_party.mujoco_warp._src import smooth
from mujoco.mjx.third_party.mujoco_warp._src import util_misc
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import JointType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import TendonType
from mujoco.mjx.third_party.mujoco_warp._src.types import TrnType
from mujoco.mjx.third_party.mujoco_warp._src.types import WrapType

wp.set_module_options({"enable_backward": True})


def spatial_armature(m: Model) -> bool:
  """Returns whether a spatial tendon has armature, directly or through an actuator."""
  if not m.ntendon:
    return False
  spatial = m.tendon_type.numpy() == TendonType.SPATIAL
  if np.any(m.tendon_armature.numpy()[:, spatial] != 0.0):
    return True
  tendon_actuators = m.actuator_trntype.numpy() == TrnType.TENDON
  if not tendon_actuators.any():
    return False
  on_spatial = spatial[m.actuator_trnid.numpy()[tendon_actuators, 0]]
  return bool(np.any(m.actuator_armature.numpy()[:, tendon_actuators][:, on_spatial] != 0.0))


@wp.func
def _segment_contract(
  # In:
  pos0: wp.vec3,
  quat0: wp.quat,
  local0: wp.vec3,
  pos1: wp.vec3,
  quat1: wp.quat,
  local1: wp.vec3,
  com0: wp.vec3,
  com1: wp.vec3,
  velocity0: wp.spatial_vector,
  velocity1: wp.spatial_vector,
  offset0_bar: wp.vec3,
  point_velocity0_bar: wp.vec3,
  offset1_bar: wp.vec3,
  point_velocity1_bar: wp.vec3,
  direction_bar: wp.vec3,
  direction_rate_bar: wp.vec3,
):
  """Contracts a segment's quantities in smooth._tendon_dot with their cotangents."""
  point0 = pos0 + math.rot_vec_quat(local0, quat0)
  point1 = pos1 + math.rot_vec_quat(local1, quat1)
  offset0 = point0 - com0
  offset1 = point1 - com1
  point_velocity0 = wp.spatial_bottom(velocity0) - wp.cross(offset0, wp.spatial_top(velocity0))
  point_velocity1 = wp.spatial_bottom(velocity1) - wp.cross(offset1, wp.spatial_top(velocity1))
  direction, norm = math.normalize_with_norm(point1 - point0)
  relative = point_velocity1 - point_velocity0
  rate = wp.vec3(0.0)
  if norm > MJ_MINVAL:
    rate = (relative - direction * wp.dot(direction, relative)) / norm
  return (
    wp.dot(offset0, offset0_bar)
    + wp.dot(point_velocity0, point_velocity0_bar)
    + wp.dot(offset1, offset1_bar)
    + wp.dot(point_velocity1, point_velocity1_bar)
    + wp.dot(direction, direction_bar)
    + wp.dot(rate, direction_rate_bar)
  )


@wp.func
def _dof_contract(
  # In:
  axis: wp.spatial_vector,
  axis_rate: wp.spatial_vector,
  velocity: wp.spatial_vector,
  rotational: bool,
  speed: float,
  offset: wp.vec3,
  point_velocity: wp.spatial_vector,
  direction: wp.vec3,
  direction_rate: wp.vec3,
  scale: float,
):
  """One DOF's Jdot' qvel term of smooth._accumulate_jac_dot_chain, with speed the DOF's qvel.

  point_velocity holds the point's linear velocity in its bottom half.
  """
  # axis and axis_rate are the DOF's cdof and cdof_dot; ball and free rotational DOFs use
  # their body's cvel instead: cdof_dot = cvel x cdof.
  rate = wp.where(rotational, math.motion_cross(velocity, axis), axis_rate)
  linear = wp.spatial_bottom(point_velocity)
  jacp_dot = wp.spatial_bottom(rate) + wp.cross(wp.spatial_top(rate), offset) + wp.cross(wp.spatial_top(axis), linear)
  jacp = wp.spatial_bottom(axis) + wp.cross(wp.spatial_top(axis), offset)
  return scale * (wp.dot(jacp_dot, direction) + wp.dot(jacp, direction_rate)) * speed


@wp.func
def _chain_reverse(
  # Model:
  body_parentid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  jnt_type: wp.array[int],
  jnt_dofadr: wp.array[int],
  dof_jntid: wp.array[int],
  ten_J_colind: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  cdof_in: wp.array2d[wp.spatial_vector],
  cvel_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  # In:
  offset: wp.vec3,
  point_velocity: wp.vec3,
  direction: wp.vec3,
  direction_rate: wp.vec3,
  bodyid: int,
  rowadr: int,
  rownnz: int,
  scale: float,
  dot_bar: float,
  worldid: int,
  # Out:
  res_qvel_out: wp.array2d[float],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_cdof_dot_out: wp.array2d[wp.spatial_vector],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
):
  """Reverses smooth._accumulate_jac_dot_chain.

  Returns the cotangents of (offset, point velocity) and of (direction, direction rate).
  """
  offset_bar, velocity_bar = wp.vec3(0.0), wp.vec3(0.0)
  direction_bar, rate_bar = wp.vec3(0.0), wp.vec3(0.0)
  linear = wp.spatial_vector(wp.vec3(0.0), point_velocity)
  ptr = rownnz - 1
  bid = bodyid
  while bid > 0:
    bdofadr = body_dofadr[bid]
    bdofnum = body_dofnum[bid]
    for k_rev in range(bdofnum):
      dof = bdofadr + bdofnum - 1 - k_rev
      sparseid = int(0)
      while ptr >= 0:
        sparseid = rowadr + ptr
        if ten_J_colind[sparseid] <= dof:
          break
        ptr -= 1
      if ptr >= 0 and ten_J_colind[sparseid] == dof:
        jntid = dof_jntid[dof]
        jnttype = jnt_type[jntid]
        rotational = jnttype == JointType.BALL or (jnttype == JointType.FREE and dof >= jnt_dofadr[jntid] + 3)
        grads = wp.grad(_dof_contract)(
          cdof_in[worldid, dof],
          cdof_dot_in[worldid, dof],
          cvel_in[worldid, bid],
          rotational,
          qvel_in[worldid, dof],
          offset,
          linear,
          direction,
          direction_rate,
          scale,
        )
        wp.atomic_add(adj_cdof_out, worldid, dof, dot_bar * grads[0])  # kernel_analyzer: ignore[atomic]
        if rotational:
          wp.atomic_add(adj_cvel_out, worldid, bid, dot_bar * grads[2])  # kernel_analyzer: ignore[atomic]
        else:
          wp.atomic_add(adj_cdof_dot_out, worldid, dof, dot_bar * grads[1])  # kernel_analyzer: ignore[atomic]
        wp.atomic_add(res_qvel_out, worldid, dof, dot_bar * grads[4])  # kernel_analyzer: ignore[atomic]
        offset_bar += dot_bar * grads[5]
        velocity_bar += dot_bar * wp.spatial_bottom(grads[6])
        direction_bar += dot_bar * grads[7]
        rate_bar += dot_bar * grads[8]
    bid = body_parentid[bid]
  return wp.spatial_vector(offset_bar, velocity_bar), wp.spatial_vector(direction_bar, rate_bar)


@wp.func
def tendon_dot_reverse(
  # Model:
  body_parentid: wp.array[int],
  body_rootid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  jnt_type: wp.array[int],
  jnt_dofadr: wp.array[int],
  dof_jntid: wp.array[int],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  tendon_adr: wp.array[int],
  tendon_num: wp.array[int],
  ten_J_rownnz: wp.array[int],
  ten_J_rowadr: wp.array[int],
  ten_J_colind: wp.array[int],
  wrap_type: wp.array[int],
  wrap_objid: wp.array[int],
  wrap_prm: wp.array2d[float],
  # Data in:
  qvel_in: wp.array2d[float],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  cvel_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  # In:
  worldid: int,
  tenid: int,
  dot_bar: float,
  # Out:
  res_qvel_out: wp.array2d[float],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_cdof_dot_out: wp.array2d[wp.spatial_vector],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
):
  """Reverses a spatial tendon's smooth._tendon_dot for the cotangent dot_bar of Jdot' qvel."""
  rowadr = ten_J_rowadr[tenid]
  rownnz = ten_J_rownnz[tenid]
  adr = tendon_adr[tenid]
  num = tendon_num[tenid]
  divisor = float(1.0)
  j = int(0)
  identity = wp.quat(1.0, 0.0, 0.0, 0.0)
  while j < num - 1:
    type0 = wrap_type[adr + j]
    type1 = wrap_type[adr + j + 1]
    if type0 == WrapType.PULLEY or type1 == WrapType.PULLEY:
      if type0 == WrapType.PULLEY:
        divisor = wrap_prm[worldid % wrap_prm.shape[0], adr + j]
      j += 1
      continue
    if type1 == WrapType.SPHERE or type1 == WrapType.CYLINDER or type1 == WrapType.SPOOL:
      break  # smooth._tendon_dot stops at geom wrapping
    id0, id1 = wrap_objid[adr + j], wrap_objid[adr + j + 1]
    body0, local0, _q0 = equality_adjoint._frame_local(
      body_ipos, body_iquat, site_bodyid, site_pos, site_quat, worldid, True, id0, wp.vec3(0.0), identity
    )
    body1, local1, _q1 = equality_adjoint._frame_local(
      body_ipos, body_iquat, site_bodyid, site_pos, site_quat, worldid, True, id1, wp.vec3(0.0), identity
    )
    if body0 != body1:
      root0, root1 = body_rootid[body0], body_rootid[body1]
      point0 = xipos_in[worldid, body0] + math.rot_vec_quat(local0, xiquat_in[worldid, body0])
      point1 = xipos_in[worldid, body1] + math.rot_vec_quat(local1, xiquat_in[worldid, body1])
      velocity0, velocity1 = cvel_in[worldid, body0], cvel_in[worldid, body1]
      offset0 = point0 - subtree_com_in[worldid, root0]
      offset1 = point1 - subtree_com_in[worldid, root1]
      point_velocity0 = wp.spatial_bottom(velocity0) - wp.cross(offset0, wp.spatial_top(velocity0))
      point_velocity1 = wp.spatial_bottom(velocity1) - wp.cross(offset1, wp.spatial_top(velocity1))
      direction, norm = math.normalize_with_norm(point1 - point0)
      relative = point_velocity1 - point_velocity0
      rate = wp.vec3(0.0)
      if norm > MJ_MINVAL:
        rate = (relative - direction * wp.dot(direction, relative)) / norm
      inv_divisor = math.safe_div(1.0, divisor)
      first0, second0 = _chain_reverse(
        body_parentid,
        body_dofnum,
        body_dofadr,
        jnt_type,
        jnt_dofadr,
        dof_jntid,
        ten_J_colind,
        qvel_in,
        cdof_in,
        cvel_in,
        cdof_dot_in,
        offset0,
        point_velocity0,
        direction,
        rate,
        body0,
        rowadr,
        rownnz,
        -inv_divisor,
        dot_bar,
        worldid,
        res_qvel_out,
        adj_cdof_out,
        adj_cdof_dot_out,
        adj_cvel_out,
      )
      first1, second1 = _chain_reverse(
        body_parentid,
        body_dofnum,
        body_dofadr,
        jnt_type,
        jnt_dofadr,
        dof_jntid,
        ten_J_colind,
        qvel_in,
        cdof_in,
        cvel_in,
        cdof_dot_in,
        offset1,
        point_velocity1,
        direction,
        rate,
        body1,
        rowadr,
        rownnz,
        inv_divisor,
        dot_bar,
        worldid,
        res_qvel_out,
        adj_cdof_out,
        adj_cdof_dot_out,
        adj_cvel_out,
      )
      shared = second0 + second1
      grads = wp.grad(_segment_contract)(
        xipos_in[worldid, body0],
        xiquat_in[worldid, body0],
        local0,
        xipos_in[worldid, body1],
        xiquat_in[worldid, body1],
        local1,
        subtree_com_in[worldid, root0],
        subtree_com_in[worldid, root1],
        velocity0,
        velocity1,
        wp.spatial_top(first0),
        wp.spatial_bottom(first0),
        wp.spatial_top(first1),
        wp.spatial_bottom(first1),
        wp.spatial_top(shared),
        wp.spatial_bottom(shared),
      )
      wp.atomic_add(adj_xipos_out, worldid, body0, grads[0])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_xiquat_out, worldid, body0, grads[1])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_xipos_out, worldid, body1, grads[3])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_xiquat_out, worldid, body1, grads[4])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_subtree_com_out, worldid, root0, grads[6])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_subtree_com_out, worldid, root1, grads[7])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_cvel_out, worldid, body0, grads[8])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_cvel_out, worldid, body1, grads[9])  # kernel_analyzer: ignore[atomic]
    j += 1


@wp.kernel(enable_backward=False)
def _spatial_armature_vjp(
  # Model:
  body_parentid: wp.array[int],
  body_rootid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  jnt_type: wp.array[int],
  jnt_dofadr: wp.array[int],
  dof_jntid: wp.array[int],
  dof_parentid: wp.array[int],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  tendon_type: wp.array[int],
  tendon_adr: wp.array[int],
  tendon_num: wp.array[int],
  tendon_actuatorid: wp.array[int],
  ten_J_rownnz: wp.array[int],
  ten_J_rowadr: wp.array[int],
  ten_J_colind: wp.array[int],
  tendon_armature: wp.array2d[float],
  wrap_type: wp.array[int],
  wrap_objid: wp.array[int],
  wrap_prm: wp.array2d[float],
  actuator_trntype: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  actuator_armature: wp.array2d[float],
  actuator_gear: wp.array2d[wp.spatial_vector],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  site_xpos_in: wp.array2d[wp.vec3],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  ten_J_in: wp.array2d[float],
  cvel_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  y: wp.array2d[float],
  w_dir: wp.array2d[float],
  implicit_solve: bool,
  # Out:
  res_qvel_out: wp.array2d[float],
  res_ten_J_out: wp.array2d[float],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_cdof_dot_out: wp.array2d[wp.spatial_vector],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
):
  worldid, tenid = wp.tid()
  if tendon_type[tenid] != TendonType.SPATIAL:
    return
  armature = util_misc.tendon_armature_total(
    tendon_actuatorid, tendon_armature, actuator_trntype, actuator_trnid, actuator_armature, actuator_gear, worldid, tenid
  )
  if armature == 0.0:
    return
  rowadr = ten_J_rowadr[tenid]
  rownnz = ten_J_rownnz[tenid]

  # Mass term: d/dJ_a of sum over stored pairs of lam_i (a J_i J_j) qacc_j - y_i (a J_i J_j) w_j.
  projected_lam = float(0.0)
  for a in range(rownnz):
    dofa = ten_J_colind[rowadr + a]
    projected_lam += ten_J_in[worldid, rowadr + a] * lam[worldid, dofa]
    J_bar = float(0.0)
    for b in range(rownnz):
      dofb = ten_J_colind[rowadr + b]
      related = dofa == dofb
      walk = dof_parentid[dofa]
      while walk >= 0 and not related:
        related = walk == dofb
        walk = dof_parentid[walk]
      walk = dof_parentid[dofb]
      while walk >= 0 and not related:
        related = walk == dofa
        walk = dof_parentid[walk]
      if related:
        Jb = ten_J_in[worldid, rowadr + b]
        J_bar += Jb * (lam[worldid, dofa] * qacc_in[worldid, dofb] + lam[worldid, dofb] * qacc_in[worldid, dofa])
        if implicit_solve:
          J_bar -= Jb * (y[worldid, dofa] * w_dir[worldid, dofb] + y[worldid, dofb] * w_dir[worldid, dofa])
    wp.atomic_add(res_ten_J_out, worldid, rowadr + a, armature * J_bar)  # kernel_analyzer: ignore[atomic]

  # Bias term: lam' J * armature * dot, dot = smooth._tendon_dot; first its J residual.
  dot = smooth._tendon_dot(
    body_parentid,
    body_rootid,
    body_dofnum,
    body_dofadr,
    jnt_type,
    jnt_dofadr,
    dof_jntid,
    site_bodyid,
    tendon_type,
    tendon_adr,
    tendon_num,
    ten_J_rownnz,
    ten_J_rowadr,
    ten_J_colind,
    wrap_type,
    wrap_objid,
    wrap_prm,
    qvel_in,
    site_xpos_in,
    subtree_com_in,
    cdof_in,
    cvel_in,
    cdof_dot_in,
    worldid,
    tenid,
  )
  for a in range(rownnz):
    wp.atomic_add(
      res_ten_J_out, worldid, rowadr + a, armature * dot * lam[worldid, ten_J_colind[rowadr + a]]
    )  # kernel_analyzer: ignore[atomic]
  dot_bar = armature * projected_lam
  if dot_bar == 0.0:
    return
  tendon_dot_reverse(
    body_parentid,
    body_rootid,
    body_dofnum,
    body_dofadr,
    body_ipos,
    body_iquat,
    jnt_type,
    jnt_dofadr,
    dof_jntid,
    site_bodyid,
    site_pos,
    site_quat,
    tendon_adr,
    tendon_num,
    ten_J_rownnz,
    ten_J_rowadr,
    ten_J_colind,
    wrap_type,
    wrap_objid,
    wrap_prm,
    qvel_in,
    xipos_in,
    xiquat_in,
    subtree_com_in,
    cdof_in,
    cvel_in,
    cdof_dot_in,
    worldid,
    tenid,
    dot_bar,
    res_qvel_out,
    adj_cdof_out,
    adj_cdof_dot_out,
    adj_cvel_out,
    adj_xipos_out,
    adj_xiquat_out,
    adj_subtree_com_out,
  )


_FLAG_CACHE = {}


def spatial_armature_cached(m: Model) -> bool:
  """Returns spatial_armature(m), cached per model."""
  arrays = (m.tendon_type, m.tendon_armature, m.actuator_trntype, m.actuator_trnid, m.actuator_armature)
  return model_cache.cached(_FLAG_CACHE, arrays, lambda: spatial_armature(m))


def spatial_armature_backward(
  m: Model,
  d: Data,
  d_bwd: Data,
  lam: wp.array,
  res_qpos: wp.array,
  res_qvel: wp.array,
  implicit_solve: bool,
  bc: BackwardContext,
):
  """Adds spatial tendon armature's mass and bias residual VJPs.

  Tendon Jacobian cotangents go to bc.res_ten_J, before the tendon geometry reverse consumes it.
  """
  if not spatial_armature_cached(m):
    return
  equality_adjoint.zero_frame_scratch(bc)
  wp.launch(
    _spatial_armature_vjp,
    dim=(d_bwd.nworld, m.ntendon),
    inputs=[
      m.body_parentid,
      m.body_rootid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_ipos,
      m.body_iquat,
      m.jnt_type,
      m.jnt_dofadr,
      m.dof_jntid,
      m.dof_parentid,
      m.site_bodyid,
      m.site_pos,
      m.site_quat,
      m.tendon_type,
      m.tendon_adr,
      m.tendon_num,
      m.tendon_actuatorid,
      m.ten_J_rownnz,
      m.ten_J_rowadr,
      m.ten_J_colind,
      m.tendon_armature,
      m.wrap_type,
      m.wrap_objid,
      m.wrap_prm,
      m.actuator_trntype,
      m.actuator_trnid,
      m.actuator_armature,
      m.actuator_gear,
      d.qvel,
      d_bwd.qacc,
      d_bwd.xipos,
      d_bwd.xiquat,
      d_bwd.site_xpos,
      d_bwd.subtree_com,
      d_bwd.cdof,
      d_bwd.ten_J,
      d_bwd.cvel,
      d_bwd.cdof_dot,
      lam,
      bc.y_remap,
      bc.w_dir,
      implicit_solve,
    ],
    outputs=[
      res_qvel,
      bc.res_ten_J,
      bc.frame_adj_cdof,
      bc.frame_adj_cdof_dot,
      bc.frame_adj_cvel,
      bc.frame_adj_xipos,
      bc.frame_adj_xiquat,
      bc.frame_adj_subtree_com,
    ],
  )
  equality_adjoint.frame_reverse(m, d, d_bwd, res_qpos, res_qvel, bc)
