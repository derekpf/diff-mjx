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
"""Reverse of spatial tendon forces in cfrc_ext, for force and torque sensors.

smooth.rne_postconstraint gives each spatial tendon a force, the sum of its constraint rows'
forces, its actuators' forces, its spring and damper, and minus its armature times its
acceleration Jdot' qvel + J' qacc, and applies it along the tendon's path: between consecutive
points on different bodies, along their direction, to both bodies' cfrc_ext (divided past a
pulley). The reverse contracts the path's wrenches with the sensors' cfrc_body cotangents, then
routes the force's cotangent to the constraint rows' efc_force, the actuators' force, the tendon
length, velocity and plastic band, qacc, and Jdot' qvel (tendon_armature_adjoint). A tendon
wrapped around a geom passes through two points on it, util_misc.wrap's tangent points of the
neighboring sites, whose cotangents its derivative (smooth_tendon_adjoint) sends to those sites,
the geom's frame and the side site.
"""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import model_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import smooth
from mujoco.mjx.third_party.mujoco_warp._src import smooth_tendon_adjoint  # noqa: F401 (registers util_misc.wrap_inside's derivative)
from mujoco.mjx.third_party.mujoco_warp._src import tendon_armature_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import util_misc
from mujoco.mjx.third_party.mujoco_warp._src.island import is_repeated_fixed_support_efc
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MAXVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import ConstraintType
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DeterminismType
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import EqType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import TendonType
from mujoco.mjx.third_party.mujoco_warp._src.types import TrnType
from mujoco.mjx.third_party.mujoco_warp._src.types import WrapType
from mujoco.mjx.third_party.mujoco_warp._src.types import vec12

wp.set_module_options({"enable_backward": True})


@wp.func
def _passive_force(
  # In:
  length: float,
  velocity: float,
  lower: float,
  upper: float,
  stiffness: float,
  spoly: wp.vec2,
  damping: float,
  dpoly: wp.vec2,
  spring_on: bool,
  damper_on: bool,
):
  """A spatial tendon's spring and damper force, as smooth._cfrc_ext_spatial_tendon adds them."""
  force = float(0.0)
  if lower == 0.0 and upper > 0.0:
    # A cable's pull-only tension.
    _cable, force, _spring, _damper, _dtdx, _dtdv = util_misc.tendon_cable(
      TendonType.SPATIAL, lower, upper, length, velocity, stiffness, spoly, damping, dpoly, not spring_on, not damper_on
    )
  else:
    if spring_on:
      x = wp.where(length > upper, length - upper, wp.where(length < lower, length - lower, 0.0))
      force += -x * util_misc._poly_force(stiffness, spoly, x, 0)
    if damper_on:
      force += -velocity * util_misc._poly_force(damping, dpoly, velocity, 1)
  return force


@wp.func
def _segment_contract(
  # In:
  prev_pos: wp.vec3,
  prev_quat: wp.quat,
  prev_local: wp.vec3,
  prev_com: wp.vec3,
  point_pos: wp.vec3,
  point_quat: wp.quat,
  point_local: wp.vec3,
  point_com: wp.vec3,
  force_scale: float,
  prev_bar: wp.spatial_vector,
  point_bar: wp.spatial_vector,
):
  """Contracts one path segment's wrenches with the two bodies' cfrc_body cotangents.

  cfrc_ext gains the wrench on the point's body and loses it on the previous point's body, and
  cfrc_body = ... - cfrc_ext.
  """
  prev = prev_pos + math.rot_vec_quat(prev_local, prev_quat)
  point = point_pos + math.rot_vec_quat(point_local, point_quat)
  direction, norm = math.normalize_with_norm(point - prev)
  if norm <= 0.0:
    return 0.0
  force = direction * force_scale
  point_wrench = wp.spatial_vector(-wp.cross(point_com - point, force), force)
  prev_wrench = wp.spatial_vector(-wp.cross(prev_com - prev, force), force)
  return wp.dot(prev_wrench, prev_bar) - wp.dot(point_wrench, point_bar)


@wp.func
def _point_segment_contract(
  # In:
  prev: wp.vec3,
  prev_com: wp.vec3,
  point: wp.vec3,
  com: wp.vec3,
  force_scale: float,
  prev_bar: wp.spatial_vector,
  point_bar: wp.spatial_vector,
):
  """_segment_contract between world points."""
  direction, norm = math.normalize_with_norm(point - prev)
  if norm <= 0.0:
    return 0.0
  force = direction * force_scale
  point_wrench = wp.spatial_vector(-wp.cross(com - point, force), force)
  prev_wrench = wp.spatial_vector(-wp.cross(prev_com - prev, force), force)
  return wp.dot(prev_wrench, prev_bar) - wp.dot(point_wrench, point_bar)


@wp.func
def _tendon_wrap_contract(
  # In:
  a: wp.vec3,
  b: wp.vec3,
  pos: wp.vec3,
  quat: wp.quat,
  radius: float,
  kind: int,
  side: wp.vec3,
  point0_bar: wp.vec3,
  point1_bar: wp.vec3,
):
  """Contracts util_misc.wrap's tangent points with their cotangents."""
  _length, point0, point1 = util_misc.wrap(a, b, pos, math.quat_to_mat(quat), radius, kind, side)
  return wp.dot(point0_bar, point0) + wp.dot(point1_bar, point1)


@wp.func
def _world_frame_contract(
  frame_pos: wp.vec3, frame_quat: wp.quat, pos: wp.vec3, quat: wp.quat, pos_bar: wp.vec3, quat_bar: wp.quat
):
  """Contracts a frame given in a body's inertial frame, in the world, with its cotangents."""
  return wp.dot(frame_pos + math.rot_vec_quat(pos, frame_quat), pos_bar) + wp.dot(math.mul_quat(frame_quat, quat), quat_bar)


@wp.func
def _local_in_inertial(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  # In:
  worldid: int,
  body: int,
  pos: wp.vec3,
  quat: wp.quat,
):
  """Expresses a frame given in a body's frame in that body's inertial frame."""
  inverse = math.quat_inv(body_iquat[worldid % body_iquat.shape[0], body])
  return math.rot_vec_quat(pos - body_ipos[worldid % body_ipos.shape[0], body], inverse), math.mul_quat(inverse, quat)


@wp.func
def _equality_curvature(x: float, data: vec12) -> float:
  """The second derivative of util_misc.equality_polynomial."""
  return 2.0 * data[2] + x * (6.0 * data[3] + x * 12.0 * data[4])


@wp.func
def _tendon_frame_contract(ipos: wp.vec3, iquat: wp.quat, pos: wp.vec3, quat: wp.quat, pos_bar: wp.vec3, quat_bar: wp.quat):
  return model_adjoint.local_frame_contract(ipos, iquat, pos, quat, pos_bar, quat_bar)


@wp.func
def _tendon_frame_param_vjp(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  # In:
  worldid: int,
  body: int,
  pos: wp.vec3,
  pos_bar: wp.vec3,
  # Out:
  body_ipos_grad_out: wp.array2d[wp.vec3],
  body_iquat_grad_out: wp.array2d[wp.quat],
):
  """Adds a path site's local position cotangent, in its inertial frame, to ipos and iquat."""
  if body <= 0:
    return
  # A function calling wp.grad is emitted only for kernels of its module that call it directly,
  # so each module has its own, named apart, over a local wrapper of the shared contract.
  grads = wp.grad(_tendon_frame_contract)(
    body_ipos[worldid % body_ipos.shape[0], body],
    body_iquat[worldid % body_iquat.shape[0], body],
    pos,
    wp.quat(1.0, 0.0, 0.0, 0.0),
    pos_bar,
    wp.quat(0.0, 0.0, 0.0, 0.0),
  )
  if body_ipos_grad_out:
    wp.atomic_add(body_ipos_grad_out, worldid % body_ipos_grad_out.shape[0], body, grads[0])  # kernel_analyzer: ignore[atomic]
  if body_iquat_grad_out:
    wp.atomic_add(
      body_iquat_grad_out, worldid % body_iquat_grad_out.shape[0], body, grads[1]
    )  # kernel_analyzer: ignore[atomic]


@wp.func
def _tendon_world_frame_vjp(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  # In:
  worldid: int,
  body: int,
  pos: wp.vec3,
  quat: wp.quat,
  pos_bar: wp.vec3,
  quat_bar: wp.quat,
  # Out:
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  body_ipos_grad_out: wp.array2d[wp.vec3],
  body_iquat_grad_out: wp.array2d[wp.quat],
):
  """Adds the cotangents of a frame (pos, quat in body's frame) given in the world."""
  if body <= 0:
    return
  local_pos, local_quat = _local_in_inertial(body_ipos, body_iquat, worldid, body, pos, quat)
  grads = wp.grad(_world_frame_contract)(
    xipos_in[worldid, body], xiquat_in[worldid, body], local_pos, local_quat, pos_bar, quat_bar
  )
  wp.atomic_add(adj_xipos_out, worldid, body, grads[0])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xiquat_out, worldid, body, grads[1])  # kernel_analyzer: ignore[atomic]
  if body_ipos_grad_out or body_iquat_grad_out:
    params = wp.grad(_tendon_frame_contract)(
      body_ipos[worldid % body_ipos.shape[0], body],
      body_iquat[worldid % body_iquat.shape[0], body],
      pos,
      quat,
      grads[2],
      grads[3],
    )
    if body_ipos_grad_out:
      wp.atomic_add(
        body_ipos_grad_out, worldid % body_ipos_grad_out.shape[0], body, params[0]
      )  # kernel_analyzer: ignore[atomic]
    if body_iquat_grad_out:
      wp.atomic_add(
        body_iquat_grad_out, worldid % body_iquat_grad_out.shape[0], body, params[1]
      )  # kernel_analyzer: ignore[atomic]


# Backward stays enabled: a kernel without it emits util_misc.wrap, which it calls directly,
# without the adjoints of its helpers, and wp.grad(_tendon_wrap_contract) then reverses through
# those empty adjoints.
@wp.kernel
def _tendon_wrench_vjp(
  # Model:
  opt_disableflags: int,
  body_parentid: wp.array[int],
  body_rootid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  jnt_type: wp.array[int],
  jnt_dofadr: wp.array[int],
  dof_jntid: wp.array[int],
  geom_bodyid: wp.array[int],
  geom_size: wp.array2d[wp.vec3],
  geom_pos: wp.array2d[wp.vec3],
  geom_quat: wp.array2d[wp.quat],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  tendon_type: wp.array[int],
  tendon_adr: wp.array[int],
  tendon_num: wp.array[int],
  tendon_actuatorid: wp.array[int],
  tendon_plasticadr: wp.array[int],
  ten_J_rownnz: wp.array[int],
  ten_J_rowadr: wp.array[int],
  ten_J_colind: wp.array[int],
  tendon_stiffness: wp.array2d[float],
  tendon_stiffnesspoly: wp.array2d[wp.vec2],
  tendon_damping: wp.array2d[float],
  tendon_dampingpoly: wp.array2d[wp.vec2],
  tendon_armature: wp.array2d[float],
  tendon_lengthspring: wp.array2d[wp.vec2],
  wrap_type: wp.array[int],
  wrap_objid: wp.array[int],
  wrap_prm: wp.array2d[float],
  actuator_trntype: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  actuator_damping: wp.array2d[float],
  actuator_dampingpoly: wp.array2d[wp.vec2],
  actuator_armature: wp.array2d[float],
  actuator_gear: wp.array2d[wp.spatial_vector],
  # Data in:
  qvel_in: wp.array2d[float],
  plastic_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  site_xpos_in: wp.array2d[wp.vec3],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  ten_J_in: wp.array2d[float],
  ten_length_in: wp.array2d[float],
  ten_velocity_in: wp.array2d[float],
  cvel_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  # In:
  ten_frc: wp.array2d[float],
  adj_cfrc_body: wp.array2d[wp.spatial_vector],
  # Out:
  adj_qvel_out: wp.array2d[float],
  adj_qacc_out: wp.array2d[float],
  adj_plastic_out: wp.array2d[float],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_cdof_dot_out: wp.array2d[wp.spatial_vector],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  res_ten_length_out: wp.array2d[float],
  res_ten_J_out: wp.array2d[float],
  ten_frc_bar_out: wp.array2d[float],
  body_ipos_grad_out: wp.array2d[wp.vec3],
  body_iquat_grad_out: wp.array2d[wp.quat],
):
  worldid, tenid = wp.tid()
  if tendon_type[tenid] != TendonType.SPATIAL:
    return
  rowadr, rownnz = ten_J_rowadr[tenid], ten_J_rownnz[tenid]
  # The tendon's force, as smooth._cfrc_ext_spatial_tendon.
  spring_on = not (opt_disableflags & DisableBit.SPRING)
  damper_on = not (opt_disableflags & DisableBit.DAMPER)
  stiffness = tendon_stiffness[worldid % tendon_stiffness.shape[0], tenid]
  spoly = tendon_stiffnesspoly[worldid % tendon_stiffnesspoly.shape[0], tenid]
  spring_on = spring_on and (stiffness != 0.0 or spoly[0] != 0.0 or spoly[1] != 0.0)
  damping, dpoly = util_misc.tendon_damping_total(
    tendon_actuatorid,
    tendon_damping,
    tendon_dampingpoly,
    actuator_trntype,
    actuator_trnid,
    actuator_damping,
    actuator_dampingpoly,
    actuator_gear,
    worldid,
    tenid,
  )
  damper_on = damper_on and (damping != 0.0 or dpoly[0] != 0.0 or dpoly[1] != 0.0)
  band = tendon_lengthspring[worldid % tendon_lengthspring.shape[0], tenid]
  padr = tendon_plasticadr[tenid]
  if padr >= 0:
    band = wp.vec2(plastic_in[worldid, padr], plastic_in[worldid, padr + 1])
  length, velocity = ten_length_in[worldid, tenid], ten_velocity_in[worldid, tenid]
  frc = ten_frc[worldid, tenid] + _passive_force(
    length, velocity, band[0], band[1], stiffness, spoly, damping, dpoly, spring_on, damper_on
  )
  armature = util_misc.tendon_armature_total(
    tendon_actuatorid, tendon_armature, actuator_trntype, actuator_trnid, actuator_armature, actuator_gear, worldid, tenid
  )
  if armature != 0.0:
    acc = smooth._tendon_dot(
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
    for k in range(rownnz):
      acc += ten_J_in[worldid, rowadr + k] * qacc_in[worldid, ten_J_colind[rowadr + k]]
    frc -= armature * acc

  # The path's wrenches.
  adr = tendon_adr[tenid]
  inv_divisor = float(1.0)
  prevbody = int(-1)
  prev_local = wp.vec3(0.0)
  prev_site = wp.vec3(0.0)
  frc_bar = float(0.0)
  identity = wp.quat(1.0, 0.0, 0.0, 0.0)
  no_quat_bar = wp.quat(0.0, 0.0, 0.0, 0.0)
  skip = int(-1)
  num = tendon_num[tenid]
  for j in range(num):
    kind = wrap_type[adr + j]
    if kind == WrapType.PULLEY:
      inv_divisor = 1.0 / wrap_prm[worldid % wrap_prm.shape[0], adr + j]
      prevbody = -1
      continue
    if kind == WrapType.SPHERE or kind == WrapType.CYLINDER:
      # Between two sites: the path passes the geom's tangent points if the tendon wraps it.
      site0, site1 = wrap_objid[adr + j - 1], wrap_objid[adr + j + 1]
      body0, body1 = site_bodyid[site0], site_bodyid[site1]
      geom = wrap_objid[adr + j]
      bodyg = geom_bodyid[geom]
      a, b = site_xpos_in[worldid, site0], site_xpos_in[worldid, site1]
      local_g, local_qg = _local_in_inertial(
        body_ipos,
        body_iquat,
        worldid,
        bodyg,
        geom_pos[worldid % geom_pos.shape[0], geom],
        geom_quat[worldid % geom_quat.shape[0], geom],
      )
      gpos = xipos_in[worldid, bodyg] + math.rot_vec_quat(local_g, xiquat_in[worldid, bodyg])
      gquat = math.mul_quat(xiquat_in[worldid, bodyg], local_qg)
      radius = geom_size[worldid % geom_size.shape[0], geom][0]
      sideid = int(wp.round(wrap_prm[worldid % wrap_prm.shape[0], adr + j]))
      side = wp.vec3(MJ_MAXVAL)
      if sideid >= 0:
        side = site_xpos_in[worldid, sideid]
      wlength, c0, c1 = util_misc.wrap(a, b, gpos, math.quat_to_mat(gquat), radius, kind, side)
      if wlength < 0.0:
        continue
      # Both segments, a to c0 and c1 to b; the next site starts from b.
      skip = j + 1
      rootg, root0, root1 = body_rootid[bodyg], body_rootid[body0], body_rootid[body1]
      comg = wp.where(bodyg != 0, subtree_com_in[worldid, rootg], wp.vec3(0.0))
      com0 = wp.where(body0 != 0, subtree_com_in[worldid, root0], wp.vec3(0.0))
      com1 = wp.where(body1 != 0, subtree_com_in[worldid, root1], wp.vec3(0.0))
      barg = wp.where(bodyg != 0, adj_cfrc_body[worldid, bodyg], wp.spatial_vector())
      bar0 = wp.where(body0 != 0, adj_cfrc_body[worldid, body0], wp.spatial_vector())
      bar1 = wp.where(body1 != 0, adj_cfrc_body[worldid, body1], wp.spatial_vector())
      ga, gc0, gc1, gb = wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
      if prevbody >= 0 and bodyg != body0:
        seg = wp.grad(_point_segment_contract)(a, com0, c0, comg, frc * inv_divisor, bar0, barg)
        ga, gc0 = seg[0], seg[2]
        frc_bar += seg[4] * inv_divisor
        if body0 != 0:
          wp.atomic_add(adj_subtree_com_out, worldid, root0, seg[1])  # kernel_analyzer: ignore[atomic]
        if bodyg != 0:
          wp.atomic_add(adj_subtree_com_out, worldid, rootg, seg[3])  # kernel_analyzer: ignore[atomic]
      if body1 != bodyg:
        seg1 = wp.grad(_point_segment_contract)(c1, comg, b, com1, frc * inv_divisor, barg, bar1)
        gc1, gb = seg1[0], seg1[2]
        frc_bar += seg1[4] * inv_divisor
        if bodyg != 0:
          wp.atomic_add(adj_subtree_com_out, worldid, rootg, seg1[1])  # kernel_analyzer: ignore[atomic]
        if body1 != 0:
          wp.atomic_add(adj_subtree_com_out, worldid, root1, seg1[3])  # kernel_analyzer: ignore[atomic]
      wrap_grads = wp.grad(_tendon_wrap_contract)(a, b, gpos, gquat, radius, kind, side, gc0, gc1)
      _tendon_world_frame_vjp(
        body_ipos,
        body_iquat,
        xipos_in,
        xiquat_in,
        worldid,
        body0,
        site_pos[worldid % site_pos.shape[0], site0],
        identity,
        ga + wrap_grads[0],
        no_quat_bar,
        adj_xipos_out,
        adj_xiquat_out,
        body_ipos_grad_out,
        body_iquat_grad_out,
      )
      _tendon_world_frame_vjp(
        body_ipos,
        body_iquat,
        xipos_in,
        xiquat_in,
        worldid,
        body1,
        site_pos[worldid % site_pos.shape[0], site1],
        identity,
        gb + wrap_grads[1],
        no_quat_bar,
        adj_xipos_out,
        adj_xiquat_out,
        body_ipos_grad_out,
        body_iquat_grad_out,
      )
      _tendon_world_frame_vjp(
        body_ipos,
        body_iquat,
        xipos_in,
        xiquat_in,
        worldid,
        bodyg,
        geom_pos[worldid % geom_pos.shape[0], geom],
        geom_quat[worldid % geom_quat.shape[0], geom],
        wrap_grads[2],
        wrap_grads[3],
        adj_xipos_out,
        adj_xiquat_out,
        body_ipos_grad_out,
        body_iquat_grad_out,
      )
      if sideid >= 0:
        _tendon_world_frame_vjp(
          body_ipos,
          body_iquat,
          xipos_in,
          xiquat_in,
          worldid,
          site_bodyid[sideid],
          site_pos[worldid % site_pos.shape[0], sideid],
          identity,
          wrap_grads[6],
          no_quat_bar,
          adj_xipos_out,
          adj_xiquat_out,
          body_ipos_grad_out,
          body_iquat_grad_out,
        )
      continue
    siteid = wrap_objid[adr + j]
    body = site_bodyid[siteid]
    inverse = math.quat_inv(body_iquat[worldid % body_iquat.shape[0], body])
    local = math.rot_vec_quat(
      site_pos[worldid % site_pos.shape[0], siteid] - body_ipos[worldid % body_ipos.shape[0], body], inverse
    )
    if j != skip and prevbody >= 0 and body != prevbody:
      root, prevroot = body_rootid[body], body_rootid[prevbody]
      com = wp.where(body != 0, subtree_com_in[worldid, root], wp.vec3(0.0))
      prevcom = wp.where(prevbody != 0, subtree_com_in[worldid, prevroot], wp.vec3(0.0))
      bar = wp.where(body != 0, adj_cfrc_body[worldid, body], wp.spatial_vector())
      prevbar = wp.where(prevbody != 0, adj_cfrc_body[worldid, prevbody], wp.spatial_vector())
      grads = wp.grad(_segment_contract)(
        xipos_in[worldid, prevbody],
        xiquat_in[worldid, prevbody],
        prev_local,
        prevcom,
        xipos_in[worldid, body],
        xiquat_in[worldid, body],
        local,
        com,
        frc * inv_divisor,
        prevbar,
        bar,
      )
      frc_bar += grads[8] * inv_divisor
      if prevbody != 0:
        wp.atomic_add(adj_xipos_out, worldid, prevbody, grads[0])  # kernel_analyzer: ignore[atomic]
        wp.atomic_add(adj_xiquat_out, worldid, prevbody, grads[1])  # kernel_analyzer: ignore[atomic]
        wp.atomic_add(adj_subtree_com_out, worldid, prevroot, grads[3])  # kernel_analyzer: ignore[atomic]
      if body != 0:
        wp.atomic_add(adj_xipos_out, worldid, body, grads[4])  # kernel_analyzer: ignore[atomic]
        wp.atomic_add(adj_xiquat_out, worldid, body, grads[5])  # kernel_analyzer: ignore[atomic]
        wp.atomic_add(adj_subtree_com_out, worldid, root, grads[7])  # kernel_analyzer: ignore[atomic]
      if body_ipos_grad_out or body_iquat_grad_out:
        # Path sites are placed from inertial frames by ipos and iquat.
        _tendon_frame_param_vjp(
          body_ipos, body_iquat, worldid, prevbody, prev_site, grads[2], body_ipos_grad_out, body_iquat_grad_out
        )
        _tendon_frame_param_vjp(
          body_ipos,
          body_iquat,
          worldid,
          body,
          site_pos[worldid % site_pos.shape[0], siteid],
          grads[6],
          body_ipos_grad_out,
          body_iquat_grad_out,
        )
    prevbody = body
    prev_local = local
    prev_site = site_pos[worldid % site_pos.shape[0], siteid]
  ten_frc_bar_out[worldid, tenid] = frc_bar
  if frc_bar == 0.0:
    return

  # The force's own terms.
  passive = wp.grad(_passive_force)(length, velocity, band[0], band[1], stiffness, spoly, damping, dpoly, spring_on, damper_on)
  # Residual buffers enter input gradients with a minus sign.
  res_ten_length_out[worldid, tenid] -= frc_bar * passive[0]
  velocity_bar = frc_bar * passive[1]
  if padr >= 0:
    adj_plastic_out[worldid, padr] += frc_bar * passive[2]
    adj_plastic_out[worldid, padr + 1] += frc_bar * passive[3]
  for k in range(rownnz):
    dofid = ten_J_colind[rowadr + k]
    J = ten_J_in[worldid, rowadr + k]
    J_bar = velocity_bar * qvel_in[worldid, dofid] - armature * frc_bar * qacc_in[worldid, dofid]
    wp.atomic_sub(res_ten_J_out, worldid, rowadr + k, J_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_qvel_out, worldid, dofid, velocity_bar * J)  # kernel_analyzer: ignore[atomic]
    if armature != 0.0:
      wp.atomic_add(adj_qacc_out, worldid, dofid, -armature * frc_bar * J)  # kernel_analyzer: ignore[atomic]
  if armature != 0.0:
    tendon_armature_adjoint.tendon_dot_reverse(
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
      -armature * frc_bar,
      adj_qvel_out,
      adj_cdof_out,
      adj_cdof_dot_out,
      adj_cvel_out,
      adj_xipos_out,
      adj_xiquat_out,
      adj_subtree_com_out,
    )


@wp.kernel(enable_backward=False)
def _tendon_constraint_vjp(
  # Model:
  eq_type: wp.array[int],
  eq_obj1id: wp.array[int],
  eq_obj2id: wp.array[int],
  eq_data: wp.array2d[vec12],
  tendon_range: wp.array2d[wp.vec2],
  tendon_margin: wp.array2d[float],
  tendon_length0: wp.array2d[float],
  # Data in:
  nefc_in: wp.array[int],
  ten_length_in: wp.array2d[float],
  efc_type_in: wp.array2d[int],
  efc_id_in: wp.array2d[int],
  efc_force_in: wp.array2d[float],
  # In:
  ten_frc_bar: wp.array2d[float],
  # Out:
  adj_efc_force_out: wp.array2d[float],
  res_ten_length_out: wp.array2d[float],
):
  """Reverses smooth._cfrc_ext_tendon_constraint."""
  worldid, efcid = wp.tid()
  if efcid >= nefc_in[worldid]:
    return
  kind = efc_type_in[worldid, efcid]
  objid = efc_id_in[worldid, efcid]
  if kind == ConstraintType.EQUALITY:
    if eq_type[objid] != EqType.TENDON:
      return
    force_bar = ten_frc_bar[worldid, eq_obj1id[objid]]
    obj2 = eq_obj2id[objid]
    if obj2 >= 0:
      dif = ten_length_in[worldid, obj2] - tendon_length0[worldid % tendon_length0.shape[0], obj2]
      data = eq_data[worldid % eq_data.shape[0], objid]
      bar2 = ten_frc_bar[worldid, obj2]
      _value, slope = util_misc.equality_polynomial(data, dif)
      force_bar -= slope * bar2
      curvature = _equality_curvature(dif, data)
      # Residual buffers enter input gradients with a minus sign.
      wp.atomic_add(
        res_ten_length_out, worldid, obj2, curvature * efc_force_in[worldid, efcid] * bar2
      )  # kernel_analyzer: ignore[atomic]
    adj_efc_force_out[worldid, efcid] += force_bar
  elif kind == ConstraintType.FRICTION_TENDON:
    adj_efc_force_out[worldid, efcid] += ten_frc_bar[worldid, objid]
  elif kind == ConstraintType.LIMIT_TENDON:
    tenrange = tendon_range[worldid % tendon_range.shape[0], objid]
    margin = tendon_margin[worldid % tendon_margin.shape[0], objid]
    lower = ten_length_in[worldid, objid] - tenrange[0] < margin and not is_repeated_fixed_support_efc(
      efc_type_in, efc_id_in, worldid, efcid
    )
    adj_efc_force_out[worldid, efcid] += wp.where(lower, 1.0, -1.0) * ten_frc_bar[worldid, objid]


@wp.kernel(enable_backward=False)
def _tendon_actuator_vjp(
  # Model:
  actuator_trntype: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  actuator_gear: wp.array2d[wp.spatial_vector],
  # In:
  ten_frc_bar: wp.array2d[float],
  # Out:
  adj_actuator_force_out: wp.array2d[float],
):
  """Reverses smooth._cfrc_ext_tendon_actuator."""
  worldid, actid = wp.tid()
  if actuator_trntype[actid] != TrnType.TENDON:
    return
  gear = actuator_gear[worldid % actuator_gear.shape[0], actid][0]
  adj_actuator_force_out[worldid, actid] += gear * ten_frc_bar[worldid, actuator_trnid[actid][0]]


def wrench_backward(m: Model, d: Data, d_out: Data, d_bwd: Data, adj_qacc: wp.array, bc: BackwardContext):
  """Adds the spatial tendons' cfrc_ext terms' reverse for the cfrc_body cotangent of force sensors.

  Their constraint rows' cotangents go to bc.sensor_adj_efc_force and their actuators' to
  bc.sensor_adj_actuator_force.
  """
  deterministic = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  bc.tendon_frc.zero_()
  wp.launch(
    smooth._cfrc_ext_tendon_constraint(deterministic),
    dim=(d_bwd.nworld, d_bwd.njmax),
    inputs=[
      m.eq_type,
      m.eq_obj1id,
      m.eq_obj2id,
      m.eq_data,
      m.tendon_range,
      m.tendon_margin,
      m.tendon_length0,
      d_out.nefc,
      d_bwd.ten_length,
      d_out.efc.type,
      d_out.efc.id,
      d_out.efc.force,
    ],
    outputs=[bc.tendon_frc],
  )
  if m.nactuator:
    wp.launch(
      smooth._cfrc_ext_tendon_actuator(deterministic),
      dim=(d_bwd.nworld, m.nactuator),
      inputs=[m.actuator_trntype, m.actuator_trnid, m.actuator_gear, d_out.actuator_force],
      outputs=[bc.tendon_frc],
    )
  wp.launch(
    _tendon_wrench_vjp,
    dim=(d_bwd.nworld, m.ntendon),
    inputs=[
      m.opt.disableflags,
      m.body_parentid,
      m.body_rootid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_ipos,
      m.body_iquat,
      m.jnt_type,
      m.jnt_dofadr,
      m.dof_jntid,
      m.geom_bodyid,
      m.geom_size,
      m.geom_pos,
      m.geom_quat,
      m.site_bodyid,
      m.site_pos,
      m.site_quat,
      m.tendon_type,
      m.tendon_adr,
      m.tendon_num,
      m.tendon_actuatorid,
      m.tendon_plasticadr,
      m.ten_J_rownnz,
      m.ten_J_rowadr,
      m.ten_J_colind,
      m.tendon_stiffness,
      m.tendon_stiffnesspoly,
      m.tendon_damping,
      m.tendon_dampingpoly,
      m.tendon_armature,
      m.tendon_lengthspring,
      m.wrap_type,
      m.wrap_objid,
      m.wrap_prm,
      m.actuator_trntype,
      m.actuator_trnid,
      m.actuator_damping,
      m.actuator_dampingpoly,
      m.actuator_armature,
      m.actuator_gear,
      d.qvel,
      d.plastic,
      d_out.qacc,
      d_bwd.xipos,
      d_bwd.xiquat,
      d_bwd.site_xpos,
      d_bwd.subtree_com,
      d_bwd.cdof,
      d_bwd.ten_J,
      d_bwd.ten_length,
      d_bwd.ten_velocity,
      d_bwd.cvel,
      d_bwd.cdof_dot,
      bc.tendon_frc,
      bc.sensor_adj_cfrc_body,
    ],
    outputs=[
      bc.adj_qvel,
      adj_qacc,
      d.plastic.grad,
      bc.adj_cdof,
      bc.sensor_adj_cdof_dot,
      bc.sensor_adj_cvel,
      bc.adj_xipos,
      bc.adj_xiquat,
      bc.adj_subtree_com,
      bc.res_ten_length,
      bc.res_ten_J,
      bc.tendon_frc_bar,
      m.body_ipos.grad if m.body_ipos.requires_grad else None,
      m.body_iquat.grad if m.body_iquat.requires_grad else None,
    ],
  )
  wp.launch(
    _tendon_constraint_vjp,
    dim=(d_bwd.nworld, d_bwd.njmax),
    inputs=[
      m.eq_type,
      m.eq_obj1id,
      m.eq_obj2id,
      m.eq_data,
      m.tendon_range,
      m.tendon_margin,
      m.tendon_length0,
      d_out.nefc,
      d_bwd.ten_length,
      d_out.efc.type,
      d_out.efc.id,
      d_out.efc.force,
      bc.tendon_frc_bar,
    ],
    outputs=[bc.sensor_adj_efc_force, bc.res_ten_length],
  )
  if m.nactuator:
    wp.launch(
      _tendon_actuator_vjp,
      dim=(d_bwd.nworld, m.nactuator),
      inputs=[m.actuator_trntype, m.actuator_trnid, m.actuator_gear, bc.tendon_frc_bar],
      outputs=[bc.sensor_adj_actuator_force],
    )
