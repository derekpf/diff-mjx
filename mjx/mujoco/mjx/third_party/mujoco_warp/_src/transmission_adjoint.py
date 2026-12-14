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
"""Reverse of actuator transmissions whose length or moment depends nonlinearly on qpos.

smooth_adjoint differentiates hinge, slide and tendon transmissions and leaves the actuator_length
and actuator_moment cotangents of the others in trn_adj_length and trn_adj_moment. Ball-joint
lengths and the moments of joints actuated in their parent frame depend on the joint quaternion
and are differentiated with respect to it. A site transmission's moment is the site Jacobian (or
its difference with a reference site's) along the gear wrench, and a slider-crank's combines the
two sites' Jacobians, so the moment cotangents contract with chain sums of cdof, as in
equality_adjoint; the frames, cdof and root COMs then map to qpos through the kinematics reverse.
"""

from typing import NamedTuple

import numpy as np
import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import equality_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import model_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import model_cache
from mujoco.mjx.third_party.mujoco_warp._src import smooth_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import smooth_kinematics_adjoint
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import JointType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import TrnType

wp.set_module_options({"enable_backward": False})

_FLAG_CACHE = {}


class TransmissionFlags(NamedTuple):
  """Which transmission and actuation features a model has, for the reverses that need them."""

  quaternion: bool  # an actuator on a ball joint, or on a free joint
  site: bool  # a site or slider-crank transmission
  gravcomp: bool  # a joint taking gravity compensation through its actuators
  tendon_limits: bool  # a tendon with an aggregate actuator force limit


def transmission_flags(m: Model) -> TransmissionFlags:
  """Returns the model's TransmissionFlags, cached per model."""
  arrays = (m.actuator_trntype, m.actuator_trnid, m.jnt_type, m.jnt_actgravcomp, m.body_gravcomp, m.tendon_actfrclimited)
  return model_cache.cached(_FLAG_CACHE, arrays, lambda: _transmission_flags(m))


def _transmission_flags(m: Model) -> TransmissionFlags:
  trntype = m.actuator_trntype.numpy()
  joint = np.isin(trntype, (TrnType.JOINT, TrnType.JOINTINPARENT))
  jnt_type = m.jnt_type.numpy()[m.actuator_trnid.numpy()[joint, 0]] if m.njnt else np.zeros(0, int)
  site = np.isin(trntype, (TrnType.SITE, TrnType.SLIDERCRANK)).any()
  gravcomp = m.njnt and m.jnt_actgravcomp.numpy().any() and m.body_gravcomp.numpy().any()
  limits = m.ntendon and m.nactuator and m.tendon_actfrclimited.numpy().any()
  return TransmissionFlags(
    quaternion=bool(np.isin(jnt_type, (JointType.BALL, JointType.FREE)).any()),
    site=bool(site),
    gravcomp=bool(gravcomp),
    tendon_limits=bool(limits),
  )


@wp.func
def _joint_contract(quat: wp.quat, gear: wp.spatial_vector, length_bar: float, moment_bar: wp.vec3, ball: bool, inparent: bool):
  """Returns -(length_bar * length + moment_bar . moment) of a ball or free joint transmission.

  As in smooth._transmission: a ball joint's length is its rotation vector along the gear axis,
  and in the parent frame that axis (and a free joint's rotational moment) is rotated by q^-1.
  """
  q = wp.normalize(quat)
  axis = wp.spatial_bottom(gear)
  if ball:
    axis = wp.spatial_top(gear)
  if inparent:
    axis = math.rot_vec_quat(axis, math.quat_inv(q))
  phi = wp.dot(moment_bar, axis)
  if ball:
    phi += length_bar * wp.dot(math.quat_to_vel(q), axis)
  return -phi


@wp.func
def _site_contract(
  # In:
  pos1: wp.vec3,
  quat1: wp.quat,
  local_pos1: wp.vec3,
  local_quat1: wp.quat,
  pos2: wp.vec3,
  quat2: wp.quat,
  local_pos2: wp.vec3,
  local_quat2: wp.quat,
  com1: wp.vec3,
  com2: wp.vec3,
  sum1: wp.spatial_vector,
  sum2: wp.spatial_vector,
  gear: wp.spatial_vector,
  length_bar: float,
  has_ref: bool,
):
  """Returns -(length_bar * length + sum_k moment_bar_k * moment_k) of a site transmission.

  posN and quatN are body inertial frames and local_posN and local_quatN place the site and the
  reference site in them; sumN is sum_k moment_bar_k * cdof_k over the moment DOFs that are
  ancestors of each site's body.
  """
  site_pos = pos1 + math.rot_vec_quat(local_pos1, quat1)
  site_quat = math.mul_quat(quat1, local_quat1)
  gear_translation = wp.spatial_top(gear)
  gear_rotation = wp.spatial_bottom(gear)
  if not has_ref:
    # The gear wrench in the global frame; the length is zero.
    rot = math.quat_to_mat(site_quat)
    point = equality_adjoint._point_motion(sum1, site_pos - com1)
    return -(wp.dot(point, rot @ gear_translation) + wp.dot(wp.spatial_top(sum1), rot @ gear_rotation))
  ref_pos = pos2 + math.rot_vec_quat(local_pos2, quat2)
  ref_quat = math.mul_quat(quat2, local_quat2)
  ref_rot = math.quat_to_mat(ref_quat)
  point = equality_adjoint._point_motion(sum1, site_pos - com1) - equality_adjoint._point_motion(sum2, ref_pos - com2)
  phi = float(0.0)
  if not (gear[0] == 0.0 and gear[1] == 0.0 and gear[2] == 0.0):
    phi += length_bar * wp.dot(wp.transpose(ref_rot) @ (site_pos - ref_pos), gear_translation)
    phi += wp.dot(point, ref_rot @ gear_translation)
  if not (gear[3] == 0.0 and gear[4] == 0.0 and gear[5] == 0.0):
    phi += length_bar * wp.dot(math.quat_sub(site_quat, ref_quat), gear_rotation)
    phi += wp.dot(wp.spatial_top(sum1) - wp.spatial_top(sum2), ref_rot @ gear_rotation)
  return -phi


@wp.func
def _slidercrank_contract(
  # In:
  pos1: wp.vec3,
  quat1: wp.quat,
  local_pos1: wp.vec3,
  local_quat1: wp.quat,
  pos2: wp.vec3,
  quat2: wp.quat,
  local_pos2: wp.vec3,
  local_quat2: wp.quat,
  com1: wp.vec3,
  com2: wp.vec3,
  sum1: wp.spatial_vector,
  sum2: wp.spatial_vector,
  gear: float,
  rod: float,
  length_bar: float,
):
  """Returns -(length_bar * length + sum_k moment_bar_k * moment_k) of a slider-crank.

  Frame 1 is the crank site and frame 2 the slider site, whose z-axis is the slider axis; the
  length and its derivatives follow smooth._transmission.
  """
  crank = pos1 + math.rot_vec_quat(local_pos1, quat1)
  slider = pos2 + math.rot_vec_quat(local_pos2, quat2)
  slider_rot = math.quat_to_mat(math.mul_quat(quat2, local_quat2))
  axis = wp.vec3(slider_rot[0, 2], slider_rot[1, 2], slider_rot[2, 2])
  vec = crank - slider
  av = wp.dot(vec, axis)
  det = av * av + rod * rod - wp.dot(vec, vec)
  length = av
  dldv = axis
  dlda = vec
  if det > 0.0:
    sdet = wp.sqrt(det)
    length = av - sdet
    scale = 1.0 - math.safe_div(av, sdet)
    dldv = axis * scale + math.safe_div(vec, sdet)
    dlda = vec * scale
  # The slider axis turns with the slider's angular motion; vec moves with both points.
  relative = equality_adjoint._point_motion(sum1, crank - com1) - equality_adjoint._point_motion(sum2, slider - com2)
  moment = wp.dot(dlda, wp.cross(wp.spatial_top(sum2), axis)) + wp.dot(dldv, relative)
  return -gear * (length_bar * length + moment)


@wp.kernel
def _transmission_vjp(
  # Model:
  body_rootid: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  jnt_type: wp.array[int],
  jnt_qposadr: wp.array[int],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  actuator_trntype: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  actuator_cranklength: wp.array2d[float],
  actuator_gear: wp.array2d[wp.spatial_vector],
  body_isdofancestor: wp.array2d[int],
  # Data in:
  qpos_in: wp.array2d[float],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  moment_rownnz_in: wp.array2d[int],
  moment_rowadr_in: wp.array2d[int],
  moment_colind_in: wp.array2d[int],
  # In:
  adj_length: wp.array2d[float],
  adj_moment: wp.array2d[float],
  # Out:
  res_qpos_out: wp.array2d[float],
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_subtree_com_out: wp.array2d[wp.vec3],
):
  worldid, uid = wp.tid()
  trntype = actuator_trntype[uid]
  trnid = actuator_trnid[uid]
  gear = actuator_gear[worldid % actuator_gear.shape[0], uid]
  start = moment_rowadr_in[worldid, uid]
  count = moment_rownnz_in[worldid, uid]
  length_bar = adj_length[worldid, uid]

  if trntype == TrnType.JOINT or trntype == TrnType.JOINTINPARENT:
    jntid = trnid[0]
    kind = jnt_type[jntid]
    inparent = trntype == TrnType.JOINTINPARENT
    if not (kind == JointType.BALL or (kind == JointType.FREE and inparent)):
      return  # constant moments and a zero or linear length
    ball = kind == JointType.BALL
    # A ball joint's moment rows are its three DOFs; a free joint's rotational rows follow three.
    row = start + wp.where(ball, 0, 3)
    adr = jnt_qposadr[jntid] + wp.where(ball, 0, 3)
    rotation_bar = wp.vec3(adj_moment[worldid, row], adj_moment[worldid, row + 1], adj_moment[worldid, row + 2])
    quat = wp.quat(qpos_in[worldid, adr], qpos_in[worldid, adr + 1], qpos_in[worldid, adr + 2], qpos_in[worldid, adr + 3])
    joint_grads = wp.grad(_joint_contract)(quat, gear, length_bar, rotation_bar, ball, inparent)
    quat_bar = joint_grads[0]
    for i in range(4):
      wp.atomic_add(res_qpos_out, worldid, adr + i, quat_bar[i])  # kernel_analyzer: ignore[atomic]
    return

  crank = trntype == TrnType.SLIDERCRANK
  if trntype != TrnType.SITE and not crank:
    return
  # A site transmission's site and reference site, or a slider-crank's crank and slider sites.
  identity = wp.quat(1.0, 0.0, 0.0, 0.0)
  body1, local_pos1, local_quat1 = equality_adjoint._frame_local(
    body_ipos, body_iquat, site_bodyid, site_pos, site_quat, worldid, True, trnid[0], wp.vec3(0.0), identity
  )
  has_ref = crank or trnid[1] >= 0
  body2, local_pos2, local_quat2 = body1, local_pos1, local_quat1
  if has_ref:
    body2, local_pos2, local_quat2 = equality_adjoint._frame_local(
      body_ipos, body_iquat, site_bodyid, site_pos, site_quat, worldid, True, trnid[1], wp.vec3(0.0), identity
    )
  sum1 = wp.spatial_vector()
  sum2 = wp.spatial_vector()
  for k in range(start, start + count):
    dofid = moment_colind_in[worldid, k]
    weighted = adj_moment[worldid, k] * cdof_in[worldid, dofid]
    if body_isdofancestor[body1, dofid]:
      sum1 += weighted
    if has_ref and body_isdofancestor[body2, dofid]:
      sum2 += weighted
  root1, root2 = body_rootid[body1], body_rootid[body2]
  pos1, quat1 = xipos_in[worldid, body1], xiquat_in[worldid, body1]
  pos2, quat2 = xipos_in[worldid, body2], xiquat_in[worldid, body2]
  com1, com2 = subtree_com_in[worldid, root1], subtree_com_in[worldid, root2]
  pos1_bar, quat1_bar, pos2_bar, quat2_bar = wp.vec3(), wp.quat(), wp.vec3(), wp.quat()
  com1_bar, com2_bar = wp.vec3(), wp.vec3()
  sum1_bar, sum2_bar = wp.spatial_vector(), wp.spatial_vector()
  if crank:
    rod = actuator_cranklength[worldid % actuator_cranklength.shape[0], uid]
    crank_grads = wp.grad(_slidercrank_contract)(
      pos1,
      quat1,
      local_pos1,
      local_quat1,
      pos2,
      quat2,
      local_pos2,
      local_quat2,
      com1,
      com2,
      sum1,
      sum2,
      gear[0],
      rod,
      length_bar,
    )
    pos1_bar, quat1_bar, pos2_bar, quat2_bar = crank_grads[0], crank_grads[1], crank_grads[4], crank_grads[5]
    com1_bar, com2_bar, sum1_bar, sum2_bar = crank_grads[8], crank_grads[9], crank_grads[10], crank_grads[11]
  else:
    site_grads = wp.grad(_site_contract)(
      pos1,
      quat1,
      local_pos1,
      local_quat1,
      pos2,
      quat2,
      local_pos2,
      local_quat2,
      com1,
      com2,
      sum1,
      sum2,
      gear,
      length_bar,
      has_ref,
    )
    pos1_bar, quat1_bar, pos2_bar, quat2_bar = site_grads[0], site_grads[1], site_grads[4], site_grads[5]
    com1_bar, com2_bar, sum1_bar, sum2_bar = site_grads[8], site_grads[9], site_grads[10], site_grads[11]
  wp.atomic_add(adj_xipos_out, worldid, body1, pos1_bar)  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xiquat_out, worldid, body1, quat1_bar)  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_subtree_com_out, worldid, root1, com1_bar)  # kernel_analyzer: ignore[atomic]
  if has_ref:
    wp.atomic_add(adj_xipos_out, worldid, body2, pos2_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, worldid, body2, quat2_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_subtree_com_out, worldid, root2, com2_bar)  # kernel_analyzer: ignore[atomic]
  for k in range(start, start + count):
    dofid = moment_colind_in[worldid, k]
    moment_bar = adj_moment[worldid, k]
    if body_isdofancestor[body1, dofid]:
      wp.atomic_add(adj_cdof_out, worldid, dofid, moment_bar * sum1_bar)  # kernel_analyzer: ignore[atomic]
    if has_ref and body_isdofancestor[body2, dofid]:
      wp.atomic_add(adj_cdof_out, worldid, dofid, moment_bar * sum2_bar)  # kernel_analyzer: ignore[atomic]


def transmission_backward(m: Model, d: Data, d_bwd: Data, bc: BackwardContext):
  """Adds the residual VJPs of ball, free, site and slider-crank transmissions to bc.res_qpos."""
  if not m.nactuator:
    return
  flags = transmission_flags(m)
  if not (flags.quaternion or flags.site):
    return
  if (m.opt.disableflags & DisableBit.ACTUATION) and not bc.sensor_actuator_cotangent:
    return  # no force, and no sensor reads the transmissions
  for array in (bc.trn_adj_xipos, bc.trn_adj_xiquat, bc.trn_adj_cdof, bc.trn_adj_subtree_com):
    array.zero_()
  wp.launch(
    _transmission_vjp,
    dim=(d_bwd.nworld, m.nactuator),
    inputs=[
      m.body_rootid,
      m.body_ipos,
      m.body_iquat,
      m.jnt_type,
      m.jnt_qposadr,
      m.site_bodyid,
      m.site_pos,
      m.site_quat,
      m.actuator_trntype,
      m.actuator_trnid,
      m.actuator_cranklength,
      m.actuator_gear,
      m.body_isdofancestor,
      d.qpos,
      d_bwd.xipos,
      d_bwd.xiquat,
      d_bwd.subtree_com,
      d_bwd.cdof,
      d_bwd.moment_rownnz,
      d_bwd.moment_rowadr,
      d_bwd.moment_colind,
      bc.trn_adj_length,
      bc.trn_adj_moment,
    ],
    outputs=[bc.res_qpos, bc.trn_adj_xipos, bc.trn_adj_xiquat, bc.trn_adj_cdof, bc.trn_adj_subtree_com],
  )
  if flags.site:
    smooth_kinematics_adjoint.kinematics_qpos_vjp(
      m,
      d_bwd,
      d.qpos,
      bc.trn_adj_xipos,
      bc.trn_adj_xiquat,
      bc.trn_adj_cdof,
      bc.trn_adj_subtree_com,
      bc.smooth_ceff,
      bc.smooth_res_dof,
      bc.res_qpos,
    )


@wp.func
def _gravcomp_contract(pos: wp.vec3, com: wp.vec3, chain: wp.spatial_vector, force: wp.vec3):
  """Returns force . (J chain) at a body COM: its share of chain . qfrc_gravcomp."""
  return wp.dot(force, equality_adjoint._point_motion(chain, pos - com))


@wp.func
def _gravcomp_dropped(
  # Model:
  jnt_actfrclimited: wp.array[bool],
  jnt_actgravcomp: wp.array[int],
  jnt_actfrcrange: wp.array2d[wp.vec2],
  dof_jntid: wp.array[int],
  # Data in:
  qfrc_actuator_in: wp.array2d[float],
  # In:
  worldid: int,
  dofid: int,
  actuation: bool,
) -> bool:
  """Whether a DOF's gravcomp force goes to an actuator that is off or clamps it."""
  if not jnt_actgravcomp[dof_jntid[dofid]]:
    return False
  if not actuation:
    return True
  return smooth_adjoint._dof_actuator_force_clamped(
    jnt_actfrclimited, jnt_actfrcrange, dof_jntid, qfrc_actuator_in, worldid, dofid
  )


@wp.func
def _gravcomp_selected(
  # Model:
  jnt_actfrclimited: wp.array[bool],
  jnt_actgravcomp: wp.array[int],
  jnt_actfrcrange: wp.array2d[wp.vec2],
  dof_jntid: wp.array[int],
  # Data in:
  qfrc_actuator_in: wp.array2d[float],
  # In:
  worldid: int,
  dofid: int,
  actuation: bool,
  kept: bool,
) -> bool:
  """Whether a DOF's gravcomp force is dropped, or with kept, held in its qfrc_actuator."""
  dropped = _gravcomp_dropped(
    jnt_actfrclimited, jnt_actgravcomp, jnt_actfrcrange, dof_jntid, qfrc_actuator_in, worldid, dofid, actuation
  )
  if kept:
    return bool(jnt_actgravcomp[dof_jntid[dofid]]) and not dropped
  return dropped


@wp.kernel
def _actuator_gravcomp_vjp(
  # Model:
  opt_gravity: wp.array[wp.vec3],
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_mass: wp.array2d[float],
  body_gravcomp: wp.array2d[float],
  jnt_actfrclimited: wp.array[bool],
  jnt_actgravcomp: wp.array[int],
  jnt_actfrcrange: wp.array2d[wp.vec2],
  dof_jntid: wp.array[int],
  dof_parentid: wp.array[int],
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  qfrc_actuator_in: wp.array2d[float],
  # In:
  lam: wp.array2d[float],
  actuation: bool,
  kept: bool,
  # Out:
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  res_body_mass_out: wp.array2d[float],
):
  """Contracts lam with qfrc_gravcomp on DOFs whose gravcomp the forward drops.

  With kept, it takes instead the DOFs whose qfrc_actuator holds it.
  """
  worldid, bodyid = wp.tid()
  gravcomp = body_gravcomp[worldid % body_gravcomp.shape[0], bodyid]
  if gravcomp == 0.0:
    return
  weld = body_weldid[bodyid]
  last = int(-1)
  if weld > 0:
    last = body_dofadr[weld] + body_dofnum[weld] - 1
  # lam over the body's ancestor DOFs whose gravcomp force the forward drops.
  chain = wp.spatial_vector()
  dropped = bool(False)
  dofid = last
  while dofid >= 0:
    if _gravcomp_selected(
      jnt_actfrclimited, jnt_actgravcomp, jnt_actfrcrange, dof_jntid, qfrc_actuator_in, worldid, dofid, actuation, kept
    ):
      chain += lam[worldid, dofid] * cdof_in[worldid, dofid]
      dropped = True
    dofid = dof_parentid[dofid]
  if not dropped:
    return
  scale = -gravcomp * opt_gravity[worldid % opt_gravity.shape[0]]
  force = body_mass[worldid % body_mass.shape[0], bodyid] * scale
  root = body_rootid[bodyid]
  pos_bar, com_bar, chain_bar, force_bar = wp.grad(_gravcomp_contract)(
    xipos_in[worldid, bodyid], subtree_com_in[worldid, root], chain, force
  )
  wp.atomic_add(adj_xipos_out, worldid, bodyid, pos_bar)  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_subtree_com_out, worldid, root, com_bar)  # kernel_analyzer: ignore[atomic]
  if res_body_mass_out:
    wp.atomic_add(
      res_body_mass_out, worldid % res_body_mass_out.shape[0], bodyid, wp.dot(force_bar, scale)
    )  # kernel_analyzer: ignore[atomic]
  dofid = last
  while dofid >= 0:
    if _gravcomp_selected(
      jnt_actfrclimited, jnt_actgravcomp, jnt_actfrcrange, dof_jntid, qfrc_actuator_in, worldid, dofid, actuation, kept
    ):
      wp.atomic_add(adj_cdof_out, worldid, dofid, lam[worldid, dofid] * chain_bar)  # kernel_analyzer: ignore[atomic]
    dofid = dof_parentid[dofid]


def _gravcomp_active(m: Model) -> bool:
  """Whether any joint takes gravity compensation through its actuators."""
  if m.opt.disableflags & DisableBit.GRAVITY:
    return False
  if (m.opt.disableflags & (DisableBit.SPRING | DisableBit.DAMPER)) == (DisableBit.SPRING | DisableBit.DAMPER):
    return False  # no gravity compensation at all
  return transmission_flags(m).gravcomp


def _launch_gravcomp_vjp(
  m: Model,
  d_bwd: Data,
  weight: wp.array,
  kept: bool,
  adj_xipos: wp.array,
  adj_cdof: wp.array,
  adj_subtree_com: wp.array,
  res_body_mass: wp.array | None,
):
  """Launches _actuator_gravcomp_vjp with the DOF weights weight, in residual or kept mode."""
  actuation = bool(m.nactuator) and not (m.opt.disableflags & DisableBit.ACTUATION)
  wp.launch(
    _actuator_gravcomp_vjp,
    dim=(d_bwd.nworld, m.nbody),
    inputs=[
      m.opt.gravity,
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_mass,
      m.body_gravcomp,
      m.jnt_actfrclimited,
      m.jnt_actgravcomp,
      m.jnt_actfrcrange,
      m.dof_jntid,
      m.dof_parentid,
      d_bwd.xipos,
      d_bwd.subtree_com,
      d_bwd.cdof,
      d_bwd.qfrc_actuator,
      weight,
      actuation,
      kept,
    ],
    outputs=[adj_xipos, adj_cdof, adj_subtree_com, res_body_mass],
  )


def actuator_gravcomp_backward(m: Model, d: Data, d_bwd: Data, lam: wp.array, bc: BackwardContext):
  """Removes gravcomp forces the forward routes to an off or clamped actuator from bc.res_qpos.

  rne_backward folds gravity compensation into each body's gravity, which applies it to every
  DOF. Joints with actuatorgravcomp take it through qfrc_actuator instead, where it is lost when
  actuation is off and frozen when the joint's actuator force clamps; this adds back
  d(lam . qfrc_gravcomp) on those DOFs.
  """
  if not _gravcomp_active(m):
    return
  for array in (bc.trn_adj_xipos, bc.trn_adj_xiquat, bc.trn_adj_cdof, bc.trn_adj_subtree_com):
    array.zero_()
  _launch_gravcomp_vjp(
    m,
    d_bwd,
    lam,
    False,
    bc.trn_adj_xipos,
    bc.trn_adj_cdof,
    bc.trn_adj_subtree_com,
    bc.res_body_mass if m.body_mass.requires_grad else None,
  )
  # The compensation acts at the COMs, which body_ipos and body_iquat place.
  model_adjoint.inertial_frame_vjp(m, d_bwd, bc.trn_adj_xipos, bc.trn_adj_xiquat, bc)
  smooth_kinematics_adjoint.kinematics_qpos_vjp(
    m,
    d_bwd,
    d.qpos,
    bc.trn_adj_xipos,
    bc.trn_adj_xiquat,
    bc.trn_adj_cdof,
    bc.trn_adj_subtree_com,
    bc.smooth_ceff,
    bc.smooth_res_dof,
    bc.res_qpos,
  )
  if m.nmocap and (d.mocap_pos.grad is not None or d.mocap_quat.grad is not None):
    # Bodies on mocap bodies move with the mocap inputs, which kinematics_qpos_vjp holds fixed.
    smooth_kinematics_adjoint.kinematics_mocap_backward(
      m,
      d_bwd,
      bc,
      adj_xipos=bc.trn_adj_xipos,
      adj_xiquat=bc.trn_adj_xiquat,
      adj_subtree_com=bc.trn_adj_subtree_com,
      adj_cdof=bc.trn_adj_cdof,
    )


def joint_actuator_gravcomp_backward(m: Model, d_bwd: Data, qfrc_actuator_bar: wp.array, bc: BackwardContext):
  """Adds the gravcomp part of a qfrc_actuator cotangent on actuatorgravcomp joints.

  The cotangent goes to the sensor's bc.adj_xipos, bc.adj_cdof and bc.adj_subtree_com.
  """
  if not _gravcomp_active(m):
    return
  _launch_gravcomp_vjp(m, d_bwd, qfrc_actuator_bar, True, bc.adj_xipos, bc.adj_cdof, bc.adj_subtree_com, None)
