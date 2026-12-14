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
"""Residual reverse of connect and weld equality constraints.

These constraints' rows couple through their impedance, which depends on the norm of the whole
position (and weld orientation) error, and their Jacobians are differences of two frame
Jacobians, so each constraint is contracted as a whole. The contraction rebuilds the frames, the
Jacobian products with lam, qacc and qvel (as chain sums of cdof), and J_dot @ qvel (as chain
sums of cdof_dot) from body inertial frames, root subtree COMs and those sums, then scatters
their cotangents to cdof, cdof_dot, cvel, qvel, the poses and the solver parameters.
"""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import constraint
from mujoco.mjx.third_party.mujoco_warp._src import constraint_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import smooth_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import smooth_kinematics_adjoint
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import ConstraintType
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import IntegratorType
from mujoco.mjx.third_party.mujoco_warp._src.types import JointType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import ObjType
from mujoco.mjx.third_party.mujoco_warp._src.types import vec5
from mujoco.mjx.third_party.mujoco_warp._src.types import vec6
from mujoco.mjx.third_party.mujoco_warp._src.types import vec12

wp.set_module_options({"enable_backward": False})


@wp.func
def _point_motion(motion: wp.spatial_vector, offset: wp.vec3) -> wp.vec3:
  """Linear part of a com-based spatial motion at an offset from the COM."""
  return wp.spatial_bottom(motion) + wp.cross(wp.spatial_top(motion), offset)


@wp.func
def _point_bias(velocity: wp.spatial_vector, cdof_dot_sum: wp.spatial_vector, offset: wp.vec3) -> wp.vec3:
  """J_dot @ qvel at a point, as support.jac_dot_dof summed over the chain."""
  point_velocity = wp.spatial_bottom(velocity) - wp.cross(offset, wp.spatial_top(velocity))
  return _point_motion(cdof_dot_sum, offset) + wp.cross(wp.spatial_top(velocity), point_velocity)


@wp.func
def _imag(q: wp.quat) -> wp.vec3:
  return wp.vec3(q[1], q[2], q[3])


@wp.func
def _rotation_rows(q2_inv: wp.quat, q1: wp.quat, motion1: wp.spatial_vector, motion2: wp.spatial_vector, torquescale: float):
  """Weld rotation rows of a Jacobian product: 0.5 * imag(q2^-1 (0, ts * dw) q1)."""
  angular = (wp.spatial_top(motion1) - wp.spatial_top(motion2)) * torquescale
  return 0.5 * _imag(math.mul_quat(math.quat_mul_axis(q2_inv, angular), q1))


@wp.func
def _frame_contract(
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
  lam1: wp.spatial_vector,
  lam2: wp.spatial_vector,
  acc1: wp.spatial_vector,
  acc2: wp.spatial_vector,
  vel1: wp.spatial_vector,
  vel2: wp.spatial_vector,
  bias1: wp.spatial_vector,
  bias2: wp.spatial_vector,
  solref: wp.vec2,
  solimp: vec5,
  invweight_pos: float,
  invweight_rot: float,
  torquescale: float,
  timestep: float,
  disableflags: int,
  nrow: int,
  weld: bool,
  force_bar: vec6,
  is_discrete: bool,
  regularization: vec6,
):
  """Returns -(J lam + force_bar) . f for a connect or weld, as constraint._equality_* build it.

  Under the discrete integrator, the rows take the discrete D and aref, each D scaled by its
  entry of regularization, regularize_constraint's factor, held fixed.

  posN and quatN are body inertial frames; local_posN and local_quatN place the constraint
  frame (anchor, and for welds its orientation) in them.
  """
  frame_pos1 = pos1 + math.rot_vec_quat(local_pos1, quat1)
  frame_pos2 = pos2 + math.rot_vec_quat(local_pos2, quat2)
  frame_quat1 = math.mul_quat(quat1, local_quat1)
  frame_quat2 = math.mul_quat(quat2, local_quat2)
  frame_quat2_inv = math.quat_inv(frame_quat2)
  offset1 = frame_pos1 - com1
  offset2 = frame_pos2 - com2
  error = frame_pos1 - frame_pos2
  error_rot = wp.vec3(0.0)
  if weld:
    error_rot = _imag(math.mul_quat(frame_quat2_inv, frame_quat1)) * torquescale
  # A branch, not wp.where: sqrt's adjoint at 0 is NaN even with the zero cotangent the impedance
  # gives there.
  violation_sq = wp.length_sq(error) + wp.length_sq(error_rot)
  violation = float(0.0)
  if violation_sq > 0.0:
    violation = wp.sqrt(violation_sq)
  kbimp = constraint._contact_kbimp(disableflags, timestep, solref, solimp, violation, is_discrete)
  k, b, imp = kbimp[0], kbimp[1], kbimp[2]
  # Discrete rows: aref = (-k imp pos - (b + h k imp) vel - J_dot qvel) / f, as constraint._efc_row.
  scale = float(1.0)
  D = float(0.0)
  D_rot = float(0.0)
  if is_discrete:
    D = constraint_adjoint._discrete_coefficients(disableflags, timestep, solref, k, b, imp, invweight_pos, False)[0]
    D_rot = constraint_adjoint._discrete_coefficients(disableflags, timestep, solref, k, b, imp, invweight_rot, False)[0]
    scale = 1.0 / (1.0 + timestep * b + timestep * timestep * k * imp)
    b = b + timestep * k * imp
  else:
    D = constraint._efc_D(invweight_pos, imp)
    D_rot = constraint._efc_D(invweight_rot, imp)

  # Translation rows.
  velocity = _point_motion(vel1, offset1) - _point_motion(vel2, offset2)
  bias = _point_bias(vel1, bias1, offset1) - _point_bias(vel2, bias2, offset2)
  aref = (-k * imp * error - b * velocity - bias) * scale
  jaref = _point_motion(acc1, offset1) - _point_motion(acc2, offset2) - aref
  z = _point_motion(lam1, offset1) - _point_motion(lam2, offset2)
  phi = float(0.0)
  for i in range(3):
    if i < nrow:
      # Equality rows stay quadratic: f = -D * Jaref.
      phi += (z[i] + force_bar[i]) * D * regularization[i] * jaref[i]

  if weld:
    velocity_rot = _rotation_rows(frame_quat2_inv, frame_quat1, vel1, vel2, torquescale)
    # Rotational J_dot @ qvel, the three quaternion-derivative terms of _equality_weld.
    omega1, omega2 = wp.spatial_top(vel1), wp.spatial_top(vel2)
    domega = omega1 - omega2
    omega1_q = wp.quat(0.0, omega1[0], omega1[1], omega1[2])
    omega2_q = wp.quat(0.0, omega2[0], omega2[1], omega2[2])
    domega_q = wp.quat(0.0, domega[0], domega[1], domega[2])
    qdot0r = math.mul_quat(omega1_q, frame_quat1) * 0.5
    qdot1 = math.mul_quat(omega2_q, frame_quat2) * 0.5
    bias_rot0 = wp.spatial_top(bias1) - wp.spatial_top(bias2)
    term1 = math.mul_quat(math.mul_quat(math.quat_inv(qdot1), domega_q), frame_quat1)
    term2 = math.mul_quat(math.mul_quat(frame_quat2_inv, wp.quat(0.0, bias_rot0[0], bias_rot0[1], bias_rot0[2])), frame_quat1)
    term3 = math.mul_quat(math.mul_quat(frame_quat2_inv, domega_q), qdot0r)
    bias_rot = (_imag(term1) + _imag(term2) + _imag(term3)) * 0.5 * torquescale
    aref_rot = (-k * imp * error_rot - b * velocity_rot - bias_rot) * scale
    jaref_rot = _rotation_rows(frame_quat2_inv, frame_quat1, acc1, acc2, torquescale) - aref_rot
    z_rot = _rotation_rows(frame_quat2_inv, frame_quat1, lam1, lam2, torquescale)
    for i in range(3):
      if 3 + i < nrow:
        phi += (z_rot[i] + force_bar[3 + i]) * D_rot * regularization[3 + i] * jaref_rot[i]
  return phi


@wp.func
def _frame_local(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  # In:
  worldid: int,
  is_site: bool,
  objid: int,
  anchor: wp.vec3,
  orientation: wp.quat,
):
  """Returns a constraint frame's body and its pose in that body's inertial frame.

  For bodies, anchor and orientation are in the body frame; sites use their own frame.
  """
  body = objid
  local_pos = anchor
  local_quat = orientation
  if is_site:
    body = site_bodyid[objid]
    local_pos = site_pos[worldid % site_pos.shape[0], objid]
    local_quat = site_quat[worldid % site_quat.shape[0], objid]
  inverse = math.quat_inv(body_iquat[worldid % body_iquat.shape[0], body])
  ipos = body_ipos[worldid % body_ipos.shape[0], body]
  return body, math.rot_vec_quat(local_pos - ipos, inverse), math.mul_quat(inverse, local_quat)


@wp.func
def _chain_sums(
  # Model:
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  jnt_type: wp.array[int],
  jnt_dofadr: wp.array[int],
  dof_bodyid: wp.array[int],
  dof_jntid: wp.array[int],
  dof_parentid: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  cdof_in: wp.array2d[wp.spatial_vector],
  cvel_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  worldid: int,
  body: int,
):
  """Sums cdof * lam, cdof * qacc and cdof_dot * qvel over a body's dof chain."""
  lam_sum, acc_sum, bias_sum = wp.spatial_vector(), wp.spatial_vector(), wp.spatial_vector()
  weld = body_weldid[body]
  dof = body_dofadr[weld] + body_dofnum[weld] - 1
  while dof >= 0:
    cdof = cdof_in[worldid, dof]
    lam_sum += cdof * lam[worldid, dof]
    acc_sum += cdof * qacc_in[worldid, dof]
    bias_sum += (
      _dof_dot(jnt_type, jnt_dofadr, dof_bodyid, dof_jntid, cdof_in, cvel_in, cdof_dot_in, worldid, dof) * qvel_in[worldid, dof]
    )
    dof = dof_parentid[dof]
  return lam_sum, acc_sum, bias_sum


@wp.func
def _rotational_dof(jnt_type: wp.array[int], jnt_dofadr: wp.array[int], dof_jntid: wp.array[int], dof: int) -> bool:
  """Ball and free-rotation dofs take cdof_dot from their own body's cvel in jac_dot_dof."""
  joint = dof_jntid[dof]
  return jnt_type[joint] == JointType.BALL or (jnt_type[joint] == JointType.FREE and dof >= jnt_dofadr[joint] + 3)


@wp.func
def _dof_dot(
  # Model:
  jnt_type: wp.array[int],
  jnt_dofadr: wp.array[int],
  dof_bodyid: wp.array[int],
  dof_jntid: wp.array[int],
  # Data in:
  cdof_in: wp.array2d[wp.spatial_vector],
  cvel_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  # In:
  worldid: int,
  dof: int,
) -> wp.spatial_vector:
  if _rotational_dof(jnt_type, jnt_dofadr, dof_jntid, dof):
    return math.motion_cross(cvel_in[worldid, dof_bodyid[dof]], cdof_in[worldid, dof])
  return cdof_dot_in[worldid, dof]


@wp.func
def _motion_cross_contract(velocity: wp.spatial_vector, axis: wp.spatial_vector, bar: wp.spatial_vector):
  return wp.dot(math.motion_cross(velocity, axis), bar)


@wp.func
def _scatter_chain(
  # Model:
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  jnt_type: wp.array[int],
  jnt_dofadr: wp.array[int],
  dof_bodyid: wp.array[int],
  dof_jntid: wp.array[int],
  dof_parentid: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  cdof_in: wp.array2d[wp.spatial_vector],
  cvel_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  worldid: int,
  body: int,
  lam_bar: wp.spatial_vector,
  acc_bar: wp.spatial_vector,
  bias_bar: wp.spatial_vector,
  # Out:
  res_qvel_out: wp.array2d[float],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_cdof_dot_out: wp.array2d[wp.spatial_vector],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
):
  """Scatters cotangents of _chain_sums onto cdof, cdof_dot, cvel and qvel."""
  weld = body_weldid[body]
  dof = body_dofadr[weld] + body_dofnum[weld] - 1
  while dof >= 0:
    qvel = qvel_in[worldid, dof]
    cdof_bar = lam[worldid, dof] * lam_bar + qacc_in[worldid, dof] * acc_bar
    dof_dot = _dof_dot(jnt_type, jnt_dofadr, dof_bodyid, dof_jntid, cdof_in, cvel_in, cdof_dot_in, worldid, dof)
    wp.atomic_add(res_qvel_out, worldid, dof, wp.dot(dof_dot, bias_bar))  # kernel_analyzer: ignore[atomic]
    if _rotational_dof(jnt_type, jnt_dofadr, dof_jntid, dof):
      cross = wp.grad(_motion_cross_contract)(cvel_in[worldid, dof_bodyid[dof]], cdof_in[worldid, dof], qvel * bias_bar)
      wp.atomic_add(adj_cvel_out, worldid, dof_bodyid[dof], cross[0])  # kernel_analyzer: ignore[atomic]
      cdof_bar += cross[1]
    else:
      wp.atomic_add(adj_cdof_dot_out, worldid, dof, qvel * bias_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_cdof_out, worldid, dof, cdof_bar)  # kernel_analyzer: ignore[atomic]
    dof = dof_parentid[dof]


@wp.func
def _frame_residual(
  # Model:
  nsite: int,
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  body_invweight0: wp.array2d[wp.vec2],
  jnt_type: wp.array[int],
  jnt_dofadr: wp.array[int],
  dof_bodyid: wp.array[int],
  dof_jntid: wp.array[int],
  dof_parentid: wp.array[int],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  eq_obj1id: wp.array[int],
  eq_obj2id: wp.array[int],
  eq_objtype: wp.array[int],
  eq_solref: wp.array2d[wp.vec2],
  eq_solimp: wp.array2d[vec5],
  eq_data: wp.array2d[vec12],
  # Data in:
  ne_in: wp.array[int],
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  cvel_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  efc_type_in: wp.array2d[int],
  efc_id_in: wp.array2d[int],
  efc_pos_in: wp.array2d[float],
  efc_D_in: wp.array2d[float],
  # In:
  is_discrete: bool,
  lam: wp.array2d[float],
  force_bar_in: wp.array2d[float],
  worldid: int,
  eqid: int,
  weld: bool,
  # Out:
  res_qvel_out: wp.array2d[float],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_cdof_dot_out: wp.array2d[wp.spatial_vector],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  res_eq_solref_out: wp.array2d[wp.vec2],
  res_eq_solimp_out: wp.array2d[vec5],
):
  """Contracts one connect or weld constraint and scatters its residual cotangents."""
  # Equality rows come first; an inactive constraint has none.
  row = int(-1)
  for r in range(ne_in[worldid]):
    if row < 0 and efc_type_in[worldid, r] == ConstraintType.EQUALITY and efc_id_in[worldid, r] == eqid:
      row = r
  if row < 0:
    return
  nrow = wp.min(wp.where(weld, 6, 3), efc_type_in.shape[1] - row)
  force_bar = vec6(0.0)
  if force_bar_in:
    for i in range(6):
      if i < nrow:
        force_bar[i] = force_bar_in[worldid, row + i]

  data = eq_data[worldid % eq_data.shape[0], eqid]
  is_site = nsite > 0 and eq_objtype[eqid] == ObjType.SITE
  anchor1 = wp.vec3(data[0], data[1], data[2])
  anchor2 = wp.vec3(data[3], data[4], data[5])
  identity = wp.quat(1.0, 0.0, 0.0, 0.0)
  frame_anchor1, frame_quat1, frame_anchor2 = anchor1, identity, anchor2
  if weld:
    # A weld places anchor2 and relpose on body1, and anchor1 on body2.
    frame_anchor1, frame_quat1, frame_anchor2 = anchor2, wp.quat(data[6], data[7], data[8], data[9]), anchor1
  body1, local_pos1, local_quat1 = _frame_local(
    body_ipos, body_iquat, site_bodyid, site_pos, site_quat, worldid, is_site, eq_obj1id[eqid], frame_anchor1, frame_quat1
  )
  body2, local_pos2, local_quat2 = _frame_local(
    body_ipos, body_iquat, site_bodyid, site_pos, site_quat, worldid, is_site, eq_obj2id[eqid], frame_anchor2, identity
  )
  root1, root2 = body_rootid[body1], body_rootid[body2]
  lam1, acc1, bias1 = _chain_sums(
    body_weldid,
    body_dofnum,
    body_dofadr,
    jnt_type,
    jnt_dofadr,
    dof_bodyid,
    dof_jntid,
    dof_parentid,
    qvel_in,
    qacc_in,
    cdof_in,
    cvel_in,
    cdof_dot_in,
    lam,
    worldid,
    body1,
  )
  lam2, acc2, bias2 = _chain_sums(
    body_weldid,
    body_dofnum,
    body_dofadr,
    jnt_type,
    jnt_dofadr,
    dof_bodyid,
    dof_jntid,
    dof_parentid,
    qvel_in,
    qacc_in,
    cdof_in,
    cvel_in,
    cdof_dot_in,
    lam,
    worldid,
    body2,
  )
  model_worldid = worldid % body_invweight0.shape[0]
  invweight1 = body_invweight0[model_worldid, body1]
  invweight2 = body_invweight0[model_worldid, body2]
  invweight_pos = invweight1[0] + invweight2[0]
  invweight_rot = invweight1[1] + invweight2[1]
  dt = opt_timestep[worldid % opt_timestep.shape[0]]
  solref = eq_solref[worldid % eq_solref.shape[0], eqid]
  solimp = eq_solimp[worldid % eq_solimp.shape[0], eqid]
  regularization = vec6(1.0)
  if is_discrete:
    # regularize_constraint's per-row factor: the stored D over the row's discrete D.
    violation = float(0.0)
    for i in range(6):
      if i < nrow:
        violation += efc_pos_in[worldid, row + i] * efc_pos_in[worldid, row + i]
    kbimp = constraint._contact_kbimp(opt_disableflags, dt, solref, solimp, wp.sqrt(violation), True)
    for i in range(6):
      if i < nrow:
        D = constraint_adjoint._discrete_coefficients(
          opt_disableflags, dt, solref, kbimp[0], kbimp[1], kbimp[2], wp.where(i < 3, invweight_pos, invweight_rot), False
        )[0]
        regularization[i] = efc_D_in[worldid, row + i] / D
  grads = wp.grad(_frame_contract)(
    xipos_in[worldid, body1],
    xiquat_in[worldid, body1],
    local_pos1,
    local_quat1,
    xipos_in[worldid, body2],
    xiquat_in[worldid, body2],
    local_pos2,
    local_quat2,
    subtree_com_in[worldid, root1],
    subtree_com_in[worldid, root2],
    lam1,
    lam2,
    acc1,
    acc2,
    cvel_in[worldid, body1],
    cvel_in[worldid, body2],
    bias1,
    bias2,
    solref,
    solimp,
    invweight_pos,
    invweight_rot,
    data[10],
    dt,
    opt_disableflags,
    nrow,
    weld,
    force_bar,
    is_discrete,
    regularization,
  )
  wp.atomic_add(adj_xipos_out, worldid, body1, grads[0])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xiquat_out, worldid, body1, grads[1])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xipos_out, worldid, body2, grads[4])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xiquat_out, worldid, body2, grads[5])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_subtree_com_out, worldid, root1, grads[8])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_subtree_com_out, worldid, root2, grads[9])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_cvel_out, worldid, body1, grads[14])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_cvel_out, worldid, body2, grads[15])  # kernel_analyzer: ignore[atomic]
  if res_eq_solref_out:
    wp.atomic_add(res_eq_solref_out, worldid % eq_solref.shape[0], eqid, grads[18])  # kernel_analyzer: ignore[atomic]
  if res_eq_solimp_out:
    wp.atomic_add(res_eq_solimp_out, worldid % eq_solimp.shape[0], eqid, grads[19])  # kernel_analyzer: ignore[atomic]
  _scatter_chain(
    body_weldid,
    body_dofnum,
    body_dofadr,
    jnt_type,
    jnt_dofadr,
    dof_bodyid,
    dof_jntid,
    dof_parentid,
    qvel_in,
    qacc_in,
    cdof_in,
    cvel_in,
    cdof_dot_in,
    lam,
    worldid,
    body1,
    grads[10],
    grads[12],
    grads[16],
    res_qvel_out,
    adj_cdof_out,
    adj_cdof_dot_out,
    adj_cvel_out,
  )
  _scatter_chain(
    body_weldid,
    body_dofnum,
    body_dofadr,
    jnt_type,
    jnt_dofadr,
    dof_bodyid,
    dof_jntid,
    dof_parentid,
    qvel_in,
    qacc_in,
    cdof_in,
    cvel_in,
    cdof_dot_in,
    lam,
    worldid,
    body2,
    grads[11],
    grads[13],
    grads[17],
    res_qvel_out,
    adj_cdof_out,
    adj_cdof_dot_out,
    adj_cvel_out,
  )


@wp.kernel
def _connect_residual(
  # Model:
  nsite: int,
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  body_invweight0: wp.array2d[wp.vec2],
  jnt_type: wp.array[int],
  jnt_dofadr: wp.array[int],
  dof_bodyid: wp.array[int],
  dof_jntid: wp.array[int],
  dof_parentid: wp.array[int],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  eq_obj1id: wp.array[int],
  eq_obj2id: wp.array[int],
  eq_objtype: wp.array[int],
  eq_solref: wp.array2d[wp.vec2],
  eq_solimp: wp.array2d[vec5],
  eq_data: wp.array2d[vec12],
  eq_connect_adr: wp.array[int],
  # Data in:
  ne_in: wp.array[int],
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  cvel_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  efc_type_in: wp.array2d[int],
  efc_id_in: wp.array2d[int],
  efc_pos_in: wp.array2d[float],
  efc_D_in: wp.array2d[float],
  # In:
  is_discrete: bool,
  lam: wp.array2d[float],
  force_bar_in: wp.array2d[float],
  # Out:
  res_qvel_out: wp.array2d[float],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_cdof_dot_out: wp.array2d[wp.spatial_vector],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  res_eq_solref_out: wp.array2d[wp.vec2],
  res_eq_solimp_out: wp.array2d[vec5],
):
  worldid, index = wp.tid()
  _frame_residual(
    nsite,
    opt_timestep,
    opt_disableflags,
    body_rootid,
    body_weldid,
    body_dofnum,
    body_dofadr,
    body_ipos,
    body_iquat,
    body_invweight0,
    jnt_type,
    jnt_dofadr,
    dof_bodyid,
    dof_jntid,
    dof_parentid,
    site_bodyid,
    site_pos,
    site_quat,
    eq_obj1id,
    eq_obj2id,
    eq_objtype,
    eq_solref,
    eq_solimp,
    eq_data,
    ne_in,
    qvel_in,
    qacc_in,
    xipos_in,
    xiquat_in,
    subtree_com_in,
    cdof_in,
    cvel_in,
    cdof_dot_in,
    efc_type_in,
    efc_id_in,
    efc_pos_in,
    efc_D_in,
    is_discrete,
    lam,
    force_bar_in,
    worldid,
    eq_connect_adr[index],
    False,
    res_qvel_out,
    adj_cdof_out,
    adj_cdof_dot_out,
    adj_cvel_out,
    adj_xipos_out,
    adj_xiquat_out,
    adj_subtree_com_out,
    res_eq_solref_out,
    res_eq_solimp_out,
  )


@wp.kernel
def _weld_residual(
  # Model:
  nsite: int,
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  body_invweight0: wp.array2d[wp.vec2],
  jnt_type: wp.array[int],
  jnt_dofadr: wp.array[int],
  dof_bodyid: wp.array[int],
  dof_jntid: wp.array[int],
  dof_parentid: wp.array[int],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  eq_obj1id: wp.array[int],
  eq_obj2id: wp.array[int],
  eq_objtype: wp.array[int],
  eq_solref: wp.array2d[wp.vec2],
  eq_solimp: wp.array2d[vec5],
  eq_data: wp.array2d[vec12],
  eq_wld_adr: wp.array[int],
  # Data in:
  ne_in: wp.array[int],
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  cvel_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  efc_type_in: wp.array2d[int],
  efc_id_in: wp.array2d[int],
  efc_pos_in: wp.array2d[float],
  efc_D_in: wp.array2d[float],
  # In:
  is_discrete: bool,
  lam: wp.array2d[float],
  force_bar_in: wp.array2d[float],
  # Out:
  res_qvel_out: wp.array2d[float],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_cdof_dot_out: wp.array2d[wp.spatial_vector],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  res_eq_solref_out: wp.array2d[wp.vec2],
  res_eq_solimp_out: wp.array2d[vec5],
):
  worldid, index = wp.tid()
  _frame_residual(
    nsite,
    opt_timestep,
    opt_disableflags,
    body_rootid,
    body_weldid,
    body_dofnum,
    body_dofadr,
    body_ipos,
    body_iquat,
    body_invweight0,
    jnt_type,
    jnt_dofadr,
    dof_bodyid,
    dof_jntid,
    dof_parentid,
    site_bodyid,
    site_pos,
    site_quat,
    eq_obj1id,
    eq_obj2id,
    eq_objtype,
    eq_solref,
    eq_solimp,
    eq_data,
    ne_in,
    qvel_in,
    qacc_in,
    xipos_in,
    xiquat_in,
    subtree_com_in,
    cdof_in,
    cvel_in,
    cdof_dot_in,
    efc_type_in,
    efc_id_in,
    efc_pos_in,
    efc_D_in,
    is_discrete,
    lam,
    force_bar_in,
    worldid,
    eq_wld_adr[index],
    True,
    res_qvel_out,
    adj_cdof_out,
    adj_cdof_dot_out,
    adj_cvel_out,
    adj_xipos_out,
    adj_xiquat_out,
    adj_subtree_com_out,
    res_eq_solref_out,
    res_eq_solimp_out,
  )


def frame_backward(m: Model, d: Data, d_bwd: Data, lam: wp.array, res_qpos: wp.array, res_qvel: wp.array, bc: BackwardContext):
  """Adds the connect and weld constraints' residual VJPs to res_qpos and res_qvel."""
  if not (m.eq_connect_adr.size or m.eq_wld_adr.size):
    return
  zero_frame_scratch(bc)
  for kernel, adr in ((_connect_residual, m.eq_connect_adr), (_weld_residual, m.eq_wld_adr)):
    wp.launch(
      kernel,
      dim=(d_bwd.nworld, adr.size),
      inputs=[
        m.nsite,
        m.opt.timestep,
        m.opt.disableflags,
        m.body_rootid,
        m.body_weldid,
        m.body_dofnum,
        m.body_dofadr,
        m.body_ipos,
        m.body_iquat,
        m.body_invweight0,
        m.jnt_type,
        m.jnt_dofadr,
        m.dof_bodyid,
        m.dof_jntid,
        m.dof_parentid,
        m.site_bodyid,
        m.site_pos,
        m.site_quat,
        m.eq_obj1id,
        m.eq_obj2id,
        m.eq_objtype,
        m.eq_solref,
        m.eq_solimp,
        m.eq_data,
        adr,
        d_bwd.ne,
        d.qvel,
        d_bwd.qacc,
        d_bwd.xipos,
        d_bwd.xiquat,
        d_bwd.subtree_com,
        d_bwd.cdof,
        d_bwd.cvel,
        d_bwd.cdof_dot,
        d_bwd.efc.type,
        d_bwd.efc.id,
        d_bwd.efc.pos,
        d_bwd.efc.D,
        m.opt.integrator == IntegratorType.DISCRETE,
        lam,
        bc.sensor_adj_efc_force if bc.sensor_force_cotangent else None,
      ],
      outputs=[
        res_qvel,
        bc.frame_adj_cdof,
        bc.frame_adj_cdof_dot,
        bc.frame_adj_cvel,
        bc.frame_adj_xipos,
        bc.frame_adj_xiquat,
        bc.frame_adj_subtree_com,
        bc.res_eq_solref if m.eq_solref.requires_grad else None,
        bc.res_eq_solimp if m.eq_solimp.requires_grad else None,
      ],
    )
  frame_reverse(m, d, d_bwd, res_qpos, res_qvel, bc)


def zero_frame_scratch(bc: BackwardContext):
  """Clears the frame_adj_* cotangents that frame_reverse consumes."""
  for array in (
    bc.frame_adj_cdof,
    bc.frame_adj_cdof_dot,
    bc.frame_adj_cvel,
    bc.frame_adj_xipos,
    bc.frame_adj_xiquat,
    bc.frame_adj_subtree_com,
  ):
    array.zero_()


def frame_reverse(m: Model, d: Data, d_bwd: Data, res_qpos: wp.array, res_qvel: wp.array, bc: BackwardContext):
  """Maps frame_adj_* cotangents (cvel, cdof_dot, cdof, body frames, COMs) to qvel and qpos."""
  # Com-velocity reverse of cvel and cdof_dot, as smooth_adjoint.comvel_backward with this scratch.
  wp.launch(
    smooth_adjoint._comvel_vjp_local,
    dim=(d_bwd.nworld, m.nbody),
    inputs=[
      m.body_parentid,
      m.body_jntnum,
      m.body_jntadr,
      m.jnt_type,
      m.jnt_dofadr,
      d.qvel,
      d_bwd.cdof,
      d_bwd.cvel,
      bc.frame_adj_cdof_dot,
    ],
    outputs=[bc.smooth_h, bc.smooth_k, bc.smooth_H],
  )
  wp.launch(
    smooth_adjoint._comvel_W_sum,
    dim=(d_bwd.nworld, m.nbody),
    inputs=[m.body_subtreenum, bc.frame_adj_cvel, bc.smooth_H],
    outputs=[bc.smooth_W],
  )
  wp.launch(
    smooth_adjoint._comvel_vjp_samebody,
    dim=(d_bwd.nworld, m.nbody),
    inputs=[m.body_jntnum, m.body_jntadr, m.jnt_type, m.jnt_dofadr, d.qvel, d_bwd.cdof, bc.smooth_h, bc.smooth_k, bc.smooth_W],
    outputs=[res_qvel, bc.frame_adj_cdof],
  )
  smooth_kinematics_adjoint.kinematics_qpos_vjp(
    m,
    d_bwd,
    d.qpos,
    bc.frame_adj_xipos,
    bc.frame_adj_xiquat,
    bc.frame_adj_cdof,
    bc.frame_adj_subtree_com,
    bc.smooth_ceff,
    bc.smooth_res_dof,
    res_qpos,
  )
  if m.nmocap and (d.mocap_pos.grad is not None or d.mocap_quat.grad is not None):
    # Frames on mocap bodies move with the mocap inputs, which kinematics_qpos_vjp holds fixed.
    smooth_kinematics_adjoint.kinematics_mocap_backward(
      m,
      d_bwd,
      bc,
      adj_xipos=bc.frame_adj_xipos,
      adj_xiquat=bc.frame_adj_xiquat,
      adj_subtree_com=bc.frame_adj_subtree_com,
      adj_cdof=bc.frame_adj_cdof,
    )
