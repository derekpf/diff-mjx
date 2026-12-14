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
"""Residual reverse of passive fluid forces.

passive._fluid_force computes each body's fluid wrench from its inertial frame, COM velocity and
(for the ellipsoid model) its geoms' frames, and support.apply_ft applies it at the body COM, so
lam . qfrc_fluid is the wrench dotted with the body's Jacobian times lam: a chain sum of
lam * cdof over the body's ancestor DOFs. Each inertia-box body and each ellipsoid-model geom is
contracted separately, and the frame, cvel, cdof and root COM cotangents map to qvel and qpos
through equality_adjoint.frame_reverse.

With implicitfast or implicit the implicit matrix Q = M - dt * D includes D = J^T B J, B being
the fluid wrench's velocity Jacobian in the body (or geom) frame: with implicitfast symmetrized
except in a standalone free body's block, with implicit never. qacc = Q^-1 M a then contributes
dt * (J y)^T B (J a) for y = Q^-T adj_qacc, also a function of chain sums, which the contracts
add. The discrete integrator's metric adds the same term, symmetrized, with y its multipliers and
a = qacc; its ellipsoid B keeps the drag terms alone, each diagonal block projected onto its
dissipative (negative semidefinite) part.
"""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import derivative
from mujoco.mjx.third_party.mujoco_warp._src import equality_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import model_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import passive
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import IntegratorType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model

wp.set_module_options({"enable_backward": False})


@wp.func
def _wrench_contract(force: wp.vec3, torque: wp.vec3, pos: wp.vec3, com: wp.vec3, chain: wp.spatial_vector):
  """Returns -(lam . qfrc) of a wrench applied at a body COM, with chain = sum lam * cdof."""
  return -(wp.dot(force, equality_adjoint._point_motion(chain, pos - com)) + wp.dot(torque, wp.spatial_top(chain)))


@wp.func
def _local_motion(chain: wp.spatial_vector, offset: wp.vec3, rotT: wp.mat33) -> wp.spatial_vector:
  """Returns J chain at a point in a local frame, as (angular, linear)."""
  return wp.spatial_vector(rotT @ wp.spatial_top(chain), rotT @ equality_adjoint._point_motion(chain, offset))


@wp.func
def _abs(x: float) -> float:
  """wp.abs with the derivative 0, its central difference, at 0, where wp.abs's adjoint takes 1."""
  if x > 0.0:
    return x
  if x < 0.0:
    return -x
  return 0.0


@wp.func
def _dissipative(sym: wp.mat33) -> wp.mat33:
  """derivative._drag_dissipative of a symmetric matrix: its eigenvalues clamped to <= 0."""
  eigvec, eigval = wp.eig3(sym)
  if eigval[0] <= 0.0 and eigval[1] <= 0.0 and eigval[2] <= 0.0:
    return sym
  clamped = wp.vec3(wp.min(eigval[0], 0.0), wp.min(eigval[1], 0.0), wp.min(eigval[2], 0.0))
  return eigvec @ wp.diag(clamped) @ wp.transpose(eigvec)


@wp.func_grad(_dissipative)
def _dissipative_grad(sym: wp.mat33, adj_ret: wp.mat33):
  """Daleckii-Krein: sym_bar = V (F o V^T adj V) V^T, F the clamp's divided differences."""
  eigvec, eigval = wp.eig3(sym)
  inner = wp.transpose(eigvec) @ (0.5 * (adj_ret + wp.transpose(adj_ret))) @ eigvec
  for i in range(3):
    for j in range(3):
      li, lj = eigval[i], eigval[j]
      slope = 0.5 * (wp.where(li <= 0.0, 1.0, 0.0) + wp.where(lj <= 0.0, 1.0, 0.0))
      gap = li - lj
      if wp.abs(gap) > 1.0e-6 * (wp.abs(li) + wp.abs(lj)) + MJ_MINVAL:
        slope = (wp.min(li, 0.0) - wp.min(lj, 0.0)) / gap
      inner[i, j] = inner[i, j] * slope
  wp.adjoint[sym] += eigvec @ inner @ wp.transpose(eigvec)


@wp.func
def _box_contract(
  # In:
  pos: wp.vec3,
  quat: wp.quat,
  com: wp.vec3,
  velocity: wp.spatial_vector,
  chain: wp.spatial_vector,
  chain_y: wp.spatial_vector,
  chain_a: wp.spatial_vector,
  mass: float,
  inertia: wp.vec3,
  wind: wp.vec3,
  density: float,
  viscosity: float,
  dt: float,
):
  """Returns the inertia-box fluid contraction of one body.

  This is passive._fluid_force's wrench contracted with _wrench_contract, minus
  dt * (J y)^T B (J a) for derivative._deriv_box_fluid's B (diagonal, so symmetric).
  """
  rot = math.quat_to_mat(quat)
  rotT = wp.transpose(rot)
  ang = wp.spatial_top(velocity)
  lin = wp.spatial_bottom(velocity) - wp.cross(pos - com, ang)
  l_ang = rotT @ ang
  l_lin = rotT @ lin
  if wind[0] != 0.0 or wind[1] != 0.0 or wind[2] != 0.0:
    l_lin -= rotT @ wind

  lfrc_torque = wp.vec3(0.0)
  lfrc_force = wp.vec3(0.0)
  box0, box1, box2 = float(0.0), float(0.0), float(0.0)
  if viscosity > 0.0 or density > 0.0:
    scl = 6.0 / mass
    box0 = wp.sqrt(wp.max(MJ_MINVAL, inertia[1] + inertia[2] - inertia[0]) * scl)
    box1 = wp.sqrt(wp.max(MJ_MINVAL, inertia[0] + inertia[2] - inertia[1]) * scl)
    box2 = wp.sqrt(wp.max(MJ_MINVAL, inertia[0] + inertia[1] - inertia[2]) * scl)
  if viscosity > 0.0:
    diam = (box0 + box1 + box2) / 3.0
    lfrc_torque = -l_ang * wp.pow(diam, 3.0) * wp.pi * viscosity
    lfrc_force = -3.0 * l_lin * diam * wp.pi * viscosity
  if density > 0.0:
    lfrc_force -= wp.vec3(
      0.5 * density * box1 * box2 * wp.abs(l_lin[0]) * l_lin[0],
      0.5 * density * box0 * box2 * wp.abs(l_lin[1]) * l_lin[1],
      0.5 * density * box0 * box1 * wp.abs(l_lin[2]) * l_lin[2],
    )
    scl = density / 64.0
    box0_pow4 = wp.pow(box0, 4.0)
    box1_pow4 = wp.pow(box1, 4.0)
    box2_pow4 = wp.pow(box2, 4.0)
    lfrc_torque -= wp.vec3(
      box0 * (box1_pow4 + box2_pow4) * wp.abs(l_ang[0]) * l_ang[0] * scl,
      box1 * (box0_pow4 + box2_pow4) * wp.abs(l_ang[1]) * l_ang[1] * scl,
      box2 * (box0_pow4 + box1_pow4) * wp.abs(l_ang[2]) * l_ang[2] * scl,
    )
  phi = _wrench_contract(rot @ lfrc_force, rot @ lfrc_torque, pos, com, chain)
  if dt != 0.0:
    # The diagonal of derivative._deriv_box_fluid.
    b_ang = wp.vec3(0.0)
    b_lin = wp.vec3(0.0)
    if viscosity > 0.0:
      diam = (box0 + box1 + box2) * wp.static(1.0 / 3.0)
      b_ang -= wp.vec3(wp.pi * diam * diam * diam * viscosity)
      b_lin -= wp.vec3(wp.static(3.0 * wp.pi) * diam * viscosity)
    if density > 0.0:
      p0, p1, p2 = box0 * box0 * box0 * box0, box1 * box1 * box1 * box1, box2 * box2 * box2 * box2
      b_ang -= (
        wp.static(1.0 / 32.0)
        * density
        * wp.vec3(box0 * (p1 + p2) * _abs(l_ang[0]), box1 * (p0 + p2) * _abs(l_ang[1]), box2 * (p0 + p1) * _abs(l_ang[2]))
      )
      b_lin -= density * wp.vec3(box1 * box2 * _abs(l_lin[0]), box0 * box2 * _abs(l_lin[1]), box0 * box1 * _abs(l_lin[2]))
    jy = _local_motion(chain_y, pos - com, rotT)
    ja = _local_motion(chain_a, pos - com, rotT)
    phi -= dt * (
      wp.dot(wp.spatial_top(jy), wp.cw_mul(b_ang, wp.spatial_top(ja)))
      + wp.dot(wp.spatial_bottom(jy), wp.cw_mul(b_lin, wp.spatial_bottom(ja)))
    )
  return phi


@wp.func
def _ellipsoid_contract(
  # In:
  pos: wp.vec3,
  quat: wp.quat,
  local_pos: wp.vec3,
  local_quat: wp.quat,
  com: wp.vec3,
  velocity: wp.spatial_vector,
  chain: wp.spatial_vector,
  chain_y: wp.spatial_vector,
  chain_a: wp.spatial_vector,
  semiaxes: wp.vec3,
  coef: wp.vec3,
  lift: wp.vec3,
  virtual_mass: wp.vec3,
  virtual_inertia: wp.vec3,
  wind: wp.vec3,
  density: float,
  viscosity: float,
  dt: float,
  symmetrize: bool,
  drag_only: bool,
):
  """Returns the ellipsoid-model fluid contraction of one geom.

  This is the geom's share of passive._fluid_force's wrench contracted with _wrench_contract,
  minus dt * (J y)^T B (J a) for derivative._geom_ellipsoid_fluid_B's B. coef holds the blunt,
  slender and angular drag coefficients and lift the overall scale and the Kutta and Magnus lift
  coefficients. With drag_only, as for the discrete integrator, B keeps the drag terms alone and
  its diagonal blocks' dissipative parts.
  """
  geom_pos = pos + math.rot_vec_quat(local_pos, quat)
  geom_rot = math.quat_to_mat(math.mul_quat(quat, local_quat))
  geom_rotT = wp.transpose(geom_rot)
  ang = wp.spatial_top(velocity)
  lin_com = wp.spatial_bottom(velocity) - wp.cross(pos - com, ang)
  lin_point = lin_com + wp.cross(ang, geom_pos - pos)
  l_ang = geom_rotT @ ang
  l_lin = geom_rotT @ lin_point
  if wind[0] != 0.0 or wind[1] != 0.0 or wind[2] != 0.0:
    l_lin -= geom_rotT @ wind

  lfrc_torque = wp.vec3(0.0)
  lfrc_force = wp.vec3(0.0)
  if density > 0.0:
    # added-mass forces and torques
    virtual_lin_mom = density * wp.cw_mul(virtual_mass, l_lin)
    virtual_ang_mom = density * wp.cw_mul(virtual_inertia, l_ang)
    lfrc_force += wp.cross(virtual_lin_mom, l_ang)
    lfrc_torque += wp.cross(virtual_lin_mom, l_lin) + wp.cross(virtual_ang_mom, l_ang)

  blunt_drag_coef, slender_drag_coef, ang_drag_coef = coef[0], coef[1], coef[2]
  kutta_coef, magnus_coef = lift[1], lift[2]
  volume = wp.static(4.0 / 3.0 * wp.pi) * semiaxes[0] * semiaxes[1] * semiaxes[2]
  d_max = wp.max(wp.max(semiaxes[0], semiaxes[1]), semiaxes[2])
  d_min = wp.min(wp.min(semiaxes[0], semiaxes[1]), semiaxes[2])
  d_mid = semiaxes[0] + semiaxes[1] + semiaxes[2] - d_max - d_min
  A_max = wp.pi * d_max * d_mid

  # Branches rather than wp.where guard the divisions and square roots that vanish with l_lin: an
  # unselected wp.where operand's adjoint is still evaluated, which is NaN at a zero denominator.
  lin_speed = wp.length(l_lin)
  inv_speed = float(0.0)
  if lin_speed > MJ_MINVAL:
    inv_speed = 1.0 / lin_speed
  v = l_lin * inv_speed
  inv_dmax = wp.where(d_max > MJ_MINVAL, 1.0 / d_max, 0.0)
  s = semiaxes * inv_dmax

  magnus_force = wp.cross(l_ang, l_lin) * (magnus_coef * density * volume)

  s12_sq = passive._pow2(s[1] * s[2])
  s20_sq = passive._pow2(s[2] * s[0])
  s01_sq = passive._pow2(s[0] * s[1])
  proj_num = s12_sq * passive._pow2(v[0]) + s20_sq * passive._pow2(v[1]) + s01_sq * passive._pow2(v[2])
  inv_proj_num = float(0.0)
  if proj_num > MJ_MINVAL:
    inv_proj_num = 1.0 / proj_num
  a = s12_sq * inv_proj_num
  b = s20_sq * inv_proj_num
  c = s01_sq * inv_proj_num
  proj_denom = a * a * v[0] * v[0] + b * b * v[1] * v[1] + c * c * v[2] * v[2]
  A_proj = float(0.0)
  if proj_num * proj_denom > 0.0:
    A_proj = wp.pi * d_max * d_max * wp.sqrt(proj_num * proj_denom)
  cos_alpha = float(0.0)
  if proj_denom > MJ_MINVAL:
    cos_alpha = 1.0 / proj_denom
  norm = wp.vec3(a * v[0], b * v[1], c * v[2])

  kutta_force = wp.vec3(0.0)
  if density > 0.0 and kutta_coef != 0.0 and lin_speed > MJ_MINVAL:
    kutta_circ = wp.cross(norm, l_lin) * (kutta_coef * density * cos_alpha * A_proj)
    kutta_force = wp.cross(kutta_circ, l_lin)

  eq_sphere_D = wp.static(2.0 / 3.0) * (semiaxes[0] + semiaxes[1] + semiaxes[2])
  lin_visc_force_coef = wp.static(3.0 * wp.pi) * eq_sphere_D
  lin_visc_torq_coef = wp.pi * eq_sphere_D * eq_sphere_D * eq_sphere_D
  I_max = wp.static(8.0 / 15.0 * wp.pi) * d_mid * passive._pow4(d_max)
  II0 = passive.ellipsoid_max_moment(semiaxes, 0)
  II1 = passive.ellipsoid_max_moment(semiaxes, 1)
  II2 = passive.ellipsoid_max_moment(semiaxes, 2)
  mom_visc = wp.vec3(
    l_ang[0] * (ang_drag_coef * II0 + slender_drag_coef * (I_max - II0)),
    l_ang[1] * (ang_drag_coef * II1 + slender_drag_coef * (I_max - II1)),
    l_ang[2] * (ang_drag_coef * II2 + slender_drag_coef * (I_max - II2)),
  )
  drag_lin_coef = viscosity * lin_visc_force_coef + density * lin_speed * (
    A_proj * blunt_drag_coef + slender_drag_coef * (A_max - A_proj)
  )
  drag_ang_coef = viscosity * lin_visc_torq_coef + density * wp.length(mom_visc)

  lfrc_torque -= drag_ang_coef * l_ang
  lfrc_force += magnus_force + kutta_force - drag_lin_coef * l_lin
  lfrc_torque *= lift[0]
  lfrc_force *= lift[0]

  geom_force = geom_rot @ lfrc_force
  torque = geom_rot @ lfrc_torque + wp.cross(geom_pos - pos, geom_force)
  phi = _wrench_contract(geom_force, torque, pos, com, chain)
  if dt != 0.0:
    # Zero lift and added-mass coefficients leave the drag terms, as flg_dragonly does; the
    # projection, whose eigenvectors wp.grad cannot differentiate, is _dissipative's.
    B00, B01, B10, B11 = derivative._geom_ellipsoid_fluid_B(
      semiaxes,
      blunt_drag_coef,
      slender_drag_coef,
      ang_drag_coef,
      wp.where(drag_only, 0.0, kutta_coef),
      wp.where(drag_only, 0.0, magnus_coef),
      wp.where(drag_only, wp.vec3(0.0), virtual_mass),
      wp.where(drag_only, wp.vec3(0.0), virtual_inertia),
      l_ang,
      l_lin,
      density,
      viscosity,
      False,
    )
    if drag_only:
      B00 = _dissipative(0.5 * (B00 + wp.transpose(B00)))
      B11 = _dissipative(0.5 * (B11 + wp.transpose(B11)))
    elif symmetrize:
      B00 = 0.5 * (B00 + wp.transpose(B00))
      B11 = 0.5 * (B11 + wp.transpose(B11))
      B01 = 0.5 * (B01 + wp.transpose(B10))
      B10 = wp.transpose(B01)
    jy = _local_motion(chain_y, geom_pos - com, geom_rotT)
    ja = _local_motion(chain_a, geom_pos - com, geom_rotT)
    ja_ang, ja_lin = wp.spatial_top(ja), wp.spatial_bottom(ja)
    quad = wp.dot(wp.spatial_top(jy), B00 @ ja_ang + B01 @ ja_lin) + wp.dot(wp.spatial_bottom(jy), B10 @ ja_ang + B11 @ ja_lin)
    # As in the forward's derivative kernels, B is not scaled by the interaction coefficient.
    phi -= dt * quad
  return phi


@wp.func
def _geom_frame_contract(ipos: wp.vec3, iquat: wp.quat, pos: wp.vec3, quat: wp.quat, pos_bar: wp.vec3, quat_bar: wp.quat):
  """model_adjoint.local_frame_contract, wrapped for this module's wp.grad."""
  return model_adjoint.local_frame_contract(ipos, iquat, pos, quat, pos_bar, quat_bar)


@wp.func
def _chain_sums(
  # Model:
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  dof_parentid: wp.array[int],
  # Data in:
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  y: wp.array2d[float],
  acc: wp.array2d[float],
  implicit: bool,
  worldid: int,
  bodyid: int,
):
  """Returns sum w * cdof over the body's ancestor DOFs for w = lam, y and acc."""
  chain, chain_y, chain_a = wp.spatial_vector(), wp.spatial_vector(), wp.spatial_vector()
  weld = body_weldid[bodyid]
  if weld == 0:
    return chain, chain_y, chain_a
  dofid = body_dofadr[weld] + body_dofnum[weld] - 1
  while dofid >= 0:
    cdof = cdof_in[worldid, dofid]
    chain += lam[worldid, dofid] * cdof
    if implicit:
      chain_y += y[worldid, dofid] * cdof
      chain_a += acc[worldid, dofid] * cdof
    dofid = dof_parentid[dofid]
  return chain, chain_y, chain_a


@wp.func
def _scatter_chain(
  # Model:
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  dof_parentid: wp.array[int],
  # In:
  lam: wp.array2d[float],
  y: wp.array2d[float],
  acc: wp.array2d[float],
  implicit: bool,
  worldid: int,
  bodyid: int,
  chain_bar: wp.spatial_vector,
  chain_y_bar: wp.spatial_vector,
  chain_a_bar: wp.spatial_vector,
  # Out:
  adj_cdof_out: wp.array2d[wp.spatial_vector],
):
  weld = body_weldid[bodyid]
  if weld == 0:
    return
  dofid = body_dofadr[weld] + body_dofnum[weld] - 1
  while dofid >= 0:
    cdof_bar = lam[worldid, dofid] * chain_bar
    if implicit:
      cdof_bar += y[worldid, dofid] * chain_y_bar + acc[worldid, dofid] * chain_a_bar
    wp.atomic_add(adj_cdof_out, worldid, dofid, cdof_bar)  # kernel_analyzer: ignore[atomic]
    dofid = dof_parentid[dofid]


@wp.kernel
def _box_fluid_vjp(
  # Model:
  opt_timestep: wp.array[float],
  opt_wind: wp.array[wp.vec3],
  opt_density: wp.array[float],
  opt_viscosity: wp.array[float],
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_mass: wp.array2d[float],
  body_inertia: wp.array2d[wp.vec3],
  dof_parentid: wp.array[int],
  body_fluid_ellipsoid: wp.array[bool],
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  cvel_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  y: wp.array2d[float],
  acc: wp.array2d[float],
  implicit: bool,
  # Out:
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  res_body_mass_out: wp.array2d[float],
  res_body_inertia_out: wp.array2d[wp.vec3],
):
  worldid, bodyid = wp.tid()
  if bodyid == 0 or body_fluid_ellipsoid[bodyid]:
    return
  mass = body_mass[worldid % body_mass.shape[0], bodyid]
  if mass < MJ_MINVAL:
    return
  chain, chain_y, chain_a = _chain_sums(
    body_weldid, body_dofnum, body_dofadr, dof_parentid, cdof_in, lam, y, acc, implicit, worldid, bodyid
  )
  dt = wp.where(implicit, opt_timestep[worldid % opt_timestep.shape[0]], 0.0)
  root = body_rootid[bodyid]
  grads = wp.grad(_box_contract)(
    xipos_in[worldid, bodyid],
    xiquat_in[worldid, bodyid],
    subtree_com_in[worldid, root],
    cvel_in[worldid, bodyid],
    chain,
    chain_y,
    chain_a,
    mass,
    body_inertia[worldid % body_inertia.shape[0], bodyid],
    opt_wind[worldid % opt_wind.shape[0]],
    opt_density[worldid % opt_density.shape[0]],
    opt_viscosity[worldid % opt_viscosity.shape[0]],
    dt,
  )
  wp.atomic_add(adj_xipos_out, worldid, bodyid, grads[0])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xiquat_out, worldid, bodyid, grads[1])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_subtree_com_out, worldid, root, grads[2])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_cvel_out, worldid, bodyid, grads[3])  # kernel_analyzer: ignore[atomic]
  if res_body_mass_out:
    wp.atomic_add(res_body_mass_out, worldid % res_body_mass_out.shape[0], bodyid, grads[7])  # kernel_analyzer: ignore[atomic]
  if res_body_inertia_out:
    wp.atomic_add(
      res_body_inertia_out, worldid % res_body_inertia_out.shape[0], bodyid, grads[8]
    )  # kernel_analyzer: ignore[atomic]
  _scatter_chain(
    body_weldid,
    body_dofnum,
    body_dofadr,
    dof_parentid,
    lam,
    y,
    acc,
    implicit,
    worldid,
    bodyid,
    grads[4],
    grads[5],
    grads[6],
    adj_cdof_out,
  )


@wp.kernel
def _ellipsoid_fluid_vjp(
  # Model:
  opt_timestep: wp.array[float],
  opt_wind: wp.array[wp.vec3],
  opt_density: wp.array[float],
  opt_viscosity: wp.array[float],
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  body_mass: wp.array2d[float],
  dof_parentid: wp.array[int],
  geom_type: wp.array[int],
  geom_bodyid: wp.array[int],
  geom_size: wp.array2d[wp.vec3],
  geom_pos: wp.array2d[wp.vec3],
  geom_quat: wp.array2d[wp.quat],
  geom_fluid: wp.array2d[float],
  body_fluid_ellipsoid: wp.array[bool],
  body_is_free: wp.array[bool],
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  cvel_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  y: wp.array2d[float],
  acc: wp.array2d[float],
  implicit: bool,
  symmetric: bool,
  drag_only: bool,
  # Out:
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  body_ipos_grad_out: wp.array2d[wp.vec3],
  body_iquat_grad_out: wp.array2d[wp.quat],
):
  """Contracts one ellipsoid-model geom.

  The geom's frame is taken in its body's inertial frame, so with body_ipos or body_iquat
  gradients its local frame's cotangent goes to them (negated, as a residual), cancelling the
  geom's share of the inertial frame cotangent, which fluid_backward passes on.
  """
  worldid, geomid = wp.tid()
  bodyid = geom_bodyid[geomid]
  if bodyid == 0 or not body_fluid_ellipsoid[bodyid]:
    return
  if body_mass[worldid % body_mass.shape[0], bodyid] < MJ_MINVAL:
    return
  scale = geom_fluid[geomid, 0]
  if scale <= 0.0:
    return
  # The geom frame in the body's inertial frame.
  inverse = math.quat_inv(body_iquat[worldid % body_iquat.shape[0], bodyid])
  offset = geom_pos[worldid % geom_pos.shape[0], geomid] - body_ipos[worldid % body_ipos.shape[0], bodyid]
  local_pos = math.rot_vec_quat(offset, inverse)
  local_quat = math.mul_quat(inverse, geom_quat[worldid % geom_quat.shape[0], geomid])
  semiaxes = passive.geom_semiaxes(geom_size[worldid % geom_size.shape[0], geomid], geom_type[geomid])
  root = body_rootid[bodyid]
  chain, chain_y, chain_a = _chain_sums(
    body_weldid, body_dofnum, body_dofadr, dof_parentid, cdof_in, lam, y, acc, implicit, worldid, bodyid
  )
  dt = wp.where(implicit, opt_timestep[worldid % opt_timestep.shape[0]], 0.0)
  grads = wp.grad(_ellipsoid_contract)(
    xipos_in[worldid, bodyid],
    xiquat_in[worldid, bodyid],
    local_pos,
    local_quat,
    subtree_com_in[worldid, root],
    cvel_in[worldid, bodyid],
    chain,
    chain_y,
    chain_a,
    semiaxes,
    wp.vec3(geom_fluid[geomid, 1], geom_fluid[geomid, 2], geom_fluid[geomid, 3]),
    wp.vec3(scale, geom_fluid[geomid, 4], geom_fluid[geomid, 5]),
    wp.vec3(geom_fluid[geomid, 6], geom_fluid[geomid, 7], geom_fluid[geomid, 8]),
    wp.vec3(geom_fluid[geomid, 9], geom_fluid[geomid, 10], geom_fluid[geomid, 11]),
    opt_wind[worldid % opt_wind.shape[0]],
    opt_density[worldid % opt_density.shape[0]],
    opt_viscosity[worldid % opt_viscosity.shape[0]],
    dt,
    symmetric and not body_is_free[root],
    drag_only,
  )
  wp.atomic_add(adj_xipos_out, worldid, bodyid, grads[0])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xiquat_out, worldid, bodyid, grads[1])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_subtree_com_out, worldid, root, grads[4])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_cvel_out, worldid, bodyid, grads[5])  # kernel_analyzer: ignore[atomic]
  if body_ipos_grad_out or body_iquat_grad_out:
    params = wp.grad(_geom_frame_contract)(
      body_ipos[worldid % body_ipos.shape[0], bodyid],
      body_iquat[worldid % body_iquat.shape[0], bodyid],
      geom_pos[worldid % geom_pos.shape[0], geomid],
      geom_quat[worldid % geom_quat.shape[0], geomid],
      grads[2],
      grads[3],
    )
    if body_ipos_grad_out:
      wp.atomic_sub(
        body_ipos_grad_out, worldid % body_ipos_grad_out.shape[0], bodyid, params[0]
      )  # kernel_analyzer: ignore[atomic]
    if body_iquat_grad_out:
      wp.atomic_sub(
        body_iquat_grad_out, worldid % body_iquat_grad_out.shape[0], bodyid, params[1]
      )  # kernel_analyzer: ignore[atomic]
  _scatter_chain(
    body_weldid,
    body_dofnum,
    body_dofadr,
    dof_parentid,
    lam,
    y,
    acc,
    implicit,
    worldid,
    bodyid,
    grads[6],
    grads[7],
    grads[8],
    adj_cdof_out,
  )


def fluid_backward(m: Model, d: Data, d_bwd: Data, lam: wp.array, res_qpos: wp.array, res_qvel: wp.array, bc: BackwardContext):
  """Adds the fluid forces' residual VJPs to res_qpos and res_qvel."""
  if not m.has_fluid:
    return
  if (m.opt.disableflags & (DisableBit.SPRING | DisableBit.DAMPER)) == (DisableBit.SPRING | DisableBit.DAMPER):
    return  # passive forces, fluid included, are off
  # The implicit matrix's fluid derivatives, with y = Q^-T adj_qacc and a = Q^-1 M qacc; the
  # discrete metric's, with y = lam and a = qacc.
  discrete = m.opt.integrator == IntegratorType.DISCRETE
  implicit = discrete or m.opt.integrator in (IntegratorType.IMPLICITFAST, IntegratorType.IMPLICIT)
  # implicitfast symmetrizes B outside standalone free bodies; implicit never does.
  symmetric = m.opt.integrator == IntegratorType.IMPLICITFAST
  y, acc = (lam, d_bwd.qacc) if discrete else (bc.y_remap, bc.qacc_advance)
  equality_adjoint.zero_frame_scratch(bc)
  wp.launch(
    _box_fluid_vjp,
    dim=(d_bwd.nworld, m.nbody),
    inputs=[
      m.opt.timestep,
      m.opt.wind,
      m.opt.density,
      m.opt.viscosity,
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_mass,
      m.body_inertia,
      m.dof_parentid,
      m.body_fluid_ellipsoid,
      d_bwd.xipos,
      d_bwd.xiquat,
      d_bwd.subtree_com,
      d_bwd.cdof,
      d_bwd.cvel,
      lam,
      y,
      acc,
      implicit,
    ],
    outputs=[
      bc.frame_adj_cdof,
      bc.frame_adj_cvel,
      bc.frame_adj_xipos,
      bc.frame_adj_xiquat,
      bc.frame_adj_subtree_com,
      bc.res_body_mass if m.body_mass.requires_grad else None,
      bc.res_body_inertia if m.body_inertia.requires_grad else None,
    ],
  )
  wp.launch(
    _ellipsoid_fluid_vjp,
    dim=(d_bwd.nworld, m.ngeom),
    inputs=[
      m.opt.timestep,
      m.opt.wind,
      m.opt.density,
      m.opt.viscosity,
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_ipos,
      m.body_iquat,
      m.body_mass,
      m.dof_parentid,
      m.geom_type,
      m.geom_bodyid,
      m.geom_size,
      m.geom_pos,
      m.geom_quat,
      m.geom_fluid,
      m.body_fluid_ellipsoid,
      m.body_is_free,
      d_bwd.xipos,
      d_bwd.xiquat,
      d_bwd.subtree_com,
      d_bwd.cdof,
      d_bwd.cvel,
      lam,
      y,
      acc,
      implicit,
      symmetric,
      discrete,
    ],
    outputs=[
      bc.frame_adj_cdof,
      bc.frame_adj_cvel,
      bc.frame_adj_xipos,
      bc.frame_adj_xiquat,
      bc.frame_adj_subtree_com,
      m.body_ipos.grad if m.body_ipos.requires_grad else None,
      m.body_iquat.grad if m.body_iquat.requires_grad else None,
    ],
  )
  # The wrenches act at the COMs, which body_ipos and body_iquat place.
  model_adjoint.inertial_frame_vjp(m, d_bwd, bc.frame_adj_xipos, bc.frame_adj_xiquat, bc)
  equality_adjoint.frame_reverse(m, d, d_bwd, res_qpos, res_qvel, bc)
