# Copyright 2025 The Newton Developers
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
"""Constraint residual VJP kernels (non-contact and contact efc rows) for the IFT backward."""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import constraint
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import model_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import smooth_kinematics_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import solver
from mujoco.mjx.third_party.mujoco_warp._src import util_misc
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MAXIMP
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINMU
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import ConeType
from mujoco.mjx.third_party.mujoco_warp._src.types import ConstraintState
from mujoco.mjx.third_party.mujoco_warp._src.types import ConstraintType
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import EqType
from mujoco.mjx.third_party.mujoco_warp._src.types import IntegratorType
from mujoco.mjx.third_party.mujoco_warp._src.types import JointType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import vec5
from mujoco.mjx.third_party.mujoco_warp._src.types import vec6
from mujoco.mjx.third_party.mujoco_warp._src.types import vec10
from mujoco.mjx.third_party.mujoco_warp._src.types import vec12
from mujoco.mjx.third_party.mujoco_warp._src.warp_util import cache_kernel

# adjoint module: backward stays on so AD leaves differentiate through cross-module @wp.funcs
# Adjoint reductions use unordered atomics; deterministic backward execution is deferred.
wp.set_module_options({"enable_backward": True})

_MAXCONDIM = 6  # max valid MuJoCo condim; elliptic friction rows = dimid 1..condim-1
_MAX_PYRAMID_EDGES = 10  # 2*(_MAXCONDIM - 1) pyramidal edges at condim 6


# Non-contact residuals gather J*lambda, differentiate a scalar row contraction, and scatter
# its cotangents in one kernel. Constraint states and solver quantities remain frozen.


@wp.func
def _discrete_coefficients(
  # In:
  disableflags: int,
  dt: float,
  solref: wp.vec2,
  k: float,
  b: float,
  imp: float,
  invweight: float,
  refsafe: bool,
) -> wp.vec3:
  """constraint._efc_row's discrete D, before regularize_constraint, and its aref coefficients.

  Returns (D, k', b') with aref = -(k' imp pos + b' vel). A row with refsafe (contacts and limits)
  softens a spring the step cannot resolve, as the forward does.
  """
  hh = dt * dt
  if refsafe and not (disableflags & DisableBit.REFSAFE) and solref[0] > 0.0 and k > 0.0:
    excess = hh * k * imp
    if excess > 1.0:
      fmax = math.safe_div(MJ_MAXIMP * (1.0 - imp), imp * (1.0 - MJ_MAXIMP))
      b = wp.min(b / wp.sqrt(excess), wp.max(0.0, fmax - 2.0) / dt)
      k = 1.0 / (hh * imp)
  f = 1.0 + dt * b + hh * k * imp
  r0 = wp.max(MJ_MINVAL, (1.0 - imp) * invweight / imp)
  rmin = wp.max(MJ_MINVAL, (1.0 - MJ_MAXIMP) * invweight / MJ_MAXIMP)
  return wp.vec3(1.0 / wp.max(r0 / f, rmin), k / f, (b + dt * k * imp) / f)


@wp.func
def _row_discrete_D(
  # In:
  disableflags: int,
  dt: float,
  solref: wp.vec2,
  solimp: vec5,
  pos: float,
  invweight: float,
  constraint_type: int,
) -> float:
  """A non-contact row's discrete D before regularize_constraint, as _constraint_contract has it."""
  kbi = constraint._contact_kbimp(disableflags, dt, solref, solimp, pos, True)
  is_friction = constraint_type == ConstraintType.FRICTION_DOF or constraint_type == ConstraintType.FRICTION_TENDON
  refsafe = constraint_type == ConstraintType.LIMIT_JOINT or constraint_type == ConstraintType.LIMIT_TENDON
  return _discrete_coefficients(
    disableflags, dt, solref, wp.where(is_friction, 0.0, kbi[0]), kbi[1], kbi[2], invweight, refsafe
  )[0]


@wp.func
def _pyramid_invweight(invweight: float, fric: vec5, imp_isq: float, condim: int) -> float:
  """A pyramidal contact's row invweight, as _contact_force_contract has it."""
  if condim > 1:
    fri0 = fric[0]
    return (invweight + fri0 * fri0 * invweight) * 2.0 * fri0 * fri0 * imp_isq * imp_isq
  return invweight


@wp.func
def _contact_discrete_D(
  # In:
  disableflags: int,
  dt: float,
  solref: wp.vec2,
  solimp: vec5,
  pos: float,
  invweight: float,
  fric: vec5,
  imp_isq: float,
  condim: int,
  is_elliptic: bool,
) -> float:
  """A contact's first row's discrete D before regularize_constraint."""
  kbi = constraint._contact_kbimp(disableflags, dt, solref, solimp, pos, True)
  if not is_elliptic:
    invweight = _pyramid_invweight(invweight, fric, imp_isq, condim)
  return _discrete_coefficients(disableflags, dt, solref, kbi[0], kbi[1], kbi[2], invweight, True)[0]


@wp.func
def _constraint_contract(
  # In:
  pos: float,
  velocity: float,
  Z: float,
  solref: wp.vec2,
  solimp: vec5,
  frictionloss: float,
  invweight: float,
  timestep: float,
  disableflags: int,
  constraint_type: int,
  state: int,
  aref: float,
  force: float,
  D_ref: float,
  Jaref_ref: float,
  is_discrete: bool,
  regularization: float,
):
  """Returns phi = -Z*f for an active non-contact row, anchored to its stored force.

  Under the discrete integrator, the row takes the discrete D and aref, its D scaled by
  regularization, regularize_constraint's factor, held fixed.
  """
  is_friction = constraint_type == ConstraintType.FRICTION_DOF or constraint_type == ConstraintType.FRICTION_TENDON
  if is_friction:
    if state == ConstraintState.LINEARNEG:
      return -Z * frictionloss
    if state == ConstraintState.LINEARPOS:
      return Z * frictionloss
  kbi = constraint._contact_kbimp(disableflags, timestep, solref, solimp, pos, is_discrete)
  k = 0.0 if is_friction else kbi[0]
  b, imp = kbi[1], kbi[2]
  D = float(0.0)
  if is_discrete:
    refsafe = constraint_type == ConstraintType.LIMIT_JOINT or constraint_type == ConstraintType.LIMIT_TENDON
    coefficients = _discrete_coefficients(disableflags, timestep, solref, k, b, imp, invweight, refsafe)
    D = coefficients[0] * regularization
    k, b = coefficients[1], coefficients[2]
  else:
    D = constraint._efc_D(invweight, imp)
  g = k * imp * pos + b * velocity
  jaref = Jaref_ref + aref + g
  F_state = -D * jaref
  F_state0 = -D_ref * Jaref_ref
  f = force + (F_state - F_state0)
  return -Z * f


@wp.func
def _joint_jacobian_contract(x: float, data: vec12, jacobian_bar: float):
  _, slope = util_misc.equality_polynomial(data, x)
  return -jacobian_bar * slope


@wp.func
def _ball_axis_angle(quat: wp.quat) -> tuple[wp.vec3, float]:
  """Normalizes a ball-joint quaternion and returns its rotation axis and angle."""
  return math.normalize_with_norm(math.quat_to_vel(wp.normalize(quat)))


@wp.func
def _ball_jacobian_contract(delta: wp.vec3, quat: wp.quat, axis_bar: wp.vec3):
  rotated = math.quat_integrate(quat, delta, 1.0)
  axis, _ = _ball_axis_angle(rotated)
  return -wp.dot(axis, axis_bar)


@cache_kernel
def _constraint_residual(is_sparse: bool, param_grad: bool, is_discrete: bool = False):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    nv: int,
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    qpos0: wp.array2d[float],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_solref: wp.array2d[wp.vec2],
    jnt_solimp: wp.array2d[vec5],
    dof_solref: wp.array2d[wp.vec2],
    dof_solimp: wp.array2d[vec5],
    dof_frictionloss: wp.array2d[float],
    dof_invweight0: wp.array2d[float],
    eq_type: wp.array[int],
    eq_obj1id: wp.array[int],
    eq_obj2id: wp.array[int],
    eq_solref: wp.array2d[wp.vec2],
    eq_solimp: wp.array2d[vec5],
    eq_data: wp.array2d[vec12],
    # Data in:
    nefc_in: wp.array[int],
    qpos_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    efc_type_in: wp.array2d[int],
    efc_id_in: wp.array2d[int],
    efc_J_rownnz_in: wp.array2d[int],
    efc_J_rowadr_in: wp.array2d[int],
    efc_J_colind_in: wp.array3d[int],
    efc_J_in: wp.array3d[float],
    efc_pos_in: wp.array2d[float],
    efc_margin_in: wp.array2d[float],
    efc_D_in: wp.array2d[float],
    efc_vel_in: wp.array2d[float],
    efc_aref_in: wp.array2d[float],
    efc_force_in: wp.array2d[float],
    efc_state_in: wp.array2d[int],
    # In:
    lam: wp.array2d[float],
    ctx_Jaref: wp.array2d[float],
    force_bar_in: wp.array2d[float],
    # Out:
    res_qvel_out: wp.array2d[float],
    res_dof_out: wp.array2d[float],
    res_jnt_solref_out: wp.array2d[wp.vec2],
    res_jnt_solimp_out: wp.array2d[vec5],
    res_dof_solref_out: wp.array2d[wp.vec2],
    res_dof_solimp_out: wp.array2d[vec5],
    res_dof_frictionloss_out: wp.array2d[float],
    res_eq_solref_out: wp.array2d[wp.vec2],
    res_eq_solimp_out: wp.array2d[vec5],
  ):
    w, row = wp.tid()
    if row >= nefc_in[w]:
      return
    ty = efc_type_in[w, row]
    if ty == ConstraintType.EQUALITY and eq_type[efc_id_in[w, row]] != EqType.JOINT:
      return
    if ty != ConstraintType.EQUALITY and ty != ConstraintType.LIMIT_JOINT and ty != ConstraintType.FRICTION_DOF:
      return
    st = efc_state_in[w, row]
    if st == ConstraintState.SATISFIED:
      return

    # Gather the same dense or CSR row in its original order.
    count, start = nv, int(0)
    if wp.static(is_sparse):
      count = efc_J_rownnz_in[w, row]
      start = efc_J_rowadr_in[w, row]
    Z = float(0.0)
    for k in range(count):
      i, jj = k, float(0.0)
      if wp.static(is_sparse):
        sid = start + k
        i = efc_J_colind_in[w, 0, sid]
        jj = efc_J_in[w, 0, sid]
      else:
        jj = efc_J_in[w, row, i]
      Z += jj * lam[w, i]
    if force_bar_in:
      # A direct efc_force cotangent weights the force law like J lam: res = -(Z + bar) . df/dx.
      Z += force_bar_in[w, row]

    cid = efc_id_in[w, row]
    model_worldid = w % dof_invweight0.shape[0]
    invweight = float(0.0)
    sr, si, frictionloss = wp.vec2(), vec5(), float(0.0)
    if ty == ConstraintType.FRICTION_DOF:
      invweight = dof_invweight0[model_worldid, cid]
      sr = dof_solref[w % dof_solref.shape[0], cid]
      si = dof_solimp[w % dof_solimp.shape[0], cid]
      frictionloss = dof_frictionloss[w % dof_frictionloss.shape[0], cid]
    elif ty == ConstraintType.LIMIT_JOINT:
      invweight = dof_invweight0[model_worldid, jnt_dofadr[cid]]
      sr = jnt_solref[w % jnt_solref.shape[0], cid]
      si = jnt_solimp[w % jnt_solimp.shape[0], cid]
    else:
      invweight = dof_invweight0[model_worldid, jnt_dofadr[eq_obj1id[cid]]]
      joint2 = eq_obj2id[cid]
      if joint2 >= 0:
        invweight += dof_invweight0[model_worldid, jnt_dofadr[joint2]]
      sr = eq_solref[w % eq_solref.shape[0], cid]
      si = eq_solimp[w % eq_solimp.shape[0], cid]

    dt = opt_timestep[w % opt_timestep.shape[0]]
    regularization = float(1.0)
    if wp.static(is_discrete):
      position = efc_pos_in[w, row] - efc_margin_in[w, row]
      regularization = efc_D_in[w, row] / _row_discrete_D(opt_disableflags, dt, sr, si, position, invweight, ty)
    derivatives = wp.grad(_constraint_contract)(
      efc_pos_in[w, row] - efc_margin_in[w, row],
      efc_vel_in[w, row],
      Z,
      sr,
      si,
      frictionloss,
      invweight,
      dt,
      opt_disableflags,
      ty,
      st,
      efc_aref_in[w, row],
      efc_force_in[w, row],
      efc_D_in[w, row],
      ctx_Jaref[w, row],
      wp.static(is_discrete),
      regularization,
    )
    Pb, Vb, Zb = derivatives[0], derivatives[1], derivatives[2]
    if wp.static(param_grad):
      if ty == ConstraintType.FRICTION_DOF:
        if res_dof_solref_out:
          wp.atomic_add(res_dof_solref_out, w % dof_solref.shape[0], cid, derivatives[3])  # kernel_analyzer: ignore[atomic]
        if res_dof_solimp_out:
          wp.atomic_add(res_dof_solimp_out, w % dof_solimp.shape[0], cid, derivatives[4])  # kernel_analyzer: ignore[atomic]
        if res_dof_frictionloss_out:
          wp.atomic_add(
            res_dof_frictionloss_out, w % dof_frictionloss.shape[0], cid, derivatives[5]
          )  # kernel_analyzer: ignore[atomic]
      elif ty == ConstraintType.LIMIT_JOINT:
        if res_jnt_solref_out:
          wp.atomic_add(res_jnt_solref_out, w % jnt_solref.shape[0], cid, derivatives[3])  # kernel_analyzer: ignore[atomic]
        if res_jnt_solimp_out:
          wp.atomic_add(res_jnt_solimp_out, w % jnt_solimp.shape[0], cid, derivatives[4])  # kernel_analyzer: ignore[atomic]
      else:
        if res_eq_solref_out:
          wp.atomic_add(res_eq_solref_out, w % eq_solref.shape[0], cid, derivatives[3])  # kernel_analyzer: ignore[atomic]
        if res_eq_solimp_out:
          wp.atomic_add(res_eq_solimp_out, w % eq_solimp.shape[0], cid, derivatives[4])  # kernel_analyzer: ignore[atomic]

    # Friction rows have no position dependence. Nonlinear joint Jacobians add a separate term.
    route_p = ty == ConstraintType.LIMIT_JOINT or ty == ConstraintType.EQUALITY
    for k in range(count):
      i, jj = k, float(0.0)
      if wp.static(is_sparse):
        sid = start + k
        i = efc_J_colind_in[w, 0, sid]
        jj = efc_J_in[w, 0, sid]
      else:
        jj = efc_J_in[w, row, i]
      if jj != 0.0:
        wp.atomic_add(res_qvel_out, w, i, jj * Vb)  # kernel_analyzer: ignore[atomic]
        if route_p:
          wp.atomic_add(res_dof_out, w, i, jj * Pb)  # kernel_analyzer: ignore[atomic]
    if not route_p:
      return
    jointid = cid
    if ty == ConstraintType.EQUALITY:
      jointid = eq_obj2id[cid]
      if jointid < 0:
        return
    elif jnt_type[jointid] != JointType.BALL:
      return
    qadr, dadr = jnt_qposadr[jointid], jnt_dofadr[jointid]
    acceleration_bar = efc_D_in[w, row] * Z
    if ty == ConstraintType.EQUALITY:
      jacobian_bar = Zb * lam[w, dadr] + Vb * qvel_in[w, dadr] + acceleration_bar * qacc_in[w, dadr]
      x = qpos_in[w, qadr] - qpos0[w % qpos0.shape[0], qadr]
      jacobian_grad = wp.grad(_joint_jacobian_contract)(x, eq_data[w % eq_data.shape[0], cid], jacobian_bar)[0]
      wp.atomic_add(res_dof_out, w, dadr, jacobian_grad)  # kernel_analyzer: ignore[atomic]
    else:
      axis_bar = wp.vec3()
      for i in range(3):
        dof = dadr + i
        axis_bar[i] = Zb * lam[w, dof] + Vb * qvel_in[w, dof] + acceleration_bar * qacc_in[w, dof]
      quat = wp.quat(qpos_in[w, qadr], qpos_in[w, qadr + 1], qpos_in[w, qadr + 2], qpos_in[w, qadr + 3])
      rotation_grad = wp.grad(_ball_jacobian_contract)(wp.vec3(), quat, axis_bar)[0]
      for i in range(3):
        wp.atomic_add(res_dof_out, w, dadr + i, rotation_grad[i])  # kernel_analyzer: ignore[atomic]

  return kernel


@cache_kernel
def _tendon_constraint_residual(is_sparse: bool, is_discrete: bool = False):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    nv: int,
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    eq_type: wp.array[int],
    eq_obj1id: wp.array[int],
    eq_obj2id: wp.array[int],
    eq_solref: wp.array2d[wp.vec2],
    eq_solimp: wp.array2d[vec5],
    eq_data: wp.array2d[vec12],
    ten_J_rownnz: wp.array[int],
    ten_J_rowadr: wp.array[int],
    ten_J_colind: wp.array[int],
    tendon_solref_lim: wp.array2d[wp.vec2],
    tendon_solimp_lim: wp.array2d[vec5],
    tendon_solref_fri: wp.array2d[wp.vec2],
    tendon_solimp_fri: wp.array2d[vec5],
    tendon_range: wp.array2d[wp.vec2],
    tendon_frictionloss: wp.array2d[float],
    tendon_length0: wp.array2d[float],
    tendon_invweight0: wp.array2d[float],
    # Data in:
    nefc_in: wp.array[int],
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    ten_J_in: wp.array2d[float],
    ten_length_in: wp.array2d[float],
    efc_type_in: wp.array2d[int],
    efc_id_in: wp.array2d[int],
    efc_J_rownnz_in: wp.array2d[int],
    efc_J_rowadr_in: wp.array2d[int],
    efc_J_colind_in: wp.array3d[int],
    efc_J_in: wp.array3d[float],
    efc_pos_in: wp.array2d[float],
    efc_margin_in: wp.array2d[float],
    efc_D_in: wp.array2d[float],
    efc_vel_in: wp.array2d[float],
    efc_aref_in: wp.array2d[float],
    efc_force_in: wp.array2d[float],
    efc_state_in: wp.array2d[int],
    # In:
    lam: wp.array2d[float],
    Jaref: wp.array2d[float],
    force_bar_in: wp.array2d[float],
    # Out:
    res_length_out: wp.array2d[float],
    res_J_out: wp.array2d[float],
    res_qvel_out: wp.array2d[float],
    solref_lim_grad_out: wp.array2d[wp.vec2],
    solimp_lim_grad_out: wp.array2d[vec5],
    solref_fri_grad_out: wp.array2d[wp.vec2],
    solimp_fri_grad_out: wp.array2d[vec5],
    frictionloss_grad_out: wp.array2d[float],
    eq_solref_grad_out: wp.array2d[wp.vec2],
    eq_solimp_grad_out: wp.array2d[vec5],
  ):
    w, row = wp.tid()
    if row >= nefc_in[w]:
      return
    kind = efc_type_in[w, row]
    cid = efc_id_in[w, row]
    equality = kind == ConstraintType.EQUALITY
    if equality:
      if eq_type[cid] != EqType.TENDON:
        return
    elif kind != ConstraintType.LIMIT_TENDON and kind != ConstraintType.FRICTION_TENDON:
      return
    state = efc_state_in[w, row]
    if state == ConstraintState.SATISFIED:
      return
    count, start = nv, int(0)
    if wp.static(is_sparse):
      count = efc_J_rownnz_in[w, row]
      start = efc_J_rowadr_in[w, row]
    projected_adjoint = float(0.0)
    for k in range(count):
      if wp.static(is_sparse):
        i = efc_J_colind_in[w, 0, start + k]
        value = efc_J_in[w, 0, start + k]
      else:
        i = k
        value = efc_J_in[w, row, k]
      projected_adjoint += value * lam[w, i]
    if force_bar_in:
      projected_adjoint += force_bar_in[w, row]
    tendon1, tendon2 = cid, int(-1)
    scale, slope, length_delta = float(1.0), float(0.0), float(0.0)
    polynomial = vec12()
    solref, solimp, frictionloss = wp.vec2(), vec5(), float(0.0)
    if equality:
      tendon1 = eq_obj1id[cid]
      tendon2 = eq_obj2id[cid]
      solref = eq_solref[w % eq_solref.shape[0], cid]
      solimp = eq_solimp[w % eq_solimp.shape[0], cid]
      if tendon2 >= 0:
        length_delta = ten_length_in[w, tendon2] - tendon_length0[w % tendon_length0.shape[0], tendon2]
        polynomial = eq_data[w % eq_data.shape[0], cid]
        _, slope = util_misc.equality_polynomial(polynomial, length_delta)
    elif kind == ConstraintType.LIMIT_TENDON:
      bounds = tendon_range[w % tendon_range.shape[0], cid]
      length = ten_length_in[w, cid]
      scale = 1.0 if length - bounds[0] < bounds[1] - length else -1.0
      solref = tendon_solref_lim[w % tendon_solref_lim.shape[0], cid]
      solimp = tendon_solimp_lim[w % tendon_solimp_lim.shape[0], cid]
    else:
      solref = tendon_solref_fri[w % tendon_solref_fri.shape[0], cid]
      solimp = tendon_solimp_fri[w % tendon_solimp_fri.shape[0], cid]
      frictionloss = tendon_frictionloss[w % tendon_frictionloss.shape[0], cid]
    invweight = tendon_invweight0[w % tendon_invweight0.shape[0], tendon1]
    if tendon2 >= 0:
      invweight += tendon_invweight0[w % tendon_invweight0.shape[0], tendon2]
    dt = opt_timestep[w % opt_timestep.shape[0]]
    regularization = float(1.0)
    if wp.static(is_discrete):
      position = efc_pos_in[w, row] - efc_margin_in[w, row]
      regularization = efc_D_in[w, row] / _row_discrete_D(opt_disableflags, dt, solref, solimp, position, invweight, kind)
    grads = wp.grad(_constraint_contract)(
      efc_pos_in[w, row] - efc_margin_in[w, row],
      efc_vel_in[w, row],
      projected_adjoint,
      solref,
      solimp,
      frictionloss,
      invweight,
      dt,
      opt_disableflags,
      kind,
      state,
      efc_aref_in[w, row],
      efc_force_in[w, row],
      efc_D_in[w, row],
      Jaref[w, row],
      wp.static(is_discrete),
      regularization,
    )
    position_grad, velocity_grad, projection_grad = grads[0], grads[1], grads[2]
    solref_grad, solimp_grad, frictionloss_grad = grads[3], grads[4], grads[5]
    acceleration_bar = projected_adjoint * efc_D_in[w, row] if state == ConstraintState.QUADRATIC else 0.0
    for side in range(2):
      tendon = tendon1 if side == 0 else tendon2
      if tendon < 0:
        continue
      factor = scale if side == 0 else -slope
      if kind != ConstraintType.FRICTION_TENDON:
        wp.atomic_add(res_length_out, w, tendon, factor * position_grad)  # kernel_analyzer: ignore[atomic]
      slope_bar = float(0.0)
      first = ten_J_rowadr[tendon]
      for k in range(first, first + ten_J_rownnz[tendon]):
        dof = ten_J_colind[k]
        J = ten_J_in[w, k]
        J_bar = projection_grad * lam[w, dof] + velocity_grad * qvel_in[w, dof] + acceleration_bar * qacc_in[w, dof]
        wp.atomic_add(res_J_out, w, k, factor * J_bar)  # kernel_analyzer: ignore[atomic]
        wp.atomic_add(res_qvel_out, w, dof, factor * J * velocity_grad)  # kernel_analyzer: ignore[atomic]
        slope_bar -= J * J_bar
      if side == 1:
        curvature_bar = wp.grad(_joint_jacobian_contract)(length_delta, polynomial, -slope_bar)[0]
        wp.atomic_add(res_length_out, w, tendon, curvature_bar)  # kernel_analyzer: ignore[atomic]
    if equality:
      if eq_solref_grad_out:
        wp.atomic_sub(eq_solref_grad_out, w % eq_solref.shape[0], cid, solref_grad)  # kernel_analyzer: ignore[atomic]
      if eq_solimp_grad_out:
        wp.atomic_sub(eq_solimp_grad_out, w % eq_solimp.shape[0], cid, solimp_grad)  # kernel_analyzer: ignore[atomic]
    elif kind == ConstraintType.LIMIT_TENDON:
      if solref_lim_grad_out:
        wp.atomic_sub(solref_lim_grad_out, w % tendon_solref_lim.shape[0], cid, solref_grad)  # kernel_analyzer: ignore[atomic]
      if solimp_lim_grad_out:
        wp.atomic_sub(solimp_lim_grad_out, w % tendon_solimp_lim.shape[0], cid, solimp_grad)  # kernel_analyzer: ignore[atomic]
    else:
      if solref_fri_grad_out:
        wp.atomic_sub(solref_fri_grad_out, w % tendon_solref_fri.shape[0], cid, solref_grad)  # kernel_analyzer: ignore[atomic]
      if solimp_fri_grad_out:
        wp.atomic_sub(solimp_fri_grad_out, w % tendon_solimp_fri.shape[0], cid, solimp_grad)  # kernel_analyzer: ignore[atomic]
      if frictionloss_grad_out:
        wp.atomic_sub(
          frictionloss_grad_out, w % tendon_frictionloss.shape[0], cid, frictionloss_grad
        )  # kernel_analyzer: ignore[atomic]

  return kernel


def tendon_constraint_backward(m: Model, d: Data, lam: wp.array, Jaref: wp.array, bc: BackwardContext):
  """Adds active tendon limit, friction and equality residuals, including moment-arm curvature."""
  wp.launch(
    _tendon_constraint_residual(m.is_sparse, m.opt.integrator == IntegratorType.DISCRETE),
    (d.nworld, d.njmax),
    inputs=[
      m.nv,
      m.opt.timestep,
      m.opt.disableflags,
      m.eq_type,
      m.eq_obj1id,
      m.eq_obj2id,
      m.eq_solref,
      m.eq_solimp,
      m.eq_data,
      m.ten_J_rownnz,
      m.ten_J_rowadr,
      m.ten_J_colind,
      m.tendon_solref_lim,
      m.tendon_solimp_lim,
      m.tendon_solref_fri,
      m.tendon_solimp_fri,
      m.tendon_range,
      m.tendon_frictionloss,
      m.tendon_length0,
      m.tendon_invweight0,
      d.nefc,
      d.qvel,
      d.qacc,
      d.ten_J,
      d.ten_length,
      d.efc.type,
      d.efc.id,
      d.efc.J_rownnz,
      d.efc.J_rowadr,
      d.efc.J_colind,
      d.efc.J,
      d.efc.pos,
      d.efc.margin,
      d.efc.D,
      d.efc.vel,
      d.efc.aref,
      d.efc.force,
      d.efc.state,
      lam,
      Jaref,
      bc.sensor_adj_efc_force if bc.sensor_force_cotangent else None,
    ],
    outputs=[
      bc.res_ten_length,
      bc.res_ten_J,
      bc.res_qvel,
      m.tendon_solref_lim.grad,
      m.tendon_solimp_lim.grad,
      m.tendon_solref_fri.grad,
      m.tendon_solimp_fri.grad,
      m.tendon_frictionloss.grad,
      m.eq_solref.grad,
      m.eq_solimp.grad,
    ],
  )


# Contact residual VJP: gather spatial motion per contact, differentiate the cone
# force leaf, then scatter its cotangents over the same ancestor-dof walk.


@wp.func
def _frame_axis(frame: wp.mat33, i: int) -> wp.vec3:
  if i == 1:
    return wp.vec3(frame[1, 0], frame[1, 1], frame[1, 2])
  if i == 2:
    return wp.vec3(frame[2, 0], frame[2, 1], frame[2, 2])
  return wp.vec3(frame[0, 0], frame[0, 1], frame[0, 2])


@wp.func
def _friction(friction: vec5, i: int) -> float:
  # Static branches avoid a corrupt Warp adjoint from a runtime vector index.
  if i == 0:
    return friction[0]
  if i == 1:
    return friction[1]
  if i == 2:
    return friction[2]
  if i == 3:
    return friction[3]
  return friction[4]


@wp.func
def _row_jaref(Jqa: float, Jqv: float, k: float, b: float, imp: float, pos: float) -> float:
  return Jqa + k * imp * pos + b * Jqv


@wp.func
def _proj_row_spatial(Vsp: wp.spatial_vector, fm: wp.mat33, dimid: int) -> float:
  if dimid < 3:
    return wp.dot(_frame_axis(fm, dimid), wp.spatial_bottom(Vsp))
  return wp.dot(_frame_axis(fm, dimid - 3), wp.spatial_top(Vsp))


@wp.func
def _row_jaref_spatial(
  A: wp.spatial_vector, V: wp.spatial_vector, fm: wp.mat33, dimid: int, k: float, b: float, imp: float, pos: float
) -> float:
  """Returns a contact row's Jaref from contact-point spatial acceleration and velocity."""
  return _row_jaref(_proj_row_spatial(A, fm, dimid), _proj_row_spatial(V, fm, dimid), k, b, imp, pos)


@wp.func
def _proj_edge_spatial(Vsp: wp.spatial_vector, fm: wp.mat33, fric: vec5, e: int, condim: int) -> float:
  """Projects a contact-point spatial motion onto pyramidal edge e."""
  c = _proj_row_spatial(Vsp, fm, 0)
  if condim > 1:
    dimid2 = e / 2 + 1
    fs = _friction(fric, dimid2 - 1) * (1.0 - 2.0 * float(e % 2))
    c += fs * _proj_row_spatial(Vsp, fm, dimid2)
  return c


@wp.func
def _surface_row(surfacevel: wp.vec3, dimid: int) -> float:
  """Returns the surface velocity constraint._add_surface_vel adds to frictional row dimid."""
  if dimid >= 1 and dimid <= 3:
    return surfacevel[dimid - 1]
  return 0.0


@wp.func
def _contact_force_contract(
  # In:
  fm: wp.mat33,
  fric: vec5,
  V: wp.spatial_vector,
  A: wp.spatial_vector,
  pos: float,
  dt: float,
  imp_isq: float,
  invweight: float,
  solref: wp.vec2,
  solreffriction: wp.vec2,
  solimp: vec5,
  disableflags: int,
  condim: int,
  st: int,
  active_edges: int,
  force_bar: vec10,
  is_elliptic: bool,
  adhesion: float,
  surfacevel: wp.vec3,
  is_discrete: bool,
  regularization: float,
):
  """Contract the local force law with a fixed row cotangent, preserving the forward branch.

  Contact adhesion raises the normal row's aref (each pyramid edge's) by adhesion / D, as in
  constraint._efc_contact_update, and surface velocity adds to the frictional rows' velocity, as
  in constraint._add_surface_vel. Under the discrete integrator, the rows take the discrete D and
  aref, their D scaled by regularization, regularize_constraint's factor (one per contact, from
  its normal row), held fixed. An elliptic contact's friction rows then have their own D, with no
  refsafe, aref = -b Jv / (1 + h b), and the cone's mu scales by sqrt(D0 / D1), as solver has it.
  """
  if is_elliptic:
    if st == ConstraintState.SATISFIED:
      return 0.0
  kbimp = constraint._contact_kbimp(disableflags, dt, solref, solimp, pos, is_discrete)
  k = kbimp[0]
  b = kbimp[1]
  imp = kbimp[2]
  D0 = constraint._efc_D(invweight, imp)
  phi = float(0.0)

  if is_elliptic:
    ref_t = solref
    if solreffriction[0] != 0.0 or solreffriction[1] != 0.0:
      ref_t = solreffriction
    b_t = constraint._contact_kbimp(disableflags, dt, ref_t, solimp, pos, is_discrete)[1]
    mu = fric[0] * imp_isq
    # D_t / scale_j is friction row j's D.
    D_t = D0
    if is_discrete:
      # constraint._efc_contact_update builds the friction rows' D from the normal solref, without
      # refsafe; only their aref takes solreffriction.
      D_t = _discrete_coefficients(disableflags, dt, solref, k, b, imp, invweight, False)[0] * regularization
      coefficients = _discrete_coefficients(disableflags, dt, solref, k, b, imp, invweight, True)
      D0 = coefficients[0] * regularization
      k, b = coefficients[1], coefficients[2]
      mu = fric[0] * wp.sqrt(D0 / (D_t / (imp_isq * imp_isq)))
      b_t = b_t / (1.0 + dt * b_t)

    if (condim > 1) and (st == ConstraintState.CONE):  # middle zone: cone-coupled forces, shared N/T
      N = (_row_jaref_spatial(A, V, fm, 0, k, b, imp, pos) - adhesion / D0) * mu
      TT = float(0.0)
      for j in range(1, _MAXCONDIM):
        if j < condim:
          tj = (_row_jaref_spatial(A, V, fm, j, 0.0, b_t, 0.0, 0.0) + b_t * _surface_row(surfacevel, j)) * _friction(
            fric, j - 1
          )
          TT += tj * tj
      T = wp.sqrt(wp.max(TT, MJ_MINVAL * MJ_MINVAL))
      fn = solver._eval_elliptic_middle(N, T, D0, mu, 0.0, True)[0]
      phi += fn * force_bar[0]
      for j in range(1, _MAXCONDIM):
        if j < condim:
          frij = _friction(fric, j - 1)
          uj = _row_jaref_spatial(A, V, fm, j, 0.0, b_t, 0.0, 0.0) + b_t * _surface_row(surfacevel, j)
          fj = solver._eval_elliptic_middle(N, T, D0, mu, uj * frij * frij, False)[0]
          phi += fj * force_bar[j]
    else:  # bottom zone / frictionless: each row force = -D_row * Jaref_row
      f0 = -D0 * (_row_jaref_spatial(A, V, fm, 0, k, b, imp, pos) - adhesion / D0)
      phi += f0 * force_bar[0]
      imp_isq2 = imp_isq * imp_isq
      for j in range(1, _MAXCONDIM):
        if j < condim:
          scale = imp_isq2
          if j > 1:
            frij = _friction(fric, j - 1)
            scale *= fric[0] * fric[0] / (frij * frij)
          Dj = D_t / scale
          fj = -Dj * (_row_jaref_spatial(A, V, fm, j, 0.0, b_t, 0.0, 0.0) + b_t * _surface_row(surfacevel, j))
          phi += fj * force_bar[j]
  else:  # pyramidal: 2*(condim-1) edges (1 if condim==1); each edge an independent force
    invweight = _pyramid_invweight(invweight, fric, imp_isq, condim)
    D = float(0.0)
    if is_discrete:
      coefficients = _discrete_coefficients(disableflags, dt, solref, k, b, imp, invweight, True)
      D = coefficients[0] * regularization
      k, b = coefficients[1], coefficients[2]
    else:
      D = constraint._efc_D(invweight, imp)
    edge_adhesion = adhesion
    if condim > 1:
      edge_adhesion = adhesion / float(2 * (condim - 1))
    for e in range(_MAX_PYRAMID_EDGES):
      # The caller sets bits only for this contact's active edges.
      if (active_edges & (1 << e)) != 0:
        Jqve = _proj_edge_spatial(V, fm, fric, e, condim)
        if condim > 1:
          dimid = e / 2 + 1
          Jqve += (1.0 - 2.0 * float(e % 2)) * _friction(fric, dimid - 1) * _surface_row(surfacevel, dimid)
        Jqae = _proj_edge_spatial(A, fm, fric, e, condim)
        fe = -D * (_row_jaref(Jqae, Jqve, k, b, imp, pos) - edge_adhesion / D)
        phi += fe * force_bar[e]

  return phi


@wp.func
def _contact_jacobian_contract(
  # In:
  fm: wp.mat33,
  fric: vec5,
  Z: wp.spatial_vector,
  force: vec10,
  condim: int,
  is_elliptic: bool,
):
  """Contract J @ lambda with the recorded force, which is zero on inactive rows."""
  phi = float(0.0)
  if is_elliptic:
    for i in range(_MAXCONDIM):
      if i < condim:
        phi -= force[i] * _proj_row_spatial(Z, fm, i)
  else:
    rows = 1 if condim == 1 else 2 * (condim - 1)
    for i in range(_MAX_PYRAMID_EDGES):
      if i < rows:
        phi -= force[i] * _proj_edge_spatial(Z, fm, fric, i, condim)
  return phi


@wp.func
def _contact_material_vjp(
  # Model:
  ngeom: int,
  geom_priority: wp.array[int],
  geom_friction: wp.array2d[wp.vec3],
  pair_friction: wp.array2d[vec5],
  nxn_pairid: wp.array[wp.vec2i],
  # In:
  geom: wp.vec2i,
  w: int,
  friction_bar: vec5,
  geom_friction_grad: bool,
  pair_friction_grad: bool,
  # Out:
  geom_friction_grad_out: wp.array2d[wp.vec3],
  pair_friction_grad_out: wp.array2d[vec5],
):
  """Maps contact friction cotangents to geom or explicit-pair parameter gradients."""
  # Recover the same explicit-pair selection used by the broadphase.
  pairid = nxn_pairid[math.upper_tri_index(ngeom, wp.min(geom[0], geom[1]), wp.max(geom[0], geom[1]))][0]
  if pairid >= 0:
    if pair_friction_grad:
      pair_worldid = w % pair_friction.shape[0]
      friction = pair_friction[pair_worldid, pairid]
      grad = vec5(0.0)
      for i in range(5):
        if friction[i] > MJ_MINMU:
          grad[i] = -friction_bar[i]
      wp.atomic_add(pair_friction_grad_out, pair_worldid, pairid, grad)  # kernel_analyzer: ignore[atomic]
  elif geom_friction_grad:
    grad1, grad2 = model_adjoint.geom_friction_vjp(geom_priority, geom_friction, geom, w, friction_bar)
    model_worldid = w % geom_friction.shape[0]
    wp.atomic_add(geom_friction_grad_out, model_worldid, geom[0], grad1)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(geom_friction_grad_out, model_worldid, geom[1], grad2)  # kernel_analyzer: ignore[atomic]


@wp.func
def _contact_dof(
  # Model:
  body_rootid: wp.array[int],
  # Data in:
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  worldid: int,
  pos: wp.vec3,
  body0: int,
  body1: int,
  dof0: int,
  dof1: int,
):
  """Returns the next contact dof, its sign, root, COM offset and unsigned Jacobian column."""
  dofid = dof0
  side = -1.0
  body = body0
  if dof1 > dof0:
    dofid = dof1
    side = 1.0
    body = body1
  root = body_rootid[body]
  offset = pos - subtree_com_in[worldid, root]
  cdof = cdof_in[worldid, dofid]
  jacr = wp.spatial_top(cdof)
  return dofid, side, root, offset, wp.spatial_vector(jacr, wp.spatial_bottom(cdof) + wp.cross(jacr, offset))


@cache_kernel
def _contact_residual(
  cone_type: int, geom_friction_grad: bool, pair_friction_grad: bool, force_cotangent: bool = False, is_discrete: bool = False
):
  """Gathers, differentiates and scatters one contact with scalar generated adjoints.

  With force_cotangent, force_bar_in is an additional efc_force cotangent whose direct partials
  (at fixed qacc) enter with the residual's sign convention.
  """
  IS_ELLIPTIC = cone_type == ConeType.ELLIPTIC

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    ngeom: int,
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    opt_impratio_invsqrt: wp.array[float],
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_invweight0: wp.array2d[wp.vec2],
    dof_parentid: wp.array[int],
    geom_bodyid: wp.array[int],
    geom_priority: wp.array[int],
    geom_friction: wp.array2d[wp.vec3],
    pair_friction: wp.array2d[vec5],
    nxn_pairid: wp.array[wp.vec2i],
    # Data in:
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_friction_in: wp.array[vec5],
    contact_solref_in: wp.array[wp.vec2],
    contact_solreffriction_in: wp.array[wp.vec2],
    contact_solimp_in: wp.array[vec5],
    contact_dim_in: wp.array[int],
    contact_geom_in: wp.array[wp.vec2i],
    contact_efc_address_in: wp.array2d[int],
    contact_worldid_in: wp.array[int],
    contact_adhesion_in: wp.array[float],
    contact_surfacevel_in: wp.array[wp.vec3],
    efc_pos_in: wp.array2d[float],
    efc_margin_in: wp.array2d[float],
    efc_D_in: wp.array2d[float],
    efc_force_in: wp.array2d[float],
    efc_state_in: wp.array2d[int],
    nacon_in: wp.array[int],
    # In:
    lam: wp.array2d[float],
    force_bar_in: wp.array2d[float],
    # Out:
    res_qvel_out: wp.array2d[float],
    res_cdof_out: wp.array2d[wp.spatial_vector],
    res_subtree_com_out: wp.array2d[wp.vec3],
    res_contact_pos_out: wp.array[wp.vec3],
    res_contact_frame_out: wp.array[wp.mat33],
    res_contact_surfacevel_out: wp.array[wp.vec3],
    res_efc_pos_out: wp.array2d[float],
    geom_friction_grad_out: wp.array2d[wp.vec3],
    pair_friction_grad_out: wp.array2d[vec5],
  ):
    cid = wp.tid()
    if cid >= nacon_in[0]:
      return
    w = contact_worldid_in[cid]
    e0 = contact_efc_address_in[cid, 0]
    if e0 < 0:
      return
    geom = contact_geom_in[cid]
    if geom[0] < 0 or geom[1] < 0:
      return
    st = efc_state_in[w, e0]
    condim = contact_dim_in[cid]
    active_edges = int(0)
    if wp.static(IS_ELLIPTIC):
      if st == ConstraintState.SATISFIED:
        return
    else:
      ndim = 1 if condim == 1 else 2 * (condim - 1)
      for edge in range(_MAX_PYRAMID_EDGES):
        if edge < ndim:
          row = contact_efc_address_in[cid, edge]
          if row >= 0 and efc_state_in[w, row] != ConstraintState.SATISFIED:
            active_edges = active_edges | (1 << edge)
      if active_edges == 0:
        return

    # Gather spatial velocity (V), acceleration (A), and cotangent (Z) at the contact point.
    b0 = body_weldid[geom_bodyid[geom[0]]]
    b1 = body_weldid[geom_bodyid[geom[1]]]
    p = contact_pos_in[cid]
    V = wp.spatial_vector()
    A = wp.spatial_vector()
    Z = wp.spatial_vector()
    d0 = body_dofadr[b0] + body_dofnum[b0] - 1
    d1 = body_dofadr[b1] + body_dofnum[b1] - 1
    while wp.max(d0, d1) >= 0 and d0 != d1:  # dofs shared by both chains cancel
      i, side, root, off, column = _contact_dof(body_rootid, subtree_com_in, cdof_in, w, p, b0, b1, d0, d1)
      h = side * column  # top=angular, bottom=linear (cdof convention)
      V += h * qvel_in[w, i]
      A += h * qacc_in[w, i]
      Z += h * lam[w, i]
      d0, d1 = constraint._dof_chain_advance(dof_parentid, d0, d1, 1)

    # Differentiate phi with Warp's generated adjoint.
    dt = opt_timestep[w % opt_timestep.shape[0]]
    imp_isq = opt_impratio_invsqrt[w % opt_impratio_invsqrt.shape[0]]
    model_worldid = w % body_invweight0.shape[0]
    invweight = (
      body_invweight0[model_worldid, geom_bodyid[geom[0]]][0] + body_invweight0[model_worldid, geom_bodyid[geom[1]]][0]
    )
    # Product rule for -J.T @ f: differentiate J with the recorded force, then
    # differentiate the local force law with its cotangent -J @ lambda.
    frame = contact_frame_in[cid]
    friction = contact_friction_in[cid]
    force_ref = vec10()
    for i in range(contact_efc_address_in.shape[1]):
      row = contact_efc_address_in[cid, i]
      if row >= 0:
        force_ref[i] = efc_force_in[w, row]
    jacobian_derivatives = wp.grad(_contact_jacobian_contract)(frame, friction, Z, force_ref, condim, wp.static(IS_ELLIPTIC))
    # The residual is M qacc - qfrc_smooth - J.T f, so res = -(J lam + force_bar_in) . df/dx.
    force_bar = jacobian_derivatives[3]
    if wp.static(force_cotangent):
      for i in range(contact_efc_address_in.shape[1]):
        row = contact_efc_address_in[cid, i]
        if row >= 0:
          force_bar[i] = force_bar[i] - force_bar_in[w, row]
    regularization = float(1.0)
    if wp.static(is_discrete):
      regularization = efc_D_in[w, e0] / _contact_discrete_D(
        opt_disableflags,
        dt,
        contact_solref_in[cid],
        contact_solimp_in[cid],
        efc_pos_in[w, e0] - efc_margin_in[w, e0],
        invweight,
        contact_friction_in[cid],
        imp_isq,
        condim,
        IS_ELLIPTIC,
      )
    force_derivatives = wp.grad(_contact_force_contract)(
      frame,
      friction,
      V,
      A,
      efc_pos_in[w, e0] - efc_margin_in[w, e0],
      dt,
      imp_isq,
      invweight,
      contact_solref_in[cid],
      contact_solreffriction_in[cid],
      contact_solimp_in[cid],
      opt_disableflags,
      condim,
      st,
      active_edges,
      force_bar,
      wp.static(IS_ELLIPTIC),
      contact_adhesion_in[cid],
      contact_surfacevel_in[cid],
      wp.static(is_discrete),
      regularization,
    )
    frame_bar = force_derivatives[0] + jacobian_derivatives[0]
    friction_bar = force_derivatives[1] + jacobian_derivatives[1]
    Vb, Ab, Zb = force_derivatives[2], force_derivatives[3], jacobian_derivatives[2]
    pos_bar = force_derivatives[4]
    res_contact_frame_out[cid] += frame_bar
    if res_contact_surfacevel_out:
      res_contact_surfacevel_out[cid] = force_derivatives[18]
    wp.atomic_add(res_efc_pos_out, w, e0, pos_bar)  # kernel_analyzer: ignore[atomic]
    if wp.static(geom_friction_grad or pair_friction_grad):
      _contact_material_vjp(
        ngeom,
        geom_priority,
        geom_friction,
        pair_friction,
        nxn_pairid,
        geom,
        w,
        friction_bar,
        wp.static(geom_friction_grad),
        wp.static(pair_friction_grad),
        geom_friction_grad_out,
        pair_friction_grad_out,
      )

    # Reload contact geometry to keep register lifetimes short, then scatter over the same DOFs.
    b0 = body_weldid[geom_bodyid[geom[0]]]
    b1 = body_weldid[geom_bodyid[geom[1]]]
    p = contact_pos_in[cid]
    cpos_acc = wp.vec3(0.0)
    d0 = body_dofadr[b0] + body_dofnum[b0] - 1
    d1 = body_dofadr[b1] + body_dofnum[b1] - 1
    while wp.max(d0, d1) >= 0 and d0 != d1:
      i, side, root, off, column = _contact_dof(body_rootid, subtree_com_in, cdof_in, w, p, b0, b1, d0, d1)
      a = wp.spatial_top(column)
      h = side * column
      # dphi/dqvel_i = h_i*Vbar
      wp.atomic_add(res_qvel_out, w, i, wp.dot(h, Vb))  # kernel_analyzer: ignore[atomic]
      G = side * (qvel_in[w, i] * Vb + qacc_in[w, i] * Ab + lam[w, i] * Zb)  # cotangent on raw jac column
      Ga = wp.spatial_top(G)
      Gl = wp.spatial_bottom(G)
      wp.atomic_add(res_cdof_out, w, i, wp.spatial_vector(Ga + wp.cross(off, Gl), Gl))  # kernel_analyzer: ignore[atomic]
      cpos_acc += wp.cross(Gl, a)  # d(off=p-com)/dp
      # doff/dcom = -doff/dp
      wp.atomic_add(res_subtree_com_out, w, root, wp.cross(a, Gl))  # kernel_analyzer: ignore[atomic]
      d0, d1 = constraint._dof_chain_advance(dof_parentid, d0, d1, 1)
    res_contact_pos_out[cid] += cpos_acc

  return kernel


@cache_kernel
def _contact_force_qacc(cone_type: int, is_discrete: bool = False):
  """Maps an efc_force cotangent through the contact force law to qacc, at the forward states."""
  IS_ELLIPTIC = cone_type == ConeType.ELLIPTIC

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    opt_impratio_invsqrt: wp.array[float],
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_invweight0: wp.array2d[wp.vec2],
    dof_parentid: wp.array[int],
    geom_bodyid: wp.array[int],
    # Data in:
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_friction_in: wp.array[vec5],
    contact_solref_in: wp.array[wp.vec2],
    contact_solreffriction_in: wp.array[wp.vec2],
    contact_solimp_in: wp.array[vec5],
    contact_dim_in: wp.array[int],
    contact_geom_in: wp.array[wp.vec2i],
    contact_efc_address_in: wp.array2d[int],
    contact_worldid_in: wp.array[int],
    contact_adhesion_in: wp.array[float],
    contact_surfacevel_in: wp.array[wp.vec3],
    efc_pos_in: wp.array2d[float],
    efc_margin_in: wp.array2d[float],
    efc_D_in: wp.array2d[float],
    efc_state_in: wp.array2d[int],
    nacon_in: wp.array[int],
    # In:
    force_bar_in: wp.array2d[float],
    # Out:
    adj_qacc_out: wp.array2d[float],
  ):
    cid = wp.tid()
    if cid >= nacon_in[0]:
      return
    w = contact_worldid_in[cid]
    e0 = contact_efc_address_in[cid, 0]
    if e0 < 0:
      return
    geom = contact_geom_in[cid]
    if geom[0] < 0 or geom[1] < 0:
      return
    st = efc_state_in[w, e0]
    condim = contact_dim_in[cid]
    active_edges = int(0)
    if wp.static(IS_ELLIPTIC):
      if st == ConstraintState.SATISFIED:
        return
    else:
      ndim = 1 if condim == 1 else 2 * (condim - 1)
      for edge in range(_MAX_PYRAMID_EDGES):
        if edge < ndim:
          row = contact_efc_address_in[cid, edge]
          if row >= 0 and efc_state_in[w, row] != ConstraintState.SATISFIED:
            active_edges = active_edges | (1 << edge)
      if active_edges == 0:
        return
    force_bar = vec10()
    for i in range(contact_efc_address_in.shape[1]):
      row = contact_efc_address_in[cid, i]
      if row >= 0:
        force_bar[i] = force_bar_in[w, row]

    b0 = body_weldid[geom_bodyid[geom[0]]]
    b1 = body_weldid[geom_bodyid[geom[1]]]
    p = contact_pos_in[cid]
    V = wp.spatial_vector()
    A = wp.spatial_vector()
    d0 = body_dofadr[b0] + body_dofnum[b0] - 1
    d1 = body_dofadr[b1] + body_dofnum[b1] - 1
    while wp.max(d0, d1) >= 0 and d0 != d1:
      i, side, root, off, column = _contact_dof(body_rootid, subtree_com_in, cdof_in, w, p, b0, b1, d0, d1)
      h = side * column
      V += h * qvel_in[w, i]
      A += h * qacc_in[w, i]
      d0, d1 = constraint._dof_chain_advance(dof_parentid, d0, d1, 1)

    dt = opt_timestep[w % opt_timestep.shape[0]]
    imp_isq = opt_impratio_invsqrt[w % opt_impratio_invsqrt.shape[0]]
    model_worldid = w % body_invweight0.shape[0]
    invweight = (
      body_invweight0[model_worldid, geom_bodyid[geom[0]]][0] + body_invweight0[model_worldid, geom_bodyid[geom[1]]][0]
    )
    regularization = float(1.0)
    if wp.static(is_discrete):
      regularization = efc_D_in[w, e0] / _contact_discrete_D(
        opt_disableflags,
        dt,
        contact_solref_in[cid],
        contact_solimp_in[cid],
        efc_pos_in[w, e0] - efc_margin_in[w, e0],
        invweight,
        contact_friction_in[cid],
        imp_isq,
        condim,
        IS_ELLIPTIC,
      )
    force_derivatives = wp.grad(_contact_force_contract)(
      contact_frame_in[cid],
      contact_friction_in[cid],
      V,
      A,
      efc_pos_in[w, e0] - efc_margin_in[w, e0],
      dt,
      imp_isq,
      invweight,
      contact_solref_in[cid],
      contact_solreffriction_in[cid],
      contact_solimp_in[cid],
      opt_disableflags,
      condim,
      st,
      active_edges,
      force_bar,
      wp.static(IS_ELLIPTIC),
      contact_adhesion_in[cid],
      contact_surfacevel_in[cid],
      wp.static(is_discrete),
      regularization,
    )
    Ab = force_derivatives[3]

    d0 = body_dofadr[b0] + body_dofnum[b0] - 1
    d1 = body_dofadr[b1] + body_dofnum[b1] - 1
    while wp.max(d0, d1) >= 0 and d0 != d1:
      i, side, root, off, column = _contact_dof(body_rootid, subtree_com_in, cdof_in, w, p, b0, b1, d0, d1)
      wp.atomic_add(adj_qacc_out, w, i, wp.dot(side * column, Ab))  # kernel_analyzer: ignore[atomic]
      d0, d1 = constraint._dof_chain_advance(dof_parentid, d0, d1, 1)

  return kernel


def contact_force_qacc(m: Model, d_out: Data, d_bwd: Data, force_bar: wp.array, adj_qacc: wp.array):
  """Adds an efc_force cotangent's dependence through qacc to adj_qacc, before the IFT solve."""
  wp.launch(
    _contact_force_qacc(int(m.opt.cone), m.opt.integrator == IntegratorType.DISCRETE),
    dim=d_bwd.naconmax,
    inputs=[
      m.opt.timestep,
      m.opt.disableflags,
      m.opt.impratio_invsqrt,
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_invweight0,
      m.dof_parentid,
      m.geom_bodyid,
      d_bwd.qvel,
      d_bwd.qacc,
      d_bwd.subtree_com,
      d_bwd.cdof,
      d_bwd.contact.pos,
      d_bwd.contact.frame,
      d_bwd.contact.friction,
      d_bwd.contact.solref,
      d_bwd.contact.solreffriction,
      d_bwd.contact.solimp,
      d_bwd.contact.dim,
      d_bwd.contact.geom,
      d_bwd.contact.efc_address,
      d_bwd.contact.worldid,
      d_bwd.contact.adhesion,
      d_bwd.contact.surfacevel,
      d_bwd.efc.pos,
      d_bwd.efc.margin,
      d_bwd.efc.D,
      d_out.efc.state,
      d_bwd.nacon,
      force_bar,
    ],
    outputs=[adj_qacc],
  )


@wp.kernel
def _noncontact_force_qacc(
  # Model:
  is_sparse: bool,
  # Data in:
  nefc_in: wp.array[int],
  efc_type_in: wp.array2d[int],
  efc_J_rownnz_in: wp.array2d[int],
  efc_J_rowadr_in: wp.array2d[int],
  efc_J_colind_in: wp.array3d[int],
  efc_J_in: wp.array3d[float],
  efc_D_in: wp.array2d[float],
  efc_state_in: wp.array2d[int],
  # In:
  force_bar_in: wp.array2d[float],
  # Out:
  adj_qacc_out: wp.array2d[float],
):
  """A quadratic non-contact row's force is -D (J qacc - aref): its qacc cotangent is -bar D J."""
  worldid, row = wp.tid()
  if row >= nefc_in[worldid]:
    return
  kind = efc_type_in[worldid, row]
  if (
    kind == ConstraintType.CONTACT_FRICTIONLESS
    or kind == ConstraintType.CONTACT_PYRAMIDAL
    or kind == ConstraintType.CONTACT_ELLIPTIC
  ):
    return
  if efc_state_in[worldid, row] != ConstraintState.QUADRATIC:
    return
  scale = -force_bar_in[worldid, row] * efc_D_in[worldid, row]
  if scale == 0.0:
    return
  if is_sparse:
    rowadr = efc_J_rowadr_in[worldid, row]
    for k in range(efc_J_rownnz_in[worldid, row]):
      wp.atomic_add(
        adj_qacc_out, worldid, efc_J_colind_in[worldid, 0, rowadr + k], scale * efc_J_in[worldid, 0, rowadr + k]
      )  # kernel_analyzer: ignore[atomic]
  else:
    for i in range(efc_J_in.shape[2]):
      wp.atomic_add(adj_qacc_out, worldid, i, scale * efc_J_in[worldid, row, i])  # kernel_analyzer: ignore[atomic]


def noncontact_force_qacc(m: Model, d_out: Data, d_bwd: Data, force_bar: wp.array, adj_qacc: wp.array):
  """Adds the non-contact rows' efc_force cotangent dependence through qacc to adj_qacc.

  Before the IFT solve the backward scratch holds no constraint states, so they come from d_out.
  """
  wp.launch(
    _noncontact_force_qacc,
    dim=(d_bwd.nworld, d_bwd.njmax),
    inputs=[
      m.is_sparse,
      d_bwd.nefc,
      d_bwd.efc.type,
      d_bwd.efc.J_rownnz,
      d_bwd.efc.J_rowadr,
      d_bwd.efc.J_colind,
      d_bwd.efc.J,
      d_bwd.efc.D,
      d_out.efc.state,
      force_bar,
    ],
    outputs=[adj_qacc],
  )


@wp.func
def noslip_elliptic_contract(
  # In:
  fm: wp.mat33,
  fric: vec5,
  V: wp.spatial_vector,
  A: wp.spatial_vector,
  pos: float,
  surfacevel: wp.vec3,
  dt: float,
  solref: wp.vec2,
  solreffriction: wp.vec2,
  solimp: vec5,
  disableflags: int,
  condim: int,
  sliding: bool,
  normal: float,
  weight: vec5,
):
  """noslip_adjoint's final residual elliptic friction terms at fixed qacc and J w.

  Stuck: sum_j v_j r_j. Sliding: -sum_j (J_j w) phi_j with phi = -normal mu^2 r / |mu r|.
  r_j = J_j qacc - aref_j, aref_j = -b (J_j qvel + surface velocity), as in the forward.
  """
  ref_t = solref
  if solreffriction[0] != 0.0 or solreffriction[1] != 0.0:
    ref_t = solreffriction
  b_t = constraint._contact_kbimp(disableflags, dt, ref_t, solimp, pos, False)[1]
  linear = float(0.0)
  s2 = float(0.0)
  weighted = float(0.0)
  for j in range(1, 6):
    if j < condim:
      rj = _row_jaref_spatial(A, V, fm, j, 0.0, b_t, 0.0, 0.0) + b_t * _surface_row(surfacevel, j)
      wj = _friction(weight, j - 1)
      mu = _friction(fric, j - 1)
      linear += wj * rj
      s2 += mu * mu * rj * rj
      weighted += wj * mu * mu * rj
  result = linear
  if sliding:
    result = normal * weighted / wp.sqrt(s2)
  return result


@wp.func
def _surfacevel_contract(
  # In:
  pos: wp.vec3,
  frame: wp.mat33,
  body_pos0: wp.vec3,
  body_quat0: wp.quat,
  local_pos0: wp.vec3,
  local_quat0: wp.quat,
  body_pos1: wp.vec3,
  body_quat1: wp.quat,
  local_pos1: wp.vec3,
  local_quat1: wp.quat,
  surface0: vec6,
  surface1: vec6,
  surfacevel_bar: wp.vec3,
):
  """Returns surfacevel_bar . collision_driver._contact_surfacevel with geom frames on bodies."""
  linear = wp.vec3(0.0)
  angular = wp.vec3(0.0)
  for side in range(2):
    body_pos, body_quat, local_pos, local_quat, surface = body_pos0, body_quat0, local_pos0, local_quat0, surface0
    sign = -1.0
    if side == 1:
      body_pos, body_quat, local_pos, local_quat, surface = body_pos1, body_quat1, local_pos1, local_quat1, surface1
      sign = 1.0
    rot = math.quat_to_mat(math.mul_quat(body_quat, local_quat))
    geom_pos = body_pos + math.rot_vec_quat(local_pos, body_quat)
    spin = rot @ wp.vec3(surface[3], surface[4], surface[5])
    linear += sign * (rot @ wp.vec3(surface[0], surface[1], surface[2]) + wp.cross(spin, pos - geom_pos))
    angular += sign * spin
  surfacevel = wp.vec3(wp.dot(frame[1], linear), wp.dot(frame[2], linear), wp.dot(frame[0], angular))
  return wp.dot(surfacevel_bar, surfacevel)


@wp.kernel
def _surfacevel_vjp(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  geom_bodyid: wp.array[int],
  geom_pos: wp.array2d[wp.vec3],
  geom_quat: wp.array2d[wp.quat],
  geom_surfacevel: wp.array2d[vec6],
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  contact_pos_in: wp.array[wp.vec3],
  contact_frame_in: wp.array[wp.mat33],
  contact_geom_in: wp.array[wp.vec2i],
  contact_worldid_in: wp.array[int],
  nacon_in: wp.array[int],
  # In:
  surfacevel_bar_in: wp.array[wp.vec3],
  # Out:
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  res_contact_pos_out: wp.array[wp.vec3],
  res_contact_frame_out: wp.array[wp.mat33],
):
  """Maps contact.surfacevel residual VJPs to contact poses and the geoms' body frames."""
  cid = wp.tid()
  if cid >= nacon_in[0]:
    return
  geom = contact_geom_in[cid]
  if geom[0] < 0 and geom[1] < 0:
    return
  surfacevel_bar = surfacevel_bar_in[cid]
  if wp.length_sq(surfacevel_bar) == 0.0:
    return
  w = contact_worldid_in[cid]
  # A flex side (geom -1) has no surface velocity, as in collision_driver._contact_surfacevel.
  g0, g1 = wp.max(geom[0], 0), wp.max(geom[1], 0)
  body0, body1 = geom_bodyid[g0], geom_bodyid[g1]
  surface0 = wp.where(geom[0] >= 0, geom_surfacevel[w % geom_surfacevel.shape[0], g0], vec6(0.0))
  surface1 = wp.where(geom[1] >= 0, geom_surfacevel[w % geom_surfacevel.shape[0], g1], vec6(0.0))
  # Each geom frame in its body's inertial frame.
  inverse0 = math.quat_inv(body_iquat[w % body_iquat.shape[0], body0])
  inverse1 = math.quat_inv(body_iquat[w % body_iquat.shape[0], body1])
  local_pos0 = math.rot_vec_quat(geom_pos[w % geom_pos.shape[0], g0] - body_ipos[w % body_ipos.shape[0], body0], inverse0)
  local_pos1 = math.rot_vec_quat(geom_pos[w % geom_pos.shape[0], g1] - body_ipos[w % body_ipos.shape[0], body1], inverse1)
  local_quat0 = math.mul_quat(inverse0, geom_quat[w % geom_quat.shape[0], g0])
  local_quat1 = math.mul_quat(inverse1, geom_quat[w % geom_quat.shape[0], g1])
  grads = wp.grad(_surfacevel_contract)(
    contact_pos_in[cid],
    contact_frame_in[cid],
    xipos_in[w, body0],
    xiquat_in[w, body0],
    local_pos0,
    local_quat0,
    xipos_in[w, body1],
    xiquat_in[w, body1],
    local_pos1,
    local_quat1,
    surface0,
    surface1,
    surfacevel_bar,
  )
  res_contact_pos_out[cid] += grads[0]
  res_contact_frame_out[cid] += grads[1]
  if geom[0] >= 0:
    wp.atomic_add(adj_xipos_out, w, body0, grads[2])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, w, body0, grads[3])  # kernel_analyzer: ignore[atomic]
  if geom[1] >= 0:
    wp.atomic_add(adj_xipos_out, w, body1, grads[6])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, w, body1, grads[7])  # kernel_analyzer: ignore[atomic]


def surfacevel_backward(m: Model, d: Data, d_bwd: Data, res_qpos: wp.array, bc: BackwardContext):
  """Adds contact surface velocity's residual VJP to contact pose cotangents and res_qpos."""
  for array in (bc.frame_adj_xipos, bc.frame_adj_xiquat, bc.frame_adj_cdof, bc.frame_adj_subtree_com):
    array.zero_()
  wp.launch(
    _surfacevel_vjp,
    dim=d_bwd.naconmax,
    inputs=[
      m.body_ipos,
      m.body_iquat,
      m.geom_bodyid,
      m.geom_pos,
      m.geom_quat,
      m.geom_surfacevel,
      d_bwd.xipos,
      d_bwd.xiquat,
      d_bwd.contact.pos,
      d_bwd.contact.frame,
      d_bwd.contact.geom,
      d_bwd.contact.worldid,
      d_bwd.nacon,
      bc.res_contact_surfacevel,
    ],
    outputs=[bc.frame_adj_xipos, bc.frame_adj_xiquat, bc.adj_contact_pos, bc.adj_contact_frame],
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
    # Surfaces on mocap bodies move with the mocap inputs, which kinematics_qpos_vjp holds fixed.
    smooth_kinematics_adjoint.kinematics_mocap_backward(
      m,
      d_bwd,
      bc,
      adj_xipos=bc.frame_adj_xipos,
      adj_xiquat=bc.frame_adj_xiquat,
      adj_subtree_com=bc.frame_adj_subtree_com,
      adj_cdof=bc.frame_adj_cdof,
    )
