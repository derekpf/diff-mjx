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

"""Reverse of the discrete integrator's effective metric.

The discrete integrator solves the constrained step in the metric M_hat = M + h B + h^2 K, the
mass matrix plus the damping and stiffness Jacobians, with the forces shifted by c = -h K v
(derivative.eff_build, eff_shift, eff_actuation). Its residual is the Euler step's plus
(M_hat - M) qacc - c, and adjoint.solve_backward solves for its multipliers with the Newton
Hessian, which holds M_hat. This module adds that difference's vector-Jacobian products, for
joints, tendons and actuators, with b and k their damping and stiffness slopes (free and ball
joints take k at the norm of their displacement), and transposes the gyroscopic solve of free
bodies that nothing couples (forward._discrete_free_gyro). fluid_adjoint adds the fluid drag's
metric term and smooth_flex_adjoint the flexes' stretch, bending, rod and interpolated terms.

The constraint rows' discrete impedance and reference acceleration are differentiated where the
Euler ones are (constraint_adjoint, equality_adjoint). Their D carries regularize_constraint's
factor, sum J^2 / qH_ii over sum J^2 / M_ii, which the reverse holds fixed: it is exact where
no damping or stiffness acts on a row's dofs.
"""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import derivative
from mujoco.mjx.third_party.mujoco_warp._src import forward
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import model_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import passive
from mujoco.mjx.third_party.mujoco_warp._src import smooth_kinematics_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import support
from mujoco.mjx.third_party.mujoco_warp._src import util_misc
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import ROD_HINGE_SIZE
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import BiasType
from mujoco.mjx.third_party.mujoco_warp._src.types import ContactType
from mujoco.mjx.third_party.mujoco_warp._src.types import CtrlInput
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import DynType
from mujoco.mjx.third_party.mujoco_warp._src.types import GainType
from mujoco.mjx.third_party.mujoco_warp._src.types import JointType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import TendonType
from mujoco.mjx.third_party.mujoco_warp._src.types import TrnType
from mujoco.mjx.third_party.mujoco_warp._src.types import mat66
from mujoco.mjx.third_party.mujoco_warp._src.types import vec6
from mujoco.mjx.third_party.mujoco_warp._src.types import vec10
from mujoco.mjx.third_party.mujoco_warp._src.warp_util import cache_kernel

wp.set_module_options({"enable_backward": True})

vec7 = wp.types.vector(length=7, dtype=float)


@wp.func
def _stiffness_slope(stiffness: float, poly: wp.vec2, x: float) -> float:
  """derivative._eff_diag_stiff's k: the stiffness polynomial's slope, at least zero."""
  return wp.max(0.0, util_misc._poly_force_deriv(stiffness, poly, x, 0))


@wp.func
def _joint_contract(
  # In:
  joint_type: int,
  position: vec7,
  ref: vec7,
  stiffness: float,
  poly: wp.vec2,
  spring: bool,
  h: float,
  damping: vec6,
  damping_poly0: vec6,
  damping_poly1: vec6,
  damper: bool,
  velocity: vec6,
  acceleration: vec6,
  multiplier: vec6,
):
  """Returns multiplier . ((h b + h ck) acceleration + ck velocity) on a joint's dofs.

  b is the damping slope at the velocity and ck = h k, k the stiffness slope at the position.
  """
  ck = vec6(0.0)
  ndof = 1
  if joint_type == JointType.FREE:
    ndof = 6
    if spring:
      dif = wp.vec3(position[0] - ref[0], position[1] - ref[1], position[2] - ref[2])
      k = h * _stiffness_slope(stiffness, poly, wp.length(dif))
      rotation = wp.normalize(wp.quat(position[3], position[4], position[5], position[6]))
      k_rot = h * _stiffness_slope(stiffness, poly, wp.length(math.quat_sub(rotation, wp.quat(ref[3], ref[4], ref[5], ref[6]))))
      ck = vec6(k, k, k, k_rot, k_rot, k_rot)
  elif joint_type == JointType.BALL:
    ndof = 3
    if spring:
      rotation = wp.normalize(wp.quat(position[0], position[1], position[2], position[3]))
      k_rot = h * _stiffness_slope(stiffness, poly, wp.length(math.quat_sub(rotation, wp.quat(ref[0], ref[1], ref[2], ref[3]))))
      ck = vec6(k_rot, k_rot, k_rot, 0.0, 0.0, 0.0)
  elif spring:
    ck = vec6(h * _stiffness_slope(stiffness, poly, position[0] - ref[0]), 0.0, 0.0, 0.0, 0.0, 0.0)
  value = float(0.0)
  for i in range(6):
    if i < ndof:
      b = float(0.0)
      if damper:
        b = wp.max(0.0, util_misc._poly_force_deriv(damping[i], wp.vec2(damping_poly0[i], damping_poly1[i]), velocity[i], 1))
      value += multiplier[i] * ((h * b + h * ck[i]) * acceleration[i] + ck[i] * velocity[i])
  return value


@wp.kernel(enable_backward=False)
def _joint_vjp(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  qpos_spring: wp.array2d[float],
  jnt_type: wp.array[int],
  jnt_qposadr: wp.array[int],
  jnt_dofadr: wp.array[int],
  jnt_actuatorid: wp.array[int],
  jnt_plasticadr: wp.array[int],
  jnt_stiffness: wp.array2d[float],
  jnt_stiffnesspoly: wp.array2d[wp.vec2],
  dof_jntid: wp.array[int],
  dof_damping: wp.array2d[float],
  dof_dampingpoly: wp.array2d[wp.vec2],
  actuator_trntype: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  actuator_damping: wp.array2d[float],
  actuator_dampingpoly: wp.array2d[wp.vec2],
  actuator_gear: wp.array2d[wp.spatial_vector],
  # Data in:
  qpos_in: wp.array2d[float],
  qvel_in: wp.array2d[float],
  plastic_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  # In:
  lam: wp.array2d[float],
  # Out:
  res_qpos_out: wp.array2d[float],
  res_qvel_out: wp.array2d[float],
  res_plastic_out: wp.array2d[float],
  qpos_spring_grad_out: wp.array2d[float],
  jnt_stiffness_grad_out: wp.array2d[float],
  jnt_stiffnesspoly_grad_out: wp.array2d[wp.vec2],
  dof_damping_grad_out: wp.array2d[float],
):
  """Differentiates a joint's metric term in its state, reference and parameters.

  Parameter cotangents are residual VJPs, so they enter negated.
  """
  worldid, jntid = wp.tid()
  jtype = jnt_type[jntid]
  qadr, dadr, padr = jnt_qposadr[jntid], jnt_dofadr[jntid], jnt_plasticadr[jntid]
  nq, ndof = 1, 1
  if jtype == JointType.FREE:
    nq, ndof = 7, 6
  elif jtype == JointType.BALL:
    nq, ndof = 4, 3
  spring = not (opt_disableflags & DisableBit.SPRING)
  damper = not (opt_disableflags & DisableBit.DAMPER)
  qpos, ref = vec7(0.0), vec7(0.0)
  for i in range(7):
    if i < nq:
      qpos[i] = qpos_in[worldid, qadr + i]
      if padr >= 0:
        ref[i] = plastic_in[worldid, padr + i]
      else:
        ref[i] = qpos_spring[worldid % qpos_spring.shape[0], qadr + i]
  qvel, qacc, multiplier = vec6(0.0), vec6(0.0), vec6(0.0)
  damping, damping_poly0, damping_poly1 = vec6(0.0), vec6(0.0), vec6(0.0)
  for i in range(6):
    if i < ndof:
      qvel[i] = qvel_in[worldid, dadr + i]
      qacc[i] = qacc_in[worldid, dadr + i]
      multiplier[i] = lam[worldid, dadr + i]
      total, poly = util_misc.dof_damping_total(
        jnt_actuatorid,
        dof_jntid,
        dof_damping,
        dof_dampingpoly,
        actuator_trntype,
        actuator_trnid,
        actuator_damping,
        actuator_dampingpoly,
        actuator_gear,
        worldid,
        dadr + i,
      )
      damping[i] = total
      damping_poly0[i] = poly[0]
      damping_poly1[i] = poly[1]
  grads = wp.grad(_joint_contract)(
    jtype,
    qpos,
    ref,
    jnt_stiffness[worldid % jnt_stiffness.shape[0], jntid],
    jnt_stiffnesspoly[worldid % jnt_stiffnesspoly.shape[0], jntid],
    spring,
    opt_timestep[worldid % opt_timestep.shape[0]],
    damping,
    damping_poly0,
    damping_poly1,
    damper,
    qvel,
    qacc,
    multiplier,
  )
  qpos_bar, ref_bar, damping_bar, qvel_bar = grads[1], grads[2], grads[7], grads[11]
  for i in range(7):
    if i < nq:
      res_qpos_out[worldid, qadr + i] += qpos_bar[i]
      if padr >= 0:
        res_plastic_out[worldid, padr + i] += ref_bar[i]
      elif qpos_spring_grad_out:
        wp.atomic_sub(
          qpos_spring_grad_out, worldid % qpos_spring_grad_out.shape[0], qadr + i, ref_bar[i]
        )  # kernel_analyzer: ignore[atomic]
  if jnt_stiffness_grad_out:
    wp.atomic_sub(
      jnt_stiffness_grad_out, worldid % jnt_stiffness_grad_out.shape[0], jntid, grads[3]
    )  # kernel_analyzer: ignore[atomic]
  if jnt_stiffnesspoly_grad_out:
    wp.atomic_sub(
      jnt_stiffnesspoly_grad_out, worldid % jnt_stiffnesspoly_grad_out.shape[0], jntid, grads[4]
    )  # kernel_analyzer: ignore[atomic]
  for i in range(6):
    if i < ndof:
      res_qvel_out[worldid, dadr + i] += qvel_bar[i]
      if dof_damping_grad_out:
        # The contract's damping is the dof's plus its actuators'; the residual VJP enters negated.
        wp.atomic_sub(
          dof_damping_grad_out, worldid % dof_damping_grad_out.shape[0], dadr + i, damping_bar[i]
        )  # kernel_analyzer: ignore[atomic]


@wp.func
def _tendon_contract(
  # In:
  length: float,
  lower: float,
  upper: float,
  stiffness: float,
  stiffness_poly: wp.vec2,
  damping: float,
  damping_poly: wp.vec2,
  spring: bool,
  damper: bool,
  h: float,
  velocity: float,
  projection: float,
  acceleration: float,
  spatial: bool,
):
  """Lam . ((h^2 k + h b) J (J . qacc) + h k v J) for a tendon, as derivative._eff_tendon_shift.

  projection is lam . J, acceleration J . qacc and velocity J . qvel. A cable's k and b are its
  tension's slopes.
  """
  k = float(0.0)
  b = float(0.0)
  if spatial and lower == 0.0 and upper > 0.0:
    _cable, _force, _spring, _damper, dtdx, dtdv = util_misc.tendon_cable(
      TendonType.SPATIAL,
      lower,
      upper,
      length,
      velocity,
      stiffness,
      stiffness_poly,
      damping,
      damping_poly,
      not spring,
      not damper,
    )
    k = wp.max(0.0, dtdx)
    b = wp.max(0.0, dtdv)
  else:
    if spring:
      x = float(0.0)
      if length > upper:
        x = length - upper
      elif length < lower:
        x = length - lower
      if x != 0.0:
        k = _stiffness_slope(stiffness, stiffness_poly, x)
    if damper:
      b = wp.max(0.0, util_misc._poly_force_deriv(damping, damping_poly, velocity, 1))
  return (h * h * k + h * b) * projection * acceleration + h * k * velocity * projection


@wp.kernel(enable_backward=False)
def _tendon_vjp(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  tendon_type: wp.array[int],
  tendon_actuatorid: wp.array[int],
  tendon_plasticadr: wp.array[int],
  ten_J_rownnz: wp.array[int],
  ten_J_rowadr: wp.array[int],
  ten_J_colind: wp.array[int],
  tendon_stiffness: wp.array2d[float],
  tendon_stiffnesspoly: wp.array2d[wp.vec2],
  tendon_damping: wp.array2d[float],
  tendon_dampingpoly: wp.array2d[wp.vec2],
  tendon_lengthspring: wp.array2d[wp.vec2],
  actuator_trntype: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  actuator_damping: wp.array2d[float],
  actuator_dampingpoly: wp.array2d[wp.vec2],
  actuator_gear: wp.array2d[wp.spatial_vector],
  # Data in:
  qvel_in: wp.array2d[float],
  plastic_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  ten_J_in: wp.array2d[float],
  ten_length_in: wp.array2d[float],
  # In:
  lam: wp.array2d[float],
  # Out:
  res_qvel_out: wp.array2d[float],
  res_plastic_out: wp.array2d[float],
  res_ten_length_out: wp.array2d[float],
  res_ten_J_out: wp.array2d[float],
  tendon_stiffness_grad_out: wp.array2d[float],
  tendon_stiffnesspoly_grad_out: wp.array2d[wp.vec2],
  tendon_damping_grad_out: wp.array2d[float],
  tendon_dampingpoly_grad_out: wp.array2d[wp.vec2],
  tendon_lengthspring_grad_out: wp.array2d[wp.vec2],
):
  """Differentiates a tendon's metric term; parameter cotangents enter negated.

  The damping is the tendon's plus its actuators', so its slopes in the tendon's own damping
  parameters are one.
  """
  worldid, tenid = wp.tid()
  rowadr, rownnz = ten_J_rowadr[tenid], ten_J_rownnz[tenid]
  projection, acceleration, velocity = float(0.0), float(0.0), float(0.0)
  for j in range(rownnz):
    J = ten_J_in[worldid, rowadr + j]
    dof = ten_J_colind[rowadr + j]
    projection += J * lam[worldid, dof]
    acceleration += J * qacc_in[worldid, dof]
    velocity += J * qvel_in[worldid, dof]
  padr = tendon_plasticadr[tenid]
  bounds = wp.vec2(0.0)
  if padr >= 0:
    bounds = wp.vec2(plastic_in[worldid, padr], plastic_in[worldid, padr + 1])
  else:
    bounds = tendon_lengthspring[worldid % tendon_lengthspring.shape[0], tenid]
  damping, damping_poly = util_misc.tendon_damping_total(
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
  grads = wp.grad(_tendon_contract)(
    ten_length_in[worldid, tenid],
    bounds[0],
    bounds[1],
    tendon_stiffness[worldid % tendon_stiffness.shape[0], tenid],
    tendon_stiffnesspoly[worldid % tendon_stiffnesspoly.shape[0], tenid],
    damping,
    damping_poly,
    not (opt_disableflags & DisableBit.SPRING),
    not (opt_disableflags & DisableBit.DAMPER),
    opt_timestep[worldid % opt_timestep.shape[0]],
    velocity,
    projection,
    acceleration,
    tendon_type[tenid] == TendonType.SPATIAL,
  )
  res_ten_length_out[worldid, tenid] += grads[0]
  if padr >= 0:
    res_plastic_out[worldid, padr] += grads[1]
    res_plastic_out[worldid, padr + 1] += grads[2]
  elif tendon_lengthspring_grad_out:
    wp.atomic_sub(
      tendon_lengthspring_grad_out, worldid % tendon_lengthspring_grad_out.shape[0], tenid, wp.vec2(grads[1], grads[2])
    )  # kernel_analyzer: ignore[atomic]
  if tendon_stiffness_grad_out:
    wp.atomic_sub(
      tendon_stiffness_grad_out, worldid % tendon_stiffness_grad_out.shape[0], tenid, grads[3]
    )  # kernel_analyzer: ignore[atomic]
  if tendon_stiffnesspoly_grad_out:
    wp.atomic_sub(
      tendon_stiffnesspoly_grad_out, worldid % tendon_stiffnesspoly_grad_out.shape[0], tenid, grads[4]
    )  # kernel_analyzer: ignore[atomic]
  if tendon_damping_grad_out:
    wp.atomic_sub(
      tendon_damping_grad_out, worldid % tendon_damping_grad_out.shape[0], tenid, grads[5]
    )  # kernel_analyzer: ignore[atomic]
  if tendon_dampingpoly_grad_out:
    wp.atomic_sub(
      tendon_dampingpoly_grad_out, worldid % tendon_dampingpoly_grad_out.shape[0], tenid, grads[6]
    )  # kernel_analyzer: ignore[atomic]
  velocity_bar, projection_bar, acceleration_bar = grads[10], grads[11], grads[12]
  for j in range(rownnz):
    dof = ten_J_colind[rowadr + j]
    res_ten_J_out[worldid, rowadr + j] += (
      projection_bar * lam[worldid, dof] + acceleration_bar * qacc_in[worldid, dof] + velocity_bar * qvel_in[worldid, dof]
    )
    wp.atomic_add(res_qvel_out, worldid, dof, velocity_bar * ten_J_in[worldid, rowadr + j])  # kernel_analyzer: ignore[atomic]


@wp.func
def _actuator_contract(
  # In:
  gaintype: int,
  biastype: int,
  gainprm: vec10,
  biasprm: vec10,
  lengthrange: wp.vec2,
  acc0: float,
  h: float,
  length: float,
  velocity: float,
  control: float,
  projection: float,
  acceleration: float,
  early: bool,
  dyntype: int,
  dynprm: vec10,
  actrange: wp.vec2,
  actlimited: bool,
  rate_control: float,
):
  """Lam . ((h^2 gp + h gv) m (m . qacc) + h gp v m) for an actuator, as derivative._eff_actuation.

  gp and gv are the force's negated length and velocity slopes, at least zero, with the gain's
  slopes times the control; projection is lam . m and acceleration m . qacc. With early set, the
  gain's control is the next activation, advanced from the activation control at the rate
  rate_control sets.
  """
  if early:
    rate = forward._scalar_act_dot(dyntype, dynprm, rate_control, control)
    control = support.next_act(h, dyntype, dynprm, actrange, control, rate, 1.0, actlimited)
  bias_len, bias_vel = float(0.0), float(0.0)
  if biastype == BiasType.AFFINE:
    bias_len = biasprm[1]
    bias_vel = biasprm[2]
  elif biastype == BiasType.MUSCLE:
    bias_len = util_misc.muscle_bias_len_deriv(length, lengthrange, acc0, biasprm)
  if gaintype == GainType.AFFINE:
    bias_len += gainprm[1] * control
    bias_vel += gainprm[2] * control
  elif gaintype == GainType.MUSCLE:
    bias_len += util_misc.muscle_gain_len_deriv(length, velocity, lengthrange, acc0, gainprm) * control
    bias_vel += util_misc.muscle_gain_vel_deriv(length, velocity, lengthrange, acc0, gainprm) * control
  gp = wp.max(0.0, -bias_len)
  gv = wp.max(0.0, -bias_vel)
  return (h * h * gp + h * gv) * projection * acceleration + h * gp * velocity * projection


@wp.func
def _dcmotor_contract(
  # In:
  gaintype: int,
  biastype: int,
  dynprm: vec10,
  gainprm: vec10,
  biasprm: vec10,
  h: float,
  length: float,
  velocity: float,
  projection: float,
  acceleration: float,
  temperature: float,
  thermal: bool,
  saturated: int,
  controller: bool,
  early: bool,
):
  """_actuator_contract for a DC motor, whose slopes are derivative._eff_actuation's.

  temperature is the thermal state, which sets the winding resistance when thermal is set, and
  saturated holds derivative._dcmotor_saturation's flags, held fixed: 1 electrical force clamped,
  2 controller voltage saturated, 4 current rate clamped.
  """
  K = gainprm[1]
  R = gainprm[0]
  if thermal:
    R *= 1.0 + gainprm[2] * (temperature + dynprm[4] - gainprm[3])
  R = wp.max(MJ_MINVAL, R)
  te = dynprm[0]
  bias_len, bias_vel = float(0.0), float(0.0)
  if biastype == BiasType.DCMOTOR:
    if biasprm[0] != 0.0:
      # cogging
      bias_len += biasprm[0] * biasprm[1] * wp.cos(biasprm[1] * length + biasprm[2])
    if te <= 0.0 and (saturated & 1) == 0:
      bias_vel -= math.safe_div(K * K, R)
  if gaintype == GainType.DCMOTOR:
    if (saturated & 1) == 0:
      dVdl, dVdw = float(0.0), float(0.0)
      if controller and (saturated & 2) == 0:
        dVdl = math.safe_div(-gainprm[4] * gainprm[0], K)
        dVdw = math.safe_div(-gainprm[6] * gainprm[0], K) + K
      if te > 0.0:
        if early and (saturated & 4) == 0:
          decay = 1.0 - wp.exp(-h / te)
          bias_len += math.safe_div(K * dVdl * decay, R)
          bias_vel += math.safe_div(K * (dVdw - K) * decay, R)
      else:
        bias_len += math.safe_div(K * dVdl, R)
        bias_vel += math.safe_div(K * dVdw, R)
    if dynprm[6] > 0.0:
      # LuGre damping
      bias_vel -= dynprm[6]
  gp = wp.max(0.0, -bias_len)
  gv = wp.max(0.0, -bias_vel)
  return (h * h * gp + h * gv) * projection * acceleration + h * gp * velocity * projection


@wp.kernel(enable_backward=False)
def _actuator_vjp(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  opt_disableactuator: int,
  jnt_type: wp.array[int],
  jnt_qposadr: wp.array[int],
  ten_J_rowadr: wp.array[int],
  tendon_actfrclimited: wp.array[bool],
  tendon_actfrcrange: wp.array2d[wp.vec2],
  actuator_trntype: wp.array[int],
  actuator_dyntype: wp.array[int],
  actuator_gaintype: wp.array[int],
  actuator_biastype: wp.array[int],
  actuator_ctrladr: wp.array[int],
  actuator_ctrlnum: wp.array[int],
  actuator_ctrlspec: wp.array[int],
  actuator_actadr: wp.array[int],
  actuator_actnum: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  actuator_dynprm: wp.array2d[vec10],
  actuator_gainprm: wp.array2d[vec10],
  actuator_biasprm: wp.array2d[vec10],
  actuator_actlimited: wp.array[bool],
  actuator_actrange: wp.array2d[wp.vec2],
  actuator_actearly: wp.array[bool],
  actuator_group: wp.array[int],
  actuator_forcelimited: wp.array[bool],
  actuator_forcerange: wp.array2d[wp.vec2],
  actuator_ctrllimited: wp.array[bool],
  actuator_ctrlrange: wp.array2d[wp.vec2],
  actuator_gear: wp.array2d[wp.spatial_vector],
  actuator_acc0: wp.array2d[float],
  actuator_lengthrange: wp.array2d[wp.vec2],
  # Data in:
  qvel_in: wp.array2d[float],
  act_in: wp.array2d[float],
  ctrl_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  act_dot_in: wp.array2d[float],
  actuator_length_in: wp.array2d[float],
  moment_rownnz_in: wp.array2d[int],
  moment_rowadr_in: wp.array2d[int],
  moment_colind_in: wp.array2d[int],
  actuator_moment_in: wp.array2d[float],
  actuator_velocity_in: wp.array2d[float],
  actuator_force_in: wp.array2d[float],
  efm_as_in: wp.array2d[float],
  # In:
  lam: wp.array2d[float],
  # Out:
  adj_ctrl_out: wp.array2d[float],
  adj_act_out: wp.array2d[float],
  res_qpos_out: wp.array2d[float],
  res_qvel_out: wp.array2d[float],
  res_ten_length_out: wp.array2d[float],
  res_ten_J_out: wp.array2d[float],
  adj_actuator_length_out: wp.array2d[float],
  adj_actuator_moment_out: wp.array2d[float],
):
  """Differentiates an actuator's metric term in its length, velocity, control and moment.

  The forward zeroes the term (efm_as) when the actuator's force is clamped. Transmissions other
  than scalar joints and tendons take their cotangents through transmission_adjoint.
  """
  worldid, actid = wp.tid()
  if efm_as_in[worldid, actid] == 0.0:
    return
  rowadr, rownnz = moment_rowadr_in[worldid, actid], moment_rownnz_in[worldid, actid]
  projection, acceleration, velocity = float(0.0), float(0.0), float(0.0)
  for j in range(rownnz):
    moment = actuator_moment_in[worldid, rowadr + j]
    dof = moment_colind_in[worldid, rowadr + j]
    projection += moment * lam[worldid, dof]
    acceleration += moment * qacc_in[worldid, dof]
    velocity += moment * qvel_in[worldid, dof]
  gaintype, biastype = actuator_gaintype[actid], actuator_biastype[actid]
  dynprm = actuator_dynprm[worldid % actuator_dynprm.shape[0], actid]
  gainprm = actuator_gainprm[worldid % actuator_gainprm.shape[0], actid]
  biasprm = actuator_biasprm[worldid % actuator_biasprm.shape[0], actid]
  h = opt_timestep[worldid % opt_timestep.shape[0]]
  length = actuator_length_in[worldid, actid]
  length_bar, velocity_bar = float(0.0), float(0.0)
  projection_bar, acceleration_bar = float(0.0), float(0.0)
  if gaintype == GainType.DCMOTOR or biastype == BiasType.DCMOTOR:
    # The resistance reads the thermal state; the saturation flags stay fixed.
    actadr = actuator_actadr[actid]
    thermal = actadr >= 0 and dynprm[2] > 0.0
    temperature_adr = int(-1)
    temperature = float(0.0)
    if thermal:
      temperature_adr = actadr + util_misc.dcmotor_slots(dynprm, gainprm)[2]
      temperature = act_in[worldid, temperature_adr]
    saturated = derivative._dcmotor_saturation(
      opt_timestep,
      opt_disableflags,
      opt_disableactuator,
      tendon_actfrclimited,
      tendon_actfrcrange,
      actuator_trntype,
      actuator_biastype,
      actuator_ctrladr,
      actuator_ctrlnum,
      actuator_ctrlspec,
      actuator_actadr,
      actuator_actnum,
      actuator_trnid,
      actuator_dynprm,
      actuator_gainprm,
      actuator_biasprm,
      actuator_actlimited,
      actuator_actrange,
      actuator_actearly,
      actuator_group,
      actuator_forcelimited,
      actuator_forcerange,
      actuator_ctrllimited,
      actuator_ctrlrange,
      act_in,
      ctrl_in,
      act_dot_in,
      actuator_length_in,
      actuator_velocity_in,
      actuator_force_in,
      worldid,
      actid,
      util_misc.dcmotor_resistance(act_in, worldid, actadr, dynprm, gainprm),
    )
    dc_grads = wp.grad(_dcmotor_contract)(
      gaintype,
      biastype,
      dynprm,
      gainprm,
      biasprm,
      h,
      length,
      velocity,
      projection,
      acceleration,
      temperature,
      thermal,
      saturated,
      (actuator_ctrlspec[actid] & (CtrlInput.POS | CtrlInput.VEL | CtrlInput.FF)) != 0,
      actuator_actearly[actid],
    )
    length_bar, velocity_bar = dc_grads[6], dc_grads[7]
    projection_bar, acceleration_bar = dc_grads[8], dc_grads[9]
    if thermal and adj_act_out:
      adj_act_out[worldid, temperature_adr] -= dc_grads[10]
  else:
    # The gain's control: the last activation, or the clamped control. An actearly gain reads
    # the next activation, whose rate reads the clamped control.
    dyntype = actuator_dyntype[actid]
    early = dyntype != DynType.NONE and actuator_actearly[actid]
    act_adr = int(-1)
    if dyntype != DynType.NONE:
      act_adr = actuator_actadr[actid] + actuator_actnum[actid] - 1
    ctrl_adr = int(-1)
    if dyntype == DynType.NONE or early:
      ctrl_adr = actuator_ctrladr[actid]
    signal = float(0.0)
    if ctrl_adr >= 0:
      signal = ctrl_in[worldid, ctrl_adr]
      if actuator_ctrllimited[ctrl_adr] and not (opt_disableflags & DisableBit.CLAMPCTRL):
        bounds = actuator_ctrlrange[worldid % actuator_ctrlrange.shape[0], ctrl_adr]
        if signal < bounds[0] or signal > bounds[1]:
          ctrl_adr = -1
        signal = wp.clamp(signal, bounds[0], bounds[1])
    control = signal
    if act_adr >= 0:
      control = act_in[worldid, act_adr]
    grads = wp.grad(_actuator_contract)(
      gaintype,
      biastype,
      gainprm,
      biasprm,
      actuator_lengthrange[worldid % actuator_lengthrange.shape[0], actid],
      actuator_acc0[worldid % actuator_acc0.shape[0], actid],
      h,
      length,
      velocity,
      control,
      projection,
      acceleration,
      early,
      dyntype,
      dynprm,
      actuator_actrange[worldid % actuator_actrange.shape[0], actid],
      actuator_actlimited[actid],
      signal,
    )
    length_bar, velocity_bar, control_bar = grads[7], grads[8], grads[9]
    projection_bar, acceleration_bar, signal_bar = grads[10], grads[11], grads[17]
    if act_adr < 0:
      signal_bar = control_bar
    # Residual VJPs enter the inputs' adjoints negated.
    if act_adr >= 0 and adj_act_out:
      adj_act_out[worldid, act_adr] -= control_bar
    if ctrl_adr >= 0 and adj_ctrl_out:
      adj_ctrl_out[worldid, ctrl_adr] -= signal_bar
  trntype = actuator_trntype[actid]
  trnid = actuator_trnid[actid][0]
  gear = actuator_gear[worldid % actuator_gear.shape[0], actid][0]
  scalar_joint = (trntype == TrnType.JOINT or trntype == TrnType.JOINTINPARENT) and (
    jnt_type[trnid] == JointType.HINGE or jnt_type[trnid] == JointType.SLIDE
  )
  if scalar_joint:
    res_qpos_out[worldid, jnt_qposadr[trnid]] += gear * length_bar
  elif trntype == TrnType.TENDON:
    wp.atomic_add(res_ten_length_out, worldid, trnid, gear * length_bar)  # kernel_analyzer: ignore[atomic]
  else:
    adj_actuator_length_out[worldid, actid] -= length_bar
  for j in range(rownnz):
    dof = moment_colind_in[worldid, rowadr + j]
    wp.atomic_add(
      res_qvel_out, worldid, dof, velocity_bar * actuator_moment_in[worldid, rowadr + j]
    )  # kernel_analyzer: ignore[atomic]
    if scalar_joint:
      continue
    moment_bar = (
      projection_bar * lam[worldid, dof] + acceleration_bar * qacc_in[worldid, dof] + velocity_bar * qvel_in[worldid, dof]
    )
    if trntype == TrnType.TENDON:
      wp.atomic_add(res_ten_J_out, worldid, ten_J_rowadr[trnid] + j, gear * moment_bar)  # kernel_analyzer: ignore[atomic]
    else:
      adj_actuator_moment_out[worldid, rowadr + j] -= moment_bar


def actuator_backward(m: Model, d: Data, d_bwd: Data, ctrl: wp.array, ctrl_grad: wp.array, lam: wp.array, bc: BackwardContext):
  """Adds the actuators' metric-term VJPs; runs inside smooth_adjoint.actuation_backward.

  d holds the step's inputs and their gradients, d_bwd its replay; ctrl and ctrl_grad are the
  controls the actuators read, after any delay, and their cotangents.

  The transmission cotangents land in bc.trn_adj_length and bc.trn_adj_moment before
  transmission_adjoint reads them, and the tendon ones before the tendon kinematics reverse.
  """
  if not m.nactuator or (m.opt.disableflags & DisableBit.ACTUATION):
    return
  wp.launch(
    _actuator_vjp,
    dim=(d_bwd.nworld, m.nactuator),
    inputs=[
      m.opt.timestep,
      m.opt.disableflags,
      m.opt.disableactuator,
      m.jnt_type,
      m.jnt_qposadr,
      m.ten_J_rowadr,
      m.tendon_actfrclimited,
      m.tendon_actfrcrange,
      m.actuator_trntype,
      m.actuator_dyntype,
      m.actuator_gaintype,
      m.actuator_biastype,
      m.actuator_ctrladr,
      m.actuator_ctrlnum,
      m.actuator_ctrlspec,
      m.actuator_actadr,
      m.actuator_actnum,
      m.actuator_trnid,
      m.actuator_dynprm,
      m.actuator_gainprm,
      m.actuator_biasprm,
      m.actuator_actlimited,
      m.actuator_actrange,
      m.actuator_actearly,
      m.actuator_group,
      m.actuator_forcelimited,
      m.actuator_forcerange,
      m.actuator_ctrllimited,
      m.actuator_ctrlrange,
      m.actuator_gear,
      m.actuator_acc0,
      m.actuator_lengthrange,
      d.qvel,
      d.act,
      ctrl,
      d_bwd.qacc,
      d_bwd.act_dot,
      d_bwd.actuator_length,
      d_bwd.moment_rownnz,
      d_bwd.moment_rowadr,
      d_bwd.moment_colind,
      d_bwd.actuator_moment,
      d_bwd.actuator_velocity,
      d_bwd.actuator_force,
      d_bwd.efm_as,
      lam,
    ],
    outputs=[
      ctrl_grad,
      d.act.grad,
      bc.res_qpos,
      bc.res_qvel,
      bc.res_ten_length,
      bc.res_ten_J,
      bc.trn_adj_length,
      bc.trn_adj_moment,
    ],
  )


@cache_kernel
def _free_gyro_backward(is_sparse: bool, has_fluid: bool, has_flex_stiff: bool, has_flex_passive: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    nactuator: int,
    nflex: int,
    ntendon: int,
    opt_timestep: wp.array[float],
    body_weldid: wp.array[int],
    body_dofadr: wp.array[int],
    body_treeid: wp.array[int],
    dof_treeid: wp.array[int],
    geom_bodyid: wp.array[int],
    flex_interp: wp.array[int],
    flex_nodeadr: wp.array[int],
    flex_nodenum: wp.array[int],
    flex_vertadr: wp.array[int],
    flex_vertnum: wp.array[int],
    flex_nodebodyid: wp.array[int],
    flex_vertbodyid: wp.array[int],
    ten_J_rownnz: wp.array[int],
    ten_J_rowadr: wp.array[int],
    ten_J_colind: wp.array[int],
    M_rownnz: wp.array[int],
    M_rowadr: wp.array[int],
    M_colind: wp.array[int],
    efm_K_rownnz: wp.array[int],
    body_freeadr: wp.array[int],
    flex_stiff_possible: wp.array[bool],
    # Data in:
    nefc_in: wp.array[int],
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    xpos_in: wp.array2d[wp.vec3],
    xquat_in: wp.array2d[wp.quat],
    subtree_com_in: wp.array2d[wp.vec3],
    moment_rownnz_in: wp.array2d[int],
    moment_rowadr_in: wp.array2d[int],
    moment_colind_in: wp.array2d[int],
    crb_in: wp.array2d[vec10],
    M_in: wp.array2d[float],
    efm_diag_in: wp.array2d[float],
    efm_fluid_in: wp.array2d[float],
    efm_ts_in: wp.array2d[float],
    efm_as_in: wp.array2d[float],
    contact_geom_in: wp.array[wp.vec2i],
    contact_worldid_in: wp.array[int],
    contact_type_in: wp.array[int],
    efc_J_rownnz_in: wp.array2d[int],
    efc_J_rowadr_in: wp.array2d[int],
    efc_J_colind_in: wp.array3d[int],
    efc_J_in: wp.array3d[float],
    nacon_in: wp.array[int],
    # In:
    adj_qacc: wp.array2d[float],
    # Out:
    lam_out: wp.array2d[float],
    y_out: wp.array2d[float],
    adj_qvel_out: wp.array2d[float],
    adj_dof_out: wp.array2d[float],
  ):
    """Transposes forward._discrete_free_gyro's solve and contracts its gyroscopic derivatives.

    A free body that nothing couples to its tree's dofs advances with A qacc = b, A its effective
    metric block plus h d(bias)/d(qvel). Its multipliers solve A' y = adj_qacc instead of the
    Newton Hessian's, and the gyroscopic block's velocity and rotation dependence enter as in
    forward_adjoint._implicit_free_body_backward.
    """
    worldid, freeid = wp.tid()
    bodyid = body_freeadr[freeid]
    dofadr = body_dofadr[bodyid]
    # forward._discrete_free_gyro's decoupling guards.
    for r in range(6):
      if efm_K_rownnz[dofadr + r] != 0:
        return
    if wp.static(has_flex_stiff):
      # A stiff flex with a vertex or node in the body's tree couples it.
      treeid = dof_treeid[dofadr]
      for f in range(nflex):
        if flex_stiff_possible[f]:
          interp = flex_interp[f] != 0
          start = wp.where(interp, flex_nodeadr[f], flex_vertadr[f])
          count = wp.where(interp, flex_nodenum[f], flex_vertnum[f])
          for v in range(start, start + count):
            body = wp.where(interp, flex_nodebodyid[v], flex_vertbodyid[v])
            if body >= 0 and body_treeid[body] == treeid:
              return
    if wp.static(has_flex_passive):
      # A passive flex contact touching the body couples it (its rank-1 metric rows).
      for cid in range(wp.min(nacon_in[0], contact_worldid_in.shape[0])):
        if contact_worldid_in[cid] == worldid and (contact_type_in[cid] & ContactType.PASSIVE) != 0:
          for side in range(2):
            g = contact_geom_in[cid][side]
            if g >= 0 and body_weldid[geom_bodyid[g]] == bodyid:
              return
    nefc = wp.min(nefc_in[worldid], efc_J_rownnz_in.shape[1] if wp.static(is_sparse) else efc_J_in.shape[1])
    for i in range(nefc):
      if wp.static(is_sparse):
        radr = efc_J_rowadr_in[worldid, i]
        for j in range(efc_J_rownnz_in[worldid, i]):
          c = efc_J_colind_in[worldid, 0, radr + j]
          if c >= dofadr and c < dofadr + 6 and efc_J_in[worldid, 0, radr + j] != 0.0:
            return
      else:
        for r in range(6):
          if efc_J_in[worldid, i, dofadr + r] != 0.0:
            return
    for t in range(ntendon):
      if efm_ts_in[worldid, t] != 0.0:
        radr = ten_J_rowadr[t]
        for j in range(ten_J_rownnz[t]):
          c = ten_J_colind[radr + j]
          if c >= dofadr and c < dofadr + 6:
            return
    for a in range(nactuator):
      if efm_as_in[worldid, a] != 0.0:
        radr = moment_rowadr_in[worldid, a]
        for j in range(moment_rownnz_in[worldid, a]):
          c = moment_colind_in[worldid, radr + j]
          if c >= dofadr and c < dofadr + 6:
            return

    dt = opt_timestep[worldid % opt_timestep.shape[0]]
    crb = crb_in[worldid, bodyid]
    mass = crb[9]
    Iw = wp.mat33(crb[0], crb[3], crb[4], crb[3], crb[1], crb[5], crb[4], crb[5], crb[2])
    R = math.quat_to_mat(xquat_in[worldid, bodyid])
    s = subtree_com_in[worldid, bodyid] - xpos_in[worldid, bodyid]
    velocity = wp.vec3(qvel_in[worldid, dofadr + 3], qvel_in[worldid, dofadr + 4], qvel_in[worldid, dofadr + 5])
    A = mat66(0.0)
    for r in range(6):
      row = dofadr + r
      start = M_rowadr[row]
      for k in range(M_rownnz[row]):
        c = M_colind[start + k] - dofadr
        A[r, c] = M_in[worldid, start + k]
        A[c, r] = M_in[worldid, start + k]
      A[r, r] += efm_diag_in[worldid, row]
    if wp.static(has_fluid):
      # The fluid drag's metric block, symmetric and stored like M; fluid_adjoint contracts it.
      for r in range(6):
        start = M_rowadr[dofadr + r]
        for k in range(M_rownnz[dofadr + r]):
          c = M_colind[start + k] - dofadr
          A[r, c] += efm_fluid_in[worldid, start + k]
          if c != r:
            A[c, r] += efm_fluid_in[worldid, start + k]
    lin, rot = math.free_bias_vel_blocks(mass, R, Iw, s, velocity)
    for r in range(3):
      for c in range(3):
        A[r, 3 + c] += -dt * mass * lin[r, c]
        A[3 + r, 3 + c] += dt * rot[r, c]
    factor, pivot, ok = math.lu_factor_6x6(wp.transpose(A))
    if not ok:
      return
    qacc_bar = vec6(0.0)
    for r in range(6):
      qacc_bar[r] = adj_qacc[worldid, dofadr + r]
    y = math.lu_solve_6x6(factor, pivot, qacc_bar)
    for r in range(6):
      lam_out[worldid, dofadr + r] = y[r]
      y_out[worldid, dofadr + r] = y[r]
    y_lin = wp.vec3(y[0], y[1], y[2])
    y_rot = wp.vec3(y[3], y[4], y[5])
    acceleration = wp.vec3(qacc_in[worldid, dofadr + 3], qacc_in[worldid, dofadr + 4], qacc_in[worldid, dofadr + 5])
    # The bias is quadratic in velocity, so d(B(v) a)/dv = B(a).
    lin_acc, rot_acc = math.free_bias_vel_blocks(mass, R, Iw, s, acceleration)
    velocity_bar = dt * (mass * (wp.transpose(lin_acc) @ y_lin) - wp.transpose(rot_acc) @ y_rot)
    rotation_bar = wp.transpose(R) @ wp.cross(y_lin, -dt * mass * (lin @ acceleration))
    for r in range(3):
      adj_qvel_out[worldid, dofadr + 3 + r] += velocity_bar[r]
      adj_dof_out[worldid, dofadr + 3 + r] += rotation_bar[r]

  return kernel


def free_gyro_backward(m: Model, d_bwd: Data, adj_qacc: wp.array, lam: wp.array, bc: BackwardContext):
  """Replaces decoupled free bodies' multipliers by their gyroscopic solve's, and adds its VJPs.

  d_bwd is the step's replay; lam holds the Newton Hessian's multipliers.
  """
  if not m.body_freeadr.size:
    return
  forces = (m.opt.disableflags & (DisableBit.SPRING | DisableBit.DAMPER)) != (DisableBit.SPRING | DisableBit.DAMPER)
  fluid = bool(m.has_fluid and forces)
  y = bc.free_gyro_y
  y.zero_()
  bc.adj_dof.zero_()
  wp.launch(
    _free_gyro_backward(m.is_sparse, fluid, bool(m.has_flex_stiff), passive.flex_passive_contact(m)),
    dim=(d_bwd.nworld, m.body_freeadr.size),
    inputs=[
      m.nactuator,
      m.nflex,
      m.ntendon,
      m.opt.timestep,
      m.body_weldid,
      m.body_dofadr,
      m.body_treeid,
      m.dof_treeid,
      m.geom_bodyid,
      m.flex_interp,
      m.flex_nodeadr,
      m.flex_nodenum,
      m.flex_vertadr,
      m.flex_vertnum,
      m.flex_nodebodyid,
      m.flex_vertbodyid,
      m.ten_J_rownnz,
      m.ten_J_rowadr,
      m.ten_J_colind,
      m.M_rownnz,
      m.M_rowadr,
      m.M_colind,
      m.efm_K_rownnz,
      m.body_freeadr,
      m.flex_stiff_possible,
      d_bwd.nefc,
      d_bwd.qvel,
      d_bwd.qacc,
      d_bwd.xpos,
      d_bwd.xquat,
      d_bwd.subtree_com,
      d_bwd.moment_rownnz,
      d_bwd.moment_rowadr,
      d_bwd.moment_colind,
      d_bwd.crb,
      d_bwd.M,
      d_bwd.efm_diag,
      d_bwd.efm_fluid,
      d_bwd.efm_ts,
      d_bwd.efm_as,
      d_bwd.contact.geom,
      d_bwd.contact.worldid,
      d_bwd.contact.type,
      d_bwd.efc.J_rownnz,
      d_bwd.efc.J_rowadr,
      d_bwd.efc.J_colind,
      d_bwd.efc.J,
      d_bwd.nacon,
      adj_qacc,
    ],
    outputs=[lam, y, bc.adj_qvel, bc.adj_dof],
  )
  model_adjoint.free_gyro_vjp(m, d_bwd, d_bwd.qacc, y)
  wp.launch(
    smooth_kinematics_adjoint._dof_to_qpos,
    dim=(d_bwd.nworld, m.njnt),
    inputs=[m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d_bwd.qpos, bc.adj_dof],
    outputs=[bc.adj_qpos],
  )


@wp.kernel(enable_backward=False)
def _rod_twist_vjp(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  jnt_dofadr: wp.array[int],
  flex_bendingadr: wp.array[int],
  flex_bending: wp.array[float],
  flex_damping: wp.array[float],
  flex_rigid: wp.array[bool],
  flex_rod_has_twist: wp.array[bool],
  flex_rod_edgeadr: wp.array[int],
  flex_rodedge_jnt: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  # In:
  lam: wp.array2d[float],
  # Out:
  res_qvel_out: wp.array2d[float],
  flex_bending_grad_out: wp.array[float],
  flex_damping_grad_out: wp.array[float],
):
  """The qvel and parameter VJPs of a rod's twist coupling.

  The coupling is the constant 2 kt (e1 - e0)(e1 - e0)' per hinge on its edges' twist joints:
  derivative._eff_add_rod_twist_qH_diag and _eff_mul_add_rod_twist put (h^2 + h b) times it in the
  metric, and derivative._eff_rod_twist_shift its -h qvel product in the shift (with springs). The
  residual's lam' (metric qacc - shift) is linear in kt and b, whose cotangents enter negated.
  """
  worldid, flexid = wp.tid()
  if flex_rigid[flexid] or not flex_rod_has_twist[flexid]:
    return
  h = opt_timestep[worldid % opt_timestep.shape[0]]
  spring = not (opt_disableflags & DisableBit.SPRING)
  damping = wp.where(opt_disableflags & DisableBit.DAMPER, 0.0, flex_damping[flexid])
  scale_acc = wp.where(spring, h * h, 0.0) + h * wp.max(0.0, damping)
  scale_vel = wp.where(spring, h, 0.0)
  if scale_acc <= 0.0:
    return
  badr = flex_bendingadr[flexid]
  eadr = flex_rod_edgeadr[flexid]
  for hinge in range(int(flex_bending[badr])):
    kt = flex_bending[badr + 1 + ROD_HINGE_SIZE * hinge + 8]
    if kt <= 0.0:
      continue
    jnt0, jnt1 = flex_rodedge_jnt[eadr + hinge], flex_rodedge_jnt[eadr + hinge + 1]
    dof0 = wp.where(jnt0 >= 0, jnt_dofadr[wp.max(jnt0, 0)], -1)
    dof1 = wp.where(jnt1 >= 0, jnt_dofadr[wp.max(jnt1, 0)], -1)
    if dof0 < 0 and dof1 < 0:
      continue
    diff, acc, vel = float(0.0), float(0.0), float(0.0)
    if dof1 >= 0:
      diff += lam[worldid, dof1]
      acc += qacc_in[worldid, dof1]
      vel += qvel_in[worldid, dof1]
    if dof0 >= 0:
      diff -= lam[worldid, dof0]
      acc -= qacc_in[worldid, dof0]
      vel -= qvel_in[worldid, dof0]
    bar = scale_vel * 2.0 * kt * diff
    if dof1 >= 0:
      res_qvel_out[worldid, dof1] += bar
    if dof0 >= 0:
      res_qvel_out[worldid, dof0] -= bar
    if flex_bending_grad_out:
      kt_bar = 2.0 * diff * (scale_acc * acc + scale_vel * vel)
      wp.atomic_sub(flex_bending_grad_out, badr + 1 + ROD_HINGE_SIZE * hinge + 8, kt_bar)  # kernel_analyzer: ignore[atomic]
    if flex_damping_grad_out and damping > 0.0:
      wp.atomic_sub(flex_damping_grad_out, flexid, h * 2.0 * kt * diff * acc)  # kernel_analyzer: ignore[atomic]


def _grad(param: wp.array) -> wp.array | None:
  """Returns a Model parameter's gradient buffer when its gradient is requested."""
  return param.grad if param.requires_grad else None


def residual_backward(m: Model, d_bwd: Data, lam: wp.array, bc: BackwardContext):
  """Adds the joints' and tendons' lam . d((M_hat - M) qacc - c) to the residual VJPs.

  d_bwd is the step's replay, its qacc the step's. It runs before the tendon kinematics reverse
  consumes bc.res_ten_length and bc.res_ten_J; actuator_backward adds the actuators' terms.
  """
  wp.launch(
    _joint_vjp,
    dim=(d_bwd.nworld, m.njnt),
    inputs=[
      m.opt.timestep,
      m.opt.disableflags,
      m.qpos_spring,
      m.jnt_type,
      m.jnt_qposadr,
      m.jnt_dofadr,
      m.jnt_actuatorid,
      m.jnt_plasticadr,
      m.jnt_stiffness,
      m.jnt_stiffnesspoly,
      m.dof_jntid,
      m.dof_damping,
      m.dof_dampingpoly,
      m.actuator_trntype,
      m.actuator_trnid,
      m.actuator_damping,
      m.actuator_dampingpoly,
      m.actuator_gear,
      d_bwd.qpos,
      d_bwd.qvel,
      d_bwd.plastic,
      d_bwd.qacc,
      lam,
    ],
    outputs=[
      bc.res_qpos,
      bc.res_qvel,
      bc.res_plastic,
      *(_grad(param) for param in (m.qpos_spring, m.jnt_stiffness, m.jnt_stiffnesspoly, m.dof_damping)),
    ],
  )
  if m.nflexrodedge:
    wp.launch(
      _rod_twist_vjp,
      dim=(d_bwd.nworld, m.nflex),
      inputs=[
        m.opt.timestep,
        m.opt.disableflags,
        m.jnt_dofadr,
        m.flex_bendingadr,
        m.flex_bending,
        m.flex_damping,
        m.flex_rigid,
        m.flex_rod_has_twist,
        m.flex_rod_edgeadr,
        m.flex_rodedge_jnt,
        d_bwd.qvel,
        d_bwd.qacc,
        lam,
      ],
      outputs=[bc.res_qvel, _grad(m.flex_bending), _grad(m.flex_damping)],
    )
  if m.ntendon:
    wp.launch(
      _tendon_vjp,
      dim=(d_bwd.nworld, m.ntendon),
      inputs=[
        m.opt.timestep,
        m.opt.disableflags,
        m.tendon_type,
        m.tendon_actuatorid,
        m.tendon_plasticadr,
        m.ten_J_rownnz,
        m.ten_J_rowadr,
        m.ten_J_colind,
        m.tendon_stiffness,
        m.tendon_stiffnesspoly,
        m.tendon_damping,
        m.tendon_dampingpoly,
        m.tendon_lengthspring,
        m.actuator_trntype,
        m.actuator_trnid,
        m.actuator_damping,
        m.actuator_dampingpoly,
        m.actuator_gear,
        d_bwd.qvel,
        d_bwd.plastic,
        d_bwd.qacc,
        d_bwd.ten_J,
        d_bwd.ten_length,
        lam,
      ],
      outputs=[
        bc.res_qvel,
        bc.res_plastic,
        bc.res_ten_length,
        bc.res_ten_J,
        *(
          _grad(param)
          for param in (
            m.tendon_stiffness,
            m.tendon_stiffnesspoly,
            m.tendon_damping,
            m.tendon_dampingpoly,
            m.tendon_lengthspring,
          )
        ),
      ],
    )
