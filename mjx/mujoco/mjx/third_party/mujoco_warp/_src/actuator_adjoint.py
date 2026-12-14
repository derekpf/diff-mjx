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
"""Differentiable mirror of one actuator's force, activation dynamics and implicit derivative.

smooth_adjoint._actuator_contract covers scalar actuators: one control, at most one activation,
and fixed, affine or muscle gains and biases. DC motors (with slew, integral, temperature,
bristle and current states), PID servos, multi-input controls and rotational setpoints have
several controls and activations and more branches, so this module mirrors, for one actuator,
forward._actuator_force, the DC motor and PID cases of forward._next_activation, and
derivative._qderiv_actuator_passive_vel (with derivative._dcmotor_saturation), as functions of
up to four controls and five activations that wp.grad can differentiate.
"""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import forward
from mujoco.mjx.third_party.mujoco_warp._src import support
from mujoco.mjx.third_party.mujoco_warp._src import util_misc
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import BiasType
from mujoco.mjx.third_party.mujoco_warp._src.types import CtrlInput
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import DynType
from mujoco.mjx.third_party.mujoco_warp._src.types import GainType
from mujoco.mjx.third_party.mujoco_warp._src.types import vec5
from mujoco.mjx.third_party.mujoco_warp._src.types import vec6i
from mujoco.mjx.third_party.mujoco_warp._src.types import vec10

wp.set_module_options({"enable_backward": False})


@wp.func
def needs_general(dyntype: int, gaintype: int, biastype: int, actnum: int, ctrlnum: int, period: float) -> bool:
  """Whether an actuator needs this mirror rather than smooth_adjoint._actuator_contract."""
  return (
    dyntype == DynType.DCMOTOR
    or dyntype == DynType.PID
    or gaintype == GainType.DCMOTOR
    or gaintype == GainType.PID
    or biastype == BiasType.DCMOTOR
    or actnum > 1
    or ctrlnum != 1
    or period > 0.0
  )


@wp.func
def _servo_inputs(control: wp.vec4, spec: int, u_first: float) -> wp.vec4:
  """util_misc.unpack_servo_inputs on clamped controls; keep the two in step."""
  out = wp.vec4(0.0)
  k = int(0)
  first_set = bool(False)
  if (spec & CtrlInput.POS) != 0:
    out[0] = u_first
    first_set = True
    k += 1
  if (spec & CtrlInput.VEL) != 0:
    out[1] = wp.where(first_set, control[k], u_first)
    first_set = True
    k += 1
  if (spec & CtrlInput.FF) != 0:
    out[2] = wp.where(first_set, control[k], u_first)
    first_set = True
    k += 1
  if (spec & CtrlInput.VOLTAGE) != 0:
    out[3] = wp.where(first_set, control[k], u_first)
  return out


@wp.func
def _dcmotor_voltage(control: wp.vec4, spec: int, u_first: float, length: float, velocity: float, x_I: float, gainprm: vec10):
  """util_misc.dcmotor_voltage on clamped controls; also returns whether Vmax saturates.

  Keep in step with util_misc.dcmotor_voltage, which reads the controls from ctrl_in.
  """
  if (spec & (CtrlInput.POS | CtrlInput.VEL | CtrlInput.FF)) == 0:
    return u_first, False
  u4 = _servo_inputs(control, spec, u_first)
  torque = gainprm[4] * (u4[0] - length) + gainprm[6] * (u4[1] - velocity) + gainprm[5] * x_I + u4[2]
  R = gainprm[0]
  K = gainprm[1]
  voltage = (R / K) * torque + K * velocity
  Vmax = gainprm[7]
  saturated = bool(False)
  if Vmax > 0.0:
    saturated = wp.abs(voltage) >= Vmax
    voltage = wp.clamp(voltage, -Vmax, Vmax)
  return voltage + u4[3], saturated


@wp.func
def _dcmotor_resistance(activation: vec5, slots: vec6i, dynprm: vec10, gainprm: vec10) -> float:
  """util_misc.dcmotor_resistance on an activation vector; keep the two in step."""
  R = gainprm[0]
  if slots[2] >= 0 and dynprm[2] > 0.0:
    R *= 1.0 + gainprm[2] * (activation[slots[2]] + dynprm[4] - gainprm[3])
  return wp.max(MJ_MINVAL, R)


@wp.func
def _bristle_rate(velocity: float, biasprm: vec10, sigma0: float) -> float:
  """The LuGre bristle decay rate a, with z_dot = a * z + velocity."""
  g = util_misc.lugre_stribeck(velocity, biasprm[3], biasprm[4], biasprm[5])
  return -sigma0 * wp.abs(velocity) / wp.max(MJ_MINVAL, g)


@wp.func
def _slot_rate(
  # In:
  index: int,
  last: int,
  slots: vec6i,
  slew: float,
  integral: float,
  thermal: float,
  bristle: float,
  last_rate: float,
) -> float:
  """Returns the rate of DC motor activation index from its slot's rate."""
  if index == last:
    return last_rate
  if index == slots[0]:
    return slew
  if index == slots[1]:
    return integral
  if index == slots[2]:
    return thermal
  if index == slots[3]:
    return bristle
  return 0.0


@wp.func
def general_actuator(
  # In:
  length: float,
  velocity: float,
  control: wp.vec4,
  activation: vec5,
  dt: float,
  flags: int,
  disabled: bool,
  dyntype: int,
  gaintype: int,
  biastype: int,
  dynprm: vec10,
  gainprm: vec10,
  biasprm: vec10,
  actrange: wp.vec2,
  actlimited: bool,
  actearly: bool,
  forcerange: wp.vec2,
  forcelimited: bool,
  lengthrange: wp.vec2,
  acc0: float,
  ctrlnum: int,
  spec: int,
  actnum: int,
  period: float,
  clamp_force: bool,
  electrical_saturated: bool,
):
  """Returns (force, implicit force-velocity slope, activation rates, next activations).

  control holds the actuator's controls, already clamped to their ranges. Without clamp_force,
  forcelimited only sets a DC motor's saturation flag, as for actuators on force-limited tendons,
  which clamp after the tendon scaling; electrical_saturated sets that flag outright.
  """
  rate = vec5(0.0)
  nxt = vec5(0.0)
  u_first = wp.where(ctrlnum > 0, control[0], 0.0)
  ctrl_act = u_first
  last = actnum - 1
  act_dot = float(0.0)
  slots = vec6i(-1, -1, -1, -1, -1, 0)
  x_I = float(0.0)
  if dyntype == DynType.DCMOTOR:
    slots = util_misc.dcmotor_slots(dynprm, gainprm)
  actuation = not (flags & DisableBit.ACTUATION)

  # Activation rates, as in forward._actuator_force.
  if actnum > 0 and actuation:
    if (
      dyntype == DynType.INTEGRATOR or dyntype == DynType.FILTER or dyntype == DynType.FILTEREXACT or dyntype == DynType.MUSCLE
    ):
      u_filter = u_first
      if (dyntype == DynType.FILTER or dyntype == DynType.FILTEREXACT) and period > 0.0:
        u_filter -= period * wp.round((u_filter - activation[last]) / period)
      act_dot = forward._scalar_act_dot(dyntype, dynprm, u_filter, activation[last])
    elif dyntype == DynType.DCMOTOR:
      # Each slot's rate is assigned once below: Warp's adjoint accumulates repeated assignments
      # to a vector element instead of overwriting them.
      slew_rate, integral_rate, thermal_rate, bristle_rate = float(0.0), float(0.0), float(0.0), float(0.0)
      if slots[0] >= 0:
        if ctrlnum > 0:
          u_first, slew_dot = forward._slew_limit(u_first, activation[slots[0]], dynprm[7], dt, 0.0)
          act_dot = slew_dot
        else:
          u_first = 0.0
          act_dot = 0.0
        slew_rate = act_dot
      if slots[1] >= 0:
        x_I = activation[slots[1]]
        act_dot = u_first - length
        Imax = dynprm[8]
        if Imax > 0.0:
          if x_I >= Imax:
            act_dot = wp.min(act_dot, 0.0)
          elif x_I <= -Imax:
            act_dot = wp.max(act_dot, 0.0)
        integral_rate = act_dot
      V = float(0.0)
      if ctrlnum > 0:
        V, _ = _dcmotor_voltage(control, spec, u_first, length, velocity, x_I, gainprm)
      R = gainprm[0]
      K = gainprm[1]
      te = wp.max(MJ_MINVAL, dynprm[0])
      if slots[2] >= 0:
        T = activation[slots[2]]
        R_eff = R * (1.0 + gainprm[2] * (T + dynprm[4] - gainprm[3]))
        current = (V - K * velocity) / R_eff
        if slots[4] >= 0:
          current = activation[last]
        act_dot = (R_eff * current * current - T / dynprm[2]) / dynprm[3]
        thermal_rate = act_dot
        R = R_eff
      if slots[3] >= 0:
        act_dot = _bristle_rate(velocity, biasprm, dynprm[5]) * activation[slots[3]] + velocity
        bristle_rate = act_dot
      if slots[4] >= 0:
        act_dot = (V / R - K / R * velocity - activation[last]) / te
        if dynprm[1] > 0.0:
          act_dot = wp.clamp(act_dot, -dynprm[1], dynprm[1])
      # The last slot's rate is act_dot itself.
      rate = vec5(
        _slot_rate(0, last, slots, slew_rate, integral_rate, thermal_rate, bristle_rate, act_dot),
        _slot_rate(1, last, slots, slew_rate, integral_rate, thermal_rate, bristle_rate, act_dot),
        _slot_rate(2, last, slots, slew_rate, integral_rate, thermal_rate, bristle_rate, act_dot),
        _slot_rate(3, last, slots, slew_rate, integral_rate, thermal_rate, bristle_rate, act_dot),
        _slot_rate(4, last, slots, slew_rate, integral_rate, thermal_rate, bristle_rate, act_dot),
      )
    elif dyntype == DynType.PID:
      if actnum == 2 or dynprm[1] > 0.0:
        slew_dot = float(0.0)
        if dynprm[1] > 0.0:
          if ctrlnum > 0:
            u_first, slew_dot = forward._slew_limit(u_first, activation[0], dynprm[1], dt, period)
          else:
            u_first = 0.0
        if actnum == 2:
          rate[0] = slew_dot
        else:
          act_dot = slew_dot
      if gainprm[0] > 0.0 and (actnum == 2 or dynprm[1] <= 0.0):
        err = u_first - length
        if period > 0.0:
          err -= period * wp.round(err / period)
        if dynprm[0] > 0.0:
          if activation[last] >= dynprm[0]:
            err = wp.min(err, 0.0)
          elif activation[last] <= -dynprm[0]:
            err = wp.max(err, 0.0)
        act_dot = err
    if dyntype != DynType.DCMOTOR:
      rate[last] = act_dot

  # Next activations, as in forward._next_activation; disabled actuators hold their state.
  mask = wp.where(disabled, 0.0, 1.0)
  for j in range(5):
    if j < actnum:
      a = activation[j]
      a_dot = mask * rate[j]
      if dyntype == DynType.DCMOTOR:
        if j == slots[4]:
          te = wp.max(MJ_MINVAL, dynprm[0])
          a = a + a_dot * te * (1.0 - wp.exp(-dt / te))
        elif j == slots[3]:
          rate_a = _bristle_rate(velocity, biasprm, dynprm[5])
          exp_ah = wp.exp(rate_a * dt)
          int_h = dt
          if wp.abs(rate_a) > MJ_MINVAL:
            int_h = (exp_ah - 1.0) / rate_a
          a = exp_ah * a + int_h * velocity
        elif j == slots[1]:
          a = a + a_dot * dt
          if dynprm[8] > 0.0:
            a = wp.clamp(a, -dynprm[8], dynprm[8])
        else:
          a = a + a_dot * dt
      else:
        a = support.next_act(dt, dyntype, dynprm, actrange, a, a_dot, 1.0, actlimited)
      nxt[j] = a

  # The control signal, with activation dynamics.
  if actnum > 0:
    if actearly and actuation:
      a = activation[last]
      if dyntype == DynType.DCMOTOR:
        if last == slots[4]:
          te = wp.max(MJ_MINVAL, dynprm[0])
          ctrl_act = a + act_dot * te * (1.0 - wp.exp(-dt / te))
        elif last == slots[3]:
          rate_a = _bristle_rate(velocity, biasprm, dynprm[5])
          exp_ah = wp.exp(rate_a * dt)
          int_h = dt
          if wp.abs(rate_a) > MJ_MINVAL:
            int_h = (exp_ah - 1.0) / rate_a
          ctrl_act = exp_ah * a + int_h * velocity
        elif last == slots[1]:
          ctrl_act = a + act_dot * dt
          if dynprm[8] > 0.0:
            ctrl_act = wp.clamp(ctrl_act, -dynprm[8], dynprm[8])
        else:
          ctrl_act = a + act_dot * dt
      else:
        ctrl_act = support.next_act(dt, dyntype, dynprm, actrange, a, act_dot, 1.0, actlimited)
    else:
      ctrl_act = activation[last]

  if not actuation or disabled:
    return float(0.0), float(0.0), rate, nxt

  # Gain and bias.
  gain = float(0.0)
  R_dc = float(0.0)
  if gaintype == GainType.FIXED:
    gain = gainprm[0]
  elif gaintype == GainType.AFFINE:
    gain = gainprm[0] + gainprm[1] * length + gainprm[2] * velocity
  elif gaintype == GainType.MUSCLE:
    gain = util_misc.muscle_gain(length, velocity, lengthrange, acc0, gainprm)
  elif gaintype == GainType.DCMOTOR:
    K = gainprm[1]
    if dyntype == DynType.DCMOTOR:
      R_dc = _dcmotor_resistance(activation, slots, dynprm, gainprm)
    else:
      R_dc = wp.max(MJ_MINVAL, gainprm[0])
    gain = wp.where(dynprm[0] > 0.0, K, K / R_dc)
    if dynprm[0] <= 0.0:
      if ctrlnum == 0:
        ctrl_act = 0.0
      elif (spec & (CtrlInput.POS | CtrlInput.VEL | CtrlInput.FF)) != 0:
        x_I_force = float(0.0)
        if actnum > 0 and slots[1] >= 0:
          x_I_force = activation[slots[1]]
        ctrl_act, _ = _dcmotor_voltage(control, spec, u_first, length, velocity, x_I_force, gainprm)
      else:
        ctrl_act = u_first
  bias = float(0.0)
  if biastype == BiasType.AFFINE:
    bias = biasprm[0] + biasprm[1] * length + biasprm[2] * velocity
  elif biastype == BiasType.MUSCLE:
    bias = util_misc.muscle_bias(length, lengthrange, acc0, biasprm)
  elif biastype == BiasType.DCMOTOR:
    if dynprm[0] <= 0.0:
      bias -= gain * gainprm[1] * velocity

  force = float(0.0)
  if gaintype == GainType.PID:
    u4 = _servo_inputs(control, spec, u_first)
    qref = u4[0]
    if period > 0.0:
      qref -= period * wp.round((qref - length) / period)
    force = -biasprm[1] * qref - biasprm[2] * u4[1] + u4[2]
    if actnum > 0 and gainprm[0] > 0.0 and (actnum == 2 or dynprm[1] <= 0.0):
      force += gainprm[0] * ctrl_act
    force += bias
  else:
    if period > 0.0:
      ctrl_act -= period * wp.round((ctrl_act - length) / period)
    force = gain * ctrl_act + bias

  if forcelimited and clamp_force:
    force = wp.clamp(force, forcerange[0], forcerange[1])
  if biastype == BiasType.DCMOTOR:
    if biasprm[0] != 0.0:
      force += biasprm[0] * wp.sin(biasprm[1] * length + biasprm[2])
    if actnum > 0 and dynprm[5] > 0.0:
      force -= dynprm[5] * activation[slots[3]] + dynprm[6] * rate[slots[3]]

  # The implicit velocity derivative, as in derivative._qderiv_actuator_passive_vel.
  slope_gain = float(0.0)
  slope = float(0.0)
  dc = gaintype == GainType.DCMOTOR or biastype == BiasType.DCMOTOR
  saturated = int(0)
  if dc:
    if R_dc == 0.0:
      R_dc = _dcmotor_resistance(activation, slots, dynprm, gainprm)
    saturated = _dcmotor_saturation(
      control,
      activation,
      rate,
      length,
      velocity,
      dt,
      dynprm,
      gainprm,
      slots,
      spec,
      ctrlnum,
      actnum,
      actearly,
      actlimited,
      actrange,
      forcerange,
      forcelimited,
      R_dc,
    )
    if electrical_saturated:
      saturated = saturated | 1
  if gaintype == GainType.AFFINE:
    slope_gain = gainprm[2]
  elif gaintype == GainType.MUSCLE:
    slope_gain = util_misc.muscle_gain_vel_deriv(length, velocity, lengthrange, acc0, gainprm)
  elif gaintype == GainType.DCMOTOR:
    K = gainprm[1]
    te = dynprm[0]
    if (saturated & 1) == 0:
      dVdw = float(0.0)
      if (spec & (CtrlInput.POS | CtrlInput.VEL | CtrlInput.FF)) != 0 and (saturated & 2) == 0:
        dVdw = -gainprm[6] * wp.max(MJ_MINVAL, gainprm[0]) / K + K
      if te > 0.0:
        if actearly and (saturated & 4) == 0:
          slope += K * (dVdw - K) * (1.0 - wp.exp(-dt / te)) / R_dc
      elif dVdw != 0.0:
        slope += K * dVdw / R_dc
    if dynprm[6] > 0.0:
      slope -= dynprm[6]
  if biastype == BiasType.AFFINE:
    slope += biasprm[2]
  elif biastype == BiasType.DCMOTOR:
    if dynprm[0] <= 0.0 and (saturated & 1) == 0:
      slope -= gainprm[1] * gainprm[1] / R_dc
  if slope == 0.0 and slope_gain == 0.0:
    return force, float(0.0), rate, nxt
  if forcelimited and not dc:
    if force <= forcerange[0] or force >= forcerange[1]:
      return force, float(0.0), rate, nxt
  if dyntype != DynType.NONE:
    if slope_gain != 0.0:
      a = activation[last]
      if actearly:
        a = support.next_act(dt, dyntype, dynprm, actrange, activation[last], rate[last], 1.0, actlimited)
      slope += slope_gain * a
  elif slope_gain != 0.0 and ctrlnum > 0:
    slope += slope_gain * control[0]
  return force, slope, rate, nxt


@wp.func
def _dcmotor_saturation(
  # In:
  control: wp.vec4,
  activation: vec5,
  rate: vec5,
  length: float,
  velocity: float,
  dt: float,
  dynprm: vec10,
  gainprm: vec10,
  slots: vec6i,
  spec: int,
  ctrlnum: int,
  actnum: int,
  actearly: bool,
  actlimited: bool,
  actrange: wp.vec2,
  forcerange: wp.vec2,
  forcelimited: bool,
  R: float,
) -> int:
  """derivative._dcmotor_saturation: 1 electrical force clamped, 2 Vmax hit, 4 dimax clamped.

  Keep the two in step. The tendon actuator force limit check of flag 1 is the caller's
  (general_actuator's electrical_saturated), as it reads the other actuators' forces.
  """
  K = gainprm[1]
  te = dynprm[0]
  saturated = int(0)
  u_first = float(0.0)
  if ctrlnum > 0:
    u_first = control[0]
    if actnum > 0 and slots[0] >= 0:
      slew = dynprm[7] * dt
      u_first = wp.clamp(u_first, activation[slots[0]] - slew, activation[slots[0]] + slew)
  V = float(0.0)
  if ctrlnum > 0:
    x_I = float(0.0)
    if actnum > 0 and slots[1] >= 0:
      x_I = activation[slots[1]]
    V, vmax = _dcmotor_voltage(control, spec, u_first, length, velocity, x_I, gainprm)
    if vmax:
      saturated = saturated | 2
  f_elec = float(0.0)
  if te > 0.0:
    last = actnum - 1
    current = activation[last]
    current_dot = rate[last]
    if actearly:
      current += current_dot * te * (1.0 - wp.exp(-dt / te))
      if actlimited:
        current = wp.clamp(current, actrange[0], actrange[1])
    f_elec = K * current
    if dynprm[1] > 0.0 and wp.abs(current_dot) >= dynprm[1]:
      saturated = saturated | 4
  else:
    f_elec = K / R * (V - K * velocity)
  if forcelimited:
    if f_elec <= forcerange[0] or f_elec >= forcerange[1]:
      saturated = saturated | 1
  return saturated


@wp.func
def _clamp_ctrl(u: float, lower: float, upper: float, limited: bool) -> float:
  if limited:
    return wp.clamp(u, lower, upper)
  return u


@wp.func
def general_contract(
  # In:
  length: float,
  velocity: float,
  control: wp.vec4,
  ctrl_lower: wp.vec4,
  ctrl_upper: wp.vec4,
  ctrl_limited: int,
  activation: vec5,
  dt: float,
  flags: int,
  disabled: bool,
  dyntype: int,
  gaintype: int,
  biastype: int,
  dynprm: vec10,
  gainprm: vec10,
  biasprm: vec10,
  actrange: wp.vec2,
  actlimited: bool,
  actearly: bool,
  forcerange: wp.vec2,
  forcelimited: bool,
  lengthrange: wp.vec2,
  acc0: float,
  ctrlnum: int,
  spec: int,
  actnum: int,
  period: float,
  force_bar: float,
  slope_bar: float,
  state_bar: vec5,
  rate_bar: vec5,
  mechanical_bar: float,
  separate: bool,
  clamp_force: bool,
  electrical_saturated: bool,
):
  """Contracts general_actuator's outputs with their cotangents.

  control holds raw controls; bit k of ctrl_limited marks control k as clamped to its range.
  With separate, a DC motor's mechanical force (cogging and LuGre friction) takes mechanical_bar
  and the electrical rest force_bar: on a tendon with an actuator force limit, the forward
  scales only the electrical force.
  """
  clamp = not (flags & DisableBit.CLAMPCTRL)
  clamped = wp.vec4(
    _clamp_ctrl(control[0], ctrl_lower[0], ctrl_upper[0], clamp and (ctrl_limited & 1) != 0),
    _clamp_ctrl(control[1], ctrl_lower[1], ctrl_upper[1], clamp and (ctrl_limited & 2) != 0),
    _clamp_ctrl(control[2], ctrl_lower[2], ctrl_upper[2], clamp and (ctrl_limited & 4) != 0),
    _clamp_ctrl(control[3], ctrl_lower[3], ctrl_upper[3], clamp and (ctrl_limited & 8) != 0),
  )
  force, slope, rate, nxt = general_actuator(
    length,
    velocity,
    clamped,
    activation,
    dt,
    flags,
    disabled,
    dyntype,
    gaintype,
    biastype,
    dynprm,
    gainprm,
    biasprm,
    actrange,
    actlimited,
    actearly,
    forcerange,
    forcelimited,
    lengthrange,
    acc0,
    ctrlnum,
    spec,
    actnum,
    period,
    clamp_force,
    electrical_saturated,
  )
  mechanical = float(0.0)
  if separate and biastype == BiasType.DCMOTOR:
    if biasprm[0] != 0.0:
      mechanical += biasprm[0] * wp.sin(biasprm[1] * length + biasprm[2])
    if actnum > 0 and dynprm[5] > 0.0:
      slots = vec6i(-1, -1, -1, -1, -1, 0)
      if dyntype == DynType.DCMOTOR:
        slots = util_misc.dcmotor_slots(dynprm, gainprm)
      mechanical -= dynprm[5] * activation[slots[3]] + dynprm[6] * rate[slots[3]]
  return (
    force_bar * (force - mechanical)
    + mechanical_bar * mechanical
    + slope_bar * slope
    + wp.dot(state_bar, nxt)
    + wp.dot(rate_bar, rate)
  )
