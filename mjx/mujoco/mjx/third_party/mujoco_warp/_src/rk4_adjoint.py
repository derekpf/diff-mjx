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
"""Reverse of forward.rungekutta4.

The RK4 step evaluates the forward dynamics at four stage states s_k = (qpos_k, qvel_k, act_k):
s_0 is the input, and for k > 0

  qpos_k = qpos_0 (+) A_k dt w_{k-1},  qvel_k = qvel_0 + A_k dt qacc_{k-1},
  act_k = act_0 + A_k dt act_dot_{k-1},

where w_0 = qvel_0 and w_k = rkmk(qvel_k, w_{k-1}) applies the Runge-Kutta-Munthe-Kaas
correction to ball and free joints. The step then advances s_0 with qvel_rk = sum_k B_k w_k,
qacc_rk = sum_k B_k qacc_k and act_dot_rk = sum_k B_k act_dot_k.

Each stage's forward is the forward of an Euler step from s_k, so its VJP is the Euler step
adjoint seeded on qacc and act_dot only. The reverse replays the stages as Euler steps of
euler_model(m), which shares m's parameter arrays (and so their gradients), reverses the final
advance, then walks the stages from last to first, chaining each stage's input cotangents
through the correction and the stage perturbation. Sensors read the first stage and the
kinematic outputs the last, as in the forward. Stages run at t0 + A_k dt, where delayed controls
read the history, and the step's history inserts are the first stage's. Plastic references update
with the new qpos, qvel_rk and the first stage's tendon kinematics, which the forward leaves in
d_out. With sleep, the stages skip trees asleep at the start and the final advance puts trees to
sleep: the replays start with awake trees' sleep counters reset, so they put none to sleep, and
the final advance's reverse masks the step's sleeping trees.
"""

import dataclasses

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import adjoint_util
from mujoco.mjx.third_party.mujoco_warp._src import forward
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import plastic_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import sleep_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import smooth
from mujoco.mjx.third_party.mujoco_warp._src import smooth_flex_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import util_misc
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINAWAKE
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import DynType
from mujoco.mjx.third_party.mujoco_warp._src.types import IntegratorType
from mujoco.mjx.third_party.mujoco_warp._src.types import JointType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import vec10

wp.set_module_options({"enable_backward": True})

_A = (0.5, 0.5, 1.0)
_B = (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)
# Step outputs whose cotangents seed an Euler step's reverse, and the kinematic outputs.
_OUT_FIELDS = ("qpos", "qvel", "qacc", "act", "act_dot", "history", "plastic")
# The forward leaves the last stage's values of these, and of the actuator ones, in the step output.
_KINEMATICS_FIELDS = (
  "site_xpos",
  "xpos",
  "xquat",
  "site_xquat",
  "geom_xpos",
  "geom_xquat",
  "xanchor",
  "xipos",
  "xiquat",
  "subtree_com",
  "ten_length",
  "ten_J",
  "flexvert_xpos",
  "flexnode_xpos",
)
_ACTUATOR_FIELDS = ("actuator_force", "qfrc_actuator")


@dataclasses.dataclass
class RK4Context:
  """Stage states, stage outputs and their cotangents (lists indexed by stage)."""

  out: Data
  kinematics: dict
  sensordata: wp.array
  actuator: dict
  qpos: list
  qvel: list
  act: list
  qacc: list
  act_dot: list
  qvel_stage: list
  time: list
  qvel_rk: wp.array
  act_dot_rk: wp.array
  adj_qpos0: wp.array
  adj_qvel0: wp.array
  adj_act0: wp.array
  adj_qvel_rk: wp.array
  adj_qacc_rk: wp.array
  adj_act_dot_rk: wp.array
  adj_qacc: list
  adj_act_dot: list
  adj_qvel_stage: list
  scratch_qpos: wp.array
  scratch_qvel: wp.array
  qpos_bar: wp.array
  qvel_bar: wp.array
  tree_asleep: wp.array
  res_ten_length: wp.array
  res_ten_J: wp.array
  bristle_bar: wp.array


# Euler models of RK4 models, by their shared arrays and options.
def euler_model(m: Model) -> Model:
  """Returns m with the Euler integrator (without implicit damping), sharing m's arrays."""
  flags = int(m.opt.disableflags | DisableBit.EULERDAMP)
  return dataclasses.replace(m, opt=dataclasses.replace(m.opt, integrator=int(IntegratorType.EULER), disableflags=flags))


def create_context(m: Model, d: Data) -> RK4Context:
  def grad_like(array):
    # Clones keep values the forward never writes, such as the world body's pose.
    return wp.clone(array, requires_grad=True)

  def zeros(array):
    return wp.zeros_like(array, requires_grad=False)

  # forward.step writes the stage outputs in full: clone every field.
  out = adjoint_util._clone_nograd(d, lambda path: True)
  out = dataclasses.replace(out, **{name: grad_like(getattr(d, name)) for name in _OUT_FIELDS})
  return RK4Context(
    out=out,
    kinematics={name: grad_like(getattr(d, name)) for name in _KINEMATICS_FIELDS},
    sensordata=grad_like(d.sensordata),
    actuator={name: grad_like(getattr(d, name)) for name in _ACTUATOR_FIELDS},
    qpos=[None] + [grad_like(d.qpos) for _ in range(3)],
    qvel=[None] + [grad_like(d.qvel) for _ in range(3)],
    act=[None] + [grad_like(d.act) for _ in range(3)],
    qacc=[zeros(d.qacc) for _ in range(4)],
    act_dot=[zeros(d.act_dot) for _ in range(4)],
    qvel_stage=[zeros(d.qvel) for _ in range(4)],
    time=[None] + [zeros(d.time) for _ in range(3)],
    qvel_rk=zeros(d.qvel),
    act_dot_rk=zeros(d.act_dot),
    adj_qpos0=zeros(d.qpos),
    adj_qvel0=zeros(d.qvel),
    adj_act0=zeros(d.act),
    adj_qvel_rk=zeros(d.qvel),
    adj_qacc_rk=zeros(d.qvel),
    adj_act_dot_rk=zeros(d.act_dot),
    adj_qacc=[zeros(d.qvel) for _ in range(4)],
    adj_act_dot=[zeros(d.act_dot) for _ in range(4)],
    adj_qvel_stage=[zeros(d.qvel) for _ in range(4)],
    scratch_qpos=zeros(d.qpos),
    scratch_qvel=zeros(d.qvel),
    qpos_bar=zeros(d.qpos),
    qvel_bar=zeros(d.qvel),
    tree_asleep=wp.zeros_like(d.tree_asleep),
    res_ten_length=zeros(d.ten_length),
    res_ten_J=zeros(d.ten_J),
    bristle_bar=zeros(d.act),
  )


@wp.kernel
def _stage_position(
  # Model:
  opt_timestep: wp.array[float],
  jnt_type: wp.array[int],
  jnt_qposadr: wp.array[int],
  jnt_dofadr: wp.array[int],
  # Data in:
  qpos_in: wp.array2d[float],
  # In:
  velocity: wp.array2d[float],
  scale: float,
  # Out:
  position_out: wp.array2d[float],
):
  """Replays forward._next_position; launched with adjoint=True for its VJP."""
  worldid, jntid = wp.tid()
  timestep = opt_timestep[worldid % opt_timestep.shape[0]]
  jnttype = jnt_type[jntid]
  qpos_adr = jnt_qposadr[jntid]
  dof_adr = jnt_dofadr[jntid]
  qvel_lin, qvel_ang = wp.vec3(), wp.vec3()
  if jnttype == JointType.FREE:
    qvel_lin = wp.vec3(velocity[worldid, dof_adr], velocity[worldid, dof_adr + 1], velocity[worldid, dof_adr + 2]) * scale
    qvel_ang = wp.vec3(velocity[worldid, dof_adr + 3], velocity[worldid, dof_adr + 4], velocity[worldid, dof_adr + 5]) * scale
  elif jnttype == JointType.BALL:
    qvel_ang = wp.vec3(velocity[worldid, dof_adr], velocity[worldid, dof_adr + 1], velocity[worldid, dof_adr + 2]) * scale
  else:
    position_out[worldid, qpos_adr] = qpos_in[worldid, qpos_adr] + timestep * velocity[worldid, dof_adr] * scale
    return
  forward.next_position(qpos_in, jnttype, qpos_adr, timestep, worldid, qvel_lin, qvel_ang, position_out)


@wp.kernel
def _stage_correction(
  # Model:
  opt_timestep: wp.array[float],
  jnt_type: wp.array[int],
  jnt_dofadr: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  # In:
  previous: wp.array2d[float],
  scale: float,
  # Out:
  stage_out: wp.array2d[float],
):
  """Replays forward._rk_correct_velocity; launched with adjoint=True for its VJP."""
  worldid, jntid = wp.tid()
  timestep = opt_timestep[worldid % opt_timestep.shape[0]]
  jnttype = jnt_type[jntid]
  dofadr = jnt_dofadr[jntid]
  if jnttype == JointType.HINGE or jnttype == JointType.SLIDE:
    stage_out[worldid, dofadr] = qvel_in[worldid, dofadr]
    return
  rotadr = dofadr
  if jnttype == JointType.FREE:
    rotadr = dofadr + 3
    for i in range(3):
      stage_out[worldid, dofadr + i] = qvel_in[worldid, dofadr + i]
  prev = wp.vec3(previous[worldid, rotadr], previous[worldid, rotadr + 1], previous[worldid, rotadr + 2])
  vel = wp.vec3(qvel_in[worldid, rotadr], qvel_in[worldid, rotadr + 1], qvel_in[worldid, rotadr + 2])
  res = math.deriv_expmap(timestep * scale * prev, vel)
  for i in range(3):
    stage_out[worldid, rotadr + i] = res[i]


@wp.kernel(enable_backward=False)
def _accumulate(
  # Model:
  opt_timestep: wp.array[float],
  # In:
  scale: float,
  timestep_power: int,
  x: wp.array2d[float],
  # Out:
  y_out: wp.array2d[float],
):
  """Adds scale * dt^timestep_power * x to y."""
  worldid, i = wp.tid()
  weight = scale
  if timestep_power == 1:
    weight *= opt_timestep[worldid % opt_timestep.shape[0]]
  y_out[worldid, i] += weight * x[worldid, i]


@wp.kernel(enable_backward=False)
def _stage_activation_vjp(
  # Model:
  opt_timestep: wp.array[float],
  actuator_actadr: wp.array[int],
  actuator_actnum: wp.array[int],
  # In:
  scale: float,
  act_bar: wp.array2d[float],
  # Out:
  adj_act0_out: wp.array2d[float],
  adj_act_dot_out: wp.array2d[float],
):
  """VJP of the stage activation act_0 + scale * dt * act_dot."""
  worldid, uid = wp.tid()
  actadr = actuator_actadr[uid]
  if actadr < 0:
    return
  h = scale * opt_timestep[worldid % opt_timestep.shape[0]]
  for j in range(actadr, actadr + actuator_actnum[uid]):
    g = act_bar[worldid, j]
    adj_act0_out[worldid, j] += g
    adj_act_dot_out[worldid, j] += h * g


@wp.kernel(enable_backward=False)
def _final_activation_vjp(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableactuator: int,
  actuator_dyntype: wp.array[int],
  actuator_actadr: wp.array[int],
  actuator_actnum: wp.array[int],
  actuator_dynprm: wp.array2d[vec10],
  actuator_gainprm: wp.array2d[vec10],
  actuator_actlimited: wp.array[bool],
  actuator_actrange: wp.array2d[wp.vec2],
  actuator_group: wp.array[int],
  # In:
  act0: wp.array2d[float],
  act_dot_rk: wp.array2d[float],
  act_bar: wp.array2d[float],
  # Out:
  adj_act0_out: wp.array2d[float],
  adj_act_dot_out: wp.array2d[float],
  bristle_bar_out: wp.array2d[float],
):
  """VJP of forward._next_activation's final advance.

  A DC motor's bristle state advances exactly with the step's starting velocity, as the first
  stage's Euler step advances it: its cotangent goes to bristle_bar_out, which seeds that stage.
  """
  worldid, uid = wp.tid()
  actadr = actuator_actadr[uid]
  if actadr < 0:
    return
  dyntype = actuator_dyntype[uid]
  dt = opt_timestep[worldid % opt_timestep.shape[0]]
  mask = float(1.0)
  if opt_disableactuator != 0 and util_misc.actuator_disabled(opt_disableactuator, actuator_group[uid]):
    mask = 0.0
  dynprm = actuator_dynprm[worldid % actuator_dynprm.shape[0], uid]
  if dyntype == DynType.DCMOTOR:
    # The current integrates exactly, the integral clamps at Imax, the rest step explicitly.
    slots = util_misc.dcmotor_slots(dynprm, actuator_gainprm[worldid % actuator_gainprm.shape[0], uid])
    for j in range(actadr, actadr + actuator_actnum[uid]):
      g = act_bar[worldid, j]
      offset = j - actadr
      slot_coef = dt
      if offset == slots[3]:
        bristle_bar_out[worldid, j] = g
        continue
      if offset == slots[4]:
        te = wp.max(MJ_MINVAL, dynprm[0])
        slot_coef = te * (1.0 - wp.exp(-dt / te))
      elif offset == slots[1] and dynprm[8] > 0.0:
        raw = act0[worldid, j] + mask * act_dot_rk[worldid, j] * dt
        if raw < -dynprm[8] or raw > dynprm[8]:
          continue
      adj_act0_out[worldid, j] += g
      adj_act_dot_out[worldid, j] += mask * slot_coef * g
    return
  coef = dt
  if dyntype == DynType.FILTEREXACT:
    tau = wp.max(MJ_MINVAL, dynprm[0])
    coef = tau * (1.0 - wp.exp(-dt / tau))
  actrange = actuator_actrange[worldid % actuator_actrange.shape[0], uid]
  for j in range(actadr, actadr + actuator_actnum[uid]):
    g = act_bar[worldid, j]
    raw = act0[worldid, j] + mask * act_dot_rk[worldid, j] * coef
    if actuator_actlimited[uid] and (raw < actrange[0] or raw > actrange[1]):
      continue
    adj_act0_out[worldid, j] += g
    adj_act_dot_out[worldid, j] += mask * coef * g


@wp.kernel(enable_backward=False)
def _awake_counters(
  # Data in:
  tree_asleep_in: wp.array2d[int],
  # Out:
  stage_asleep_out: wp.array2d[int],
):
  """Resets awake trees' sleep counters, so that no stage replay puts a tree to sleep."""
  worldid, treeid = wp.tid()
  value = tree_asleep_in[worldid, treeid]
  if value < 0:
    value = -(1 + MJ_MINAWAKE)
  stage_asleep_out[worldid, treeid] = value


def _axpy(m: Model, scale: float, x: wp.array, y: wp.array, timestep: bool = False):
  if x.size:
    wp.launch(_accumulate, dim=x.shape, inputs=[m.opt.timestep, scale, int(timestep), x], outputs=[y])


def _first_stage_fields(m: Model) -> tuple[str, ...]:
  """Kinematics that forward.rungekutta4 restores from the first stage for the plastic update."""
  fields = []
  if m.nplastic and m.ntendon:
    fields += ["ten_length", "ten_J"]
  if m.nplastic and m.nflexvert:
    fields.append("flexvert_xpos")
    if m.nflexnode:
      fields.append("flexnode_xpos")
    if m.nflexrodedge:
      fields.append("xquat")
  return tuple(fields)


def step_backward(m: Model, d: Data, d_out: Data, bc, stage_backward, kinematics_grad: bool, sensor_grad: bool):
  """Accumulates the RK4 step's input and parameter cotangents."""
  ctx: RK4Context = bc.rk4_ctx
  me = euler_model(m)
  na = m.na
  plastic = plastic_adjoint.plastic_active(m) and d_out.plastic.grad is not None and d.plastic.grad is not None
  # The forward leaves the first stage's tendon and flex kinematics in d_out for plastic models.
  first_stage_fields = _first_stage_fields(m)
  # The actuator outputs with cotangents.
  actuator = tuple(name for name in _ACTUATOR_FIELDS if getattr(d_out, name).size and getattr(d_out, name).grad is not None)

  sleep = sleep_adjoint.sleep_active(m)
  if sleep:
    # The step decides sleep once, at its end; the stages' Euler replays must not.
    wp.launch(_awake_counters, dim=d.tree_asleep.shape, inputs=[d.tree_asleep], outputs=[ctx.tree_asleep])
  asleep = {"tree_asleep": ctx.tree_asleep} if sleep else {}

  def stage_in(k):
    if k == 0:
      return dataclasses.replace(d, **asleep) if sleep else d
    # Stages run at t0 + A dt, where delayed controls read the history.
    return dataclasses.replace(d, qpos=ctx.qpos[k], qvel=ctx.qvel[k], act=ctx.act[k], time=ctx.time[k], **asleep)

  def stage_out(k):
    fields = {}
    if k == 3 and kinematics_grad:
      fields.update({name: a for name, a in ctx.kinematics.items() if name not in first_stage_fields})
    if k == 3:
      fields.update({name: ctx.actuator[name] for name in actuator})
    if k == 0:
      fields.update({name: ctx.kinematics[name] for name in first_stage_fields})
    if k == 0 and sensor_grad:
      fields["sensordata"] = ctx.sensordata
    return dataclasses.replace(ctx.out, **fields)

  def run(k):
    out = stage_out(k)
    forward.step(me, stage_in(k), out)
    # wp.copy also copies gradients between arrays that require them: clear the copied inputs'.
    for name in ("qpos", "qvel", "act", "history", "plastic"):
      grad = getattr(out, name).grad
      if grad is not None and grad.size:
        grad.zero_()
    return out

  # Replay the stages.
  out = run(0)
  wp.copy(ctx.qacc[0], out.qacc)
  if sleep:
    # The stage perturbation skips sleeping trees, which keep the input state.
    for k in (1, 2, 3):
      for dst, src in ((ctx.qpos[k], d.qpos), (ctx.qvel[k], d.qvel), (ctx.act[k], d.act)):
        if src.size:
          wp.copy(dst, src)
  if na:
    wp.copy(ctx.act_dot[0], out.act_dot)
  wp.copy(ctx.qvel_stage[0], d.qvel)
  for i in range(3):
    k, a = i + 1, _A[i]
    # forward._rk_perturb_state reads the previous stage's acceleration and activation rate.
    perturb = dataclasses.replace(
      out, qpos=ctx.qpos[k], qvel=ctx.qvel[k], act=ctx.act[k], qacc=ctx.qacc[i], act_dot=ctx.act_dot[i], time=ctx.time[k]
    )
    forward._rk_perturb_state(m, perturb, a, d.qpos, d.qvel, ctx.qvel_stage[i], d.act if na else None, d.time)
    out = run(k)
    wp.copy(ctx.qacc[k], out.qacc)
    if na:
      wp.copy(ctx.act_dot[k], out.act_dot)
    wp.launch(
      forward._rk_correct_velocity,
      dim=(d.nworld, m.njnt),
      inputs=[m.opt.timestep, m.jnt_type, m.jnt_dofadr, ctx.qvel[k], ctx.qvel_stage[i], a],
      outputs=[ctx.qvel_stage[k]],
    )
  ctx.qvel_rk.zero_()
  ctx.act_dot_rk.zero_()
  for k in range(4):
    _axpy(m, _B[k], ctx.qvel_stage[k], ctx.qvel_rk)
    _axpy(m, _B[k], ctx.act_dot[k], ctx.act_dot_rk)

  # Reverse the final advance.
  for array in (
    ctx.adj_qpos0,
    ctx.adj_qvel0,
    ctx.adj_act0,
    ctx.adj_qvel_rk,
    ctx.adj_qacc_rk,
    ctx.adj_act_dot_rk,
    ctx.bristle_bar,
  ):
    array.zero_()
  qpos_bar, qvel_bar = d_out.qpos.grad, d_out.qvel.grad
  if sleep:
    # Trees asleep through the step pass qpos and qvel through; one put to sleep at its end has
    # its qvel zeroed (its qacc is qacc_rk). The stages' reverses keep sleeping trees' qacc out.
    sleep_adjoint.masks(m, d, d_out, bc)
    for bar, copy in ((qpos_bar, ctx.qpos_bar), (qvel_bar, ctx.qvel_bar)):
      copy.zero_()
      if bar is not None:
        wp.copy(copy, bar)
    qpos_bar, qvel_bar = ctx.qpos_bar, ctx.qvel_bar
    wp.launch(
      sleep_adjoint._split_outputs, dim=qpos_bar.shape, inputs=[bc.sleep_qpos_mask, False], outputs=[qpos_bar, ctx.adj_qpos0]
    )
    wp.launch(
      sleep_adjoint._split_outputs, dim=qvel_bar.shape, inputs=[bc.sleep_dof_mask, True], outputs=[qvel_bar, ctx.adj_qvel0]
    )
  if plastic:
    # The reference update reads the new qpos, qvel_rk (the velocity the step integrates qpos
    # with) and the first stage's tendon kinematics.
    if qpos_bar is not ctx.qpos_bar:
      ctx.qpos_bar.zero_()
      if qpos_bar is not None:
        wp.copy(ctx.qpos_bar, qpos_bar)
      qpos_bar = ctx.qpos_bar
    ctx.res_ten_length.zero_()
    ctx.res_ten_J.zero_()
    plastic_bar = d_out.plastic.grad
    sleep_dof_mask = bc.sleep_dof_mask if sleep else None
    wp.launch(plastic_adjoint._passthrough, dim=d.plastic.shape, inputs=[plastic_bar], outputs=[d.plastic.grad])
    wp.launch(
      plastic_adjoint._plastic_joint_vjp,
      dim=(d.nworld, m.njnt),
      inputs=[
        m.jnt_type,
        m.jnt_qposadr,
        m.jnt_dofadr,
        m.jnt_plasticadr,
        m.jnt_springyield,
        d_out.qpos,
        d.plastic,
        plastic_bar,
        sleep_dof_mask,
      ],
      outputs=[qpos_bar, d.plastic.grad],
    )
    wp.launch(
      plastic_adjoint._plastic_tendon_vjp,
      dim=(d.nworld, m.ntendon),
      inputs=[
        m.ntree,
        m.opt.timestep,
        m.jnt_qposadr,
        m.tree_dofadr,
        m.tendon_adr,
        m.tendon_num,
        m.tendon_plasticadr,
        m.tendon_treenum,
        m.tendon_treeid,
        m.ten_J_rownnz,
        m.ten_J_rowadr,
        m.ten_J_colind,
        m.tendon_springyield,
        m.wrap_type,
        m.wrap_objid,
        m.wrap_prm,
        d_out.qpos,
        ctx.qvel_rk,
        d.plastic,
        d_out.ten_J,
        d_out.ten_length,
        plastic_bar,
        sleep_dof_mask,
      ],
      outputs=[qpos_bar, ctx.adj_qvel_rk, d.plastic.grad, ctx.res_ten_length, ctx.res_ten_J],
    )
  plastic_grads = d_out.plastic.grad is not None and d.plastic.grad is not None
  if m.nplastic and plastic_grads and not plastic_adjoint.plastic_active(m):
    # Springs disabled: the references stay put; only rods' directors move, reversed below.
    wp.launch(plastic_adjoint._passthrough, dim=d.plastic.shape, inputs=[d_out.plastic.grad], outputs=[d.plastic.grad])
  rods = bool(m.nplastic and m.nflexrodedge)
  flex = plastic and smooth_flex_adjoint.flex_plastic(m)
  if (rods or flex) and plastic_grads:
    # The final advance updates rods' directors and flexes' plastic references at the first
    # stage's kinematics, which the forward restores: replay them.
    d0 = dataclasses.replace(
      bc.scratch,
      nworld=d.nworld,
      qpos=d.qpos,
      qvel=d.qvel,
      plastic=d.plastic,
      mocap_pos=d.mocap_pos,
      mocap_quat=d.mocap_quat,
      # Sleeping trees keep their poses, which the replay recomputes with every tree awake.
      tree_awake=bc.sleep_tree_awake if sleep else d.tree_awake,
    )
    smooth.kinematics(me, d0)
    smooth.com_pos(me, d0)
    smooth.flex(me, d0)
    if flex:
      # The return maps read the vertices moved by qvel_rk, the velocity the step integrates with.
      smooth_flex_adjoint.plastic_update_backward(
        m, d0, ctx.qvel_rk, d_out.plastic.grad, d.plastic.grad, ctx.adj_qvel_rk, ctx.adj_qpos0, bc
      )
    if rods:
      smooth_flex_adjoint.rod_state_backward(m, d0, d_out.plastic.grad, bc, ctx.adj_qpos0, d.plastic.grad)
  if qpos_bar is not None:
    wp.launch(
      _stage_position,
      dim=(d.nworld, m.njnt),
      inputs=[m.opt.timestep, m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d.qpos, ctx.qvel_rk, 1.0],
      outputs=[ctx.scratch_qpos],
      adj_inputs=[None, None, None, None, ctx.adj_qpos0, ctx.adj_qvel_rk, 0.0],
      adj_outputs=[qpos_bar],
      adjoint=True,
    )
  if qvel_bar is not None:
    _axpy(m, 1.0, qvel_bar, ctx.adj_qvel0)
    _axpy(m, 1.0, qvel_bar, ctx.adj_qacc_rk, timestep=True)
  if d_out.qacc.grad is not None:
    _axpy(m, 1.0, d_out.qacc.grad, ctx.adj_qacc_rk)
  if na and d_out.act.grad is not None:
    wp.launch(
      _final_activation_vjp,
      dim=(d.nworld, m.nactuator),
      inputs=[
        m.opt.timestep,
        m.opt.disableactuator,
        m.actuator_dyntype,
        m.actuator_actadr,
        m.actuator_actnum,
        m.actuator_dynprm,
        m.actuator_gainprm,
        m.actuator_actlimited,
        m.actuator_actrange,
        m.actuator_group,
        d.act,
        ctx.act_dot_rk,
        d_out.act.grad,
      ],
      outputs=[ctx.adj_act0, ctx.adj_act_dot_rk, ctx.bristle_bar],
    )
  for k in range(4):
    for array in (ctx.adj_qacc[k], ctx.adj_act_dot[k], ctx.adj_qvel_stage[k]):
      array.zero_()
    _axpy(m, _B[k], ctx.adj_qacc_rk, ctx.adj_qacc[k])
    _axpy(m, _B[k], ctx.adj_act_dot_rk, ctx.adj_act_dot[k])
    _axpy(m, _B[k], ctx.adj_qvel_rk, ctx.adj_qvel_stage[k])
  if na and d_out.act_dot.grad is not None:
    # act_dot keeps the last stage's value.
    _axpy(m, 1.0, d_out.act_dot.grad, ctx.adj_act_dot[3])

  # Reverse the stages, last to first.
  for k in (3, 2, 1, 0):
    if k != 3:
      out = run(k)
    wp.copy(out.qacc.grad, ctx.adj_qacc[k])
    if na:
      wp.copy(out.act_dot.grad, ctx.adj_act_dot[k])
    if k == 3 and kinematics_grad:
      for name in _KINEMATICS_FIELDS:
        grad = getattr(d_out, name).grad
        if name not in first_stage_fields and grad is not None and grad.size:
          wp.copy(ctx.kinematics[name].grad, grad)
    if k == 3:
      for name in actuator:
        wp.copy(ctx.actuator[name].grad, getattr(d_out, name).grad)
    if k == 0:
      residuals = {"ten_length": ctx.res_ten_length, "ten_J": ctx.res_ten_J}
      for name in first_stage_fields:
        seed = ctx.kinematics[name].grad
        seed.zero_()
        grad = getattr(d_out, name).grad
        if kinematics_grad and grad is not None and grad.size:
          wp.copy(seed, grad)
        if plastic and name in residuals:
          # Residual buffers hold minus the cotangent.
          _axpy(m, -1.0, residuals[name], seed)
    if k == 0 and sensor_grad:
      wp.copy(ctx.sensordata.grad, d_out.sensordata.grad)
    if k == 0 and d_out.history.grad is not None and d_out.history.grad.size:
      # The step inserts the first stage's sensors and the controls at t0, as the first stage's
      # Euler step does; its reverse also passes the other samples through.
      wp.copy(out.history.grad, d_out.history.grad)
    if k == 0:
      # w_0 = qvel_0; stage 0's input is the step input itself.
      if d.qvel.grad is not None:
        _axpy(m, 1.0, ctx.adj_qvel_stage[0], d.qvel.grad)
        _axpy(m, 1.0, ctx.adj_qvel0, d.qvel.grad)
      if d.qpos.grad is not None:
        _axpy(m, 1.0, ctx.adj_qpos0, d.qpos.grad)
      if na and d.act.grad is not None:
        _axpy(m, 1.0, ctx.adj_act0, d.act.grad)
      if na:
        # The first stage's Euler step advances bristle states as the final advance does.
        wp.copy(out.act.grad, ctx.bristle_bar)
      stage_backward(me, stage_in(0), out, bc)
      break
    for array in (ctx.qpos[k].grad, ctx.qvel[k].grad, ctx.act[k].grad):
      array.zero_()
    stage_backward(me, stage_in(k), out, bc)
    i, a = k - 1, _A[k - 1]
    # w_k = rkmk(qvel_k, w_{k-1})
    wp.launch(
      _stage_correction,
      dim=(d.nworld, m.njnt),
      inputs=[m.opt.timestep, m.jnt_type, m.jnt_dofadr, ctx.qvel[k], ctx.qvel_stage[i], a],
      outputs=[ctx.scratch_qvel],
      adj_inputs=[None, None, None, ctx.qvel[k].grad, ctx.adj_qvel_stage[i], 0.0],
      adj_outputs=[ctx.adj_qvel_stage[k]],
      adjoint=True,
    )
    # qpos_k = qpos_0 (+) a dt w_{k-1}
    wp.launch(
      _stage_position,
      dim=(d.nworld, m.njnt),
      inputs=[m.opt.timestep, m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d.qpos, ctx.qvel_stage[i], a],
      outputs=[ctx.scratch_qpos],
      adj_inputs=[None, None, None, None, ctx.adj_qpos0, ctx.adj_qvel_stage[i], 0.0],
      adj_outputs=[ctx.qpos[k].grad],
      adjoint=True,
    )
    # qvel_k = qvel_0 + a dt qacc_{k-1}
    _axpy(m, 1.0, ctx.qvel[k].grad, ctx.adj_qvel0)
    _axpy(m, a, ctx.qvel[k].grad, ctx.adj_qacc[i], timestep=True)
    if na:
      wp.launch(
        _stage_activation_vjp,
        dim=(d.nworld, m.nactuator),
        inputs=[m.opt.timestep, m.actuator_actadr, m.actuator_actnum, a, ctx.act[k].grad],
        outputs=[ctx.adj_act0, ctx.adj_act_dot[i]],
      )
