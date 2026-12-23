# Copyright 2026 DeepMind Technologies Limited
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
"""MJX forward and step with NablaEngine's dynamics.

NablaEngine advances (qpos, qvel, qacc_warmstart) by whole substeps, with an
analytic adjoint for reverse mode. Everything else in Data is MJX JAX's: after
the substeps, Data holds what mjx.step leaves, the forward quantities of the
last substep's start state (positions, velocities, contacts, constraint rows,
sensors, ...) and the state it advanced to. The constraint solve of that
forward is NablaEngine's: its qacc, with MJX's constraint forces at that qacc.

qacc's derivative is that of the substep's velocity change: the integrator
advanced qvel by h qacc_int with M_int qacc_int = M qacc (M_int = M for Euler,
M + h diag(damping) with Euler's implicit damping, M - h qDeriv for
implicitfast, with the engine's clamped-actuator rule: _qderiv), so
qacc = M^-1 M_int (qvel' - qvel) / h, whose derivative NablaEngine's adjoint
gives through qvel and qvel'. Its value stays NablaEngine's.
"""

import functools
from typing import Any, Callable

import jax
from jax import numpy as jp
from mujoco.mjx._src import derivative
from mujoco.mjx._src import forward as mjx_forward
from mujoco.mjx._src import sensor
from mujoco.mjx._src import smooth
from mujoco.mjx._src import solver
from mujoco.mjx._src import support
from mujoco.mjx._src import types
from mujoco.mjx.nabla import io
import numpy as np

# NablaEngine's adjoint variant: clamp_kv=1 differentiates an actuator force
# clamped to its forcerange exactly (as MJX JAX's clip), normal=3 freezes the
# normal of nearly coincident sphere/capsule contacts (finite gradients).
_CLAMP_KV, _NORMAL = 1, 3
# Substeps per NablaEngine call: its split forward counts each substep's
# contacts in buckets for at most 32 substeps (SPLIT_MAXSUB).
_MAX_SUBSTEPS = 32


def _check_options(m: types.Model):
  """Raises for gradient options that NablaEngine's adjoint does not apply."""
  for name in solver._SOFTNESS_FIELDS:  # pylint: disable=protected-access
    if getattr(m.opt, name):
      raise NotImplementedError(
          f"opt.{name} on the Nabla backend: the step's gradient is "
          "NablaEngine's adjoint, which has no constraint cost smoothing."
      )
  if m.opt.precontact_solimp is not None:
    raise NotImplementedError('opt.precontact_solimp on the Nabla backend.')


def _batched(tree: Any) -> bool:
  return any(
      isinstance(x, jax.core.Tracer) and type(x).__name__ == 'BatchTracer'
      for x in jax.tree.leaves(tree)
  )


def _check_model(m: types.Model):
  if _batched(m):
    raise NotImplementedError(
        'a batched (e.g. randomized) Model on the Nabla backend: NablaEngine '
        'compiles the model put with put_model into its engine.'
    )


def _worlds(fn: Callable[..., Any]) -> Callable[..., Any]:
  """fn on arrays with a leading world axis, under any number of vmaps.

  An outer vmap's axis is folded into the worlds, so fn always sees one
  (worlds, ...) array per argument.
  """

  @jax.custom_batching.custom_vmap
  def call(*args):
    return fn(*args)

  @call.def_vmap
  def rule(axis_size, in_batched, *args):
    args = [
        x if b else jp.broadcast_to(x, (axis_size,) + x.shape)
        for x, b in zip(args, in_batched)
    ]
    flat = [x.reshape((-1,) + x.shape[2:]) for x in args]
    out = call(*flat)
    out = jax.tree.map(lambda y: y.reshape((axis_size, -1) + y.shape[1:]), out)
    return out, jax.tree.map(lambda _: True, out)

  return call


def _world(fn: Callable[..., Any]) -> Callable[..., Any]:
  """fn, which takes a leading world axis, on one world or vmapped worlds."""
  batched = _worlds(fn)

  @jax.custom_batching.custom_vmap
  def call(*args):
    out = batched(*(x[None] for x in args))
    return jax.tree.map(lambda y: y[0], out)

  @call.def_vmap
  def rule(axis_size, in_batched, *args):
    args = [
        x if b else jp.broadcast_to(x, (axis_size,) + x.shape)
        for x, b in zip(args, in_batched)
    ]
    out = batched(*args)
    return out, jax.tree.map(lambda _: True, out)

  return call


@functools.lru_cache(maxsize=None)
def _dynamics(key: str, iterations: int, substeps: int):
  """NablaEngine's substeps.

  (qpos, qvel, warm, ctrl, com) -> (qpos, qvel, warm, info), differentiable in
  reverse mode in qpos, qvel, ctrl and com (the applied wrenches); warm (the
  solver's warm start) and info (int32: Newton iterations of the last substep,
  contacts, constraint rows, flags) have no derivative.
  """
  from nablaengine import jax_ffi  # pylint: disable=g-import-not-at-top

  eng = io._ENGINES[key]  # pylint: disable=protected-access
  param_words = int(eng.info.get('param_words', 0))
  f32 = jp.float32
  # The calls bind to the current library when traced: the engine's first.
  lib = eng.info['key']

  def forward(tape):
    def fn(qpos, qvel, warm, ctrl, com):
      jax_ffi.select(lib)
      friction = jp.ones(qpos.shape[:1], f32)
      r = jax_ffi.forward(
          qpos, qvel, warm, ctrl, friction, com,
          iterations=iterations, substeps=substeps, tape=tape,
      )
      return tuple(r[:4]) + ((r[4],) if tape else ())

    return _world(fn)

  def backward(tape, com, g_qpos, g_qvel):
    jax_ffi.select(lib)
    friction = jp.ones(tape.shape[:1], f32)
    r = jax_ffi.backward(
        tape, friction, com, g_qpos, g_qvel,
        substeps=substeps, clamp_kv=_CLAMP_KV, normal=_NORMAL,
    )
    g_com = jp.zeros_like(com)
    if param_words:
      g_com = g_com.at[:, com.shape[1] - param_words :].set(r[4])
    return r[0], r[1], r[2], g_com

  step, step_tape, step_bwd = forward(False), forward(True), _world(backward)

  @jax.custom_vjp
  def dynamics(qpos, qvel, warm, ctrl, com):
    return step(qpos, qvel, warm, ctrl, com)

  def dynamics_fwd(qpos, qvel, warm, ctrl, com):
    qpos1, qvel1, warm1, info, tape = step_tape(qpos, qvel, warm, ctrl, com)
    return (qpos1, qvel1, warm1, info), (tape, com, warm)

  def dynamics_bwd(res, ct):
    tape, com, warm = res
    # warm's and info's cotangents (ct[2], ct[3]) have nowhere to go: the
    # adjoint takes only qpos' and qvel''s.
    dq, dv, du, dcom = step_bwd(tape, com, ct[0], ct[1])
    return dq, dv, jp.zeros_like(warm), du, dcom

  dynamics.defvjp(dynamics_fwd, dynamics_bwd)
  return dynamics


def _com(eng: io.Engine, d: types.Data) -> jax.Array:
  """The engine's com input of one world: its applied wrenches and mocap poses.

  Each wrench slot takes the sum of its bodies' forces and torques; the force
  acts at the COM of the slot's body with the largest force (its own body when
  none has one). Exact unless two bodies fused into one engine body both carry
  a force.
  """
  com = jp.asarray(eng.com0)
  if eng.slot_bodies:
    xfrc_applied = d.xfrc_applied.astype(com.dtype)
    words = []
    for bodies in eng.slot_bodies:
      wrench = xfrc_applied[bodies].sum(axis=0)
      point = jp.asarray(eng.xfrc_point[bodies[0]])
      if bodies.size > 1:
        force = jp.linalg.norm(xfrc_applied[bodies, :3], axis=1)
        point = jp.asarray(eng.xfrc_point[bodies])[jp.argmax(force)]
      words.append(jp.concatenate([wrench, point]))
    words = jp.concatenate(words)
    com = com.at[eng.xfrc_offset : eng.xfrc_offset + words.size].set(words)
  if eng.mocap:
    ids = np.array(eng.mocap)
    pose = jp.concatenate([d.mocap_pos[ids], d.mocap_quat[ids]], axis=1)
    pose = pose.astype(com.dtype).ravel()
    com = com.at[eng.mocap_offset : eng.mocap_offset + pose.size].set(pose)
  return com


def _qderiv(m: types.Model, d: types.Data, joint_clamp: bool) -> jax.Array:
  """implicitfast's qDeriv as the NablaEngine build takes it.

  MJX's deriv_smooth_vel without the velocity terms of actuators whose force is
  clamped at its forcerange (MuJoCo 3.17's rule) and, with joint_clamp (the
  build's DK_CLAMP_IMPLICIT 1, MuJoCo 4's mjd_actuatorDerivSkip), of those
  whose joint's total actuator force is clamped at its actfrcrange.
  """
  qderiv = derivative.deriv_smooth_vel(m, d)
  if m.nu == 0 or m.opt.disableflags & types.DisableBit.ACTUATION:
    return qderiv
  affine_bias = m.actuator_biastype == types.BiasType.AFFINE
  affine_gain = m.actuator_gaintype == types.GainType.AFFINE
  ctrl = d.ctrl.at[m.actuator_dyntype != types.DynType.NONE].set(d.act)
  vel = (
      m.actuator_biasprm[:, 2] * affine_bias
      + m.actuator_gainprm[:, 2] * affine_gain * ctrl
  )
  lo, hi = m.actuator_forcerange[:, 0], m.actuator_forcerange[:, 1]
  force = d.actuator_force
  clamped = m.actuator_forcelimited & ((force <= lo) | (force >= hi))
  jnt = np.clip(m.actuator_trnid[:, 0], 0, max(m.njnt - 1, 0))
  on_jnt = np.isin(
      m.actuator_trntype, (types.TrnType.JOINT, types.TrnType.JOINTINPARENT)
  )
  if joint_clamp and m.njnt and np.any(on_jnt & m.jnt_actfrclimited[jnt]):
    jnt_force = d.qfrc_actuator[m.jnt_dofadr[jnt]]
    jlo, jhi = m.jnt_actfrcrange[jnt, 0], m.jnt_actfrcrange[jnt, 1]
    clamped |= (on_jnt & m.jnt_actfrclimited[jnt]) & (
        (jnt_force <= jlo) | (jnt_force >= jhi)
    )
  moment = d._impl.actuator_moment  # pylint: disable=protected-access
  skipped = moment.T @ jax.vmap(jp.multiply)(moment, vel * clamped)
  return qderiv - skipped


def _qacc(
    m: types.Model,
    d: types.Data,
    qacc: jax.Array,
    qvel_next: jax.Array,
    joint_clamp: bool,
) -> jax.Array:
  """NablaEngine's qacc at d's state, with the derivative of its substep.

  qvel_next is the velocity the substep from d's state reached; d holds the
  forward quantities of that state up to the smooth acceleration; joint_clamp:
  _qderiv's.
  """
  h = m.opt.timestep
  qacc_int = (qvel_next - d.qvel) / h
  y = support.mul_m(m, d, qacc_int)
  if m.opt.integrator == types.IntegratorType.EULER:
    if not m.opt.disableflags & types.DisableBit.EULERDAMP:
      y += h * m.dof_damping * qacc_int
  elif m.opt.integrator == types.IntegratorType.IMPLICITFAST:
    qderiv = _qderiv(m, d, joint_clamp)
    if qderiv is not None:
      y -= h * qderiv @ qacc_int
  else:
    raise NotImplementedError(f'integrator {m.opt.integrator} on Nabla.')
  qacc_d = smooth.solve_m(m, d, y)
  qacc = jax.lax.stop_gradient(qacc)
  return qacc + (qacc_d - jax.lax.stop_gradient(qacc_d))


def _complete(
    eng: io.Engine,
    m: types.Model,
    d: types.Data,
    qacc: jax.Array,
    qvel_next: jax.Array,
) -> types.Data:
  """MJX's forward at d's state, with NablaEngine's qacc for its solve's.

  qvel_next is the velocity of the substep NablaEngine took from d's state,
  for qacc's derivative (_qacc). The constraint forces are MJX's at that
  qacc: those of its own contacts and constraint rows.
  """
  d = mjx_forward.fwd_position(m, d)
  d = sensor.sensor_pos(m, d)
  d = mjx_forward.fwd_velocity(m, d)
  d = sensor.sensor_vel(m, d)
  d = mjx_forward.fwd_actuation(m, d)
  d = mjx_forward.fwd_acceleration(m, d)
  joint_clamp = (eng.info.get('clamp_implicit') or [0])[0] == 1
  d = d.replace(qacc=_qacc(m, d, qacc, qvel_next, joint_clamp))
  if d._impl.efc_J.size:  # pylint: disable=protected-access
    ctx = solver.Context.create(m, d, grad=False)
    d = solver._finish_solve(d, ctx)  # pylint: disable=protected-access
  return sensor.sensor_acc(m, d)


def _inputs(m: types.Model, d: types.Data):
  eng = io.engine(m)
  _check_options(m)
  _check_model(m)
  f32 = jp.float32
  com = _com(eng, d)
  state = tuple(x.astype(f32) for x in (d.qpos, d.qvel, d.qacc_warmstart))
  return eng, state, d.ctrl.astype(f32), com


def _cast(x: jax.Array, like: jax.Array) -> jax.Array:
  return x.astype(like.dtype)


def forward(m: types.Model, d: types.Data) -> types.Data:
  """Forward dynamics: MJX's forward with NablaEngine's acceleration.

  NablaEngine runs one substep from d's state for the acceleration its solve
  finds there; the state is left as it is.
  """
  eng, state, ctrl, com = _inputs(m, d)
  dyn = _dynamics(eng.key, int(m.opt.iterations), 1)
  _, qvel, qacc, info = dyn(*state, ctrl, com)
  qacc, qvel = _cast(qacc, d.qacc), _cast(qvel, d.qvel)
  d = _complete(eng, io.as_jax(m), io.as_jax(d), qacc, qvel)
  d = d.tree_replace({'_impl.solver_niter': info[0]})
  return io.as_nabla(d)


def step(m: types.Model, d: types.Data, nstep: int = 1) -> types.Data:
  """Advances the simulation nstep substeps with NablaEngine's dynamics.

  The same as nstep calls of mjx.step with d.ctrl, in NablaEngine calls for the
  first nstep - 1 substeps (of at most 32 each) and one for the last: Data then
  holds the forward of the last substep's start state (MJX JAX's, with
  NablaEngine's acceleration; see forward) and the state after it.
  Differentiable in reverse mode in qpos, qvel, ctrl and xfrc_applied, also
  under vmap and scan (qacc's derivative: see the module docstring); the
  dynamics have no derivative in the mocap poses.

  NablaEngine simulates the model put_model compiled into its engine: Model
  physics fields changed afterwards, qfrc_applied and eq_active do not reach
  the dynamics (MJX's stages see them).

  Args:
    m: a Model of impl NABLA
    d: its Data
    nstep: substeps to advance

  Returns:
    the Data after nstep substeps
  """
  if nstep < 1:
    raise ValueError(f'nstep must be positive, got {nstep}.')
  eng, (qpos, qvel, warm), ctrl, com = _inputs(m, d)
  iterations = int(m.opt.iterations)
  for n in range(nstep - 1, 0, -_MAX_SUBSTEPS):
    dyn = _dynamics(eng.key, iterations, min(n, _MAX_SUBSTEPS))
    qpos, qvel, warm, _ = dyn(qpos, qvel, warm, ctrl, com)
  qpos1, qvel1, warm1, info = _dynamics(eng.key, iterations, 1)(
      qpos, qvel, warm, ctrl, com
  )
  start = io.as_jax(d).replace(
      qpos=_cast(qpos, d.qpos), qvel=_cast(qvel, d.qvel)
  )
  d_out = _complete(
      eng, io.as_jax(m), start, _cast(warm1, d.qacc), _cast(qvel1, d.qvel)
  )
  d_out = d_out.tree_replace({'_impl.solver_niter': info[0]})
  d_out = d_out.replace(
      qpos=_cast(qpos1, d.qpos),
      qvel=_cast(qvel1, d.qvel),
      qacc_warmstart=_cast(warm1, d.qacc_warmstart),
      time=d.time + nstep * m.opt.timestep,
  )
  return io.as_nabla(d_out)
