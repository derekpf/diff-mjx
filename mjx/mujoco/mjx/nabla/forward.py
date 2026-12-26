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
analytic adjoint for reverse mode. Everything else in Data is that of the last
substep's start state, as mjx.step leaves it: NablaEngine's acceleration and
contacts with their forces, and MJX JAX's kinematics, smooth dynamics and
sensors around them. There are no constraint rows; qfrc_constraint is the force
behind the acceleration.

qacc's derivative is that of the substep's velocity change: the integrator
advanced qvel by h qacc_int with M_int qacc_int = M qacc (M_int = M for Euler,
M + h diag(damping) with Euler's implicit damping, M - h qDeriv for
implicitfast, with the engine's clamped-actuator rule: _qderiv), so
qacc = M^-1 M_int (qvel' - qvel) / h, whose derivative NablaEngine's adjoint
gives through qvel and qvel'. Its value stays NablaEngine's.
"""

import functools
from typing import Any, Callable, NamedTuple, Optional

import jax
from jax import numpy as jp
from mujoco.mjx._src import collision_driver
from mujoco.mjx._src import constraint
from mujoco.mjx._src import derivative
from mujoco.mjx._src import forward as mjx_forward
from mujoco.mjx._src import io as mjx_io
from mujoco.mjx._src import math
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

_SOFTNESSES = ('stickslip', 'liftoff', 'limit', 'frictionloss')


class _GradOptions(NamedTuple):
  """The static gradient options of a step (nablaengine.soft_adjoint)."""

  precontact: bool
  contact_stop_grad: bool
  collision_grad_clip_wrt_med: float


def _softening(
    m: types.Model,
) -> tuple[Optional[_GradOptions], Optional[jax.Array]]:
  """m's static gradient options, and its softnesses and precontact_solimp.

  Those are one float32 array, an input of the adjoint: they may be traced, and
  a new value needs no new trace. (None, None) for the exact gradient of the
  hard step.
  """
  from nablaengine import soft_adjoint  # pylint: disable=g-import-not-at-top

  opt = m.opt
  softness = {s: getattr(opt, f'{s}_softness') for s in _SOFTNESSES}
  smoothed = any(isinstance(x, jax.Array) or x for x in softness.values())
  if smoothed and opt.refinement_iterations:
    raise NotImplementedError(
        'opt.refinement_iterations on the Nabla backend: its smoothed '
        "gradient is that at the step's hard solution."
    )
  static = _GradOptions(
      precontact=opt.precontact_solimp is not None,
      contact_stop_grad=bool(opt.contact_stop_grad),
      collision_grad_clip_wrt_med=float(opt.collision_grad_clip_wrt_med),
  )
  if not smoothed and not any(static):
    return None, None
  return static, soft_adjoint.softening(
      **softness, precontact_solimp=opt.precontact_solimp
  )


@jax.custom_batching.custom_vmap
def _unbatched(x: Any, model: Any) -> Any:
  """x; raises where a vmap at any level batches model."""
  del model
  return x


@_unbatched.def_vmap
def _unbatched_rule(axis_size: int, in_batched: Any, x: Any, model: Any):
  del axis_size
  if any(jax.tree.leaves(in_batched[1])):
    raise NotImplementedError(
        'a batched (e.g. randomized) Model on the Nabla backend: NablaEngine '
        'compiles the model put with put_model into its engine.'
    )
  return _unbatched(x, model), in_batched[0]


def _one_model(m: types.Model, x: jax.Array) -> jax.Array:
  """x, without a derivative; raises if m has a batch axis."""
  # (the softening is an input of each world)
  softening = [f'{s}_softness' for s in _SOFTNESSES] + ['precontact_solimp']
  m = m.replace(opt=m.opt.replace(**dict.fromkeys(softening)))
  traced = [x for x in jax.tree.leaves(m) if isinstance(x, jax.core.Tracer)]
  return _unbatched(*jax.lax.stop_gradient((x, traced)))


def _broadcast(axis_size: int, in_batched: Any, args: Any) -> list[jax.Array]:
  """A custom_vmap rule's args, each with the batch axis."""
  return [
      x if b else jp.broadcast_to(x, (axis_size,) + x.shape)
      for x, b in zip(args, in_batched)
  ]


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
    args = _broadcast(axis_size, in_batched, args)
    out = call(*(x.reshape((-1,) + x.shape[2:]) for x in args))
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
    out = batched(*_broadcast(axis_size, in_batched, args))
    return out, jax.tree.map(lambda _: True, out)

  return call


@functools.lru_cache(maxsize=None)
def _dynamics(
    key: str, iterations: int, substeps: int, options: Optional[_GradOptions]
):
  """NablaEngine's substeps, with the static gradient options.

  (qpos, qvel, warm, ctrl, com, soft) -> (qpos, qvel, warm, info, contacts),
  differentiable in reverse mode in qpos, qvel, ctrl, com (the applied
  wrenches) and soft (_softening's array; None without options), which only the
  derivative depends on; warm (the solver's warm start) and info (int32: Newton
  iterations of the last substep, contacts, constraint rows, flags) have no
  derivative. contacts is the last substep's contact table (_contacts). Its
  derivative, which an engine for sensors that read it has, is the hard step's.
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
          iterations=iterations, substeps=substeps, tape=tape, contacts=True,
      )
      return r[:6] if tape else r[:5]

    return _world(fn)

  def hard_backward(tape, com, g_qpos, g_qvel, g_contacts=None):
    jax_ffi.select(lib)
    return jax_ffi.backward(
        tape, jp.ones(tape.shape[:1], f32), com, g_qpos, g_qvel,
        substeps=substeps, clamp_kv=_CLAMP_KV, normal=_NORMAL,
        g_contacts=g_contacts,
    )

  def cotangents(com, r):
    """The backward r's of (qpos, qvel, ctrl, com)."""
    g_com = jp.zeros_like(com)
    if param_words:
      g_com = g_com.at[:, com.shape[1] - param_words :].set(r[4])
    return r[0], r[1], r[2], g_com

  def backward(soft_grad, tape, com, g_qpos, g_qvel, *soft):
    if options is None:
      r = hard_backward(tape, com, g_qpos, g_qvel)
      return *cotangents(com, r), None
    jax_ffi.select(lib)
    precontact, stop_grad, clip = options
    r = io.soft_adjoint(key, precontact).backward(
        tape, jp.ones(tape.shape[:1], f32), com, g_qpos, g_qvel, *soft,
        substeps=substeps, soft_grad=soft_grad,
        contact_stop_grad=stop_grad,
        collision_grad_clip_wrt_med=clip,
    )
    return *cotangents(com, r[:4] + r[5:]), r[4]

  @_world
  def contacts_bwd(tape, com, g_contacts):
    nw, info = len(tape), eng.info
    zeros = jp.zeros((nw, info['nq']), f32), jp.zeros((nw, info['nv']), f32)
    return cotangents(com, hard_backward(tape, com, *zeros, g_contacts))

  step, step_tape = forward(False), forward(True)
  step_bwd = {
      grad: _world(functools.partial(backward, grad)) for grad in (False, True)
  }

  @jax.custom_vjp
  def dynamics(qpos, qvel, warm, ctrl, com, soft):
    del soft
    return step(qpos, qvel, warm, ctrl, com)

  def dynamics_fwd(*primals):
    # (symbolic zeros: soft's own gradient has a cost, taken only if asked for)
    soft_grad = options is not None and primals[5].perturbed
    qpos, qvel, warm, ctrl, com, soft = (
        jax.custom_derivatives.custom_vjp_primal_tree_values(primals)
    )
    *out, tape = step_tape(qpos, qvel, warm, ctrl, com)
    pullback = jax.tree_util.Partial(step_bwd[soft_grad], tape, com)
    soft = () if soft is None else (soft,)
    return tuple(out), (pullback, soft)

  def dynamics_bwd(res, ct):
    pullback, soft = res
    is_zero = lambda x: isinstance(x, jax.custom_derivatives.SymbolicZero)
    # warm's and info's cotangents (ct[2], ct[3]) have nowhere to go: the
    # adjoint takes only qpos', qvel' and the contacts'.
    dq, dv = (jp.zeros(x.shape, x.dtype) if is_zero(x) else x for x in ct[:2])
    *grads, dsoft = pullback(dq, dv, *soft)
    if not is_zero(ct[4]):
      extra = contacts_bwd(*pullback.args, ct[4])
      grads = jax.tree.map(jp.add, grads, list(extra))
    dq, dv, du, dcom = grads
    return dq, dv, None, du, dcom, dsoft

  dynamics.defvjp(dynamics_fwd, dynamics_bwd, symbolic_zeros=True)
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


def _qderiv(m: types.Model, d: types.Data) -> jax.Array:
  """implicitfast's qDeriv as the NablaEngine build takes it.

  MJX's deriv_smooth_vel without the velocity terms of actuators whose force is
  clamped at its forcerange (MuJoCo 3.17's rule).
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
  moment = d._impl.actuator_moment  # pylint: disable=protected-access
  skipped = moment.T @ jax.vmap(jp.multiply)(moment, vel * clamped)
  return qderiv - skipped


def _qacc(
    m: types.Model,
    d: types.Data,
    qacc: jax.Array,
    qvel_next: jax.Array,
) -> jax.Array:
  """NablaEngine's qacc at d's state, with the derivative of its substep.

  qvel_next is the velocity the substep from d's state reached; d holds the
  forward quantities of that state up to the smooth acceleration.
  """
  h = m.opt.timestep
  qacc_int = (qvel_next - d.qvel) / h
  y = support.mul_m(m, d, qacc_int)
  if m.opt.integrator == types.IntegratorType.EULER:
    if not m.opt.disableflags & types.DisableBit.EULERDAMP:
      y += h * m.dof_damping * qacc_int
  elif m.opt.integrator == types.IntegratorType.IMPLICITFAST:
    qderiv = _qderiv(m, d)
    if qderiv is not None:
      y -= h * qderiv @ qacc_int
  else:
    raise NotImplementedError(f'integrator {m.opt.integrator} on Nabla.')
  # M qacc = y implicitly at NablaEngine's qacc: one solve in the backward, none
  # in the forward.
  factor = jax.lax.stop_gradient(d)
  return jax.lax.custom_root(
      lambda x: support.mul_m(m, d, x) - y,
      jax.lax.stop_gradient(qacc),
      lambda _, x: x,
      lambda _, r: smooth.solve_m(m, factor, r),
  )


def _contacts(
    eng: io.Engine, d: types.Data, table: jax.Array
) -> tuple[types.Contact, jax.Array]:
  """d's contact slots and their forces, from the engine's contact table."""
  from nablaengine import jax_ffi  # pylint: disable=g-import-not-at-top

  jax_ffi.select(eng.info['key'])  # the table's layout
  table = jax_ffi.contact_table(table.astype(d.qpos.dtype)[None])
  pad = d._impl.ncon - table['pair'].shape[1]  # pylint: disable=protected-access
  if pad < 0 or not isinstance(d._impl, types.DataNabla):  # pylint: disable=protected-access
    raise ValueError(
        "Data without room for the engine's contacts: make it with "
        "impl='nabla' from the same model."
    )
  table = jax.tree.map(
      lambda x: jp.pad(x[0], [(0, pad)] + [(0, 0)] * (x.ndim - 2)), table
  )
  valid, dtype = table['valid'], d.qpos.dtype
  row = jp.where(valid, table['pair'], 0)
  contact = jax.tree.map(
      lambda x: jp.asarray(x, dtype if x.dtype.kind == 'f' else None)[row],
      eng.contacts,
  )
  geom = jp.where(valid[:, None], contact.geom, -1)
  # (the table's distances are from the margin)
  dist = jp.where(valid, table['dist'] + contact.includemargin, 1.0)
  axes = [table[k] for k in ('normal', 'tangent1', 'tangent2')]
  forces = [table[k] for k in ('force_normal', 'force_t1', 'force_t2')]
  contact = contact.replace(
      dist=dist, pos=table['pos'], frame=jp.stack(axes, axis=1),
      geom=geom, geom1=geom[:, 0], geom2=geom[:, 1],
  )
  return contact, jp.stack(forces, axis=1)


def _mjx_constraint(m: types.Model, d: types.Data) -> types.Data:
  """d with MJX's own contacts and constraint rows, their forces at d.qacc."""
  # pylint: disable=protected-access
  impl = mjx_io._make_data_jax(m)._impl  # (for their sizes)
  sizes = ('contact', 'ncon', 'ne', 'nf', 'nl', 'nefc')
  own = lambda name: name in sizes or name.startswith('efc_')
  names = [f.name for f in types.DataJAX.fields()]
  fields = {n: getattr(impl if own(n) else d._impl, n) for n in names}
  d = d.replace(_impl=types.DataJAX(**fields))
  d = constraint.make_constraint(m, collision_driver.collision(m, d))
  if not d._impl.efc_J.size:
    return d
  force = solver.Context.create(m, d, grad=False).efc_force
  return d.tree_replace({'_impl.efc_force': force})


def _equality_force(m: types.Model, d: types.Data) -> jax.Array:
  """The forces of the equality constraints' rows at d.qacc."""
  bits = types.DisableBit
  others = bits.CONTACT | bits.FRICTIONLOSS | bits.LIMIT
  opt = m.opt.replace(disableflags=m.opt.disableflags | others)
  return _mjx_constraint(m.replace(opt=opt), d)._impl.efc_force  # pylint: disable=protected-access


def _is_type(m: types.Model, *names: str) -> np.ndarray:
  """Which of m's sensors are of the types."""
  return np.isin(m.sensor_type, [getattr(types.SensorType, n) for n in names])


def _softened_contact_sensors(m: types.Model, d: types.Data) -> jax.Array:
  """d.sensordata with opt.sensor_softness on its touch and contact sensors.

  They also see contacts that are still apart, which the engine does not list:
  MJX's own.
  """
  softened = np.repeat(_is_type(m, 'TOUCH', 'CONTACT'), m.sensor_dim)
  data = sensor.sensor_acc(m, _mjx_constraint(m, d)).sensordata
  return jp.where(softened, data, d.sensordata)


def _complete(
    m: types.Model,
    d: types.Data,
    qacc: jax.Array,
    qvel_next: jax.Array,
    table: jax.Array,
) -> types.Data:
  """d with the forward quantities of its state, NablaEngine's solve for MJX's.

  qacc, qvel_next and table are the acceleration, the next velocity and the
  contact table of the substep NablaEngine took from d's state.
  """
  # MJX's fwd_position without its collisions and constraint rows.
  d = smooth.kinematics(m, d)
  d = smooth.com_pos(m, d)
  d = smooth.camlight(m, d)
  d = smooth.tendon(m, d)
  d = smooth.crb(m, d)
  d = smooth.tendon_armature(m, d)
  d = smooth.factor_m(m, d)
  d = smooth.transmission(m, d)
  d = sensor.sensor_pos(m, d)
  d = mjx_forward.fwd_velocity(m, d)
  d = sensor.sensor_vel(m, d)
  d = mjx_forward.fwd_actuation(m, d)
  d = mjx_forward.fwd_acceleration(m, d)
  d = d.replace(qacc=_qacc(m, d, qacc, qvel_next))
  d = d.replace(qfrc_constraint=support.mul_m(m, d, d.qacc) - d.qfrc_smooth)

  eng = io.engine(m)
  if not eng.info['contact_grad']:
    table = jax.lax.stop_gradient(table)
  contact, force = _contacts(eng, d, table)
  # Force sensors read the forces of these equality constraints too.
  equalities = np.isin(m.eq_type, [types.EqType.CONNECT, types.EqType.WELD])
  rows = {}
  if equalities.any() and _is_type(m, 'FORCE', 'TORQUE').any():
    rows['_impl.efc_force'] = _equality_force(m, d)
  dx = sensor.sensor_acc(m, d.tree_replace({
      '_impl.contact': contact, '_impl.contact_force': force, **rows
  }))
  if m.opt.sensor_softness > 0 and _is_type(m, 'TOUCH', 'CONTACT').any():
    dx = dx.replace(sensordata=_softened_contact_sensors(m, dx))
  # Only the sensors have a derivative in the contacts.
  contact, force = jax.lax.stop_gradient((contact, force))
  return dx.tree_replace({
      '_impl.contact': contact,
      '_impl.contact_force': force,
      '_impl.efc_force': d._impl.efc_force,  # pylint: disable=protected-access
  })


def _unit_quats(m: types.Model, qpos: jax.Array) -> jax.Array:
  """qpos with unit quaternions, as NablaEngine's gradient takes them."""
  for kind, adr in zip(m.jnt_type, m.jnt_qposadr):
    if kind in (types.JointType.FREE, types.JointType.BALL):
      i = adr + 3 * (kind == types.JointType.FREE)
      qpos = qpos.at[i : i + 4].set(math.normalize(qpos[i : i + 4]))
  return qpos


def _inputs(m: types.Model, d: types.Data):
  eng = io.engine(m)
  f32 = jp.float32
  com = _com(eng, d)
  warm = _one_model(m, d.qacc_warmstart)
  qpos = _unit_quats(m, d.qpos)
  state = tuple(x.astype(f32) for x in (qpos, d.qvel, warm))
  options, soft = _softening(m)
  dynamics = functools.partial(
      _dynamics, eng.key, int(m.opt.iterations), options=options
  )
  return dynamics, state, (d.ctrl.astype(f32), com, soft)


def _cast(x: jax.Array, like: jax.Array) -> jax.Array:
  return x.astype(like.dtype)


def forward(m: types.Model, d: types.Data) -> types.Data:
  """Forward dynamics: MJX's forward with NablaEngine's acceleration.

  NablaEngine runs one substep from d's state for the acceleration its solve
  finds there; the state is left as it is.
  """
  dynamics, state, inputs = _inputs(m, d)
  _, qvel, qacc, info, table = dynamics(1)(*state, *inputs)
  d = _complete(m, d, _cast(qacc, d.qacc), _cast(qvel, d.qvel), table)
  return d.tree_replace({'_impl.solver_niter': info[0]})


def step(m: types.Model, d: types.Data, nstep: int = 1) -> types.Data:
  """Advances the simulation nstep substeps with NablaEngine's dynamics.

  The same as nstep calls of mjx.step with d.ctrl, in NablaEngine calls for the
  first nstep - 1 substeps (of at most 32 each) and one for the last: Data then
  holds the forward of the last substep's start state (see forward) and the
  state after it.
  Differentiable in reverse mode in qpos, qvel, ctrl and xfrc_applied, also
  under vmap and scan (qacc's derivative: see the module docstring); the
  dynamics have no derivative in the mocap poses. The gradient options are
  opt.*_softness, precontact_solimp, contact_stop_grad and
  collision_grad_clip_wrt_med: they change only the gradient, which linearizes the
  softened rows at the hard step's qacc (nablaengine.soft_adjoint). The clip's
  median is over the batch. Of the contacts in Data only what sensors read of
  them has a derivative, the hard step's.

  The softnesses and precontact_solimp may be traced arrays, set per call with
  m.opt.replace, also batched by vmap. A new value needs no new trace. The step
  is differentiable in them: the derivative of the softened step at the hard
  qacc, in which, as in MJX, the length scales of the smoothing bands are
  constants. Rows whose band is 0 are hard and give the softness no derivative;
  a negative softness counts as 0.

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
  dynamics, (qpos, qvel, warm), inputs = _inputs(m, d)
  for n in range(nstep - 1, 0, -_MAX_SUBSTEPS):
    substeps = dynamics(min(n, _MAX_SUBSTEPS))
    qpos, qvel, warm, *_ = substeps(qpos, qvel, warm, *inputs)
  qpos1, qvel1, warm1, info, table = dynamics(1)(qpos, qvel, warm, *inputs)
  start = d.replace(qpos=_cast(qpos, d.qpos), qvel=_cast(qvel, d.qvel))
  d_out = _complete(
      m, start, _cast(warm1, d.qacc), _cast(qvel1, d.qvel), table
  )
  d_out = d_out.tree_replace({'_impl.solver_niter': info[0]})
  return d_out.replace(
      qpos=_cast(qpos1, d.qpos),
      qvel=_cast(qvel1, d.qvel),
      qacc_warmstart=_cast(warm1, d.qacc_warmstart),
      time=d.time + nstep * m.opt.timestep,
  )
