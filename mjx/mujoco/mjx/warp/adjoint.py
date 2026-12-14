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
"""Reverse mode of the MJX Warp step through MuJoCo Warp's analytic adjoint.

`step` is the Warp step with a custom VJP. Its backward is a second Warp FFI
call that receives the step's input Data, its output Data and the output
cotangents as views of the JAX buffers, and runs
`mujoco_warp._src.adjoint._step_backward`, which differentiates the step by the
implicit function theorem at its converged constraint solve.

The backward needs a BackwardContext, which is built from the model's
`mujoco.MjModel` when the backward is traced: put_model registers the MjModel
under `m.opt._impl.adjoint_key`. Structural metadata of the backward (enabled
features, sensor and transmission flags) comes from that MjModel, so a model
whose fields are later randomized keeps the registered model's structure:
randomization must not turn zero gravity compensation, tendon armature or
similar terms on or off.

Cotangents reach the step's state (qpos, qvel, act, history, plastic), its
user inputs (ctrl, qfrc_applied, xfrc_applied, mocap_pos, mocap_quat), and
through them earlier steps. Differentiated outputs are the state, qacc,
act_dot, the user input copies, sensordata, actuator_force and the kinematic
outputs xpos, xquat, site_xpos, site_xquat (and through sync_warp_xmat xmat and
site_xmat), ten_length, ten_J, flexvert_xpos and flexnode_xpos. A nonzero
cotangent on any other floating-point output but time, such as geom_xpos,
subtree_com or contact.dist, would be dropped: it makes the cotangents of all
the step's inputs NaN instead, so such a loss must stop its gradient. Model
parameters receive no cotangents.

The step differentiates under one vmap over worlds, as MJX environments batch
it, or unbatched; nested vmaps of a differentiated step are not supported.
Model fields only the backward reads (for example for sensors) come from the
registered model rather than the step's Model argument.
"""

import ast
import copy
import dataclasses
import functools
import inspect
import itertools
import threading
import types as pytypes
from typing import Any, Callable

import jax
from jax import numpy as jp
import mujoco
from mujoco.mjx._src import types
from mujoco.mjx.warp import ffi
from mujoco.mjx.warp import forward as mjxw_forward
from mujoco.mjx.warp import types as mjxw_types
import mujoco.mjx.third_party.mujoco_warp as mjwarp
from mujoco.mjx.third_party.mujoco_warp._src import adjoint as mjwarp_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import forward as mjwarp_forward
import numpy as np
import warp as wp

# The step's differentiable inputs, and the outputs whose cotangents it maps
# to them, as mujoco_warp Data field names.
_IN_FIELDS = (
    mjwarp_adjoint._STEP_IN_FIELDS  # pylint: disable=protected-access
    + mjwarp_adjoint._STEP_USER_FIELDS  # pylint: disable=protected-access
    + mjwarp_adjoint._STEP_OPTIONAL_USER_FIELDS  # pylint: disable=protected-access
)
_OUT_FIELDS = tuple(
    dict.fromkeys(
        mjwarp_adjoint._STEP_OUT_FIELDS  # pylint: disable=protected-access
        + mjwarp_adjoint._STEP_USER_FIELDS  # pylint: disable=protected-access
        + mjwarp_adjoint._STEP_OPTIONAL_USER_FIELDS  # pylint: disable=protected-access
        + mjwarp_adjoint._KINEMATICS_OUT_FIELDS  # pylint: disable=protected-access
        + mjwarp_adjoint._STEP_OPTIONAL_OUT_FIELDS  # pylint: disable=protected-access
    )
)

_MODELS: dict[int, mujoco.MjModel] = {}
_MODELS_LOCK = threading.Lock()
_KEYS = itertools.count()


def register_model(mjm: mujoco.MjModel) -> int:
  """Registers a copy of mjm for the step's reverse; returns its adjoint_key."""
  with _MODELS_LOCK:
    key = next(_KEYS)
    _MODELS[key] = copy.copy(mjm)
  return key


@dataclasses.dataclass(frozen=True)
class _Param:
  """A parameter of the generated step shim.

  Attributes:
    name: the shim parameter name
    annotation: its Warp type annotation
    target: 'm' or 'd', the mujoco_warp object the shim assigns it to
    path: the attribute path under target, e.g. ('contact', 'dist')
    expr: the generated expression of its value in terms of MJX (m, d)
  """

  name: str
  annotation: Any
  target: str
  path: tuple[str, ...]
  expr: str


@functools.cache
def _step_params() -> tuple[_Param, ...]:
  """Parses the generated step shim and its call into parameter descriptions."""
  shim = mjxw_forward._step_shim.__wrapped__  # pylint: disable=protected-access
  signature = inspect.signature(shim)

  # The shim body assigns each parameter: `_m.x = x`, `_m.opt.x = opt__x`,
  # `_d.contact.x = contact__x`, ...
  targets = {}
  for node in ast.walk(ast.parse(inspect.getsource(shim).lstrip())):
    if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Name)):
      continue
    attrs, target = [], node.targets[0]
    while isinstance(target, ast.Attribute):
      attrs.insert(0, target.attr)
      target = target.value
    if isinstance(target, ast.Name) and target.id in ('_m', '_d'):
      if not node.value.id.startswith('_'):
        targets[node.value.id] = (target.id[1], tuple(attrs))

  # The call in _step_jax_impl passes the parameters' values in order.
  impl = ast.parse(inspect.getsource(mjxw_forward._step_jax_impl))  # pylint: disable=protected-access
  call = next(
      n
      for n in ast.walk(impl)
      if isinstance(n, ast.Call)
      and isinstance(n.func, ast.Name)
      and n.func.id == 'jf'
  )
  exprs = [ast.unparse(a) for a in call.args]
  names = list(signature.parameters)[: len(exprs)]

  params = []
  for name, expr in zip(names, exprs):
    target, path = targets[name]
    annotation = signature.parameters[name].annotation
    params.append(_Param(name, annotation, target, path, expr))
  return tuple(params)


def _attr(obj: Any, path: str) -> Any:
  return functools.reduce(getattr, path.split('.'), obj)


@functools.cache
def _field_paths() -> dict[str, str]:
  """Returns the MJX Data attribute path of each mujoco_warp Data field."""
  paths = {}
  for p in _step_params():
    if p.target == 'd' and len(p.path) == 1 and p.expr.startswith('d.'):
      paths[p.path[0]] = p.expr[2:]
  return paths


@functools.cache
def _data_paths() -> dict[str, str]:
  """Returns the MJX Data attribute path of each mujoco_warp Data field path."""
  paths = {}
  for p in _step_params():
    if p.target == 'd' and p.expr.startswith('d.'):
      paths['.'.join(p.path)] = p.expr[2:]
  return paths


class _OptionView:
  """MJX options with their Warp-specific fields, as mujoco_warp's Option."""

  def __init__(self, opt: types.Option):
    self._opt = opt

  def __getattr__(self, name: str) -> Any:
    try:
      return getattr(self._opt, name)
    except AttributeError:
      return getattr(self._opt._impl, name)  # pylint: disable=protected-access


def _input_paths(m: types.Model, d: types.Data) -> tuple[str, ...]:
  """Returns the MJX paths of the input Data fields the step reads."""
  contact = _new(mjwarp.Contact)
  fields = mjwarp_forward.copy_state_fields(
      pytypes.SimpleNamespace(opt=_OptionView(m.opt)),
      pytypes.SimpleNamespace(njmax=d._impl.njmax, contact=contact),  # pylint: disable=protected-access
  )
  paths = _data_paths()
  return tuple(paths[f] for f in fields if f in paths)


def _value(p: _Param, m: types.Model, d: types.Data) -> Any:
  return eval(p.expr, vars(mjxw_forward), {'m': m, 'd': d})  # pylint: disable=eval-used


def _new(cls):
  return cls(**{f.name: None for f in dataclasses.fields(cls) if f.init})


def _assign(root: Any, path: tuple[str, ...], value: Any):
  obj = root
  for attr in path[:-1]:
    obj = getattr(obj, attr)
  setattr(obj, path[-1], value)


_CONTEXTS: dict[tuple[Any, ...], Any] = {}
_CALLABLES: dict[tuple[Any, ...], Callable[..., Any]] = {}
_LOCK = threading.Lock()


def _context(key: int, nworld: int, sizes: tuple[tuple[str, int], ...]):
  """Returns a registered model's mujoco_warp Model, Data and BackwardContext."""
  cache_key = (key, nworld, sizes, str(wp.get_device()))
  with _LOCK:
    bc = _CONTEXTS.get(cache_key)
    if bc is None:
      if key not in _MODELS:
        raise ValueError(
            'step differentiation needs a model made by mjx.put_model with'
            ' impl="warp"'
        )
      mjm = _MODELS[key]
      mw = mjwarp.put_model(mjm)
      dw = mjwarp.make_data(mjm, nworld=nworld, **dict(sizes))
      bc = (mw, dw, mjwarp.create_backward_context(mw, dw))
      _CONTEXTS[cache_key] = bc
  return bc


def _backward_callable(
    key: int,
    nworld: int,
    sizes: tuple[tuple[str, int], ...],
    graph_mode: Any,
    out_fields: tuple[str, ...],
    in_fields: tuple[str, ...],
):
  """Returns the FFI callable of the step backward for a model and sizes."""
  cache_key = (key, nworld, sizes, graph_mode, out_fields, in_fields)
  with _LOCK:
    fn = _CALLABLES.get(cache_key)
  if fn is not None:
    return fn
  mw, dw, bc = _context(key, nworld, sizes)
  params = _step_params()
  data = [p for p in params if p.target == 'd']
  by_field = {p.path[0]: p for p in data if len(p.path) == 1}
  kind = inspect.Parameter.POSITIONAL_OR_KEYWORD
  sig = [inspect.Parameter(p.name, kind, annotation=p.annotation) for p in params]
  sig += [
      inspect.Parameter('out__' + p.name, kind, annotation=p.annotation)
      for p in data
  ]
  sig += [
      inspect.Parameter('bar__' + f, kind, annotation=by_field[f].annotation)
      for f in out_fields
  ]
  sig += [
      inspect.Parameter('adj__' + f, kind, annotation=by_field[f].annotation)
      for f in in_fields
  ]
  names = [s.name for s in sig]

  def backward(*args):
    values = dict(zip(names, args))
    # The backward also reads Model fields the step does not, which the step
    # shim does not pass: those come from the registered model.
    m = copy.copy(mw)
    m.opt = copy.copy(mw.opt)
    # The step shim passes the Data fields the in-place step reads or writes.
    # Others, such as userdata, which out-of-place steps of the RK4 reverse
    # copy, come from the context's Data.
    d, d_out = copy.copy(dw), copy.copy(dw)
    for obj in (d, d_out):
      obj.contact = copy.copy(dw.contact)
      obj.efc = copy.copy(dw.efc)
    for p in params:
      if p.target == 'm':
        _assign(m, p.path, values[p.name])
      else:
        _assign(d, p.path, values[p.name])
        _assign(d_out, p.path, values['out__' + p.name])
    for f in out_fields:
      getattr(d_out, f).grad = values['bar__' + f]
    for f in in_fields:
      grad = values['adj__' + f]
      grad.zero_()
      getattr(d, f).grad = grad
    mjwarp_adjoint._step_backward(m, d, d_out, bc)  # pylint: disable=protected-access

  backward.__signature__ = inspect.Signature(sig)
  backward.__annotations__ = {s.name: s.annotation for s in sig}
  # The backward consumes (zeroes) its output cotangents: in-out arguments give
  # it buffers of its own rather than XLA's inputs, which may be shared.
  fn = ffi.jax_callable_variadic_tuple(
      ffi.format_args_for_warp(backward),
      num_outputs=len(out_fields) + len(in_fields),
      graph_mode=graph_mode,
      in_out_argnames=['bar__' + f for f in out_fields],
  )
  with _LOCK:
    _CALLABLES[cache_key] = fn
  return fn


_SIZES = ('naconmax', 'naccdmax', 'njmax', 'nvmax')


def _backward_impl(
    m: types.Model,
    d: types.Data,
    d_out: types.Data,
    bars: dict[str, jax.Array],
) -> dict[str, jax.Array]:
  """Runs the backward FFI on Data with a leading world dimension."""
  paths = _field_paths()
  out_fields = tuple(f for f in _OUT_FIELDS if f in bars)
  in_fields = tuple(f for f in _IN_FIELDS if _attr(d, paths[f]).size)
  nworld = d.qpos.shape[0]
  sizes = tuple((s, int(getattr(d._impl, s))) for s in _SIZES)  # pylint: disable=protected-access
  fn = _backward_callable(
      m.opt._impl.adjoint_key,  # pylint: disable=protected-access
      nworld,
      sizes,
      m.opt._impl.graph_mode,  # pylint: disable=protected-access
      out_fields,
      in_fields,
  )
  params = _step_params()
  data = [p for p in params if p.target == 'd']
  args = [_value(p, m, d) for p in params]
  args += [_value(p, m, d_out) for p in data]
  args += [bars[f] for f in out_fields]
  output_dims = {
      'adj__' + f: _attr(d, paths[f]).shape for f in in_fields
  }
  out = fn(*args, output_dims=output_dims)
  return dict(zip(in_fields, out[len(out_fields) :]))


def _zero_cotangent(x: Any) -> Any:
  if jp.issubdtype(x.dtype, jp.inexact):
    return jp.zeros_like(x)
  return np.zeros(x.shape, dtype=jax.dtypes.float0)


@jax.custom_vjp
def _world_step(m: types.Model, d: types.Data) -> types.Data:
  """The Warp step of Data with a leading world dimension."""
  return mjxw_forward._step_jax_impl(m, d)  # pylint: disable=protected-access


def _world_step_fwd(m, d):
  d_out = mjxw_forward._step_jax_impl(m, d)  # pylint: disable=protected-access
  # The step reads only these input fields; the backward reads the rest of the
  # input Data from the output, which saves a copy of the whole input Data.
  inputs = {path: _attr(d, path) for path in _input_paths(m, d)}
  return d_out, (m, inputs, d_out)


@functools.cache
def _differentiated_paths() -> frozenset[str]:
  """Returns the MJX paths of the outputs whose cotangents the backward maps."""
  paths = _field_paths()
  # time depends on no differentiable input.
  return frozenset([paths[f] for f in _OUT_FIELDS] + ['time'])


def _dropped(ct: types.Data) -> jax.Array | None:
  """Returns whether a cotangent the backward ignores is nonzero, or None."""
  differentiated = _differentiated_paths()
  dropped = [
      x.ravel()
      for p, x in jax.tree_util.tree_flatten_with_path(ct)[0]
      if x.size
      and jp.issubdtype(x.dtype, jp.inexact)
      and '.'.join(k.name for k in p) not in differentiated
  ]
  # One reduction of the concatenation costs far less than one per field.
  return jp.any(jp.concatenate(dropped) != 0) if dropped else None


def _world_step_bwd(res, ct):
  m, inputs, d_out = res
  d = d_out.tree_replace(inputs)
  paths = _field_paths()
  bars = {}
  for f in _OUT_FIELDS:
    bar = _attr(ct, paths[f])
    if bar.size:
      bars[f] = bar
  grads = _backward_impl(m, d, d_out, bars)
  dropped = _dropped(ct)
  if dropped is not None:
    nan = jp.where(dropped, jp.nan, 0.0)
    grads = {f: g + nan.astype(g.dtype) for f, g in grads.items()}
  ct_d = jax.tree.map(_zero_cotangent, d)
  ct_d = ct_d.tree_replace({paths[f]: g for f, g in grads.items()})
  return jax.tree.map(_zero_cotangent, m), ct_d


_world_step.defvjp(_world_step_fwd, _world_step_bwd)


# The custom VJP is inside the custom vmap, on Data whose batch dimensions are
# flattened into the world dimension, as the generated step runs the FFI. JAX
# cannot have it outside: a custom VJP around MJX Warp Data under vmap leaks
# tracers. The vmap rule calls the custom VJP itself, not _vmapped_step again:
# differentiating a nested custom vmap would close over this rule's tangents.
# So a nested vmap is unsupported, and the unbatched body, whose derivative JAX
# takes through its jaxpr, cannot be differentiated: step() vmaps it instead.
@jax.custom_batching.custom_vmap
@ffi.marshal_jax_warp_callable
def _vmapped_step(m: types.Model, d: types.Data) -> types.Data:
  return _world_step(m, d)


@_vmapped_step.def_vmap
@ffi.marshal_custom_vmap
def _vmapped_step_rule(unused_axis_size, is_batched, m, d):
  d = ffi.marshal_jax_warp_callable(_world_step)(m, d)
  return d, is_batched[1]


def _batched(tree: Any) -> bool:
  return any(
      isinstance(x, jax.core.Tracer) and type(x).__name__ == 'BatchTracer'
      for x in jax.tree.leaves(tree)
  )


def step(m: types.Model, d: types.Data) -> types.Data:
  """Advances the simulation with the Warp step, differentiable in reverse mode.

  Differentiable under one vmap over worlds, or unbatched; not under nested vmaps.
  """
  if _batched(d) or _batched(m):
    return _vmapped_step(m, d)
  # Contacts are shared by the worlds of a batch: they take no batch axis.
  flat, tree = jax.tree_util.tree_flatten_with_path(d)
  paths, leaves = [p for p, _ in flat], [x for _, x in flat]
  batch_dim = mjxw_types._BATCH_DIM['Data']  # pylint: disable=protected-access
  axes = [
      0 if batch_dim.get(types.tree_path_to_attr_str(p), True) else None
      for p in paths
  ]

  def flat_step(*leaves):
    out = _vmapped_step(m, jax.tree.unflatten(tree, leaves))
    return tuple(jax.tree.leaves(out))

  leaves = [x if a is None else x[None] for x, a in zip(leaves, axes)]
  out = jax.vmap(flat_step, in_axes=axes, out_axes=tuple(axes))(*leaves)
  out = [x if a is None else x[0] for x, a in zip(out, axes)]
  return jax.tree.unflatten(tree, out)
