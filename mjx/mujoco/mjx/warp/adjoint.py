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
cotangent on another floating-point output a loss reads through MJX (a public
Data field but time, such as geom_xpos, geom_xmat or subtree_com, or a contact
field) would be dropped: it makes the cotangents of all the step's inputs NaN
instead, so such a loss must stop its gradient. Cotangents on Warp's solver
internals in Data._impl (constraint Jacobians, factorizations) are not checked.
Model parameters receive no cotangents.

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
import math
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


# The backward receives the arrays it reads as views of three packed buffers:
# its residual (the step's input and output Data), its output cotangents and
# its input cotangents. Each array is a run of 32-bit words starting at a 16-byte
# boundary; one buffer per role costs one copy where an argument per array
# costs one each.
_WORD = 4
_ALIGN = 4


def _words(x: jax.Array) -> jax.Array:
  """Returns x's bytes as 32-bit words, padded to a 16-byte multiple."""
  if x.dtype.itemsize == _WORD:
    w = jax.lax.bitcast_convert_type(x, jp.uint32).ravel()
  elif x.dtype.itemsize == 1:
    b = x.astype(jp.uint8) if x.dtype == jp.bool_ else x
    b = jax.lax.bitcast_convert_type(b, jp.uint8).ravel()
    b = jp.pad(b, (0, -b.size % _WORD))
    w = jax.lax.bitcast_convert_type(b.reshape(-1, _WORD), jp.uint32)
  else:
    raise NotImplementedError(f'cannot pack {x.dtype} arrays')
  return jp.pad(w, (0, -w.size % _ALIGN))


def _num_words(shape: tuple[int, ...], itemsize: int) -> int:
  n = -(-math.prod(shape) * itemsize // _WORD)
  return n + -n % _ALIGN


def _offsets(arrays: list[jax.Array]) -> tuple[int, ...]:
  sizes = [_num_words(x.shape, x.dtype.itemsize) for x in arrays]
  return tuple(itertools.accumulate(sizes, initial=0))


def _pack(arrays: list[jax.Array]) -> jax.Array:
  if not arrays:
    return jp.zeros((0,), jp.uint32)
  return jp.concatenate([_words(x) for x in arrays])


def _view(buf: wp.array, offset: int, shape: tuple[int, ...], annotation: Any):
  """Returns the Warp array of a JAX shape at a word offset of a packed buffer."""
  dtype, ndim = annotation.dtype, annotation.ndim
  if math.prod(shape[ndim:]) != wp.types.type_size(dtype):
    raise ValueError(f'shape {shape} does not hold {ndim}d {dtype} arrays')
  if not math.prod(shape):
    return wp.zeros(shape[:ndim], dtype=dtype, device=buf.device)
  return wp.array(
      ptr=buf.ptr + _WORD * offset,
      dtype=dtype,
      shape=shape[:ndim],
      device=buf.device,
  )


@dataclasses.dataclass(frozen=True)
class _Layout:
  """The static layout of the backward's packed residual.

  Attributes:
    arrays: the word offset and shape of each packed array
    refs: for each Data parameter of the step shim, its input and output
      values, each ('a', index into arrays) or ('s', a static int)
  """

  arrays: tuple[tuple[int, tuple[int, ...]], ...]
  refs: tuple[tuple[tuple[str, int], tuple[str, int]], ...]


jax.tree_util.register_static(_Layout)

_Fields = tuple[tuple[str, int, tuple[int, ...]], ...]


def _backward_callable(
    key: int,
    nworld: int,
    sizes: tuple[tuple[str, int], ...],
    graph_mode: Any,
    layout: _Layout,
    bar_fields: _Fields,
    adj_fields: _Fields,
):
  """Returns the FFI callable of the step backward for a model and layout.

  Its arguments are the step shim's Model parameters and the packed residual,
  output cotangents (bar_fields: name, word offset, shape) and input cotangents
  (adj_fields), which it writes.
  """
  cache_key = (key, nworld, sizes, graph_mode, layout, bar_fields, adj_fields)
  with _LOCK:
    fn = _CALLABLES.get(cache_key)
  if fn is not None:
    return fn
  mw, dw, bc = _context(key, nworld, sizes)
  params = _step_params()
  model = [p for p in params if p.target == 'm']
  data = [p for p in params if p.target == 'd']
  by_field = {p.path[0]: p for p in data if len(p.path) == 1}
  kind = inspect.Parameter.POSITIONAL_OR_KEYWORD
  sig = [inspect.Parameter(p.name, kind, annotation=p.annotation) for p in model]
  words = wp.array(dtype=wp.uint32)
  sig += [inspect.Parameter(n, kind, annotation=words) for n in ('res', 'bar', 'adj')]
  names = [s.name for s in sig]

  def backward(*args):
    values = dict(zip(names, args))
    # The backward also reads Model fields the step does not, which the step
    # shim does not pass: those come from the registered model.
    m = copy.copy(mw)
    m.opt = copy.copy(mw.opt)
    for p in model:
      _assign(m, p.path, values[p.name])
    # The step shim passes the Data fields the in-place step reads or writes.
    # Others, such as userdata, which out-of-place steps of the RK4 reverse
    # copy, come from the context's Data.
    d, d_out = copy.copy(dw), copy.copy(dw)
    for obj in (d, d_out):
      obj.contact = copy.copy(dw.contact)
      obj.efc = copy.copy(dw.efc)
    views = {}

    def value(ref, p):
      kind, v = ref
      if kind == 's':
        return v
      if v not in views:
        offset, shape = layout.arrays[v]
        views[v] = _view(values['res'], offset, shape, p.annotation)
      return views[v]

    for p, (ref_in, ref_out) in zip(data, layout.refs):
      _assign(d, p.path, value(ref_in, p))
      _assign(d_out, p.path, value(ref_out, p))
    for f, offset, shape in bar_fields:
      getattr(d_out, f).grad = _view(
          values['bar'], offset, shape, by_field[f].annotation
      )
    values['adj'].zero_()
    for f, offset, shape in adj_fields:
      getattr(d, f).grad = _view(
          values['adj'], offset, shape, by_field[f].annotation
      )
    mjwarp_adjoint._step_backward(m, d, d_out, bc)  # pylint: disable=protected-access

  backward.__signature__ = inspect.Signature(sig)
  backward.__annotations__ = {s.name: s.annotation for s in sig}
  # The backward consumes (zeroes) its output cotangents: an in-out argument
  # gives it a buffer of its own rather than XLA's input, which may be shared.
  fn = ffi.jax_callable_variadic_tuple(
      ffi.format_args_for_warp(backward),
      num_outputs=2,
      graph_mode=graph_mode,
      in_out_argnames=['bar'],
  )
  with _LOCK:
    _CALLABLES[cache_key] = fn
  return fn


_SIZES = ('naconmax', 'naccdmax', 'njmax', 'nvmax')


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
  return d_out, _residual(m, d, d_out)


def _residual(m: types.Model, d: types.Data, d_out: types.Data):
  """Returns the backward's residual: the step's input and output Data in one buffer."""
  # The step reads only these input fields; the backward reads the rest of the
  # input Data from the output, which saves a copy of the whole input Data.
  d_in = d_out.tree_replace({p: _attr(d, p) for p in _input_paths(m, d)})
  arrays, index, refs = [], {}, []

  def ref(x):
    if isinstance(x, int):
      return ('s', x)
    # Fields the step does not change are the same arrays in d_in and d_out.
    if id(x) not in index:
      index[id(x)] = len(arrays)
      arrays.append(x)
    return ('a', index[id(x)])

  for p in _step_params():
    if p.target == 'd':
      refs.append((ref(_value(p, m, d_in)), ref(_value(p, m, d_out))))
  offsets = _offsets(arrays)
  layout = _Layout(
      tuple((o, x.shape) for o, x in zip(offsets, arrays)), tuple(refs)
  )
  return m, _pack(arrays), layout


# The rotation matrices sync_warp_xmat recomputes from quaternions after the
# step: the step's own outputs of them carry no cotangent, and the quaternions
# carry theirs.
_SYNCED_MATRICES = frozenset(('xmat', 'ximat', 'geom_xmat', 'site_xmat'))
_SYNCED_QUATERNIONS = frozenset(('_impl.xiquat', '_impl.geom_xquat'))


@functools.cache
def _checked_paths(paths: tuple[str, ...]) -> tuple[bool, ...]:
  """Returns which Data paths hold outputs whose dropped cotangents are checked.

  These are the outputs a loss reads through MJX, the public fields and the
  contacts, that the backward does not differentiate.
  """
  fields = _field_paths()
  # time depends on no differentiable input.
  differentiated = {fields[f] for f in _OUT_FIELDS} | {'time'}

  def checked(path):
    if path in differentiated or path in _SYNCED_MATRICES:
      return False
    if path.startswith('_impl.'):
      return path.startswith('_impl.contact__') or path in _SYNCED_QUATERNIONS
    return True

  return tuple(checked(p) for p in paths)


def _dropped(ct: types.Data) -> jax.Array | None:
  """Returns whether a cotangent the backward ignores is nonzero, or None."""
  leaves = jax.tree_util.tree_flatten_with_path(ct)[0]
  paths = tuple('.'.join(k.name for k in p) for p, _ in leaves)
  dropped = [
      x.ravel()
      for (_, x), checked in zip(leaves, _checked_paths(paths))
      if checked and x.size and jp.issubdtype(x.dtype, jp.inexact)
  ]
  # One reduction of the concatenation costs far less than one per field.
  return jp.any(jp.concatenate(dropped) != 0) if dropped else None


def _world_step_bwd(res, ct):
  return _cotangents(res[0], _grads(*res, ct), ct)


def _cotangents(m: types.Model, grads: dict[str, jax.Array], ct: types.Data):
  """Returns the step's input cotangents from the backward's grads, NaN if ct is dropped."""
  dropped = _dropped(ct)
  if dropped is not None:
    nan = jp.where(dropped, jp.nan, 0.0)
    grads = {f: g + nan.astype(g.dtype) for f, g in grads.items()}
  paths = _field_paths()
  ct_d = jax.tree.map(_zero_cotangent, ct)
  ct_d = ct_d.tree_replace({paths[f]: g for f, g in grads.items()})
  return jax.tree.map(_zero_cotangent, m), ct_d


def _grads(m, packed, layout, ct) -> dict[str, jax.Array]:
  """Runs the backward: the cotangents of the step's inputs from those of its outputs."""
  paths = _field_paths()
  bars = [(f, _attr(ct, paths[f])) for f in _OUT_FIELDS]
  bars = [(f, x) for f, x in bars if x.size]
  adjs = [(f, _attr(ct, paths[f])) for f in _IN_FIELDS]
  adjs = [(f, x) for f, x in adjs if x.size]
  bar_offsets = _offsets([x for _, x in bars])
  adj_offsets = _offsets([x for _, x in adjs])
  fn = _backward_callable(
      m.opt._impl.adjoint_key,  # pylint: disable=protected-access
      ct.qpos.shape[0],
      tuple((s, int(getattr(ct._impl, s))) for s in _SIZES),  # pylint: disable=protected-access
      m.opt._impl.graph_mode,  # pylint: disable=protected-access
      layout,
      tuple((f, o, x.shape) for (f, x), o in zip(bars, bar_offsets)),
      tuple((f, o, x.shape) for (f, x), o in zip(adjs, adj_offsets)),
  )
  args = [_value(p, m, ct) for p in _step_params() if p.target == 'm']
  args += [packed, _pack([x for _, x in bars])]
  _, adj = fn(*args, output_dims={'adj': (adj_offsets[-1],)})
  return {
      f: jax.lax.bitcast_convert_type(
          adj[o : o + x.size], x.dtype
      ).reshape(x.shape)
      for (f, x), o in zip(adjs, adj_offsets)
  }


_world_step.defvjp(_world_step_fwd, _world_step_bwd)


# The custom VJP is inside the custom vmap, on Data whose batch dimensions are
# flattened into the world dimension, as the generated step runs the FFI. JAX
# cannot have it outside: a custom VJP around MJX Warp Data under vmap leaks
# tracers. The vmap rule calls the custom VJP itself, not _vmapped_step again:
# differentiating a nested custom vmap would close over this rule's tangents.
# So a nested vmap is unsupported, and the unbatched body, whose derivative JAX
# takes through its jaxpr, cannot be differentiated: _unbatched_step wraps it
# in a custom VJP instead.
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


def _worlds(tree: Any, cls: str) -> Any:
  """Expands the fields of an unbatched Model or Data to one world."""
  ndim = mjxw_types._NDIM[cls]  # pylint: disable=protected-access
  return jax.tree.map_with_path(
      lambda p, x: ffi._expand_dim_from_path(p, x, ndim), tree  # pylint: disable=protected-access
  )


def _world_grads(m, d, d_out, ct) -> types.Data:
  """Returns d with the cotangents of the step's inputs, for Data with world dims."""
  grads = _grads(*_residual(m, d, d_out), ct)
  return d.tree_replace({_field_paths()[f]: g for f, g in grads.items()})


@jax.custom_batching.custom_vmap
def _vmapped_grads(m, d, d_out, ct):
  out = _world_grads(_worlds(m, 'Model'), *(_worlds(x, 'Data') for x in (d, d_out, ct)))
  return jax.tree.map(ffi._squeeze_dim, out, d)  # pylint: disable=protected-access


@_vmapped_grads.def_vmap
def _vmapped_grads_rule(axis_size, is_batched, m, d, d_out, ct):
  def broadcast(x, batched):
    x = jax.tree.map_with_path(
        lambda p, x, b: ffi._maybe_broadcast_to(p, x, b, axis_size, 'Data'),  # pylint: disable=protected-access
        x,
        batched,
    )
    return _worlds(x, 'Data')

  d, d_out, ct = map(broadcast, (d, d_out, ct), is_batched[1:])
  out = _world_grads(_worlds(m, 'Model'), d, d_out, ct)
  batch_dim = mjxw_types._BATCH_DIM['Data']  # pylint: disable=protected-access
  out_batched = jax.tree.map_with_path(
      lambda p, b: bool(ffi._get_mapping_from_tree_path(p, batch_dim)) or b,  # pylint: disable=protected-access
      is_batched[1],
  )
  return out, out_batched


# step() takes this when it cannot tell that d will be batched: inside a scan
# that is vmapped later, the scan body is traced before the vmap batches it.
# The custom VJP is outside the forward's and backward's custom vmaps, so the
# later vmap reaches their rules and differentiation reaches the custom VJP.
# Its residual is the input and output Data, not one buffer: under a vmap the
# packed buffer would have no batch dimension.
@jax.custom_vjp
def _unbatched_step(m: types.Model, d: types.Data) -> types.Data:
  return _vmapped_step(m, d)


def _unbatched_step_fwd(m, d):
  d_out = _vmapped_step(m, d)
  return d_out, (m, d, d_out)


def _unbatched_step_bwd(res, ct):
  m, d, d_out = res
  paths = _field_paths()
  # The backward reads only these cotangents; the others may be float0.
  bars = d_out.tree_replace({paths[f]: _attr(ct, paths[f]) for f in _OUT_FIELDS})
  out = _vmapped_grads(m, d, d_out, bars)
  grads = {f: _attr(out, paths[f]) for f in _IN_FIELDS if _attr(ct, paths[f]).size}
  return _cotangents(m, grads, ct)


_unbatched_step.defvjp(_unbatched_step_fwd, _unbatched_step_bwd)


def step(m: types.Model, d: types.Data) -> types.Data:
  """Advances the simulation with the Warp step, differentiable in reverse mode.

  Differentiable unbatched and under one vmap over worlds, including a vmap of a
  scan of steps; not under nested vmaps.
  """
  if _batched(d) or _batched(m):
    return _vmapped_step(m, d)
  return _unbatched_step(m, d)
