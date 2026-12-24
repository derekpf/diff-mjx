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
"""NablaEngine engines of MJX models.

NablaEngine compiles one CUDA library per model, from a model in the structure
its forest engine takes: explicit contact pairs, one joint per body, mocap
bodies as fixtures placed per world. put_model converts the MjModel to it with
nablaengine's converter (from the MjSpec it was compiled from), builds the
library (once; nablaengine caches it on disk) and registers how Data maps onto
the engine's inputs.

Static heightfields are no contact pair geoms there: the engine collides them in
a terrain build (nablaengine.terrain). Each heightfield's contacts take the
parameters of a plane with its contact attributes that stands in for it in the
engine model, whose pairs the terrain build replaces.
"""

import dataclasses
import functools
import hashlib
import json
import operator
from typing import Any, Optional

import mujoco
from mujoco.mjx._src import collision_driver
from mujoco.mjx._src import types
import numpy as np


@dataclasses.dataclass(frozen=True)
class Engine:
  """A model's NablaEngine library and the map of Data onto its inputs.

  Attributes:
    key: the registry key, the model's ModelNabla.nabla_key
    info: nablaengine.jax_ffi.init's description of the library
    com0: (com_words,) float32 per-world com input without applied wrenches
      and mocap poses
    xfrc_offset: the com word where the xfrc parameter starts; -1 for none
    xfrc_slot: (nbody,) the engine xfrc slot each body's xfrc_applied acts
      on; -1 for bodies welded to the world, where it does nothing
    xfrc_point: (nbody, 3) each body's COM in its slot's engine body frame
    slot_bodies: per slot, the bodies acting on it, the slot's own body first
    mocap_offset: the com word where the fixtures' poses start; -1 for none
    mocap: per fixture, the mocap id whose pose places it
    notes: what the engine model changes (nablaengine's converter notes)
    model: the engine's MjModel
    build: the options its library was built with (nablaengine.jax_ffi.init's)
    cull: the model's max_geom_pairs and max_contact_points numerics, MJX's
      limits on the pairs it collides and the contacts it keeps; None for none
  """

  key: str
  info: dict[str, Any]
  com0: np.ndarray
  xfrc_offset: int
  xfrc_slot: np.ndarray
  xfrc_point: np.ndarray
  slot_bodies: tuple[np.ndarray, ...]
  mocap_offset: int
  mocap: tuple[int, ...]
  notes: tuple[str, ...]
  model: mujoco.MjModel
  build: dict[str, Any]
  cull: dict[str, Optional[int]]


_ENGINES: dict[str, Engine] = {}


def engine(m: types.Model) -> Engine:
  """Returns the engine put_model registered for m."""
  key = m._impl.nabla_key  # pylint: disable=protected-access
  if key not in _ENGINES:
    raise ValueError(
        'This Nabla model was put in another process: put the MjModel with '
        "impl='nabla' in this one."
    )
  return _ENGINES[key]


@functools.lru_cache(maxsize=None)
def soft_adjoint(key: str, precontact: bool) -> Any:
  """The engine's nablaengine.soft_adjoint.SoftAdjoint, built on first use."""
  from nablaengine import jax_ffi  # pylint: disable=g-import-not-at-top
  from nablaengine import soft_adjoint as nabla_soft  # pylint: disable=g-import-not-at-top

  eng = _ENGINES[key]
  jax_ffi.select(eng.info['key'])
  return nabla_soft.SoftAdjoint(
      eng.model, precontact=precontact, **eng.build, **eng.cull
  )


def _same_structure(a: mujoco.MjModel, b: mujoco.MjModel) -> bool:
  sizes = ('nq', 'nv', 'nu', 'na', 'nbody', 'njnt', 'ngeom', 'nsite', 'nmocap',
           'neq', 'ntendon', 'nsensor', 'npair', 'nexclude', 'nmesh')
  return all(getattr(a, s) == getattr(b, s) for s in sizes) and (
      a.names == b.names
  )


def _write_back(spec: mujoco.MjSpec, m: mujoco.MjModel):
  """Writes m's values, changed after compiling it from spec, to spec.

  Raises for a change that spec does not take and that the engine would read.
  """
  from nablaengine.model import fields  # pylint: disable=g-import-not-at-top

  if not _same_structure(spec.compile(), m):
    raise ValueError(
        "put_model(impl='nabla'): spec is not the MjSpec the MjModel was "
        'compiled from.'
    )
  spec.copy_back(m)
  for sg in spec.geoms:  # copy_back leaves out the integer attributes
    for f in ('contype', 'conaffinity', 'condim', 'priority'):
      setattr(sg, f, int(getattr(m, f'geom_{f}')[sg.id]))
  compiled = spec.compile()

  def lost(name):
    a, b = (np.asarray(operator.attrgetter(name)(x)) for x in (m, compiled))
    if a.dtype.kind != 'f':
      return not np.array_equal(a, b)
    return a.shape != b.shape or not np.allclose(a, b, rtol=1e-9, atol=1e-12)

  names = [
      name for name, field in fields.FIELDS.items()
      if field.kind not in ('derived', 'irrelevant') and lost(name)
  ]
  if names:
    raise NotImplementedError(
        "put_model(impl='nabla'): changes to the MjModel that its MjSpec does "
        f'not take: {names}. Make them in the spec.'
    )


def _hfields(m: mujoco.MjModel) -> list[int]:
  """The static heightfield geoms that collide (by contype/conaffinity or in an
  explicit pair)."""
  paired = set(m.pair_geom1) | set(m.pair_geom2)
  return [
      g for g in range(m.ngeom)
      if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_HFIELD
      and not m.body_weldid[m.geom_bodyid[g]]
      and (m.geom_contype[g] or m.geom_conaffinity[g] or g in paired)
  ]


def _planes_for_hfields(spec: mujoco.MjSpec, hfields: list[int]) -> list[str]:
  """Stands a plane in for each of the colliding heightfield geoms of spec.

  The plane takes the heightfield's contact attributes and the heightfield
  stops colliding, so the converter makes the robot geoms' pairs with the plane
  with the parameters MuJoCo gives their heightfield contacts; explicit pairs
  with the heightfield become pairs with the plane, their parameters kept.
  Returns the planes' names.
  """
  spec_geoms = {sg.id: sg for sg in spec.geoms}
  planes = []
  for g in hfields:
    hf = spec_geoms[g]
    name = f'{hf.name or g}__nabla_plane'
    spec.worldbody.add_geom(
        name=name, type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1],
        pos=hf.pos, quat=hf.quat, contype=hf.contype,
        conaffinity=hf.conaffinity, condim=hf.condim, priority=hf.priority,
        friction=hf.friction, solref=hf.solref, solimp=hf.solimp,
        margin=hf.margin, gap=hf.gap, group=hf.group,
    )
    hf.contype = hf.conaffinity = 0
    for pair in spec.pairs:
      if pair.geomname1 == hf.name:
        pair.geomname1 = name
      if pair.geomname2 == hf.name:
        pair.geomname2 = name
    planes.append(name)
  return planes


def _terrain(
    m: mujoco.MjModel, hfields: list[int], me: mujoco.MjModel, planes: list[str]
):
  """The terrain build of m's heightfields: its TerrainConfig and Terrain.

  planes are the heightfields' stand-ins in the engine model me.
  """
  from nablaengine import terrain  # pylint: disable=g-import-not-at-top

  ids = {me.geom(p).id for p in planes}
  pairs = [{int(g) for g in p} for p in zip(me.pair_geom1, me.pair_geom2)]
  geoms = sorted(set().union(*(p - ids for p in pairs if p & ids)))
  # mujoco: MuJoCo's heightfield collision, one contact per prism a geom touches
  # (a box foot touches some 14 of rough terrain's), hence the capacity.
  cfg = terrain.TerrainConfig(
      geoms=geoms, floors=planes, mode='mujoco', maxcon=64
  )
  return cfg, terrain.Terrain.from_model(m, geoms=hfields)


def _digest(*arrays: Any) -> str:
  h = hashlib.sha256()
  for a in arrays:
    h.update(np.ascontiguousarray(a).tobytes())
  return h.hexdigest()


# Notes of the converter's changes to the dynamics (nablaengine.envs.convert):
# contact margins the engine lacks for a pair type, joint limit margins, and the
# elliptic cone where the engine does not take the model's.
_PHYSICS_CHANGES = ('/ gap', 'limit margin', 'cone elliptic -> pyramidal')


@dataclasses.dataclass(frozen=True)
class _EngineModel:
  """The model NablaEngine compiles for an MjModel, and how the two map.

  Attributes:
    model: the engine's MjModel
    body_map: (nbody,) each body's engine body; -1 for one fused away
    mocap: per fixture, the mocap id whose pose places it (_mocap_fixtures)
    notes: the converter's notes
    terrain: the TerrainConfig and Terrain of the colliding heightfields; None
      without
  """

  model: mujoco.MjModel
  body_map: np.ndarray
  mocap: tuple[int, ...] = ()
  notes: tuple[str, ...] = ()
  terrain: Optional[tuple[Any, Any]] = None


def _engine_model(
    m: mujoco.MjModel, spec: Optional[mujoco.MjSpec]
) -> _EngineModel:
  """Converts m to the structure the forest engine takes.

  Without spec, m itself must be such a model. With it, m must have been
  compiled from spec; m's values (changed after compiling, e.g. the timestep or
  gains an environment sets) are written back to a copy of spec, which
  nablaengine.envs.convert.to_engine converts: contype/conaffinity contacts
  become explicit pairs, multi-joint bodies chains, jointless bodies fuse into
  their parents, colliding mocap bodies fixtures.
  """
  if spec is None:
    return _EngineModel(m, np.arange(m.nbody))
  from nablaengine.envs import convert  # pylint: disable=g-import-not-at-top

  spec = spec.copy()
  _write_back(spec, m)
  mocap = _mocap_fixtures(spec, m)
  hfields = _hfields(m)
  planes = _planes_for_hfields(spec, hfields)
  # keep the integrator: the engine's capability check then refuses one it
  # does not have rather than the converter swapping it for Euler.
  conv = convert.to_engine(spec.to_xml(), spec.assets, keep=('integrator',))
  changed = [n for n in conv.notes if any(p in n for p in _PHYSICS_CHANGES)]
  if changed:
    raise NotImplementedError(
        'NablaEngine would simulate other physics than the model: '
        + '; '.join(changed)
    )
  return _EngineModel(
      model=conv.model,
      body_map=np.asarray(conv.body_map),
      mocap=mocap,
      notes=tuple(conv.notes),
      terrain=_terrain(m, hfields, conv.model, planes) if hfields else None,
  )


def _check_layout(m: mujoco.MjModel, me: mujoco.MjModel):
  """The engine's state and control are laid out as m's.

  The converter names unnamed elements, so names are compared where m has
  them.
  """
  sizes = lambda x: (x.nq, x.nv, x.nu, x.na, x.njnt)
  same = sizes(m) == sizes(me)
  if same:
    for f in ('jnt_type', 'jnt_qposadr', 'jnt_dofadr'):
      same &= np.array_equal(getattr(m, f), getattr(me, f))
    for obj, n in ((mujoco.mjtObj.mjOBJ_JOINT, m.njnt),
                   (mujoco.mjtObj.mjOBJ_ACTUATOR, m.nu)):
      for i in range(n):
        name = mujoco.mj_id2name(m, obj, i)
        same &= not name or name == mujoco.mj_id2name(me, obj, i)
  if not same:
    raise ValueError(
        "put_model(impl='nabla'): the engine model's joints or actuators are "
        "not the MjModel's."
    )


def _mocap_id(m: mujoco.MjModel, body: int) -> int:
  """The mocap id of the mocap body that body is welded to, or -1."""
  return int(m.body_mocapid[m.body_weldid[body]])


def _mocap_fixtures(spec: mujoco.MjSpec, m: mujoco.MjModel) -> tuple[int, ...]:
  """Makes the mocap bodies that can touch moving geoms fixtures of the engine.

  The converter fuses a mocap body into the world at its model pose. The engine
  places the geoms of a fixture (a text element of the model) with a pose per
  world: with the body's model pose set to the identity, that is its mocap
  pose. Returns the fixtures' mocap ids.
  """
  from nablaengine.model import capability  # pylint: disable=g-import-not-at-top

  for b in range(1, m.nbody):
    if m.body_jntnum[b] and _mocap_id(m, m.body_parentid[b]) >= 0:
      raise NotImplementedError(
          f'body {m.body(b).name!r} jointed to a mocap body on the Nabla '
          'backend.'
      )
  geoms: dict[int, set[int]] = {}
  explicit = zip(m.pair_geom1, m.pair_geom2)
  for pair in [*explicit, *capability.filter_pairs(m)]:
    bodies = [m.geom_bodyid[g] for g in pair]
    mocap = [_mocap_id(m, b) for b in bodies]
    for k in range(2):
      moving = m.body_weldid[bodies[1 - k]] and mocap[1 - k] < 0
      if mocap[k] >= 0 and moving:
        geoms.setdefault(mocap[k], set()).add(int(pair[k]))
  if not geoms:
    return ()

  spec_geoms = {sg.id: sg for sg in spec.geoms}
  fixtures = []
  for body in spec.bodies:
    i = int(m.body_mocapid[body.id])
    if i not in geoms:
      continue
    body.pos, body.quat = [0, 0, 0], [1, 0, 0, 0]
    names = []
    for g in sorted(geoms[i]):
      spec_geoms[g].name = spec_geoms[g].name or f'{g}__nabla_mocap'
      names.append(spec_geoms[g].name)
    fixtures.append((i, dict(name=body.name, geoms=names, roots=[], export='')))
  spec.add_text(
      name='nablaengine_fixtures', data=json.dumps([f for _, f in fixtures])
  )
  return tuple(i for i, _ in fixtures)


def _xfrc_map(
    m: mujoco.MjModel, me: mujoco.MjModel, body_map: np.ndarray
) -> tuple[list[int], np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
  """Where each body's xfrc_applied acts on the engine.

  A body that moves acts on its engine body (that of its nearest ancestor
  with one, if it was fused into it), at its COM expressed in that body's
  frame. Returns the engine bodies with a slot, each body's slot (-1: welded
  to the world or a mocap body) and point, and each slot's bodies, its own
  body first.
  """
  d0, d1 = mujoco.MjData(m), mujoco.MjData(me)
  # The engine model's joints have the same positions as m's (to_engine folds
  # their refs into the bodies' frames), so one qpos poses both alike.
  d0.qpos[:], d1.qpos[:] = m.qpos0, m.qpos0
  mujoco.mj_kinematics(m, d0)
  mujoco.mj_kinematics(me, d1)
  slot_bodies, slots = [], {}
  xfrc_slot = -np.ones(m.nbody, np.int32)
  xfrc_point = np.zeros((m.nbody, 3))
  contrib: dict[int, list[int]] = {}
  for b in range(1, m.nbody):
    if not m.body_weldid[b] or _mocap_id(m, b) >= 0:
      continue  # welded to the world or a mocap body: a wrench does nothing
    a = b
    while body_map[a] < 0:
      a = int(m.body_parentid[a])
    e = int(body_map[a])
    if e not in slots:
      slots[e] = len(slot_bodies)
      slot_bodies.append(e)
    s = slots[e]
    xfrc_slot[b] = s
    rot = d1.xmat[e].reshape(3, 3)
    xfrc_point[b] = rot.T @ (d0.xipos[b] - d1.xpos[e])
    contrib.setdefault(s, []).append(b)
  bodies = tuple(
      np.array(sorted(contrib[s], key=lambda b: body_map[b] < 0), np.int32)
      for s in range(len(slot_bodies))
  )
  return slot_bodies, xfrc_slot, xfrc_point, bodies


def register(m: mujoco.MjModel, spec: Optional[mujoco.MjSpec] = None) -> str:
  """Builds (or loads) m's NablaEngine library; returns its registry key."""
  from nablaengine import engines  # pylint: disable=g-import-not-at-top
  from nablaengine import jax_ffi  # pylint: disable=g-import-not-at-top
  from nablaengine import params as nabla_params  # pylint: disable=g-import-not-at-top
  from nablaengine.forest_engine import step as forest_step  # pylint: disable=g-import-not-at-top

  if m.na:
    raise NotImplementedError(
        'activation states (MjModel.na > 0) on the Nabla backend'
    )
  converted = _engine_model(m, spec)
  me = converted.model
  _check_layout(m, me)
  # The forest engine's defaults (no COM-offset body) for every model.
  engines.prefer_forest(me)
  slot_bodies, xfrc_slot, xfrc_point, bodies = _xfrc_map(
      m, me, converted.body_map
  )
  params = None
  if slot_bodies:
    params = nabla_params.PhysicsParams(
        ('xfrc',), xfrc_bodies=tuple(slot_bodies)
    )
  config, terrain = converted.terrain or (None, None)
  max_rows = instance = None
  if terrain is not None:
    # Rows for every contact: the engine's default for a humanoid is fewer.
    max_rows = forest_step.rows_needed(config.maxcon, me)
    # A loaded library holds one terrain.
    instance = _digest(terrain.hf_head, terrain.hf_int, terrain.hf_data)
  build = dict(params=params, terrain=config, max_rows=max_rows)
  info = jax_ffi.init(model=me, foot_pairs=[], instance=instance, **build)
  if terrain is not None:
    jax_ffi.set_terrain(terrain)
  com0 = np.zeros(info['com_words'], np.float32)
  xfrc_offset = -1
  if params is not None:
    xfrc_offset = info['com_layout']['params.xfrc'][0]
    words = np.zeros((len(slot_bodies), 9), np.float32)
    words[:, 6:] = [xfrc_point[b[0]] for b in bodies]
    com0[xfrc_offset : xfrc_offset + words.size] = words.ravel()
  mocap = converted.mocap
  mocap_offset = info['com_layout']['fixtures'][0] if mocap else -1
  cull = {}
  for name in ('max_geom_pairs', 'max_contact_points'):
    limit = collision_driver._numeric(m, name)  # pylint: disable=protected-access
    cull[name] = limit if limit >= 0 else None
  key = info['key'] + _digest(
      xfrc_slot, xfrc_point, com0, mocap, repr(cull).encode()
  )
  _ENGINES.setdefault(key, Engine(
      key=key,
      info=info,
      com0=com0,
      xfrc_offset=xfrc_offset,
      xfrc_slot=xfrc_slot,
      xfrc_point=xfrc_point.astype(np.float32),
      slot_bodies=bodies,
      mocap_offset=mocap_offset,
      mocap=mocap,
      notes=converted.notes,
      model=me,
      build=build,
      cull=cull,
  ))
  return key


def model_impl(m: types.Model, key: str) -> types.ModelNabla:
  """The ModelNabla of the JAX model m for the engine key."""
  impl = m._impl  # pylint: disable=protected-access
  fields = {f.name: getattr(impl, f.name) for f in types.ModelJAX.fields()}
  return types.ModelNabla(**fields, nabla_key=key)


def as_jax(x: Any) -> Any:
  """The Model or Data x of impl NABLA as one of impl JAX (the same fields)."""
  impl = x._impl  # pylint: disable=protected-access
  if isinstance(impl, types.ModelNabla):
    cls = types.ModelJAX
  elif isinstance(impl, types.DataNabla):
    cls = types.DataJAX
  else:
    return x
  fields = {f.name: getattr(impl, f.name) for f in cls.fields()}
  return x.replace(_impl=cls(**fields))


def as_nabla(d: types.Data) -> types.Data:
  """The Data d of impl JAX as one of impl NABLA (the same fields)."""
  impl = d._impl  # pylint: disable=protected-access
  fields = {f.name: getattr(impl, f.name) for f in types.DataJAX.fields()}
  return d.replace(_impl=types.DataNabla(**fields))
