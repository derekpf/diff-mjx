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

import contextlib
import copy
import dataclasses
import functools
import hashlib
import json
import operator
import threading
from types import SimpleNamespace
from typing import Any, Optional

import jax
from jax import numpy as jp
import mujoco
from mujoco.mjx._src import collision_driver
from mujoco.mjx._src import types
import numpy as np

# NablaEngine's adjoint variant: clamp_kv=1 differentiates an actuator force
# clamped to its forcerange exactly (as MJX JAX's clip), normal=3 freezes the
# normal of nearly coincident sphere/capsule contacts (finite gradients).
VARIANT = (1, 3)
ADJOINT = dict(zip(('clamp_kv', 'normal'), VARIANT))


@dataclasses.dataclass(frozen=True)
class Engine:
  """A model's NablaEngine library and the map of Data onto its inputs.

  Attributes:
    key: the registry key, the model's ModelNabla.nabla_key
    info: nablaengine.jax_ffi.init's description of the library
    com0: (com_words,) float32 per-world com input without applied wrenches
      and mocap poses
    xfrc_offset: the com word where the xfrc parameter starts; -1 for none
    xfrc_bodies: per wrench of it, the body whose xfrc_applied it is
    xfrc_point: per wrench, its body's COM in the frame of its engine body
    mocap_offset: the com word where the fixtures' poses start; -1 for none
    mocap: per fixture, the mocap id whose pose places it
    notes: what the engine model changes (nablaengine's converter notes)
    model: the engine's MjModel
    build: the options its library was built with (nablaengine.jax_ffi.init's)
    cull: the model's max_geom_pairs and max_contact_points numerics, MJX's
      limits on the pairs it collides and the contacts it keeps; None for none
    contacts: per pair id of the engine's contact table, what its contacts have
      in common: their geoms in the MjModel and their parameters; the last row
      is that of the slots without a contact (_contacts)

  The ids that steps index with are int32: of an int64 array JAX keeps the 32-
  or 64-bit form of its first trace when jax_enable_x64 changes.
  """

  key: str
  info: dict[str, Any]
  com0: np.ndarray
  xfrc_offset: int
  xfrc_bodies: np.ndarray
  xfrc_point: np.ndarray
  mocap_offset: int
  mocap: tuple[int, ...]
  notes: tuple[str, ...]
  model: mujoco.MjModel
  build: dict[str, Any]
  cull: dict[str, Optional[int]]
  contacts: types.ContactNabla


_ENGINES: dict[str, Engine] = {}
# Held while a thread uses NablaEngine's current library (library, register).
_LOCK = threading.RLock()
# The contacts of a world with heightfields.
_TERRAIN_CONTACTS = 64


def engine(m: types.Model) -> Engine:
  """Returns the engine put_model registered for m."""
  return engine_of(m._impl.nabla_key)  # pylint: disable=protected-access


def engine_of(key: str) -> Engine:
  """Returns the engine registered as key."""
  if key not in _ENGINES:
    raise ValueError(
        'This Nabla model was put in another process: put the MjModel with '
        "impl='nabla' in this one."
    )
  return _ENGINES[key]


@contextlib.contextmanager
def library(eng: Engine):
  """nablaengine.jax_ffi with eng's library as the current one.

  Its calls bind to the current library when traced, one for all threads.
  """
  from nablaengine import jax_ffi  # pylint: disable=g-import-not-at-top

  with _LOCK:
    jax_ffi.select(eng.info['key'])
    yield jax_ffi


@functools.lru_cache(maxsize=None)
def soft_adjoint(key: str, precontact: bool, saltation: bool = False) -> Any:
  """The engine's nablaengine.soft_adjoint.SoftAdjoint, built on first use."""
  from nablaengine import soft_adjoint as nabla_soft  # pylint: disable=g-import-not-at-top

  eng = engine_of(key)
  with library(eng):
    return nabla_soft.SoftAdjoint(
        eng.model, precontact=precontact, saltation=saltation, **eng.build,
        **eng.cull
    )


def _same_structure(a: mujoco.MjModel, b: mujoco.MjModel) -> bool:
  sizes = ('nq', 'nv', 'nu', 'na', 'nbody', 'njnt', 'ngeom', 'nsite', 'nmocap',
           'neq', 'ntendon', 'nsensor', 'npair', 'nexclude', 'nmesh', 'nhfield')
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
  for se in spec.equalities:
    se.active = bool(m.eq_active0[se.id])
  for st in spec.tendons:  # (the compiler's follows new poses, m's does not)
    st.springlength = m.tendon_lengthspring[st.id]
  compiled = spec.compile()
  eqs = m.eq_type == mujoco.mjtEq.mjEQ_TENDON
  coupled = [t for t in (*m.eq_obj1id[eqs], *m.eq_obj2id[eqs]) if t >= 0]

  def lost(name):
    a, b = (np.asarray(operator.attrgetter(name)(x)) for x in (m, compiled))
    if name == 'tendon_length0':  # (read for the tendons in equalities)
      a, b = a[coupled], b[coupled]
    if a.dtype.kind != 'f':
      return not np.array_equal(a, b)
    return a.shape != b.shape or not np.allclose(a, b, rtol=1e-9, atol=1e-12)

  unread = {'stat.meaninertia'}  # (it only scales the solver's tolerance)
  read = lambda f: f is not None and f.kind not in ('derived', 'irrelevant')
  names = [
      name for name in fields.model_fields(m)
      if name not in unread and read(fields.classify(name)) and lost(name)
  ]
  if names:
    raise NotImplementedError(
        "put_model(impl='nabla'): changes to the MjModel that its MjSpec does "
        f'not take: {names}. Make them in the spec, or call mj_setConst after '
        'changing the MjModel if only *_invweight0 are listed.'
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
    name = f'{hf.name}__nabla_plane'
    hf.parent.add_geom(
        name=name, type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1],
        pos=hf.pos, quat=hf.quat, contype=hf.contype,
        conaffinity=hf.conaffinity, condim=hf.condim, priority=hf.priority,
        friction=hf.friction, solref=hf.solref, solimp=hf.solimp,
        solmix=hf.solmix, margin=hf.margin, gap=hf.gap, group=hf.group,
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
) -> Optional[tuple[Any, Any]]:
  """The terrain build of m's heightfields: its TerrainConfig and Terrain.

  planes are the heightfields' stand-ins in the engine model me. None if no geom
  collides with them.
  """
  from nablaengine import terrain  # pylint: disable=g-import-not-at-top

  ids = {me.geom(p).id for p in planes}
  pairs = [{int(g) for g in p} for p in zip(me.pair_geom1, me.pair_geom2)]
  geoms = sorted(set().union(*(p - ids for p in pairs if p & ids)))
  if not geoms:
    return None
  # mujoco: MuJoCo's heightfield collision, one contact per prism a geom touches
  # (a box foot touches some 14 of rough terrain's), hence the capacity.
  cfg = terrain.TerrainConfig(
      geoms=geoms, floors=planes, mode='mujoco', maxcon=_TERRAIN_CONTACTS
  )
  return cfg, terrain.Terrain.from_model(m, geoms=hfields)


def _digest(*arrays: Any) -> str:
  h = hashlib.sha256()
  for a in arrays:
    h.update(np.ascontiguousarray(a).tobytes())
  return h.hexdigest()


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
    geom_map: (model.ngeom,) each engine geom's geom in the MjModel, a
      heightfield's stand-in plane's the heightfield
  """

  model: mujoco.MjModel
  body_map: np.ndarray
  geom_map: np.ndarray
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
    geom_map = np.arange(m.ngeom, dtype=np.int32)
    return _EngineModel(m, np.arange(m.nbody), geom_map)
  from nablaengine.envs import convert  # pylint: disable=g-import-not-at-top

  spec = spec.copy()
  _write_back(spec, m)
  geom_ids = {}
  for sg in spec.geoms:
    sg.name = sg.name or f'{sg.id}__nabla'
    geom_ids[sg.name] = sg.id
  mocap = _mocap_fixtures(spec, m)
  hfields = _hfields(m)
  planes = _planes_for_hfields(spec, hfields)
  geom_ids.update(zip(planes, hfields))
  # keep the integrator: the engine's capability check then refuses one it
  # does not have rather than the converter swapping it for Euler.
  conv = convert.to_engine(spec.to_xml(), spec.assets, keep=('integrator',))
  if conv.changed:
    raise NotImplementedError(
        'NablaEngine would simulate other physics than the model: '
        + '; '.join(conv.changed)
    )
  return _EngineModel(
      model=conv.model,
      body_map=np.asarray(conv.body_map),
      geom_map=np.array(
          [geom_ids[conv.model.geom(g).name] for g in range(conv.model.ngeom)],
          dtype=np.int32,
      ),
      mocap=mocap,
      notes=tuple(conv.notes),
      terrain=_terrain(m, hfields, conv.model, planes),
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

  for e in range(m.neq):
    if int(m.eq_type[e]) not in (types.EqType.CONNECT, types.EqType.WELD):
      continue
    ids = [i for i in (m.eq_obj1id[e], m.eq_obj2id[e]) if i >= 0]
    if m.eq_objtype[e] == mujoco.mjtObj.mjOBJ_SITE:
      ids = m.site_bodyid[ids]
    if any(_mocap_id(m, b) >= 0 for b in ids):
      raise NotImplementedError(
          f'equality {m.equality(e).name!r} with a mocap body on the Nabla '
          'backend.'
      )
  wraps = mujoco.mjtWrap
  for t in range(m.ntendon):
    path = slice(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t])
    ids, kind = m.wrap_objid[path], m.wrap_type[path]
    wrapped = np.isin(kind, [wraps.mjWRAP_SPHERE, wraps.mjWRAP_CYLINDER])
    side = m.wrap_prm[path][wrapped]  # (the geom's sidesite, or -1)
    sites = [*ids[kind == wraps.mjWRAP_SITE], *side[side >= 0].astype(int)]
    bodies = [*m.site_bodyid[sites], *m.geom_bodyid[ids[wrapped]]]
    if any(_mocap_id(m, b) >= 0 for b in bodies):
      raise NotImplementedError(
          f'tendon {m.tendon(t).name!r} on a mocap body on the Nabla backend.'
      )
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
    body.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
    names = []
    for g in sorted(geoms[i]):
      names.append(spec_geoms[g].name)
    fixtures.append((i, dict(name=body.name, geoms=names, roots=[], export='')))
  spec.add_text(
      name='nablaengine_fixtures', data=json.dumps([f for _, f in fixtures])
  )
  return tuple(i for i, _ in fixtures)


def _xfrc_map(
    m: mujoco.MjModel, me: mujoco.MjModel, body_map: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Where each body's xfrc_applied acts on the engine: one wrench per body.

  A body that moves acts on its engine body (that of its nearest ancestor
  with one, if it was fused into it), at its COM expressed in that body's
  frame. Bodies welded to the world or a mocap body have no wrench: it does
  nothing. Returns the wrenches' bodies, their engine bodies (in order) and
  their points.
  """
  d0, d1 = mujoco.MjData(m), mujoco.MjData(me)
  # The engine model's joints have the same positions as m's (to_engine folds
  # their refs into the bodies' frames), so one qpos poses both alike.
  d0.qpos[:], d1.qpos[:] = m.qpos0, m.qpos0
  mujoco.mj_kinematics(m, d0)
  mujoco.mj_kinematics(me, d1)
  wrenches = []
  for b in range(1, m.nbody):
    if not m.body_weldid[b] or _mocap_id(m, b) >= 0:
      continue
    a = b
    while body_map[a] < 0:
      a = int(m.body_parentid[a])
    wrenches.append((int(body_map[a]), b))
  wrenches = np.array(sorted(wrenches), np.int32).reshape(-1, 2)
  engine_bodies, bodies = wrenches.T
  rot = d1.xmat[engine_bodies].reshape(-1, 3, 3)
  arm = d0.xipos[bodies] - d1.xpos[engine_bodies]
  return bodies, engine_bodies, np.einsum('bji,bj->bi', rot, arm)


def _slots(m: Any) -> int:
  """The contacts of a world that Data has room for, at least the engine's.

  m is the MjModel or the Model.
  """
  if isinstance(m, types.Model):
    return engine(m).contacts.efc_address.size
  from nablaengine.forest_engine import step as forest_step  # pylint: disable=g-import-not-at-top
  from nablaengine.model import capability  # pylint: disable=g-import-not-at-top

  if _hfields(m):
    return _TERRAIN_CONTACTS
  # (the engine's capacity for its pairs, these without the static geoms' own)
  pairs = m.npair + len(capability.filter_pairs(m))
  return forest_step.maxcon(SimpleNamespace(npair=pairs))


def _row(x: np.ndarray, fill: int = 0) -> np.ndarray:
  """x with a last row of fill."""
  pad = [(0, 1)] + [(0, 0)] * (x.ndim - 1)
  return np.pad(x, pad, constant_values=fill)


def _contacts(
    m: mujoco.MjModel, converted: _EngineModel
) -> types.ContactNabla:
  """Engine.contacts: a row per pair id of the engine's contact table, one more.

  The ids are the engine model's pairs, then in a terrain build the pairs of its
  geoms with the heightfields, whose stand-in planes' pairs have the parameters.
  The last row is of no geoms (-1): the slots without a contact.
  """
  from nablaengine import terrain  # pylint: disable=g-import-not-at-top

  me, pairs = converted.model, np.arange(converted.model.npair)
  if converted.terrain:
    config = converted.terrain[0]
    virtual = terrain.robot_terrain_geoms(me, (), config.geoms, config.floors)
    pairs = np.append(pairs, [p for _, p, _ in virtual]).astype(int)
  geom = np.stack([me.pair_geom1, me.pair_geom2], axis=1)[pairs]
  # (in the order of their types, as the engine and MuJoCo collide them)
  geom = np.take_along_axis(
      geom, np.argsort(me.geom_type[geom], axis=1, kind='stable'), axis=1
  )
  geom = _row(converted.geom_map[geom].reshape(-1, 2), -1)
  return types.ContactNabla(
      dist=None,  # (these three: the table's own)
      pos=None,
      frame=None,
      includemargin=_row(me.pair_margin[pairs]),
      friction=_row(me.pair_friction[pairs]),
      solref=_row(me.pair_solref[pairs]),
      solreffriction=_row(me.pair_solreffriction[pairs]),
      solimp=_row(me.pair_solimp[pairs]),
      geom1=geom[:, 0],
      geom2=geom[:, 1],
      geom=geom,
      dim=_row(me.pair_dim[pairs]),
      # Of the slots in Data. MJX's sensors take an address >= 0 for a contact
      # that exerts its force.
      efc_address=np.zeros(_slots(m), int),
  )


def _reads_contacts(m: mujoco.MjModel) -> bool:
  """Whether m's sensors read more of contacts than how many there are."""
  kind = types.SensorType
  forces = np.isin(m.sensor_type, [kind.FORCE, kind.TORQUE, kind.TOUCH])
  found = 1 << int(mujoco.mjtConDataField.mjCONDATA_FOUND)
  contacts = m.sensor_type == kind.CONTACT
  more = contacts & (m.sensor_intprm[:, 0] != found)
  return bool((forces | more).any())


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
  if m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC:  # (not with xfrc_applied)
    raise NotImplementedError('the elliptic friction cone on the Nabla backend')
  converted = _engine_model(m, spec)
  me = converted.model
  _check_layout(m, me)
  # The forest engine's defaults (no COM-offset body) for every model.
  engines.prefer_forest(me)
  xfrc_bodies, engine_bodies, xfrc_point = _xfrc_map(m, me, converted.body_map)
  params = None
  if xfrc_bodies.size:
    params = nabla_params.PhysicsParams(
        ('xfrc',), xfrc_bodies=tuple(engine_bodies.tolist())
    )
  # Contacts with their frames and, for sensors that read them, derivatives.
  contacts = dict(contact_forces=True, contact_frame=True)
  if _reads_contacts(m):
    contacts['contact_grad'] = True
    if (me.pair_dim[: me.npair] > 3).any():
      raise NotImplementedError(
          'sensors of contact forces with a condim above 3 on the Nabla backend'
      )
  config, terrain = converted.terrain or (None, None)
  max_rows = instance = None
  if terrain is not None:
    # Rows for every contact: the engine's default for a humanoid is fewer.
    max_rows = forest_step.rows_needed(config.maxcon, me)
    # A loaded library holds one terrain.
    instance = _digest(terrain.hf_head, terrain.hf_int, terrain.hf_data)
  build = dict(params=params, terrain=config, max_rows=max_rows)
  with _LOCK:
    info = jax_ffi.init(
        model=me, foot_pairs=[], instance=instance,
        variants=[VARIANT], **build, **contacts
    )
    if terrain is not None:
      jax_ffi.set_terrain(terrain)
  com0 = np.zeros(info['com_words'], np.float32)
  xfrc_offset = -1
  if params is not None:
    xfrc_offset = info['com_layout']['params.xfrc'][0]
    words = np.zeros((xfrc_bodies.size, 9), np.float32)
    words[:, 6:] = xfrc_point
    com0[xfrc_offset : xfrc_offset + words.size] = words.ravel()
  mocap = converted.mocap
  mocap_offset = info['com_layout']['fixtures'][0] if mocap else -1
  cull = {}
  for name in ('max_geom_pairs', 'max_contact_points'):
    limit = collision_driver._numeric(m, name)  # pylint: disable=protected-access
    cull[name] = limit if limit >= 0 else None
  rows = _contacts(m, converted)
  key = info['key'] + _digest(
      xfrc_bodies, com0, mocap, repr(cull).encode(), *jax.tree.leaves(rows)
  )
  _ENGINES.setdefault(key, Engine(
      key=key,
      info=info,
      com0=com0,
      xfrc_offset=xfrc_offset,
      xfrc_bodies=xfrc_bodies,
      xfrc_point=xfrc_point.astype(np.float32),
      mocap_offset=mocap_offset,
      mocap=mocap,
      notes=converted.notes,
      model=me,
      build=build,
      cull=cull,
      contacts=rows,
  ))
  return key


def model_impl(m: types.Model, key: str) -> types.ModelNabla:
  """The ModelNabla of the JAX model m for the engine key."""
  impl = m._impl  # pylint: disable=protected-access
  fields = {f.name: getattr(impl, f.name) for f in types.ModelJAX.fields()}
  return types.ModelNabla(**fields, nabla_key=key)


def split_contacts(d: mujoco.MjData) -> tuple[mujoco.MjData, types.Contact]:
  """A copy of d without its contacts, and these (as_nabla's).

  The engine's slots limit them, not those MJX JAX makes for the model.
  """
  names = [f.name for f in types.Contact.fields()]
  contact = {f: np.array(getattr(d.contact, f)) for f in names}
  contact['frame'] = contact['frame'].reshape(-1, 3, 3)
  d = copy.copy(d)
  d.ncon, d.nefc = 0, d.ne + d.nf + d.nl
  return d, types.Contact(**contact)


def as_nabla(
    m: Any, d: types.Data, contact: Optional[types.Contact] = None
) -> types.Data:
  """The Data d of impl JAX, of m (an MjModel or a Model), as one of impl NABLA.

  Its contacts, or contact in their place, take the engine's slots, without
  their forces, which forward and step find.
  """
  impl, n = d._impl, _slots(m)  # pylint: disable=protected-access
  if contact is None:
    contact = impl.contact
  dist = jp.where(contact.geom[:, 0] < 0, 1.0, contact.dist)
  order = jp.argsort(dist)[:n]

  def slots(x, fill=0):
    x = jp.asarray(x)[order]
    pad = [(0, n - x.shape[0])] + [(0, 0)] * (x.ndim - 1)
    return jp.pad(x, pad, constant_values=fill)

  geom = slots(contact.geom, -1).astype(jp.int32)  # (as the engine's)
  names = [f.name for f in types.Contact.fields()]
  contact = {k: slots(getattr(contact, k)) for k in names}
  contact.update(
      dist=slots(dist, 1), geom=geom, geom1=geom[:, 0], geom2=geom[:, 1],
      dim=jp.where(geom[:, 0] < 0, 0, contact['dim']).astype(jp.int32),
      efc_address=np.zeros(n, int),
  )
  contact = types.ContactNabla(**contact)
  fields = {f.name: getattr(impl, f.name) for f in types.DataJAX.fields()}
  rows = {k: x[:0] for k, x in fields.items() if k.startswith('efc_')}
  fields.update(
      rows, ne=0, nf=0, nl=0, nefc=0, ncon=n, contact=contact,
      contact_force=jp.zeros((n, 4), contact.dist.dtype),
  )
  return d.replace(_impl=types.DataNabla(**fields))
