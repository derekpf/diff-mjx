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
"""References for the Nabla tests: exact contact geometry, and MuJoCo C's step.

The distance of two convex shapes is the largest separation of their projections
on any direction: positive when apart, minus the penetration depth when they
overlap. Computed here in float64 from the shapes' support functions alone, it
judges contacts without another simulator's collision code, whose tolerances and
choice among equally deep points differ from the engine's.
"""

import copy
import ctypes
import functools
import json
import re
from typing import NamedTuple, Optional

import jax
from jax import numpy as jp
import mujoco
from mujoco.mjx._src import types
import numpy as np
from scipy import optimize
from scipy import spatial

_G = mujoco.mjtGeom
ITERATIONS = 100  # of the engine's solver: converged


class Shape(NamedTuple):
  """A convex shape: the points within radius of its core's hull.

  The core is the vertices (world), or without them an ellipsoid, a cylinder
  (size, in the frame pos, mat) or the half space below a plane.
  """

  type: int
  size: np.ndarray
  pos: np.ndarray
  mat: np.ndarray
  vertices: Optional[np.ndarray] = None
  radius: float = 0.0
  planes: Optional[np.ndarray] = None  # the core's faces: normal, offset


@functools.lru_cache(maxsize=None)
def _box_faces():
  return np.r_[np.eye(3), -np.eye(3)]


def _polytope(kind, vertices, size, pos, mat) -> Shape:
  planes = spatial.ConvexHull(vertices).equations
  return Shape(kind, size, pos, mat, vertices, 0.0, planes)


def geom_shape(m: mujoco.MjModel, d: mujoco.MjData, g: int) -> Shape:
  """Geom g at d's pose (after mj_kinematics)."""
  kind, size = int(m.geom_type[g]), m.geom_size[g].copy()
  pos, mat = d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy()
  if kind == _G.mjGEOM_SPHERE:
    return Shape(kind, size, pos, mat, pos[None], size[0])
  if kind == _G.mjGEOM_CAPSULE:
    ends = pos + np.outer([-size[1], size[1]], mat[:, 2])
    return Shape(kind, size, pos, mat, ends, size[0])
  if kind == _G.mjGEOM_BOX:
    signs = np.stack(np.meshgrid(*[[-1, 1]] * 3), -1).reshape(-1, 3)
    faces = _box_faces()
    normals = faces @ mat.T
    planes = np.c_[normals, -np.abs(faces) @ size - normals @ pos]
    return Shape(kind, size, pos, mat, pos + signs * size @ mat.T, 0.0, planes)
  if kind == _G.mjGEOM_MESH:
    i = m.geom_dataid[g]
    a = m.mesh_vertadr[i]
    vertices = m.mesh_vert[a : a + m.mesh_vertnum[i]].astype(float)
    return _polytope(kind, pos + vertices @ mat.T, size, pos, mat)
  return Shape(kind, size, pos, mat)  # plane, ellipsoid, cylinder


def prism_shapes(m: mujoco.MjModel, d: mujoco.MjData, g: int, around: Shape):
  """The prisms of heightfield g under the bounding box of a shape."""
  i = m.geom_dataid[g]
  nrow, ncol = m.hfield_nrow[i], m.hfield_ncol[i]
  sx, sy, sz, base = m.hfield_size[i]
  height = m.hfield_data[m.hfield_adr[i] :][: nrow * ncol].reshape(nrow, ncol)
  pos, mat = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
  hi, _ = support(around, mat.T)
  lo, _ = support(around, -mat.T)
  hi, lo = hi - mat.T @ pos, -lo - mat.T @ pos
  dx, dy = 2 * sx / (ncol - 1), 2 * sy / (nrow - 1)
  x = lambda c: c * dx - sx
  y = lambda r: r * dy - sy
  prisms = []
  for r in range(nrow - 1):
    if y(r) > hi[1] or y(r + 1) < lo[1]:
      continue
    for c in range(ncol - 1):
      if x(c) > hi[0] or x(c + 1) < lo[0]:
        continue
      for corners in (((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))):
        top = np.array([
            [x(c + i), y(r + j), sz * height[r + j, c + i]] for i, j in corners
        ])
        if top[:, 2].max() < lo[2]:
          continue
        bottom = np.c_[top[:, :2], np.full(3, -base)]
        prisms.append(_polytope(
            _G.mjGEOM_HFIELD, pos + np.r_[top, bottom] @ mat.T,
            np.zeros(3), pos, mat,
        ))
  return prisms


def support(s: Shape, n: np.ndarray):
  """The farthest extent of s along each direction n (k, 3), and its point."""
  if s.vertices is not None:
    x = n @ s.vertices.T
    i = x.argmax(1)
    h, p = x[np.arange(len(n)), i], s.vertices[i]
    return h + s.radius, p + s.radius * n
  local = n @ s.mat
  if s.type == _G.mjGEOM_ELLIPSOID:
    scaled = local * s.size
    norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    p = scaled * s.size / norm
  elif s.type == _G.mjGEOM_CYLINDER:
    rim = local[:, :2]
    rim = rim / np.maximum(np.linalg.norm(rim, axis=1, keepdims=True), 1e-300)
    p = np.c_[s.size[0] * rim, s.size[1] * np.sign(local[:, 2])]
  else:
    raise NotImplementedError(f'geom type {s.type}')
  return np.sum(local * p, 1) + n @ s.pos, s.pos + p @ s.mat.T


def separation(a: Shape, b: Shape, n: np.ndarray) -> np.ndarray:
  """The gap of the projections of a and then b on the directions n (k, 3)."""
  return -support(a, n)[0] - support(b, -n)[0]


def outside(s: Shape, p: np.ndarray) -> float:
  """How far the point p is outside s (negative: inside)."""
  local = s.mat.T @ (p - s.pos)
  if s.type == _G.mjGEOM_PLANE:
    return local[2]
  if s.planes is not None:
    return (s.planes[:, :3] @ p + s.planes[:, 3]).max()
  if s.type == _G.mjGEOM_CYLINDER:
    return max(np.hypot(*local[:2]) - s.size[0], abs(local[2]) - s.size[1])
  if s.type == _G.mjGEOM_ELLIPSOID:
    q = np.linalg.norm(local / s.size)  # to first order in the distance
    return (q - 1) * q / max(np.linalg.norm(local / s.size**2), 1e-300)
  a, e = s.vertices[0], s.vertices[-1] - s.vertices[0]
  t = np.clip((p - a) @ e / max(e @ e, 1e-300), 0, 1)
  return np.linalg.norm(p - a - t * e) - s.radius


@functools.lru_cache(maxsize=None)
def _sphere(n: int = 1500) -> np.ndarray:
  """n directions spread evenly."""
  z = 1 - (2 * np.arange(n) + 1) / n
  angle = np.pi * (1 + 5**0.5) * np.arange(n)
  r = np.sqrt(1 - z * z)
  return np.c_[r * np.cos(angle), r * np.sin(angle), z]


@functools.lru_cache(maxsize=None)
def _perturbations(steps: int = 34, n: int = 48) -> np.ndarray:
  rng = np.random.default_rng(0)
  scale = 0.08 * 0.65 ** np.arange(steps)
  return rng.normal(size=(steps, n, 3)) * scale[:, None, None]


def distance(a: Shape, b: Shape, hints: np.ndarray):
  """The exact signed distance of a and b, and its direction from a to b.

  Args:
    a: a shape
    b: another
    hints: (k, 3) directions to search around too

  Returns:
    the distance, and the unit direction n along which they are that far apart
  """
  if a.type == _G.mjGEOM_PLANE:
    n = a.mat[:, 2]
    return -support(b, -n[None])[0][0] - n @ a.pos, n
  starts = [_sphere(), hints]
  for s, sign in ((a, 1), (b, -1)):
    if s.planes is not None:
      starts.append(sign * s.planes[:, :3])
  n = np.concatenate(starts)
  value = separation(a, b, n)
  keep = np.argsort(-value)[:6]
  n, value = n[keep], value[keep]
  for noise in _perturbations():
    trial = n[:, None] + noise
    trial /= np.linalg.norm(trial, axis=-1, keepdims=True)
    v = separation(a, b, trial.reshape(-1, 3)).reshape(len(n), -1)
    i = v.argmax(1)
    better = v[np.arange(len(n)), i] > value
    n = np.where(better[:, None], trial[np.arange(len(n)), i], n)
    value = np.maximum(value, v[np.arange(len(n)), i])
  i = value.argmax()
  return value[i], n[i]


def overlap(a: Shape, b: Shape) -> bool:
  """Whether a and b overlap: no direction separates them."""
  if a.type == _G.mjGEOM_PLANE:
    return distance(a, b, None)[0] < 0
  e = b.pos - a.pos
  if (separation(a, b, np.r_[_sphere(), e[None] / np.linalg.norm(e)]) > 0).any():
    return False
  return distance(a, b, np.zeros((0, 3)))[0] < 0


def contact_errors(a: Shape, b: Shape, contacts: np.ndarray):
  """How far the contacts (dist, normal from a to b, pos) of a and b are off.

  Args:
    a: a shape
    b: another
    contacts: (k, 7) at least one contact

  Returns:
    a dict of lengths: 'dist', the closest contact's distance less the exact
    one; 'normal', how much farther apart than along its normal the shapes are
    along the exact one; 'point', the most that a contact's surface points are
    outside their shapes
  """
  exact = distance(a, b, contacts[:, 1:4])
  errors = [_errors(a, b, c, *exact) for c in contacts]
  closest = errors[contacts[:, 0].argmin()]
  return {**closest, 'point': max(e['point'] for e in errors)}


def _errors(a: Shape, b: Shape, contact: np.ndarray, exact: float, n):
  """contact_errors of one contact, given distance's result."""
  dist, normal, pos = contact[0], contact[1:4], contact[4:7]
  if a.type == _G.mjGEOM_PLANE:
    along = exact - (1 - normal @ n)
  else:
    along = separation(a, b, normal[None])[0]
  half = dist / 2 * normal
  return dict(
      dist=abs(dist - exact), normal=max(exact - along, 0.0),
      point=max(outside(a, pos - half), outside(b, pos + half), 0.0),
  )


class Rows(NamedTuple):
  """The engine's contacts of one world."""

  geoms: np.ndarray  # (k, 2), of the engine's model; -1: the heightfields
  pair: np.ndarray  # (k,)
  contacts: np.ndarray  # (k, 7): distance, normal, position


class Reference:
  """MuJoCo C and exact geometry on the model of an engine.

  Attributes:
    me: the engine's MjModel, C's solver run to convergence
    geoms: (pairs, 2) the geoms of the engine's pairs; -1: the heightfields
    floors: the planes of the model that stand for the heightfields
    parameters: per pair, the pair of the model with its contact parameters
  """

  def __init__(self, model: mujoco.MjModel, info, build=None, cull=None):
    """The reference of the library jax_ffi.init(model, **build) returned info
    for, and of its softened adjoint with the culling limits cull."""
    from nablaengine.g1_engine import contact_forces  # pylint: disable=g-import-not-at-top

    self.model, self.info = model, info
    self.build, self.cull = build or {}, cull or {}
    self.me = tight(model)
    terrain = self.build.get('terrain')
    self.geoms = contact_forces.pair_geoms(model, terrain=terrain)
    self.floors = [model.geom(f).id for f in terrain.floors] if terrain else []
    self.parameters = np.arange(len(self.geoms))
    for p, (a, b) in enumerate(self.geoms):
      if a < 0:
        self.parameters[p] = next(
            q for q, pair in enumerate(self.geoms[: model.npair])
            if b in pair and set(pair) & set(self.floors)
        )

  @functools.cached_property
  def adjoint(self):
    """The softened adjoint with precontact rows."""
    from nablaengine import soft_adjoint  # pylint: disable=g-import-not-at-top

    return soft_adjoint.SoftAdjoint(
        self.model, precontact=True, **self.build, **self.cull
    )

  def select(self):
    from nablaengine import jax_ffi  # pylint: disable=g-import-not-at-top

    jax_ffi.select(self.info['key'])

  def forward(self, qpos, qvel, ctrl, com):
    """One substep: qvel', each world's Rows, and the tape."""
    from nablaengine import jax_ffi  # pylint: disable=g-import-not-at-top

    self.select()
    qpos, qvel, ctrl, com = (
        jp.asarray(x, jp.float32) for x in (qpos, qvel, ctrl, com)
    )
    out = jax_ffi.forward(
        qpos, qvel, jp.zeros_like(qvel), ctrl, jp.ones(len(qpos)), com,
        iterations=ITERATIONS, substeps=1, contacts=True, tape=True,
    )
    table = jax.tree.map(np.asarray, jax_ffi.contact_table(out[4]))
    rows = []
    for w, valid in enumerate(table['valid']):
      pair = table['pair'][w][valid]
      columns = [table[k][w][valid] for k in ('dist', 'normal', 'pos')]
      rows.append(Rows(
          self.geoms[pair], pair, np.c_[tuple(columns)].astype(float)
      ))
    return np.asarray(out[1]), rows, out[5]

  def precontact(self, tape, com, solimp) -> list[Rows]:
    """Each world's precontact rows, of distances up to solimp's width."""
    from nablaengine import soft_adjoint  # pylint: disable=g-import-not-at-top
    from nablaengine.forest_engine import soft_adjoint as layout  # pylint: disable=g-import-not-at-top

    self.select()
    model, nw = self.model, len(tape)
    soft = soft_adjoint.softening(precontact_solimp=np.float32(solimp))
    zeros = lambda n: jp.zeros((nw, n), jp.float32)
    self.adjoint.backward(  # (uploads the constants)
        tape, jp.ones(nw), com, zeros(model.nq), zeros(model.nv), soft,
        substeps=1,
    )[0].block_until_ready()
    units, _, _ = soft_adjoint.library_sources(
        model, com_body=self.info['com_body'], precontact=True,
        **self.build, **self.cull,
    )
    words = int(re.search(r'PRE_WORDS (\d+)', units['dk_ffi.cu']).group(1))
    # the pass that backward runs first, its table kept
    lib = self.adjoint._lib  # pylint: disable=protected-access
    lib.pre_scratch.restype = ctypes.c_size_t
    scratch = jp.zeros(lib.pre_scratch(ctypes.c_size_t(nw)) // 4 + 1)
    soft, table = jp.tile(soft, (nw, 1)), jp.zeros((nw, words), jp.float32)
    args = [
        ctypes.c_void_p(x.block_until_ready().unsafe_buffer_pointer())
        for x in (tape, com, soft, table, scratch)
    ]
    status = lib.pre_launch(None, nw, 1, *args)
    status = status or ctypes.CDLL('libcuda.so.1').cuCtxSynchronize()
    if status:
      raise RuntimeError(f'k_precontact: {status}')
    out = []
    for world in np.asarray(jp.array(table, copy=True)):
      n = int(world[:1].view(np.int32)[0])
      row = world[layout.HEAD_WORDS :][: n * layout.ROW_WORDS]
      row = row.reshape(n, layout.ROW_WORDS)
      pair = row[:, 0].copy().view(np.int32)
      dist = row[:, 1] + solimp[2] + model.pair_margin[pair]
      contacts = np.c_[dist, row[:, 5:8], row[:, 2:5]].astype(float)
      out.append(Rows(self.geoms[pair], pair, contacts))
    return out

  def data(self, qpos, qvel, ctrl) -> mujoco.MjData:
    """A state, as the engine's float32, on its model."""
    d = mujoco.MjData(self.me)
    for name, x in (('qpos', qpos), ('qvel', qvel), ('ctrl', ctrl)):
      getattr(d, name)[:] = np.asarray(x, np.float32)
    return d

  def shapes(self, d):
    """The shapes of the engine model's geoms at d; None: not convex."""
    kinds = d.model.geom_type
    return [
        None if kind == _G.mjGEOM_HFIELD else geom_shape(d.model, d, g)
        for g, kind in enumerate(kinds)
    ]

  def judge(self, d, rows: Rows, width: float = 0.0):
    """The errors of one world's rows by exact geometry.

    Args:
      d: the world's state on the engine's model
      rows: its contacts or precontact rows
      width: of precontact, whose rows are only the separated ones; 0: contacts

    Returns:
      a list of (geoms, errors): contact_errors' per pair, or {'missing': how
      far within reach a pair without a row is}. Heightfield contacts are left
      out, as are precontact rows that the engine may have culled.
    """
    mujoco.mj_kinematics(d.model, d)
    shapes = self.shapes(d)
    out = []
    for p, (a, b) in enumerate(self.geoms):
      contacts = rows.contacts[rows.pair == p]
      if a < 0 or a in self.floors:
        continue
      if len(contacts):
        errors = contact_errors(shapes[a], shapes[b], contacts)
        if width and overlap(shapes[a], shapes[b]):
          errors = {'point': errors['point']}
        out.append(((a, b), errors))
      elif not (width and any(x is not None for x in self.cull.values())):
        gap = np.linalg.norm(shapes[a].pos - shapes[b].pos)
        radii = self.me.geom_rbound[[a, b]]
        if radii.all() and gap > radii.sum() + width:
          continue
        if overlap(shapes[a], shapes[b]):
          missing = 0 if width else -self._distance(shapes, a, b)
        else:
          missing = width - self._distance(shapes, a, b) if width else 0
        if missing > 1e-5:  # (float32)
          out.append(((a, b), {'missing': missing}))
    return out

  def _distance(self, shapes, a: int, b: int) -> float:
    return distance(shapes[a], shapes[b], np.zeros((0, 3)))[0]

  def mujoco_rows(self, d, width: float = 0.0) -> Rows:
    """The contacts of MuJoCo's collision with the model's own options, of
    distances up to the margins and width."""
    m = copy.copy(self.model)
    m.pair_margin[:] += width
    d1 = mujoco.MjData(m)
    d1.qpos[:] = d.qpos
    mujoco.mj_kinematics(m, d1)
    mujoco.mj_comPos(m, d1)
    mujoco.mj_collision(m, d1)
    pairs = {tuple(g): p for p, g in enumerate(self.geoms)}
    pair, contacts = [], []
    for c in d1.contact:
      g, sign = tuple(c.geom), 1
      if g not in pairs:
        g, sign = g[::-1], -1
      if g in pairs:
        pair.append(pairs[g])
        contacts.append([c.dist, *(sign * c.frame[:3]), *c.pos])
    pair = np.array(pair, int)
    return Rows(self.geoms[pair], pair, np.array(contacts).reshape(-1, 7))

  def step_with(self, d, rows: Rows) -> np.ndarray:
    """C's qvel after a step from d with the engine's contacts for its own."""
    m = d.model
    mujoco.mj_fwdPosition(m, d)
    d.ncon = 0
    for pair, row in zip(rows.pair, rows.contacts):
      p = self.parameters[pair]
      a, b = self.geoms[p]
      axis = np.zeros(3)
      if (m.geom_type[a], m.geom_type[b]) == (_G.mjGEOM_PLANE, _G.mjGEOM_CAPSULE):
        axis = d.geom_xmat[b].reshape(3, 3)[:, 2]
      c = mujoco.MjContact()
      c.dist, c.pos[:], c.frame[:] = row[0], row[4:7], _frame(row[1:4], axis)
      c.dim, c.geom[:] = m.pair_dim[p], (a, b)
      c.geom1, c.geom2 = a, b
      c.flex[:], c.elem[:], c.vert[:] = -1, -1, -1
      c.includemargin = m.pair_margin[p] - m.pair_gap[p]
      c.friction[:], c.solref[:] = m.pair_friction[p], m.pair_solref[p]
      c.solreffriction[:] = m.pair_solreffriction[p]
      c.solimp[:] = m.pair_solimp[p]
      mujoco.mj_addContact(m, d, c)
    mujoco.mj_makeConstraint(m, d)
    self._reweight(m, d)
    mujoco.mj_projectConstraint(m, d)
    mujoco.mj_fwdVelocity(m, d)
    mujoco.mj_fwdActuation(m, d)
    mujoco.mj_fwdAcceleration(m, d)
    mujoco.mj_fwdConstraint(m, d)
    if m.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER:
      mujoco.mj_Euler(m, d)
    else:
      mujoco.mj_implicit(m, d)
    return d.qvel.copy()


  def _reweight(self, m, d):
    """Gives d's rows the inverse weights of the bodies fused away, which the
    engine keeps in custom numerics that C does not read."""
    from nablaengine.forest_engine import equality  # pylint: disable=g-import-not-at-top
    from nablaengine.model import invweight  # pylint: disable=g-import-not-at-top

    def scale(rows, weight, c_weight):
      if weight != c_weight:
        d.efc_R[rows] *= weight / c_weight
        d.efc_D[rows] = 1 / d.efc_R[rows]

    body = m.body_invweight0[:, 0]
    weights = invweight.geom_values(m)
    if weights is not None:
      for c in d.contact:
        rows = c.efc_address + np.arange(2 * (c.dim - 1))
        if m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC:
          rows = rows[: c.dim]
        if c.efc_address >= 0:
          scale(rows, weights[c.geom].sum(), body[m.geom_bodyid[c.geom]].sum())
    is_equality = d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    for c in equality.connects(m):
      rows = np.flatnonzero(is_equality & (d.efc_id == c['e']))
      scale(rows, c['invw'], body[c['b1']] + body[c['b2']])


class ModelReference(Reference):
  """The reference of a Nabla Model, for the states of a batched Data.

  Attributes:
    mx: the Model, its solver run to convergence
    m: the MjModel it was put from, C's solver run to convergence
  """

  def __init__(self, m: mujoco.MjModel, mx: types.Model):
    from mujoco.mjx.nabla import io  # pylint: disable=g-import-not-at-top

    engine = io.engine(mx)
    super().__init__(engine.model, engine.info, engine.build, engine.cull)
    self.engine, self.m = engine, tight(m)
    self.mx = mx.replace(opt=mx.opt.replace(iterations=ITERATIONS))

  def inputs(self, dx):
    """forward's arguments at the Data dx."""
    from mujoco.mjx.nabla import forward  # pylint: disable=g-import-not-at-top

    com = jax.vmap(lambda d: forward._com(self.engine, d))(dx)  # pylint: disable=protected-access
    return dx.qpos, dx.qvel, dx.ctrl, com

  def model_data(self, dx, w: int) -> mujoco.MjData:
    """World w's state on m."""
    d = mujoco.MjData(self.m)
    fields = ('qpos', 'qvel', 'ctrl', 'mocap_pos', 'mocap_quat', 'xfrc_applied')
    for f in fields:
      getattr(d, f)[:] = np.asarray(getattr(dx, f)[w], np.float32)
    return d

  def _applied(self, dx, w: int) -> np.ndarray:
    """World w's xfrc_applied as forces on the dofs."""
    d, force = self.model_data(dx, w), np.zeros(self.m.nv)
    mujoco.mj_kinematics(self.m, d)
    mujoco.mj_comPos(self.m, d)
    for b, f in enumerate(d.xfrc_applied):
      mujoco.mj_applyFT(self.m, d, f[:3], f[3:], d.xipos[b], b, force)
    return force

  def engine_data(self, dx, w: int) -> mujoco.MjData:
    """World w's state on the engine's model, its mocap fixtures in place."""
    d0 = self.data(dx.qpos[w], dx.qvel[w], dx.ctrl[w])
    d0.qfrc_applied[:] = self._applied(dx, w)
    if not self.engine.mocap:
      return d0
    me = copy.copy(self.me)
    text = mujoco.mj_name2id(
        me, mujoco.mjtObj.mjOBJ_TEXT, 'nablaengine_fixtures'
    )
    start = me.text_adr[text]
    text = me.text_data[start : start + me.text_size[text]].rstrip(b'\0')
    for fixture, i in zip(json.loads(text), self.engine.mocap):
      pos, quat = (
          np.asarray(x[w, i], float) for x in (dx.mocap_pos, dx.mocap_quat)
      )
      quat = quat / np.linalg.norm(quat)
      for name in fixture['geoms']:  # (the world's, posed in the fixture)
        g = me.geom(name)
        mujoco.mju_rotVecQuat(g.pos, g.pos.copy(), quat)
        g.pos += pos
        mujoco.mju_mulQuat(g.quat, quat, g.quat.copy())
        g.sameframe = 0  # (its body's frame, before)
    d = mujoco.MjData(me)
    d.qpos[:], d.qvel[:], d.ctrl[:] = d0.qpos, d0.qvel, d0.ctrl
    d.qfrc_applied[:] = d0.qfrc_applied
    return d

  def judge_heightfields(self, d, rows: Rows):
    """judge's list for the contacts with m's heightfields, one per prism that
    a geom overlaps; {'extra': 1} for a contact beyond them."""
    dm = mujoco.MjData(self.m)
    mujoco.mj_kinematics(self.m, dm)
    mujoco.mj_kinematics(self.me, d)
    fields = np.flatnonzero(self.m.geom_type == _G.mjGEOM_HFIELD)
    out = []
    for p, (a, g) in enumerate(self.geoms):
      if a >= 0:
        continue
      shape = geom_shape(self.me, d, g)
      prisms = sum((prism_shapes(self.m, dm, f, shape) for f in fields), [])
      prisms = [prism for prism in prisms if overlap(prism, shape)]
      contacts = rows.contacts[rows.pair == p]
      exact = [distance(prism, shape, contacts[:, 1:4]) for prism in prisms]
      errors = [
          [_errors(prism, shape, c, *e) for c in contacts]
          for prism, e in zip(prisms, exact)
      ]
      cost = [[sum(e.values()) for e in row] for row in errors]
      cost = np.reshape(cost, (len(prisms), len(contacts)))
      match = dict(zip(*optimize.linear_sum_assignment(cost)))
      for k, e in enumerate(exact):
        found = errors[k][match[k]] if k in match else {'missing': -e[0]}
        out.append(((a, g), found))
      out += [((a, g), {'extra': 1.0})] * (len(contacts) - len(match))
    return out

  def vjp(self, dx, wq, wv, ws=None):
    """The gradients of wq . qpos' + wv . qvel' + ws . sensordata by the
    position's tangent, qvel and ctrl, of one step of each world: (n, 2 nv +
    nu)."""
    from mujoco.mjx.nabla import forward  # pylint: disable=g-import-not-at-top

    def loss(x, d):
      d = d.replace(qpos=x[0], qvel=x[1], ctrl=x[2])
      d = forward.step(self.mx, d)
      value = wq @ d.qpos + wv @ d.qvel
      return value if ws is None else value + ws @ d.sensordata

    grad = jax.jit(jax.vmap(jax.grad(loss)))
    gq, gv, gu = map(np.asarray, grad((dx.qpos, dx.qvel, dx.ctrl), dx))
    gq = tangent(self.m, np.asarray(dx.qpos, float), gq)
    return np.concatenate([gq, gv, gu], 1)


def differences(
    m, d0: mujoco.MjData, wq, wv, eps: float, ws=None
) -> np.ndarray:
  """vjp's gradients at d0 by differences of C's step: (3, 2 nv + nu), the
  backward, central and forward ones."""
  d = mujoco.MjData(m)

  def value(x):
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = d0.qpos, d0.qvel + x[m.nv : 2 * m.nv]
    d.ctrl[:] = d0.ctrl + x[2 * m.nv :]
    d.mocap_pos[:], d.mocap_quat[:] = d0.mocap_pos, d0.mocap_quat
    d.xfrc_applied[:] = d0.xfrc_applied
    mujoco.mj_integratePos(m, d.qpos, x[: m.nv], 1.0)
    mujoco.mj_step(m, d)
    value = wq @ d.qpos + wv @ d.qvel
    return value if ws is None else value + ws @ d.sensordata

  steps = eps * np.eye(2 * m.nv + m.nu)
  at = value(np.zeros(len(steps)))
  hi, lo = (np.array([value(s * x) for x in steps]) for s in (1, -1))
  return np.stack([at - lo, (hi - lo) / 2, hi - at]) / eps


def gradient_errors(m, d0: mujoco.MjData, wq, wv, grad: np.ndarray, ws=None):
  """The errors of a gradient of vjp's at d0 by differences.

  Where the step has a kink at d0 (a control at the end of its range, a joint
  at its limit), any slope between the two sides' is right.

  Returns:
    the errors relative to the norm of the derivatives by qpos, qvel or ctrl
    that each is one of, and the same of the differences themselves: (2, 2 nv +
    nu). The first mean nothing where the second are not small.
  """
  fine, coarse = (
      differences(m, d0, wq, wv, eps, ws) for eps in (1e-6, 1e-5)
  )
  jump, jump_coarse = np.ptp(fine, axis=0), np.ptp(coarse, axis=0)
  scale = np.zeros(len(grad))
  for part in np.split(np.arange(len(grad)), [m.nv, 2 * m.nv]):
    scale[part] = np.linalg.norm(fine[1, part]) + 1e-6
  kink = (jump > 1e-4 * scale) & (jump_coarse < 2 * jump)
  spread = np.where(
      kink, np.abs(fine - coarse).max(0), np.abs(fine - coarse)[1]
  )
  low, high = np.where(kink, [fine.min(0), fine.max(0)], fine[1])
  error = np.maximum(np.maximum(low - grad, grad - high), 0)
  return np.stack([error, spread]) / scale


def tangent(m: mujoco.MjModel, qpos: np.ndarray, grad: np.ndarray):
  """(n, nq) gradients by qpos as (n, nv) by mj_integratePos's velocity."""
  out = np.zeros((len(qpos), m.nv))
  for j in range(m.njnt):
    q, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
    kind = m.jnt_type[j]
    if kind == mujoco.mjtJoint.mjJNT_FREE:
      out[:, v : v + 3] = grad[:, q : q + 3]
      q, v = q + 3, v + 3
    elif kind != mujoco.mjtJoint.mjJNT_BALL:
      out[:, v] = grad[:, q]
      continue
    a, x, y, z = qpos[:, q : q + 4].T
    columns = np.array([[-x, a, z, -y], [-y, -z, a, x], [-z, y, -x, a]]) / 2
    out[:, v : v + 3] = np.einsum('ijn,nj->ni', columns, grad[:, q : q + 4])
  return out


def _frame(n: np.ndarray, axis: np.ndarray) -> np.ndarray:
  """A contact frame of normal n, as mju_makeFrame's: the first tangent along
  axis, or where that is close to n, along y or z."""
  y = axis - n * (n @ axis)
  if np.linalg.norm(y) < 0.5:
    y = np.eye(3)[1 if -0.5 < n[1] < 0.5 else 2]
    y = y - n * (n @ y)
  y /= np.linalg.norm(y)
  return np.r_[n, y, np.cross(n, y)]


def tight(m: mujoco.MjModel) -> mujoco.MjModel:
  """m with C's solver and collision run to convergence."""
  m = copy.copy(m)
  m.opt.iterations, m.opt.tolerance = 200, 0.0
  m.opt.ls_iterations, m.opt.ls_tolerance = 100, 1e-10
  m.opt.ccd_iterations, m.opt.ccd_tolerance = 500, 1e-12
  m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
  m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_WARMSTART
  return m
