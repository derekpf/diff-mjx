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
"""NablaEngine's contacts in random poses against exact geometry.

Every shape pair, touching, deep, aligned and nearly aligned: the contacts, the
precontact rows, and the step's gradient through them.
"""

import collections
from concurrent import futures
import copy

from absl.testing import absltest
import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import mujoco.mjx.nabla as mjxn
from mujoco.mjx.nabla import io
from mujoco.mjx.nabla import test_util
import numpy as np

_SIZES = {
    'sphere': '.05',
    'capsule': '.03 .06',
    'ellipsoid': '.05 .035 .025',
    'cylinder': '.04 .05',
    'box': '.05 .04 .03',
    'mesh': '',
}
_KINDS = list(_SIZES)
# Pairs that go through the iterative convex search (GJK and EPA, as in MuJoCo
# and MuJoCo Warp, which share its rare failures); the others are closed form.
_CONVEX = {('ellipsoid', k) for k in _KINDS} | {('mesh', k) for k in _KINDS}
_CONVEX |= {('cylinder', k) for k in ('capsule', 'cylinder', 'box')}
_CONVEX |= {('box', 'box'), ('capsule', 'box')}
# The scenes: the shapes of the bodies a, and of the bodies b that they meet.
# (Two, as the softened adjoint takes 64 dofs; together every pair of shapes.)
_ROUND = (_KINDS[:3], _KINDS)
_FLAT = (_KINDS[3:], _KINDS[3:])


def _pairs_model(first, second) -> mujoco.MjModel:
  """Free bodies: each a (first) meets every b (second) and the floor."""
  hull = np.random.default_rng(0).normal(size=(14, 3))
  hull *= np.array([0.05, 0.04, 0.035]) / np.linalg.norm(
      hull, axis=1, keepdims=True
  )
  bodies = pairs = ''
  for name in [f'a{k}' for k in first] + [f'b{k}' for k in second]:
    size = _SIZES[name[1:]]
    shape = f'size="{size}"' if size else 'mesh="hull"'
    bodies += (
        f'<body name="{name}"><freejoint/><geom name="{name}" '
        f'type="{name[1:]}" {shape} mass=".3"/></body>'
    )
  for a in first:
    pairs += f'<pair geom1="floor" geom2="a{a}"/>'
    pairs += ''.join(f'<pair geom1="a{a}" geom2="b{b}"/>' for b in second)
  return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option gravity="0 0 0" timestep=".002"/>
      <default><geom contype="0" conaffinity="0"/></default>
      <asset><mesh name="hull" vertex="{' '.join(map(str, hull.ravel()))}"/>
      </asset>
      <worldbody><geom name="floor" type="plane" size="0 0 1"/>{bodies}
      </worldbody>
      <contact>{pairs}</contact>
    </mujoco>""")


def _quat(rng):
  q = rng.normal(size=4)
  return q / np.linalg.norm(q)


def _pose(m, d, rng, scene, apart: bool):
  """Couples each a with a b, 0.1 mm to 3 cm deep or (apart) up to 2 cm apart."""
  first, second = scene
  aligned = rng.integers(3)  # no, exactly, nearly: parallel axes and faces
  for i, j in enumerate(rng.permutation(len(second))):
    qa, qb = _quat(rng), _quat(rng)
    if aligned:
      turn = np.array([0.5] * 4) if rng.random() < 0.5 else np.eye(4)[0]
      mujoco.mju_mulQuat(qb, qa, turn)
      if aligned == 2:
        qb += rng.normal(size=4) * 10 ** rng.uniform(-5, -2)
        qb /= np.linalg.norm(qb)
    pos = np.array([0.5 * (i % 3) - 0.5, 0.5 * (i // 3), 0.5])
    b = m.geom(f'b{second[j]}').id
    adr = m.jnt_qposadr[m.body_jntadr[m.geom_bodyid[b]]]
    if i >= len(first):  # a b without an a
      d.qpos[adr : adr + 7] = [*pos, *qb]
      continue
    if rng.random() < 0.2:
      pos[2] = rng.uniform(0.02, 0.07)  # on the floor
    a = m.geom(f'a{first[i]}').id
    for g, q in ((a, qa), (b, qb)):
      start = m.jnt_qposadr[m.body_jntadr[m.geom_bodyid[g]]]
      d.qpos[start : start + 7] = [*pos, *q]
    mujoco.mj_kinematics(m, d)
    if aligned:
      n = d.geom_xmat[a].reshape(3, 3)[:, rng.integers(3)] * rng.choice([-1, 1])
    else:
      n = rng.normal(size=3)
      n /= np.linalg.norm(n)
    shapes = [test_util.geom_shape(m, d, g) for g in (a, b)]
    gap = 10 ** rng.uniform(-4, -1.7) if apart else -(10 ** rng.uniform(-4, -1.5))
    slide = rng.normal(size=3) * 0.015
    slide -= n * (slide @ n)
    gap -= test_util.separation(*shapes, n[None])[0]
    d.qpos[adr : adr + 3] += slide + n * gap


def _states(m, scene, seed, n, apart=False) -> np.ndarray:
  rng = np.random.default_rng(seed)
  d = mujoco.MjData(m)
  qpos = []
  for _ in range(n):
    _pose(m, d, rng, scene, apart)
    qpos.append(d.qpos.copy())
  return np.array(qpos, np.float32)


def _parallel(fn, n):
  with futures.ThreadPoolExecutor(8) as pool:
    return list(pool.map(fn, range(n)))


@absltest.skipIf(
    not mjxn.NABLA_INSTALLED or not jax.devices()[0].platform == 'gpu',
    'needs nablaengine and a CUDA GPU',
)
class RoundTest(absltest.TestCase):
  """Spheres, capsules and ellipsoids against every shape."""

  SCENE = _ROUND

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    from nablaengine import engines  # pylint: disable=g-import-not-at-top
    from nablaengine import jax_ffi  # pylint: disable=g-import-not-at-top

    cls.m = _pairs_model(*cls.SCENE)
    engines.prefer_forest(cls.m)
    info = jax_ffi.init(model=cls.m, foot_pairs=[], variants=[io.VARIANT])
    cls.ref = test_util.Reference(cls.m, info)

  def _forward(self, qpos, qvel=None):
    n = len(qpos)
    qvel = np.zeros((n, self.m.nv)) if qvel is None else qvel
    com = jp.zeros((n, self.ref.info['com_words']), jp.float32)
    return *self.ref.forward(qpos, qvel, np.zeros((n, 0)), com), com

  def _check(self, qpos, rows, width=0.0):
    """The rows' distances, normals and points are exact, to 20 um.

    A few of the pairs that need the iterative search may be farther off than
    MuJoCo's contacts, which are in float64. width: the rows are precontact's.
    """
    m, zero = self.m, np.zeros(self.m.nv)

    def judge(w):
      d = self.ref.data(qpos[w], zero, [])
      reference = self.ref.mujoco_rows(d, width)
      theirs = dict(self.ref.judge(d, reference, width))
      ours = self.ref.judge(d, rows[w], width)
      if not width:  # as many as MuJoCo's: two between parallel capsules
        capsules = lambda g: (m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE).all()
        found, count = (
            collections.Counter(
                tuple(g) for g, c in zip(r.geoms, r.contacts)
                if capsules(g) and c[0] < depth
            ) for r, depth in ((rows[w], 0), (reference, -1e-5))
        )
        self.assertLessEqual(count, found)
      return [(g, e, max(theirs.get(g, {'': 0.0}).values())) for g, e in ours]

    errors = collections.defaultdict(list)
    kind = lambda g: mujoco.mjtGeom(self.m.geom_type[g]).name[7:].lower()
    for world in _parallel(judge, len(qpos)):
      for (a, b), ours, theirs in world:
        errors[kind(a), kind(b)].append((ours, theirs))
    self.assertLen(  # and every pair of shapes was there
        errors,
        len({frozenset((a, b)) for a in self.SCENE[0] for b in self.SCENE[1]})
        + len(self.SCENE[0]),
    )
    for kinds, found in errors.items():
      worst = {
          k: float(max(e.get(k, 0.0) for e, _ in found))
          for k in ('missing', 'dist', 'normal', 'point')
      }
      off = [max(e.values()) > 2e-5 for e, _ in found]
      worse = sum(
          o and max(e.values()) > 3 * c for o, (e, c) in zip(off, found)
      )
      msg = f'{kinds}: {sum(off)}, {worse} of {len(found)} off, worst {worst}'
      with self.subTest(kinds):
        self.assertGreater(len(found), 20, msg)
        convex = kinds in _CONVEX or kinds[::-1] in _CONVEX
        share = 0.2 if kinds == ('box', 'box') else 0.1 if convex else 0
        self.assertLessEqual(worse, share * len(found), msg)

  def test_contacts(self):
    """Overlapping shapes have a contact, at their exact distance."""
    qpos = _states(self.m, self.SCENE, 0, 768)
    _, rows, _, _ = self._forward(qpos)
    self._check(qpos, rows)

  def test_step_and_gradient(self):
    """A step through the contacts, and its gradient, are MuJoCo C's.

    The step is compared with C's from the engine's own contacts, all worlds;
    the gradient with central differences of C's, for the couples whose contacts
    are alike and where the differences converge.
    """
    from nablaengine import jax_ffi  # pylint: disable=g-import-not-at-top

    m, me, n = self.m, self.ref.me, 192
    rng = np.random.default_rng(3)
    qpos = _states(m, self.SCENE, 3, n)
    qvel = rng.normal(size=(n, m.nv)) * 0.1
    new, rows, tape, com = self._forward(qpos, qvel)
    data = [self.ref.data(qpos[w], qvel[w], []) for w in range(n)]
    ours = _parallel(lambda w: self.ref.step_with(copy.copy(data[w]), rows[w]), n)
    scale = 1 + np.abs(ours).max(1, keepdims=True)
    np.testing.assert_allclose(new / scale, ours / scale, 0, 1e-5)

    wq, wv = rng.normal(size=m.nq), rng.normal(size=m.nv)
    tile = lambda x: jp.asarray(np.tile(x, (n, 1)), jp.float32)
    self.ref.select()
    gq, gv = jax_ffi.backward(
        tape, jp.ones(n), com, tile(wq), tile(wv), substeps=1, **io.ADJOINT
    )[:2]
    grad = np.c_[test_util.tangent(m, qpos.astype(float), np.asarray(gq)), gv]
    exact, near = (
        _parallel(lambda w: test_util.differences(me, data[w], wq, wv, eps)[1], n)  # pylint: disable=cell-var-from-loop
        for eps in (1e-6, 1e-5)
    )

    def step(w):
      d = copy.copy(data[w])
      mujoco.mj_step(me, d)
      return d.qvel

    plain = _parallel(step, n)
    # each body's dofs, and those of the body it touches
    errors = collections.defaultdict(list)
    for w in range(n):
      for (a, b) in {tuple(g) for g in rows[w].geoms}:
        bodies = [m.geom_bodyid[g] for g in (a, b) if m.geom_bodyid[g]]
        touching = [set(g) for g in rows[w].geoms if {a, b} & (set(g) - {0})]
        if any(g != {a, b} for g in touching):
          continue  # in contact with the floor too
        dofs = np.concatenate([
            m.body_dofadr[body] + np.arange(6) for body in bodies
        ])
        alike = np.abs(plain[w] - new[w])[dofs].max() < 1e-4
        both = np.r_[dofs, m.nv + dofs]
        size = np.linalg.norm(exact[w][both])
        converged = np.linalg.norm((exact[w] - near[w])[both]) < 1e-3 * size
        if alike and converged:
          kinds = tuple(
              mujoco.mjtGeom(m.geom_type[g]).name[7:].lower() for g in (a, b)
          )
          errors[kinds].append(
              np.linalg.norm((grad[w] - exact[w])[both]) / size
          )
    self.assertGreater(len(errors), 7)
    for kinds, found in errors.items():
      msg = f'{kinds}: {len(found)}, median {np.median(found)}, {max(found)}'
      with self.subTest(kinds):
        convex = kinds in _CONVEX or kinds[::-1] in _CONVEX
        self.assertLess(np.median(found) if convex else max(found), 1e-2, msg)

  def test_precontact_rows(self):
    """Precontact rows are at the exact distance too, touching or apart."""
    qpos = np.concatenate([
        _states(self.m, self.SCENE, 1, 512, apart=True),
        _states(self.m, self.SCENE, 2, 256),
    ])
    _, _, tape, com = self._forward(qpos)
    rows = self.ref.precontact(tape, com, (0.9, 0.95, 0.02, 0.5, 2.0))
    self._check(qpos, rows, width=0.02)


class FlatTest(RoundTest):
  """Cylinders, boxes and meshes against each other."""

  SCENE = _FLAT


_TERRAIN_XML = """
<mujoco>
  <option gravity="0 0 0" timestep=".002"/>
  <asset><hfield name="hf" nrow="24" ncol="21" size=".6 .7 .08 .1"/></asset>
  <default><geom contype="2" conaffinity="1" mass=".3"/></default>
  <worldbody>
    <geom name="floor" type="hfield" hfield="hf" contype="1" conaffinity="2"/>
    <body><freejoint/><geom type="sphere" size=".04"/></body>
    <body><freejoint/><geom type="capsule" size=".03 .06"/></body>
    <body><freejoint/><geom type="box" size=".06 .04 .02"/></body>
  </worldbody>
</mujoco>"""


@absltest.skipIf(
    not mjxn.NABLA_INSTALLED or not jax.devices()[0].platform == 'gpu',
    'needs nablaengine and a CUDA GPU',
)
class HeightfieldTest(absltest.TestCase):

  def test_contacts(self):
    """A contact for each prism that a geom overlaps, at the exact distance."""
    spec = mujoco.MjSpec.from_string(_TERRAIN_XML)
    m = spec.compile()
    rng = np.random.default_rng(0)
    heights = rng.random(m.hfield_data.shape)
    heights[rng.random(heights.shape) < 0.3] = 0.5  # flat parts, and walls
    heights[:2] = 0, 1  # (the range that compilation scales them to)
    m.hfield_data[:] = heights
    ref = test_util.ModelReference(m, mjx.put_model(m, impl='nabla', spec=spec))
    d, n = mujoco.MjData(m), 128
    qpos = np.zeros((n, m.nq))
    for q in qpos:
      for g in range(1, m.ngeom):
        # upright or any way up; over the border at times; at a random depth
        quat = _quat(rng) if rng.random() < 0.7 else np.eye(4)[0]
        q[7 * g - 7 : 7 * g] = [
            *rng.uniform([-0.62, -0.72], [0.62, 0.72]), 0.3, *quat
        ]
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        shape = test_util.geom_shape(m, d, g)
        prisms = test_util.prism_shapes(m, d, 0, shape)
        top = max((p.vertices[:, 2].max() for p in prisms), default=0.0)
        low = -test_util.support(shape, np.array([[0, 0, -1.0]]))[0][0]
        q[7 * g - 5] += top - low - rng.uniform(0, 0.03)
    dx = jax.vmap(lambda q: mjx.make_data(ref.mx, impl='nabla').replace(qpos=q))(
        jp.asarray(qpos, jp.float32)
    )
    _, rows, _ = ref.forward(*ref.inputs(dx))
    judged = _parallel(
        lambda w: ref.judge_heightfields(ref.engine_data(dx, w), rows[w]), n
    )
    errors = collections.defaultdict(list)
    for w, world in enumerate(judged):
      for (_, g), e in world:
        errors[int(ref.me.geom_type[g])].append((max(e.values()), w, e))
    self.assertLen(errors, 3)
    for kind, found in errors.items():
      found.sort(key=lambda x: -x[0])
      off = sum(e[0] > 2e-5 for e in found)
      msg = f'{mujoco.mjtGeom(kind).name}: {off} of {len(found)}: {found[:3]}'
      with self.subTest(kind):
        self.assertGreater(len(found), 200)
        self.assertLess(off, 0.005 * len(found), msg)
        self.assertLess(found[0][0], 1e-3, msg)


if __name__ == '__main__':
  absltest.main()
