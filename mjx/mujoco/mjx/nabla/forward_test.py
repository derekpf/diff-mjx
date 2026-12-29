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
"""Tests for MJX with NablaEngine's dynamics (impl='nabla')."""

import concurrent.futures
import copy
import functools
import itertools
import sys
from unittest import mock

from absl.testing import absltest
import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
from mujoco.mjx._src import constraint
from mujoco.mjx._src import forward
from mujoco.mjx._src import smooth
from mujoco.mjx._src import solver
from mujoco.mjx._src import support
import mujoco.mjx.nabla as mjxn
import numpy as np

if mjxn.NABLA_INSTALLED:
  from mujoco.mjx.nabla import forward as nabla_forward  # pylint: disable=g-import-not-at-top
  from mujoco.mjx.nabla import io as nabla_io  # pylint: disable=g-import-not-at-top
  from mujoco.mjx.nabla import test_util  # pylint: disable=g-import-not-at-top

# A floating torso on two hinged legs: contype/conaffinity contacts with the
# floor (explicit pairs in the engine), a jointless child body (fused into the
# torso), a mocap body without contacts (frozen), an actuator forcerange and a
# joint actfrcrange (implicitfast's clamped kv).
_XML = """
<mujoco>
  <option timestep="0.004" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1"/>
    <body name="torso" pos="0 0 0.3">
      <freejoint/>
      <geom name="torso" type="box" size="0.1 0.05 0.03" mass="2" contype="0"
            conaffinity="0"/>
      <site name="imu"/>
      <body name="camera" pos="0.1 0 0.03">
        <geom type="sphere" size="0.01" mass="0.05" contype="0"
              conaffinity="0"/>
      </body>
      <body name="leg1" pos="0.08 0 0">
        <joint name="j1" axis="0 1 0" range="-1 1" damping="0.5" armature="0.01"
               actuatorfrcrange="-3 3"/>
        <geom name="foot1" type="capsule" fromto="0 0 0 0 0 -0.15" size="0.02"
              mass="0.2"/>
      </body>
      <body name="leg2" pos="-0.08 0 0">
        <joint name="j2" axis="0 1 0" range="-1 1" damping="0.5"
               armature="0.01"/>
        <geom name="foot2" type="sphere" pos="0 0 -0.15" size="0.025"
              mass="0.2"/>
        <site name="foot2" pos="0 0 -0.15" size="0.03"/>
      </body>
    </body>
    <body name="target" mocap="true" pos="1 0 0.5">
      <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="40" kv="1" forcerange="-5 5"/>
    <position name="a2" joint="j2" kp="40" kv="1"/>
  </actuator>
  <sensor>
    <accelerometer name="acc" site="imu"/>
    <gyro name="gyro" site="imu"/>
    <framepos name="pos" objtype="site" objname="imu"/>
    <touch name="touch" site="foot2"/>
  </sensor>
</mujoco>
"""

# A body on a heightfield (a terrain build).
_HFIELD_XML = """
<mujoco>
  <option timestep="0.002"/>
  <asset>
    <hfield name="hf" nrow="6" ncol="7" size="0.5 0.4 0.1 0.1"
            elevation="0 1 3 2 0 1 2  1 2 4 3 1 0 1  0 3 5 6 2 1 0
                       2 1 3 4 5 2 1  1 0 2 3 2 4 3  0 1 0 2 1 3 2"/>
  </asset>
  <worldbody>
    <geom name="floor" type="hfield" hfield="hf"/>
    <body name="body" pos="0 0 0.3">
      <freejoint/>
      <geom name="body" type="{type}" size="{size}" mass="0.5"/>
    </body>
  </worldbody>
</mujoco>
"""
_HFIELD_XMLS = {
    'sphere': _HFIELD_XML.format(type='sphere', size='0.04'),
    'capsule': _HFIELD_XML.format(type='capsule', size='0.04 0.05'),
    'box': _HFIELD_XML.format(type='box', size='0.1 0.06 0.04'),
}


# Every sensor of contacts: on a tilted box foot with several contacts, on a
# foot held by an equality constraint and under a contact between the two.
_CONTACT_SENSORS_XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1"/>
    <body name="torso" pos="0 0 0.4">
      <freejoint/>
      <geom name="torso" type="sphere" size="0.08" mass="2"/>
      <body name="foot1" pos="0.1 0 -0.2">
        <joint name="j1" axis="0 1 0" damping="0.5"/>
        <geom name="foot1" type="box" size="0.08 0.04 0.02" mass="0.4"/>
        <site name="foot1" size="0.2" pos="0.01 0 0" euler="10 20 30"/>
      </body>
      <body name="foot2" pos="-0.1 0 -0.2">
        <joint name="j2" axis="0 1 0" damping="0.5"/>
        <geom name="foot2" type="capsule" fromto="0 -.05 0 0 .05 0" size="0.03"
              mass="0.4"/>
        <site name="foot2" size="0.2"/>
      </body>
    </body>
    <body name="ball" pos="-0.1 0 0.27">
      <freejoint/>
      <geom name="ball" type="sphere" size="0.04" mass="0.1"/>
    </body>
  </worldbody>
  <equality>
    <connect body1="foot2" body2="torso" anchor="0 0.05 0.1"/>
  </equality>
  <sensor>
    <force site="foot1"/>
    <torque site="foot1"/>
    <force site="foot2"/>
    <torque site="foot2"/>
    <touch site="foot1"/>
    <touch site="foot2"/>
    <accelerometer site="foot1"/>
    <contact geom1="foot1" data="found"/>
    <contact geom1="ball" geom2="foot2" data="found force dist pos normal tangent"
             reduce="mindist"/>
    <contact geom1="foot1" num="1" data="force dist pos normal"
             reduce="maxforce"/>
  </sensor>
</mujoco>
"""


def _models(xml=_XML):
  spec = mujoco.MjSpec.from_string(xml)
  m = spec.compile()
  return m, spec


def _mj_state(m, seed=0, lift=0.0):
  """A state of the torso model: its lowest foot 3 mm into the floor + lift."""
  d = mujoco.MjData(m)
  rng = np.random.default_rng(seed)
  d.qpos[7:] = rng.uniform(-0.3, 0.3, m.nq - 7)
  d.qvel[:] = rng.normal(0.0, 0.1, m.nv)
  d.ctrl[:] = d.qpos[7:] + rng.uniform(-0.05, 0.05, m.nu)
  mujoco.mj_kinematics(m, d)
  feet = [m.geom(f).id for f in ('foot1', 'foot2')]
  low = min(d.geom_xpos[g][2] - m.geom_rbound[g] for g in feet)
  d.qpos[2] += lift - low - 0.003
  return d


def _hard_point_step(m, d):
  """MJX's step differentiating its softened rows at the hard solution.

  MJX solves for the softened rows' own qacc when it has precontact rows;
  NablaEngine, as MuJoCo Warp, linearizes them where the forward stopped.
  """
  d = forward.fwd_position(m, d)
  d = forward.fwd_velocity(m, d)
  d = forward.fwd_actuation(m, d)
  d = forward.fwd_acceleration(m, d)
  soft = ('stickslip', 'liftoff', 'limit', 'frictionloss')
  opt = m.opt.replace(
      precontact_solimp=None, **{f'{s}_softness': 0.0 for s in soft}
  )
  m_hard = m.replace(opt=opt)
  d_hard = solver.solve(m_hard, constraint.make_constraint(m_hard, d))
  qacc = jax.lax.stop_gradient(d_hard.qacc)
  d = constraint.make_constraint(m, d, soft=True)
  factor = solver._ift_factor(  # pylint: disable=protected-access
      m, jax.lax.stop_gradient(d), qacc, solver._softnesses(m)  # pylint: disable=protected-access
  )
  qacc = jax.lax.custom_root(
      lambda x: solver._root(m, d, x),  # pylint: disable=protected-access
      qacc,
      lambda _, x: x,
      lambda _, y: jax.scipy.linalg.cho_solve(factor, y),
  )
  force = support.mul_m(m, d, qacc) - d.qfrc_smooth
  return forward.implicit(m, d.replace(qacc=qacc, qfrc_constraint=force))


def _assert_close(a, b, rtol, atol, err_msg=''):
  np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol, atol, err_msg)


@absltest.skipIf(
    not mjxn.NABLA_INSTALLED or not jax.devices()[0].platform == 'gpu',
    'needs nablaengine and a CUDA GPU',
)
class NablaTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.m, cls.spec = _models()
    cls.mx = mjx.put_model(cls.m, impl='nabla', spec=cls.spec)

  def _data(self, d):
    return mjx.put_data(self.m, d, impl='nabla')

  def test_impl(self):
    self.assertEqual(mjx.Impl('nabla'), mjx.Impl.NABLA)
    self.assertEqual(self.mx.impl, mjx.Impl.NABLA)
    dx = mjx.make_data(self.m, impl='nabla')
    self.assertEqual(dx.impl, mjx.Impl.NABLA)
    d = mjx.get_data(self.m, self._data(mujoco.MjData(self.m)))
    self.assertIsInstance(d, mujoco.MjData)

  def test_forward(self):
    """Forward: MuJoCo's, with NablaEngine's acceleration."""
    d = _mj_state(self.m)
    dx_in = self._data(d)
    dx = jax.jit(mjx.forward)(self.mx, dx_in)
    mujoco.mj_forward(self.m, d)
    self.assertGreater(d.ncon, 0)
    self.assertEqual(dx.impl, mjx.Impl.NABLA)
    for f in ('qpos', 'qvel', 'qacc_warmstart', 'time'):  # the state stays
      _assert_close(getattr(dx, f), getattr(dx_in, f), 0, 0, f)
    _assert_close(dx.qacc, d.qacc, 1e-3, 1e-2)
    _assert_close(dx.xpos, d.xpos, 1e-5, 1e-6)
    _assert_close(dx.actuator_force, d.actuator_force, 1e-5, 1e-5)
    _assert_close(dx.sensordata, d.sensordata, 1e-3, 1e-2)

  def test_step(self):
    """nstep substeps: MuJoCo's state, and the last substep's forward."""
    d = _mj_state(self.m)
    for nstep in (1, 5, 40):  # 40: NablaEngine calls of at most 32 substeps
      dx = jax.jit(nabla_forward.step, static_argnums=2)(
          self.mx, self._data(d), nstep
      )
      d1 = mujoco.MjData(self.m)
      d1.qpos, d1.qvel, d1.ctrl = d.qpos, d.qvel, d.ctrl
      for _ in range(nstep):
        mujoco.mj_step(self.m, d1)
      msg = f'nstep={nstep}'
      _assert_close(dx.qpos, d1.qpos, 1e-4, 1e-5 * nstep, msg)
      _assert_close(dx.qvel, d1.qvel, 1e-3, 1e-4 * nstep, msg)
      _assert_close(dx.time, d1.time, 1e-6, 0, msg)
      _assert_close(dx.qacc_warmstart, d1.qacc_warmstart, 1e-3, 1e-1, msg)
      _assert_close(dx.qacc, d1.qacc, 1e-3, 1e-1, msg)
      _assert_close(dx.xpos, d1.xpos, 1e-4, 1e-5, msg)  # the last forward's
      _assert_close(dx.sensordata, d1.sensordata, 1e-3, 5e-2, msg)

  def test_mjx_step(self):
    """mjx.step: one substep."""
    dx = self._data(_mj_state(self.m))
    a = jax.jit(mjx.step)(self.mx, dx)
    b = jax.jit(nabla_forward.step)(self.mx, dx)
    self.assertEqual(a.impl, mjx.Impl.NABLA)
    _assert_close(a.qpos, b.qpos, 0, 0)
    _assert_close(a.sensordata, b.sensordata, 0, 0)

  def test_xfrc_applied(self):
    """Wrenches on a jointed body and on a body fused into it."""
    for body in ('torso', 'camera'):
      d = _mj_state(self.m, lift=0.5)
      d.xfrc_applied[self.m.body(body).id] = [3.0, -2.0, 15.0, 0.2, 0.1, -0.3]
      dx = jax.jit(nabla_forward.step, static_argnums=2)(
          self.mx, self._data(d), 5
      )
      for _ in range(5):
        mujoco.mj_step(self.m, d)
      _assert_close(dx.qvel, d.qvel, 1e-3, 1e-4, body)

  def test_grad(self):
    """Reverse mode against central differences (in the air: smooth)."""
    d = _mj_state(self.m, seed=1, lift=0.5)
    dx = self._data(d)
    rng = np.random.default_rng(2)
    w = {k: jp.asarray(rng.normal(size=getattr(dx, k).shape)) for k in
         ('qpos', 'qvel', 'qacc', 'sensordata')}

    def loss(ctrl, qvel):
      out = nabla_forward.step(self.mx, dx.replace(ctrl=ctrl, qvel=qvel), 3)
      out = nabla_forward.step(self.mx, out, 3)
      return sum(jp.sum(w[k] * getattr(out, k)) for k in w)

    grad = jax.jit(jax.grad(loss, argnums=(0, 1)))(dx.ctrl, dx.qvel)
    f = jax.jit(loss)
    for i, x in enumerate((dx.ctrl, dx.qvel)):
      u = jp.asarray(rng.normal(size=x.shape))
      eps = 1e-2
      args = [dx.ctrl, dx.qvel]
      args[i] = x + eps * u
      hi = f(*args)
      args[i] = x - eps * u
      lo = f(*args)
      fd = (hi - lo) / (2 * eps)
      _assert_close(jp.sum(grad[i] * u), fd, 3e-2, 1e-2)

  def test_contact_sensors(self):
    """Sensors of contacts, their gradients, and the contacts in Data."""
    m, spec = _models(_CONTACT_SENSORS_XML)
    mx = mjx.put_model(m, impl='nabla', spec=spec)
    ref = test_util.ModelReference(m, mx)
    m, rng, states = ref.m, np.random.default_rng(0), []
    for _ in range(8):
      d = mujoco.MjData(m)
      d.qpos[3:7] += rng.uniform(-0.1, 0.1, 4)
      d.qpos[7:9] = rng.uniform(-0.1, 0.1, 2)
      d.qvel[:] = rng.normal(0.0, 0.1, m.nv)
      d.qvel[2] -= 0.5
      mujoco.mj_kinematics(m, d)
      foot = d.geom('foot1')
      reach = np.abs(foot.xmat[6:]) @ m.geom('foot1').size
      d.qpos[2] += reach - foot.xpos[2] - 0.004
      mujoco.mj_kinematics(m, d)
      d.qpos[9:12] = d.geom('foot2').xpos + [0, 0, 0.069]
      states.append(d)
    dx = jax.tree.map(
        lambda *x: jp.stack(x),
        *(mjx.put_data(m, d, impl='nabla') for d in states),
    )
    out = jax.jit(jax.vmap(functools.partial(nabla_forward.step, ref.mx)))(dx)
    ws = rng.normal(size=m.nsensordata)
    zeros = np.zeros(m.nq), np.zeros(m.nv)
    grads = [ref.vjp(dx, *zeros, jp.asarray(ws, jp.float32))]
    # the softened gradient's: the contacts' own derivative stays the hard one
    mx = ref.mx
    ref.mx = mx.replace(opt=mx.opt.replace(collision_grad_clip_wrt_med=1e6))
    grads.append(ref.vjp(dx, *zeros, jp.asarray(ws, jp.float32)))
    for w, d0 in enumerate(states):
      d = copy.copy(d0)
      mujoco.mj_step(m, d)
      self.assertGreaterEqual(d.ncon, 2)
      _assert_close(out.sensordata[w], d.sensordata, 5e-3, 2e-2, str(w))
      force = d.qfrc_constraint
      _assert_close(
          out.qfrc_constraint[w], force, 0, 5e-3 * np.abs(force).max()
      )
      for grad in grads:
        error, spread = test_util.gradient_errors(m, d0, *zeros, grad[w], ws)
        self.assertLess(np.where(spread < 1e-3, error, 0).max(), 1e-2)
        self.assertGreater((spread < 1e-3).mean(), 0.8)

      dw = jax.tree.map(lambda x, w=w: x[w], out)
      got = mjx.get_data(m, dw)
      row = lambda c: np.r_[c.geom, c.dist, c.pos, c.frame, c.friction]
      a, b = (
          np.array(sorted(map(row, x.contact), key=lambda r: tuple(r.round(4))))
          for x in (got, d)
      )
      _assert_close(a, b, 0, 2e-4)  # (float32 normals of small distances)
      total, force = np.zeros((2, 3)), np.zeros(6)
      for i in range(dw._impl.ncon):  # pylint: disable=protected-access
        world = support.contact_force(m=ref.mx, d=dw, contact_id=i,
                                      to_world_frame=True)
        total[0] += np.asarray(world[:3])
      for i in range(d.ncon):
        mujoco.mj_contactForce(m, d, i, force)
        total[1] += d.contact.frame[i].reshape(3, 3).T @ force[:3]
      _assert_close(*total, 1e-3, 1e-2)

  def test_softened_contact_sensors(self):
    """opt.sensor_softness: MJX JAX's sensors, of separated contacts too."""
    m, spec = _models(_CONTACT_SENSORS_XML)
    opt = dict(sensor_softness=0.1, sensor_st_enable=True)
    d = mujoco.MjData(m)
    d.qpos[2] += 0.05
    grads = []
    for impl in ('nabla', 'jax'):
      mx = mjx.put_model(m, impl=impl, spec=spec if impl == 'nabla' else None)
      mx = mx.replace(opt=mx.opt.replace(**opt))
      found = int(m.sensor_adr[7])

      def loss(qpos, dx, mx=mx, found=found):
        return mjx.forward(mx, dx.replace(qpos=qpos)).sensordata[found]

      dx = mjx.put_data(m, d, impl=impl)
      grads.append(jax.jit(jax.grad(loss))(dx.qpos, dx))
    self.assertGreater(np.abs(grads[1]).max(), 0)
    _assert_close(*grads, 1e-3, 1e-5)

  def test_make_data(self):
    """make_data, also inside jit, gives Data of the types that a step gives."""
    make = lambda: mjx.make_data(self.m, impl='nabla')
    types = lambda dx: jax.tree.map(lambda x: (x.shape, x.dtype), dx)
    step = types(jax.eval_shape(mjx.step, self.mx, make()))
    for dx in (make(), jax.jit(make)()):
      self.assertEqual(jax.tree.structure(types(dx)), jax.tree.structure(step))
      self.assertEqual(jax.tree.leaves(types(dx)), jax.tree.leaves(step))

  def test_vmap_scan(self):
    """vmap of a scan of steps, and its gradient, are those of each world."""
    worlds = [self._data(_mj_state(self.m, seed=s)) for s in range(3)]
    batch = jax.tree.map(lambda *x: jp.stack(x), *worlds)

    def rollout(dx):
      def body(dx, _):
        dx = nabla_forward.step(self.mx, dx, 4)
        return dx, dx.sensordata
      return jax.lax.scan(body, dx, None, length=3)[1].sum()

    grad = jax.jit(jax.vmap(jax.grad(rollout, allow_int=True)))
    batched = grad(batch)
    for i, dx in enumerate(worlds):
      one = jax.jit(jax.grad(rollout, allow_int=True))(dx)
      _assert_close(batched.ctrl[i], one.ctrl, 1e-4, 1e-5)
      _assert_close(batched.qvel[i], one.qvel, 1e-4, 1e-5)
    self.assertTrue(np.isfinite(batched.qpos).all())

  def test_transformations(self):
    """Each world's gradient is the same under every way to batch and compile,
    exact, softened and with the contacts' timing terms."""
    worlds = [self._data(_mj_state(self.m, seed=s)) for s in range(4)]
    batch = jax.tree.map(lambda *x: jp.stack(x), *worlds)
    soft = dict(
        stickslip_softness=0.2, liftoff_softness=0.5, limit_softness=1.0,
        precontact_solimp=jp.array([0.1, 0.6, 0.2, 0.3, 3.0]),
    )

    def split(x):  # two batches of two
      return jax.tree.map(lambda x: x.reshape(2, 2, *x.shape[1:]), x)

    for opt in ({}, soft, {'saltation_eps': 1e-3}):
      mx = self.mx.replace(opt=self.mx.opt.replace(**opt))

      def loss(ctrl, dx, wrap=lambda f: f, mx=mx):
        step = wrap(lambda dx: nabla_forward.step(mx, dx, 2))
        body = lambda dx, _: (step(dx), dx.qvel.sum())
        dx, out = jax.lax.scan(body, dx.replace(ctrl=ctrl), None, length=2)
        return out.sum() + (dx.qpos**2).sum()

      grad = jax.grad(loss)
      remat = jax.grad(lambda c, d: loss(c, d, jax.checkpoint))  # pylint: disable=cell-var-from-loop
      inner = jax.grad(lambda c, d: loss(c, d, jax.jit))  # pylint: disable=cell-var-from-loop
      total = lambda c, d: jax.vmap(loss)(c, d).sum()  # pylint: disable=cell-var-from-loop
      want = np.stack([jax.jit(grad)(dx.ctrl, dx) for dx in worlds])
      self.assertTrue((np.abs(want).max(axis=1) > 0).all())
      for name, f in {
          'jit(vmap)': jax.jit(jax.vmap(grad)),
          'vmap(jit)': jax.vmap(jax.jit(grad)),
          'vmap': jax.vmap(grad),
          'inner jit': jax.jit(jax.vmap(inner)),
          'checkpoint': jax.jit(jax.vmap(remat)),
          'grad(vmap)': jax.jit(jax.grad(total)),
          'nested vmap': lambda c, d: jax.jit(jax.vmap(jax.vmap(grad)))(  # pylint: disable=cell-var-from-loop
              split(c), split(d)
          ).reshape(c.shape),
          'map': lambda c, d: jax.lax.map(lambda x: grad(*x), (c, d)),  # pylint: disable=cell-var-from-loop
      }.items():
        got = np.asarray(f(batch.ctrl, batch))
        scale = np.abs(want).max(axis=1, keepdims=True)
        _assert_close(got / scale, want / scale, 0, 1e-4, f'{name} {opt}')

  def test_engine_options(self):
    """Models that differ only in an option compiled into the engine."""
    step = jax.jit(nabla_forward.step)
    results = []
    for option in ('', 'ccd_iterations="1"', ''):
      m, spec = _models(f"""<mujoco><option {option}/>
          <default><joint damping=".2"/></default><worldbody>
          <body><joint type="slide" axis="0 0 1"/><joint axis="1 0 0"/>
          <geom type="box" size=".1 .08 .05"/></body>
          <body pos=".02 .01 .11"><freejoint/>
          <geom type="box" size=".05 .06 .07" euler="30 40 0"/></body>
          </worldbody></mujoco>""")
      mx = mjx.put_model(m, impl='nabla', spec=spec)
      m.opt.iterations, m.opt.tolerance = 100, 0
      mx = mx.replace(opt=mx.opt.replace(iterations=50))
      d = mujoco.MjData(m)
      d.qvel[:] = np.random.default_rng(0).normal(size=m.nv)
      dx = step(mx, mjx.put_data(m, d, impl='nabla'))
      mujoco.mj_step(m, d)
      self.assertGreater(d.ncon, 0)
      if not option:  # (C's box contacts are closed form)
        _assert_close(dx.qvel, d.qvel, 1e-3, 1e-3, option)
      results.append(np.asarray(dx.qvel))
    np.testing.assert_array_equal(results[0], results[-1])
    self.assertGreater(np.abs(results[1] - results[0]).max(), 2e-3)

  def test_zero_softness(self):
    """The softened adjoint of zero softnesses is the exact one, with meshes."""
    vertices = '0 0 0 .09 0 0 0 .08 0 0 0 .07 .06 .06 .05'
    geoms = {
        'mesh': 'mesh="hull"', 'box': 'size=".05 .04 .03"',
        'capsule': 'size=".03 .04"',
    }
    bodies = ''.join(
        f'<body pos="{0.5 * i} 0 {z}"><freejoint/>'
        f'<geom type="{kind}" {size} mass=".5"/></body>'
        for i, (kind, size) in enumerate(geoms.items()) for z in (0.03, 0.09)
    )
    xml = f"""<mujoco><option timestep=".002"/>
        <asset><mesh name="hull" vertex="{vertices}"/></asset>
        <worldbody><geom type="plane" size="0 0 1"/>{bodies}</worldbody>
        </mujoco>"""
    m, spec = _models(xml)
    mx = mjx.put_model(m, impl='nabla', spec=spec)
    rng = np.random.default_rng(0)
    w = jp.asarray(rng.normal(size=m.nv), jp.float32)
    names = ('stickslip', 'liftoff', 'limit', 'frictionloss')

    def loss(qpos, soft, dx):
      if soft is None:
        return nabla_forward.step(mx, dx.replace(qpos=qpos)).qvel @ w
      opt = mx.opt.replace(**{f'{n}_softness': soft for n in names})
      model = mx.replace(opt=opt)
      return nabla_forward.step(model, dx.replace(qpos=qpos)).qvel @ w

    grad = jax.jit(jax.grad(loss))
    for _ in range(4):
      d = mujoco.MjData(m)
      d.qpos[:] += rng.normal(size=m.nq) * 0.02
      mujoco.mj_normalizeQuat(m, d.qpos)
      dx = mjx.put_data(m, d, impl='nabla')
      hard, soft = (grad(dx.qpos, x, dx) for x in (None, jp.zeros(())))
      scale = np.abs(hard).max()
      _assert_close(soft / scale, hard / scale, 0, 1e-4)
      self.assertGreater(scale, 1.0)

  def test_many_bodies(self):
    """A tree of more bodies than a warp has lanes: its step and gradient."""
    legs = ''
    for i in range(6):
      links = ''
      for k in range(6):
        links += (
            f'<body pos="0 0 -.05"><joint axis="{k % 2} {1 - k % 2} 0" '
            'range="-.1 .1" solimplimit=".5 .95 .2" damping=".05" '
            'armature=".01"/>'
            '<geom type="sphere" pos="0 0 -.05" size=".01" '
            f'mass=".05" contype="{k // 5}" conaffinity="0"/>'
        )
      legs += links.replace('0 0 -.05', f'{0.1 * i - 0.25} 0 0', 1) + '</body>' * 6
    xml = f"""<mujoco><option timestep=".002" integrator="implicitfast"/>
        <worldbody><geom type="plane" size="0 0 1"/>
        <body pos="0 0 .3"><freejoint/><geom type="box" size=".3 .1 .02"
          contype="0" conaffinity="0" mass="3"/>{legs}</body></worldbody>
        </mujoco>"""
    m, spec = _models(xml)
    self.assertGreater(m.nbody, 33)
    ref = test_util.ModelReference(m, mjx.put_model(m, impl='nabla', spec=spec))
    rng = np.random.default_rng(0)
    worlds = []
    for _ in range(4):
      d = mujoco.MjData(m)
      d.qpos[7:] = rng.normal(size=m.njnt - 1) * 0.1
      d.qpos[2] = 0.3
      d.qvel[:] = rng.normal(size=m.nv) * 0.1
      worlds.append(mjx.put_data(m, d, impl='nabla'))
    dx = jax.tree.map(lambda *x: jp.stack(x), *worlds)
    wq, wv = rng.normal(size=m.nq), rng.normal(size=m.nv)
    grad = ref.vjp(dx, jp.asarray(wq), jp.asarray(wv))
    new, rows, tape = ref.forward(*ref.inputs(dx))
    pre = ref.precontact(tape, ref.inputs(dx)[-1], (0.9, 0.95, 0.1, 0.5, 2.0))
    for w in range(4):
      self.assertNotEmpty(rows[w].pair)
      self.assertNotEmpty(pre[w].pair)
      for r, width in ((rows[w], 0.0), (pre[w], 0.1)):
        for geoms, errors in ref.judge(ref.engine_data(dx, w), r, width):
          self.assertLess(max(errors.values()), 1e-5, f'{geoms} {errors}')
      d = ref.model_data(dx, w)
      want = test_util.differences(ref.m, d, wq, wv, 1e-6)[1]
      mujoco.mj_step(ref.m, d)
      _assert_close(new[w], d.qvel, 1e-4, 1e-4)
      scale = np.linalg.norm(want)
      _assert_close(grad[w] / scale, want / scale, 0, 1e-3)

  def test_gradient_options(self):
    """Smoothing and precontact rows against MJX's, linearized at the hard qacc."""
    xml = _XML.replace('range="-1 1"', 'range="-10 10" frictionloss="0.2"')
    own = (  # each joint's rows have their own parameters
        'name="j2" solreflimit="0.04 1.2" solimplimit="0.8 0.9 0.01" '
        'solreffriction="0.05 1" solimpfriction="0.7 0.9 0.01"'
    )
    xml = xml.replace('name="j2"', own)
    m, spec = _models(xml.replace('timestep', 'iterations="50" timestep'))
    mx = mjx.put_model(m, impl='nabla', spec=spec)
    with jax.enable_x64(True):  # a reference accurate at the switches
      mj = mjx.put_model(m, impl='jax')
    smooth = dict(
        stickslip_softness=0.2, liftoff_softness=0.5, limit_softness=1.0,
        frictionloss_softness=1.0,
    )
    solimp = jp.array([0.1, 0.6, 0.2, 0.3, 3.0])
    rng = np.random.default_rng(0)
    wq, wv = jp.asarray(rng.normal(size=m.nq)), jp.asarray(rng.normal(size=m.nv))

    def value_and_grads(step, m, d):
      def loss(qpos, qvel, ctrl, solimp):
        opt = m.opt.replace(precontact_solimp=solimp)
        out = step(
            m.replace(opt=opt), d.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        )
        return wq @ out.qpos + wv @ out.qvel, (out.qpos, out.qvel)

      grad = jax.jit(jax.value_and_grad(loss, (0, 1, 2, 3), has_aux=True))
      (_, state), g = grad(d.qpos, d.qvel, d.ctrl, m.opt.precontact_solimp)
      return state, [x for x in g if x is not None]

    for lift in (0.0, 0.02):
      d = _mj_state(m, seed=3, lift=lift)
      d.qpos[7:] = np.deg2rad([9, -10.03])  # one joint just past its limit
      d.qvel[6:], d.ctrl[:] = 0, d.qpos[7:]  # friction loss holds them
      dx = mjx.put_data(m, d, impl='nabla')
      with jax.enable_x64(True):
        dj = mjx.put_data(m, d, impl='jax')
      hard, g_hard = value_and_grads(mjx.step, mx, dx)
      for opt in (
          smooth,
          {'precontact_solimp': solimp},
          {'precontact_solimp': solimp, **smooth},
      ):
        opt = {'contact_stop_grad': True, **opt}
        state, g = value_and_grads(
            mjx.step, mx.replace(opt=mx.opt.replace(**opt)), dx
        )
        for a, b in zip(state, hard):
          np.testing.assert_array_equal(a, b, str(opt))
        with jax.enable_x64(True):
          _, g_ref = value_and_grads(
              _hard_point_step, mj.replace(opt=mj.opt.replace(**opt)), dj
          )
        for a, b in zip(g, g_ref):
          scale = np.linalg.norm(b)
          _assert_close(a / scale, b / scale, 0, 2e-3, str(opt))
        change = max(
            np.linalg.norm(a - h) / np.linalg.norm(h) for a, h in zip(g, g_hard)
        )
        self.assertGreater(change, 1e-2, str(opt))

  def test_collision_grad_clip(self):
    """The clip's median is over the batch; a wide one leaves the gradient."""
    ds = [_mj_state(self.m, seed=s, lift=0.0) for s in range(4)]
    qpos, qvel = (
        jp.stack([getattr(self._data(d), k) for d in ds])
        for k in ('qpos', 'qvel')
    )
    dx = self._data(ds[0])
    rng = np.random.default_rng(0)
    wq, wv = jp.asarray(rng.normal(size=(2, max(self.m.nq, self.m.nv))))
    weight = jp.array([1.0, 1.0, 1.0, 1e3])  # an outlier world

    def grads(clip, worlds, nstep=3):
      m = self.mx.replace(
          opt=self.mx.opt.replace(collision_grad_clip_wrt_med=clip)
      )

      def loss(qpos, qvel):
        step = lambda q, v: nabla_forward.step(
            m, dx.replace(qpos=q, qvel=v), nstep
        )
        out = jax.vmap(step)(qpos, qvel)
        w = weight[worlds]
        return w @ (
            out.qpos @ wq[: self.m.nq] + out.qvel @ wv[: self.m.nv]
        ), (out.qpos, out.qvel)

      grad = jax.jit(jax.value_and_grad(loss, (0, 1), has_aux=True))
      (_, state), g = grad(qpos[worlds], qvel[worlds])
      return state, g

    every = np.arange(4)
    state, exact = grads(0.0, every)
    wide_state, wide = grads(1e9, every)
    clip_state, clipped = grads(1.0, every)
    for a, b, c in zip(state, wide_state, clip_state):
      np.testing.assert_array_equal(a, b)
      np.testing.assert_array_equal(a, c)
    for a, b in zip(wide, exact):
      scale = np.linalg.norm(b, axis=1, keepdims=True)
      _assert_close(a / scale, b / scale, 0, 1e-4)
    # the outlier's clip depends on the other worlds, unless it clips everything
    alone = lambda clip: grads(clip, every[3:])[1][0][0]
    norm = np.linalg.norm(exact[0][3])
    self.assertGreater(np.linalg.norm(clipped[0][3] - exact[0][3]), 0.01 * norm)
    self.assertGreater(np.linalg.norm(clipped[0][3] - alone(1.0)), 0.01 * norm)
    _, none = grads(1e-9, every)
    _assert_close(none[0][3] / norm, alone(1e-9) / norm, 0, 1e-4)

  def test_saltation(self):
    """A touchdown's timing term is the jump of the step where the gap is 0."""
    h, speed, radius = 0.004, 1.0, 0.1
    m, spec = _models(f"""
      <mujoco>
        <option timestep="{h}" iterations="50"/>
        <worldbody>
          <geom type="plane" size="0 0 1"/>
          <body><joint type="slide" axis="0 0 1"/>
            <geom type="sphere" size="{radius}" mass="1"/></body>
        </worldbody>
      </mujoco>""")
    mx = mjx.put_model(m, impl='nabla', spec=spec)
    dx = mjx.make_data(m, impl='nabla')

    def step(eps):
      model = mx.replace(opt=mx.opt.replace(saltation_eps=eps))

      def velocity(z):
        d = dx.replace(qpos=z[None], qvel=jp.array([-speed]))
        return mjx.step(model, d).qvel[0]

      return jax.jit(jax.vmap(jax.value_and_grad(velocity)))

    # above the floor, just in it, and in it since the last and the one before
    z = radius + h * speed * jp.array([1e-3, -1e-3, -0.5, -1.5])
    v, hard = step(0.0)(z)
    v_timed, timed = step(1e-9)(z)
    np.testing.assert_array_equal(v, v_timed)
    term = -(v[1] - v[0]) / (h * speed)
    self.assertGreater(abs(term), 10 * np.abs(hard).max())
    _assert_close(timed - hard, jp.array([0, term, term, 0]), 1e-2, 1e-3)

  def test_refuses_gradient_options(self):
    dx = self._data(_mj_state(self.m))
    for opt in (
        {'stickslip_softness': 0.1, 'refinement_iterations': 1},
    ):
      m = self.mx.replace(opt=self.mx.opt.replace(**opt))
      with self.assertRaises(NotImplementedError, msg=str(opt)):
        jax.jit(mjx.step)(m, dx)

  def test_trained_softening(self):
    """Traced softnesses and precontact_solimp: their values and gradients."""
    names = ('stickslip', 'liftoff', 'limit', 'frictionloss')
    names = [f'{s}_softness' for s in names]
    d = _mj_state(self.m, seed=3)
    d.qpos[7:] = 0
    qvel = jp.asarray(np.random.default_rng(0).normal(0, 0.1, (4, self.m.nv)))
    dx = self._data(d)
    traces = []

    def losses(params, qvel, params_axis=None):
      traces.append(0)

      def loss(params, qvel):
        solimp, soft = params
        opt = self.mx.opt.replace(precontact_solimp=solimp, **soft)
        out = nabla_forward.step(
            self.mx.replace(opt=opt), dx.replace(qvel=qvel), 3
        )
        return (out.qvel**2).sum() + out.qpos.sum()

      return jax.vmap(loss, (params_axis, 0))(params, qvel).sum()

    grad = jax.jit(jax.grad(losses, (0, 1)))
    solimp = jp.array([0.1, 0.6, 0.2, 0.3, 3.0])
    by_value = []
    for scale in (1.0, 0.5):
      soft = {n: scale * x for n, x in zip(names, (0.2, 0.5, 1.0, 1.0))}
      params = (solimp.at[1:3].multiply(scale), soft)
      g_params, g_qvel = grad(params, qvel)
      by_value.append(g_qvel)
      # as with the values in the Model
      opt = self.mx.opt.replace(precontact_solimp=params[0], **soft)
      m = self.mx.replace(opt=opt)

      def fixed(qvel, m=m):
        out = nabla_forward.step(m, dx.replace(qvel=qvel), 3)
        return (out.qvel**2).sum() + out.qpos.sum()

      np.testing.assert_array_equal(
          g_qvel, jax.jit(jax.vmap(jax.grad(fixed)))(qvel)
      )
      # each world's own parameters
      every = jax.tree.map(lambda x: jp.stack([jp.asarray(x)] * 4), params)
      g_every, g_qvel4 = jax.jit(
          jax.grad(lambda p, v: losses(p, v, 0), (0, 1))
      )(every, qvel)
      np.testing.assert_array_equal(g_qvel, g_qvel4)
      for a, b in zip(jax.tree.leaves(g_params), jax.tree.leaves(g_every)):
        self.assertEqual(b.shape[0], 4)
        _assert_close(a, b.sum(axis=0), 1e-5, 1e-6)
      self.assertTrue((g_params[0] != 0).all())
      for n in names[:2]:
        self.assertNotEqual(g_params[1][n], 0, n)
    self.assertGreater(np.abs(by_value[0] - by_value[1]).max(), 1e-3)
    self.assertLen(traces, 3)  # one of grad for both values

  def test_fused_wrenches(self):
    """The gradient in the wrenches at zero, of bodies in one engine body."""
    d = _mj_state(self.m, lift=0.5)
    dx = self._data(d)
    step = jax.jit(jax.jacrev(
        lambda x: mjx.step(self.mx, dx.replace(xfrc_applied=x)).qvel
    ))
    grad = np.asarray(step(dx.xfrc_applied))
    for name in ('torso', 'camera', 'leg1'):
      b = self.m.body(name).id
      want = np.zeros((self.m.nv, 6))
      for k in range(6):
        for sign in (1, -1):
          d1 = mujoco.MjData(self.m)
          d1.qpos, d1.qvel, d1.ctrl = d.qpos, d.qvel, d.ctrl
          d1.xfrc_applied[b, k] = sign
          mujoco.mj_step(self.m, d1)
          want[:, k] += sign * d1.qvel / 2
      _assert_close(grad[:, b], want, 0, 1e-3 * np.abs(want).max(), name)

  def _assert_steps_as_mujoco(self, xml, edit=None, seed=0):
    """A step from a random state, and its sensors, are MuJoCo C's."""
    m, spec = _models(xml)
    if edit:
      edit(m)
    mx = mjx.put_model(m, impl='nabla', spec=spec)
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    mujoco.mj_integratePos(m, d.qpos, rng.normal(0, 0.02, m.nv), 1)
    d.qvel[:], d.ctrl[:] = rng.normal(size=m.nv), rng.normal(size=m.nu)
    dx = jax.jit(mjx.step)(mx, mjx.put_data(m, d, impl='nabla'))
    before = d.qvel.copy()
    mujoco.mj_step(m, d)
    scale = np.abs(d.qvel - before).max()
    _assert_close(dx.qvel, d.qvel, 0, 1e-4 * scale + 1e-6)
    _assert_close(dx.sensordata, d.sensordata, 1e-3, 1e-2)
    return dx, d

  def test_no_contact_pairs(self):
    """A model without contacts; accelerometers with a connect equality."""
    arm = (
        '<body name="{0}" pos="0 {1} 1"><joint axis="0 1 0"/>'
        '<geom size=".05" pos=".3 0 0" contype="0" conaffinity="0"/>'
        '<site name="{0}" pos=".2 0 0"/></body>'
    )
    xml = '<mujoco><worldbody>' + arm.format('a', 0) + arm.format('b', 0.5)
    xml += '</worldbody>{}<sensor><accelerometer site="a"/></sensor></mujoco>'
    connect = '<connect body1="a" body2="b" anchor=".3 0 0"/>'
    for equality in ('', f'<equality>{connect}</equality>'):
      dx, _ = self._assert_steps_as_mujoco(xml.format(equality))
      contact = dx._impl.contact  # pylint: disable=protected-access
      np.testing.assert_array_less(contact.includemargin, contact.dist)

  def _assert_contact_forces(self, m, spec, dx, d):
    """dx's contacts have d's dimensions, forces and torques."""
    mx = mjx.put_model(m, impl='nabla', spec=spec)
    contact = dx._impl.contact  # pylint: disable=protected-access
    of_geoms = lambda c: sorted(zip(c.geom.tolist(), c.dim.tolist()))
    self.assertEqual(of_geoms(mjx.get_data(m, dx).contact), of_geoms(d.contact))
    np.testing.assert_array_equal(contact.dim[d.ncon :], 0)
    total = 0
    for dim in (1, 3, 4, 6):
      force, idx = support.contact_force_dim(mx, dx, dim)
      np.testing.assert_array_equal(force[contact.dim != dim], 0)
      self.assertLen(idx, force.shape[0])
      total += force
    for i in range(d.ncon):
      slot = np.flatnonzero((contact.geom == d.contact.geom[i]).all(axis=1))[0]
      force = np.zeros(6)
      mujoco.mj_contactForce(m, d, i, force)
      for x in (total[slot], support.contact_force(mx, dx, slot)):
        _assert_close(x[:3], force[:3], 1e-3, 1e-3)
        _assert_close(x[3:], force[3:], 1e-3, 1e-5)

  def test_model_forms(self):
    """Frames, disable flags, contact gaps and dimensions mean what they do in
    MuJoCo; so do 64-bit inputs."""
    arm = (
        '<mujoco><option>{flag}</option><worldbody>{frame}<body>'
        '<joint name="j" axis="0 1 0" damping="1" stiffness="2"/>'
        '<joint axis="1 0 0" pos=".1 0 0"/><geom size=".05" pos=".3 0 0"/>'
        '</body>{end}</worldbody><actuator><position joint="j" kp="5" '
        'ctrlrange="-.01 .01"/></actuator></mujoco>'
    )
    frame = '<frame pos=".1 0 .3" euler="30 0 0">'
    xml = arm.format(flag='', frame=frame, end='</frame>')
    self._assert_steps_as_mujoco(xml)
    for flag in ('damper', 'spring', 'clampctrl'):
      flag = f'<flag {flag}="disable"/>'
      self._assert_steps_as_mujoco(arm.format(flag=flag, frame='', end=''))
    dx, d = self._assert_steps_as_mujoco("""
      <mujoco><worldbody>
        <geom type="plane" size="1 1 1" margin=".02" gap=".01"/>
        <body pos="0 0 .099"><freejoint/><geom size=".1"/></body>
      </worldbody></mujoco>
    """)
    dist = dx._impl.contact.dist[: d.ncon]  # pylint: disable=protected-access
    _assert_close(dist, d.contact.dist, 0, 1e-5)
    ball = (
        '<mujoco><default><geom condim="{}" friction=".3 .02 .001"/></default>'
        '<worldbody><geom type="plane" size="1 1 1"/><body pos="0 0 .08">'
        '<freejoint/><geom size=".1"/></body></worldbody></mujoco>'
    )
    second = (
        '<body pos="1 0 .08"><freejoint/><geom size=".1" condim="3" '
        'priority="1"/></body></worldbody>'
    )
    for condim in (1, 4):
      for xml in (ball, ball.replace('</worldbody>', second)):
        xml = xml.format(condim)
        dx, d = self._assert_steps_as_mujoco(xml)
        self.assertIn(condim, d.contact.dim)
        self._assert_contact_forces(*_models(xml), dx, d)
    with self.assertRaisesRegex(ValueError, 'no rolling friction'):
      self._assert_steps_as_mujoco(ball.format(6))
    with jax.enable_x64(True):
      dx, _ = self._assert_steps_as_mujoco(ball.format(3))
      self.assertEqual(dx.qvel.dtype, jp.float64)

  def test_condim4_bodies(self):
    """Bodies' forces and MjData of condim-4 contacts, under jit and vmap."""
    m, spec = _models("""
      <mujoco><default><geom friction=".5 .05 .001"/></default><worldbody>
        <geom type="plane" size="1 1 1"/>
        <body pos="0 0 .099"><freejoint/><geom size=".1"/><site name="root"/>
          <body pos=".2 0 0"><joint name="a" axis="0 1 0" damping=".1"/>
            <joint name="b" axis="0 0 1" damping=".1"/>
            <geom size=".1" condim="4"/><site name="child"/>
          </body>
        </body>
      </worldbody><tendon><fixed name="t"><joint joint="a" coef="1"/>
        <joint joint="b" coef="2"/></fixed></tendon>
      <actuator><motor joint="b"/><position tendon="t" kp="2"/></actuator>
      <sensor><accelerometer site="root"/><framelinacc objtype="site"
        objname="child"/><frameangacc objtype="site" objname="child"/></sensor>
      </mujoco>
    """)
    mx = mjx.put_model(m, impl='nabla', spec=spec)
    rng = np.random.default_rng(1)
    want = []
    for qvel, ctrl in zip(rng.normal(size=(2, m.nv)), rng.normal(size=(2, 2))):
      d = mujoco.MjData(m)
      d.qvel[:], d.ctrl[:] = qvel, ctrl
      d.qvel[2] = -0.5  # (onto the floor)
      want.append(d)
    batch = [mjx.put_data(m, d, impl='nabla') for d in want]
    batch = jax.tree.map(lambda *x: jp.stack(x), *batch)
    batch = jax.jit(jax.vmap(mjx.forward, (None, 0)))(mx, batch)
    rne = jax.jit(jax.vmap(smooth.rne_postconstraint, (None, 0)))(mx, batch)
    got = mjx.get_data(m, rne)
    names = ('cfrc_ext', 'cfrc_int', 'cacc', 'sensordata', 'ten_J',
             'actuator_moment', 'M')
    for i, (a, d) in enumerate(zip(got, want)):
      mujoco.mj_forward(m, d)
      mujoco.mj_rnePostConstraint(m, d)
      self.assertEqual(set(d.contact.dim), {3, 4})
      torque = np.zeros(6)
      mujoco.mj_contactForce(m, d, d.contact.dim.argmax(), torque)
      self.assertGreater(abs(torque[3]), 1e-2)
      for f in names:
        x, y = getattr(a, f), getattr(d, f)
        _assert_close(x, y, 1e-3, 1e-3 * np.abs(y).max(), f'{f} {i}')
      one = mjx.get_data(m, jax.tree.map(lambda x, i=i: x[i], rne))
      for f in names:
        np.testing.assert_array_equal(getattr(one, f), getattr(a, f), f)

    def force(frame, dx, slot):  # (of the world frame's gradient)
      contact = dx._impl.contact.replace(frame=frame)  # pylint: disable=protected-access
      dx = dx.tree_replace({'_impl.contact': contact})
      return support.contact_force(mx, dx, slot, to_world_frame=True).sum()

    dx = jax.tree.map(lambda x: x[0], batch)
    contact = dx._impl.contact  # pylint: disable=protected-access
    slot = int(np.argmax(contact.dim))
    grad = jax.jit(jax.grad(force), static_argnums=2)(contact.frame, dx, slot)
    rows = support.contact_force(mx, dx, slot).reshape(2, 3).sum(axis=0)
    _assert_close(grad[slot], np.tile(rows[:, None], 3), 1e-5, 1e-6)

  def test_scan_x64(self):
    """A step's Data has the types of put_data's and make_data's, with 64 bits
    also after a trace of the same engine with 32 (that scan keeps)."""
    scan = jax.jit(lambda mx, dx: jax.lax.scan(
        lambda dx, _: (mjx.step(mx, dx), None), dx, None, 2
    ))
    for x64 in (False, True):
      with jax.enable_x64(x64):
        mx = mjx.put_model(self.m, impl='nabla', spec=self.spec)
        d = _mj_state(self.m)
        mujoco.mj_forward(self.m, d)
        made = mjx.make_data(self.m, impl='nabla')
        for dx in (self._data(d), made.replace(qpos=jp.asarray(d.qpos))):
          dx, _ = scan(mx, dx)
          self.assertTrue(np.isfinite(dx.qpos).all())

  def test_without_spec(self):
    """A model in the engine's own form, its contacts all explicit pairs."""
    m = mujoco.MjModel.from_xml_string("""
      <mujoco><default><geom contype="0" conaffinity="0"/></default><worldbody>
        <geom name="floor" type="plane" size="1 1 1"/>
        <body pos="0 0 .098"><freejoint/><geom name="ball" size=".1"/></body>
      </worldbody><contact><pair geom1="floor" geom2="ball"/></contact></mujoco>
    """)
    d = mujoco.MjData(m)
    dx = mjx.put_data(m, d, impl='nabla')
    dx = jax.jit(mjx.step)(mjx.put_model(m, impl='nabla'), dx)
    mujoco.mj_step(m, d)
    self.assertEqual(d.ncon, 1)
    _assert_close(dx.qvel, d.qvel, 1e-5, 1e-5)

    m.opt.enableflags = mujoco.mjtEnableBit.mjENBL_SLEEP
    with self.assertRaisesRegex(ValueError, 'SLEEP'):
      mjx.put_model(m, impl='nabla')

  def test_refuses_unmodeled_fields(self):
    """Fields that the engine has no code for."""
    xml = (
        '<mujoco><worldbody><geom type="plane" size="1 1 1" {0}/><body>'
        '<joint name="j" axis="0 0 1" type="slide"/><geom size=".1"/></body>'
        '</worldbody><actuator><motor joint="j" {1}/></actuator></mujoco>'
    )
    for fields in (('surfacevel="1 0 0 0 0 0"', ''), ('adhesion="5"', ''),
                   ('', 'armature="1"'), ('', 'damping="1"')):
      with self.assertRaisesRegex(ValueError, 'T15'):
        m, spec = _models(xml.format(*fields))
        mjx.put_model(m, impl='nabla', spec=spec)
    elliptic = '<mujoco><option cone="elliptic"/>'
    m, spec = _models(elliptic + xml.format('', '')[len('<mujoco>') :])
    with self.assertRaisesRegex(NotImplementedError, 'elliptic'):
      mjx.put_model(m, impl='nabla', spec=spec)

  def test_refuses_batched_model(self):
    dx = self._data(_mj_state(self.m))
    damping = jp.stack([self.mx.dof_damping] * 2)
    step = lambda dmp: mjx.step(self.mx.replace(dof_damping=dmp), dx).qpos
    for f in (step, jax.jit(step), jax.checkpoint(step)):
      with self.assertRaises(NotImplementedError):
        jax.vmap(f)(damping)

  def test_mocap_contacts(self):
    """A mocap body collides at its mocap pose."""
    spec = self.spec.copy()
    target = spec.body('target')
    target.quat = [0.8, 0.6, 0.0, 0.0]
    geom = target.first_geom()
    geom.contype, geom.pos = 1, [0.0, 0.0, 0.01]
    m = spec.compile()
    mx = mjx.put_model(m, impl='nabla', spec=spec)
    step = jax.jit(nabla_forward.step, static_argnums=2)
    d = _mj_state(m, lift=0.5)
    mujoco.mj_kinematics(m, d)
    foot = d.geom_xpos[m.geom('foot2').id].copy()
    for offset, touches in ((0.07, True), (0.2, False)):
      d1 = mujoco.MjData(m)
      d1.qpos, d1.qvel, d1.ctrl = d.qpos, d.qvel, d.ctrl
      d1.mocap_pos[0] = foot + [offset, 0.0, 0.0]
      d1.mocap_quat[0] = [0.6, 0.0, 0.8, 0.0]
      dx = step(mx, mjx.put_data(m, d1, impl='nabla'), 2)
      mujoco.mj_forward(m, d1)
      self.assertEqual(bool(d1.ncon), touches)
      for _ in range(2):
        mujoco.mj_step(m, d1)
      _assert_close(dx.qvel, d1.qvel, 1e-3, 1e-3, f'offset {offset}')

  def test_mocap_forms(self):
    """An orientation other than a quaternion; a constraint to the body."""
    xml = """
      <mujoco><worldbody>
        <body name="wall" mocap="true" pos="0 0 .1" euler="0 0 90">
          <geom type="box" size=".5 .05 .1"/>
        </body>
        <body name="ball" pos="0 .3 .295"><freejoint/><geom size=".1"/></body>
      </worldbody>{}</mujoco>
    """
    _, d = self._assert_steps_as_mujoco(xml.format(''), seed=2)
    self.assertGreater(d.ncon, 0)
    weld = '<equality><weld body1="wall" body2="ball"/></equality>'
    tendon = """<tendon><spatial stiffness="100" springlength="1">
      <site site="a"/><site site="b"/></spatial></tendon>"""
    sites = (
        xml.replace('0 0 90">', '0 0 90"><site name="a"/>')
        .replace('<freejoint/>', '<freejoint/><site name="b"/>')
    )
    side = (
        sites.replace('pos="0 .3 .295">', 'pos="0 .3 .295"><site name="c"/>')
        .replace('<body name="wall"', '<site name="d"/><geom name="g" size=".01"'
                 ' contype="0" conaffinity="0"/><body name="wall"')
        .format(tendon.replace('a"/><', 'd"/><geom geom="g" sidesite="a"/><'))
    )
    for x in (xml.format(weld), sites.format(tendon), side):
      m, spec = _models(x)
      with self.assertRaisesRegex(NotImplementedError, 'mocap'):
        mjx.put_model(m, impl='nabla', spec=spec)

  def test_changed_model(self):
    """Changes to the MjModel reach the engine, or are refused."""
    m, spec = _models()
    m.geom('foot2').conaffinity = m.geom('foot2').contype = 0
    mx = mjx.put_model(m, impl='nabla', spec=spec)
    d = _mj_state(m)
    dx = jax.jit(nabla_forward.step, static_argnums=2)(
        mx, mjx.put_data(m, d, impl='nabla'), 5
    )
    for _ in range(5):
      mujoco.mj_step(m, d)
    _assert_close(dx.qvel, d.qvel, 1e-3, 1e-3)

    def deactivate(m):
      m.eq_active0[:] = 0

    self._assert_steps_as_mujoco(
        _XML.replace('<actuator>', '<equality><joint joint1="j1" joint2="j2"'
                     ' polycoef=".2 1 0 0 0"/></equality><actuator>'),
        deactivate,
    )

    def move(m):
      m.body_pos[m.body('low').id] += [0.02, 0, 0.01]
      m.site_pos[m.site('top').id] += [0, 0.03, 0]
      mujoco.mj_setConst(m, mujoco.MjData(m))

    # (the spring keeps the MjModel's rest length, of the poses before)
    self._assert_steps_as_mujoco("""
      <mujoco><worldbody>
        <site name="top" pos="0 0 1"/>
        <body name="high" pos="0 0 .8"><joint axis="0 1 0"/>
          <geom type="capsule" size=".02" fromto="0 0 0 .2 0 0"/>
          <body name="low" pos=".2 0 0"><joint axis="0 1 0"/>
            <geom type="capsule" size=".02" fromto="0 0 0 .2 0 0"/>
            <site name="tip" pos=".2 0 0"/>
          </body>
        </body>
      </worldbody>
      <tendon><spatial stiffness="50" damping=".1">
        <site site="top"/><site site="tip"/></spatial></tendon></mujoco>
    """, move)

    def raise_site(m):  # (without mj_setConst: the weights stay as they are)
      m.site_pos[m.site('top').id] += [0, 0, 0.1]

    self._assert_steps_as_mujoco("""
      <mujoco><worldbody>
        <site name="top" pos="0 0 1"/>
        <body><joint name="lift" type="slide" axis="0 0 1"/>
          <geom size=".1"/><site name="hook" pos="0 0 .1"/></body>
        <body pos="1 0 0"><joint name="side" type="slide" axis="0 0 1"/>
          <geom size=".1"/></body>
      </worldbody>
      <tendon>
        <spatial stiffness="50"><site site="top"/><site site="hook"/></spatial>
        <fixed name="both"><joint joint="lift" coef="1"/>
          <joint joint="side" coef="-1"/></fixed>
      </tendon>
      <equality><tendon tendon1="both"/></equality></mujoco>
    """, raise_site)

    m, spec = _models("""
      <mujoco><asset><mesh name="tet" vertex="0 0 0 .1 0 0 0 .1 0 0 0 .1"/>
      </asset><worldbody><geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .2"><freejoint/><geom type="mesh" mesh="tet"/></body>
      </worldbody></mujoco>
    """)
    m.mesh_vert[1, 0] *= 2
    with self.assertRaisesRegex(NotImplementedError, 'mesh_vert'):
      mjx.put_model(m, impl='nabla', spec=spec)

    m, spec = _models()
    m.geom_type[m.geom('foot2').id] = mujoco.mjtGeom.mjGEOM_BOX
    with self.assertRaisesRegex(NotImplementedError, 'geom_type'):
      mjx.put_model(m, impl='nabla', spec=spec)

  def test_build_options(self):
    """What models ask of the engine, in every combination: the sources of its
    libraries are generated, or a message says what it does not take."""
    from nablaengine import jax_ffi  # pylint: disable=g-import-not-at-top
    from nablaengine import soft_adjoint  # pylint: disable=g-import-not-at-top

    class Generated(Exception):
      pass

    sources, init, built = jax_ffi.library_sources, jax_ffi.init, {}

    def generate(*args, **kwargs):
      sources(*args, **kwargs)
      raise Generated

    def init_sources(**kwargs):
      built.update(kwargs)
      with mock.patch.dict(jax_ffi._STATE, clear=True):  # pylint: disable=protected-access
        with mock.patch.object(jax_ffi, 'library_sources', generate):
          init(**kwargs)

    hfield = '<geom type="hfield" hfield="hf"/>'
    box = '<body mocap="true"><geom type="box" size="1 1 .1"/></body>'
    grounds = (
        '<geom type="plane" size="1 1 1"/>', box, hfield,
        hfield + '<geom type="hfield" hfield="hf" pos="3 0 0"/>' + box,
    )
    many = '<body pos="{} 5 1"><freejoint/><geom size=".1"/></body>'
    many = ''.join(many.format(i) for i in range(10))
    refused = {
        'condim above 3': lambda touch, condim, **_: touch and condim > 3,
        'margin': lambda ground, margin, **_: 'hfield' in ground and margin,
        'mjGEOM_MESH': lambda ground, foot, **_: (
            'hfield' in ground and 'mesh' in foot),
        'at most 64 dofs': lambda soft, others, **_: soft and others,
        'terrain build': lambda ground, precontact, **_: (
            'hfield' in ground and precontact),
    }
    axes = dict(
        ground=grounds, condim=(1, 3, 4), touch=('', '<touch site="s"/>'),
        margin=('', 'margin=".02" gap=".01"'), others=('', many),
        foot=('size=".1"', 'type="box" size=".1 .1 .1"',
              'type="mesh" mesh="m"'),
    )
    for values in itertools.product(*axes.values()):
      case = dict(zip(axes, values))
      m, spec = _models("""
        <mujoco><default><geom condim="{condim}" {margin}/></default><asset>
          <mesh name="m" vertex="0 0 0 .1 0 0 0 .1 0 0 0 .1"/>
          <hfield name="hf" nrow="2" ncol="2" size="1 1 .1 .1"
            elevation="0 1 0 0"/>
        </asset><worldbody>{ground}<body name="foot" pos="0 0 .3"><freejoint/>
          <geom name="foot" {foot}/><site name="s"/><body pos=".2 0 0">
            <joint name="j" axis="0 1 0" range="-10 10" frictionloss=".1"/>
            <geom size=".1"/>
          </body></body>{others}</worldbody>
        <actuator><position joint="j" kp="1"/></actuator>
        <sensor>{touch}</sensor></mujoco>
      """.format(**case))
      softened = lambda precontact: soft_adjoint.library_sources(
          built['model'], precontact=precontact,
          **{k: built[k] for k in ('params', 'terrain', 'max_rows')},
      )
      for name, make in (
          ('engine', lambda: mjx.put_model(m, impl='nabla', spec=spec)),
          ('softened', lambda: softened(False)),
          ('precontact', lambda: softened(True)),
      ):
        case.update(soft=name != 'engine', precontact=name == 'precontact')
        why = [text for text, applies in refused.items() if applies(**case)]
        with self.subTest(name, **case):
          try:
            with mock.patch.object(jax_ffi, 'init', init_sources):
              make()
          except (ValueError, NotImplementedError) as e:
            self.assertTrue([x for x in why if x in str(e)], str(e))
          except Generated:
            self.assertEmpty(why)
          else:
            self.assertEmpty(why)
        if why and name == 'engine':
          break

  def test_two_models(self):
    """Another model in the same process has its own engine."""
    m2 = mujoco.MjModel.from_xml_string(_XML)
    m2.dof_damping[6:] = 3.0
    mx2 = mjx.put_model(m2, impl='nabla', spec=mujoco.MjSpec.from_string(_XML))
    d = _mj_state(self.m, lift=0.5)
    step = jax.jit(nabla_forward.step, static_argnums=2)
    for m, mx in ((self.m, self.mx), (m2, mx2), (self.m, self.mx)):
      dx = step(mx, mjx.put_data(m, d, impl='nabla'), 5)
      d1 = mujoco.MjData(m)
      d1.qpos, d1.qvel, d1.ctrl = d.qpos, d.qvel, d.ctrl
      for _ in range(5):
        mujoco.mj_step(m, d1)
      _assert_close(dx.qvel, d1.qvel, 1e-3, 1e-4)

  def test_threads(self):
    """Threads that trace steps of two models each get their own engine."""
    ms = []
    for g in (-9.81, -1.0):
      m, spec = _models(_XML)
      m.opt.gravity[2] = g
      ms.append(mjx.put_model(m, impl='nabla', spec=spec))
    d = mjx.make_data(m, impl='nabla')
    switch = sys.getswitchinterval()
    self.addCleanup(sys.setswitchinterval, switch)

    def qvel(i):
      fn = jax.jit(lambda q: nabla_forward.step(ms[i], d.replace(qpos=q)).qvel)
      return np.asarray(fn(d.qpos.at[2].add(1.0)))

    alone = [qvel(0), qvel(1)]
    self.assertFalse(np.allclose(*alone))
    sys.setswitchinterval(1e-6)
    order = [0, 1] * 5
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
      for i, v in zip(order, pool.map(qvel, order)):
        np.testing.assert_array_equal(v, alone[i])

  def test_geom_ids(self):
    """Models that differ in geoms the engine does not have share no engine."""
    xml = (
        '<mujoco><worldbody>{}<geom type="plane" size="1 1 1"/><body '
        'pos="0 0 .099"><freejoint/><geom name="ball" size=".1"/></body>'
        '</worldbody><sensor><contact geom1="ball" data="found"/></sensor>'
        '</mujoco>'
    )
    visual = '<geom size=".01" contype="0" conaffinity="0"/>'
    for geoms in ('', visual, 2 * visual):
      dx, d = self._assert_steps_as_mujoco(xml.format(geoms), seed=1)
      geom = dx._impl.contact.geom[: d.ncon]  # pylint: disable=protected-access
      np.testing.assert_array_equal(geom, d.contact.geom)

  def _hfield_states(self, m, n=16, tilt=0.2):
    """States of the body tilted on the heightfield, 1 to 3 mm into it."""
    rng = np.random.default_rng(3)
    for x, y in rng.uniform(-0.3, 0.3, (n, 2)):
      quat = np.array([1.0, *rng.uniform(-tilt, tilt, 3)])
      d = mujoco.MjData(m)
      d.qpos[:] = [x, y, 0.3, *quat / np.linalg.norm(quat)]
      while not d.ncon or d.contact.dist.min() > -0.001:
        d.qpos[2] -= 0.002
        mujoco.mj_forward(m, d)
      d1 = mujoco.MjData(m)
      d1.qpos, d1.qvel = d.qpos, rng.normal(0.0, 0.1, 6)
      yield d1

  def _contacts(self, mx, d):
    """The engine's contacts at d: rows of distance, normal and position."""
    from nablaengine import jax_ffi  # pylint: disable=g-import-not-at-top

    f32 = lambda x: jp.asarray(np.asarray(x, np.float32))[None]
    engine = nabla_io.engine(mx)
    jax_ffi.select(engine.info['key'])
    out = jax_ffi.forward(
        f32(d.qpos), f32(d.qvel), f32(d.qacc_warmstart), jp.zeros((1, 0)),
        jp.ones((1,)), f32(engine.com0), iterations=10, substeps=1,
        contacts=True,
    )
    table = jax_ffi.contact_table(out[4])
    columns = [np.asarray(table[k][0]) for k in ('dist', 'normal', 'pos')]
    return np.c_[tuple(columns)][np.asarray(table['valid'][0])]

  def test_heightfield_contacts(self):
    """MuJoCo's contacts: one per prism that the geom touches."""
    for name, xml in _HFIELD_XMLS.items():
      m, spec = _models(xml)
      mx = mjx.put_model(m, impl='nabla', spec=spec)
      columns = slice(None)
      if name == 'box':
        # MuJoCo 3.17's native CCD reports up to 3 mm too little depth for a
        # box in a prism; libccd's depth is right, its normal and position are
        # approximate.
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
        columns = slice(1)
      for i, d in enumerate(self._hfield_states(m)):
        mujoco.mj_forward(m, d)
        got = self._contacts(mx, d)
        want = np.c_[d.contact.dist, d.contact.frame[:, :3], d.contact.pos]
        self.assertLen(got, d.ncon, f'{name} {i}')
        for row in want:
          nearest = got[np.abs(got - row).max(axis=1).argmin()]
          _assert_close(nearest[columns], row[columns], 0, 1e-4, f'{name} {i}')

  def test_heightfield_data(self):
    """put_data takes more contacts than MJX JAX has for a heightfield."""
    m, _ = _models(_HFIELD_XMLS['box'])
    for d in self._hfield_states(m, 4, tilt=0.02):
      mujoco.mj_forward(m, d)
      dx = mjx.put_data(m, d, impl='nabla')
      n, dist = d.ncon, dx._impl.contact.dist  # pylint: disable=protected-access
      _assert_close(dist[:n], np.sort(d.contact.dist), 0, 1e-6)
      np.testing.assert_array_equal(dist[n:], 1)

  def test_heightfield_upright_box(self):
    """A box face along the prisms' vertical edges: contacts are on the box."""
    m, spec = _models(_HFIELD_XMLS['box'])
    mx = mjx.put_model(m, impl='nabla', spec=spec)
    size = m.geom('body').size
    walls = 0
    rng = np.random.default_rng(5)
    for x, y, angle in rng.uniform(-0.3, 0.3, (32, 3)):
      d = mujoco.MjData(m)
      d.qpos[:] = [x, y, 0.05, np.cos(angle), 0, 0, np.sin(angle)]
      mujoco.mj_forward(m, d)
      for dist, *normal, px, py, pz in self._contacts(mx, d):
        local = d.geom('body').xmat.reshape(3, 3).T @ (
            [px, py, pz] - d.geom('body').xpos
        )
        self.assertTrue((np.abs(local) < size - dist / 2 + 1e-5).all())
        walls += abs(normal[2]) < 1e-3
    self.assertGreater(walls, 0)

  def test_heightfield_models(self):
    """Two terrains of one model, two heightfields with a plane in one, and the
    contacts' solver parameters and an excluded body on a heightfield."""
    m1, spec = _models(_HFIELD_XMLS['sphere'])
    m2 = spec.compile()
    m2.hfield_data[:] = m2.hfield_data[::-1].copy()
    spec3 = spec.copy()
    spec3.worldbody.add_geom(  # overlaps the first; its own friction
        type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname='hf', pos=[0.3, 0, 0],
        friction=[0.2, 0.005, 0.0001], priority=1,
    )
    spec3.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], pos=[0, 0, 0.03]
    )
    spec4 = spec.copy()  # mixed solver parameters; a welded body, excluded
    spec4.geoms[0].solmix, spec4.geoms[0].solref = 3, [0.03, 1]
    ball = spec4.bodies[1]
    ball.add_body(name='welded').add_geom(size=[0.2, 0, 0], mass=0.1)
    spec4.add_exclude(bodyname1='world', bodyname2='welded')
    models = [
        (m1, spec), (m2, spec), (spec3.compile(), spec3),
        (spec4.compile(), spec4),
    ]
    models = [(m, mjx.put_model(m, impl='nabla', spec=s)) for m, s in models]
    step = jax.jit(nabla_forward.step)
    for m, mx in models + models[:1]:
      touched = set()
      for i, d in enumerate(self._hfield_states(m)):
        dx = step(mx, mjx.put_data(m, d, impl='nabla'))
        mujoco.mj_step(m, d)
        touched.update(d.contact.geom.ravel())
        _assert_close(dx.qvel, d.qvel, 1e-3, 1e-3, f'{m.ngeom} geoms, {i}')
      self.assertLen(touched, m.ngeom - m.nexclude)

  def test_heightfield_grad(self):
    """The step's gradient in the pose, through the contacts' geometry."""
    w = jp.asarray(np.random.default_rng(4).normal(size=6), jp.float32)
    for name, xml in _HFIELD_XMLS.items():
      m, spec = _models(xml)
      mx = mjx.put_model(m, impl='nabla', spec=spec)

      def loss(qpos, dx, mx=mx):
        return nabla_forward.step(mx, dx.replace(qpos=qpos)).qvel @ w

      value_and_grad = jax.jit(jax.value_and_grad(loss))
      for i, d in enumerate(self._hfield_states(m, n=16, tilt=2.0)):
        dx = mjx.put_data(m, d, impl='nabla')
        _, grad = value_and_grad(dx.qpos, dx)
        eps = 1e-5  # (contacts start and end within larger steps)
        fd = np.zeros(7)
        for k, e in enumerate(np.eye(7, dtype=np.float32)):
          hi, _ = value_and_grad(dx.qpos + eps * e, dx)
          lo, _ = value_and_grad(dx.qpos - eps * e, dx)
          fd[k] = (hi - lo) / (2 * eps)
        atol = 1e-2 * max(np.abs(fd).max(), 1.0)
        _assert_close(grad, fd, 0, atol, f'{name} {i}')

  def test_heightfield_gradient_options(self):
    """Smoothing on a terrain build: the hard gradient at a vanishing band."""
    m, spec = _models(_HFIELD_XMLS['box'])
    mx = mjx.put_model(m, impl='nabla', spec=spec)
    w = jp.asarray(np.random.default_rng(4).normal(size=6), jp.float32)

    def grad(dx, **opt):
      mo = mx.replace(opt=mx.opt.replace(**opt))
      loss = lambda q: nabla_forward.step(mo, dx.replace(qpos=q)).qvel @ w
      return jax.grad(loss)(dx.qpos)

    changed = 0.0
    for i, d in enumerate(self._hfield_states(m, n=6)):
      dx = mjx.put_data(m, d, impl='nabla')
      hard = grad(dx)
      scale = np.abs(hard).max()
      small = grad(dx, stickslip_softness=1e-6)
      _assert_close(small / scale, hard / scale, 0, 1e-3, str(i))
      soft = grad(dx, stickslip_softness=0.2, liftoff_softness=0.2)
      self.assertTrue(np.isfinite(soft).all())
      changed = max(changed, np.abs(soft - hard).max() / scale)
    self.assertGreater(changed, 1e-2)
    with self.assertRaisesRegex(ValueError, 'terrain'):
      grad(dx, precontact_solimp=jp.array([0.0, 0.02, 1.0, 1.0, 10.0]))

  def test_two_heightfields_gradient_options(self):
    """Smoothing on the second of two heightfields: as on it alone."""
    _, spec = _models(_HFIELD_XMLS['box'])
    two = spec.copy()
    two.geoms[0].pos = [5, 0, 0]  # (away from the body)
    two.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname='hf')
    models = [(s.compile(), s) for s in (spec, two)]
    models = [(m, mjx.put_model(m, impl='nabla', spec=s)) for m, s in models]
    w = jp.asarray(np.random.default_rng(4).normal(size=6), jp.float32)

    def grad(m, mx, d, **opt):
      mx = mx.replace(opt=mx.opt.replace(**opt))
      dx = mjx.put_data(m, d, impl='nabla')
      loss = lambda q: nabla_forward.step(mx, dx.replace(qpos=q)).qvel @ w
      return jax.grad(loss)(dx.qpos)

    for d in self._hfield_states(models[0][0], n=4):
      for soft in (0.0, 1e-6, 0.2):
        opt = dict(stickslip_softness=soft, liftoff_softness=soft)
        one, other = (grad(m, mx, d, **opt) for m, mx in models)
        _assert_close(other, one, 0, 1e-3 * np.abs(one).max(), str(soft))


if __name__ == '__main__':
  absltest.main()
