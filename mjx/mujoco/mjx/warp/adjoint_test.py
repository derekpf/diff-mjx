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
"""Tests for the reverse mode of the Warp step."""

import copy
import functools
import os

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
from mujoco.mjx._src import io
import mujoco.mjx.warp as mjxw
import numpy as np

try:
  import mujoco.mjx.third_party.mujoco_warp as mjw  # pylint: disable=g-import-not-at-top
  from mujoco.mjx.warp import warp as wp  # pylint: disable=g-import-not-at-top,g-importing-member
except ImportError:
  mjw, wp = None, None

_FORCE_TEST = os.environ.get('MJX_WARP_FORCE_TEST', '0') == '1'

# A free box resting on a plane (contacts and friction), a damped hinge with a
# motor, a frame sensor on the box and a joint sensor.
_XML = """
<mujoco>
  <option timestep=".01" integrator="{integrator}"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <body pos="0 0 .1" euler="4 -3 10">
      <freejoint/>
      <geom name="box" type="box" size=".1 .08 .05" mass="1"/>
      <site name="imu" pos=".02 .01 .03"/>
    </body>
    <body name="arm" pos="1 0 .5">
      <joint name="hinge" type="hinge" axis="0 1 0" damping=".1"/>
      <geom type="capsule" fromto="0 0 0 .2 0 0" size=".02" mass=".5"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator><motor joint="hinge"/></actuator>
  <sensor>
    <framepos objtype="site" objname="imu"/>
    <jointpos joint="hinge"/>
  </sensor>
</mujoco>
"""
# A spool on a hinge pays a tendon out over an idler (a wrapping chain that
# starts with the spool) to a weight on two slides, which a cable (a spatial
# tendon with spring range [0, L]) pulls down.
_TENDON_XML = """
<mujoco>
  <option timestep=".005" integrator="{integrator}"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body pos="0 0 1">
      <joint name="drum" axis="0 1 0" damping=".05"/>
      <geom name="drum" type="cylinder" size=".04 .04" zaxis="0 1 0" mass=".2"/>
      <site name="anchor" pos="0 0 -.04"/>
    </body>
    <geom name="idler" type="cylinder" size=".025 .02" pos=".15 0 .85"
          zaxis="0 1 0"/>
    <site name="side" pos=".21 0 .85"/>
    <body pos=".175 .02 .5">
      <joint type="slide" axis="0 0 1" damping=".5"/>
      <joint type="slide" axis="1 0 0" damping=".5"/>
      <geom type="box" size=".03 .03 .03" mass=".1"/>
      <site name="hook" pos="0 0 .03"/>
      <site name="bottom" pos="0 0 -.03"/>
    </body>
    <site name="ground" pos=".175 0 0"/>
  </worldbody>
  <tendon>
    <spatial name="rope" stiffness="40" damping="2">
      <site site="anchor"/>
      <geom geom="drum" turns="2"/>
      <geom geom="idler" sidesite="side"/>
      <site site="hook"/>
    </spatial>
    <spatial name="cable" stiffness="40" damping="2" springlength="0 .3">
      <site site="bottom"/>
      <site site="ground"/>
    </spatial>
  </tendon>
  <actuator><motor joint="drum"/></actuator>
  <sensor>
    <tendonpos tendon="rope"/>
    <tendonpos tendon="cable"/>
  </sensor>
</mujoco>
"""
_NACONMAX, _NJMAX = 64, 64
# Outputs whose cotangents the losses below seed.
_OUTPUTS = (
    'qpos',
    'qvel',
    'sensordata',
    'actuator_force',
    'qfrc_actuator',
    'xpos',
    'xipos',
    'geom_xpos',
    'xanchor',
    'subtree_com',
)


class AdjointTest(parameterized.TestCase):

  def _skip(self):
    if not _FORCE_TEST:
      if not mjxw.WARP_INSTALLED:
        self.skipTest('Warp not installed.')
      if not io.has_cuda_gpu_device():
        self.skipTest('No CUDA GPU device available.')

  def _setup(self, integrator, nworld, horizon, model='contacts'):
    xml = _XML if model == 'contacts' else _TENDON_XML
    mjm = mujoco.MjModel.from_xml_string(xml.format(integrator=integrator))
    mjd = mujoco.MjData(mjm)
    for _ in range(10):
      mujoco.mj_step(mjm, mjd)
    if model == 'contacts':
      self.assertGreater(mjd.ncon, 0)
    else:
      # The rope winds on the drum and wraps the idler; the cable is stretched.
      np.testing.assert_array_equal(mjd.ten_wrapnum, [6, 2])
      self.assertGreater(mjd.ten_length[1], 0.3)
    rng = np.random.default_rng(0)
    qvel = mjd.qvel + rng.uniform(-0.3, 0.3, (nworld, mjm.nv))
    ctrls = rng.uniform(-1.0, 1.0, (horizon, nworld, mjm.nu))
    weights = {
        'qpos': (nworld, mjm.nq),
        'qvel': (nworld, mjm.nv),
        'sensordata': (nworld, mjm.nsensordata),
        'actuator_force': (nworld, mjm.nu),
        'qfrc_actuator': (nworld, mjm.nv),
        'xpos': (nworld, mjm.nbody, 3),
        'xipos': (nworld, mjm.nbody, 3),
        'geom_xpos': (nworld, mjm.ngeom, 3),
        'xanchor': (nworld, mjm.njnt, 3),
        'subtree_com': (nworld, mjm.nbody, 3),
    }
    weights = {k: rng.uniform(-1.0, 1.0, s) for k, s in weights.items()}
    f32 = lambda x: np.asarray(x, np.float32)
    return mjm, mjd, f32(qvel), f32(ctrls), {k: f32(w) for k, w in weights.items()}

  def _tape_gradients(self, mjm, mjd, qvel, ctrls, weights):
    """Returns the loss and its qvel and ctrl gradients by MuJoCo Warp's tape."""
    nworld, horizon = qvel.shape[0], ctrls.shape[0]
    m = mjw.put_model(mjm)
    kw = dict(nworld=nworld, naconmax=_NACONMAX, njmax=_NJMAX)
    datas = [mjw.make_data(mjm, **kw) for _ in range(horizon + 1)]
    src = mjw.put_data(mjm, mjd, **kw)
    for name in ('qpos', 'act', 'qacc_warmstart', 'time'):
      wp.copy(getattr(datas[0], name), getattr(src, name))
    datas[0].qvel.assign(qvel)
    bc = mjw.create_backward_context(m, datas[0])
    datas[0].qvel.requires_grad = True
    ctrl = [wp.array(c, dtype=float, requires_grad=True) for c in ctrls]
    for name in _OUTPUTS:
      getattr(datas[-1], name).requires_grad = True
    with wp.Tape() as tape:
      for k in range(horizon):
        d_in = copy.copy(datas[k])
        d_in.ctrl = ctrl[k]
        mjw.step(m, d_in, datas[k + 1], bc=bc)
    loss = sum(
        float(np.sum(w * getattr(datas[-1], k).numpy()))
        for k, w in weights.items()
    )
    tape.backward(
        grads={
            getattr(datas[-1], k): wp.array(
                w, dtype=getattr(datas[-1], k).dtype
            )
            for k, w in weights.items()
        }
    )
    return (
        loss,
        datas[0].qvel.grad.numpy(),
        np.stack([c.grad.numpy() for c in ctrl]),
    )

  @parameterized.product(
      integrator=('Euler', 'implicitfast', 'RK4'),
      horizon=(1, 4),
      model=('contacts', 'tendons'),
  )
  def test_grad_matches_warp_tape(self, integrator, horizon, model):
    """jit(grad) of a vmapped, scanned step matches MuJoCo Warp's tape."""
    self._skip()
    nworld = 4
    mjm, mjd, qvel, ctrls, weights = self._setup(
        integrator, nworld, horizon, model
    )
    m = mjx.put_model(mjm, impl='warp')
    dx = mjx.put_data(
        mjm, mjd, impl='warp', naconmax=_NACONMAX, njmax=_NJMAX
    )

    def loss(qvel, ctrls):
      d = jax.vmap(lambda v: dx.replace(qvel=v))(qvel)

      def body(d, c):
        d = jax.vmap(mjx.step, in_axes=(None, 0))(m, d.replace(ctrl=c))
        return d, None

      d, _ = jax.lax.scan(body, d, ctrls)
      return sum(jp.sum(w * getattr(d, k)) for k, w in weights.items())

    grad = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))
    # The second call replays the backward's captured graph, which must not
    # change the cotangents it was given.
    for _ in range(2):
      value, (g_qvel, g_ctrl) = grad(qvel, ctrls)
      expected = self._tape_gradients(mjm, mjd, qvel, ctrls, weights)
      # MJX's in-place RK4 step and MuJoCo Warp's separate-output one round
      # differently over a few contact steps.
      tol = 1e-4 if integrator == 'RK4' else 1e-5
      np.testing.assert_allclose(value, expected[0], rtol=tol)
      for actual, want in ((g_qvel, expected[1]), (g_ctrl, expected[2])):
        scale = np.abs(want).max()
        self.assertGreater(scale, 0.0)
        np.testing.assert_allclose(actual, want, rtol=0, atol=tol * scale)

  def test_unbatched_grad(self):
    """A single world differentiates like a batch of one."""
    self._skip()
    mjm, mjd, qvel, ctrls, weights = self._setup('Euler', 1, 1)
    m = mjx.put_model(mjm, impl='warp')
    dx = mjx.put_data(
        mjm, mjd, impl='warp', naconmax=_NACONMAX, njmax=_NJMAX
    )

    def loss(qvel, ctrl):
      d = mjx.step(m, dx.replace(qvel=qvel, ctrl=ctrl))
      return sum(jp.sum(w[0] * getattr(d, k)) for k, w in weights.items())

    g_qvel, g_ctrl = jax.jit(jax.grad(loss, argnums=(0, 1)))(
        qvel[0], ctrls[0, 0]
    )
    _, want_qvel, want_ctrl = self._tape_gradients(
        mjm, mjd, qvel, ctrls, weights
    )
    np.testing.assert_allclose(g_qvel, want_qvel[0], atol=1e-5)
    np.testing.assert_allclose(g_ctrl, want_ctrl[0, 0], atol=1e-5)

  @parameterized.parameters(False, True)
  def test_vmap_of_scanned_steps(self, vmap_of_grad):
    """A vmap of a scan of unbatched steps runs and differentiates.

    The scan body is traced before the vmap batches it, so the steps in it see
    unbatched Data.

    Args:
      vmap_of_grad: whether to vmap the gradient instead of differentiating the
        vmap.
    """
    self._skip()
    nworld, horizon = 2, 2
    mjm, mjd, qvel, ctrls, weights = self._setup('Euler', nworld, horizon)
    m = mjx.put_model(mjm, impl='warp')
    dx = mjx.put_data(
        mjm, mjd, impl='warp', naconmax=_NACONMAX, njmax=_NJMAX
    )

    def world_loss(qvel, ctrls, weights):
      def body(d, c):
        return mjx.step(m, d.replace(ctrl=c)), None

      d, _ = jax.lax.scan(body, dx.replace(qvel=qvel), ctrls)
      return sum(jp.sum(w * getattr(d, k)) for k, w in weights.items())

    ctrls_w = ctrls.swapaxes(0, 1)
    if vmap_of_grad:
      grad = jax.vmap(jax.grad(world_loss, argnums=(0, 1)))
    else:
      grad = jax.grad(
          lambda *a: jp.sum(jax.vmap(world_loss)(*a)), argnums=(0, 1)
      )
    g_qvel, g_ctrl = jax.jit(grad)(qvel, ctrls_w, weights)
    _, want_qvel, want_ctrl = self._tape_gradients(
        mjm, mjd, qvel, ctrls, weights
    )
    np.testing.assert_allclose(g_qvel, want_qvel, atol=1e-5)
    np.testing.assert_allclose(g_ctrl.swapaxes(0, 1), want_ctrl, atol=1e-5)

  @parameterized.parameters(
      'cvel', 'qfrc_bias', 'qfrc_passive', '_impl.contact__dist'
  )
  def test_dropped_cotangent_is_nan(self, field):
    """A loss on an output the backward ignores makes the gradients NaN."""
    self._skip()
    mjm, mjd, qvel, ctrls, _ = self._setup('Euler', 2, 2)
    m = mjx.put_model(mjm, impl='warp')
    dx = mjx.put_data(
        mjm, mjd, impl='warp', naconmax=_NACONMAX, njmax=_NJMAX
    )

    def loss(qvel, ctrls, scale):
      d = jax.vmap(lambda v: dx.replace(qvel=v))(qvel)

      def body(d, c):
        d = jax.vmap(mjx.step, in_axes=(None, 0))(m, d.replace(ctrl=c))
        return d, None

      d, _ = jax.lax.scan(body, d, ctrls)
      # time and the matrices sync_warp_xmat recomputes from differentiated
      # quaternions are differentiated.
      value = jp.sum(d.qpos) + jp.sum(d.time) + jp.sum(d.xmat)
      value += jp.sum(d.site_xmat) + jp.sum(d.geom_xmat) + jp.sum(d.ximat)
      return value + scale * jp.sum(functools.reduce(getattr, field.split('.'), d))

    grad = jax.jit(jax.grad(loss, argnums=(0, 1)))
    for g in grad(qvel, ctrls, 0.0):
      self.assertTrue(np.all(np.isfinite(g)))
    for g in grad(qvel, ctrls, 1.0):
      self.assertTrue(np.all(np.isnan(g)))

  def test_synced_matrices(self):
    """The matrices the guard skips are those sync_warp_xmat recomputes."""
    self._skip()
    from mujoco.mjx._src import support  # pylint: disable=g-import-not-at-top
    from mujoco.mjx.warp import adjoint  # pylint: disable=g-import-not-at-top

    mjm, mjd, _, _, _ = self._setup('Euler', 1, 1)
    d = mjx.put_data(mjm, mjd, impl='warp', naconmax=_NACONMAX, njmax=_NJMAX)
    synced = support.sync_warp_xmat(d)
    changed = {
        '.'.join(k.name for k in p)
        for (p, x), y in zip(
            jax.tree_util.tree_flatten_with_path(d)[0], jax.tree.leaves(synced)
        )
        if x is not y
    }
    self.assertEqual(changed, adjoint._SYNCED_MATRICES)  # pylint: disable=protected-access

  def test_primal_matches_forward_step(self):
    """The differentiable step computes what the Warp step does under vmap."""
    self._skip()
    from mujoco.mjx.warp import forward  # pylint: disable=g-import-not-at-top

    mjm, mjd, qvel, _, _ = self._setup('Euler', 4, 1)
    m = mjx.put_model(mjm, impl='warp')
    dx = mjx.put_data(
        mjm, mjd, impl='warp', naconmax=_NACONMAX, njmax=_NJMAX
    )
    d = jax.vmap(lambda v: dx.replace(qvel=v))(qvel)
    step = lambda f: jax.jit(jax.vmap(f, in_axes=(None, 0)))(m, d)
    from mujoco.mjx.warp import adjoint  # pylint: disable=g-import-not-at-top

    a, b = step(forward.step), step(adjoint.step)
    for k in ('qpos', 'qvel', 'qacc', 'sensordata'):
      np.testing.assert_array_equal(getattr(a, k), getattr(b, k))


if __name__ == '__main__':
  absltest.main()
