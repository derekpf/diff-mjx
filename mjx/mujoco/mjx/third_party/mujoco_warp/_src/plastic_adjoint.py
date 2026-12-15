# Copyright 2026 The Newton Developers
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
"""Reverse of the plastic spring references of joints and tendons.

After the position update, forward.advance moves a yielded spring reference toward the new
position by return mapping: a hinge or slide reference to q -+ yield, a ball reference along
quat_sub toward the new orientation, and a tendon's dead band by the length past its yield
(fixed tendons use the new qpos; other tendons ten_length + dt * ten_J @ qvel). References that
do not yield pass through. Their cotangents go to the input references, to the new qpos and qvel
before the integration reverse, and to tendon lengths and Jacobians as residuals.
"""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import sleep_adjoint
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import JointType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import WrapType

wp.set_module_options({"enable_backward": True})


def plastic_active(m: Model) -> bool:
  """Returns whether the step updates plastic references."""
  return bool(m.nplastic) and not (m.opt.disableflags & DisableBit.SPRING)


@wp.func
def _ball_contract(quat: wp.quat, reference: wp.quat, yield_: float, bar: wp.quat):
  """Contracts forward._next_plastic_joint's yielded ball reference with its cotangent."""
  rotation = math.quat_sub(wp.normalize(quat), reference)
  distance = wp.length(rotation)
  # math.quat_integrate(reference, rotation, (distance - yield) / distance), for distance > yield.
  axis = rotation / distance
  half = 0.5 * (distance - yield_)
  step = wp.quat(wp.cos(half), axis[0] * wp.sin(half), axis[1] * wp.sin(half), axis[2] * wp.sin(half))
  moved = wp.normalize(math.mul_quat(wp.normalize(reference), step))
  return bar[0] * moved[0] + bar[1] * moved[1] + bar[2] * moved[2] + bar[3] * moved[3]


@wp.func
def _band_contract(length: float, lower: float, upper: float, yield_: float, bar: wp.vec2):
  """Contracts forward._next_plastic_tendon's dead band with its cotangent."""
  x = wp.where(length > upper, length - upper, wp.where(length < lower, length - lower, 0.0))
  new_lower, new_upper = lower, upper
  if x > yield_:
    delta = x - yield_
    if lower != 0.0 or upper <= 0.0:
      new_lower = lower + delta
    new_upper = upper + delta
  elif x < -yield_:
    delta = x + yield_
    new_lower = lower + delta
    new_upper = upper + delta
  return bar[0] * new_lower + bar[1] * new_upper


@wp.kernel
def _passthrough(plastic_bar: wp.array2d[float], adj_plastic_out: wp.array2d[float]):
  worldid, i = wp.tid()
  adj_plastic_out[worldid, i] += plastic_bar[worldid, i]


@wp.kernel
def _plastic_joint_vjp(
  # Model:
  jnt_type: wp.array[int],
  jnt_qposadr: wp.array[int],
  jnt_dofadr: wp.array[int],
  jnt_plasticadr: wp.array[int],
  jnt_springyield: wp.array2d[float],
  # Data in:
  qpos_in: wp.array2d[float],
  plastic_in: wp.array2d[float],
  # In:
  plastic_bar: wp.array2d[float],
  sleep_dof_mask: wp.array2d[int],
  # Out:
  adj_qpos_out: wp.array2d[float],
  adj_plastic_out: wp.array2d[float],
):
  """qpos_in is the new position; a yielded reference replaces the pass-through cotangent.

  As forward._next_plastic_joint, joints of trees asleep through the step keep their references.
  """
  worldid, jntid = wp.tid()
  padr = jnt_plasticadr[jntid]
  if padr < 0:
    return
  if sleep_dof_mask:
    if sleep_dof_mask[worldid, jnt_dofadr[jntid]] == sleep_adjoint.ASLEEP:
      return
  yield_ = wp.max(0.0, jnt_springyield[worldid % jnt_springyield.shape[0], jntid])
  qadr = jnt_qposadr[jntid]
  jnttype = jnt_type[jntid]
  if jnttype == JointType.SLIDE or jnttype == JointType.HINGE:
    x = qpos_in[worldid, qadr] - plastic_in[worldid, padr]
    if x > yield_ or x < -yield_:
      bar = plastic_bar[worldid, padr]
      adj_qpos_out[worldid, qadr] += bar
      adj_plastic_out[worldid, padr] -= bar
  elif jnttype == JointType.BALL:
    quat = wp.quat(qpos_in[worldid, qadr], qpos_in[worldid, qadr + 1], qpos_in[worldid, qadr + 2], qpos_in[worldid, qadr + 3])
    reference = wp.quat(
      plastic_in[worldid, padr], plastic_in[worldid, padr + 1], plastic_in[worldid, padr + 2], plastic_in[worldid, padr + 3]
    )
    if wp.length(math.quat_sub(wp.normalize(quat), reference)) > yield_:
      quat_out_bar = wp.quat(
        plastic_bar[worldid, padr],
        plastic_bar[worldid, padr + 1],
        plastic_bar[worldid, padr + 2],
        plastic_bar[worldid, padr + 3],
      )
      grads = wp.grad(_ball_contract)(quat, reference, yield_, quat_out_bar)
      quat_bar, reference_bar = grads[0], grads[1]
      for i in range(4):
        adj_qpos_out[worldid, qadr + i] += quat_bar[i]
        adj_plastic_out[worldid, padr + i] += reference_bar[i] - quat_out_bar[i]


@wp.func
def _tendon_asleep(
  # Model:
  ntree: int,
  tree_dofadr: wp.array[int],
  tendon_treenum: wp.array[int],
  tendon_treeid: wp.array[wp.vec2i],
  # In:
  sleep_dof_mask: wp.array2d[int],
  worldid: int,
  tenid: int,
) -> bool:
  """Whether forward._next_plastic_tendon skipped the tendon for sleeping trees."""
  treenum = tendon_treenum[tenid]
  if treenum > 2:
    return False
  if treenum == 0:
    # Skipped whenever any tree sleeps.
    for tree in range(ntree):
      if sleep_dof_mask[worldid, tree_dofadr[tree]] == sleep_adjoint.ASLEEP:
        return True
    return False
  ids = tendon_treeid[tenid]
  asleep = sleep_dof_mask[worldid, tree_dofadr[ids[0]]] == sleep_adjoint.ASLEEP
  if treenum == 2:
    asleep = asleep and sleep_dof_mask[worldid, tree_dofadr[ids[1]]] == sleep_adjoint.ASLEEP
  return asleep


@wp.kernel
def _plastic_tendon_vjp(
  # Model:
  ntree: int,
  opt_timestep: wp.array[float],
  jnt_qposadr: wp.array[int],
  tree_dofadr: wp.array[int],
  tendon_adr: wp.array[int],
  tendon_num: wp.array[int],
  tendon_plasticadr: wp.array[int],
  tendon_treenum: wp.array[int],
  tendon_treeid: wp.array[wp.vec2i],
  ten_J_rownnz: wp.array[int],
  ten_J_rowadr: wp.array[int],
  ten_J_colind: wp.array[int],
  tendon_springyield: wp.array2d[float],
  wrap_type: wp.array[int],
  wrap_objid: wp.array[int],
  wrap_prm: wp.array2d[float],
  # Data in:
  qpos_in: wp.array2d[float],
  qvel_in: wp.array2d[float],
  plastic_in: wp.array2d[float],
  ten_J_in: wp.array2d[float],
  ten_length_in: wp.array2d[float],
  # In:
  plastic_bar: wp.array2d[float],
  sleep_dof_mask: wp.array2d[int],
  # Out:
  adj_qpos_out: wp.array2d[float],
  adj_qvel_out: wp.array2d[float],
  adj_plastic_out: wp.array2d[float],
  res_ten_length_out: wp.array2d[float],
  res_ten_J_out: wp.array2d[float],
):
  """qpos_in and qvel_in are the new state; ten_length_in and ten_J_in are the step's."""
  worldid, tenid = wp.tid()
  padr = tendon_plasticadr[tenid]
  if padr < 0:
    return
  if sleep_dof_mask:
    if _tendon_asleep(ntree, tree_dofadr, tendon_treenum, tendon_treeid, sleep_dof_mask, worldid, tenid):
      return
  yield_ = wp.max(0.0, tendon_springyield[worldid % tendon_springyield.shape[0], tenid])
  adr = tendon_adr[tenid]
  fixed = wrap_type[adr] == WrapType.JOINT
  length = float(0.0)
  if fixed:
    for j in range(tendon_num[tenid]):
      length += wrap_prm[worldid % wrap_prm.shape[0], adr + j] * qpos_in[worldid, jnt_qposadr[wrap_objid[adr + j]]]
  else:
    dt = opt_timestep[worldid % opt_timestep.shape[0]]
    length = ten_length_in[worldid, tenid]
    for k in range(ten_J_rowadr[tenid], ten_J_rowadr[tenid] + ten_J_rownnz[tenid]):
      length += dt * ten_J_in[worldid, k] * qvel_in[worldid, ten_J_colind[k]]
  bar = wp.vec2(plastic_bar[worldid, padr], plastic_bar[worldid, padr + 1])
  lower, upper = plastic_in[worldid, padr], plastic_in[worldid, padr + 1]
  grads = wp.grad(_band_contract)(length, lower, upper, yield_, bar)
  length_bar = grads[0]
  # Replace the pass-through cotangents with the band's derivatives.
  adj_plastic_out[worldid, padr] += grads[1] - bar[0]
  adj_plastic_out[worldid, padr + 1] += grads[2] - bar[1]
  if length_bar == 0.0:
    return
  if fixed:
    for j in range(tendon_num[tenid]):
      qadr = jnt_qposadr[wrap_objid[adr + j]]
      wp.atomic_add(
        adj_qpos_out, worldid, qadr, length_bar * wrap_prm[worldid % wrap_prm.shape[0], adr + j]
      )  # kernel_analyzer: ignore[atomic]
  else:
    dt = opt_timestep[worldid % opt_timestep.shape[0]]
    # Residual buffers enter input gradients with a minus sign.
    res_ten_length_out[worldid, tenid] -= length_bar
    for k in range(ten_J_rowadr[tenid], ten_J_rowadr[tenid] + ten_J_rownnz[tenid]):
      dofid = ten_J_colind[k]
      wp.atomic_sub(res_ten_J_out, worldid, k, length_bar * dt * qvel_in[worldid, dofid])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_qvel_out, worldid, dofid, length_bar * dt * ten_J_in[worldid, k])  # kernel_analyzer: ignore[atomic]


def update_backward(m: Model, d: Data, d_out: Data, d_bwd: Data, qvel_new: wp.array, bc: BackwardContext):
  """Reverses the reference update into d.plastic.grad and the new-state cotangents.

  qvel_new is the velocity the update read: d_out.qvel, before sleep zeroed any.

  bc.step_qpos_bar and bc.step_qvel_bar, which hold d_out's qpos and qvel cotangents, receive the
  references' dependence on them; the integration reverse reads them in their place.
  """
  plastic_bar = d_out.plastic.grad
  if plastic_bar is None or d.plastic.grad is None:
    return
  sleep_dof_mask = bc.sleep_dof_mask if sleep_adjoint.sleep_active(m) else None
  wp.launch(_passthrough, dim=d.plastic.shape, inputs=[plastic_bar], outputs=[d.plastic.grad])
  wp.launch(
    _plastic_joint_vjp,
    dim=(d.nworld, m.njnt),
    inputs=[
      m.jnt_type,
      m.jnt_qposadr,
      m.jnt_dofadr,
      m.jnt_plasticadr,
      m.jnt_springyield,
      d_out.qpos,
      d.plastic,
      plastic_bar,
      sleep_dof_mask,
    ],
    outputs=[bc.step_qpos_bar, d.plastic.grad],
  )
  if m.ntendon:
    wp.launch(
      _plastic_tendon_vjp,
      dim=(d.nworld, m.ntendon),
      inputs=[
        m.ntree,
        m.opt.timestep,
        m.jnt_qposadr,
        m.tree_dofadr,
        m.tendon_adr,
        m.tendon_num,
        m.tendon_plasticadr,
        m.tendon_treenum,
        m.tendon_treeid,
        m.ten_J_rownnz,
        m.ten_J_rowadr,
        m.ten_J_colind,
        m.tendon_springyield,
        m.wrap_type,
        m.wrap_objid,
        m.wrap_prm,
        d_out.qpos,
        qvel_new,
        d.plastic,
        d_bwd.ten_J,
        d_bwd.ten_length,
        plastic_bar,
        sleep_dof_mask,
      ],
      outputs=[bc.step_qpos_bar, bc.step_qvel_bar, d.plastic.grad, bc.res_ten_length, bc.res_ten_J],
    )
