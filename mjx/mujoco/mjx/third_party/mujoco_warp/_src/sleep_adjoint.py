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
"""Reverse of a step with sleeping trees.

A tree asleep through the step is frozen: the forward skips its dynamics and integration, so its
qpos and qvel pass through and its qacc stays zero (MuJoCo's stays at its last qacc_smooth). A
tree that falls asleep at the end of the step was integrated normally, then had its qvel and qacc
zeroed, so those outputs have no gradient; the reverse restores the qacc that the step and its
sensors used. Waking and sleeping are discrete. Islands keep sleeping trees' DOFs out of the
awake trees' constraints and mass matrix blocks, so the backward differentiates every tree as
awake (the replays see an all-awake view) and masks the sleeping ones' cotangents. Sensors read a
sleeping tree at its frozen pose, at rest and without constraint forces, as mjwarp did before
(a FORCE sensor on a box asleep on the floor reads its weight); MuJoCo skips sleeping sensors and
keeps their last values instead. Their cotangents reach the frozen qpos and qvel like an awake
tree's.
"""

import numpy as np
import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import derivative
from mujoco.mjx.third_party.mujoco_warp._src import smooth
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import EnableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import IntegratorType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model

wp.set_module_options({"enable_backward": False})

AWAKE = 0
ASLEEP = 1  # asleep through the step
FELL_ASLEEP = 2  # put to sleep at the end of the step


def sleep_active(m: Model) -> bool:
  """Returns whether steps of m can have sleeping trees."""
  return bool(m.opt.enableflags & EnableBit.SLEEP) and not (m.opt.disableflags & DisableBit.ISLAND)


def fill_awake_view(m: Model, bc: BackwardContext):
  """Fills the all-awake wake bookkeeping the backward's replays read."""
  nworld = bc.sleep_tree_awake.shape[0]
  bc.sleep_tree_awake.fill_(1)
  bc.sleep_body_awake.fill_(1)
  bc.sleep_ntree_awake.fill_(m.ntree)
  bc.sleep_nbody_awake.fill_(m.nbody)
  bc.sleep_nv_awake.fill_(m.nv)
  bc.sleep_body_awake_ind.assign(np.tile(np.arange(m.nbody, dtype=np.int32), (nworld, 1)))
  bc.sleep_dof_awake_ind.assign(np.tile(np.arange(m.nv, dtype=np.int32), (nworld, 1)))


@wp.kernel
def _dof_mask(
  # Model:
  dof_treeid: wp.array[int],
  # In:
  tree_asleep_start: wp.array2d[int],
  tree_asleep_end: wp.array2d[int],
  # Out:
  dof_mask_out: wp.array2d[int],
):
  worldid, dofid = wp.tid()
  treeid = dof_treeid[dofid]
  mask = int(AWAKE)
  if treeid >= 0 and tree_asleep_end[worldid, treeid] >= 0:
    mask = wp.where(tree_asleep_start[worldid, treeid] >= 0, ASLEEP, FELL_ASLEEP)
  dof_mask_out[worldid, dofid] = mask


@wp.kernel
def _qpos_mask(
  # Model:
  nq: int,
  jnt_qposadr: wp.array[int],
  jnt_dofadr: wp.array[int],
  # In:
  dof_mask: wp.array2d[int],
  # Out:
  qpos_mask_out: wp.array2d[int],
):
  worldid, jntid = wp.tid()
  begin = jnt_qposadr[jntid]
  end = wp.where(jntid + 1 < jnt_qposadr.shape[0], jnt_qposadr[wp.min(jntid + 1, jnt_qposadr.shape[0] - 1)], nq)
  mask = dof_mask[worldid, jnt_dofadr[jntid]]
  for i in range(begin, end):
    qpos_mask_out[worldid, i] = mask


@wp.kernel
def _split_outputs(
  # In:
  mask: wp.array2d[int],
  drop_fell_asleep: bool,
  # Out:
  output_bar_out: wp.array2d[float],
  adj_input_out: wp.array2d[float],
):
  """Passes a sleeping tree's output cotangent to its input and removes it from the reverse."""
  worldid, i = wp.tid()
  state = mask[worldid, i]
  if state == ASLEEP:
    adj_input_out[worldid, i] += output_bar_out[worldid, i]
    output_bar_out[worldid, i] = 0.0
  elif state == FELL_ASLEEP and drop_fell_asleep:
    output_bar_out[worldid, i] = 0.0


@wp.kernel
def _mask_qacc(
  # In:
  mask: wp.array2d[int],
  qacc_bar: wp.array2d[float],
  # Out:
  adj_qacc_out: wp.array2d[float],
):
  """Zeroes the qacc cotangent of frozen DOFs and drops the zeroed qacc output's cotangent."""
  worldid, dofid = wp.tid()
  state = mask[worldid, dofid]
  if state == ASLEEP:
    adj_qacc_out[worldid, dofid] = 0.0
  elif state == FELL_ASLEEP and qacc_bar:
    adj_qacc_out[worldid, dofid] -= qacc_bar[worldid, dofid]


@wp.kernel
def _presleep_qacc(
  # Model:
  dof_treeid: wp.array[int],
  # Data in:
  qacc_in: wp.array2d[float],
  qacc_smooth_in: wp.array2d[float],
  # In:
  tree_asleep_start: wp.array2d[int],
  tree_asleep_end: wp.array2d[int],
  # Out:
  restored_out: wp.array2d[float],
):
  """Restores the accelerations of trees put to sleep; restored_out holds M^-1 qfrc_constraint."""
  worldid, dofid = wp.tid()
  treeid = dof_treeid[dofid]
  if treeid >= 0 and tree_asleep_end[worldid, treeid] >= 0 and tree_asleep_start[worldid, treeid] < 0:
    restored_out[worldid, dofid] += qacc_smooth_in[worldid, dofid]
  else:
    restored_out[worldid, dofid] = qacc_in[worldid, dofid]


def presleep_qacc(m: Model, d: Data, d_out: Data, d_bwd: Data, bc: BackwardContext) -> wp.array:
  """Returns d_out.qacc with the accelerations that trees put to sleep had before sleep zeroed them.

  Sleep leaves the solve's qacc_smooth and qfrc_constraint, and M (qacc - qacc_smooth) is
  qfrc_constraint at the solution, M_hat (qacc - qacc_smooth) under the discrete integrator.
  d_bwd factors M with every tree awake, and holds the step's factored M_hat.

  Under the discrete integrator, a free body that nothing couples advanced with its own solve,
  which adds the gyroscopic term h d(bias)/d(qvel) to its metric block (_discrete_free_gyro).
  The restored acceleration leaves that term out: it is quadratic in the body's angular velocity,
  which sleep bounds by its tolerance, so the error is of order the tolerance squared.
  """
  if m.opt.integrator == IntegratorType.DISCRETE:
    derivative.eff_solve(m, d_bwd, bc.sleep_qacc, qfrc=d_out.qfrc_constraint)
  else:
    smooth.solve_m(m, d_bwd, bc.sleep_qacc, d_out.qfrc_constraint)
  wp.launch(
    _presleep_qacc,
    dim=(d.nworld, m.nv),
    inputs=[m.dof_treeid, d_out.qacc, d_out.qacc_smooth, d.tree_asleep, d_out.tree_asleep],
    outputs=[bc.sleep_qacc],
  )
  return bc.sleep_qacc


@wp.kernel
def _presleep_qvel(
  # Model:
  opt_timestep: wp.array[float],
  # Data in:
  qvel_in: wp.array2d[float],
  # In:
  mask: wp.array2d[int],
  qvel_new: wp.array2d[float],
  qacc_advance: wp.array2d[float],
  # Out:
  presleep_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  if mask[worldid, dofid] == FELL_ASLEEP:
    h = opt_timestep[worldid % opt_timestep.shape[0]]
    presleep_out[worldid, dofid] = qvel_in[worldid, dofid] + h * qacc_advance[worldid, dofid]
  else:
    presleep_out[worldid, dofid] = qvel_new[worldid, dofid]


def presleep_qvel(m: Model, d: Data, d_out: Data, qacc_advance: wp.array, bc: BackwardContext) -> wp.array:
  """Returns d_out.qvel, with the velocities that trees put to sleep had before sleep zeroed them.

  qacc_advance is the acceleration the step advanced the velocity with; masks must have run.
  """
  wp.launch(
    _presleep_qvel,
    dim=(d.nworld, m.nv),
    inputs=[m.opt.timestep, d.qvel, bc.sleep_dof_mask, d_out.qvel, qacc_advance],
    outputs=[bc.sleep_qvel],
  )
  return bc.sleep_qvel


def masks(m: Model, d: Data, d_out: Data, bc: BackwardContext):
  """Classifies DOFs and qpos as awake, asleep through the step, or fallen asleep."""
  if d.tree_asleep.ptr == d_out.tree_asleep.ptr:
    raise NotImplementedError("adjoint.step_backward supports sleep only for out-of-place steps")
  wp.launch(
    _dof_mask, dim=(d.nworld, m.nv), inputs=[m.dof_treeid, d.tree_asleep, d_out.tree_asleep], outputs=[bc.sleep_dof_mask]
  )
  if m.njnt:
    wp.launch(
      _qpos_mask,
      dim=(d.nworld, m.njnt),
      inputs=[m.nq, m.jnt_qposadr, m.jnt_dofadr, bc.sleep_dof_mask],
      outputs=[bc.sleep_qpos_mask],
    )


def split_outputs(m: Model, d: Data, bc: BackwardContext, qpos_bar: wp.array, qvel_bar: wp.array):
  """Routes sleeping trees' qpos and qvel output cotangents around the step's reverse."""
  wp.launch(_split_outputs, dim=(d.nworld, m.nq), inputs=[bc.sleep_qpos_mask, False], outputs=[qpos_bar, bc.adj_qpos])
  wp.launch(_split_outputs, dim=(d.nworld, m.nv), inputs=[bc.sleep_dof_mask, True], outputs=[qvel_bar, bc.adj_qvel])


def mask_qacc(m: Model, d_out: Data, bc: BackwardContext, adj_qacc: wp.array, drop_output: bool):
  """Masks the qacc cotangent; with drop_output, also removes the zeroed qacc outputs' cotangent."""
  wp.launch(
    _mask_qacc,
    dim=(d_out.nworld, m.nv),
    inputs=[bc.sleep_dof_mask, d_out.qacc.grad if drop_output else None],
    outputs=[adj_qacc],
  )
