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
"""Reverse of delayed actuator controls through the history buffer.

An actuator with a control delay reads its controls from d.history at time - delay, by zero-order
hold, linear or Catmull-Rom interpolation of stored samples, and the step then inserts the current
controls at the current time. The read is linear in the stored values and the insert copies them,
so their reverses route control cotangents to history samples by the interpolation weights and
history cotangents back to the input history and to ctrl. The sample times, cursors and interval
slots are not differentiated; sensor history samples pass their cotangents through unchanged.
"""

import numpy as np
import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import history
from mujoco.mjx.third_party.mujoco_warp._src import model_cache
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import Model

wp.set_module_options({"enable_backward": False})

_FLAG_CACHE = {}


def actuator_history(m: Model) -> bool:
  """Returns whether any actuator has a control history, cached per model."""
  return model_cache.cached(
    _FLAG_CACHE,
    (m.actuator_history,),
    lambda: bool(m.nhistory and m.nactuator and np.any(m.actuator_history.numpy()[..., 0] > 0)),
  )


@wp.func
def _read_weights(
  # In:
  buf: wp.array2d[float],
  worldid: int,
  buf_offset: int,
  n: int,
  t: float,
  interp: int,
):
  """Returns the physical samples and weights of history._history_read_vector at time t."""
  phys = wp.vec4i(-1, -1, -1, -1)
  weight = wp.vec4(0.0)
  cursor = int(buf[worldid, buf_offset + 1])
  times_offset = buf_offset + 2
  oldest = history._history_physical_index(cursor, n, 0)
  newest = history._history_physical_index(cursor, n, n - 1)
  if t <= buf[worldid, times_offset + oldest] + 1e-6:
    phys[0] = oldest
    weight[0] = 1.0
    return phys, weight
  if t >= buf[worldid, times_offset + newest] - 1e-6:
    phys[0] = newest
    weight[0] = 1.0
    return phys, weight
  i = history._history_find_index(buf, worldid, buf_offset, n, cursor, t)
  phys_hi = history._history_physical_index(cursor, n, i)
  if wp.abs(t - buf[worldid, times_offset + phys_hi]) < 1e-6:
    phys[0] = phys_hi
    weight[0] = 1.0
    return phys, weight
  phys_lo = history._history_physical_index(cursor, n, i - 1)
  if interp == 0:
    phys[0] = phys_lo
    weight[0] = 1.0
    return phys, weight
  dt = buf[worldid, times_offset + phys_hi] - buf[worldid, times_offset + phys_lo]
  alpha = (t - buf[worldid, times_offset + phys_lo]) / dt
  if interp == 1:
    phys[0] = phys_lo
    weight[0] = 1.0 - alpha
    phys[1] = phys_hi
    weight[1] = alpha
    return phys, weight
  alpha2 = alpha * alpha
  alpha3 = alpha2 * alpha
  h00 = 2.0 * alpha3 - 3.0 * alpha2 + 1.0
  h10 = alpha3 - 2.0 * alpha2 + alpha
  h01 = -2.0 * alpha3 + 3.0 * alpha2
  h11 = alpha3 - alpha2
  phys[0] = phys_lo
  weight[0] = h00
  phys[1] = phys_hi
  weight[1] = h01
  if i > 1:
    phys_prev = history._history_physical_index(cursor, n, i - 2)
    scale = h10 * dt / (buf[worldid, times_offset + phys_hi] - buf[worldid, times_offset + phys_prev])
    weight[1] += scale
    phys[2] = phys_prev
    weight[2] = -scale
  if i < n - 1:
    phys_next = history._history_physical_index(cursor, n, i + 1)
    scale = h11 * dt / (buf[worldid, times_offset + phys_next] - buf[worldid, times_offset + phys_lo])
    weight[0] -= scale
    phys[3] = phys_next
    weight[3] = scale
  return phys, weight


@wp.kernel
def _read_ctrl_delayed_vjp(
  # Model:
  actuator_ctrladr: wp.array[int],
  actuator_ctrlnum: wp.array[int],
  actuator_history: wp.array2d[wp.vec2i],
  actuator_historyadr: wp.array2d[int],
  actuator_delay: wp.array2d[float],
  # Data in:
  time_in: wp.array[float],
  history_in: wp.array2d[float],
  # In:
  adj_ctrl_delayed: wp.array2d[float],
  # Out:
  adj_ctrl_out: wp.array2d[float],
  adj_history_out: wp.array2d[float],
):
  """Routes cotangents of the controls history.read_ctrl_delayed returns to ctrl and history."""
  worldid, uid = wp.tid()
  ctrlnum = actuator_ctrlnum[uid]
  uadr = actuator_ctrladr[uid]
  hist = actuator_history[worldid % actuator_history.shape[0], uid]
  n = hist[0]
  delay = actuator_delay[worldid % actuator_delay.shape[0], uid]
  if n == 0 or delay == 0.0:
    if adj_ctrl_out:
      for j in range(ctrlnum):
        adj_ctrl_out[worldid, uadr + j] += adj_ctrl_delayed[worldid, uadr + j]
    return
  if not adj_history_out:
    return
  buf_offset = actuator_historyadr[worldid % actuator_historyadr.shape[0], uid]
  phys, weight = _read_weights(history_in, worldid, buf_offset, n, time_in[worldid] - delay, hist[1])
  values_offset = buf_offset + 2 + n
  for k in range(4):
    if phys[k] >= 0:
      for j in range(ctrlnum):
        idx = values_offset + phys[k] * ctrlnum + j
        adj_history_out[worldid, idx] += weight[k] * adj_ctrl_delayed[worldid, uadr + j]


@wp.kernel
def _history_passthrough(adj_history_next: wp.array2d[float], adj_history_out: wp.array2d[float]):
  worldid, i = wp.tid()
  adj_history_out[worldid, i] += adj_history_next[worldid, i]


@wp.kernel
def _insert_ctrl_history_vjp(
  # Model:
  actuator_ctrladr: wp.array[int],
  actuator_ctrlnum: wp.array[int],
  actuator_history: wp.array2d[wp.vec2i],
  actuator_historyadr: wp.array2d[int],
  # Data in:
  time_in: wp.array[float],
  history_in: wp.array2d[float],
  # In:
  adj_history_next: wp.array2d[float],
  # Out:
  adj_ctrl_out: wp.array2d[float],
  adj_history_out: wp.array2d[float],
):
  """Reverses history._insert_ctrl_history_kernel's value updates over the pass-through."""
  worldid, uid = wp.tid()
  dim = actuator_ctrlnum[uid]
  hist = actuator_history[worldid % actuator_history.shape[0], uid]
  n = hist[0]
  if dim == 0 or n == 0:
    return
  uadr = actuator_ctrladr[uid]
  buf_offset = actuator_historyadr[worldid % actuator_historyadr.shape[0], uid]
  values_offset = buf_offset + 2 + n
  t = time_in[worldid]
  cursor = int(history_in[worldid, buf_offset + 1])
  i = history._history_find_index(history_in, worldid, buf_offset, n, cursor, t)
  # The slot that receives the controls and, for an out-of-order insert, the shifted range.
  slot = int(-1)
  shift = int(0)
  if i < n:
    phys_i = history._history_physical_index(cursor, n, i)
    if wp.abs(t - history_in[worldid, buf_offset + 2 + phys_i]) < 1e-6:
      slot = phys_i
  if slot < 0:
    if i == 0:
      slot = history._history_physical_index(cursor, n, 0)
    elif i == n:
      slot = (cursor + 1) % n
    else:
      slot = history._history_physical_index(cursor, n, i - 1)
      shift = i - 1
  for j in range(dim):
    adj_inserted = adj_history_next[worldid, values_offset + slot * dim + j]
    if adj_ctrl_out:
      adj_ctrl_out[worldid, uadr + j] += adj_inserted
    if adj_history_out:
      # The pass-through gave the overwritten sample this cotangent; an insert drops it.
      adj_history_out[worldid, values_offset + slot * dim + j] -= adj_inserted
      # Samples 1..shift move down by one logical index: out[logical k] = in[logical k + 1].
      for k in range(shift):
        dst = history._history_physical_index(cursor, n, k)
        src = history._history_physical_index(cursor, n, k + 1)
        adj_dst = adj_history_next[worldid, values_offset + dst * dim + j]
        adj_history_out[worldid, values_offset + dst * dim + j] -= adj_dst
        adj_history_out[worldid, values_offset + src * dim + j] += adj_dst


def read_ctrl_delayed(m: Model, d: Data, bc: BackwardContext):
  """Stores the controls the forward read through history in bc.ctrl_delayed."""
  history.read_ctrl_delayed(m, d, bc.ctrl_delayed)


def read_ctrl_backward(m: Model, d: Data, bc: BackwardContext):
  """Routes bc.adj_ctrl_delayed to d.ctrl.grad and d.history.grad."""
  wp.launch(
    _read_ctrl_delayed_vjp,
    dim=(d.nworld, m.nactuator),
    inputs=[
      m.actuator_ctrladr,
      m.actuator_ctrlnum,
      m.actuator_history,
      m.actuator_historyadr,
      m.actuator_delay,
      d.time,
      d.history,
      bc.adj_ctrl_delayed,
    ],
    outputs=[d.ctrl.grad, d.history.grad],
  )


def history_backward(m: Model, d: Data, d_out: Data, bc: BackwardContext):
  """Maps output history cotangents to the input history and, through inserts, to ctrl."""
  if not m.nhistory or d_out.history.grad is None:
    return
  if d.history.grad is not None:
    wp.launch(_history_passthrough, dim=d.history.shape, inputs=[d_out.history.grad], outputs=[d.history.grad])
  if actuator_history(m):
    wp.launch(
      _insert_ctrl_history_vjp,
      dim=(d.nworld, m.nactuator),
      inputs=[
        m.actuator_ctrladr,
        m.actuator_ctrlnum,
        m.actuator_history,
        m.actuator_historyadr,
        d.time,
        d.history,
        d_out.history.grad,
      ],
      outputs=[d.ctrl.grad, d.history.grad],
    )
