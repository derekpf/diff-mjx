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
"""Reverse of the noslip solver.

solver.noslip post-processes the main solve: keeping the other forces fixed, it re-solves dof and
tendon friction loss rows (within +-frictionloss) and pyramidal contact edge pairs (with their
sum fixed) against the unregularized J M^-1 J' toward aref. At its solution, friction rows
strictly inside their bounds and pairs with both edges positive are stuck: G qacc = c, with G
their rows (or a pair's difference) and c their aref, while the rest keep forces fixed by the
main solve (a pair's through its sum). So the final acceleration solves

  M qacc = qfrc_smooth + J_fixed' f_fixed + G' lambda,  G qacc = c.

For the cotangent g of qacc, the KKT adjoint is G M^-1 G' v = G M^-1 g and w = M^-1 (g - G' v).
The step's residual reverse then runs twice. At the final state, with weight w, every force is
frozen (an efc_force cotangent of -J w cancels the force laws), except the stuck rows', whose
force laws carry v / D: as f = -D (J qacc - aref), that differentiates v . (G qacc - c). At the
main solve, which the backward runs again because noslip overwrites it, the fixed forces take
the cotangent J w (a pair's sum both edges'), through the IFT's efc_force cotangent path.

Elliptic contacts re-solve their friction rows within |f / mu| <= f_n, the normal force fixed.
Inside the ellipse they stick like the rows above (each friction row a direction of G). On it
they slide with f = phi(r) = -f_n mu^2 r / |mu r| for r = J_t qacc - aref_t, which adds
J_t' K J_t, K = -dphi/dr = L L', to M: the KKT system takes the directions L' J_t, shifted by
the identity. The final-state pass differentiates their terms in _elliptic_vjp (v . r stuck,
-(J_t w) . phi sliding), and the main solve's normal force takes (J_t w) . f_t / f_n.

Friction loss rows saturated at +-frictionloss keep their force law in the final-state pass,
which only the parameter enters. Sensors reading the final forces (sensor_adj_efc_force, s) add:
on forces noslip keeps, s at the main solve (a pair's sum both edges'); on stuck rows, whose
forces are the multipliers, s on the right of G w = -s_lambda; on sliding elliptic friction, the
qacc cotangent -J_t' K s_t, the weight s_t beside J_t w, and s_t . f_t / f_n on the normal force;
on saturated rows, the parameter. Stuck forces that are statically indeterminate (more stuck
directions than they constrain) take the derivative of the system's solution, not of the one
noslip's iteration picks, so sensors reading their distribution rather than the net wrench
differ from the step's finite differences.
"""

import dataclasses

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import collision_flex_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import constraint
from mujoco.mjx.third_party.mujoco_warp._src import constraint_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import model_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import smooth
from mujoco.mjx.third_party.mujoco_warp._src import smooth_flex_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import solver
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import ConeType
from mujoco.mjx.third_party.mujoco_warp._src.types import ConstraintType
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import vec5

wp.set_module_options({"enable_backward": False})

_CG_ITERATIONS = 200


def noslip_active(m: Model) -> bool:
  return m.opt.noslip_iterations > 0


@dataclasses.dataclass
class NoslipContext:
  """Backward workspace for the noslip reverse."""

  solver_ctx: solver.SolverContext
  qacc: wp.array  # main solve
  qfrc_constraint: wp.array
  force: wp.array
  state: wp.array
  Ma: wp.array
  niter: wp.array
  Y: wp.array  # M^-1 J'
  u: wp.array
  w: wp.array
  z: wp.array
  zero: wp.array
  start: wp.array  # directions: weighted contiguous efc rows, and their diagonal shift
  count: wp.array
  weight: wp.array
  shift: wp.array
  mode: wp.array  # per elliptic contact's first row: 0 frozen, 1 stuck, 2 sliding
  row_v: wp.array  # stuck elliptic friction rows' multipliers
  Jw: wp.array
  final_state: wp.array
  sensor_s: wp.array  # sensor cotangents on the final efc forces
  v: wp.array
  r: wp.array
  p: wp.array
  q: wp.array
  mu: wp.array  # directions' Tikhonov regularization
  stuck_bar: wp.array
  Jaref: wp.array
  adj_qacc: wp.array


def create_context(m: Model, d: Data) -> NoslipContext | None:
  if not noslip_active(m) or d.efc.type.shape[1] == 0 or m.nv == 0:
    return None
  nworld, njmax, nv = d.nworld, d.efc.type.shape[1], m.nv
  return NoslipContext(
    solver_ctx=solver.create_solver_context(m, d),
    qacc=wp.zeros((nworld, nv), dtype=float),
    qfrc_constraint=wp.zeros((nworld, nv), dtype=float),
    force=wp.zeros((nworld, njmax), dtype=float),
    state=wp.zeros((nworld, njmax), dtype=int),
    Ma=wp.zeros((nworld, nv), dtype=float),
    niter=wp.zeros(nworld, dtype=int),
    Y=wp.zeros((nworld, njmax, nv), dtype=float),
    u=wp.zeros((nworld, nv), dtype=float),
    w=wp.zeros((nworld, nv), dtype=float),
    z=wp.zeros((nworld, nv), dtype=float),
    zero=wp.zeros((nworld, nv), dtype=float),
    start=wp.zeros((nworld, njmax), dtype=int),
    count=wp.zeros((nworld, njmax), dtype=int),
    weight=wp.zeros((nworld, njmax), dtype=vec5),
    shift=wp.zeros((nworld, njmax), dtype=float),
    mode=wp.zeros((nworld, njmax), dtype=int),
    row_v=wp.zeros((nworld, njmax), dtype=float),
    Jw=wp.zeros((nworld, njmax), dtype=float),
    final_state=wp.zeros((nworld, njmax), dtype=int),
    sensor_s=wp.zeros((nworld, njmax), dtype=float),
    v=wp.zeros((nworld, njmax), dtype=float),
    r=wp.zeros((nworld, njmax), dtype=float),
    p=wp.zeros((nworld, njmax), dtype=float),
    q=wp.zeros((nworld, njmax), dtype=float),
    mu=wp.zeros((nworld, njmax), dtype=float),
    stuck_bar=wp.zeros((nworld, njmax), dtype=float),
    Jaref=wp.zeros((nworld, njmax), dtype=float),
    adj_qacc=wp.zeros((nworld, nv), dtype=float),
  )


@wp.func
def _direction_dot(
  # Model:
  nv: int,
  is_sparse: bool,
  # Data in:
  efc_J_rownnz_in: wp.array2d[int],
  efc_J_rowadr_in: wp.array2d[int],
  efc_J_colind_in: wp.array3d[int],
  efc_J_in: wp.array3d[float],
  # In:
  worldid: int,
  start: int,
  count: int,
  weight: vec5,
  vec: wp.array[float],
) -> float:
  """Returns sum_k weight[k] J[start + k] . vec."""
  value = float(0.0)
  for k in range(count):
    value += weight[k] * solver._noslip_dot(
      nv, is_sparse, efc_J_rownnz_in, efc_J_rowadr_in, efc_J_colind_in, efc_J_in, worldid, start + k, vec
    )
  return value


@wp.func
def _direction_add(
  # Model:
  nv: int,
  # In:
  Y: wp.array3d[float],
  worldid: int,
  start: int,
  count: int,
  weight: vec5,
  scale: float,
  # Out:
  out: wp.array[float],
):
  """Adds scale * sum_k weight[k] M^-1 J[start + k]' to out."""
  for k in range(count):
    c = scale * weight[k]
    for i in range(nv):
      out[i] += c * Y[worldid, start + k, i]


@wp.kernel
def _kkt(
  # Model:
  nv: int,
  is_sparse: bool,
  # Data in:
  nefc_in: wp.array[int],
  qacc_in: wp.array2d[float],
  contact_friction_in: wp.array[vec5],
  contact_dim_in: wp.array[int],
  efc_type_in: wp.array2d[int],
  efc_id_in: wp.array2d[int],
  efc_J_rownnz_in: wp.array2d[int],
  efc_J_rowadr_in: wp.array2d[int],
  efc_J_colind_in: wp.array3d[int],
  efc_J_in: wp.array3d[float],
  efc_D_in: wp.array2d[float],
  efc_aref_in: wp.array2d[float],
  efc_frictionloss_in: wp.array2d[float],
  efc_force_in: wp.array2d[float],
  # In:
  Y: wp.array3d[float],
  sensor_s: wp.array2d[float],
  iterations: int,
  # Out:
  u_out: wp.array2d[float],
  start_out: wp.array2d[int],
  count_out: wp.array2d[int],
  weight_out: wp.array2d[vec5],
  shift_out: wp.array2d[float],
  mode_out: wp.array2d[int],
  row_v_out: wp.array2d[float],
  v_out: wp.array2d[float],
  r_out: wp.array2d[float],
  p_out: wp.array2d[float],
  q_out: wp.array2d[float],
  mu_out: wp.array2d[float],
  z_out: wp.array2d[float],
  w_out: wp.array2d[float],
  stuck_bar_out: wp.array2d[float],
):
  """Collects the KKT directions, solves their system by CG, and sets w = u - M^-1 G' v.

  Stuck friction (a dof or tendon row, a pyramid pair's difference, an elliptic contact's
  friction rows) constrains G qacc = c. A sliding elliptic contact's friction -J' phi(J qacc -
  aref) adds J' K J to M, with K = -dphi/dr = L L': its directions L' J, shifted by the identity,
  keep the system (G M^-1 G' + shift) v = G u symmetric positive definite.

  Sensor cotangents s on the final forces add to the right side: a stuck direction's force is its
  multiplier (G w = -s_lambda), and a sliding contact's phi adds -J_t' K s_t to the qacc
  cotangent, so u = M^-1 g changes by -M^-1 J_t' K s_t.
  """
  worldid = wp.tid()
  nefc = wp.min(nefc_in[worldid], efc_type_in.shape[1])
  for i in range(nefc):
    stuck_bar_out[worldid, i] = 0.0
    mode_out[worldid, i] = 0
    row_v_out[worldid, i] = 0.0
  qacc = qacc_in[worldid]
  n = int(0)
  row = int(0)
  while row < nefc:
    kind = efc_type_in[worldid, row]
    if kind == ConstraintType.FRICTION_DOF or kind == ConstraintType.FRICTION_TENDON:
      frictionloss = efc_frictionloss_in[worldid, row]
      if wp.abs(efc_force_in[worldid, row]) < frictionloss * (1.0 - 1.0e-6):
        start_out[worldid, n] = row
        count_out[worldid, n] = 1
        weight_out[worldid, n] = vec5(1.0, 0.0, 0.0, 0.0, 0.0)
        shift_out[worldid, n] = 0.0
        n += 1
      row += 1
    elif kind == ConstraintType.CONTACT_PYRAMIDAL:
      nrow = 2 * (contact_dim_in[efc_id_in[worldid, row]] - 1)
      for j in range(row, wp.min(row + nrow, nefc), 2):
        if efc_force_in[worldid, j] > 0.0 and efc_force_in[worldid, j + 1] > 0.0:
          start_out[worldid, n] = j
          count_out[worldid, n] = 2
          weight_out[worldid, n] = vec5(1.0, -1.0, 0.0, 0.0, 0.0)
          shift_out[worldid, n] = 0.0
          n += 1
      row += nrow
    elif kind == ConstraintType.CONTACT_ELLIPTIC:
      conid = efc_id_in[worldid, row]
      dim = contact_dim_in[conid]
      normal = efc_force_in[worldid, row]
      if dim > 1 and row + dim <= nefc and normal >= MJ_MINVAL:
        friction = contact_friction_in[conid]
        nf = dim - 1
        # Friction on the ellipse sum (f_k / mu_k)^2 = normal^2 slides; inside it, it sticks.
        ratio = float(0.0)
        s2 = float(0.0)
        res = vec5(0.0)
        for k in range(nf):
          f = efc_force_in[worldid, row + 1 + k] / friction[k]
          ratio += f * f
          rk = solver._noslip_dot(
            nv, is_sparse, efc_J_rownnz_in, efc_J_rowadr_in, efc_J_colind_in, efc_J_in, worldid, row + 1 + k, qacc
          )
          rk -= efc_aref_in[worldid, row + 1 + k]
          res[k] = rk
          s2 += friction[k] * friction[k] * rk * rk
        if ratio < normal * normal * (1.0 - 1.0e-5) or s2 <= MJ_MINVAL * MJ_MINVAL:
          mode_out[worldid, row] = 1
          for k in range(nf):
            start_out[worldid, n] = row + 1 + k
            count_out[worldid, n] = 1
            weight_out[worldid, n] = vec5(1.0, 0.0, 0.0, 0.0, 0.0)
            shift_out[worldid, n] = 0.0
            n += 1
        else:
          # phi = -normal mu^2 r / |mu r|; -dphi/dr = (normal / s) Dmu (I - e e') Dmu = L L',
          # e = Dmu r / s and L = sqrt(normal / s) Dmu (I - e e').
          mode_out[worldid, row] = 2
          sl = wp.sqrt(s2)
          gain = wp.sqrt(normal / sl)
          for i in range(nf):
            weight = vec5(0.0)
            ei = friction[i] * res[i] / sl
            for k in range(nf):
              ek = friction[k] * res[k] / sl
              proj = -ek * ei
              if k == i:
                proj += 1.0
              weight[k] = gain * friction[k] * proj
            start_out[worldid, n] = row + 1
            count_out[worldid, n] = nf
            weight_out[worldid, n] = weight
            shift_out[worldid, n] = 1.0
            n += 1
          # K s_t = (normal / s) Dmu (I - e e') Dmu s_t
          es = float(0.0)
          for k in range(nf):
            es += friction[k] * res[k] / sl * friction[k] * sensor_s[worldid, row + 1 + k]
          for k in range(nf):
            ek = friction[k] * res[k] / sl
            Ks = normal / sl * friction[k] * (friction[k] * sensor_s[worldid, row + 1 + k] - ek * es)
            for i in range(nv):
              u_out[worldid, i] -= Ks * Y[worldid, row + 1 + k, i]
      row += wp.max(dim, 1)
    else:
      row += 1
  for k in range(nv):
    w_out[worldid, k] = u_out[worldid, k]
  if n == 0:
    return
  # CG on (A + shift + mu I) v = b, A = G M^-1 G' applied through z = M^-1 G' p. Redundant stuck
  # directions (more than a body's DOFs) make A singular; w = u - M^-1 G' v is unique, and mu keeps
  # CG on the consistent system. Nearly redundant ones (a rocking box's corners, a capsule's ends)
  # leave eigenvalues of A that noslip's Gauss-Seidel does not resolve: it leaves their forces
  # where its sweeps put them, and enforcing them moves qacc's derivative by O(1), so mu (1e-4 of
  # each direction's diagonal of A; 1e-3 already biases well-conditioned stuck rows) treats them as
  # redundant. Each direction's own diagonal keeps a heavy body's directions from taking a light
  # body's scale.
  ui = u_out[worldid]
  zi = z_out[worldid]
  for i in range(n):
    for k in range(nv):
      zi[k] = 0.0
    _direction_add(nv, Y, worldid, start_out[worldid, i], count_out[worldid, i], weight_out[worldid, i], 1.0, zi)
    diag = _direction_dot(
      nv,
      is_sparse,
      efc_J_rownnz_in,
      efc_J_rowadr_in,
      efc_J_colind_in,
      efc_J_in,
      worldid,
      start_out[worldid, i],
      count_out[worldid, i],
      weight_out[worldid, i],
      zi,
    )
    mu_out[worldid, i] = wp.max(1.0e-4 * diag, MJ_MINVAL)
  rs = float(0.0)
  for i in range(n):
    b = _direction_dot(
      nv,
      is_sparse,
      efc_J_rownnz_in,
      efc_J_rowadr_in,
      efc_J_colind_in,
      efc_J_in,
      worldid,
      start_out[worldid, i],
      count_out[worldid, i],
      weight_out[worldid, i],
      ui,
    )
    if shift_out[worldid, i] == 0.0:
      for k in range(count_out[worldid, i]):
        b += weight_out[worldid, i][k] * sensor_s[worldid, start_out[worldid, i] + k]
    v_out[worldid, i] = 0.0
    r_out[worldid, i] = b
    p_out[worldid, i] = b
    rs += b * b
  threshold = rs * 1.0e-14
  for _iter in range(iterations):
    if rs <= threshold or rs == 0.0:
      break
    for k in range(nv):
      zi[k] = 0.0
    for j in range(n):
      _direction_add(
        nv, Y, worldid, start_out[worldid, j], count_out[worldid, j], weight_out[worldid, j], p_out[worldid, j], zi
      )
    pq = float(0.0)
    for i in range(n):
      qi = _direction_dot(
        nv,
        is_sparse,
        efc_J_rownnz_in,
        efc_J_rowadr_in,
        efc_J_colind_in,
        efc_J_in,
        worldid,
        start_out[worldid, i],
        count_out[worldid, i],
        weight_out[worldid, i],
        zi,
      )
      qi += (mu_out[worldid, i] + shift_out[worldid, i]) * p_out[worldid, i]
      q_out[worldid, i] = qi
      pq += p_out[worldid, i] * qi
    if pq <= 0.0:
      break
    alpha = rs / pq
    rs_new = float(0.0)
    for i in range(n):
      v_out[worldid, i] += alpha * p_out[worldid, i]
      r_out[worldid, i] -= alpha * q_out[worldid, i]
      rs_new += r_out[worldid, i] * r_out[worldid, i]
    beta = rs_new / rs
    rs = rs_new
    for i in range(n):
      p_out[worldid, i] = r_out[worldid, i] + beta * p_out[worldid, i]
  wi = w_out[worldid]
  for j in range(n):
    vj = v_out[worldid, j]
    a0, count = start_out[worldid, j], count_out[worldid, j]
    _direction_add(nv, Y, worldid, a0, count, weight_out[worldid, j], -vj, wi)
    if shift_out[worldid, j] != 0.0:
      continue  # a sliding contact's direction: its effect is all in w
    if efc_type_in[worldid, a0] == ConstraintType.CONTACT_ELLIPTIC:
      # v (G qacc - c) on an elliptic friction row, differentiated by _elliptic_vjp.
      row_v_out[worldid, a0] = vj
      continue
    # f = -D (J qacc - aref), so v (G qacc - c) is the force law weighted by -v / D.
    stuck_bar_out[worldid, a0] += vj / efc_D_in[worldid, a0]
    if count > 1:
      stuck_bar_out[worldid, a0 + 1] -= vj / efc_D_in[worldid, a0 + 1]


@wp.kernel
def _final_cotangent(
  # Model:
  nv: int,
  is_sparse: bool,
  # Data in:
  nefc_in: wp.array[int],
  qacc_in: wp.array2d[float],
  efc_type_in: wp.array2d[int],
  efc_J_rownnz_in: wp.array2d[int],
  efc_J_rowadr_in: wp.array2d[int],
  efc_J_colind_in: wp.array3d[int],
  efc_J_in: wp.array3d[float],
  efc_aref_in: wp.array2d[float],
  efc_frictionloss_in: wp.array2d[float],
  efc_force_in: wp.array2d[float],
  # In:
  w: wp.array2d[float],
  stuck_bar: wp.array2d[float],
  sensor_s: wp.array2d[float],
  # Out:
  force_bar_out: wp.array2d[float],
  Jaref_out: wp.array2d[float],
  Jw_out: wp.array2d[float],
):
  """The final-state pass's efc_force cotangent, J qacc - aref, and J w.

  The cotangent is stuck_bar - J w, which freezes each force law but the stuck rows'. Friction
  loss rows saturated at +-frictionloss keep their law, which only the parameter enters, with
  the sensor cotangent as its direct cotangent.
  """
  worldid, row = wp.tid()
  if row >= nefc_in[worldid]:
    return
  Jw = solver._noslip_dot(nv, is_sparse, efc_J_rownnz_in, efc_J_rowadr_in, efc_J_colind_in, efc_J_in, worldid, row, w[worldid])
  Jw_out[worldid, row] = Jw
  bar = stuck_bar[worldid, row] - Jw
  kind = efc_type_in[worldid, row]
  if kind == ConstraintType.FRICTION_DOF or kind == ConstraintType.FRICTION_TENDON:
    if wp.abs(efc_force_in[worldid, row]) >= efc_frictionloss_in[worldid, row] * (1.0 - 1.0e-6):
      bar = sensor_s[worldid, row]
  force_bar_out[worldid, row] = bar
  Jaref_out[worldid, row] = (
    solver._noslip_dot(
      nv, is_sparse, efc_J_rownnz_in, efc_J_rowadr_in, efc_J_colind_in, efc_J_in, worldid, row, qacc_in[worldid]
    )
    - efc_aref_in[worldid, row]
  )


@wp.kernel
def _main_cotangent(
  # Model:
  nv: int,
  is_sparse: bool,
  # Data in:
  nefc_in: wp.array[int],
  contact_efc_address_in: wp.array2d[int],
  efc_type_in: wp.array2d[int],
  efc_id_in: wp.array2d[int],
  efc_J_rownnz_in: wp.array2d[int],
  efc_J_rowadr_in: wp.array2d[int],
  efc_J_colind_in: wp.array3d[int],
  efc_J_in: wp.array3d[float],
  efc_force_in: wp.array2d[float],
  # In:
  w: wp.array2d[float],
  sensor_s: wp.array2d[float],
  # Out:
  force_bar_out: wp.array2d[float],
):
  """The main solve's efc_force cotangent: J w plus the sensors' for the forces noslip keeps."""
  worldid, row = wp.tid()
  if row >= nefc_in[worldid]:
    return
  kind = efc_type_in[worldid, row]
  wi = w[worldid]
  bar = float(0.0)
  if kind == ConstraintType.FRICTION_DOF or kind == ConstraintType.FRICTION_TENDON:
    bar = 0.0  # re-solved, or saturated at the constant frictionloss
  elif kind == ConstraintType.CONTACT_PYRAMIDAL:
    adr = contact_efc_address_in[efc_id_in[worldid, row], 0]
    first = adr + 2 * ((row - adr) // 2)
    f0, f1 = efc_force_in[worldid, first], efc_force_in[worldid, first + 1]
    J0w = solver._noslip_dot(nv, is_sparse, efc_J_rownnz_in, efc_J_rowadr_in, efc_J_colind_in, efc_J_in, worldid, first, wi)
    J1w = solver._noslip_dot(nv, is_sparse, efc_J_rownnz_in, efc_J_rowadr_in, efc_J_colind_in, efc_J_in, worldid, first + 1, wi)
    s0, s1 = sensor_s[worldid, first], sensor_s[worldid, first + 1]
    # The pair's edges are mid -+ y; d mid / d f_main = 1/2 for both edges.
    if f0 > 0.0 and f1 <= 0.0:
      bar = J0w + s0
    elif f1 > 0.0 and f0 <= 0.0:
      bar = J1w + s1
    else:
      bar = 0.5 * (J0w + J1w + s0 + s1)
  else:
    bar = solver._noslip_dot(nv, is_sparse, efc_J_rownnz_in, efc_J_rowadr_in, efc_J_colind_in, efc_J_in, worldid, row, wi)
    bar += sensor_s[worldid, row]
  force_bar_out[worldid, row] = bar


@wp.kernel
def _elliptic_main_cotangent(
  # Data in:
  contact_dim_in: wp.array[int],
  contact_efc_address_in: wp.array2d[int],
  contact_worldid_in: wp.array[int],
  efc_force_in: wp.array2d[float],
  nacon_in: wp.array[int],
  # In:
  mode: wp.array2d[int],
  Jw: wp.array2d[float],
  sensor_s: wp.array2d[float],
  # Out:
  force_bar_out: wp.array2d[float],
):
  """Sets the main solve's cotangent on elliptic friction, which noslip re-solves.

  The main-solve friction forces get none, and a sliding contact's friction, proportional to the
  normal force, adds (J_t w + s_t) . f_t / f_n to the normal row's.
  """
  cid = wp.tid()
  if cid >= nacon_in[0]:
    return
  e0 = contact_efc_address_in[cid, 0]
  dim = contact_dim_in[cid]
  if e0 < 0 or dim < 2:
    return
  w = contact_worldid_in[cid]
  extra = float(0.0)
  for k in range(1, dim):
    row = e0 + k
    if mode[w, e0] == 2:
      extra += (Jw[w, row] + sensor_s[w, row]) * efc_force_in[w, row]
    force_bar_out[w, row] = 0.0
  if mode[w, e0] == 2:
    force_bar_out[w, e0] += extra / efc_force_in[w, e0]


@wp.kernel(module="unique", enable_backward=False)
def _elliptic_vjp(
  # Model:
  ngeom: int,
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  dof_parentid: wp.array[int],
  geom_bodyid: wp.array[int],
  geom_priority: wp.array[int],
  geom_friction: wp.array2d[wp.vec3],
  pair_friction: wp.array2d[vec5],
  nxn_pairid: wp.array[wp.vec2i],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  contact_pos_in: wp.array[wp.vec3],
  contact_frame_in: wp.array[wp.mat33],
  contact_friction_in: wp.array[vec5],
  contact_solref_in: wp.array[wp.vec2],
  contact_solreffriction_in: wp.array[wp.vec2],
  contact_solimp_in: wp.array[vec5],
  contact_dim_in: wp.array[int],
  contact_geom_in: wp.array[wp.vec2i],
  contact_efc_address_in: wp.array2d[int],
  contact_worldid_in: wp.array[int],
  contact_surfacevel_in: wp.array[wp.vec3],
  efc_pos_in: wp.array2d[float],
  efc_margin_in: wp.array2d[float],
  efc_force_in: wp.array2d[float],
  nacon_in: wp.array[int],
  # In:
  mode: wp.array2d[int],
  row_v: wp.array2d[float],
  Jw: wp.array2d[float],
  sensor_s: wp.array2d[float],
  geom_friction_grad: bool,
  pair_friction_grad: bool,
  # Out:
  res_qvel_out: wp.array2d[float],
  res_cdof_out: wp.array2d[wp.spatial_vector],
  res_subtree_com_out: wp.array2d[wp.vec3],
  res_contact_pos_out: wp.array[wp.vec3],
  res_contact_frame_out: wp.array[wp.mat33],
  res_contact_surfacevel_out: wp.array[wp.vec3],
  res_efc_pos_out: wp.array2d[float],
  geom_friction_grad_out: wp.array2d[wp.vec3],
  pair_friction_grad_out: wp.array2d[vec5],
):
  """Differentiates each noslip elliptic contact's friction terms, as _contact_residual does."""
  cid = wp.tid()
  if cid >= nacon_in[0]:
    return
  w = contact_worldid_in[cid]
  e0 = contact_efc_address_in[cid, 0]
  condim = contact_dim_in[cid]
  if e0 < 0 or condim < 2:
    return
  state = mode[w, e0]
  if state == 0:
    return
  geom = contact_geom_in[cid]
  if geom[0] < 0 or geom[1] < 0:
    return  # collision_flex_adjoint.noslip_elliptic
  weight = vec5(0.0)
  for k in range(1, condim):
    if state == 1:
      weight[k - 1] = row_v[w, e0 + k]
    else:
      # The sensors read phi directly: -(J_t w + s_t) . phi.
      weight[k - 1] = Jw[w, e0 + k] + sensor_s[w, e0 + k]

  b0 = body_weldid[geom_bodyid[geom[0]]]
  b1 = body_weldid[geom_bodyid[geom[1]]]
  p = contact_pos_in[cid]
  V = wp.spatial_vector()
  A = wp.spatial_vector()
  d0 = body_dofadr[b0] + body_dofnum[b0] - 1
  d1 = body_dofadr[b1] + body_dofnum[b1] - 1
  while wp.max(d0, d1) >= 0 and d0 != d1:
    i, side, root, off, column = constraint_adjoint._contact_dof(body_rootid, subtree_com_in, cdof_in, w, p, b0, b1, d0, d1)
    h = side * column
    V += h * qvel_in[w, i]
    A += h * qacc_in[w, i]
    d0, d1 = constraint._dof_chain_advance(dof_parentid, d0, d1, 1)

  derivatives = wp.grad(constraint_adjoint.noslip_elliptic_contract)(
    contact_frame_in[cid],
    contact_friction_in[cid],
    V,
    A,
    efc_pos_in[w, e0] - efc_margin_in[w, e0],
    contact_surfacevel_in[cid],
    opt_timestep[w % opt_timestep.shape[0]],
    contact_solref_in[cid],
    contact_solreffriction_in[cid],
    contact_solimp_in[cid],
    opt_disableflags,
    condim,
    state == 2,
    efc_force_in[w, e0],
    weight,
  )
  frame_bar = derivatives[0]
  friction_bar = derivatives[1]
  Vb = derivatives[2]
  Ab = derivatives[3]
  res_contact_frame_out[cid] += frame_bar
  if res_contact_surfacevel_out:
    res_contact_surfacevel_out[cid] += derivatives[5]
  wp.atomic_add(res_efc_pos_out, w, e0, derivatives[4])  # kernel_analyzer: ignore[atomic]
  if geom_friction_grad or pair_friction_grad:
    constraint_adjoint._contact_material_vjp(
      ngeom,
      geom_priority,
      geom_friction,
      pair_friction,
      nxn_pairid,
      geom,
      w,
      friction_bar,
      geom_friction_grad,
      pair_friction_grad,
      geom_friction_grad_out,
      pair_friction_grad_out,
    )

  cpos_acc = wp.vec3(0.0)
  d0 = body_dofadr[b0] + body_dofnum[b0] - 1
  d1 = body_dofadr[b1] + body_dofnum[b1] - 1
  while wp.max(d0, d1) >= 0 and d0 != d1:
    i, side, root, off, column = constraint_adjoint._contact_dof(body_rootid, subtree_com_in, cdof_in, w, p, b0, b1, d0, d1)
    a = wp.spatial_top(column)
    h = side * column
    wp.atomic_add(res_qvel_out, w, i, wp.dot(h, Vb))  # kernel_analyzer: ignore[atomic]
    G = side * (qvel_in[w, i] * Vb + qacc_in[w, i] * Ab)
    Ga = wp.spatial_top(G)
    Gl = wp.spatial_bottom(G)
    wp.atomic_add(res_cdof_out, w, i, wp.spatial_vector(Ga + wp.cross(off, Gl), Gl))  # kernel_analyzer: ignore[atomic]
    cpos_acc += wp.cross(Gl, a)
    wp.atomic_add(res_subtree_com_out, w, root, wp.cross(a, Gl))  # kernel_analyzer: ignore[atomic]
    d0, d1 = constraint._dof_chain_advance(dof_parentid, d0, d1, 1)
  res_contact_pos_out[cid] += cpos_acc


def _elliptic_backward(m: Model, d: Data, d_final: Data, ctx: NoslipContext, res_qvel: wp.array, bc: BackwardContext):
  if m.opt.cone != ConeType.ELLIPTIC or not d_final.naconmax:
    return
  wp.launch(
    _elliptic_vjp,
    dim=d_final.naconmax,
    inputs=[
      m.ngeom,
      m.opt.timestep,
      m.opt.disableflags,
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.dof_parentid,
      m.geom_bodyid,
      m.geom_priority,
      m.geom_friction,
      m.pair_friction,
      m.nxn_pairid,
      d.qvel,
      d_final.qacc,
      d_final.subtree_com,
      d_final.cdof,
      d_final.contact.pos,
      d_final.contact.frame,
      d_final.contact.friction,
      d_final.contact.solref,
      d_final.contact.solreffriction,
      d_final.contact.solimp,
      d_final.contact.dim,
      d_final.contact.geom,
      d_final.contact.efc_address,
      d_final.contact.worldid,
      d_final.contact.surfacevel,
      d_final.efc.pos,
      d_final.efc.margin,
      d_final.efc.force,
      d_final.nacon,
      ctx.mode,
      ctx.row_v,
      ctx.Jw,
      ctx.sensor_s,
      m.geom_friction.requires_grad,
      m.pair_friction.requires_grad,
    ],
    outputs=[
      res_qvel,
      bc.adj_cdof,
      bc.adj_subtree_com,
      bc.adj_contact_pos,
      bc.adj_contact_frame,
      bc.res_contact_surfacevel if m.flg_surfacevel else None,
      bc.adj_efc_pos,
      m.geom_friction.grad,
      m.pair_friction.grad,
    ],
  )
  if m.nflex:
    collision_flex_adjoint.noslip_elliptic(m, d_final, ctx.mode, ctx.row_v, ctx.Jw, ctx.sensor_s, bc)


@wp.kernel
def _final_state(
  # Data in:
  nefc_in: wp.array[int],
  efc_type_in: wp.array2d[int],
  efc_state_in: wp.array2d[int],
  # In:
  main_state: wp.array2d[int],
  # Out:
  state_out: wp.array2d[int],
):
  worldid, row = wp.tid()
  if row >= nefc_in[worldid]:
    return
  state = efc_state_in[worldid, row]
  if efc_type_in[worldid, row] == ConstraintType.CONTACT_ELLIPTIC:
    state = main_state[worldid, row]
  state_out[worldid, row] = state


def _solve_m(m: Model, d_bwd: Data, bc: BackwardContext, out: wp.array, rhs: wp.array):
  """Out = M^-1 rhs, as the backward's smooth solve."""
  if any(tile.elemid.size for tile in m.M_tiles):
    smooth.factor_solve_i(m, d_bwd, d_bwd.M, bc.qLD, bc.qLDiagInv, out, rhs, store_factor=False)
  else:
    smooth.solve_m(m, d_bwd, out, rhs)


def backward(m: Model, d: Data, d_out: Data, d_bwd: Data, adj_qacc: wp.array, bc: BackwardContext, ift):
  """Replaces forward_backward_ift(m, d, d_bwd, adj_qacc, bc) for steps with noslip.

  ift is that function, which runs the residual reverse at the main solve. d_bwd.qacc is the final
  acceleration, restored for trees that sleep zeroed.
  """
  ctx = bc.noslip_ctx
  nworld = d_bwd.nworld
  # Sensor cotangents on the final forces, before this reverse reuses their buffer.
  if bc.noslip_sensor_force:
    wp.copy(ctx.sensor_s, bc.sensor_adj_efc_force)
  else:
    ctx.sensor_s.zero_()
  # The main solve, which noslip overwrote, from the step's warmstart.
  d_main = dataclasses.replace(
    d_bwd,
    qacc=ctx.qacc,
    qacc_warmstart=d.qacc_warmstart,
    qacc_smooth=d_out.qacc_smooth,
    qfrc_constraint=ctx.qfrc_constraint,
    solver_niter=ctx.niter,
    efc=dataclasses.replace(d_bwd.efc, force=ctx.force, state=ctx.state, Ma=ctx.Ma),
  )
  solver._solve(m, d_main, ctx.solver_ctx)

  # KKT adjoint at the final state.
  wp.launch(
    solver._noslip_minv_jt(m.is_sparse, False),
    dim=(nworld, d_bwd.njmax),
    inputs=[
      m.nv,
      m.dof_treeid,
      m.tree_dofnum,
      m.M_rownnz,
      m.M_rowadr,
      m.M_colind,
      m.qLD_block_total,
      m.qLD_block_adr,
      d_out.nefc,
      d_out.qLD,
      d_out.qLDiagInv,
      d_out.efc.J_rownnz,
      d_out.efc.J_rowadr,
      d_out.efc.J_colind,
      d_out.efc.J,
      d_out.dof_cdof,
    ],
    outputs=[ctx.Y],
  )
  _solve_m(m, d_bwd, bc, ctx.u, adj_qacc)
  efc_in = [
    d_out.efc.J_rownnz,
    d_out.efc.J_rowadr,
    d_out.efc.J_colind,
    d_out.efc.J,
  ]
  wp.launch(
    _kkt,
    dim=nworld,
    inputs=[
      m.nv,
      m.is_sparse,
      d_out.nefc,
      d_bwd.qacc,
      d_out.contact.friction,
      d_out.contact.dim,
      d_out.efc.type,
      d_out.efc.id,
      *efc_in,
      d_out.efc.D,
      d_out.efc.aref,
      d_out.efc.frictionloss,
      d_out.efc.force,
      ctx.Y,
      ctx.sensor_s,
      _CG_ITERATIONS,
    ],
    outputs=[
      ctx.u,
      ctx.start,
      ctx.count,
      ctx.weight,
      ctx.shift,
      ctx.mode,
      ctx.row_v,
      ctx.v,
      ctx.r,
      ctx.p,
      ctx.q,
      ctx.mu,
      ctx.z,
      ctx.w,
      ctx.stuck_bar,
    ],
  )

  # Final state, weight w: frozen forces except the stuck rows' force laws.
  bc.sensor_adj_efc_force.zero_()
  wp.launch(
    _final_cotangent,
    dim=(nworld, d_bwd.njmax),
    inputs=[
      m.nv,
      m.is_sparse,
      d_out.nefc,
      d_bwd.qacc,
      d_out.efc.type,
      *efc_in,
      d_out.efc.aref,
      d_out.efc.frictionloss,
      d_out.efc.force,
      ctx.w,
      ctx.stuck_bar,
      ctx.sensor_s,
    ],
    outputs=[bc.sensor_adj_efc_force, ctx.Jaref, ctx.Jw],
  )
  # Noslip's dual state marks stuck elliptic contacts SATISFIED; their residual uses the main
  # solve's, SATISFIED only with the zero normal force noslip keeps.
  wp.launch(
    _final_state,
    dim=(nworld, d_bwd.njmax),
    inputs=[d_out.nefc, d_out.efc.type, d_out.efc.state, ctx.state],
    outputs=[ctx.final_state],
  )
  d_final = dataclasses.replace(d_bwd, efc=dataclasses.replace(d_bwd.efc, force=d_out.efc.force, state=ctx.final_state))
  bc.sensor_force_cotangent = True
  # The integration terms, linear in y_remap, belong to the main solve's pass alone.
  y_remap, bc.y_remap = bc.y_remap, ctx.zero
  try:
    _residuals(m, d, d_final, ctx.w, ctx.Jaref, bc, ctx)
  finally:
    bc.y_remap = y_remap
  # The pass consumed these intermediate accumulators; the main solve's pass refills them.
  for array in (
    bc.res_ten_length,
    bc.res_ten_J,
    bc.res_dof,
    bc.adj_efc_pos,
    bc.adj_contact_pos,
    bc.adj_contact_frame,
    bc.adj_subtree_com,
    bc.adj_cdof,
    bc.res_flexvert_xpos,
    bc.res_contact_surfacevel,
  ):
    array.zero_()
  # The pass applied its constraint parameter residuals; the main solve's pass applies its own.
  for _, residual in model_adjoint._constraint_param_pairs(m, bc):
    residual.zero_()

  # Main solve, through the fixed forces' efc_force cotangent.
  wp.launch(
    _main_cotangent,
    dim=(nworld, d_bwd.njmax),
    inputs=[
      m.nv,
      m.is_sparse,
      d_out.nefc,
      d_out.contact.efc_address,
      d_out.efc.type,
      d_out.efc.id,
      *efc_in,
      d_out.efc.force,
      ctx.w,
      ctx.sensor_s,
    ],
    outputs=[bc.sensor_adj_efc_force],
  )
  if m.opt.cone == ConeType.ELLIPTIC and d_bwd.naconmax:
    wp.launch(
      _elliptic_main_cotangent,
      dim=d_bwd.naconmax,
      inputs=[
        d_out.contact.dim,
        d_out.contact.efc_address,
        d_out.contact.worldid,
        d_out.efc.force,
        d_out.nacon,
        ctx.mode,
        ctx.Jw,
        ctx.sensor_s,
      ],
      outputs=[bc.sensor_adj_efc_force],
    )
  ctx.adj_qacc.zero_()
  d_states = dataclasses.replace(d_out, efc=dataclasses.replace(d_out.efc, state=ctx.state))
  if d_bwd.naconmax:
    constraint_adjoint.contact_force_qacc(m, d_states, d_main, bc.sensor_adj_efc_force, ctx.adj_qacc)
    if m.nflex:
      collision_flex_adjoint.force_qacc(m, d_states, d_main, bc.sensor_adj_efc_force, ctx.adj_qacc)
  constraint_adjoint.noncontact_force_qacc(m, d_states, d_main, bc.sensor_adj_efc_force, ctx.adj_qacc)
  ift(m, d, dataclasses.replace(d_bwd, qacc=ctx.qacc), ctx.adj_qacc, bc)


def _residuals(m: Model, d: Data, d_final: Data, lam: wp.array, Jaref: wp.array, bc: BackwardContext, ctx: NoslipContext):
  """The residual reverse of forward_backward_ift for a given lam, without its solve."""
  from mujoco.mjx.third_party.mujoco_warp._src import adjoint
  from mujoco.mjx.third_party.mujoco_warp._src import forward_adjoint

  adjoint.contact_constraint_backward(
    m, d, d_final, lam, bc.res_qpos, bc.res_qvel, bc, extra=lambda: _elliptic_backward(m, d, d_final, ctx, bc.res_qvel, bc)
  )
  adjoint.noncontact_constraint_backward(m, d, d_final, lam, bc.res_qpos, bc.res_qvel, Jaref, bc)
  forward_adjoint.smooth_qvel_backward(m, d, d_final, lam, bc.adj_qvel, bc)
  forward_adjoint.smooth_qpos_backward(m, d, d_final, lam, bc.res_qpos, bc.res_qvel, bc)
  adjoint.smooth_params_backward(m, d, d_final, lam, bc)
  if m.nflex:
    smooth_flex_adjoint.backward(m, d_final, lam, bc)
