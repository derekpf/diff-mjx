# Copyright 2025 The Newton Developers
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
"""Analytic backward for step() via hybrid analytic differentiability.

This module uses implicit differentiation, auto-differentiation, and custom analytic
derivatives to compute analytic gradients. For the stationarity residual r(qacc, theta) = 0,
reverse mode solves H * lam = adj_qacc and accumulates adj_theta = -(dr/dtheta)^T * lam.
"""

import dataclasses
from typing import Any

import numpy as np
import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import adjoint_util
from mujoco.mjx.third_party.mujoco_warp._src import collision_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import collision_convex_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import collision_flex_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import constraint_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import derivative
from mujoco.mjx.third_party.mujoco_warp._src import diff
from mujoco.mjx.third_party.mujoco_warp._src import discrete_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import equality_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import forward
from mujoco.mjx.third_party.mujoco_warp._src import forward_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import history_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import io
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import model_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import model_cache
from mujoco.mjx.third_party.mujoco_warp._src import noslip_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import plastic_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import rk4_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import sensor_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import sleep_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import smooth
from mujoco.mjx.third_party.mujoco_warp._src import smooth_flex_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import smooth_kinematics_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import smooth_tendon_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import solver
from mujoco.mjx.third_party.mujoco_warp._src import tendon_armature_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import transmission_adjoint
from mujoco.mjx.third_party.mujoco_warp._src.types import H_ONE_TILE_MAX
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import TILE_SIZE_JTDAJ_DENSE
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import BiasType
from mujoco.mjx.third_party.mujoco_warp._src.types import ConeType
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import DynType
from mujoco.mjx.third_party.mujoco_warp._src.types import EnableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import GainType
from mujoco.mjx.third_party.mujoco_warp._src.types import IntegratorType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import SolverType
from mujoco.mjx.third_party.mujoco_warp._src.types import mat66
from mujoco.mjx.third_party.mujoco_warp._src.warp_util import cache_kernel
from mujoco.mjx.third_party.mujoco_warp._src.warp_util import event_scope
from mujoco.mjx.third_party.mujoco_warp._src.warp_util import is_array_spec

# These kernels differentiate through @wp.funcs defined in other modules.
wp.set_module_options({"enable_backward": True})

# BackwardContext scratch accumulators; helper-local buffers are initialized by their producers.
_SCRATCH_FIELDS_TO_ZERO = (
  # State and residual accumulators.
  "adj_qpos",
  "adj_qvel",
  "adj_qacc",
  "adj_mocap_pos",
  "adj_mocap_quat",
  "res_qpos",
  "res_qvel",
  "res_ten_length",
  "res_ten_J",
  "adj_dof",
  "res_dof",
  # Contact accumulators.
  "adj_efc_pos",
  "adj_contact_pos",
  "adj_contact_frame",
  "adj_contact_dist",
  "res_contact_surfacevel",
  "res_flexvert_xpos",
  "adj_subtree_com",
  "adj_cdof",
  # Constraint-parameter accumulators.
  "res_dof_frictionloss",
  "res_dof_solref",
  "res_dof_solimp",
  "res_eq_solref",
  "res_eq_solimp",
  "res_jnt_solref",
  "res_jnt_solimp",
  "res_plastic",
)


def _reset_backward_context(bc: BackwardContext):
  """Resets accumulators, leaving producer-initialized scratch for its next use."""
  for field in dataclasses.fields(bc):
    value = getattr(bc, field.name)
    if isinstance(value, wp.array):
      if field.name in _SCRATCH_FIELDS_TO_ZERO:
        value.zero_()
      if value.grad is not None:
        value.grad.zero_()


_SUPPORTED_CACHE: dict = {}


def _model_supported(m: Model) -> tuple[tuple[str, ...], frozenset[str]]:
  """Returns the model's unsupported smooth features and parameter limitations, cached per model."""
  return model_cache.cached(_SUPPORTED_CACHE, (m.body_parentid,), lambda: _inspect_model(m))


def _inspect_model(m: Model) -> tuple[tuple[str, ...], frozenset[str]]:
  reasons = []
  unsupported_parameters = set()
  if m.nflex:
    reasons.extend(smooth_flex_adjoint.model_reasons(m))
  if m.body_freeadr.size:
    dofadr = m.body_dofadr.numpy()[m.body_freeadr.numpy()]
    rowadr, rownnz, colind = m.M_rowadr.numpy(), m.M_rownnz.numpy(), m.M_colind.numpy()
    for adr in dofadr:
      for row in range(adr + 3, adr + 6):
        columns = colind[rowadr[row] : rowadr[row] + rownnz[row]]
        if not np.isin(np.arange(adr, adr + 3), columns).all():
          unsupported_parameters.add("body_ipos")
        if not np.isin(np.arange(adr + 3, row + 1), columns).all():
          unsupported_parameters.add("body_iquat")
  if m.wrap_chain_adr.size and m.max_wrap_chain > smooth_tendon_adjoint.CHAIN_MAX:
    reasons.append(f"tendon wrapping chains of more than {smooth_tendon_adjoint.CHAIN_MAX} geoms")
  if m.nactuator:
    trntype = m.actuator_trntype.numpy()
    gaintype = m.actuator_gaintype.numpy()
    biastype = m.actuator_biastype.numpy()
    dyntype = m.actuator_dyntype.numpy()
    stateful = m.actuator_actadr.numpy() >= 0
    if (
      not np.isin(gaintype, (GainType.FIXED, GainType.AFFINE, GainType.MUSCLE, GainType.DCMOTOR, GainType.PID)).all()
      or not np.isin(biastype, (BiasType.NONE, BiasType.AFFINE, BiasType.MUSCLE, BiasType.DCMOTOR)).all()
    ):
      reasons.append("user or SO(3) actuator gain/bias")
    if np.any(stateful & (dyntype == DynType.USER)):
      reasons.append("user activation dynamics")
  return tuple(reasons), frozenset(unsupported_parameters)


def _assert_model_supported(m: Model):
  """Rejects unsupported model capabilities and requested parameter gradients."""
  reasons, limitations = _model_supported(m)
  if reasons:
    raise NotImplementedError("adjoint.step_backward does not support: " + "; ".join(reasons))
  # Gradient requests can change; cached parameter-layout limitations do not.
  unsupported = sorted(name for name in limitations if getattr(m, name).requires_grad)
  if unsupported:
    raise NotImplementedError(
      "adjoint.step_backward does not support: "
      + "; ".join(f"{name} gradients with a compiled free-body mass layout missing couplings" for name in unsupported)
    )


def create_backward_context(m: Model, d: Data) -> BackwardContext:
  """Initializes analytic differentiation and allocates backward workspace for ``(m, d)``.

  Create the context before recording a tape or capturing a CUDA graph. State, ctrl and, for
  supported sensors, sensordata receive gradient buffers automatically. Model parameters, applied
  forces, mocap poses and step outputs' xpos, xquat and site_xpos are opt-in via requires_grad.
  """
  _register_adjoints()
  with model_cache.record() as metadata:
    _cache_model(m)
    if m.opt.integrator == IntegratorType.RK4:
      # The RK4 reverse replays its stages as Euler steps.
      _cache_model(rk4_adjoint.euler_model(m))
  bc = _create_backward_context(m, d)
  # The backward reads the model's metadata from here when m's arrays are fresh views.
  bc.model_metadata = metadata
  return bc


def _cache_model(m: Model):
  """Caches fixed model metadata before CUDA capture."""
  _model_supported(m)
  smooth_flex_adjoint.flex_plastic(m)
  if m.nsensor:
    sensor_adjoint.sensor_flags(m)
  if m.nactuator or m.njnt:
    transmission_adjoint.transmission_flags(m)
  history_adjoint.actuator_history(m)
  tendon_armature_adjoint.spatial_armature_cached(m)


# Feature-specific BackwardContext scratch, allocated only for models with the feature (see
# _context_features); the other fields serve every model.
_FEATURE_FIELDS = {
  "implicit": ("qLU", "qLUT", "implicit_qvel", "implicit_qacc", "implicit_lam", "implicit_cvel", "implicit_cdof_dot"),
  "sensor": (
    "sensor_adj_cvel",
    "sensor_adj_cacc",
    "sensor_adj_cdof_dot",
    "sensor_adj_cfrc_int",
    "sensor_adj_cfrc_body",
    "sensor_adj_dof",
  ),
  # Also the step output qfrc_actuator's cotangent, identically zero without actuators or their
  # gravity compensation.
  "actuator": (
    "sensor_adj_actuator_length",
    "sensor_adj_actuator_velocity",
    "sensor_adj_actuator_force",
    "sensor_adj_qfrc_actuator",
  ),
  # The noslip reverse also works in sensor_adj_efc_force.
  "sensor_force": ("sensor_adj_efc_force",),
  "sensor_contact": ("sensor_adj_contact_pos", "sensor_adj_contact_frame", "sensor_adj_contact_dist"),
  "adhesion": ("adh_adj_contact_pos", "adh_adj_contact_frame"),
  "frame": (
    "frame_adj_cdof",
    "frame_adj_cdof_dot",
    "frame_adj_cvel",
    "frame_adj_xipos",
    "frame_adj_xiquat",
    "frame_adj_subtree_com",
  ),
  "transmission": ("trn_adj_xipos", "trn_adj_xiquat", "trn_adj_cdof", "trn_adj_subtree_com"),
}
_FEATURE_OF_FIELD = {name: feature for feature, names in _FEATURE_FIELDS.items() for name in names}


def _context_features(m: Model) -> frozenset[str]:
  """Returns the _FEATURE_FIELDS groups that the backward of m uses, from cached model metadata."""
  sensors = bool(m.nsensor)
  sflags = sensor_adjoint.sensor_flags(m) if sensors else None
  contact_sensors = sensors and (sflags.force_torque or sflags.touch or sflags.contact_data or sflags.geom_distance)
  transmission = bool(m.nactuator or m.njnt) and any(transmission_adjoint.transmission_flags(m)[:3])
  frame = bool(m.eq_connect_adr.size or m.eq_wld_adr.size or m.has_fluid or m.flg_surfacevel)
  flags = {
    "implicit": m.opt.integrator == IntegratorType.IMPLICIT,
    "sensor": sensors,
    "actuator": sensors or bool(m.nactuator) or (bool(m.njnt) and transmission_adjoint.gravcomp_active(m)),
    "sensor_force": sensors or noslip_adjoint.noslip_active(m),
    "sensor_contact": contact_sensors,
    "adhesion": bool(m.flg_adhesion or m.nacttrnbody),
    "frame": frame or tendon_armature_adjoint.spatial_armature_cached(m),
    "transmission": transmission,
  }
  return frozenset(name for name, used in flags.items() if used)


def _create_backward_context(m: Model, d: Data) -> BackwardContext:
  """Allocates backward scratch without inspecting model support."""
  sizes = {field.name: getattr(m, field.name) for field in dataclasses.fields(Model) if field.type is int}
  sizes.update(nworld=d.nworld, njmax=d.efc.type.shape[1], naconmax=d.contact.pos.shape[0], qld_total=d.qLD.shape[1])
  features = _context_features(m)
  unneeded = _FEATURE_FIELDS.keys() - features
  # Fields of unneeded features are empty: their leading dimension (nworld or naconmax) is 0.
  unused = dict(sizes, nworld=0, naconmax=0)
  arrays = {
    field.name: io._create_array(None, field.type, unused if _FEATURE_OF_FIELD.get(field.name, "") in unneeded else sizes)
    for field in dataclasses.fields(BackwardContext)
    if is_array_spec(field.type)
  }
  arrays.update(
    res_dof_frictionloss=wp.zeros_like(m.dof_frictionloss, requires_grad=False),
    res_dof_solref=wp.zeros_like(m.dof_solref, requires_grad=False),
    res_dof_solimp=wp.zeros_like(m.dof_solimp, requires_grad=False),
    res_eq_solref=wp.zeros_like(m.eq_solref, requires_grad=False),
    res_eq_solimp=wp.zeros_like(m.eq_solimp, requires_grad=False),
    res_jnt_solref=wp.zeros_like(m.jnt_solref, requires_grad=False),
    res_jnt_solimp=wp.zeros_like(m.jnt_solimp, requires_grad=False),
    res_body_mass=wp.zeros_like(m.body_mass, requires_grad=False),
    res_body_inertia=wp.zeros_like(m.body_inertia, requires_grad=False),
    free_block=wp.empty((d.nworld, m.body_freeadr.size), dtype=mat66),
    free_block_full=wp.empty((d.nworld, m.body_freeadr.size), dtype=mat66),
    **_jtdaj_scratch(m, d),
  )
  if m.nD:
    # Every context fills its integrator-independent tables, so that it serves any integrator.
    arrays["D_transpose"] = wp.array(_d_transpose(m), dtype=int)
  bc = BackwardContext(
    solver_ctx=solver.create_solver_context(_newton_model(m), d),
    scratch=adjoint_util._clone_nograd(d, _scratch_field),
    collision_ctx=collision_convex_adjoint.create_collision_backward_context(m, d),
    features=features,
    **arrays,
  )
  sleep_adjoint.fill_awake_view(m, bc)
  bc.noslip_ctx = noslip_adjoint.create_context(m, d)
  bc.sensor_ctx = sensor_adjoint.create_context(m, d)
  if m.opt.integrator == IntegratorType.RK4:
    bc.rk4_ctx = rk4_adjoint.create_context(m, d)
  return bc


def _d_transpose(m: Model) -> np.ndarray:
  """Returns each D-structure entry's index of its transposed entry (the pattern is symmetric)."""
  rownnz, rowadr, colind = m.D_rownnz.numpy(), m.D_rowadr.numpy(), m.D_colind.numpy()
  index = {}
  for row in range(m.nv):
    for k in range(rowadr[row], rowadr[row] + rownnz[row]):
      index[(row, int(colind[k]))] = k
  transpose = np.empty(m.nD, dtype=np.int32)
  for (row, col), k in index.items():
    transpose[k] = index[(col, row)]
  return transpose


def _jtdaj_scratch(m: Model, d: Data) -> dict[str, wp.array | None]:
  """Allocates the sparse Newton Hessian's block list, which only Newton forwards build."""
  sparse = m.is_sparse
  njmax = d.efc.type.shape[1]
  return {
    "jtdaj_adr": wp.empty((d.nworld, njmax), dtype=int) if sparse else None,
    "jtdaj_nrow": wp.empty((d.nworld, njmax), dtype=int) if sparse else None,
    "jtdaj_nblock": wp.empty(d.nworld, dtype=int) if sparse else None,
  }


@wp.kernel(enable_backward=False)
def _jtdaj_blocks(
  # Data in:
  nefc_in: wp.array[int],
  efc_type_in: wp.array2d[int],
  efc_id_in: wp.array2d[int],
  # Data out:
  efc_jtdaj_adr_out: wp.array2d[int],
  efc_jtdaj_nrow_out: wp.array2d[int],
  efc_jtdaj_nblock_out: wp.array[int],
):
  """Groups each constraint's consecutive efc rows, which share their sparsity, into a block."""
  worldid, efcid = wp.tid()
  nefc = wp.min(nefc_in[worldid], efc_type_in.shape[1])
  if efcid >= nefc:
    return
  kind = efc_type_in[worldid, efcid]
  objid = efc_id_in[worldid, efcid]
  if efcid > 0:
    if efc_type_in[worldid, efcid - 1] == kind and efc_id_in[worldid, efcid - 1] == objid:
      return
  nrow = int(1)
  while efcid + nrow < nefc:
    if efc_type_in[worldid, efcid + nrow] != kind or efc_id_in[worldid, efcid + nrow] != objid:
      break
    nrow += 1
  blockid = wp.atomic_add(efc_jtdaj_nblock_out, worldid, 1)  # kernel_analyzer: ignore[atomic]
  efc_jtdaj_adr_out[worldid, blockid] = efcid
  efc_jtdaj_nrow_out[worldid, blockid] = nrow


def _newton_model(m: Model) -> Model:
  """Returns m with the Newton solver, whose Hessian the backward solves with.

  The backward differentiates the converged acceleration, which is the minimizer of the same
  convex problem whichever solver found it, so CG steps reuse Newton's Hessian. Their gradients
  are as accurate as the forward's convergence: float32 CG can stop well short of round-off.
  """
  if m.opt.solver == SolverType.NEWTON:
    return m
  return dataclasses.replace(m, opt=dataclasses.replace(m.opt, solver=SolverType.NEWTON))


def _assert_step_supported(m: Model):
  """Rejects configurations without a complete analytic backward."""
  if m.opt.iterations <= 0:
    raise NotImplementedError("adjoint.step_backward requires solver iterations > 0")
  if m.opt.integrator == IntegratorType.DISCRETE:
    if m.opt.enableflags & EnableBit.IPC:
      raise NotImplementedError("adjoint.step_backward does not support IPC")
  if m.opt.cone not in (ConeType.ELLIPTIC, ConeType.PYRAMIDAL):
    raise NotImplementedError("adjoint.step_backward supports only elliptic and pyramidal cones")
  callbacks = []
  if not (m.opt.disableflags & DisableBit.ACTUATION):
    callbacks.append("control")
    if m.nactuator:
      callbacks.extend(("act_dyn", "act_gain", "act_bias"))
  if (m.opt.disableflags & (DisableBit.SPRING | DisableBit.DAMPER)) != (DisableBit.SPRING | DisableBit.DAMPER):
    callbacks.append("passive")
  for name in callbacks:
    if getattr(m.callback, name):
      raise NotImplementedError(f"adjoint.step_backward does not support the {name} callback")


@wp.kernel(enable_backward=False)
def _load_rhs(nv: int, adj_qacc: wp.array2d[float], grad_out: wp.array2d[float]):
  worldid, i = wp.tid()
  grad_out[worldid, i] = adj_qacc[worldid, i] if i < nv else 0.0


@cache_kernel
def _solve_adjoint_cholesky(nv: int):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(h_in: wp.array3d[float], rhs_in: wp.array2d[float], solution_out: wp.array2d[float]):
    w = wp.tid()
    h = wp.tile_load(h_in[w], shape=(nv, nv))
    wp.tile_cholesky_inplace(h, fill_mode="upper")
    rhs = wp.tile_load(rhs_in[w], shape=nv, bounds_check=True)
    solution = wp.tile_cholesky_solve(h, rhs, fill_mode="upper")
    wp.tile_store(solution_out[w], solution)

  return kernel


@event_scope
def solve_backward(m: Model, d_bwd: Data, adj_qacc: wp.array, bc: BackwardContext):
  """Solves ``H * lam = adj_qacc`` at the converged acceleration."""
  solver_ctx = bc.solver_ctx
  if m.opt.integrator == IntegratorType.DISCRETE and m.nv:
    if d_bwd.njmax == 0:
      # The forward's smooth solve in the effective metric M_hat, which is symmetric.
      derivative.eff_solve(m, d_bwd, solver_ctx.search, qfrc=adj_qacc)
      return solver_ctx
    # Otherwise the Newton Hessian holds M_hat, constraints or not.
  elif d_bwd.njmax == 0 or m.nv == 0:
    if m.nv:
      if any(tile.elemid.size for tile in m.M_tiles):
        # Newton's forward smooth solve no longer stores dense inertia factors.
        smooth.factor_solve_i(m, d_bwd, d_bwd.M, bc.qLD, bc.qLDiagInv, solver_ctx.search, adj_qacc, store_factor=False)
      else:
        smooth.solve_m(m, d_bwd, solver_ctx.search, adj_qacc)
    return solver_ctx
  # Recompute constraint forces and states in private scratch, leaving the forward data intact.
  solver._prepare_hessian(_newton_model(m), d_bwd, solver_ctx)
  if m.nv <= H_ONE_TILE_MAX:
    wp.launch_tiled(
      _solve_adjoint_cholesky(m.nv_pad),
      dim=d_bwd.nworld,
      inputs=[solver_ctx.h, adj_qacc],
      outputs=[solver_ctx.search],
      block_dim=m.block_dim.update_gradient_cholesky,
    )
  else:
    wp.launch(_load_rhs, dim=(d_bwd.nworld, m.nv_pad), inputs=[m.nv, adj_qacc], outputs=[solver_ctx.grad])
    # _update_hessian initializes the padded block to the identity.
    rhs = solver_ctx.grad.reshape((d_bwd.nworld, m.nv_pad, 1))
    # This helper loads the entire RHS before storing its solution, so reuse the padded buffer.
    wp.launch_tiled(
      solver._cholesky_factorize_solve_blocked(TILE_SIZE_JTDAJ_DENSE, m.nv_pad),
      dim=d_bwd.nworld,
      inputs=[solver_ctx.h, rhs],
      outputs=[solver_ctx.hfactor, rhs],
      block_dim=m.block_dim.update_gradient_cholesky_blocked,
    )
    wp.launch(_load_rhs, dim=(d_bwd.nworld, m.nv), inputs=[m.nv, solver_ctx.grad], outputs=[solver_ctx.search])
  return solver_ctx


@event_scope
def _residual_constraint(
  m: Model,
  d: Data,
  d_bwd: Data,
  ctx_Jaref: wp.array,
  lam: wp.array,
  res_qvel: wp.array,
  res_dof: wp.array,
  bc: BackwardContext,
):
  """Contracts active non-contact rows and scatters their state and parameter cotangents."""
  params = model_adjoint._constraint_param_pairs(m, bc)
  wp.launch(
    constraint_adjoint._constraint_residual(
      m.is_sparse, any(param.requires_grad for param, _ in params), m.opt.integrator == IntegratorType.DISCRETE
    ),
    dim=(d_bwd.nworld, d_bwd.efc.type.shape[1]),
    inputs=[
      m.nv,
      m.opt.timestep,
      m.opt.disableflags,
      m.qpos0,
      m.jnt_type,
      m.jnt_qposadr,
      m.jnt_dofadr,
      m.jnt_solref,
      m.jnt_solimp,
      m.dof_solref,
      m.dof_solimp,
      m.dof_frictionloss,
      m.dof_invweight0,
      m.eq_type,
      m.eq_obj1id,
      m.eq_obj2id,
      m.eq_solref,
      m.eq_solimp,
      m.eq_data,
      d_bwd.nefc,
      d.qpos,
      d.qvel,
      d_bwd.qacc,
      d_bwd.efc.type,
      d_bwd.efc.id,
      d_bwd.efc.J_rownnz,
      d_bwd.efc.J_rowadr,
      d_bwd.efc.J_colind,
      d_bwd.efc.J,
      d_bwd.efc.pos,
      d_bwd.efc.margin,
      d_bwd.efc.D,
      d_bwd.efc.vel,
      d_bwd.efc.aref,
      d_bwd.efc.force,
      d_bwd.efc.state,
      lam,
      ctx_Jaref,
      bc.sensor_adj_efc_force if bc.sensor_force_cotangent else None,
    ],
    outputs=[res_qvel, res_dof, *(residual if param.requires_grad else None for param, residual in params)],
  )
  model_adjoint.constraint_params_backward(m, bc)


@event_scope
def noncontact_constraint_backward(
  m: Model,
  d: Data,
  d_bwd: Data,
  lam: wp.array,
  res_qpos: wp.array,
  res_qvel: wp.array,
  ctx_Jaref: wp.array,
  bc: BackwardContext,
):
  """Accumulates non-contact residuals in input position and velocity space."""
  _residual_constraint(m, d, d_bwd, ctx_Jaref, lam, res_qvel, bc.res_dof, bc)
  equality_adjoint.frame_backward(m, d, d_bwd, lam, res_qpos, res_qvel, bc)
  if m.ntendon:
    constraint_adjoint.tendon_constraint_backward(m, d_bwd, lam, ctx_Jaref, bc)
  wp.launch(
    smooth_kinematics_adjoint._dof_to_qpos,
    dim=(d.nworld, m.njnt),
    inputs=[m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d.qpos, bc.res_dof],
    outputs=[res_qpos],
  )


def _residual_contact(
  m: Model,
  d: Data,
  d_bwd: Data,
  lam: wp.array,
  res_qvel: wp.array,
  bc: BackwardContext,
):
  """Accumulates contact residual VJPs without staging per-contact spatial adjoints."""
  wp.launch(
    constraint_adjoint._contact_residual(
      int(m.opt.cone),
      m.geom_friction.requires_grad,
      m.pair_friction.requires_grad,
      bc.sensor_force_cotangent,
      m.opt.integrator == IntegratorType.DISCRETE,
    ),
    dim=d_bwd.naconmax,
    # A warp per block spreads sparse contact batches across more SMs.
    block_dim=32,
    inputs=[
      m.ngeom,
      m.opt.timestep,
      m.opt.disableflags,
      m.opt.impratio_invsqrt,
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_invweight0,
      m.dof_parentid,
      m.geom_bodyid,
      m.geom_priority,
      m.geom_friction,
      m.pair_friction,
      m.nxn_pairid,
      d.qvel,
      d_bwd.qacc,
      d_bwd.subtree_com,
      d_bwd.cdof,
      d_bwd.contact.pos,
      d_bwd.contact.frame,
      d_bwd.contact.friction,
      d_bwd.contact.solref,
      d_bwd.contact.solreffriction,
      d_bwd.contact.solimp,
      d_bwd.contact.dim,
      d_bwd.contact.geom,
      d_bwd.contact.efc_address,
      d_bwd.contact.worldid,
      d_bwd.contact.adhesion,
      d_bwd.contact.surfacevel,
      d_bwd.efc.pos,
      d_bwd.efc.margin,
      d_bwd.efc.D,
      d_bwd.efc.force,
      d_bwd.efc.state,
      d_bwd.nacon,
      lam,
      bc.sensor_adj_efc_force,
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


@event_scope
def contact_constraint_backward(
  m: Model,
  d: Data,
  d_bwd: Data,
  lam: wp.array,
  res_qpos: wp.array,
  res_qvel: wp.array,
  bc: BackwardContext,
  extra=None,
):
  """Accumulates the contact residual VJP in input position and velocity space.

  extra, if given, adds further contact residual terms before they are mapped to the inputs.
  """
  _residual_contact(m, d, d_bwd, lam, res_qvel, bc)
  if extra is not None:
    extra()
  if m.nflex:
    collision_flex_adjoint.residual(m, d_bwd, lam, bc)
  if m.flg_surfacevel and m.opt.run_collision_detection:
    # Caller-supplied contacts carry their surface velocity as a constant.
    constraint_adjoint.surfacevel_backward(m, d, d_bwd, res_qpos, bc)
  collision_adjoint.contact_qpos_vjp(
    m,
    d_bwd,
    d.qpos,
    bc.adj_contact_pos,
    bc.adj_contact_frame,
    bc.adj_efc_pos,
    bc.adj_subtree_com,
    bc.adj_cdof,
    res_qpos,
    bc,
  )
  if d.mocap_pos.grad is not None or d.mocap_quat.grad is not None:
    smooth_kinematics_adjoint.kinematics_mocap_backward(m, d_bwd, bc, contact=True)


@event_scope
def smooth_params_backward(m: Model, d: Data, d_bwd: Data, lam: wp.array, bc: BackwardContext):
  """Accumulates smooth Model parameter gradients."""
  if m.dof_armature.requires_grad or m.dof_damping.requires_grad:
    wp.launch(
      model_adjoint._smooth_param_vjp,
      dim=(d.nworld, m.nv),
      inputs=[m.opt.disableflags, m.dof_armature, m.dof_damping, d.qvel, d_bwd.qacc, lam, bc.y_remap, bc.w_dir],
      outputs=[
        m.dof_armature.grad if m.dof_armature.requires_grad else None,
        m.dof_damping.grad if m.dof_damping.requires_grad else None,
      ],
    )


@wp.kernel(enable_backward=False)
def _accum_input_adjoint(direct: wp.array2d[float], residual: wp.array2d[float], adj_out: wp.array2d[float]):
  w, i = wp.tid()
  adj_out[w, i] += direct[w, i] - residual[w, i]


def _write_input_adjoints(d: Data, bc: BackwardContext):
  """Combines direct state adjoints with implicit residual VJPs."""
  if d.qpos.grad is not None:
    wp.launch(_accum_input_adjoint, dim=d.qpos.shape, inputs=[bc.adj_qpos, bc.res_qpos], outputs=[d.qpos.grad])
  if d.qvel.grad is not None:
    wp.launch(_accum_input_adjoint, dim=d.qvel.shape, inputs=[bc.adj_qvel, bc.res_qvel], outputs=[d.qvel.grad])
  if d.plastic.grad is not None and d.plastic.shape[1]:
    # The reference update writes its direct cotangents into d.plastic.grad.
    wp.launch(adjoint_util._sub_cols, dim=d.plastic.shape, inputs=[d.plastic.grad, bc.res_plastic], outputs=[d.plastic.grad])


@event_scope
def forward_backward_ift(m: Model, d: Data, d_bwd: Data, adj_qacc: wp.array, bc: BackwardContext):
  """Differentiates forward dynamics at the converged acceleration."""
  solver_ctx = solve_backward(m, d_bwd, adj_qacc, bc)
  lam = solver_ctx.search
  if m.opt.integrator == IntegratorType.DISCRETE:
    # Free bodies that nothing couples advance with their own gyroscopic solve.
    discrete_adjoint.free_gyro_backward(m, d_bwd, adj_qacc, lam, bc)
  if d_bwd.njmax and m.nv:
    contact_constraint_backward(m, d, d_bwd, lam, bc.res_qpos, bc.res_qvel, bc)
    noncontact_constraint_backward(m, d, d_bwd, lam, bc.res_qpos, bc.res_qvel, solver_ctx.Jaref, bc)
  if m.opt.integrator == IntegratorType.DISCRETE:
    discrete_adjoint.residual_backward(m, d_bwd, lam, bc)
  forward_adjoint.smooth_qvel_backward(m, d, d_bwd, lam, bc.adj_qvel, bc)
  forward_adjoint.smooth_qpos_backward(m, d, d_bwd, lam, bc.res_qpos, bc.res_qvel, bc)
  smooth_params_backward(m, d, d_bwd, lam, bc)
  if m.nflex:
    smooth_flex_adjoint.backward(m, d_bwd, lam, bc)


_STEP_IN_FIELDS = (
  "qpos",
  "qvel",
  "act",
  "history",
  "plastic",
)
_STEP_OUT_FIELDS = (
  "qpos",
  "qvel",
  "qacc",
  "act",
  "act_dot",
  "history",
  "plastic",
)
# Differentiable mjSTATE_USER inputs, including copies to the output Data.
_STEP_USER_FIELDS = ("ctrl",)
# mjSTATE_USER inputs and their output copies differentiated when `requires_grad` is enabled.
_STEP_OPTIONAL_USER_FIELDS = (
  "qfrc_applied",
  "xfrc_applied",
  "mocap_pos",
  "mocap_quat",
)
_STEP_MODEL_FIELDS = (
  (
    "body_mass",
    "body_inertia",
    "body_ipos",
    "body_iquat",
    "dof_armature",
    "dof_damping",
    "jnt_stiffness",
    "jnt_stiffnesspoly",
    "qpos_spring",
    "tendon_stiffness",
    "tendon_stiffnesspoly",
    "tendon_damping",
    "tendon_dampingpoly",
    "tendon_lengthspring",
    "tendon_solref_lim",
    "tendon_solimp_lim",
    "tendon_solref_fri",
    "tendon_solimp_fri",
    "tendon_frictionloss",
    "jnt_solref",
    "jnt_solimp",
    "dof_solref",
    "dof_solimp",
    "dof_frictionloss",
    "eq_solref",
    "eq_solimp",
    "geom_friction",
    "pair_friction",
  )
  + smooth_flex_adjoint.PARAMETER_FIELDS
  + collision_flex_adjoint.PARAMETER_FIELDS
)
_KINEMATICS_IN_FIELDS = ("qpos", "qvel", "mocap_pos", "mocap_quat")
_KINEMATICS_OUT_FIELDS = ("site_xpos", "xpos", "xquat", "ten_length", "ten_J", "flexvert_xpos", "flexnode_xpos")
# Outputs differentiated when `requires_grad` is enabled, or a cotangent is seeded after recording;
# _default_sensor_fields enables sensordata whenever the model's sensors support it.
_SENSOR_OUT_FIELDS = ("sensordata",)
_ACTUATOR_OUT_FIELDS = ("actuator_force", "qfrc_actuator")
# Poses of frames and points fixed to bodies, which the kinematics reverse maps as body poses.
_FRAME_OUT_FIELDS = ("site_xquat", "geom_xpos", "geom_xquat", "xanchor")
# Inertial frames and subtree centers of mass, which also depend on inertial parameters.
_INERTIAL_OUT_FIELDS = ("xipos", "xiquat", "subtree_com")
_STEP_OPTIONAL_OUT_FIELDS = _SENSOR_OUT_FIELDS + _ACTUATOR_OUT_FIELDS + _FRAME_OUT_FIELDS + _INERTIAL_OUT_FIELDS
# Kinematic outputs whose cotangents the kinematics reverse maps to qpos and mocap poses.
_KINEMATICS_GRAD_FIELDS = _KINEMATICS_OUT_FIELDS + _FRAME_OUT_FIELDS
# Step outputs computed from the step input's kinematics, whose cotangents need them replayed.
_STEP_KINEMATICS_FIELDS = _KINEMATICS_GRAD_FIELDS + _INERTIAL_OUT_FIELDS
# Fields smooth.kinematics, smooth.com_pos, smooth.tendon and the tendon velocity write: the step
# backward replays them when the output's kinematics may have been recomputed, else borrows them.
_REPLAY_FIELDS = (
  "xpos",
  "xquat",
  "xipos",
  "xiquat",
  "xanchor",
  "xaxis",
  "geom_xpos",
  "geom_xquat",
  "site_xpos",
  "site_xquat",
  "subtree_com",
  "cdof",
  "cinert",
  "ten_J",
  "ten_length",
  "ten_velocity",
  "ten_wrapadr",
  "ten_wrapnum",
  "wrap_obj",
  "wrap_xpos",
)
# Data fields the backward computes or reads in its private scratch: the replayed kinematics and
# the velocity terms the sleep reverse replays, the state the integrator reverse advances, the
# constraint forces and states of the Hessian rebuild, the overflow flags of the solver runs, and
# the acceleration the flex replays' vertex gathers read.
_SCRATCH_FIELDS = frozenset(
  _REPLAY_FIELDS + ("cvel", "cdof_dot", "actuator_velocity") + ("qpos", "qvel", "efc.force", "efc.state") + ("overflow", "qacc")
)


def _scratch_field(path: str) -> bool:
  """Returns whether the backward scratch allocates the Data field at dotted path `path`."""
  # Also what the flex replay (smooth.flex) writes: flex and flex face fields, empty without flexes.
  return path in _SCRATCH_FIELDS or path.startswith(("flex", "face_"))


def _has_kinematics_grad(d: Data, fields: tuple[str, ...] = _KINEMATICS_GRAD_FIELDS) -> bool:
  """Returns whether a nonempty kinematic output among `fields` has a gradient buffer."""
  return any(getattr(d, name).size and getattr(d, name).requires_grad for name in fields)


def _default_sensor_fields(
  m: Model, d: Data, d_out: Data | None = None, *, bc: BackwardContext | None = None
) -> tuple[str, ...]:
  """Enables sensordata gradients by default when the model's sensors run and support them."""
  del d, bc
  if d_out is None or not m.nsensor or (m.opt.disableflags & DisableBit.SENSOR) or sensor_adjoint.model_reasons(m):
    return ()
  return _SENSOR_OUT_FIELDS


def _has_sensor_grad(m: Model, d: Data) -> bool:
  """Returns whether the step differentiates sensordata: it has a gradient buffer and sensors run.

  With sensors disabled the forward zeroes sensordata, so its cotangent contributes nothing.
  """
  return bool(d.sensordata.size) and d.sensordata.requires_grad and not (m.opt.disableflags & DisableBit.SENSOR)


def _shares_memory(a: wp.array, b: wp.array) -> bool:
  """Returns whether two nonempty arrays share any memory."""
  return bool(a.size and b.size) and a.ptr < b.ptr + b.capacity and b.ptr < a.ptr + a.capacity


def _context_supported(m: Model, d: Data, *, bc: BackwardContext | None = None) -> tuple[str, ...]:
  """Checks that an explicitly supplied workspace fits the model and data."""
  if bc is None:
    return ()
  if bc.qDeriv.shape != (d.nworld, m.nC):
    return ("backward context has an incompatible velocity-matrix shape",)
  missing = _context_features(m) - bc.features
  if missing:
    return ("backward context was created for a model without " + ", ".join(sorted(missing)),)
  for name in ("qpos", "qvel", "xpos", "geom_xpos", "site_xpos"):
    if getattr(bc.scratch, name).shape != getattr(d, name).shape:
      return (f"backward context has an incompatible {name} shape",)
  if bc.qLD.shape != d.qLD.shape:
    return ("backward context has an incompatible qLD shape",)
  for name in ("naconmax", "njmax"):
    if getattr(bc.scratch, name) != getattr(d, name):
      return (f"backward context has an incompatible {name}",)
  # Integrator- and solver-specific workspaces exist only for the options the context was made for.
  if _noslip_reverse(m, d) and bc.noslip_ctx is None:
    return ("backward context was created without the noslip solver",)
  if m.opt.integrator == IntegratorType.RK4 and bc.rk4_ctx is None:
    return ("backward context was created for an integrator other than RK4",)
  return ()


def _noslip_reverse(m: Model, d: Data) -> bool:
  """Whether the step's reverse goes through the noslip solver's."""
  return noslip_adjoint.noslip_active(m) and bool(d.efc.type.shape[1]) and bool(m.nv)


def step_supported(m: Model, d: Data, d_out: Data | None = None, *, bc: BackwardContext | None = None) -> tuple[str, ...]:
  """Returns unsupported-step reasons using the diff API's callback signature."""
  if d_out is None or d_out is d:
    return ("step() differentiation requires distinct input and output Data; in-place is unsupported",)
  for name in ("nworld", "naconmax", "njmax"):
    if getattr(d, name) != getattr(d_out, name):
      return (f"step() differentiation expected matching {name}",)
  reasons = _context_supported(m, d, bc=bc)
  if reasons:
    return reasons
  # The backward linearizes at the input state, so the step must not overwrite it.
  for name in _STEP_IN_FIELDS:
    if any(_shares_memory(getattr(d, name), getattr(d_out, out)) for out in _STEP_OUT_FIELDS):
      return (f"step() differentiation requires distinct state buffers; input {name} aliases output state",)
  try:
    _assert_step_supported(m)
    _assert_model_supported(m)
    if d.naconmax and m.opt.run_collision_detection:
      collision_adjoint.assert_collision_supported(m)
    if _has_sensor_grad(m, d_out):
      reasons = sensor_adjoint.model_reasons(m)
      if reasons:
        return reasons
  except NotImplementedError as error:
    return (str(error),)
  return ()


@wp.kernel(enable_backward=False)
def _accum_user_adjoint(adj_in: wp.array2d[Any], adj_out: wp.array2d[Any]):
  w, i = wp.tid()
  adj_out[w, i] += adj_in[w, i]


def _write_user_adjoints(d: Data, d_out: Data, bc: BackwardContext):
  """Accumulates user-input scratch contributions and gradients through copied inputs."""
  direct = {"mocap_pos": bc.adj_mocap_pos, "mocap_quat": bc.adj_mocap_quat}
  for name in _STEP_USER_FIELDS + _STEP_OPTIONAL_USER_FIELDS:
    src, dst = getattr(d, name), getattr(d_out, name)
    if src.grad is None:
      continue
    if name in direct:
      wp.launch(_accum_user_adjoint, dim=(d.nworld, src.shape[1]), inputs=[direct[name]], outputs=[src.grad])
    # Shared gradient storage already contains downstream uses of the held input.
    if dst.grad is not None and src.grad.ptr != dst.grad.ptr:
      wp.launch(_accum_user_adjoint, dim=src.shape, inputs=[dst.grad], outputs=[src.grad])


@wp.kernel(enable_backward=False)
def _accum_kinematics_adjoints(
  # In:
  adj_qpos: wp.array2d[float],
  adj_mocap_pos: wp.array2d[wp.vec3],
  adj_mocap_quat: wp.array2d[wp.quat],
  # Out:
  adj_qpos_out: wp.array2d[float],
  adj_mocap_pos_out: wp.array2d[wp.vec3],
  adj_mocap_quat_out: wp.array2d[wp.quat],
):
  w, i = wp.tid()
  if adj_qpos_out and i < adj_qpos_out.shape[1]:
    adj_qpos_out[w, i] += adj_qpos[w, i]
  if adj_mocap_pos_out and i < adj_mocap_pos_out.shape[1]:
    adj_mocap_pos_out[w, i] += adj_mocap_pos[w, i]
  if adj_mocap_quat_out and i < adj_mocap_quat_out.shape[1]:
    adj_mocap_quat_out[w, i] += adj_mocap_quat[w, i]


def _write_kinematics_adjoints(d: Data, bc: BackwardContext):
  """Accumulates FK input gradients and consumes its overwritten output cotangents."""
  grads = [d.qpos.grad, d.mocap_pos.grad, d.mocap_quat.grad]
  wp.launch(
    _accum_kinematics_adjoints,
    dim=(d.nworld, max((grad.shape[1] for grad in grads if grad is not None), default=0)),
    inputs=[bc.adj_qpos, bc.adj_mocap_pos, bc.adj_mocap_quat],
    outputs=grads,
  )
  _clear_adjoints(d, _KINEMATICS_GRAD_FIELDS)


def _clear_adjoints(d: Data, fields: tuple[str, ...]):
  """Clears the gradients of the consumed outputs `fields`."""
  for name in fields:
    grad = getattr(d, name).grad
    if grad is not None and grad.size:
      grad.zero_()


@wp.kernel(enable_backward=False)
def _world_com_vjp(
  # Model:
  body_rootid: wp.array[int],
  body_subtreemass: wp.array2d[float],
  # Data in:
  subtree_com_in: wp.array2d[wp.vec3],
  # In:
  adj_subtree_com: wp.array2d[wp.vec3],
  # Out:
  adj_subtree_com_out: wp.array2d[wp.vec3],
  res_body_mass_out: wp.array2d[float],
):
  """Spreads the world's subtree COM cotangent over its trees' COMs, which the COM reverse maps.

  The world's COM is its trees' COMs weighted by the trees' masses over the total mass.
  """
  worldid, bodyid = wp.tid()
  if bodyid == 0:
    return
  mass_id = worldid % body_subtreemass.shape[0]
  total = body_subtreemass[mass_id, 0]
  if total < MJ_MINVAL:
    return  # The world's COM is then its own inertial position, which is fixed.
  com_bar = adj_subtree_com[worldid, 0]
  root = body_rootid[bodyid]
  if root == bodyid:
    adj_subtree_com_out[worldid, bodyid] += (body_subtreemass[mass_id, bodyid] / total) * com_bar
  if res_body_mass_out:
    # The tree weights' mass dependence: the COM reverse maps that of the tree COMs.
    mass_bar = wp.dot(com_bar, subtree_com_in[worldid, root] - subtree_com_in[worldid, 0]) / total
    wp.atomic_add(res_body_mass_out, worldid % res_body_mass_out.shape[0], bodyid, mass_bar)  # kernel_analyzer: ignore[atomic]


def _inertial_backward(m: Model, d_out: Data, d_bwd: Data, bc: BackwardContext):
  """Adds the cotangents of the inertial frames, subtree COMs and qfrc_actuator in d_out.

  They take the sensors' reverses: qfrc_actuator's goes to the actuator reverse with those of
  JOINTACTFRC sensors, and the gravity compensation part of it and the inertial outputs' map to
  qpos, mocap poses and inertial parameters as the sensors' inertial cotangents do.
  """
  # Without the context's actuator scratch, qfrc_actuator is identically zero.
  qfrc_bar = d_out.qfrc_actuator.grad if "actuator" in bc.features else None
  if qfrc_bar is not None:
    if not bc.sensor_actuator_cotangent:
      for array in (
        bc.sensor_adj_actuator_length,
        bc.sensor_adj_actuator_velocity,
        bc.sensor_adj_actuator_force,
        bc.sensor_adj_qfrc_actuator,
      ):
        array.zero_()
      bc.sensor_actuator_cotangent = True
    wp.launch(_accum_user_adjoint, dim=qfrc_bar.shape, inputs=[qfrc_bar], outputs=[bc.sensor_adj_qfrc_actuator])
  gravcomp = qfrc_bar is not None and transmission_adjoint.gravcomp_active(m)
  grads = {name: getattr(d_out, name).grad for name in _INERTIAL_OUT_FIELDS}
  grads = {name: grad for name, grad in grads.items() if grad is not None and grad.size}
  if not grads and not gravcomp:
    return
  shared = (bc.adj_xipos, bc.adj_xiquat, bc.adj_subtree_com, bc.adj_cdof)
  for array in shared:
    array.zero_()
  # Direct inertial parameter cotangents, written back before the IFT reuses these buffers.
  res_mass = bc.res_body_mass if m.body_mass.requires_grad else None
  res_inertia = bc.res_body_inertia if m.body_inertia.requires_grad else None
  for array in (res_mass, res_inertia):
    if array is not None:
      array.zero_()
  if "xipos" in grads:
    wp.copy(bc.adj_xipos, grads["xipos"])
  if "xiquat" in grads:
    wp.copy(bc.adj_xiquat, grads["xiquat"])
  if "subtree_com" in grads:
    wp.copy(bc.adj_subtree_com, grads["subtree_com"])
    wp.launch(
      _world_com_vjp,
      dim=(d_bwd.nworld, m.nbody),
      inputs=[m.body_rootid, m.body_subtreemass, d_bwd.subtree_com, grads["subtree_com"]],
      outputs=[bc.adj_subtree_com, res_mass],
    )
  if gravcomp:
    transmission_adjoint.joint_actuator_gravcomp_backward(m, d_bwd, qfrc_bar, bc)
  sensor_adjoint.inertial_backward(m, d_bwd, bc, res_mass)
  # Later reverses accumulate into these shared buffers.
  for array in shared:
    array.zero_()


def _awake_fields(m: Model, d_out: Data, bc: BackwardContext) -> dict:
  """Returns the wake bookkeeping the backward reads: all awake with sleep, else d_out's."""
  if not sleep_adjoint.sleep_active(m):
    return dict(tree_awake=d_out.tree_awake)
  return dict(
    tree_awake=bc.sleep_tree_awake,
    body_awake=bc.sleep_body_awake,
    body_awake_ind=bc.sleep_body_awake_ind,
    dof_awake_ind=bc.sleep_dof_awake_ind,
    ntree_awake=bc.sleep_ntree_awake,
    nbody_awake=bc.sleep_nbody_awake,
    nv_awake=bc.sleep_nv_awake,
  )


def step_backward_scratch(m: Model, d: Data, d_out: Data, bc: BackwardContext) -> Data:
  """Prepares backward inputs, replayed kinematics and velocity matrices."""
  # The forward leaves d_out's kinematics at the step input, and the step contract keeps them until
  # backward. Only a later fwd_kinematics may recompute them from d_out.qpos; recording one enables
  # d_out's kinematic output gradients, so replay them from d.qpos exactly when those are enabled.
  kinematics_grad = _has_kinematics_grad(d_out, _STEP_KINEMATICS_FIELDS)
  d_kin = bc.scratch if kinematics_grad else d_out
  # Borrow read-only state and forward caches; the private scratch allocates the fields the backward
  # computes (_SCRATCH_FIELDS) and leaves the others empty.
  d_bwd = dataclasses.replace(
    bc.scratch,
    nworld=d_out.nworld,
    naconmax=d_out.naconmax,
    njmax=d_out.njmax,
    ne=d_out.ne,
    nf=d_out.nf,
    nefc=d_out.nefc,
    nacon=d_out.nacon,
    # Replays read delayed controls at the step's time through its history buffer.
    time=d.time,
    history=d.history,
    qpos=d.qpos,
    qvel=d.qvel,
    plastic=d.plastic,
    eq_active=d.eq_active,
    ctrl=d.ctrl,
    mocap_pos=d.mocap_pos,
    mocap_quat=d.mocap_quat,
    act=d_out.act,
    act_dot=d_out.act_dot,
    qacc=d_out.qacc,
    **{name: getattr(d_kin, name) for name in _REPLAY_FIELDS},
    crb=d_out.crb,
    M=d_out.M,
    qLD=d_out.qLD,
    qLDiagInv=d_out.qLDiagInv,
    # The discrete integrator's effective metric, M + h B + h^2 K, and its stiffness shifts.
    qH=d_out.qH,
    qHLD=d_out.qHLD,
    qHDiagInv=d_out.qHDiagInv,
    efm_c=d_out.efm_c,
    efm_ca=d_out.efm_ca,
    efm_diag=d_out.efm_diag,
    efm_fluid=d_out.efm_fluid,
    efm_K_val=d_out.efm_K_val,
    efm_ts=d_out.efm_ts,
    efm_as=d_out.efm_as,
    **_awake_fields(m, d_out, bc),
    cvel=d_out.cvel,
    cdof_dot=d_out.cdof_dot,
    cfrc_ext=d_out.cfrc_ext,
    actuator_length=d_out.actuator_length,
    actuator_velocity=d_out.actuator_velocity,
    actuator_force=d_out.actuator_force,
    moment_rownnz=d_out.moment_rownnz,
    moment_rowadr=d_out.moment_rowadr,
    moment_colind=d_out.moment_colind,
    actuator_moment=d_out.actuator_moment,
    qfrc_actuator=d_out.qfrc_actuator,
    qfrc_smooth=d_out.qfrc_smooth,
    dof_frictionadr=d_out.dof_frictionadr,
    ncdof=d_out.ncdof,
    dof_cdof=d_out.dof_cdof,
    cdof_dof=d_out.cdof_dof,
    contact=dataclasses.replace(
      bc.scratch.contact,
      dist=d_out.contact.dist,
      pos=d_out.contact.pos,
      frame=d_out.contact.frame,
      includemargin=d_out.contact.includemargin,
      friction=d_out.contact.friction,
      solref=d_out.contact.solref,
      solreffriction=d_out.contact.solreffriction,
      solimp=d_out.contact.solimp,
      dim=d_out.contact.dim,
      geom=d_out.contact.geom,
      flex=d_out.contact.flex,
      elem=d_out.contact.elem,
      vert=d_out.contact.vert,
      efc_address=d_out.contact.efc_address,
      worldid=d_out.contact.worldid,
      type=d_out.contact.type,
      geomcollisionid=d_out.contact.geomcollisionid,
      adhesion=d_out.contact.adhesion,
      surfacevel=d_out.contact.surfacevel,
    ),
    efc=dataclasses.replace(
      bc.scratch.efc,
      type=d_out.efc.type,
      id=d_out.efc.id,
      J_rownnz=d_out.efc.J_rownnz,
      J_rowadr=d_out.efc.J_rowadr,
      J_colind=d_out.efc.J_colind,
      J=d_out.efc.J,
      pos=d_out.efc.pos,
      margin=d_out.efc.margin,
      D=d_out.efc.D,
      vel=d_out.efc.vel,
      aref=d_out.efc.aref,
      frictionloss=d_out.efc.frictionloss,
      jtdaj_adr=d_out.efc.jtdaj_adr,
      jtdaj_nrow=d_out.efc.jtdaj_nrow,
      jtdaj_nblock=d_out.efc.jtdaj_nblock,
    ),
  )
  if history_adjoint.actuator_history(m):
    # Actuators read their controls through the history buffer.
    history_adjoint.read_ctrl_delayed(m, d, bc)
  if m.is_sparse and m.opt.solver != SolverType.NEWTON:
    # The sparse Newton Hessian sums J^T D J over blocks of rows that only Newton forwards list.
    bc.jtdaj_nblock.zero_()
    wp.launch(
      _jtdaj_blocks,
      dim=(d_bwd.nworld, d_bwd.njmax),
      inputs=[d_out.nefc, d_out.efc.type, d_out.efc.id],
      outputs=[bc.jtdaj_adr, bc.jtdaj_nrow, bc.jtdaj_nblock],
    )
    d_bwd.efc = dataclasses.replace(d_bwd.efc, jtdaj_adr=bc.jtdaj_adr, jtdaj_nrow=bc.jtdaj_nrow, jtdaj_nblock=bc.jtdaj_nblock)
  if kinematics_grad:
    # A later fwd_kinematics call may recompute d_out using d_out.qpos.
    # Step backward needs kinematics and COM values computed from d.qpos.
    smooth.kinematics(m, d_bwd)
    smooth.com_pos(m, d_bwd)
    smooth.tendon(m, d_bwd)
    wp.launch(
      forward._tendon_velocity,
      dim=(d_bwd.nworld, m.ntendon),
      inputs=[m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind, d.qvel, d_bwd.ten_J],
      outputs=[d_bwd.ten_velocity],
    )
  if m.nflex:
    smooth.flex(m, d_bwd)
  if sleep_adjoint.sleep_active(m):
    # A tree put to sleep reruns the velocity stage on the advanced qvel; replay it at d.qvel.
    d_bwd = dataclasses.replace(
      d_bwd,
      qvel=d.qvel,
      cvel=bc.scratch.cvel,
      cdof_dot=bc.scratch.cdof_dot,
      actuator_velocity=bc.scratch.actuator_velocity,
      ten_velocity=bc.scratch.ten_velocity,
    )
    smooth.com_vel(m, d_bwd)
    d_bwd = dataclasses.replace(d_bwd, qacc=sleep_adjoint.presleep_qacc(m, d, d_out, d_bwd, bc))
    if m.nactuator and not (m.opt.disableflags & DisableBit.ACTUATION):
      wp.launch(
        forward._actuator_velocity,
        dim=(d_bwd.nworld, m.nactuator),
        inputs=[d.qvel, d_bwd.moment_rownnz, d_bwd.moment_rowadr, d_bwd.moment_colind, d_bwd.actuator_moment],
        outputs=[d_bwd.actuator_velocity],
      )
    if m.ntendon:
      wp.launch(
        forward._tendon_velocity,
        dim=(d_bwd.nworld, m.ntendon),
        inputs=[m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind, d.qvel, d_bwd.ten_J],
        outputs=[d_bwd.ten_velocity],
      )
  if m.opt.integrator == IntegratorType.IMPLICITFAST and forward_adjoint._implicit_solve(m):
    # Activation in d_out is advanced; the implicit force Jacobian uses the step input.
    ctrl = bc.ctrl_delayed if history_adjoint.actuator_history(m) else d.ctrl
    derivative.deriv_smooth_vel(
      m, dataclasses.replace(d_bwd, act=d.act), bc.qDeriv, bc.free_block, ctrl=ctrl, vel=bc.actuator_vel
    )
  elif m.opt.integrator == IntegratorType.IMPLICIT:
    forward.implicit_qlu(m, dataclasses.replace(d_bwd, act=d.act), bc.qLU, free_block=bc.free_block)
  return d_bwd


@event_scope
def _step_backward(m: Model, d: Data, d_out: Data, bc: BackwardContext | None = None):
  """Computes the step adjoint after support validation."""
  bc = bc or _create_backward_context(m, d)
  with model_cache.use(bc.model_metadata):
    _step_backward_impl(m, d, d_out, bc)


def _step_backward_impl(m: Model, d: Data, d_out: Data, bc: BackwardContext):
  """Computes the step adjoint with bc's model metadata answering cache misses."""
  if m.opt.integrator == IntegratorType.RK4:
    _rk4_step_backward(m, d, d_out, bc)
    return
  _reset_backward_context(bc)
  bc.sensor_force_cotangent = False
  bc.sensor_actuator_cotangent = False
  bc.noslip_sensor_force = False
  d_bwd = step_backward_scratch(m, d, d_out, bc)
  kinematics_grad = _has_kinematics_grad(d_out, _STEP_KINEMATICS_FIELDS)
  if kinematics_grad:
    forward_adjoint.kinematics_backward(m, d_out, d_bwd, bc, tendons=False)
  # Combine direct tendon outputs with residual cotangents before the single geometry reverse.
  # Residual writeback subtracts these buffers, so direct output seeds enter with a minus sign.
  for field, residual in ((d_out.ten_length, bc.res_ten_length), (d_out.ten_J, bc.res_ten_J)):
    if field.grad is not None:
      wp.launch(adjoint_util._sub_cols, dim=field.shape, inputs=[residual, field.grad], outputs=[residual])
  plastic = plastic_adjoint.plastic_active(m)
  sleep = sleep_adjoint.sleep_active(m)
  bc.step_output_override = plastic or sleep
  if bc.step_output_override:
    wp.copy(bc.step_qpos_bar, d_out.qpos.grad)
    wp.copy(bc.step_qvel_bar, d_out.qvel.grad)
  qacc_advance = forward_adjoint.advance_acceleration(m, d_out, d_bwd, bc)
  # The velocity the step advanced positions and plastic references with.
  qvel_new = d_out.qvel
  if sleep:
    sleep_adjoint.masks(m, d, d_out, bc)
    sleep_adjoint.split_outputs(m, d, bc, bc.step_qpos_bar, bc.step_qvel_bar)
    qvel_new = sleep_adjoint.presleep_qvel(m, d, d_out, qacc_advance, bc)
  if plastic:
    # After the split: a tree put to sleep updated its references with the qvel it then zeroed.
    # Trees asleep through the step keep their references.
    plastic_adjoint.update_backward(m, d, d_out, d_bwd, qvel_new, bc)
    if smooth_flex_adjoint.flex_plastic(m) and d_out.plastic.grad is not None and d.plastic.grad is not None:
      smooth_flex_adjoint.plastic_update_backward(
        m, d_bwd, qvel_new, d_out.plastic.grad, d.plastic.grad, bc.step_qvel_bar, bc.adj_qpos, bc
      )
  if m.nplastic and d_out.plastic.grad is not None and d.plastic.grad is not None:
    if not plastic:
      # Springs disabled: joint and tendon references stay put.
      wp.launch(plastic_adjoint._passthrough, dim=d.plastic.shape, inputs=[d_out.plastic.grad], outputs=[d.plastic.grad])
    if m.nflexrodedge:
      smooth_flex_adjoint.rod_state_backward(m, d_bwd, d_out.plastic.grad, bc)
  _, _, adj_qacc = forward_adjoint.advance_backward(m, d_out, d_bwd, qvel_new, bc)
  if sleep:
    sleep_adjoint.mask_qacc(m, d_out, bc, adj_qacc, d_out.qacc.grad is not None)
  if _has_sensor_grad(m, d_out):
    # A cotangent seeded on sensordata enables its gradient after the step was recorded. The flags
    # come from bc: host caches keyed by m's arrays miss on the fresh views an FFI call passes.
    reasons = bc.sensor_ctx.flags.reasons
    if reasons:
      raise NotImplementedError("adjoint.step_backward does not support " + "; ".join(reasons))
    sensor_adjoint.sensor_backward(m, d, d_out, d_bwd, adj_qacc, bc)
    if sleep:
      # Sleeping trees' qacc is zero.
      sleep_adjoint.mask_qacc(m, d_out, bc, adj_qacc, False)
  _inertial_backward(m, d_out, d_bwd, bc)
  if _noslip_reverse(m, d):
    noslip_adjoint.backward(m, d, d_out, d_bwd, adj_qacc, bc, forward_backward_ift)
  else:
    forward_backward_ift(m, d, d_bwd, adj_qacc, bc)
  history_adjoint.history_backward(m, d, d_out, bc)
  _write_input_adjoints(d, bc)
  _write_user_adjoints(d, d_out, bc)
  if kinematics_grad:
    _clear_adjoints(d_out, _STEP_KINEMATICS_FIELDS)
  # These values overwrite their output buffers. Shared user inputs keep their accumulated
  # cotangents; distinct copies must be consumed before an earlier call receives them.
  for name in _STEP_OUT_FIELDS + _STEP_USER_FIELDS + _STEP_OPTIONAL_USER_FIELDS + _SENSOR_OUT_FIELDS + _ACTUATOR_OUT_FIELDS:
    output = getattr(d_out, name)
    source = getattr(d, name)
    if output.grad is not None and (source.grad is None or output.grad.ptr != source.grad.ptr):
      output.grad.zero_()


def _rk4_step_backward(m: Model, d: Data, d_out: Data, bc: BackwardContext):
  """Reverses the RK4 stages with Euler step adjoints, then consumes d_out's cotangents."""
  kinematics_grad = _has_kinematics_grad(d_out, _STEP_KINEMATICS_FIELDS)
  sensor_grad = _has_sensor_grad(m, d_out)
  if sensor_grad:
    reasons = bc.sensor_ctx.flags.reasons
    if reasons:
      raise NotImplementedError("adjoint.step_backward does not support " + "; ".join(reasons))
  rk4_adjoint.step_backward(m, d, d_out, bc, _step_backward, kinematics_grad, sensor_grad)
  # Gradients through copied user inputs; the stages accumulated their own uses into d.
  for name in _STEP_USER_FIELDS + _STEP_OPTIONAL_USER_FIELDS:
    src, dst = getattr(d, name), getattr(d_out, name)
    if src.grad is not None and dst.grad is not None and src.grad.ptr != dst.grad.ptr:
      wp.launch(_accum_user_adjoint, dim=src.shape, inputs=[dst.grad], outputs=[src.grad])
  if kinematics_grad:
    _clear_adjoints(d_out, _STEP_KINEMATICS_FIELDS)
  for name in _STEP_OUT_FIELDS + _STEP_USER_FIELDS + _STEP_OPTIONAL_USER_FIELDS + _SENSOR_OUT_FIELDS + _ACTUATOR_OUT_FIELDS:
    output = getattr(d_out, name)
    source = getattr(d, name)
    if output.grad is not None and (source.grad is None or output.grad.ptr != source.grad.ptr):
      output.grad.zero_()


def fwd_kinematics_backward_scratch(d: Data, bc: BackwardContext) -> Data:
  """Borrows FK inputs while retaining private storage for recomputed poses."""
  return dataclasses.replace(
    bc.scratch, nworld=d.nworld, qpos=d.qpos, mocap_pos=d.mocap_pos, mocap_quat=d.mocap_quat, tree_awake=d.tree_awake
  )


@event_scope
def fwd_kinematics_backward(m: Model, d: Data, bc: BackwardContext | None = None):
  """Maps body, site and tendon cotangents to qpos and mocap inputs."""
  kinematics_grad = _has_kinematics_grad(d)
  if not kinematics_grad:
    return
  bc = bc or _create_backward_context(m, d)
  with model_cache.use(bc.model_metadata):
    _fwd_kinematics_backward_impl(m, d, bc)


def _fwd_kinematics_backward_impl(m: Model, d: Data, bc: BackwardContext):
  """Maps kinematic output cotangents to qpos and mocap inputs with bc's model metadata."""
  d_bwd = fwd_kinematics_backward_scratch(d, bc)
  if m.ntendon or m.nflex:
    smooth.kinematics(m, d_bwd)
    smooth.com_pos(m, d_bwd)
  else:
    smooth.kinematics1(m, d_bwd)
  if m.nflex:
    smooth.flex(m, d_bwd)
  forward_adjoint.kinematics_backward(m, d, d_bwd, bc)
  _write_kinematics_adjoints(d, bc)


def _register_adjoints() -> None:
  """Installs numerical gradient rules and analytic step/kinematics adjoints."""
  # TODO(etaoxing): Remove the numerical workarounds once the upstream Warp fixes land.
  wp.sqrt = adjoint_util.safe_sqrt
  wp.func_grad(math.quat_integrate)(adjoint_util._adj_quat_integrate)
  wp.func_grad(math.quat_to_vel)(adjoint_util._adj_quat_to_vel)
  diff.register_adjoint(
    "step",
    _step_backward,
    in_fields=_STEP_IN_FIELDS + _STEP_USER_FIELDS,
    out_fields=_STEP_OUT_FIELDS + _STEP_USER_FIELDS,
    model_fields=_STEP_MODEL_FIELDS,
    supported=step_supported,
    optional_in_fields=_STEP_OPTIONAL_USER_FIELDS,
    optional_out_fields=_STEP_OPTIONAL_USER_FIELDS + _KINEMATICS_OUT_FIELDS + _STEP_OPTIONAL_OUT_FIELDS,
    default_optional=_default_sensor_fields,
  )
  diff.register_adjoint(
    "fwd_kinematics",
    fwd_kinematics_backward,
    in_fields=_KINEMATICS_IN_FIELDS,
    out_fields=_KINEMATICS_OUT_FIELDS,
    optional_out_fields=_FRAME_OUT_FIELDS,
    # These fields affect inertial caches, but not the differentiated body and frame poses.
    model_fields=("body_mass", "body_inertia", "body_ipos", "body_iquat"),
    supported=_context_supported,
  )
