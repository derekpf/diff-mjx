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
"""Flex force and equality VJPs for the supported continuous integrators.

The local contractions differentiate the forces evaluated by the forward, including its
finite-step elastic damper, and propagate vertex motions through their body attachments.
The surrounding rigid-body, mass and constraint solves use the ordinary step adjoint.
Internal cell rotations use Warp's xyzw convention, matching the forward corotational helpers.
"""

import dataclasses
import weakref

import numpy as np
import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import adjoint_util
from mujoco.mjx.third_party.mujoco_warp._src import constraint
from mujoco.mjx.third_party.mujoco_warp._src import constraint_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import diff
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import model_cache
from mujoco.mjx.third_party.mujoco_warp._src import passive
from mujoco.mjx.third_party.mujoco_warp._src import smooth_kinematics_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import support
from mujoco.mjx.third_party.mujoco_warp._src.types import FLEX_STIFFNESS_3D
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import ROD_HINGE_SIZE
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import ConstraintType
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import IntegratorType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import mat43
from mujoco.mjx.third_party.mujoco_warp._src.types import mat63
from mujoco.mjx.third_party.mujoco_warp._src.types import mat66
from mujoco.mjx.third_party.mujoco_warp._src.types import vec5
from mujoco.mjx.third_party.mujoco_warp._src.types import vec6
from mujoco.mjx.third_party.mujoco_warp._src.types import vec12
from mujoco.mjx.third_party.mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": True})
_vec8i = wp.types.vector(length=8, dtype=int)

# flex_bending's rod hinge records also hold indices (their count, vertices and twist joint), which
# are structural, not parameters: like contact features, they are piecewise constant, so their
# cotangents are zero.
PARAMETER_FIELDS = (
  "flex_stiffness",
  "flex_bending",
  "flex_damping",
  "flex_edgestiffness",
  "flex_edgedamping",
  "flexedge_length0",
)


_FLEX_PLASTIC: dict = {}


def flex_plastic(m: Model) -> bool:
  """Whether any flex has plastic strains or bends; call before CUDA capture to cache it."""
  return model_cache.cached(
    _FLEX_PLASTIC, (m.flex_plasticmode,), lambda: bool(m.nflex and np.any(m.flex_plasticmode.numpy() != 0))
  )


# Per-context scratch of the rod reverses, by the identity of the context, released with it.
_SCRATCH: dict[int, tuple[weakref.ReferenceType[BackwardContext], dict]] = {}


def _scratch(bc: BackwardContext, key: str, shape, dtype, value=0) -> wp.array:
  """A scratch array of bc's, kept across steps and refilled with value on every request."""
  ident = id(bc)
  entry = _SCRATCH.get(ident)
  if entry is None or entry[0]() is not bc:
    entry = (weakref.ref(bc, lambda _: _SCRATCH.pop(ident, None)), {})
    _SCRATCH[ident] = entry
  shape = tuple(shape)
  array = entry[1].get(key)
  if array is None or array.shape != shape or array.dtype != dtype:
    array = entry[1][key] = wp.empty(shape, dtype=dtype)
  array.fill_(value)
  return array


def model_reasons(m: Model) -> tuple[str, ...]:
  """Checks the fixed flex structure before recording a step."""
  reasons = []
  dim = m.flex_dim.numpy()
  rods = (dim == 1) & (m.flex_bendingadr.numpy() >= 0)
  if np.any(rods):
    bending, adr = m.flex_bending.numpy(), m.flex_bendingadr.numpy()
    chains = m.flex_rod_is_chain.numpy()
    for f in np.flatnonzero(rods & chains):
      records = bending[adr[f] + 1 : adr[f] + 1 + ROD_HINGE_SIZE * int(bending[adr[f]])].reshape(-1, ROD_HINGE_SIZE)
      if np.any(records[:, 3] >= 0):
        # passive.rod_stencil's four-vertex records in a twisting chain, whose streaming passes
        # (passive._eval_rod_chains, _rod_contract) read every record as a single hinge.
        reasons.append("twisting rods (1D flexes with bending) with hinge pair records")
        break
  if np.any((dim == 2) & (m.flex_interp.numpy() == 0) & (m.flex_bendingadr.numpy() >= 0)):
    # The edge-bending reverse reads the 17-float stencils that MuJoCo 4.1.1's CR1 shell bending
    # replaced (passive._flex_bending).
    reasons.append("2D flex bending")
  if m.has_flex_snh:
    # Its damping and metric are its SVD-based projected Hessian, which has no reverse.
    reasons.append("stable Neo-Hookean elasticity")
  return tuple(reasons)


@wp.kernel(enable_backward=False)
def _gather_vertex_motion(
  # Model:
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_simple: wp.array[int],
  dof_parentid: wp.array[int],
  flex_vertbodyid: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  flexvert_xpos_in: wp.array2d[wp.vec3],
  # In:
  lam: wp.array2d[float],
  # Out:
  velocity_out: wp.array2d[wp.vec3],
  acceleration_out: wp.array2d[wp.vec3],
  adjoint_out: wp.array2d[wp.vec3],
):
  world, vertex = wp.tid()
  velocity, acceleration, adjoint = wp.vec3(), wp.vec3(), wp.vec3()
  body = flex_vertbodyid[vertex]
  if body > 0:
    body = body_weldid[body]
    start = body_dofadr[body]
    simple = body_simple[body] == 2
    dof = start + body_dofnum[body] - 1 if body_dofnum[body] else -1
    offset = flexvert_xpos_in[world, vertex] - subtree_com_in[world, body_rootid[body]]
    while dof >= 0:
      column = cdof_in[world, dof]
      axis = wp.spatial_bottom(column)
      if not simple:
        axis += wp.cross(wp.spatial_top(column), offset)
      velocity += axis * qvel_in[world, dof]
      acceleration += axis * qacc_in[world, dof]
      adjoint += axis * lam[world, dof]
      dof = (dof - 1 if dof > start else -1) if simple else dof_parentid[dof]
  velocity_out[world, vertex] = velocity
  acceleration_out[world, vertex] = acceleration
  adjoint_out[world, vertex] = adjoint


@wp.kernel(enable_backward=False)
def _scatter_vertex_gradients(
  # Model:
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_simple: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  dof_parentid: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_vert: wp.array[wp.vec3],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  xquat_in: wp.array2d[wp.quat],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  flexvert_xpos_in: wp.array2d[wp.vec3],
  # In:
  lam: wp.array2d[float],
  position_bar: wp.array2d[wp.vec3],
  velocity_bar: wp.array2d[wp.vec3],
  acceleration_bar: wp.array2d[wp.vec3],
  adjoint_bar: wp.array2d[wp.vec3],
  # Out:
  qvel_bar_out: wp.array2d[float],
  xpos_bar_out: wp.array2d[wp.vec3],
  xquat_bar_out: wp.array2d[wp.quat],
  cdof_bar_out: wp.array2d[wp.spatial_vector],
  com_bar_out: wp.array2d[wp.vec3],
):
  world, vertex = wp.tid()
  body = flex_vertbodyid[vertex]
  # Body 0 is the fixed world: its pose has no state or mocap input to differentiate.
  if body <= 0:
    return
  position = position_bar[world, vertex]
  if velocity_bar:
    velocity, acceleration, adjoint = velocity_bar[world, vertex], acceleration_bar[world, vertex], adjoint_bar[world, vertex]
    weld, root = body_weldid[body], body_rootid[body]
    start = body_dofadr[weld]
    simple = body_simple[weld] == 2
    dof = start + body_dofnum[weld] - 1 if body_dofnum[weld] else -1
    offset = flexvert_xpos_in[world, vertex] - subtree_com_in[world, root]
    while dof >= 0:
      column = cdof_in[world, dof]
      angular, axis = wp.spatial_top(column), wp.spatial_bottom(column)
      value = qvel_in[world, dof] * velocity + qacc_in[world, dof] * acceleration + lam[world, dof] * adjoint
      angular_bar = wp.vec3()
      if not simple:
        axis += wp.cross(angular, offset)
        angular_bar = wp.cross(offset, value)
        position += wp.cross(value, angular)
        wp.atomic_add(com_bar_out, world, root, wp.cross(angular, value))  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(qvel_bar_out, world, dof, wp.dot(axis, velocity))  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(cdof_bar_out, world, dof, wp.spatial_vector(angular_bar, value))  # kernel_analyzer: ignore[atomic]
      dof = (dof - 1 if dof > start else -1) if simple else dof_parentid[dof]
  # Express the point cotangent at the inertial frame consumed by the kinematics VJP.
  # Form the offset in local coordinates to avoid subtracting large world positions.
  offset = math.rot_vec_quat(flex_vert[vertex] - body_ipos[world % body_ipos.shape[0], body], xquat_in[world, body])
  torque = wp.cross(offset, position)
  quat_bar = smooth_kinematics_adjoint._mocap_quat_vjp(xiquat_in[world, body], torque)
  wp.atomic_add(xpos_bar_out, world, body, position)  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(xquat_bar_out, world, body, quat_bar)  # kernel_analyzer: ignore[atomic]


def _kinematic_grads(d: Data):
  """Body-pose, motion-axis and COM cotangents shared by vertices and interpolation nodes."""
  return [wp.zeros_like(field) for field in (d.xipos, d.xiquat, d.cdof, d.subtree_com)]


@wp.kernel(enable_backward=False)
def _xquat_vjp(
  # Data in:
  xquat_in: wp.array2d[wp.quat],
  xiquat_in: wp.array2d[wp.quat],
  # In:
  xquat_bar: wp.array2d[wp.quat],
  # Out:
  xiquat_bar_out: wp.array2d[wp.quat],
):
  """Moves a body frame's quaternion cotangent to its inertial frame's, which turns with it."""
  world, body = wp.tid()
  if body == 0:
    return
  # The world torque of a rotation dq = 0.5 [0, dw] q of the unit quaternion q.
  turn = math.mul_quat(xquat_bar[world, body], math.quat_inv(xquat_in[world, body]))
  torque = 0.5 * wp.vec3(turn[1], turn[2], turn[3])
  xiquat_bar_out[world, body] += smooth_kinematics_adjoint._mocap_quat_vjp(xiquat_in[world, body], torque)


@wp.kernel(enable_backward=False)
def _body_angular_motion(
  # Model:
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  dof_parentid: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  # Out:
  velocity_out: wp.array2d[wp.vec3],
  adjoint_out: wp.array2d[wp.vec3],
):
  """A body's angular velocity and its angular motion under the solver adjoint lam."""
  world, body = wp.tid()
  weld = body_weldid[body]
  dof = body_dofadr[weld] + body_dofnum[weld] - 1 if body_dofnum[weld] else -1
  velocity, adjoint = wp.vec3(), wp.vec3()
  while dof >= 0:
    angular = wp.spatial_top(cdof_in[world, dof])
    velocity += qvel_in[world, dof] * angular
    adjoint += lam[world, dof] * angular
    dof = dof_parentid[dof]
  velocity_out[world, body] = velocity
  adjoint_out[world, body] = adjoint


@wp.kernel(enable_backward=False)
def _body_angular_motion_vjp(
  # Model:
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  dof_parentid: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  velocity_bar: wp.array2d[wp.vec3],
  adjoint_bar: wp.array2d[wp.vec3],
  # Out:
  qvel_bar_out: wp.array2d[float],
  cdof_bar_out: wp.array2d[wp.spatial_vector],
):
  """Reverses _body_angular_motion into qvel and the motion axes."""
  world, body = wp.tid()
  velocity, adjoint = velocity_bar[world, body], adjoint_bar[world, body]
  if wp.dot(velocity, velocity) == 0.0 and wp.dot(adjoint, adjoint) == 0.0:
    return
  weld = body_weldid[body]
  dof = body_dofadr[weld] + body_dofnum[weld] - 1 if body_dofnum[weld] else -1
  while dof >= 0:
    angular = wp.spatial_top(cdof_in[world, dof])
    wp.atomic_add(qvel_bar_out, world, dof, wp.dot(angular, velocity))  # kernel_analyzer: ignore[atomic]
    angular_bar = qvel_in[world, dof] * velocity + lam[world, dof] * adjoint
    wp.atomic_add(cdof_bar_out, world, dof, wp.spatial_vector(angular_bar, wp.vec3()))  # kernel_analyzer: ignore[atomic]
    dof = dof_parentid[dof]


def _scatter_points(
  m: Model,
  d: Data,
  position_bar,
  kinematic_grads,
  velocity_bar=None,
  qvel_bar=None,
  *,
  lam=None,
  acceleration_bar=None,
  adjoint_bar=None,
  nodes=False,
):
  """Accumulates one set of point cotangents before projecting the combined body gradients."""
  wp.launch(
    _scatter_vertex_gradients,
    dim=(d.nworld, m.nflexnode if nodes else m.nflexvert),
    inputs=[
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_simple,
      m.body_ipos,
      m.dof_parentid,
      m.flex_nodebodyid if nodes else m.flex_vertbodyid,
      m.flex_node if nodes else m.flex_vert,
      d.qvel,
      d.qacc,
      d.xquat,
      d.xiquat,
      d.subtree_com,
      d.cdof,
      d.flexnode_xpos if nodes else d.flexvert_xpos,
      lam,
      position_bar,
      velocity_bar,
      acceleration_bar,
      adjoint_bar,
    ],
    outputs=[qvel_bar, *kinematic_grads],
  )


def _project_kinematics(m: Model, d: Data, kinematic_grads, qpos_bar, bc=None, mocap_scale=1.0):
  pose, rotation, cdof, com = kinematic_grads
  ceff, dof = wp.empty_like(com), wp.empty_like(d.qvel)
  smooth_kinematics_adjoint.kinematics_qpos_vjp(m, d, d.qpos, pose, rotation, cdof, com, ceff, dof, qpos_bar)
  if bc is not None:
    wp.launch(
      smooth_kinematics_adjoint._kinematics_mocap_vjp,
      dim=(d.nworld, m.nmocap),
      inputs=[
        m.nv,
        m.ngeom,
        m.body_rootid,
        m.dof_bodyid,
        m.geom_bodyid,
        m.body_subtreenum,
        m.mocap_bodyid,
        d.mocap_pos,
        d.mocap_quat,
        d.xipos,
        d.xiquat,
        d.geom_xpos,
        d.geom_xquat,
        d.subtree_com,
        d.cdof,
        pose,
        rotation,
        None,
        None,
        com,
        cdof,
        mocap_scale,
      ],
      outputs=[bc.adj_mocap_pos, bc.adj_mocap_quat],
    )


def scatter_vertex_gradients(
  m: Model, d: Data, position_bar, qpos_bar, *, bc=None, mocap_scale=1.0, nodes=False, xquat_bar=None
):
  """Propagates Cartesian flex losses through interpolation and body attachments.

  xquat_bar adds cotangents of the body frames' quaternions.
  """
  gradients = _kinematic_grads(d)
  if m.nflexnode and not nodes:
    node_bar = wp.zeros_like(d.flexnode_xpos)
    _interpolate_vertex_gradients(m, d, position_bar, node_bar)
    _scatter_points(m, d, node_bar, gradients, nodes=True)
  _scatter_points(m, d, position_bar, gradients, nodes=nodes)
  if xquat_bar is not None:
    wp.launch(_xquat_vjp, dim=(d.nworld, m.nbody), inputs=[d.xquat, d.xiquat, xquat_bar], outputs=[gradients[1]])
  _project_kinematics(m, d, gradients, qpos_bar, bc, mocap_scale)


def _gather_motion(m: Model, d: Data, lam, *, nodes=False):
  """Gather velocity, acceleration and solver-adjoint motion through the same point Jacobian."""
  positions = d.flexnode_xpos if nodes else d.flexvert_xpos
  velocity, acceleration, adjoint = [wp.empty_like(positions) for _ in range(3)]
  wp.launch(
    _gather_vertex_motion,
    dim=positions.shape,
    inputs=[
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_simple,
      m.dof_parentid,
      m.flex_nodebodyid if nodes else m.flex_vertbodyid,
      d.qvel,
      d.qacc,
      d.subtree_com,
      d.cdof,
      positions,
      lam,
    ],
    outputs=[velocity, acceleration, adjoint],
  )
  return velocity, acceleration, adjoint


@wp.kernel
def _stretch_contract(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  flex_dim: wp.array[int],
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_elemadr: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_elemedgeadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_plasticmode: wp.array[int],
  flex_elem: wp.array[int],
  flex_elemedge: wp.array[int],
  flexedge_length0: wp.array[float],
  flex_stiffness: wp.array[float],
  flex_damping: wp.array[float],
  flexedge_J_rownnz: wp.array[int],
  flex_elemflexid: wp.array[int],
  # Data in:
  plastic_in: wp.array2d[float],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  xlam: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array2d[float],
):
  w, elemid = wp.tid()
  f = flex_elemflexid[elemid]
  if flex_interp[f] != 0:
    return
  base = flex_stiffnessadr[f]
  if base < 0 or flex_stiffness[base] == 0.0:
    return
  dim = flex_dim[f]
  nedge = 3 if dim == 2 else 6
  local = elemid - flex_elemadr[f]
  adr = base + local * (21 if dim == 2 else wp.static(FLEX_STIFFNESS_3D))
  eadr = flex_elemdataadr[f] + local * (dim + 1)
  vadr = flex_vertadr[f]
  pos, vel, lam = mat43(), mat43(), mat43()
  for i in range(4):
    if i < dim + 1:
      vert = vadr + flex_elem[eadr + i]
      pos[i] = vert_pos[w, vert]
      vel[i] = xvel[w, vert]
      lam[i] = xlam[w, vert]
  # Plastic strains, as passive.stretch_elongation subtracts them.
  padr = int(-1)
  if flex_plasticadr[f] >= 0 and (flex_plasticmode[f] & 2) != 0:
    padr = flex_plasticadr[f] + local * nedge
  edges = passive.stretch_edge_endpoints(dim)
  elongation = vec6()
  contraction = vec6()
  dt = opt_timestep[w % opt_timestep.shape[0]]
  damping = flex_damping[f]
  spring = not (opt_disableflags & DisableBit.SPRING)
  damper = not (opt_disableflags & DisableBit.DAMPER) and dt > 0.0 and damping / dt > 0.0
  for e in range(6):
    if e < nedge:
      i, j = edges[e, 0], edges[e, 1]
      g = pos[i] - pos[j]
      axis, length = math.normalize_with_norm(g)
      edgeid = flex_edgeadr[f] + flex_elemedge[flex_elemedgeadr[f] + local * nedge + e]
      reference = flexedge_length0[edgeid]
      value = float(0.0)
      if spring:
        value = passive.stretch_elongation_scalar(length, reference)
        if padr >= 0:
          value -= plastic_in[w, padr + e]
      if damper and flexedge_J_rownnz[edgeid] > 0:
        delta = dt * wp.dot(axis, vel[i] - vel[j])
        value += delta * (2.0 * length - delta) * (damping / dt)
      elongation[e] = value
      contraction[e] = wp.dot(g, lam[i] - lam[j])
  # Contract the packed symmetric stiffness directly, without a dense 6x6 temporary.
  # Fixed-size loops preserve local vector values in Warp's reverse replay.
  value = float(0.0)
  for i in range(6):
    for j in range(6):
      if i < nedge and j >= i and j < nedge:
        index = i * nedge - i * (i - 1) // 2 + j - i
        product = contraction[i] * elongation[j]
        if i != j:
          product += contraction[j] * elongation[i]
        value += flex_stiffness[adr + index] * product
  # -lambda.T force: the residual's local spring/damper contribution.
  phi_out[w, elemid] = value


@wp.func
def _stretch_hessian_block(
  metric: mat66, tension: vec6, edgevec: mat63, nedge: int, edges: wp.types.matrix((6, 2), int), i: int, j: int
):
  """passive.stretch_stiffness_block's (i, j) block, assembled without in-place element updates.

  Warp doubles the adjoint of in-place element updates; fixed-size loops keep the sums correct.
  """
  block = wp.mat33(0.0)
  geo = float(0.0)
  for a in range(6):
    sa = wp.where(i == edges[a, 0], 1.0, wp.where(i == edges[a, 1], -1.0, 0.0))
    sj = wp.where(j == edges[a, 0], 1.0, wp.where(j == edges[a, 1], -1.0, 0.0))
    if a < nedge and sa != 0.0:
      # Gauss-Newton: 2 sum_b metric[a, b] sa sb e_a e_b'.
      row = wp.vec3(0.0)
      for b in range(6):
        sb = wp.where(j == edges[b, 0], 1.0, wp.where(j == edges[b, 1], -1.0, 0.0))
        if b < nedge and sb != 0.0:
          row = row + (2.0 * metric[a, b] * sa * sb) * edgevec[b]
      block = block + wp.outer(edgevec[a], row)
      if sj != 0.0:
        geo = geo + tension[a] * sa * sj
  return block + geo * wp.identity(n=3, dtype=float)


@wp.func
def _sym_upper(block: wp.mat33) -> wp.mat33:
  """The symmetric matrix of block's upper triangle, as passive._flex_hessian_diag stores it."""
  return wp.mat33(
    block[0, 0], block[0, 1], block[0, 2], block[0, 1], block[1, 1], block[1, 2], block[0, 2], block[1, 2], block[2, 2]
  )


@wp.func
def _stretch_metric(flex_stiffness: wp.array[float], adr: int, nedge: int) -> mat66:
  """passive.stretch_metric, the packed symmetric stiffness unpacked with fixed-size loops.

  passive.stretch_metric's packed index is carried through dynamic loops, which wp.grad
  mis-differentiates.
  """
  metric = mat66()
  for i in range(6):
    for j in range(6):
      if i < nedge and j < nedge:
        lo, hi = wp.min(i, j), wp.max(i, j)
        metric[i, j] = flex_stiffness[adr + lo * nedge - lo * (lo - 1) // 2 + hi - lo]
  return metric


@wp.kernel
def _discrete_stretch_contract(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  flex_dim: wp.array[int],
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_elemadr: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_elemedgeadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_plasticmode: wp.array[int],
  flex_edge: wp.array[wp.vec2i],
  flex_elem: wp.array[int],
  flex_elemedge: wp.array[int],
  flexedge_length0: wp.array[float],
  flex_stiffness: wp.array[float],
  flex_damping: wp.array[float],
  flex_rigid: wp.array[bool],
  flex_elemflexid: wp.array[int],
  # Data in:
  plastic_in: wp.array2d[float],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  xlam: wp.array2d[wp.vec3],
  xacc: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array2d[float],
):
  """The discrete metric's stretch term lam' K ((h^2 + h b) qacc + h qvel) of an element.

  derivative._eff_flex_stretch_stiff_edge and _vert add (h^2 + h b) K to the metric and
  derivative.eff_shift -h K qvel to the forces, for the stretch Hessian K that
  passive._flex_hessian_elem assembles per edge (the vertex blocks from the edges' upper
  triangles, passive._flex_hessian_diag). Its edge lengths and tensions are recomputed from the
  vertex positions, so that wp.grad differentiates them.
  """
  w, elemid = wp.tid()
  f = flex_elemflexid[elemid]
  if flex_interp[f] != 0 or flex_rigid[f] or flex_dim[f] < 2:
    return
  base = flex_stiffnessadr[f]
  if base < 0 or flex_stiffness[base] == 0.0:
    return
  dim = flex_dim[f]
  nedge = 3 if dim == 2 else 6
  local = elemid - flex_elemadr[f]
  adr = base + local * (21 if dim == 2 else wp.static(FLEX_STIFFNESS_3D))
  if dim == 3 and flex_stiffness[adr + 21] != 0.0:
    return  # stable Neo-Hookean, refused
  h = opt_timestep[w % opt_timestep.shape[0]]
  spring = not (opt_disableflags & DisableBit.SPRING)
  damper = not (opt_disableflags & DisableBit.DAMPER)
  scale_acc = wp.where(spring, h * h, 0.0) + wp.where(damper, h * wp.max(0.0, flex_damping[f]), 0.0)
  scale_vel = wp.where(spring, h, 0.0)
  if scale_acc == 0.0 and scale_vel == 0.0:
    return
  eadr = flex_elemdataadr[f] + local * (dim + 1)
  vadr = flex_vertadr[f]
  pos, lam, rate = mat43(), mat43(), mat43()
  verts = wp.vec4i(-1)
  for i in range(4):
    if i < dim + 1:
      verts[i] = flex_elem[eadr + i]
      vert = vadr + verts[i]
      pos[i] = vert_pos[w, vert]
      lam[i] = xlam[w, vert]
      rate[i] = scale_acc * xacc[w, vert] + scale_vel * xvel[w, vert]
  padr = int(-1)
  if flex_plasticadr[f] >= 0 and (flex_plasticmode[f] & 2) != 0:
    padr = flex_plasticadr[f] + local * nedge
  edges = passive.stretch_edge_endpoints(dim)
  metric = _stretch_metric(flex_stiffness, adr, nedge)
  edgevec = mat63()
  elongation = vec6()
  for e in range(6):
    if e < nedge:
      g = pos[edges[e, 0]] - pos[edges[e, 1]]
      edgevec[e] = g
      reference = flexedge_length0[flex_edgeadr[f] + flex_elemedge[flex_elemedgeadr[f] + local * nedge + e]]
      value = wp.dot(g, g) - reference * reference
      if padr >= 0:
        value -= plastic_in[w, padr + e]
      elongation[e] = value
  tension = vec6()
  for a in range(6):
    total = float(0.0)
    for b in range(6):
      if a < nedge and b < nedge:
        total = total + metric[a, b] * elongation[b]
    tension[a] = wp.max(total, 0.0)
  value = float(0.0)
  for e in range(6):
    if e < nedge:
      i, j = edges[e, 0], edges[e, 1]
      # Oriented as the edge's stored endpoints.
      if flex_edge[flex_edgeadr[f] + flex_elemedge[flex_elemedgeadr[f] + local * nedge + e]][0] != verts[i]:
        swap = i
        i = j
        j = swap
      block = _stretch_hessian_block(metric, tension, edgevec, nedge, edges, i, j)
      value += wp.dot(lam[i], block * rate[j]) + wp.dot(lam[j], wp.transpose(block) * rate[i])
      value -= wp.dot(lam[i], _sym_upper(block) * rate[i]) + wp.dot(lam[j], _sym_upper(wp.transpose(block)) * rate[j])
  phi_out[w, elemid] = value


@wp.kernel
def _bend_contract(
  # Model:
  opt_disableflags: int,
  flex_dim: wp.array[int],
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_elemnum: wp.array[int],
  flex_bendingadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_plasticmode: wp.array[int],
  flex_edge: wp.array[wp.vec2i],
  flex_edgeflap: wp.array[wp.vec2i],
  flex_bending: wp.array[float],
  flex_damping: wp.array[float],
  flex_edgeflexid: wp.array[int],
  # Data in:
  plastic_in: wp.array2d[float],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  xlam: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array2d[float],
):
  w, edgeid = wp.tid()
  f = flex_edgeflexid[edgeid]
  if flex_interp[f] != 0:
    return
  base = flex_bendingadr[f]
  flap = flex_edgeflap[edgeid]
  if flex_dim[f] != 2 or base < 0 or flap[1] < 0:
    return
  edge = flex_edge[edgeid]
  vertices = wp.vec4i(edge[0], edge[1], flap[0], flap[1])
  pos, vel, lam = mat43(), mat43(), mat43()
  for i in range(4):
    vertex = flex_vertadr[f] + vertices[i]
    pos[i] = vert_pos[w, vertex]
    vel[i] = xvel[w, vertex]
    lam[i] = xlam[w, vertex]
  adr = base + 17 * (edgeid - flex_edgeadr[f])
  damping = flex_damping[f]
  value = float(0.0)
  spring = not (opt_disableflags & DisableBit.SPRING)
  damper = not (opt_disableflags & DisableBit.DAMPER) and damping > 0.0
  if spring:
    # A plastic bend shifts the curvature coefficient, as in passive._flex_bending.
    c16 = flex_bending[adr + 16]
    mode = flex_plasticmode[f]
    if flex_plasticadr[f] >= 0 and (mode & 1) != 0:
      stretch = wp.where((mode & 2) != 0, 3 * flex_elemnum[f], 0)
      c16 += plastic_in[w, flex_plasticadr[f] + stretch + edgeid - flex_edgeadr[f]]
    a, b, c = pos[1] - pos[0], pos[2] - pos[0], pos[3] - pos[0]
    value = c16 * (
      wp.dot(lam[1] - lam[0], wp.cross(b, c))
      + wp.dot(lam[2] - lam[0], wp.cross(c, a))
      + wp.dot(lam[3] - lam[0], wp.cross(a, b))
    )
  for i in range(4):
    for j in range(4):
      coeff = flex_bending[adr + 4 * i + j]
      if spring:
        value += coeff * wp.dot(lam[i], pos[j])
      if damper:
        value += damping * coeff * wp.dot(lam[i], vel[j])
  phi_out[w, edgeid] = value


@wp.kernel
def _discrete_bend_contract(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  flex_dim: wp.array[int],
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_bendingadr: wp.array[int],
  flex_edge: wp.array[wp.vec2i],
  flex_edgeflap: wp.array[wp.vec2i],
  flex_bending: wp.array[float],
  flex_damping: wp.array[float],
  flex_rigid: wp.array[bool],
  flex_edgeflexid: wp.array[int],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  xlam: wp.array2d[wp.vec3],
  xacc: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array2d[float],
):
  """The discrete metric's bending term lam' Q ((h^2 + h b) qacc + h qvel) of an edge stencil.

  derivative._eff_flex_bend_stiff (or the simple flexes' constant efm0 matrix) adds the convex
  stencils' constant bending matrix Q, times the identity, to the metric, and derivative.eff_shift
  -h Q qvel to the forces; Q enters only through the vertices' Jacobians.
  """
  w, edgeid = wp.tid()
  f = flex_edgeflexid[edgeid]
  if flex_interp[f] != 0 or flex_rigid[f] or flex_dim[f] != 2:
    return
  base = flex_bendingadr[f]
  flap = flex_edgeflap[edgeid]
  if base < 0 or flap[1] < 0:
    return
  adr = base + 17 * (edgeid - flex_edgeadr[f])
  if not _bend_convex(flex_bending, adr):
    return
  h = opt_timestep[w % opt_timestep.shape[0]]
  spring = not (opt_disableflags & DisableBit.SPRING)
  damper = not (opt_disableflags & DisableBit.DAMPER)
  scale_acc = wp.where(spring, h * h, 0.0) + wp.where(damper, h * wp.max(0.0, flex_damping[f]), 0.0)
  scale_vel = wp.where(spring, h, 0.0)
  if scale_acc == 0.0 and scale_vel == 0.0:
    return
  edge = flex_edge[edgeid]
  vertices = wp.vec4i(edge[0], edge[1], flap[0], flap[1])
  value = float(0.0)
  for i in range(4):
    lam = xlam[w, flex_vertadr[f] + vertices[i]]
    for j in range(4):
      vertex = flex_vertadr[f] + vertices[j]
      rate = scale_acc * xacc[w, vertex] + scale_vel * xvel[w, vertex]
      value += flex_bending[adr + 4 * i + j] * wp.dot(lam, rate)
  phi_out[w, edgeid] = value


@wp.func
def _bend_convex(flex_bending: wp.array[float], bend_offset: int) -> bool:
  """Whether the edge bending stencil is convex: trace(s * c * c') >= 0."""
  trace = flex_bending[bend_offset] + flex_bending[bend_offset + 5]
  trace += flex_bending[bend_offset + 10] + flex_bending[bend_offset + 15]
  return trace >= 0.0


@wp.func
def _rod_has_ktheta(flex_bending: wp.array[float], bendingadr: int, nrecord: int) -> bool:
  """Whether passive._eval_rod_chains evaluates a rod's twist bending stiffness ktheta.

  A function: a variable reassigned in a kernel's dynamic loop replays wrongly in its reverse.
  """
  for h in range(nrecord):
    b_h = bendingadr + 1 + ROD_HINGE_SIZE * h
    if flex_bending[b_h + 5] != 0.0 or flex_bending[b_h + 6] > 0.0 or flex_bending[b_h + 9] != 0.0:
      return True
  return False


@wp.func
def _rod_stencil_metric(
  # In:
  J0: mat43,
  J1: mat43,
  J2: mat43,
  J3: mat43,
  Wk: wp.mat44,
  Wd: wp.mat44,
  lam: mat43,
  acc: mat43,
  vel: mat43,
  nvert: int,
  scale_acc: float,
  scale_vel: float,
  scale_damp: float,
) -> float:
  """The contraction lam' J' (Wk J (scale_acc a + scale_vel v) + scale_damp Wd J a) of a record.

  The discrete metric's (h^2 Wk + h b Wd) term and its -h Wk qvel shift on a record's vertices,
  as derivative._eff_flex_rod_stiff and passive.flex_rod_mul assemble them.
  """
  jl, ja, jv = wp.vec4(0.0), wp.vec4(0.0), wp.vec4(0.0)
  for i in range(4):
    if i < nvert:
      block = passive.rod_stencil_jacobian(J0, J1, J2, J3, i)
      jl = jl + block @ lam[i]
      ja = ja + block @ acc[i]
      jv = jv + block @ vel[i]
  return wp.dot(jl, Wk @ (scale_acc * ja + scale_vel * jv)) + scale_damp * wp.dot(jl, Wd @ ja)


@wp.func
def _rod_hinge_metric(
  # In:
  theta: wp.vec2,
  twist: wp.vec2i,
  twist_lam: wp.vec2,
  twist_acc: wp.vec2,
  twist_vel: wp.vec2,
  u0: wp.vec3,
  v0: wp.vec3,
  u1: wp.vec3,
  v1: wp.vec3,
  pos: wp.mat33,
  vel: wp.mat33,
  acc: wp.mat33,
  adj: wp.mat33,
  J0: mat43,
  J1: mat43,
  J2: mat43,
  k1: float,
  k2: float,
  kt: float,
  om0: wp.vec2,
  has_ktheta: bool,
  scale_acc: float,
  scale_vel: float,
  scale_damp: float,
) -> float:
  """A chain hinge's discrete metric terms contracted with lam, as passive._eval_rod_chains has.

  Its bending weights Wk and Wd (pass 2) in derivative._eff_flex_rod_stiff's J' W J, with their
  -h Wk qvel shift; the twist rate's vertex part, 2 kt jpsi jpsi', unshifted; and its twist
  bending stiffnesses ktheta on its edges' twist joints (derivative._eff_rod_ktheta_stiff), h^2
  ktheta in the metric and -h ktheta qvel in the shift.
  """
  c0, s0 = wp.cos(theta[0]), wp.sin(theta[0])
  c1, s1 = wp.cos(theta[1]), wp.sin(theta[1])
  m1_0, m2_0 = c0 * u0 + s0 * v0, -s0 * u0 + c0 * v0
  m1_1, m2_1 = c1 * u1 + s1 * v1, -s1 * u1 + c1 * v1
  ok_kb, kb, _A0, _A1 = passive._rod_hinge(pos[0], pos[1], pos[2])
  Wk = k1 * (wp.outer(m1_0, m1_0) + wp.outer(m1_1, m1_1)) + k2 * (wp.outer(m2_0, m2_0) + wp.outer(m2_1, m2_1))
  Wd = wp.sqrt(k1 * k2) * (wp.outer(m1_0, m1_0) + wp.outer(m1_1, m1_1)) + k2 * (wp.outer(m2_0, m2_0) + wp.outer(m2_1, m2_1))
  r_kb = wp.length(kb)
  if r_kb >= MJ_MINVAL:
    n_kb = kb / r_kb
    Wd = wp.dot(n_kb, Wd @ n_kb) * wp.outer(n_kb, n_kb)
  lam3, acc3, vel3 = mat43(), mat43(), mat43()
  for i in range(3):
    lam3[i] = adj[i]
    acc3[i] = acc[i]
    vel3[i] = vel[i]
  value = _rod_stencil_metric(
    J0, J1, J2, mat43(), passive._rod_pad44(Wk), passive._rod_pad44(Wd), lam3, acc3, vel3, 3, scale_acc, scale_vel, scale_damp
  )
  # The twist rate's vertex part, kb . (dx1 - dx0) / (2 l0) + kb . (dx2 - dx1) / (2 l1), in the
  # metric alone: passive.flex_rod_mul weighs it by (s1 + s2 b) 2 kt only when that is positive,
  # which the shift's s1 = -h is not.
  l0, l1 = wp.length(pos[1] - pos[0]), wp.length(pos[2] - pos[1])
  if kt > 0.0 and ok_kb and l0 >= MJ_MINVAL and l1 >= MJ_MINVAL:
    jpsi0, jpsi2 = (-0.5 / l0) * kb, (0.5 / l1) * kb
    jpsi1 = -(jpsi0 + jpsi2)
    jl = wp.dot(jpsi0, adj[0]) + wp.dot(jpsi1, adj[1]) + wp.dot(jpsi2, adj[2])
    ja = wp.dot(jpsi0, acc[0]) + wp.dot(jpsi1, acc[1]) + wp.dot(jpsi2, acc[2])
    value += 2.0 * kt * (scale_acc + scale_damp) * jl * ja
  if has_ktheta and scale_vel > 0.0:
    for side in range(2):
      if twist[side] >= 0:
        u = wp.where(side == 0, u0, u1)
        v = wp.where(side == 0, v0, v1)
        c = wp.where(side == 0, c0, c1)
        s = wp.where(side == 0, s0, s1)
        o0, o1 = wp.dot(kb, u), wp.dot(kb, v)
        w1, w2 = c * o0 + s * o1, -s * o0 + c * o1
        dw1, dw2 = w1 - om0[0], w2 - om0[1]
        ktheta = wp.max(0.0, k1 * (w2 * w2 - dw1 * w1) + k2 * (w1 * w1 - dw2 * w2))
        value += ktheta * twist_lam[side] * (scale_acc * twist_acc[side] + scale_vel * twist_vel[side])
  return value


@wp.func
def _rod_hinge_terms(
  # In:
  theta: wp.vec2,
  rate: wp.vec2,
  twist_lam: wp.vec2,
  twist: wp.vec2i,
  ends: wp.vec2i,
  end_vel: wp.mat33,
  end_lam: wp.mat33,
  t0: wp.vec3,
  u0: wp.vec3,
  v0: wp.vec3,
  l0: float,
  t1: wp.vec3,
  u1: wp.vec3,
  v1: wp.vec3,
  l1: float,
  psi_prev: float,
  unwrap: bool,
  pos: wp.mat33,
  vel: wp.mat33,
  adj: wp.mat33,
  J0: mat43,
  J1: mat43,
  J2: mat43,
  k1: float,
  k2: float,
  kt: float,
  om0: wp.vec2,
  spring: bool,
  damping: float,
) -> tuple[float, float, wp.vec3, wp.vec3, float]:
  """One hinge of passive._eval_rod_chains' pass 2 and of passive._flex_rod_bending.

  Returns its parts of its two edges' twist gradients and forces, and lam . its bending, bending
  damping and torsional damping forces. A function, since Warp mis-differentiates variables
  reassigned inside a dynamic loop. Where ends[k] is set, edge k is clamped to a body, whose
  angular velocity end_vel[k] and adjoint motion end_lam[k] along the edge stand for a twist
  joint's.
  """
  _ok_pth, u_trans, v_trans = support.rod_parallel_transport(t0, t1, u0)
  dpsi = wp.atan2(wp.dot(u1, v_trans), wp.dot(u1, u_trans))
  if unwrap:
    # The unwrapping by whole turns is locally constant.
    dpsi -= 2.0 * wp.pi * float(int(wp.floor((dpsi - psi_prev) / (2.0 * wp.pi) + 0.5)))
  _ok_kb, kb, _A0, _A1 = passive._rod_hinge(pos[0], pos[1], pos[2])
  kd1 = wp.sqrt(k1 * k2)

  c0 = wp.cos(theta[0])
  s0 = wp.sin(theta[0])
  m1_0 = c0 * u0 + s0 * v0
  m2_0 = -s0 * u0 + c0 * v0
  w1_s0 = c0 * wp.dot(kb, u0) + s0 * wp.dot(kb, v0)
  w2_s0 = -s0 * wp.dot(kb, u0) + c0 * wp.dot(kb, v0)
  dw1_0 = w1_s0 - om0[0]
  dw2_0 = w2_s0 - om0[1]

  c1 = wp.cos(theta[1])
  s1 = wp.sin(theta[1])
  m1_1 = c1 * u1 + s1 * v1
  m2_1 = -s1 * u1 + c1 * v1
  w1_s1 = c1 * wp.dot(kb, u1) + s1 * wp.dot(kb, v1)
  w2_s1 = -s1 * wp.dot(kb, u1) + c1 * wp.dot(kb, v1)
  dw1_1 = w1_s1 - om0[0]
  dw2_1 = w2_s1 - om0[1]

  tau = 2.0 * kt * (theta[1] - theta[0] + dpsi)
  grad_a = k1 * dw1_0 * w2_s0 - k2 * dw2_0 * w1_s0 - tau
  grad_b = k1 * dw1_1 * w2_s1 - k2 * dw2_1 * w1_s1 + tau
  frc_a = (tau / (2.0 * l0)) * kb
  frc_b = (tau / (2.0 * l1)) * kb

  g_kb = (k1 * dw1_0) * m1_0 + (k2 * dw2_0) * m2_0 + (k1 * dw1_1) * m1_1 + (k2 * dw2_1) * m2_1
  Wd = kd1 * (wp.outer(m1_0, m1_0) + wp.outer(m1_1, m1_1)) + k2 * (wp.outer(m2_0, m2_0) + wp.outer(m2_1, m2_1))
  r_kb = wp.length(kb)
  if r_kb >= MJ_MINVAL:
    n_kb = kb / r_kb
    Wd = wp.dot(n_kb, Wd * n_kb) * wp.outer(n_kb, n_kb)

  value = float(0.0)
  f_dmp = wp.mat33()
  if damping != 0.0 and kt > 0.0 and (twist[0] >= 0 or twist[1] >= 0):
    l_a = wp.length(pos[1] - pos[0])
    l_b = wp.length(pos[2] - pos[1])
    if l_a >= MJ_MINVAL and l_b >= MJ_MINVAL:
      edge_a = (pos[1] - pos[0]) / l_a
      edge_b = (pos[2] - pos[1]) / l_b
      rate_a = wp.where(ends[0] != 0, wp.dot(end_vel[0], edge_a), rate[0])
      rate_b = wp.where(ends[1] != 0, wp.dot(end_vel[1], edge_b), rate[1])
      lam_a = wp.where(ends[0] != 0, wp.dot(end_lam[0], edge_a), twist_lam[0])
      lam_b = wp.where(ends[1] != 0, wp.dot(end_lam[1], edge_b), twist_lam[1])
      gamma_dot = (rate_b - rate_a) + wp.dot(kb, vel[1] - vel[0]) / (2.0 * l_a) + wp.dot(kb, vel[2] - vel[1]) / (2.0 * l_b)
      tau_unscaled = 2.0 * kt * gamma_dot
      value += damping * tau_unscaled * (lam_a - lam_b)
      f_dmp = wp.matrix_from_rows(
        (tau_unscaled / (2.0 * l_a)) * kb,
        (-tau_unscaled / (2.0 * l_a) + tau_unscaled / (2.0 * l_b)) * kb,
        (-tau_unscaled / (2.0 * l_b)) * kb,
      )

  # Bending -J'g and damping * (-J'Wd J v + f_dmp), as passive._flex_rod_bending.
  g = wp.vec4(g_kb[0], g_kb[1], g_kb[2], 0.0)
  wd = passive._rod_pad44(Wd) @ (J0 @ vel[0] + J1 @ vel[1] + J2 @ vel[2])
  for i in range(3):
    JT = wp.transpose(passive.rod_stencil_jacobian(J0, J1, J2, mat43(), i))
    if spring:
      value -= wp.dot(adj[i], JT @ g)
    if damping != 0.0:
      value += damping * wp.dot(adj[i], f_dmp[i] - JT @ wd)
  return grad_a, grad_b, frc_a, frc_b, value


@wp.func
def _rod_fallback_value(
  # In:
  J0: mat43,
  J1: mat43,
  J2: mat43,
  g: wp.vec4,
  Wd: wp.mat44,
  vel: wp.mat33,
  adj: wp.mat33,
  spring: bool,
  damping: float,
) -> float:
  """The adjoint's work on a hinge's forces with its own weights (invalid chain, no twist)."""
  value = float(0.0)
  wd = Wd @ (J0 @ vel[0] + J1 @ vel[1] + J2 @ vel[2])
  for i in range(3):
    JT = wp.transpose(passive.rod_stencil_jacobian(J0, J1, J2, mat43(), i))
    if spring:
      value -= wp.dot(adj[i], JT @ g)
    if damping != 0.0:
      value -= damping * wp.dot(adj[i], JT @ wd)
  return value


@wp.func
def _rod_pair_value(
  # In:
  J0: mat43,
  J1: mat43,
  J2: mat43,
  J3: mat43,
  g: wp.vec4,
  Wd: wp.mat44,
  vel: mat43,
  adj: mat43,
  spring: bool,
  damping: float,
) -> float:
  """The adjoint's work on a hinge pair's forces over its four vertices (passive.rod_stencil)."""
  value = float(0.0)
  wd = Wd @ (J0 @ vel[0] + J1 @ vel[1] + J2 @ vel[2] + J3 @ vel[3])
  for i in range(4):
    JT = wp.transpose(passive.rod_stencil_jacobian(J0, J1, J2, J3, i))
    if spring:
      value -= wp.dot(adj[i], JT @ g)
    if damping != 0.0:
      value -= damping * wp.dot(adj[i], JT @ wd)
  return value


@wp.func
def _rod_edge_value(
  # In:
  grad: float,
  frc: wp.vec3,
  tp: wp.vec3,
  t: wp.vec3,
  l: float,
  adj0: wp.vec3,
  adj1: wp.vec3,
  twist_lam: float,
  clamped: bool,
  body_lam: wp.vec3,
) -> float:
  """The adjoint's work on an edge's force on its vertices and its twist gradient on its joint.

  A clamped edge's twist gradient turns its body instead, whose adjoint motion is body_lam.
  """
  force = frc
  d_edge = 1.0 + wp.dot(tp, t)
  denom = l * d_edge
  if grad != 0.0 and denom >= MJ_MINVAL:
    force += (-grad / denom) * wp.cross(tp, t)
  value = wp.dot(adj0 - adj1, force) - twist_lam * grad
  if clamped and grad != 0.0 and d_edge >= MJ_MINVAL:
    value += wp.dot(body_lam, (-grad / d_edge) * (tp + t))
  return value


@wp.func
def _rod_chain_valid(
  # Model:
  flex_vertadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_bending: wp.array[float],
  flex_rod_root_clamped: wp.array[bool],
  flex_rod_tail_clamped: wp.array[bool],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_rodedge_vert: wp.array[wp.vec2i],
  # Data in:
  plastic_in: wp.array2d[float],
  xquat_in: wp.array2d[wp.quat],
  flex_rod_frame0_loc_in: wp.array3d[wp.vec3],
  flex_rod_frame0_ref_in: wp.array3d[wp.vec3],
  flex_rod_tail_loc_in: wp.array3d[wp.vec3],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  w: int,
  f: int,
  bendingadr: int,
) -> bool:
  """Whether every edge director and hinge transport of a chain is valid (passive._eval_rod_chains).

  With bendingadr >= 0, also every hinge's curvature binormal. A function returning a flag: a flag
  reassigned in a kernel's dynamic loop replays as its initial value in the reverse.
  """
  z3 = wp.vec3(0.0)
  va = flex_vertadr[f]
  ok, _anc, _tp, t_prev, u_prev, _v, _l = support.rod_chain_edge_director(
    flex_vertadr,
    flex_plasticadr,
    flex_vertbodyid,
    flex_rod_root_clamped,
    flex_rod_tail_clamped,
    flex_rod_edgeadr,
    flex_rod_edgenum,
    flex_rodedge_vert,
    plastic_in,
    xquat_in,
    vert_pos,
    flex_rod_frame0_loc_in,
    flex_rod_frame0_ref_in,
    flex_rod_tail_loc_in,
    w,
    f,
    0,
    z3,
    z3,
  )
  if not ok:
    return False
  for h in range(flex_rod_edgenum[f] - 1):
    ok_e, _anc_e, _tp_e, t_cur, u_cur, _v_e, _l_e = support.rod_chain_edge_director(
      flex_vertadr,
      flex_plasticadr,
      flex_vertbodyid,
      flex_rod_root_clamped,
      flex_rod_tail_clamped,
      flex_rod_edgeadr,
      flex_rod_edgenum,
      flex_rodedge_vert,
      plastic_in,
      xquat_in,
      vert_pos,
      flex_rod_frame0_loc_in,
      flex_rod_frame0_ref_in,
      flex_rod_tail_loc_in,
      w,
      f,
      h + 1,
      t_prev,
      u_prev,
    )
    if not ok_e:
      return False
    ok_pth, _ut, _vt = support.rod_parallel_transport(t_prev, t_cur, u_prev)
    if not ok_pth:
      return False
    if bendingadr >= 0:
      b_h = bendingadr + 1 + ROD_HINGE_SIZE * h
      ok_kb, _kb, _A0, _A1 = passive._rod_hinge(
        vert_pos[w, va + int(flex_bending[b_h + 0])],
        vert_pos[w, va + int(flex_bending[b_h + 1])],
        vert_pos[w, va + int(flex_bending[b_h + 2])],
      )
      if not ok_kb:
        return False
    t_prev = t_cur
    u_prev = u_cur
  return True


@wp.kernel
def _rod_contract(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  qpos0: wp.array2d[float],
  jnt_qposadr: wp.array[int],
  jnt_dofadr: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_bendingadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_bending: wp.array[float],
  flex_damping: wp.array[float],
  flex_rod_is_chain: wp.array[bool],
  flex_rod_root_clamped: wp.array[bool],
  flex_rod_tail_clamped: wp.array[bool],
  flex_rod_hingeadr: wp.array[int],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_rodedge_vert: wp.array[wp.vec2i],
  flex_rodedge_jnt: wp.array[int],
  # Data in:
  qpos_in: wp.array2d[float],
  qvel_in: wp.array2d[float],
  plastic_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  xquat_in: wp.array2d[wp.quat],
  flex_rod_ref_ok_in: wp.array2d[bool],
  flex_rod_frame0_loc_in: wp.array3d[wp.vec3],
  flex_rod_frame0_ref_in: wp.array3d[wp.vec3],
  flex_rod_tail_loc_in: wp.array3d[wp.vec3],
  flex_rodhinge_om0_in: wp.array2d[wp.vec2],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  xlam: wp.array2d[wp.vec3],
  xacc: wp.array2d[wp.vec3],
  body_vel: wp.array2d[wp.vec3],
  body_lam: wp.array2d[wp.vec3],
  lam: wp.array2d[float],
  discrete: bool,
  # Out:
  edge_t_out: wp.array2d[wp.vec3],
  edge_u_out: wp.array2d[wp.vec3],
  edge_v_out: wp.array2d[wp.vec3],
  edge_tp_out: wp.array2d[wp.vec3],
  edge_l_out: wp.array2d[float],
  edge_anc_out: wp.array2d[int],
  edge_grad_out: wp.array2d[float],
  edge_frc_out: wp.array2d[wp.vec3],
  phi_out: wp.array2d[float],
):
  """The adjoint's work lam . qfrc on an open 1D DER rod's passive forces (_flex_rod_bending).

  Warp mis-differentiates variables reassigned inside dynamic loops, so the chain's directors and
  its edges' partial sums go through the edge_*_out scratch (filled by a forward launch first: the
  reverse replay skips array stores), and each loop body is a function. A clamped end's director
  turns with its body (xquat_in), whose angular velocity and adjoint motion (body_vel, body_lam)
  take its edge's twist rate and twist torque.
  """
  w, f = wp.tid()
  bendingadr = flex_bendingadr[f]
  hadr = flex_rod_hingeadr[f]
  if bendingadr < 0 or hadr < 0:
    return
  # Branched rods have hinge records but no chain, and take the records' own weights.
  nrecord = int(flex_bending[bendingadr])
  eadr = flex_rod_edgeadr[f]
  nedge = flex_rod_edgenum[f]
  nhinge = nedge - 1
  spring = not (opt_disableflags & DisableBit.SPRING)
  damping = wp.where(opt_disableflags & DisableBit.DAMPER, 0.0, flex_damping[f])
  if nrecord <= 0 or (not spring and damping == 0.0):
    return
  va = flex_vertadr[f]
  padr = flex_plasticadr[f]
  chain = flex_rod_is_chain[f] and flex_rod_ref_ok_in[w, f] and eadr >= 0 and nhinge > 0
  if chain:
    chain = _rod_chain_valid(
      flex_vertadr,
      flex_plasticadr,
      flex_vertbodyid,
      flex_bending,
      flex_rod_root_clamped,
      flex_rod_tail_clamped,
      flex_rod_edgeadr,
      flex_rod_edgenum,
      flex_rodedge_vert,
      plastic_in,
      xquat_in,
      flex_rod_frame0_loc_in,
      flex_rod_frame0_ref_in,
      flex_rod_tail_loc_in,
      vert_pos,
      w,
      f,
      bendingadr,
    )
  # The clamping bodies and their motions.
  root, tail = flex_rod_root_clamped[f], flex_rod_tail_clamped[f]
  b0, bT = int(0), int(0)
  if chain:
    b0 = flex_vertbodyid[va + flex_rodedge_vert[eadr][0]]
    bT = flex_vertbodyid[va + flex_rodedge_vert[eadr + nhinge][1]]
  end_vel = wp.matrix_from_rows(body_vel[w, b0], body_vel[w, bT], wp.vec3())
  end_lam = wp.matrix_from_rows(body_lam[w, b0], body_lam[w, bT], wp.vec3())

  # The edge directors, as support.rod_chain_edge_director streams them.
  if chain:
    for e in range(nedge):
      prev = eadr + wp.max(e - 1, 0)
      _ok, anc, tp, t, u, v, l = support.rod_chain_edge_director(
        flex_vertadr,
        flex_plasticadr,
        flex_vertbodyid,
        flex_rod_root_clamped,
        flex_rod_tail_clamped,
        flex_rod_edgeadr,
        flex_rod_edgenum,
        flex_rodedge_vert,
        plastic_in,
        xquat_in,
        vert_pos,
        flex_rod_frame0_loc_in,
        flex_rod_frame0_ref_in,
        flex_rod_tail_loc_in,
        w,
        f,
        e,
        edge_t_out[w, prev],
        edge_u_out[w, prev],
      )
      edge_t_out[w, eadr + e] = t
      edge_u_out[w, eadr + e] = u
      edge_v_out[w, eadr + e] = v
      edge_tp_out[w, eadr + e] = tp
      edge_l_out[w, eadr + e] = l
      edge_anc_out[w, eadr + e] = int(anc)
      edge_grad_out[w, eadr + e] = 0.0
      edge_frc_out[w, eadr + e] = wp.vec3(0.0)

  # The discrete metric's scales: h^2 Wk + h b Wd, and the -h Wk qvel shift (as residual terms,
  # which enter phi = lam . qfrc negated).
  dt = opt_timestep[w % opt_timestep.shape[0]]
  scale_acc = wp.where(discrete and spring, dt * dt, 0.0)
  scale_vel = wp.where(discrete and spring, dt, 0.0)
  scale_damp = wp.where(discrete, dt * wp.max(0.0, damping), 0.0)
  has_ktheta = _rod_has_ktheta(flex_bending, bendingadr, nrecord)
  for h in range(nrecord):
    b_h = bendingadr + 1 + ROD_HINGE_SIZE * h
    ok, verts, J0, J1, J2, J3, g, Wk, Wd = passive.rod_stencil(flex_bending, vert_pos, w, va, b_h)
    vi = wp.vec3i(wp.max(verts[0], 0), wp.max(verts[1], 0), wp.max(verts[2], 0))
    vel = wp.matrix_from_rows(xvel[w, vi[0]], xvel[w, vi[1]], xvel[w, vi[2]])
    adj = wp.matrix_from_rows(xlam[w, vi[0]], xlam[w, vi[1]], xlam[w, vi[2]])
    acc = wp.matrix_from_rows(xacc[w, vi[0]], xacc[w, vi[1]], xacc[w, vi[2]])
    if discrete and ok and not chain:
      # The record's own weights in the metric, over its three or four vertices.
      v3 = wp.max(verts[3], 0)
      lam4 = wp.matrix_from_rows(adj[0], adj[1], adj[2], xlam[w, v3])
      acc4 = wp.matrix_from_rows(acc[0], acc[1], acc[2], xacc[w, v3])
      vel4 = wp.matrix_from_rows(vel[0], vel[1], vel[2], xvel[w, v3])
      metric = _rod_stencil_metric(
        J0, J1, J2, J3, Wk, Wd, lam4, acc4, vel4, wp.where(verts[3] >= 0, 4, 3), scale_acc, scale_vel, scale_damp
      )
      wp.atomic_add(phi_out, w, f, -metric)  # kernel_analyzer: ignore[atomic]
    if not chain:
      # passive._flex_rod_bending's hinges with their own weights, without twist; a hinge pair
      # (closed rods) spans four vertices.
      if ok and verts[3] >= 0:
        vel4 = mat43()
        adj4 = mat43()
        for i in range(3):
          vel4[i] = vel[i]
          adj4[i] = adj[i]
        vel4[3] = xvel[w, verts[3]]
        adj4[3] = xlam[w, verts[3]]
        wp.atomic_add(
          phi_out, w, f, _rod_pair_value(J0, J1, J2, J3, g, Wd, vel4, adj4, spring, damping)
        )  # kernel_analyzer: ignore[atomic]
      elif ok:
        wp.atomic_add(
          phi_out, w, f, _rod_fallback_value(J0, J1, J2, g, Wd, vel, adj, spring, damping)
        )  # kernel_analyzer: ignore[atomic]
    else:
      # Each hinge adds its parts of its two edges' sums.
      ea, eb = eadr + h, eadr + h + 1
      twist = wp.vec2i(flex_rodedge_jnt[ea], flex_rodedge_jnt[eb])
      qa, qb = jnt_qposadr[wp.max(twist[0], 0)], jnt_qposadr[wp.max(twist[1], 0)]
      da, db = jnt_dofadr[wp.max(twist[0], 0)], jnt_dofadr[wp.max(twist[1], 0)]
      q0_id = w % qpos0.shape[0]
      theta = wp.vec2(
        wp.where(twist[0] >= 0, qpos_in[w, qa] - qpos0[q0_id, qa], 0.0),
        wp.where(twist[1] >= 0, qpos_in[w, qb] - qpos0[q0_id, qb], 0.0),
      )
      rate = wp.vec2(wp.where(twist[0] >= 0, qvel_in[w, da], 0.0), wp.where(twist[1] >= 0, qvel_in[w, db], 0.0))
      twist_lam = wp.vec2(wp.where(twist[0] >= 0, lam[w, da], 0.0), wp.where(twist[1] >= 0, lam[w, db], 0.0))
      unwrap = padr >= 0 and edge_anc_out[w, ea] != 0 and edge_anc_out[w, eb] != 0
      psi_prev = plastic_in[w, wp.max(padr, 0) + 6 * nedge + h]
      # As passive._flex_rod_bending, a clamped end's body stands for a missing twist joint.
      ends = wp.vec2i(
        int(h == 0 and root and twist[0] < 0 and b0 > 0),
        int(h == nhinge - 1 and tail and twist[1] < 0 and bT > 0),
      )
      grad_a, grad_b, frc_a, frc_b, value = _rod_hinge_terms(
        theta,
        rate,
        twist_lam,
        twist,
        ends,
        end_vel,
        end_lam,
        edge_t_out[w, ea],
        edge_u_out[w, ea],
        edge_v_out[w, ea],
        edge_l_out[w, ea],
        edge_t_out[w, eb],
        edge_u_out[w, eb],
        edge_v_out[w, eb],
        edge_l_out[w, eb],
        psi_prev,
        unwrap,
        wp.matrix_from_rows(vert_pos[w, vi[0]], vert_pos[w, vi[1]], vert_pos[w, vi[2]]),
        vel,
        adj,
        J0,
        J1,
        J2,
        flex_bending[b_h + 4],
        flex_bending[b_h + 4] + flex_bending[b_h + 5],
        flex_bending[b_h + 8],
        flex_rodhinge_om0_in[w, hadr + h],
        spring,
        damping,
      )
      wp.atomic_add(edge_grad_out, w, ea, grad_a)  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(edge_grad_out, w, eb, grad_b)  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(edge_frc_out, w, ea, frc_a)  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(edge_frc_out, w, eb, frc_b)  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(phi_out, w, f, value)  # kernel_analyzer: ignore[atomic]
      if discrete:
        twist_acc = wp.vec2(wp.where(twist[0] >= 0, qacc_in[w, da], 0.0), wp.where(twist[1] >= 0, qacc_in[w, db], 0.0))
        metric = _rod_hinge_metric(
          theta,
          twist,
          twist_lam,
          twist_acc,
          rate,
          edge_u_out[w, ea],
          edge_v_out[w, ea],
          edge_u_out[w, eb],
          edge_v_out[w, eb],
          wp.matrix_from_rows(vert_pos[w, vi[0]], vert_pos[w, vi[1]], vert_pos[w, vi[2]]),
          vel,
          acc,
          adj,
          J0,
          J1,
          J2,
          flex_bending[b_h + 4],
          flex_bending[b_h + 4] + flex_bending[b_h + 5],
          flex_bending[b_h + 8],
          flex_rodhinge_om0_in[w, hadr + h],
          has_ktheta,
          scale_acc,
          scale_vel,
          scale_damp,
        )
        wp.atomic_add(phi_out, w, f, -metric)  # kernel_analyzer: ignore[atomic]

  # Each edge's force on its vertices (the hinges' first two, the last hinge's last two) and its
  # twist gradient on its joint.
  if chain and spring:
    for e in range(nedge):
      b_h = bendingadr + 1 + ROD_HINGE_SIZE * wp.min(e, nhinge - 1)
      first = wp.where(e < nhinge, 0, 1)
      jnt = flex_rodedge_jnt[eadr + e]
      value = _rod_edge_value(
        edge_grad_out[w, eadr + e],
        edge_frc_out[w, eadr + e],
        edge_tp_out[w, eadr + e],
        edge_t_out[w, eadr + e],
        edge_l_out[w, eadr + e],
        xlam[w, va + int(flex_bending[b_h + first])],
        xlam[w, va + int(flex_bending[b_h + first + 1])],
        wp.where(jnt >= 0, lam[w, jnt_dofadr[wp.max(jnt, 0)]], 0.0),
        (e == 0 and root) or (e == nhinge and tail),
        wp.where(e == 0, end_lam[0], end_lam[1]),
      )
      wp.atomic_add(phi_out, w, f, value)  # kernel_analyzer: ignore[atomic]


@wp.func
def _rod_state_value(
  # In:
  t: wp.vec3,
  u: wp.vec3,
  t_prev: wp.vec3,
  u_prev: wp.vec3,
  hinge: bool,
  unwrap: bool,
  old_t: wp.vec3,
  old_u: wp.vec3,
  old_psi: float,
  bar_t: wp.vec3,
  bar_u: wp.vec3,
  bar_psi: float,
) -> float:
  """The cotangent's work bar . (new - old) on an edge's carried director and its hinge's twist."""
  value = wp.dot(bar_t, t - old_t) + wp.dot(bar_u, u - old_u)
  if hinge:
    _ok, u_trans, v_trans = support.rod_parallel_transport(t_prev, t, u_prev)
    dpsi = wp.atan2(wp.dot(u, v_trans), wp.dot(u, u_trans))
    if unwrap:
      # The unwrapping by whole turns is locally constant.
      dpsi -= 2.0 * wp.pi * float(int(wp.floor((dpsi - old_psi) / (2.0 * wp.pi) + 0.5)))
    value += bar_psi * (dpsi - old_psi)
  return value


@wp.kernel
def _rod_state_contract(
  # Model:
  flex_vertadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_bending: wp.array[float],
  flex_rod_is_chain: wp.array[bool],
  flex_rod_root_clamped: wp.array[bool],
  flex_rod_tail_clamped: wp.array[bool],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_rodedge_vert: wp.array[wp.vec2i],
  # Data in:
  plastic_in: wp.array2d[float],
  xquat_in: wp.array2d[wp.quat],
  flex_rod_ref_ok_in: wp.array2d[bool],
  flex_rod_frame0_loc_in: wp.array3d[wp.vec3],
  flex_rod_frame0_ref_in: wp.array3d[wp.vec3],
  flex_rod_tail_loc_in: wp.array3d[wp.vec3],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  plastic_bar: wp.array2d[float],
  # Out:
  edge_t_out: wp.array2d[wp.vec3],
  edge_u_out: wp.array2d[wp.vec3],
  edge_anc_out: wp.array2d[int],
  phi_out: wp.array2d[float],
):
  """plastic_bar . (new - old) of forward._next_rod_twist's carried directors and twists.

  Structured as _rod_contract: the chain goes through the edge_*_out scratch, filled by a forward
  launch first.
  """
  w, f = wp.tid()
  padr = flex_plasticadr[f]
  eadr = flex_rod_edgeadr[f]
  nedge = flex_rod_edgenum[f]
  nhinge = nedge - 1
  if not flex_rod_is_chain[f] or not flex_rod_ref_ok_in[w, f] or padr < 0 or eadr < 0 or nhinge <= 0:
    return
  # forward._next_rod_twist leaves the state of an invalid chain.
  if not _rod_chain_valid(
    flex_vertadr,
    flex_plasticadr,
    flex_vertbodyid,
    flex_bending,
    flex_rod_root_clamped,
    flex_rod_tail_clamped,
    flex_rod_edgeadr,
    flex_rod_edgenum,
    flex_rodedge_vert,
    plastic_in,
    xquat_in,
    flex_rod_frame0_loc_in,
    flex_rod_frame0_ref_in,
    flex_rod_tail_loc_in,
    vert_pos,
    w,
    f,
    -1,
  ):
    return
  for e in range(nedge):
    prev = eadr + wp.max(e - 1, 0)
    _ok, anc, _tp, t, u, _v, _l = support.rod_chain_edge_director(
      flex_vertadr,
      flex_plasticadr,
      flex_vertbodyid,
      flex_rod_root_clamped,
      flex_rod_tail_clamped,
      flex_rod_edgeadr,
      flex_rod_edgenum,
      flex_rodedge_vert,
      plastic_in,
      xquat_in,
      vert_pos,
      flex_rod_frame0_loc_in,
      flex_rod_frame0_ref_in,
      flex_rod_tail_loc_in,
      w,
      f,
      e,
      edge_t_out[w, prev],
      edge_u_out[w, prev],
    )
    edge_t_out[w, eadr + e] = t
    edge_u_out[w, eadr + e] = u
    edge_anc_out[w, eadr + e] = int(anc)
  for e in range(nedge):
    base = padr + 6 * e
    h = wp.max(e - 1, 0)
    prev = eadr + h
    psi = padr + 6 * nedge + h
    value = _rod_state_value(
      edge_t_out[w, eadr + e],
      edge_u_out[w, eadr + e],
      edge_t_out[w, prev],
      edge_u_out[w, prev],
      e > 0,
      e > 0 and edge_anc_out[w, prev] != 0 and edge_anc_out[w, eadr + e] != 0,
      wp.vec3(plastic_in[w, base], plastic_in[w, base + 1], plastic_in[w, base + 2]),
      wp.vec3(plastic_in[w, base + 3], plastic_in[w, base + 4], plastic_in[w, base + 5]),
      plastic_in[w, psi],
      wp.vec3(plastic_bar[w, base], plastic_bar[w, base + 1], plastic_bar[w, base + 2]),
      wp.vec3(plastic_bar[w, base + 3], plastic_bar[w, base + 4], plastic_bar[w, base + 5]),
      plastic_bar[w, psi],
    )
    wp.atomic_add(phi_out, w, f, value)  # kernel_analyzer: ignore[atomic]


def rod_state_backward(
  m: Model, d: Data, plastic_bar: wp.array, bc: BackwardContext, qpos_bar: wp.array | None = None, plastic_out=None
):
  """Reverses forward._next_rod_twist, the rods' carried directors, into the input state and qpos.

  d is the step's replay. plastic_bar is the output state's cotangent, already passed through to
  the input's; the slots the update rewrites replace that pass-through. The positions' cotangent
  goes to qpos_bar (bc.adj_qpos by default) and the old state's to plastic_out, by default through
  bc.res_plastic.
  """
  xpos_grad = _scratch(bc, "state_xpos_grad", d.flexvert_xpos.shape, wp.vec3)
  plastic_grad = _scratch(bc, "state_plastic_grad", d.plastic.shape, float)
  names = (
    "flex_vertadr",
    "flex_plasticadr",
    "flex_vertbodyid",
    "flex_bending",
    "flex_rod_is_chain",
    "flex_rod_root_clamped",
    "flex_rod_tail_clamped",
    "flex_rod_edgeadr",
    "flex_rod_edgenum",
    "flex_rodedge_vert",
  )
  pairs = [(diff.get(m, name), None) for name in names]
  # Clamped ends' directors turn with their bodies.
  xquat_grad = _scratch(bc, "state_xquat_grad", d.xquat.shape, wp.quat)
  pairs += [(d.plastic, plastic_grad), (d.xquat, xquat_grad)]
  pairs += [(value, None) for value in (d.flex_rod_ref_ok, d.flex_rod_frame0_loc, d.flex_rod_frame0_ref, d.flex_rod_tail_loc)]
  pairs += [(d.flexvert_xpos, xpos_grad), (plastic_bar, None)]
  edges, flexes = (d.nworld, m.nflexrodedge), (d.nworld, m.nflex)
  for i, dtype in enumerate((wp.vec3, wp.vec3, int)):
    scratch = _scratch(bc, f"state_edge{i}", edges, dtype)
    pairs.append((scratch, None if dtype is int else _scratch(bc, f"state_edge{i}_bar", edges, dtype)))
  phi = _scratch(bc, "state_phi", flexes, float)
  # The reverse replay skips array stores: fill the scratch with a forward launch first.
  wp.launch(_rod_state_contract, dim=flexes, inputs=[value for value, _ in pairs], outputs=[phi])
  adjoint_util._launch_vjp(_rod_state_contract, flexes, pairs, [phi], [_scratch(bc, "state_seed", flexes, float, 1.0)])
  if plastic_out is None:
    wp.launch(adjoint_util._sub_cols, dim=plastic_grad.shape, inputs=[bc.res_plastic, plastic_grad], outputs=[bc.res_plastic])
  else:
    wp.launch(adjoint_util._accum_cols, dim=plastic_grad.shape, inputs=[plastic_grad], outputs=[plastic_out])
  scatter_vertex_gradients(m, d, xpos_grad, bc.adj_qpos if qpos_bar is None else qpos_bar, bc=bc, xquat_bar=xquat_grad)


@wp.func
def _face_trpk(g: vec6, metric: mat66, a: int, b: int, c: int) -> float:
  """forward._face_trpk, copied: forward.py builds without backward, so its copy has no adjoint."""
  dab = g[a] + g[b] - g[c]
  dac = g[a] + g[c] - g[b]
  dbc = g[b] + g[c] - g[a]
  return 0.5 * (dab * dab * metric[a, b] + dac * dac * metric[a, c] + dbc * dbc * metric[b, c])


@wp.func
def _gram_det_3d(q: vec6) -> tuple[float, vec6]:
  """forward._gram_det_3d, copied for its adjoint, as _face_trpk."""
  a = q[0]
  b = q[2]
  c = q[4]
  d = 0.5 * (q[0] + q[2] - q[1])
  e = 0.5 * (q[0] + q[4] - q[5])
  f = 0.5 * (q[2] + q[4] - q[3])
  c0 = b * c - f * f
  c1 = a * c - e * e
  c2 = a * b - d * d
  c3 = e * f - c * d
  c4 = d * f - b * e
  c5 = d * e - a * f
  grad = vec6(c0 + c3 + c4, -c3, c1 + c3 + c5, -c5, c2 + c4 + c5, -c4)
  return a * c0 + d * c3 + e * c4, grad


@wp.func
def _stretch_yield_value(
  # In:
  pos: mat43,
  dim: int,
  length0: vec6,
  strain: vec6,
  metric: mat66,
  yield_: float,
  bar: vec6,
) -> float:
  """The work bar . (new - old) of forward._next_plastic_flex_stretch's return map of an element.

  pos are its vertices' predicted positions, strain its plastic strains and metric its stiffness,
  zero outside its edges. Fixed-size loops, since Warp mis-differentiates dynamic ones.
  """
  edges = passive.stretch_edge_endpoints(dim)
  nedge = wp.where(dim == 2, 3, 6)
  g, s_el = vec6(), vec6()
  for e in range(6):
    if e < nedge:
      dx = pos[edges[e, 0]] - pos[edges[e, 1]]
      g[e] = length0[e] * length0[e]
      s_el[e] = wp.dot(dx, dx) - g[e] - strain[e]
  f_vec = metric @ s_el
  h_vec = metric @ g
  g_h = wp.dot(g, h_vec)
  if wp.abs(g_h) <= MJ_MINVAL:
    return 0.0
  alpha = wp.dot(g, f_vec) / g_h
  s_dev = s_el - alpha * g
  f_dev = f_vec - alpha * h_vec
  trpk = float(0.0)
  for a in range(6):
    trpk += g[a] * g[a] * metric[a, a]
  trpk += _face_trpk(g, metric, 0, 1, 2)
  if dim == 3:
    trpk += _face_trpk(g, metric, 0, 4, 5) + _face_trpk(g, metric, 1, 3, 5) + _face_trpk(g, metric, 2, 3, 4)
    d03 = (g[1] + g[4]) - (g[2] + g[5])
    d14 = (g[2] + g[5]) - (g[0] + g[3])
    d25 = (g[0] + g[3]) - (g[1] + g[4])
    trpk += 0.5 * (d03 * d03 * metric[0, 3] + d14 * d14 * metric[1, 4] + d25 * d25 * metric[2, 5])
  mu_t = (trpk - g_h / float(dim)) / float(nedge - 1)
  if mu_t <= MJ_MINVAL:
    return 0.0
  dev_norm_sq = wp.max(0.0, wp.dot(s_dev, f_dev) / (4.0 * mu_t))
  alpha_pos = wp.where(dim == 2, wp.max(0.0, alpha), 0.0)
  eps_eq = wp.sqrt((2.0 * dev_norm_sq) / 3.0 + alpha_pos * alpha_pos)
  if eps_eq <= yield_:
    return 0.0
  scale = 1.0 - math.safe_div(yield_, eps_eq)
  value = float(0.0)
  if dim == 2:
    for e in range(3):
      new = wp.max(strain[e] + scale * (s_dev[e] + alpha_pos * g[e]), -0.99 * g[e])
      value += bar[e] * (new - strain[e])
    return value
  sp_dev = strain + scale * s_dev
  sp_dev = sp_dev - (wp.dot(h_vec, sp_dev) / g_h) * g
  c3, _grad3 = _gram_det_3d(g)
  c0, grad = _gram_det_3d(sp_dev)
  c1 = wp.dot(grad, g)
  u = _stretch_volume_scale(c0, c1, c3)
  for e in range(6):
    new = wp.max(sp_dev[e] + (u - 1.0) * g[e], -0.99 * g[e])
    value += bar[e] * (new - strain[e])
  return value


@wp.func
def _stretch_volume_scale(c0: float, c1: float, c3: float) -> float:
  """The volume-restoring scale of forward._next_plastic_flex_stretch's 3D return map."""
  if c3 <= MJ_MINVAL:
    return 1.0
  m2 = wp.max(0.0, -c1 / (3.0 * c3))
  if m2 <= MJ_MINVAL:
    return 1.0
  m_val = wp.sqrt(m2)
  denom = 2.0 * m_val * m2
  if denom <= MJ_MINVAL:
    return 1.0
  r = (1.0 - c0 / c3) / denom
  if r >= 1.0:
    inv_r = 1.0 / r
    w_cbrt = wp.pow(r * (1.0 + wp.sqrt(wp.max(0.0, 1.0 - inv_r * inv_r))), 1.0 / 3.0)
    return m_val * (w_cbrt + 1.0 / w_cbrt)
  return 2.0 * m_val * wp.cos(wp.acos(wp.max(-1.0, r)) / 3.0)


@wp.func
def _bend_yield_value(
  # In:
  pos: mat43,
  length0: float,
  b16: float,
  b23: float,
  bend: float,
  thickness: float,
  yield_: float,
  bar: float,
) -> float:
  """The work bar . (new - old) of forward._next_plastic_flex_bend's return map of a bend."""
  ed0 = pos[1] - pos[0]
  ed1 = pos[2] - pos[0]
  ed2 = pos[3] - pos[0]
  frc2 = wp.cross(ed2, ed0)
  frc3 = wp.cross(ed0, ed1)
  two_a1 = wp.length(frc3)
  two_a2 = wp.length(frc2)
  if two_a1 * two_a2 <= MJ_MINVAL or length0 <= MJ_MINVAL:
    return 0.0
  kappa_yield = 2.0 * yield_ / thickness
  theta = wp.atan2(wp.dot(ed2, frc3) * length0, wp.dot(frc2, frc3))
  theta_yield = 0.5 * (two_a1 + two_a2) / length0 * kappa_yield
  theta_el = theta - wp.atan2(-(b16 + bend) * length0, b23)
  if theta_el <= theta_yield and theta_el >= -theta_yield:
    return 0.0
  theta_p = wp.where(theta_el > theta_yield, theta - theta_yield, theta + theta_yield)
  theta_p = wp.clamp(theta_p, -1.3, 1.3)
  return bar * ((-(b23 / length0) * wp.tan(theta_p) - b16) - bend)


@wp.kernel
def _plastic_stretch_contract(
  # Model:
  opt_timestep: wp.array[float],
  flex_dim: wp.array[int],
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_elemadr: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_elemedgeadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_plasticmode: wp.array[int],
  flex_elem: wp.array[int],
  flex_elemedge: wp.array[int],
  flexedge_length0: wp.array[float],
  flex_stiffness: wp.array[float],
  flex_yield: wp.array[wp.vec2],
  flex_elemflexid: wp.array[int],
  # Data in:
  plastic_in: wp.array2d[float],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  plastic_bar: wp.array2d[float],
  # Out:
  phi_out: wp.array2d[float],
):
  """plastic_bar . (new - old) of forward._next_plastic_flex_stretch's plastic strains."""
  w, elemid = wp.tid()
  f = flex_elemflexid[elemid]
  dim = flex_dim[f]
  if flex_plasticadr[f] < 0 or (dim != 2 and dim != 3) or flex_interp[f] != 0 or (flex_plasticmode[f] & 2) == 0:
    return
  base = flex_stiffnessadr[f]
  if base < 0:
    return
  nedge = wp.where(dim == 2, 3, 6)
  local = elemid - flex_elemadr[f]
  padr = flex_plasticadr[f] + local * nedge
  eadr = flex_elemdataadr[f] + local * (dim + 1)
  dt = opt_timestep[w % opt_timestep.shape[0]]
  pos = mat43()
  for i in range(4):
    if i < dim + 1:
      vert = flex_vertadr[f] + flex_elem[eadr + i]
      pos[i] = vert_pos[w, vert] + dt * xvel[w, vert]
  metric = _stretch_metric(flex_stiffness, base + local * wp.where(dim == 2, 21, wp.static(FLEX_STIFFNESS_3D)), nedge)
  length0, strain, bar = vec6(), vec6(), vec6()
  for e in range(6):
    if e < nedge:
      length0[e] = flexedge_length0[flex_edgeadr[f] + flex_elemedge[flex_elemedgeadr[f] + local * nedge + e]]
      strain[e] = plastic_in[w, padr + e]
      bar[e] = plastic_bar[w, padr + e]
  yield_ = wp.max(0.0, flex_yield[f][0])
  phi_out[w, elemid] = _stretch_yield_value(pos, dim, length0, strain, metric, yield_, bar)


@wp.kernel
def _plastic_bend_contract(
  # Model:
  opt_timestep: wp.array[float],
  flex_dim: wp.array[int],
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_elemnum: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_bendingadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_plasticmode: wp.array[int],
  flex_edge: wp.array[wp.vec2i],
  flex_edgeflap: wp.array[wp.vec2i],
  flexedge_length0: wp.array[float],
  flex_stiffness: wp.array[float],
  flex_bending: wp.array[float],
  flex_yield: wp.array[wp.vec2],
  flex_edgeflexid: wp.array[int],
  # Data in:
  plastic_in: wp.array2d[float],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  plastic_bar: wp.array2d[float],
  # Out:
  phi_out: wp.array2d[float],
):
  """plastic_bar . (new - old) of forward._next_plastic_flex_bend's plastic bends."""
  w, edgeid = wp.tid()
  f = flex_edgeflexid[edgeid]
  mode = flex_plasticmode[f]
  if flex_plasticadr[f] < 0 or flex_dim[f] != 2 or flex_interp[f] != 0 or (mode & 1) == 0:
    return
  bbase, sbase = flex_bendingadr[f], flex_stiffnessadr[f]
  if bbase < 0 or sbase < 0:
    return
  thickness = flex_stiffness[sbase + 6]
  flap = flex_edgeflap[edgeid]
  if thickness <= MJ_MINVAL or flap[1] == -1:
    return
  eid = edgeid - flex_edgeadr[f]
  b = bbase + 17 * eid
  b23 = flex_bending[b + 11]
  if b23 <= MJ_MINVAL:
    return
  edge = flex_edge[edgeid]
  vertices = wp.vec4i(edge[0], edge[1], flap[0], flap[1])
  dt = opt_timestep[w % opt_timestep.shape[0]]
  pos = mat43()
  for i in range(4):
    vert = flex_vertadr[f] + vertices[i]
    pos[i] = vert_pos[w, vert] + dt * xvel[w, vert]
  padr = flex_plasticadr[f] + wp.where((mode & 2) != 0, 3 * flex_elemnum[f], 0) + eid
  phi_out[w, edgeid] = _bend_yield_value(
    pos,
    flexedge_length0[edgeid],
    flex_bending[b + 16],
    b23,
    plastic_in[w, padr],
    thickness,
    wp.max(0.0, flex_yield[f][1]),
    plastic_bar[w, padr],
  )


@wp.func
def _interp_yield_value(
  # In:
  tangent0: wp.vec3,
  tangent1: wp.vec3,
  tangent2: wp.vec3,
  axis: int,
  strain: vec6,
  bar: vec6,
  yield_: float,
) -> float:
  """The work bar . (new - old) of forward._next_plastic_flex_interp's return map of a cell.

  The tangents are the deformation gradient's columns (a shell's two in-plane ones, with axis its
  normal axis; axis -1 for a solid).
  """
  if axis >= 0:
    a0, a1 = (axis + 1) % 3, (axis + 2) % 3
    normal = wp.cross(tangent0, tangent1)
    deformation = wp.matrix_from_cols(tangent0, tangent1, normal)
    if axis == 0:
      deformation = wp.matrix_from_cols(normal, tangent0, tangent1)
    elif axis == 1:
      deformation = wp.matrix_from_cols(tangent1, normal, tangent0)
    rotation = _polar_quat(deformation)
    inverse = wp.quat(-rotation[0], -rotation[1], -rotation[2], rotation[3])
    t0, t1 = wp.quat_rotate(inverse, tangent0), wp.quat_rotate(inverse, tangent1)
    e0 = (t0[a0] - 1.0) - strain[0]
    e1 = (t1[a1] - 1.0) - strain[1]
    g01 = (t1[a0] + t0[a1]) - strain[2]
    alpha_pos = wp.max(0.0, 0.5 * (e0 + e1))
    dev0 = 0.5 * (e0 - e1)
    eps_eq = wp.sqrt((2.0 * (2.0 * dev0 * dev0 + 0.5 * g01 * g01)) / 3.0 + alpha_pos * alpha_pos)
    if eps_eq <= yield_:
      return 0.0
    scale = 1.0 - math.safe_div(yield_, eps_eq)
    n0 = strain[0] + scale * (dev0 + alpha_pos)
    n1 = strain[1] + scale * (-dev0 + alpha_pos)
    n2 = strain[2] + scale * g01
    norm_sq = n0 * n0 + n1 * n1 + 0.5 * n2 * n2
    clamp = wp.where(norm_sq > 0.1225, math.safe_div(0.35, wp.sqrt(norm_sq)), 1.0)
    return bar[0] * (clamp * n0 - strain[0]) + bar[1] * (clamp * n1 - strain[1]) + bar[2] * (clamp * n2 - strain[2])
  rotation = _polar_quat(wp.matrix_from_cols(tangent0, tangent1, tangent2))
  inverse = wp.quat(-rotation[0], -rotation[1], -rotation[2], rotation[3])
  f0, f1, f2 = wp.quat_rotate(inverse, tangent0), wp.quat_rotate(inverse, tangent1), wp.quat_rotate(inverse, tangent2)
  e = wp.vec3(f0[0] - 1.0 - strain[0], f1[1] - 1.0 - strain[1], f2[2] - 1.0 - strain[2])
  g = wp.vec3(f1[0] + f0[1] - strain[3], f2[0] + f0[2] - strain[4], f2[1] + f1[2] - strain[5])
  dev = e - wp.vec3((e[0] + e[1] + e[2]) / 3.0)
  eps_eq = wp.sqrt((2.0 * (wp.dot(dev, dev) + 0.5 * wp.dot(g, g))) / 3.0)
  if eps_eq <= yield_:
    return 0.0
  scale = 1.0 - math.safe_div(yield_, eps_eq)
  new = strain + scale * vec6(dev[0], dev[1], dev[2], g[0], g[1], g[2])
  norm_sq = new[0] * new[0] + new[1] * new[1] + new[2] * new[2] + 0.5 * (new[3] * new[3] + new[4] * new[4] + new[5] * new[5])
  clamp = wp.where(norm_sq > 0.1225, math.safe_div(0.35, wp.sqrt(norm_sq)), 1.0)
  return wp.dot(bar, clamp * new - strain)


@wp.kernel
def _plastic_interp_contract(
  # Model:
  opt_timestep: wp.array[float],
  flex_interp: wp.array[int],
  flex_cellnum: wp.array[wp.vec3i],
  flex_nodeadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_node0: wp.array[wp.vec3],
  flex_stiffness: wp.array[float],
  flex_yield: wp.array[wp.vec2],
  flex_faceadr: wp.array[int],
  flex_cell_map: wp.array[wp.vec4i],
  flex_face: wp.array2d[int],
  # Data in:
  plastic_in: wp.array2d[float],
  # In:
  node_pos: wp.array2d[wp.vec3],
  node_vel: wp.array2d[wp.vec3],
  plastic_bar: wp.array2d[float],
  # Out:
  phi_out: wp.array2d[float],
):
  """plastic_bar . (new - old) of forward._next_plastic_flex_interp's plastic strains (order 1)."""
  w, cellid = wp.tid()
  cell = flex_cell_map[cellid]
  f, ci, cj, ck = cell[0], cell[1], cell[2], cell[3]
  order, cells = flex_interp[f], flex_cellnum[f]
  if flex_plasticadr[f] < 0 or order == 0 or flex_stiffnessadr[f] < 0:
    return
  shell = order < 0
  count = wp.where(shell, 4, 8)
  cell_index = wp.where(shell, ci, (ci * cells[1] + cj) * cells[2] + ck)
  if not shell and flex_stiffness[flex_stiffnessadr[f] + cell_index * (3 * count) * (3 * count)] == 0.0:
    return
  ids = _cell_nodes(order, cells, flex_nodeadr[f], flex_faceadr[f], flex_face, ci, cj, ck)
  dt = opt_timestep[w % opt_timestep.shape[0]]
  # Trilinear (bilinear for shells) shape function derivatives at the cell center.
  t0, t1, t2 = wp.vec3(), wp.vec3(), wp.vec3()
  for j in range(8):
    if j < count:
      x = node_pos[w, ids[j]] + dt * node_vel[w, ids[j]]
      if shell:
        t0 += x * (0.5 * (2.0 * float(j >> 1) - 1.0))
        t1 += x * (0.5 * (2.0 * float(j & 1) - 1.0))
      else:
        t0 += x * (0.25 * (2.0 * float(j >> 2) - 1.0))
        t1 += x * (0.25 * (2.0 * float((j >> 1) & 1) - 1.0))
        t2 += x * (0.25 * (2.0 * float(j & 1) - 1.0))
  extent = flex_node0[ids[count - 1]] - flex_node0[ids[0]]
  axis = int(-1)
  nstrain = 6
  if shell:
    axis = wp.where(ci < 2 * cells[1] * cells[2], 0, wp.where(ci < 2 * (cells[1] * cells[2] + cells[0] * cells[2]), 1, 2))
    nstrain = 3
    d0, d1 = extent[(axis + 1) % 3], extent[(axis + 2) % 3]
    if d0 <= MJ_MINVAL or d1 <= MJ_MINVAL:
      return
    t0, t1 = t0 / d0, t1 / d1
  else:
    if extent[0] <= MJ_MINVAL or extent[1] <= MJ_MINVAL or extent[2] <= MJ_MINVAL:
      return
    t0, t1, t2 = t0 / extent[0], t1 / extent[1], t2 / extent[2]
  padr = flex_plasticadr[f] + nstrain * cell_index
  strain, bar = vec6(), vec6()
  for k in range(6):
    if k < nstrain:
      strain[k] = plastic_in[w, padr + k]
      bar[k] = plastic_bar[w, padr + k]
  phi_out[w, cellid] = _interp_yield_value(t0, t1, t2, axis, strain, bar, wp.max(0.0, flex_yield[f][0]))


def plastic_update_backward(
  m: Model,
  d: Data,
  qvel: wp.array,
  plastic_bar: wp.array,
  plastic_out: wp.array,
  qvel_bar: wp.array,
  qpos_bar: wp.array,
  bc: BackwardContext,
):
  """Reverses forward.advance's flex plasticity return maps into the input state and velocity.

  d is the replay at the step's input. The maps read the vertices at the input positions moved by
  qvel over a timestep (the new velocity, or RK4's combined one), whose cotangent goes to
  qvel_bar and the positions' to qpos_bar. The plastic cotangent plastic_bar, already passed
  through to the input's plastic_out, gets the maps' dependence on the old state.
  """
  moved = dataclasses.replace(d, qvel=qvel)
  xvel, _xacc, _xlam = _gather_motion(m, moved, qvel)
  xpos_grad, xvel_grad = wp.zeros_like(xvel), wp.zeros_like(xvel)
  plastic_grad = wp.zeros_like(d.plastic)
  common = [(d.plastic, plastic_grad), (d.flexvert_xpos, xpos_grad), (xvel, xvel_grad), (plastic_bar, None)]
  for kernel, dim, names in (
    (
      _plastic_stretch_contract,
      (d.nworld, m.nflexelem),
      (
        "opt.timestep",
        "flex_dim",
        "flex_interp",
        "flex_vertadr",
        "flex_edgeadr",
        "flex_elemadr",
        "flex_elemdataadr",
        "flex_stiffnessadr",
        "flex_elemedgeadr",
        "flex_plasticadr",
        "flex_plasticmode",
        "flex_elem",
        "flex_elemedge",
        "flexedge_length0",
        "flex_stiffness",
        "flex_yield",
        "flex_elemflexid",
      ),
    ),
    (
      _plastic_bend_contract,
      (d.nworld, m.nflexedge),
      (
        "opt.timestep",
        "flex_dim",
        "flex_interp",
        "flex_vertadr",
        "flex_edgeadr",
        "flex_elemnum",
        "flex_stiffnessadr",
        "flex_bendingadr",
        "flex_plasticadr",
        "flex_plasticmode",
        "flex_edge",
        "flex_edgeflap",
        "flexedge_length0",
        "flex_stiffness",
        "flex_bending",
        "flex_yield",
        "flex_edgeflexid",
      ),
    ),
  ):
    pairs = [(diff.get(m, name), None) for name in names] + common
    adjoint_util._launch_vjp(kernel, dim, pairs, [wp.empty(dim, dtype=float)], [wp.ones(dim, dtype=float)])
  gradients = _kinematic_grads(d)
  if m.nflexnode:
    # Interpolated flexes' cells read their nodes.
    nvel, _nacc, _nlam = _gather_motion(m, moved, qvel, nodes=True)
    npos_grad, nvel_grad = wp.zeros_like(nvel), wp.zeros_like(nvel)
    names = (
      "opt.timestep",
      "flex_interp",
      "flex_cellnum",
      "flex_nodeadr",
      "flex_stiffnessadr",
      "flex_plasticadr",
      "flex_node0",
      "flex_stiffness",
      "flex_yield",
      "flex_faceadr",
      "flex_cell_map",
      "flex_face",
    )
    pairs = [(diff.get(m, name), None) for name in names]
    pairs += [(d.plastic, plastic_grad), (d.flexnode_xpos, npos_grad), (nvel, nvel_grad), (plastic_bar, None)]
    dim = (d.nworld, m.flex_cell_map.size)
    adjoint_util._launch_vjp(_plastic_interp_contract, dim, pairs, [wp.empty(dim, dtype=float)], [wp.ones(dim, dtype=float)])
    zeros = wp.zeros_like(nvel)
    _scatter_points(
      m, moved, npos_grad, gradients, nvel_grad, qvel_bar, lam=qvel, acceleration_bar=zeros, adjoint_bar=zeros, nodes=True
    )
  wp.launch(adjoint_util._accum_cols, dim=plastic_grad.shape, inputs=[plastic_grad], outputs=[plastic_out])
  zeros = wp.zeros_like(xvel)
  _scatter_points(m, moved, xpos_grad, gradients, xvel_grad, qvel_bar, lam=qvel, acceleration_bar=zeros, adjoint_bar=zeros)
  _project_kinematics(m, d, gradients, qpos_bar, bc)


@wp.kernel
def _edge_force_contract(
  # Model:
  opt_disableflags: int,
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edge: wp.array[wp.vec2i],
  flexedge_length0: wp.array[float],
  flex_edgestiffness: wp.array[float],
  flex_edgedamping: wp.array[float],
  flexedge_rigid: wp.array[bool],
  flexedge_J_rownnz: wp.array[int],
  flex_edgeflexid: wp.array[int],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  xlam: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array2d[float],
):
  w, edgeid = wp.tid()
  if flexedge_rigid[edgeid] or flexedge_J_rownnz[edgeid] == 0:
    return
  f = flex_edgeflexid[edgeid]
  if flex_interp[f] != 0:
    return
  edge = flex_edge[edgeid]
  i, j = flex_vertadr[f] + edge[0], flex_vertadr[f] + edge[1]
  axis, length = math.normalize_with_norm(vert_pos[w, j] - vert_pos[w, i])
  force = float(0.0)
  if not (opt_disableflags & DisableBit.SPRING):
    force += flex_edgestiffness[f] * (length - flexedge_length0[edgeid])
  if not (opt_disableflags & DisableBit.DAMPER):
    force += flex_edgedamping[f] * wp.dot(axis, xvel[w, j] - xvel[w, i])
  phi_out[w, edgeid] = force * wp.dot(axis, xlam[w, j] - xlam[w, i])


@wp.kernel
def _edge_equality_contract(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_edgenum: wp.array[int],
  flex_edge: wp.array[wp.vec2i],
  flexedge_length0: wp.array[float],
  flexedge_invweight0: wp.array[float],
  eq_obj1id: wp.array[int],
  eq_solref: wp.array2d[wp.vec2],
  eq_solimp: wp.array2d[vec5],
  eq_flex_adr: wp.array[int],
  flexedge_efcadr: wp.array[int],
  # Data in:
  eq_active_in: wp.array2d[bool],
  # In:
  regularization: wp.array3d[float],
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  xlam: wp.array2d[wp.vec3],
  xacc: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array3d[float],
):
  """The adjoint's work on a flex edge equality row's force, -z D (a - aref).

  Under the discrete integrator (regularization given) the row has the discrete D, times
  regularize_constraint's factor held fixed, and the discrete aref (_edge_equality_regularization).
  """
  w, eqflexid, edgeid = wp.tid()
  eqid = eq_flex_adr[eqflexid]
  if not eq_active_in[w, eqid]:
    return
  f = eq_obj1id[eqid]
  if flex_interp[f] != 0:
    return
  if edgeid < flex_edgeadr[f] or edgeid >= flex_edgeadr[f] + flex_edgenum[f] or flexedge_efcadr[edgeid] < 0:
    return
  edge = flex_edge[edgeid]
  i, j = flex_vertadr[f] + edge[0], flex_vertadr[f] + edge[1]
  axis, length = math.normalize_with_norm(vert_pos[w, j] - vert_pos[w, i])
  pos = length - flexedge_length0[edgeid]
  velocity = wp.dot(axis, xvel[w, j] - xvel[w, i])
  acceleration = wp.dot(axis, xacc[w, j] - xacc[w, i])
  z = wp.dot(axis, xlam[w, j] - xlam[w, i])
  dt = opt_timestep[w % opt_timestep.shape[0]]
  solref = eq_solref[w % eq_solref.shape[0], eqid]
  discrete = bool(False)
  if regularization:
    discrete = True
  kbi = constraint._contact_kbimp(opt_disableflags, dt, solref, eq_solimp[w % eq_solimp.shape[0], eqid], pos, discrete)
  if discrete:
    coeff = constraint_adjoint._discrete_coefficients(
      opt_disableflags, dt, solref, kbi[0], kbi[1], kbi[2], flexedge_invweight0[edgeid], False
    )
    D = coeff[0] * regularization[w, eqflexid, edgeid]
    phi_out[w, eqflexid, edgeid] = z * D * (acceleration + coeff[1] * kbi[2] * pos + coeff[2] * velocity)
  else:
    D = constraint._efc_D(flexedge_invweight0[edgeid], kbi[2])
    phi_out[w, eqflexid, edgeid] = z * D * (acceleration + kbi[0] * kbi[2] * pos + kbi[1] * velocity)


@wp.kernel(enable_backward=False)
def _equality_first_row(
  # Data in:
  nefc_in: wp.array[int],
  efc_type_in: wp.array2d[int],
  efc_id_in: wp.array2d[int],
  # Out:
  first_row_out: wp.array2d[int],
):
  """Each equality's first constraint row (efc_id_in.shape[1] if it has none)."""
  world, row = wp.tid()
  if row < nefc_in[world] and efc_type_in[world, row] == ConstraintType.EQUALITY:
    wp.atomic_min(first_row_out, world, efc_id_in[world, row], row)  # kernel_analyzer: ignore[atomic]


def _equality_first_rows(m: Model, d: Data) -> wp.array:
  """Each equality's first constraint row per world, as _equality_first_row finds it."""
  first_row = wp.full((d.nworld, m.neq), d.efc.id.shape[1], dtype=int)
  wp.launch(_equality_first_row, dim=d.efc.id.shape, inputs=[d.nefc, d.efc.type, d.efc.id], outputs=[first_row])
  return first_row


# Its own module: a function it calls directly would lose its adjoint in _edge_equality_contract's.
@wp.kernel(enable_backward=False, module="unique")
def _edge_equality_regularization(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_edgenum: wp.array[int],
  flex_edge: wp.array[wp.vec2i],
  flexedge_length0: wp.array[float],
  flexedge_invweight0: wp.array[float],
  eq_obj1id: wp.array[int],
  eq_solref: wp.array2d[wp.vec2],
  eq_solimp: wp.array2d[vec5],
  eq_flex_adr: wp.array[int],
  flexedge_efcadr: wp.array[int],
  # Data in:
  flexvert_xpos_in: wp.array2d[wp.vec3],
  efc_D_in: wp.array2d[float],
  # In:
  first_row: wp.array2d[int],
  # Out:
  regularization_out: wp.array3d[float],
):
  """regularize_constraint's factor on a discrete flex edge equality row: its D over the row's own.

  An equality's rows form a block, in flexedge_efcadr order, from its first row (first_row).
  """
  w, eqflexid, edgeid = wp.tid()
  regularization_out[w, eqflexid, edgeid] = 1.0
  eqid = eq_flex_adr[eqflexid]
  f = eq_obj1id[eqid]
  if flex_interp[f] != 0:
    return
  if edgeid < flex_edgeadr[f] or edgeid >= flex_edgeadr[f] + flex_edgenum[f] or flexedge_efcadr[edgeid] < 0:
    return
  base = first_row[w, eqid]
  if base >= efc_D_in.shape[1]:
    return
  row = base + flexedge_efcadr[edgeid]
  edge = flex_edge[edgeid]
  vector = flexvert_xpos_in[w, flex_vertadr[f] + edge[1]] - flexvert_xpos_in[w, flex_vertadr[f] + edge[0]]
  pos = wp.length(vector) - flexedge_length0[edgeid]
  dt = opt_timestep[w % opt_timestep.shape[0]]
  solref = eq_solref[w % eq_solref.shape[0], eqid]
  kbi = constraint._contact_kbimp(opt_disableflags, dt, solref, eq_solimp[w % eq_solimp.shape[0], eqid], pos, True)
  D = constraint_adjoint._discrete_coefficients(
    opt_disableflags, dt, solref, kbi[0], kbi[1], kbi[2], flexedge_invweight0[edgeid], False
  )[0]
  regularization_out[w, eqflexid, edgeid] = efc_D_in[w, row] / D


@wp.kernel(enable_backward=False)
def _interp_vertices_vjp(
  # Model:
  flex_interp: wp.array[int],
  flex_cellnum: wp.array[wp.vec3i],
  flex_nodeadr: wp.array[int],
  flex_vertcell: wp.array[int],
  flex_vert0: wp.array[wp.vec3],
  flex_vertflexid: wp.array[int],
  # In:
  vertex_bar: wp.array2d[wp.vec3],
  # Out:
  node_bar_out: wp.array2d[wp.vec3],
):
  world, vertex = wp.tid()
  f = flex_vertflexid[vertex]
  order = flex_interp[f]
  if order == 0:
    return
  cells = flex_cellnum[f]
  coord = wp.cw_mul(flex_vert0[vertex], wp.vec3(float(cells[0]), float(cells[1]), float(cells[2])))
  ci = wp.clamp(int(wp.floor(coord[0])), 0, cells[0] - 1)
  cj = wp.clamp(int(wp.floor(coord[1])), 0, cells[1] - 1)
  ck = wp.clamp(int(wp.floor(coord[2])), 0, cells[2] - 1)
  low, high = float(0.0), float(1.0)
  cell = flex_vertcell[vertex]
  if cell >= 0 and cell != (ci * cells[1] + cj) * cells[2] + ck:
    ci, cj, ck = cell // (cells[1] * cells[2]), (cell // cells[2]) % cells[1], cell % cells[2]
    low, high = -0.02, 1.02
  local = wp.vec3(
    wp.clamp(coord[0] - float(ci), low, high),
    wp.clamp(coord[1] - float(cj), low, high),
    wp.clamp(coord[2] - float(ck), low, high),
  )
  seed = vertex_bar[world, vertex]
  for corner in range(8):
    basis = support.eval_basis_trilinear(local, corner)
    if basis != 0.0:
      gi, gj, gk = ci + (corner >> 2), cj + ((corner >> 1) & 1), ck + (corner & 1)
      interior = order < 0 and gi > 0 and gi < cells[0] and gj > 0 and gj < cells[1] and gk > 0 and gk < cells[2]
      ix, iy, iz = wp.vec3i(0, cells[0], gi), wp.vec3i(0, cells[1], gj), wp.vec3i(0, cells[2], gk)
      sx, sy, sz = float(gi) / float(cells[0]), float(gj) / float(cells[1]), float(gk) / float(cells[2])
      wx, wy, wz = wp.vec3(1.0 - sx, sx, -1.0), wp.vec3(1.0 - sy, sy, -1.0), wp.vec3(1.0 - sz, sz, -1.0)
      start = 0 if interior else 2
      for a in range(start, 3):
        for b in range(start, 3):
          for c in range(start, 3):
            if not (interior and a == 2 and b == 2 and c == 2):
              weight = basis * wx[a] * wy[b] * wz[c] if interior else basis
              node = flex_nodeadr[f] + (ix[a] * (cells[1] + 1) + iy[b]) * (cells[2] + 1) + iz[c]
              wp.atomic_add(node_bar_out, world, node, weight * seed)  # kernel_analyzer: ignore[atomic]


def _interpolate_vertex_gradients(m, d, vertex_bar, node_bar):
  wp.launch(
    _interp_vertices_vjp,
    dim=(d.nworld, m.nflexvert),
    inputs=[m.flex_interp, m.flex_cellnum, m.flex_nodeadr, m.flex_vertcell, m.flex_vert0, m.flex_vertflexid, vertex_bar],
    outputs=[node_bar],
  )


@wp.func
def _polar_quat(deformation: wp.mat33) -> wp.quat:
  return support.mat33_to_quat_polar(deformation)


@wp.func_grad(_polar_quat)
def _polar_quat_grad(deformation: wp.mat33, seed: wp.quat):
  # Differentiate R.T F = F.T R at the selected proper polar rotation.
  # This avoids differentiating the iteration history or reconstructing a deformed rest shape.
  quat = _polar_quat(deformation)
  rotation = wp.quat_to_matrix(quat)
  stretch = wp.transpose(rotation) * deformation
  stretch = 0.5 * (stretch + wp.transpose(stretch))
  tangent = wp.quat_inverse(quat) * seed
  angular = 0.5 * wp.vec3(tangent[0], tangent[1], tangent[2])
  trace = stretch[0, 0] + stretch[1, 1] + stretch[2, 2]
  multiplier = wp.inverse(trace * wp.identity(n=3, dtype=float) - stretch) * angular
  wp.adjoint[deformation] += rotation * wp.skew(multiplier)


@wp.func
def _cell_nodes(
  order: int, cells: wp.vec3i, start: int, face_start: int, faces: wp.array2d[int], ci: int, cj: int, ck: int
) -> _vec8i:
  ids = _vec8i(-1)
  for i in range(8):
    if order > 0:
      ids[i] = start + ((ci + (i >> 2)) * (cells[1] + 1) + cj + ((i >> 1) & 1)) * (cells[2] + 1) + ck + (i & 1)
    elif i < 4:
      ids[i] = faces[face_start + ci, i]
  return ids


@wp.func
def _cell_quat(
  reference: wp.array[wp.vec3], positions: wp.array2d[wp.vec3], world: int, ids: _vec8i, normal_axis: int
) -> wp.quat:
  deformation = wp.mat33()
  if normal_axis < 0:
    for i in range(8):
      grad = 0.25 * wp.vec3(float(2 * (i >> 2) - 1), float(2 * ((i >> 1) & 1) - 1), float(2 * (i & 1) - 1))
      deformation += wp.outer(positions[world, ids[i]], grad)
    extent = reference[ids[7]] - reference[ids[0]]
    inverse_extent = wp.vec3(
      1.0 / extent[0] if extent[0] > MJ_MINVAL else 1.0,
      1.0 / extent[1] if extent[1] > MJ_MINVAL else 1.0,
      1.0 / extent[2] if extent[2] > MJ_MINVAL else 1.0,
    )
    deformation = deformation * wp.diag(inverse_extent)
  else:
    tangent0, tangent1 = wp.vec3(), wp.vec3()
    for i in range(4):
      tangent0 += positions[world, ids[i]] * (float(i >> 1) - 0.5)
      tangent1 += positions[world, ids[i]] * (float(i & 1) - 0.5)
    extent = reference[ids[3]] - reference[ids[0]]
    axis0, axis1 = (normal_axis + 1) % 3, (normal_axis + 2) % 3
    if extent[axis0] > MJ_MINVAL:
      tangent0 /= extent[axis0]
    if extent[axis1] > MJ_MINVAL:
      tangent1 /= extent[axis1]
    normal = wp.cross(tangent0, tangent1)
    if normal_axis == 0:
      deformation = wp.matrix_from_cols(normal, tangent0, tangent1)
    elif normal_axis == 1:
      deformation = wp.matrix_from_cols(tangent1, normal, tangent0)
    else:
      deformation = wp.matrix_from_cols(tangent0, tangent1, normal)
  return _polar_quat(deformation)


@wp.kernel
def _interp_rotations(
  # Model:
  flex_interp: wp.array[int],
  flex_cellnum: wp.array[wp.vec3i],
  flex_nodeadr: wp.array[int],
  flex_node0: wp.array[wp.vec3],
  eq_obj1id: wp.array[int],
  eq_data: wp.array2d[vec12],
  eq_flexstrain_adr: wp.array[int],
  flex_faceadr: wp.array[int],
  flex_cell_map: wp.array[wp.vec4i],
  flex_face_map: wp.array[wp.vec2i],
  flex_face: wp.array2d[int],
  # Data in:
  flexnode_xpos_in: wp.array2d[wp.vec3],
  # Out:
  rotations_out: wp.array2d[wp.quat],
):
  world, index = wp.tid()
  nc, ne = flex_cell_map.shape[0], eq_flexstrain_adr.shape[0]
  if index < nc:
    cell = flex_cell_map[index]
    f, ci, cj, ck = cell[0], cell[1], cell[2], cell[3]
  elif index < nc + ne:
    eq = eq_flexstrain_adr[index - nc]
    data = eq_data[world % eq_data.shape[0], eq]
    f, ci, cj, ck = int(eq_obj1id[eq]), int(data[0]), int(data[1]), int(data[2])
    if flex_interp[f] < 0:
      # The forward strain constraint reads face_quat[ci], with a global face index.
      face = flex_face_map[ci]
      f, ci = face[0], face[1]
  else:
    face = flex_face_map[index - nc - ne]
    f, ci, cj, ck = face[0], face[1], int(0), int(0)
  cells, order = flex_cellnum[f], flex_interp[f]
  ids = _cell_nodes(order, cells, flex_nodeadr[f], flex_faceadr[f], flex_face, ci, cj, ck)
  axis = int(-1)
  if order < 0:
    axis, _fixed, _q0, _q1, _ny, _nz = support.get_face_metadata(cells[0], cells[1], cells[2], ci, 1)
  rotations_out[world, index] = _cell_quat(flex_node0, flexnode_xpos_in, world, ids, axis)


@wp.func
def _interp_plastic_strain(
  # Data in:
  plastic_in: wp.array2d[float],
  # In:
  world: int,
  padr_base: int,
  order: int,
  cells: wp.vec3i,
  ci: int,
  cell_index: int,
) -> wp.mat33:
  """A cell's plastic strain as a symmetric matrix of the corotational frame (shells in-plane)."""
  if order < 0:
    padr = padr_base + 3 * cell_index
    axis = wp.where(ci < 2 * cells[1] * cells[2], 0, wp.where(ci < 2 * (cells[1] * cells[2] + cells[0] * cells[2]), 1, 2))
    a0, a1 = (axis + 1) % 3, (axis + 2) % 3
    strain = wp.mat33()
    strain[a0, a0] = plastic_in[world, padr + 0]
    strain[a1, a1] = plastic_in[world, padr + 1]
    strain[a0, a1] = 0.5 * plastic_in[world, padr + 2]
    strain[a1, a0] = 0.5 * plastic_in[world, padr + 2]
    return strain
  padr = padr_base + 6 * cell_index
  s3, s4, s5 = 0.5 * plastic_in[world, padr + 3], 0.5 * plastic_in[world, padr + 4], 0.5 * plastic_in[world, padr + 5]
  return wp.mat33(plastic_in[world, padr + 0], s3, s4, s3, plastic_in[world, padr + 1], s5, s4, s5, plastic_in[world, padr + 2])


@wp.kernel
def _interp_elasticity_contract(
  # Model:
  opt_disableflags: int,
  flex_interp: wp.array[int],
  flex_cellnum: wp.array[wp.vec3i],
  flex_nodeadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_node0: wp.array[wp.vec3],
  flex_stiffness: wp.array[float],
  flex_damping: wp.array[float],
  flex_faceadr: wp.array[int],
  flex_cell_map: wp.array[wp.vec4i],
  flex_face: wp.array2d[int],
  # Data in:
  plastic_in: wp.array2d[float],
  # In:
  positions: wp.array2d[wp.vec3],
  velocities: wp.array2d[wp.vec3],
  adjoints: wp.array2d[wp.vec3],
  rotations: wp.array2d[wp.quat],
  # Out:
  phi_out: wp.array3d[float],
):
  world, cellid, i = wp.tid()
  cell = flex_cell_map[cellid]
  f, ci, cj, ck = cell[0], cell[1], cell[2], cell[3]
  order, cells = flex_interp[f], flex_cellnum[f]
  count = 4 if order < 0 else 8
  if i >= count:
    return
  cell_index = ci if order < 0 else (ci * cells[1] + cj) * cells[2] + ck
  base = flex_stiffnessadr[f] + cell_index * (3 * count) * (3 * count)
  if flex_stiffnessadr[f] < 0 or (order > 0 and flex_stiffness[base] == 0.0):
    return
  ids = _cell_nodes(order, cells, flex_nodeadr[f], flex_faceadr[f], flex_face, ci, cj, ck)
  rotation = rotations[world, cellid]
  inverse = wp.quat_inverse(rotation)
  lam = wp.quat_rotate(inverse, adjoints[world, ids[i]])
  spring = not (opt_disableflags & DisableBit.SPRING)
  damper = not (opt_disableflags & DisableBit.DAMPER)
  # Plastic strains shift the reference displacements, as in passive._flex_passive_interp.
  strain = wp.mat33()
  if spring and flex_plasticadr[f] >= 0:
    strain = _interp_plastic_strain(plastic_in, world, flex_plasticadr[f], order, cells, ci, cell_index)
  value = float(0.0)
  for j in range(8):
    if j < count:
      motion = wp.vec3()
      if spring:
        motion = wp.quat_rotate(inverse, positions[world, ids[j]]) - flex_node0[ids[j]]
        motion -= strain @ (flex_node0[ids[j]] - flex_node0[ids[0]])
      if damper:
        motion += flex_damping[f] * wp.quat_rotate(inverse, velocities[world, ids[j]])
      for row in range(3):
        for col in range(3):
          value += lam[row] * flex_stiffness[base + (3 * i + row) * (3 * count) + 3 * j + col] * motion[col]
  # Interpolated stiffness stores the signed force matrix used by the forward.
  phi_out[world, cellid, i] = -value


@wp.kernel
def _interp_discrete_contract(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  flex_interp: wp.array[int],
  flex_cellnum: wp.array[wp.vec3i],
  flex_nodeadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_stiffness: wp.array[float],
  flex_damping: wp.array[float],
  flex_faceadr: wp.array[int],
  flex_cell_map: wp.array[wp.vec4i],
  flex_face: wp.array2d[int],
  # In:
  positions: wp.array2d[wp.vec3],
  velocities: wp.array2d[wp.vec3],
  adjoints: wp.array2d[wp.vec3],
  accelerations: wp.array2d[wp.vec3],
  rotations: wp.array2d[wp.quat],
  # Out:
  phi_out: wp.array3d[float],
):
  """The discrete metric's corotated cell stiffness term on one node of a cell.

  derivative._eff_flex_interp_stiff and _eff_flex_interp_mul add -(h^2 + h b) R K R' to the metric
  and h R K R' qvel to the shift, K the cell's stored (signed force) stiffness and R its rotation,
  so the residual gains -lam' R K R' ((h^2 + h b) qacc + h qvel).
  """
  world, cellid, i = wp.tid()
  cell = flex_cell_map[cellid]
  f, ci, cj, ck = cell[0], cell[1], cell[2], cell[3]
  order, cells = flex_interp[f], flex_cellnum[f]
  count = 4 if order < 0 else 8
  if i >= count:
    return
  cell_index = ci if order < 0 else (ci * cells[1] + cj) * cells[2] + ck
  base = flex_stiffnessadr[f] + cell_index * (3 * count) * (3 * count)
  if flex_stiffnessadr[f] < 0 or (order > 0 and flex_stiffness[base] == 0.0):
    return
  h = opt_timestep[world % opt_timestep.shape[0]]
  spring = not (opt_disableflags & DisableBit.SPRING)
  damper = not (opt_disableflags & DisableBit.DAMPER)
  scale_acc = wp.where(spring, h * h, 0.0) + wp.where(damper, h * wp.max(0.0, flex_damping[f]), 0.0)
  scale_vel = wp.where(spring, h, 0.0)
  ids = _cell_nodes(order, cells, flex_nodeadr[f], flex_faceadr[f], flex_face, ci, cj, ck)
  inverse = wp.quat_inverse(rotations[world, cellid])
  lam = wp.quat_rotate(inverse, adjoints[world, ids[i]])
  value = float(0.0)
  for j in range(8):
    if j < count:
      rate = wp.quat_rotate(inverse, scale_acc * accelerations[world, ids[j]] + scale_vel * velocities[world, ids[j]])
      for row in range(3):
        for col in range(3):
          value += lam[row] * flex_stiffness[base + (3 * i + row) * (3 * count) + 3 * j + col] * rate[col]
  phi_out[world, cellid, i] = -value


@wp.kernel
def _interp_strain_contract(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  body_invweight0: wp.array2d[wp.vec2],
  flex_interp: wp.array[int],
  flex_cellnum: wp.array[wp.vec3i],
  flex_nodeadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_nodebodyid: wp.array[int],
  flex_node0: wp.array[wp.vec3],
  flex_stiffness: wp.array[float],
  eq_obj1id: wp.array[int],
  eq_solref: wp.array2d[wp.vec2],
  eq_solimp: wp.array2d[vec5],
  eq_data: wp.array2d[vec12],
  eq_flexstrain_adr: wp.array[int],
  flex_faceadr: wp.array[int],
  flex_face: wp.array2d[int],
  # Data in:
  eq_active_in: wp.array2d[bool],
  # In:
  rotation_offset: int,
  regularization: wp.array3d[float],
  positions: wp.array2d[wp.vec3],
  velocities: wp.array2d[wp.vec3],
  adjoints: wp.array2d[wp.vec3],
  accelerations: wp.array2d[wp.vec3],
  rotations: wp.array2d[wp.quat],
  # Out:
  phi_out: wp.array3d[float],
):
  """The adjoint's work on a strain equality row's force, -z D (a - aref).

  Under the discrete integrator (regularization given) the row has the discrete D, times
  regularize_constraint's factor held fixed, and the discrete aref (_strain_regularization).
  """
  world, equality, mode = wp.tid()
  eq = eq_flexstrain_adr[equality]
  if not eq_active_in[world, eq]:
    return
  f = eq_obj1id[eq]
  data = eq_data[world % eq_data.shape[0], eq]
  ci, cj, ck = int(data[0]), int(data[1]), int(data[2])
  order, cells = flex_interp[f], flex_cellnum[f]
  count = 4 if order < 0 else 8
  cell = ci if order < 0 else (ci * cells[1] + cj) * cells[2] + ck
  base = flex_stiffnessadr[f] + cell * (3 * count) * (3 * count)
  if mode >= int(flex_stiffness[base]):
    return
  ids = _cell_nodes(order, cells, flex_nodeadr[f], flex_faceadr[f], flex_face, ci, cj, ck)
  rotation = rotations[world, rotation_offset + equality]
  inverse = wp.quat_inverse(rotation)
  position, velocity, acceleration, z, invweight = float(0.0), float(0.0), float(0.0), float(0.0), float(0.0)
  for i in range(8):
    if i < count:
      start = base + 1 + mode * (3 * count) + 3 * i
      eig = wp.vec3(flex_stiffness[start], flex_stiffness[start + 1], flex_stiffness[start + 2])
      direction = wp.quat_rotate(rotation, eig)
      position += wp.dot(eig, wp.quat_rotate(inverse, positions[world, ids[i]]) - flex_node0[ids[i]])
      velocity += wp.dot(direction, velocities[world, ids[i]])
      acceleration += wp.dot(direction, accelerations[world, ids[i]])
      z += wp.dot(direction, adjoints[world, ids[i]])
      invweight += body_invweight0[world % body_invweight0.shape[0], flex_nodebodyid[ids[i]]][0] / float(count)
  dt = opt_timestep[world % opt_timestep.shape[0]]
  solref = eq_solref[world % eq_solref.shape[0], eq]
  discrete = bool(False)
  if regularization:
    discrete = True
  kbi = constraint._contact_kbimp(opt_disableflags, dt, solref, eq_solimp[world % eq_solimp.shape[0], eq], position, discrete)
  if discrete:
    coeff = constraint_adjoint._discrete_coefficients(opt_disableflags, dt, solref, kbi[0], kbi[1], kbi[2], invweight, False)
    D = coeff[0] * regularization[world, equality, mode]
    phi_out[world, equality, mode] = z * D * (acceleration + coeff[1] * kbi[2] * position + coeff[2] * velocity)
  else:
    D = constraint._efc_D(invweight, kbi[2])
    phi_out[world, equality, mode] = z * D * (acceleration + kbi[0] * kbi[2] * position + kbi[1] * velocity)


# Its own module: a function it calls directly would lose its adjoint in _interp_strain_contract's.
@wp.kernel(enable_backward=False, module="unique")
def _strain_regularization(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  body_invweight0: wp.array2d[wp.vec2],
  flex_interp: wp.array[int],
  flex_cellnum: wp.array[wp.vec3i],
  flex_nodeadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_nodebodyid: wp.array[int],
  flex_stiffness: wp.array[float],
  eq_obj1id: wp.array[int],
  eq_solref: wp.array2d[wp.vec2],
  eq_solimp: wp.array2d[vec5],
  eq_data: wp.array2d[vec12],
  eq_flexstrain_adr: wp.array[int],
  flex_faceadr: wp.array[int],
  flex_face: wp.array2d[int],
  # Data in:
  efc_pos_in: wp.array2d[float],
  efc_D_in: wp.array2d[float],
  # In:
  first_row: wp.array2d[int],
  # Out:
  regularization_out: wp.array3d[float],
):
  """regularize_constraint's factor on a discrete strain equality row: its D over the row's own.

  An equality's rows, one per strain mode, form a block from its first row (first_row).
  """
  world, equality, mode = wp.tid()
  regularization_out[world, equality, mode] = 1.0
  eq = eq_flexstrain_adr[equality]
  f = eq_obj1id[eq]
  data = eq_data[world % eq_data.shape[0], eq]
  ci, cj, ck = int(data[0]), int(data[1]), int(data[2])
  order, cells = flex_interp[f], flex_cellnum[f]
  count = 4 if order < 0 else 8
  cell = ci if order < 0 else (ci * cells[1] + cj) * cells[2] + ck
  base = flex_stiffnessadr[f] + cell * (3 * count) * (3 * count)
  if mode >= int(flex_stiffness[base]):
    return
  first = first_row[world, eq]
  if first >= efc_D_in.shape[1]:
    return
  row = first + mode
  ids = _cell_nodes(order, cells, flex_nodeadr[f], flex_faceadr[f], flex_face, ci, cj, ck)
  invweight = float(0.0)
  for i in range(8):
    if i < count:
      invweight += body_invweight0[world % body_invweight0.shape[0], flex_nodebodyid[ids[i]]][0] / float(count)
  dt = opt_timestep[world % opt_timestep.shape[0]]
  solref = eq_solref[world % eq_solref.shape[0], eq]
  kbi = constraint._contact_kbimp(
    opt_disableflags, dt, solref, eq_solimp[world % eq_solimp.shape[0], eq], efc_pos_in[world, row], True
  )
  D = constraint_adjoint._discrete_coefficients(opt_disableflags, dt, solref, kbi[0], kbi[1], kbi[2], invweight, False)[0]
  regularization_out[world, equality, mode] = efc_D_in[world, row] / D


@wp.kernel
def _interp_bending_contract(
  # Model:
  opt_disableflags: int,
  flex_bendingadr: wp.array[int],
  flex_bending: wp.array[float],
  flex_faceadr: wp.array[int],
  flex_bend_interp_map: wp.array[wp.vec2i],
  flex_face: wp.array2d[int],
  # In:
  rotation_offset: int,
  positions: wp.array2d[wp.vec3],
  velocities: wp.array2d[wp.vec3],
  adjoints: wp.array2d[wp.vec3],
  rotations: wp.array2d[wp.quat],
  # Out:
  phi_out: wp.array2d[float],
):
  world, edge = wp.tid()
  if opt_disableflags & DisableBit.SPRING:
    return
  mapping = flex_bend_interp_map[edge]
  base = flex_bendingadr[mapping[0]] + 1 + 10 * mapping[1]
  stiffness = flex_bending[base + 6]
  if stiffness <= 0.0:
    return
  fa = flex_faceadr[mapping[0]] + int(flex_bending[base])
  fb = flex_faceadr[mapping[0]] + int(flex_bending[base + 1])
  qa, qb = wp.quat(rotations[world, rotation_offset + fa]), wp.quat(rotations[world, rotation_offset + fb])
  if wp.dot(qa, qb) < 0.0:
    qb = -qb
  average = wp.normalize(qa + qb)
  ca = wp.vec2(flex_bending[base + 2], flex_bending[base + 3])
  cb = wp.vec2(flex_bending[base + 4], flex_bending[base + 5])
  a0, a1, b0, b1 = wp.vec3(), wp.vec3(), wp.vec3(), wp.vec3()
  for i in range(4):
    a = positions[world, flex_face[fa, i]]
    b = positions[world, flex_face[fb, i]]
    u, v = i >> 1, i & 1
    a0 += a * support.dphi2D(ca[0], u, ca[1], v, 1, 0)
    a1 += a * support.dphi2D(ca[0], u, ca[1], v, 1, 1)
    b0 += b * support.dphi2D(cb[0], u, cb[1], v, 1, 0)
    b1 += b * support.dphi2D(cb[0], u, cb[1], v, 1, 1)
  na, la = math.normalize_with_norm(wp.cross(a0, a1))
  nb, lb = math.normalize_with_norm(wp.cross(b0, b1))
  if la < MJ_MINVAL or lb < MJ_MINVAL:
    return
  reference = wp.vec3(flex_bending[base + 7], flex_bending[base + 8], flex_bending[base + 9])
  residual = na - nb - wp.quat_rotate(average, reference)
  wa = (residual - na * wp.dot(na, residual)) / la
  wb = (residual - nb * wp.dot(nb, residual)) / lb
  value = float(0.0)
  for i in range(4):
    u, v = i >> 1, i & 1
    force_a = wp.cross(wa, a1) * support.dphi2D(ca[0], u, ca[1], v, 1, 0) - wp.cross(wa, a0) * support.dphi2D(
      ca[0], u, ca[1], v, 1, 1
    )
    force_b = wp.cross(wb, b1) * support.dphi2D(cb[0], u, cb[1], v, 1, 0) - wp.cross(wb, b0) * support.dphi2D(
      cb[0], u, cb[1], v, 1, 1
    )
    value -= stiffness * wp.dot(force_a, adjoints[world, flex_face[fa, i]])
    value += stiffness * wp.dot(force_b, adjoints[world, flex_face[fb, i]])
  phi_out[world, edge] = value


def _interp_backward(
  m, d, velocity, acceleration, adjoint, position_bar, velocity_bar, acceleration_bar, adjoint_bar, plastic_grad
):
  """Accumulates node and material cotangents, including the rotation of every cell."""
  nc, ne, nf = m.flex_cell_map.size, m.eq_flexstrain_adr.size, m.flex_face_map.size
  rotations = wp.empty((d.nworld, nc + ne + nf), dtype=wp.quat)
  rotation_bar = wp.zeros_like(rotations)
  rotation_names = (
    "flex_interp",
    "flex_cellnum",
    "flex_nodeadr",
    "flex_node0",
    "eq_obj1id",
    "eq_data",
    "eq_flexstrain_adr",
    "flex_faceadr",
    "flex_cell_map",
    "flex_face_map",
    "flex_face",
  )
  rotation_inputs = [getattr(m, name) for name in rotation_names] + [d.flexnode_xpos]
  wp.launch(_interp_rotations, dim=rotations.shape, inputs=rotation_inputs, outputs=[rotations])

  def launch(kernel, dim, names, extra=(), with_acceleration=False):
    parameters = ("flex_stiffness", "flex_damping", "flex_bending", "eq_solref", "eq_solimp")
    pairs = []
    for name in names:
      value = diff.get(m, name)
      pairs.append((value, value.grad if name in parameters else None))
    pairs += list(extra) + [(d.flexnode_xpos, position_bar), (velocity, velocity_bar), (adjoint, adjoint_bar)]
    if with_acceleration:
      pairs.append((acceleration, acceleration_bar))
    pairs.append((rotations, rotation_bar))
    phi = wp.empty(dim, dtype=float)
    adjoint_util._launch_vjp(kernel, dim, pairs, [phi], [wp.full(dim, -1.0)])

  launch(
    _interp_elasticity_contract,
    (d.nworld, nc, 8),
    (
      "opt.disableflags",
      "flex_interp",
      "flex_cellnum",
      "flex_nodeadr",
      "flex_stiffnessadr",
      "flex_plasticadr",
      "flex_node0",
      "flex_stiffness",
      "flex_damping",
      "flex_faceadr",
      "flex_cell_map",
      "flex_face",
    ),
    ((d.plastic, plastic_grad),),
  )
  if m.opt.integrator == IntegratorType.DISCRETE:
    launch(
      _interp_discrete_contract,
      (d.nworld, nc, 8),
      (
        "opt.timestep",
        "opt.disableflags",
        "flex_interp",
        "flex_cellnum",
        "flex_nodeadr",
        "flex_stiffnessadr",
        "flex_stiffness",
        "flex_damping",
        "flex_faceadr",
        "flex_cell_map",
        "flex_face",
      ),
      with_acceleration=True,
    )
  launch(
    _interp_bending_contract,
    (d.nworld, m.nflexbend_interp),
    ("opt.disableflags", "flex_bendingadr", "flex_bending", "flex_faceadr", "flex_bend_interp_map", "flex_face"),
    ((nc + ne, None),),
  )
  if not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.EQUALITY)):
    names = (
      "opt.timestep",
      "opt.disableflags",
      "body_invweight0",
      "flex_interp",
      "flex_cellnum",
      "flex_nodeadr",
      "flex_stiffnessadr",
      "flex_nodebodyid",
      "flex_node0",
      "flex_stiffness",
      "eq_obj1id",
      "eq_solref",
      "eq_solimp",
      "eq_data",
      "eq_flexstrain_adr",
      "flex_faceadr",
      "flex_face",
    )
    regularization = None
    if m.opt.integrator == IntegratorType.DISCRETE:
      regularization = wp.empty((d.nworld, ne, 24), dtype=float)
      wp.launch(
        _strain_regularization,
        dim=regularization.shape,
        inputs=[diff.get(m, name) for name in names if name != "flex_node0"] + [d.efc.pos, d.efc.D, _equality_first_rows(m, d)],
        outputs=[regularization],
      )
    launch(
      _interp_strain_contract,
      (d.nworld, ne, 24),
      names,
      ((d.eq_active, None), (nc, None), (regularization, None)),
      with_acceleration=True,
    )
  pairs = [(value, None) for value in rotation_inputs[:-1]] + [(d.flexnode_xpos, position_bar)]
  adjoint_util._launch_vjp(_interp_rotations, rotations.shape, pairs, [rotations], [rotation_bar])


@event_scope
def backward(m: Model, d: Data, lam: wp.array, bc: BackwardContext):
  """Adds flex force and edge-equality contributions to step input and parameter gradients."""
  xvel, xacc, xlam = _gather_motion(m, d, lam)
  xpos_grad, xvel_grad, xacc_grad, xlam_grad = [wp.zeros_like(xvel) for _ in range(4)]
  gradients = _kinematic_grads(d)
  # Plastic strains and bends shift the stretch and bending references.
  flex_plastic_grad = wp.zeros_like(d.plastic)

  def launch(kernel, dim, names, extra=()):
    parameters = PARAMETER_FIELDS + ("eq_solref", "eq_solimp")
    pairs = []
    for name in names:
      value = diff.get(m, name)
      pairs.append((value, value.grad if name in parameters else None))
    pairs += list(extra)
    pairs += [(d.flexvert_xpos, xpos_grad), (xvel, xvel_grad), (xlam, xlam_grad)]
    if kernel is _edge_equality_contract or kernel is _discrete_stretch_contract or kernel is _discrete_bend_contract:
      pairs.append((xacc, xacc_grad))
    phi = wp.empty(dim, dtype=float)
    seed = wp.full(dim, -1.0, dtype=float)
    adjoint_util._launch_vjp(kernel, dim, pairs, [phi], [seed])

  launch(
    _stretch_contract,
    (d.nworld, m.nflexelem),
    (
      "opt.timestep",
      "opt.disableflags",
      "flex_dim",
      "flex_interp",
      "flex_vertadr",
      "flex_edgeadr",
      "flex_elemadr",
      "flex_elemdataadr",
      "flex_stiffnessadr",
      "flex_elemedgeadr",
      "flex_plasticadr",
      "flex_plasticmode",
      "flex_elem",
      "flex_elemedge",
      "flexedge_length0",
      "flex_stiffness",
      "flex_damping",
      "flexedge_J_rownnz",
      "flex_elemflexid",
    ),
    ((d.plastic, flex_plastic_grad),),
  )
  if m.opt.integrator == IntegratorType.DISCRETE:
    launch(
      _discrete_stretch_contract,
      (d.nworld, m.nflexelem),
      (
        "opt.timestep",
        "opt.disableflags",
        "flex_dim",
        "flex_interp",
        "flex_vertadr",
        "flex_edgeadr",
        "flex_elemadr",
        "flex_elemdataadr",
        "flex_stiffnessadr",
        "flex_elemedgeadr",
        "flex_plasticadr",
        "flex_plasticmode",
        "flex_edge",
        "flex_elem",
        "flex_elemedge",
        "flexedge_length0",
        "flex_stiffness",
        "flex_damping",
        "flex_rigid",
        "flex_elemflexid",
      ),
      ((d.plastic, flex_plastic_grad),),
    )
    launch(
      _discrete_bend_contract,
      (d.nworld, m.nflexedge),
      (
        "opt.timestep",
        "opt.disableflags",
        "flex_dim",
        "flex_interp",
        "flex_vertadr",
        "flex_edgeadr",
        "flex_bendingadr",
        "flex_edge",
        "flex_edgeflap",
        "flex_bending",
        "flex_damping",
        "flex_rigid",
        "flex_edgeflexid",
      ),
    )
  launch(
    _bend_contract,
    (d.nworld, m.nflexedge),
    (
      "opt.disableflags",
      "flex_dim",
      "flex_interp",
      "flex_vertadr",
      "flex_edgeadr",
      "flex_elemnum",
      "flex_bendingadr",
      "flex_plasticadr",
      "flex_plasticmode",
      "flex_edge",
      "flex_edgeflap",
      "flex_bending",
      "flex_damping",
      "flex_edgeflexid",
    ),
    ((d.plastic, flex_plastic_grad),),
  )
  launch(
    _edge_force_contract,
    (d.nworld, m.nflexedge),
    (
      "opt.disableflags",
      "flex_interp",
      "flex_vertadr",
      "flex_edge",
      "flexedge_length0",
      "flex_edgestiffness",
      "flex_edgedamping",
      "flexedge_rigid",
      "flexedge_J_rownnz",
      "flex_edgeflexid",
    ),
  )
  if d.njmax and not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.EQUALITY)):
    names = (
      "opt.timestep",
      "opt.disableflags",
      "flex_interp",
      "flex_vertadr",
      "flex_edgeadr",
      "flex_edgenum",
      "flex_edge",
      "flexedge_length0",
      "flexedge_invweight0",
      "eq_obj1id",
      "eq_solref",
      "eq_solimp",
      "eq_flex_adr",
      "flexedge_efcadr",
    )
    regularization = None
    if m.opt.integrator == IntegratorType.DISCRETE:
      dim = (d.nworld, m.eq_flex_adr.size, m.nflexedge)
      regularization = wp.empty(dim, dtype=float)
      wp.launch(
        _edge_equality_regularization,
        dim=dim,
        inputs=[diff.get(m, name) for name in names] + [d.flexvert_xpos, d.efc.D, _equality_first_rows(m, d)],
        outputs=[regularization],
      )
    launch(
      _edge_equality_contract,
      (d.nworld, m.eq_flex_adr.size, m.nflexedge),
      names,
      ((d.eq_active, None), (regularization, None)),
    )
  if m.nflexrodhinge:
    names = (
      "opt.timestep",
      "opt.disableflags",
      "qpos0",
      "jnt_qposadr",
      "jnt_dofadr",
      "flex_vertadr",
      "flex_bendingadr",
      "flex_plasticadr",
      "flex_vertbodyid",
      "flex_bending",
      "flex_damping",
      "flex_rod_is_chain",
      "flex_rod_root_clamped",
      "flex_rod_tail_clamped",
      "flex_rod_hingeadr",
      "flex_rod_edgeadr",
      "flex_rod_edgenum",
      "flex_rodedge_vert",
      "flex_rodedge_jnt",
    )
    pairs = [(diff.get(m, name), diff.get(m, name).grad if name in PARAMETER_FIELDS else None) for name in names]
    # Twist angles and rates enter directly; the director state through the reference frames, and
    # clamped ends' directors turn with their bodies.
    plastic_grad = _scratch(bc, "rod_plastic_grad", d.plastic.shape, float)
    xquat_grad = _scratch(bc, "rod_xquat_grad", d.xquat.shape, wp.quat)
    pairs += [(d.qpos, bc.adj_qpos), (d.qvel, bc.adj_qvel), (d.plastic, plastic_grad), (d.qacc, None), (d.xquat, xquat_grad)]
    pairs += [
      (value, None)
      for value in (
        d.flex_rod_ref_ok,
        d.flex_rod_frame0_loc,
        d.flex_rod_frame0_ref,
        d.flex_rod_tail_loc,
        d.flex_rodhinge_om0,
      )
    ]
    # Clamped ends' bodies turn under the twist torques.
    bodies = (d.nworld, m.nbody)
    body_vel, body_lam = _scratch(bc, "rod_body_vel", bodies, wp.vec3), _scratch(bc, "rod_body_lam", bodies, wp.vec3)
    body_inputs = [m.body_weldid, m.body_dofnum, m.body_dofadr, m.dof_parentid, d.qvel, d.cdof, lam]
    wp.launch(_body_angular_motion, dim=bodies, inputs=body_inputs, outputs=[body_vel, body_lam])
    body_vel_grad = _scratch(bc, "rod_body_vel_bar", bodies, wp.vec3)
    body_lam_grad = _scratch(bc, "rod_body_lam_bar", bodies, wp.vec3)
    pairs += [(d.flexvert_xpos, xpos_grad), (xvel, xvel_grad), (xlam, xlam_grad), (xacc, xacc_grad)]
    pairs += [(body_vel, body_vel_grad), (body_lam, body_lam_grad), (lam, None)]
    pairs += [(m.opt.integrator == IntegratorType.DISCRETE, None)]
    # The chain's carried state (see _rod_contract) and its cotangents.
    edges, flexes = (d.nworld, m.nflexrodedge), (d.nworld, m.nflex)
    for i, dtype in enumerate((wp.vec3, wp.vec3, wp.vec3, wp.vec3, float, int, float, wp.vec3)):
      scratch = _scratch(bc, f"rod_edge{i}", edges, dtype)
      pairs.append((scratch, None if dtype is int else _scratch(bc, f"rod_edge{i}_bar", edges, dtype)))
    phi = _scratch(bc, "rod_phi", flexes, float)
    # The reverse replay skips array stores: fill the scratch with a forward launch first. phi is
    # lam . qfrc, where the contractions above are -lam . qfrc, hence the opposite seed.
    wp.launch(_rod_contract, dim=flexes, inputs=[value for value, _ in pairs], outputs=[phi])
    adjoint_util._launch_vjp(_rod_contract, flexes, pairs, [phi], [_scratch(bc, "rod_seed", flexes, float, 1.0)])
    # A direct cotangent of the input state, which input writeback subtracts residuals from.
    wp.launch(adjoint_util._sub_cols, dim=plastic_grad.shape, inputs=[bc.res_plastic, plastic_grad], outputs=[bc.res_plastic])
    wp.launch(
      _body_angular_motion_vjp,
      dim=(d.nworld, m.nbody),
      inputs=body_inputs + [body_vel_grad, body_lam_grad],
      outputs=[bc.adj_qvel, gradients[2]],
    )
    wp.launch(_xquat_vjp, dim=(d.nworld, m.nbody), inputs=[d.xquat, d.xiquat, xquat_grad], outputs=[gradients[1]])
  _scatter_points(
    m, d, xpos_grad, gradients, xvel_grad, bc.adj_qvel, lam=lam, acceleration_bar=xacc_grad, adjoint_bar=xlam_grad
  )
  if m.nflexnode:
    velocity, acceleration, adjoint = _gather_motion(m, d, lam, nodes=True)
    position_bar, velocity_bar, acceleration_bar, adjoint_bar = [wp.zeros_like(velocity) for _ in range(4)]
    _interp_backward(
      m, d, velocity, acceleration, adjoint, position_bar, velocity_bar, acceleration_bar, adjoint_bar, flex_plastic_grad
    )
    _scatter_points(
      m,
      d,
      position_bar,
      gradients,
      velocity_bar,
      bc.adj_qvel,
      lam=lam,
      acceleration_bar=acceleration_bar,
      adjoint_bar=adjoint_bar,
      nodes=True,
    )
  # The plastic references' cotangent, a residual of the input state.
  wp.launch(
    adjoint_util._sub_cols, dim=flex_plastic_grad.shape, inputs=[bc.res_plastic, flex_plastic_grad], outputs=[bc.res_plastic]
  )
  _project_kinematics(m, d, gradients, bc.adj_qpos, bc)
