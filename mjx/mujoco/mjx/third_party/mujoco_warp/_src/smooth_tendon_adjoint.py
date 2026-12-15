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
"""VJPs for tendon geometry, wrapping, and passive forces."""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import adjoint_util
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import smooth
from mujoco.mjx.third_party.mujoco_warp._src import smooth_kinematics_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import util_misc
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MAXVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import IntegratorType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import TendonType
from mujoco.mjx.third_party.mujoco_warp._src.types import WrapType
from mujoco.mjx.third_party.mujoco_warp._src.warp_util import cache_kernel

# Adjoint reductions use unordered atomics; deterministic backward execution is deferred.
wp.set_module_options({"enable_backward": True})


@wp.func_grad(util_misc.wrap_inside)
def _wrap_inside_vjp(end: wp.vec4, radius: float, length_bar: float, point0_bar: wp.vec2, point1_bar: wp.vec2):
  # At the contact point p=r*u(theta), the tangential component of the two segment
  # directions vanishes. Differentiate that stationarity equation, not the Newton iterations.
  length, point, _, converged = util_misc._wrap_inside(end, radius)
  if length < 0.0:
    return
  a, b = wp.vec2(end[0], end[1]), wp.vec2(end[2], end[3])
  u = point / radius
  t = wp.vec2(-u[1], u[0])
  da, la = math.normalize_with_norm(point - a)
  db, lb = math.normalize_with_norm(point - b)
  ha = (t - da * wp.dot(da, t)) / wp.max(la, MJ_MINVAL)
  hb = (t - db * wp.dot(db, t)) / wp.max(lb, MJ_MINVAL)
  curvature = radius * wp.dot(t, ha + hb) - wp.dot(u, da + db)
  point_bar = point0_bar + point1_bar
  if not converged:
    # The forward numerical fallback is the normalized mean of the endpoints.
    mean, norm = math.normalize_with_norm(a + b)
    grad = radius * (point_bar - mean * wp.dot(mean, point_bar)) / wp.max(norm, MJ_MINVAL)
    wp.adjoint[end] += wp.vec4(grad[0], grad[1], grad[0], grad[1])
    wp.adjoint[radius] += wp.dot(mean, point_bar)
  else:
    theta_bar = radius * wp.dot(t, point_bar) / curvature
    ga, gb = theta_bar * ha, theta_bar * hb
    wp.adjoint[end] += wp.vec4(ga[0], ga[1], gb[0], gb[1])
    wp.adjoint[radius] += wp.dot(u, point_bar) - theta_bar * wp.dot(u, ha + hb)


@wp.func
def _wrap_contract(
  # In:
  a: wp.vec3,
  b: wp.vec3,
  pos: wp.vec3,
  quat: wp.quat,
  radius: float,
  kind: int,
  side: wp.vec3,
  length_bar: float,
  point0_bar: wp.vec3,
  point1_bar: wp.vec3,
):
  length, point0, point1 = util_misc.wrap(a, b, pos, math.quat_to_mat(quat), radius, kind, side)
  return length_bar * length + wp.dot(point0_bar, point0) + wp.dot(point1_bar, point1)


@wp.func
def _spool_contract(
  # In:
  a: wp.vec3,
  b: wp.vec3,
  pos: wp.vec3,
  quat: wp.quat,
  radius: float,
  wind: float,
  length_bar: float,
  point0_bar: wp.vec3,
  point1_bar: wp.vec3,
):
  # The predicted winding only selects the branch of the winding angle.
  length, point0, point1 = util_misc.wrap_spool(a, b, pos, math.quat_to_mat(quat), radius, wind)
  return length_bar * length + wp.dot(point0_bar, point0) + wp.dot(point1_bar, point1)


@wp.func
def _spool_wind(
  # Model:
  qpos0: wp.array2d[float],
  body_jntnum: wp.array[int],
  body_jntadr: wp.array[int],
  jnt_qposadr: wp.array[int],
  # Data in:
  qpos_in: wp.array2d[float],
  xaxis_in: wp.array2d[wp.vec3],
  # In:
  worldid: int,
  body: int,
  mat: wp.mat33,
  prm: float,
) -> float:
  """The winding angle the spool's hinge predicts, as smooth._spatial_geom_tendon takes it."""
  jntid = body_jntadr[body] + body_jntnum[body] - 1
  sgn = wp.where(wp.dot(xaxis_in[worldid, jntid], mat[:, 2]) < 0.0, -1.0, 1.0)
  qadr = jnt_qposadr[jntid]
  return -sgn * (prm + (qpos_in[worldid, qadr] - qpos0[worldid % qpos0.shape[0], qadr]))


@wp.func
def _segment_contract(
  # In:
  a: wp.vec3,
  b: wp.vec3,
  com0: wp.vec3,
  com1: wp.vec3,
  motion0: wp.spatial_vector,
  motion1: wp.spatial_vector,
  length_bar: float,
):
  direction, length = math.normalize_with_norm(b - a)
  if length < MJ_MINVAL:
    direction = wp.vec3(1.0, 0.0, 0.0)
  v0 = wp.spatial_bottom(motion0) + wp.cross(wp.spatial_top(motion0), a - com0)
  v1 = wp.spatial_bottom(motion1) + wp.cross(wp.spatial_top(motion1), b - com1)
  return length_bar * length + wp.dot(direction, v1 - v0)


@wp.func
def _body_motion(
  # Model:
  dof_bodyid: wp.array[int],
  ten_J_colind: wp.array[int],
  body_subtreenum: wp.array[int],
  # Data in:
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  jacobian_bar: wp.array2d[float],
  worldid: int,
  body: int,
  start: int,
  count: int,
):
  motion = wp.spatial_vector()
  for k in range(start, start + count):
    dof = ten_J_colind[k]
    ancestor = dof_bodyid[dof]
    if body >= ancestor and body < ancestor + body_subtreenum[ancestor]:
      motion += jacobian_bar[worldid, k] * cdof_in[worldid, dof]
  return motion


@wp.func
def _segment_vjp(
  # Model:
  body_rootid: wp.array[int],
  dof_bodyid: wp.array[int],
  ten_J_colind: wp.array[int],
  body_subtreenum: wp.array[int],
  # Data in:
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  jacobian_bar: wp.array2d[float],
  worldid: int,
  body0: int,
  body1: int,
  start: int,
  count: int,
  a: wp.vec3,
  b: wp.vec3,
  length_bar: float,
  scale: float,
  # Out:
  adj_com_out: wp.array2d[wp.vec3],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
):
  motion0, motion1 = wp.spatial_vector(), wp.spatial_vector()
  root0 = body_rootid[body0]
  root1 = body_rootid[body1]
  if body0 != body1:
    motion0 = _body_motion(dof_bodyid, ten_J_colind, body_subtreenum, cdof_in, jacobian_bar, worldid, body0, start, count)
    motion1 = _body_motion(dof_bodyid, ten_J_colind, body_subtreenum, cdof_in, jacobian_bar, worldid, body1, start, count)
  grads = wp.grad(_segment_contract)(
    a, b, subtree_com_in[worldid, root0], subtree_com_in[worldid, root1], scale * motion0, scale * motion1, scale * length_bar
  )
  if body0 != body1:
    wp.atomic_add(adj_com_out, worldid, root0, grads[2])
    wp.atomic_add(adj_com_out, worldid, root1, grads[3])
    for k in range(start, start + count):
      dof = ten_J_colind[k]
      ancestor = dof_bodyid[dof]
      value = wp.spatial_vector()
      if body0 >= ancestor and body0 < ancestor + body_subtreenum[ancestor]:
        value += grads[4]
      if body1 >= ancestor and body1 < ancestor + body_subtreenum[ancestor]:
        value += grads[5]
      wp.atomic_add(adj_cdof_out, worldid, dof, scale * jacobian_bar[worldid, k] * value)
  return grads[0], grads[1]


@wp.func
def _point_vjp(
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  # In:
  worldid: int,
  body: int,
  point: wp.vec3,
  force: wp.vec3,
  torque: wp.vec3,
  # Out:
  adj_pos_out: wp.array2d[wp.vec3],
  adj_quat_out: wp.array2d[wp.quat],
):
  moment = torque + wp.cross(point - xipos_in[worldid, body], force)
  wp.atomic_add(adj_pos_out, worldid, body, force)
  wp.atomic_add(adj_quat_out, worldid, body, smooth_kinematics_adjoint._mocap_quat_vjp(xiquat_in[worldid, body], moment))


@wp.kernel(enable_backward=False)
def _fixed_vjp(
  # Model:
  jnt_qposadr: wp.array[int],
  wrap_objid: wp.array[int],
  wrap_prm: wp.array2d[float],
  tendon_jnt_adr: wp.array[int],
  wrap_jnt_adr: wp.array[int],
  # In:
  length_bar: wp.array2d[float],
  # Out:
  res_qpos_out: wp.array2d[float],
):
  worldid, element = wp.tid()
  wrap = wrap_jnt_adr[element]
  wp.atomic_add(
    res_qpos_out,
    worldid,
    jnt_qposadr[wrap_objid[wrap]],
    wrap_prm[worldid % wrap_prm.shape[0], wrap] * length_bar[worldid, tendon_jnt_adr[element]],
  )  # kernel_analyzer: ignore[atomic]


@cache_kernel
def _spatial_vjp(wrapped: bool):
  # Backward stays on: the kernel calls the wraps it also reverses with wp.grad.
  @wp.kernel(module="unique")
  def kernel(
    # Model:
    qpos0: wp.array2d[float],
    body_rootid: wp.array[int],
    body_jntnum: wp.array[int],
    body_jntadr: wp.array[int],
    jnt_qposadr: wp.array[int],
    dof_bodyid: wp.array[int],
    geom_bodyid: wp.array[int],
    geom_size: wp.array2d[wp.vec3],
    site_bodyid: wp.array[int],
    tendon_adr: wp.array[int],
    ten_J_rownnz: wp.array[int],
    ten_J_rowadr: wp.array[int],
    ten_J_colind: wp.array[int],
    wrap_type: wp.array[int],
    wrap_objid: wp.array[int],
    wrap_prm: wp.array2d[float],
    body_subtreenum: wp.array[int],
    wrap_pulley_scale: wp.array[float],
    # Data in:
    qpos_in: wp.array2d[float],
    xaxis_in: wp.array2d[wp.vec3],
    xipos_in: wp.array2d[wp.vec3],
    xiquat_in: wp.array2d[wp.quat],
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    site_xpos_in: wp.array2d[wp.vec3],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    wrap_adr: wp.array[int],
    length_bar: wp.array2d[float],
    jacobian_bar: wp.array2d[float],
    # Out:
    adj_pos_out: wp.array2d[wp.vec3],
    adj_quat_out: wp.array2d[wp.quat],
    adj_com_out: wp.array2d[wp.vec3],
    adj_cdof_out: wp.array2d[wp.spatial_vector],
  ):
    worldid, element = wp.tid()
    adr = wrap_adr[element]
    if wp.static(wrapped):
      # Geoms next to geoms form wrapping chains (_chain_vjp).
      type_prev, type_next = wrap_type[adr - 1], wrap_type[adr + 1]
      if type_prev == WrapType.SPHERE or type_prev == WrapType.CYLINDER or type_prev == WrapType.SPOOL:
        return
      if type_next == WrapType.SPHERE or type_next == WrapType.CYLINDER:
        return
    tendon = tendon_adr[element]
    start = ten_J_rowadr[tendon]
    count = ten_J_rownnz[tendon]
    scale = wrap_pulley_scale[adr]
    site0 = wrap_objid[adr - 1] if wp.static(wrapped) else wrap_objid[adr]
    site1 = wrap_objid[adr + 1]
    body0 = site_bodyid[site0]
    body1 = site_bodyid[site1]
    a = site_xpos_in[worldid, site0]
    b = site_xpos_in[worldid, site1]
    lb = length_bar[worldid, tendon]
    length = float(-1.0)
    c0, c1, side, pos = wp.vec3(), wp.vec3(), wp.vec3(MJ_MAXVAL), wp.vec3()
    quat, radius, geom, sideid, wind = wp.quat(), float(0.0), int(0), int(-1), float(0.0)
    spool = bool(False)
    if wp.static(wrapped):
      geom = wrap_objid[adr]
      pos = geom_xpos_in[worldid, geom]
      quat = geom_xquat_in[worldid, geom]
      radius = geom_size[worldid % geom_size.shape[0], geom][0]
      mat = math.quat_to_mat(quat)
      spool = wrap_type[adr] == WrapType.SPOOL
      if spool:
        prm = wrap_prm[worldid % wrap_prm.shape[0], adr]
        wind = _spool_wind(
          qpos0, body_jntnum, body_jntadr, jnt_qposadr, qpos_in, xaxis_in, worldid, geom_bodyid[geom], mat, prm
        )
        length, c0, c1 = util_misc.wrap_spool(a, b, pos, mat, radius, wind)
      else:
        sideid = int(wp.round(wrap_prm[worldid % wrap_prm.shape[0], adr]))
        if sideid >= 0:
          side = site_xpos_in[worldid, sideid]
        length, c0, c1 = util_misc.wrap(a, b, pos, mat, radius, wrap_type[adr], side)
    if length < 0.0:
      ga, gb = _segment_vjp(
        body_rootid,
        dof_bodyid,
        ten_J_colind,
        body_subtreenum,
        subtree_com_in,
        cdof_in,
        jacobian_bar,
        worldid,
        body0,
        body1,
        start,
        count,
        a,
        b,
        lb,
        scale,
        adj_com_out,
        adj_cdof_out,
      )  # kernel_analyzer: ignore[atomic]
    else:
      bodyg = geom_bodyid[geom]
      ga, gc0 = _segment_vjp(
        body_rootid,
        dof_bodyid,
        ten_J_colind,
        body_subtreenum,
        subtree_com_in,
        cdof_in,
        jacobian_bar,
        worldid,
        body0,
        bodyg,
        start,
        count,
        a,
        c0,
        lb,
        scale,
        adj_com_out,
        adj_cdof_out,
      )  # kernel_analyzer: ignore[atomic]
      gc1, gb = _segment_vjp(
        body_rootid,
        dof_bodyid,
        ten_J_colind,
        body_subtreenum,
        subtree_com_in,
        cdof_in,
        jacobian_bar,
        worldid,
        bodyg,
        body1,
        start,
        count,
        c1,
        b,
        lb,
        scale,
        adj_com_out,
        adj_cdof_out,
      )  # kernel_analyzer: ignore[atomic]
      pos_bar, quat_bar, side_bar = wp.vec3(), wp.quat(), wp.vec3()
      if spool:
        spool_grads = wp.grad(_spool_contract)(a, b, pos, quat, radius, wind, scale * lb, gc0, gc1)
        ga += spool_grads[0]
        gb += spool_grads[1]
        pos_bar, quat_bar = spool_grads[2], spool_grads[3]
      else:
        grads = wp.grad(_wrap_contract)(a, b, pos, quat, radius, wrap_type[adr], side, scale * lb, gc0, gc1)
        ga += grads[0]
        gb += grads[1]
        pos_bar, quat_bar, side_bar = grads[2], grads[3], grads[6]
      _point_vjp(
        xipos_in,
        xiquat_in,
        worldid,
        bodyg,
        pos,
        pos_bar,
        adjoint_util._adj_quat_rotation(quat, quat_bar),
        adj_pos_out,
        adj_quat_out,
      )  # kernel_analyzer: ignore[atomic]
      if sideid >= 0:
        _point_vjp(
          xipos_in, xiquat_in, worldid, site_bodyid[sideid], side, side_bar, wp.vec3(), adj_pos_out, adj_quat_out
        )  # kernel_analyzer: ignore[atomic]
    _point_vjp(
      xipos_in, xiquat_in, worldid, body0, a, ga, wp.vec3(), adj_pos_out, adj_quat_out
    )  # kernel_analyzer: ignore[atomic]
    _point_vjp(
      xipos_in, xiquat_in, worldid, body1, b, gb, wp.vec3(), adj_pos_out, adj_quat_out
    )  # kernel_analyzer: ignore[atomic]

  return kernel


# Wrapping chains of at most this many geoms (a spool's drum and its idlers) are differentiated.
CHAIN_MAX = 8
_chain_centers = wp.types.matrix(shape=(CHAIN_MAX, 3), dtype=float)
_chain_points = wp.types.matrix(shape=(CHAIN_MAX + 2, 3), dtype=float)
_chain_scalars = wp.types.vector(length=CHAIN_MAX + 2, dtype=float)
_chain_ints = wp.types.vector(length=CHAIN_MAX + 2, dtype=int)


@wp.func
def _chain_element(
  # In:
  xpos: wp.vec3,
  xmat_t: wp.mat33,
  start: wp.vec3,
  end: wp.vec3,
  centers: _chain_centers,
  radii: _chain_scalars,
  n: int,
  e: int,
) -> wp.vec3:
  """Center and radius of chain element e in the chain's frame: the start, an idler, or the end."""
  element = end
  if e == 0:
    element = start
  elif e <= n:
    center = xmat_t @ (centers[e - 1] - xpos)
    element = wp.vec3(center[0], center[1], radii[e - 1])
  return element


@wp.func
def _chain_piece(
  # In:
  xpos: wp.vec3,
  xmat_t: wp.mat33,
  start: wp.vec3,
  end: wp.vec3,
  centers: _chain_centers,
  radii: _chain_scalars,
  n: int,
  elem: _chain_ints,
  orient: _chain_ints,
  q: int,
) -> wp.vec4:
  """Tangent points of the path's straight piece q."""
  c0 = _chain_element(xpos, xmat_t, start, end, centers, radii, n, elem[q])
  c1 = _chain_element(xpos, xmat_t, start, end, centers, radii, n, elem[q + 1])
  tan, _u = util_misc.chain_tangent_points(c0, orient[q], c1, orient[q + 1])
  return tan


@wp.func
def _chain_arc(
  # In:
  xpos: wp.vec3,
  xmat_t: wp.mat33,
  start: wp.vec3,
  end: wp.vec3,
  centers: _chain_centers,
  radii: _chain_scalars,
  n: int,
  elem: _chain_ints,
  alpha_offset: _chain_scalars,
  q: int,
  tin: wp.vec4,
  tout: wp.vec4,
) -> float:
  """Length of the arc on the idler where piece q starts, entered by tin and left by tout."""
  c = _chain_element(xpos, xmat_t, start, end, centers, radii, n, elem[q])
  alpha = util_misc._sweep(wp.vec2(c[0], c[1]), wp.vec2(tin[2], tin[3]), wp.vec2(tout[0], tout[1])) + alpha_offset[q]
  return c[2] * wp.abs(alpha)


@wp.func
def _chain_eval(
  # In:
  site0: wp.vec3,
  site1: wp.vec3,
  xpos: wp.vec3,
  quat: wp.quat,
  centers: _chain_centers,
  radii: _chain_scalars,
  rdrum: float,
  elem: _chain_ints,
  orient: _chain_ints,
  npath: int,
  n: int,
  wound: bool,
  wind_offset: float,
  alpha_offset: _chain_scalars,
  starts_bar: _chain_points,
  ends_bar: _chain_points,
  length_bar: float,
):
  """A wrapping chain's length and straight pieces, as smooth._spatial_chain_tendon takes them.

  The path (its elements and orientations, whether a spool is wound) is the forward's, and the
  winding angles of the arcs and the drum are offset by the multiples of 2 pi the forward chose.
  Row 0 holds a wound spool's piece from the anchor to the drum, row q + 1 the path's piece q.

  Returns:
    length_bar times the length plus the pieces' endpoints contracted with starts_bar and
    ends_bar, and the endpoints. The endpoints are only written, so wp.grad of the first output
    does not read back local stores.
  """
  xmat = math.quat_to_mat(quat)
  xmat_t = wp.transpose(xmat)
  p0 = xmat_t @ (site0 - xpos)
  p1 = xmat_t @ (site1 - xpos)
  start = wp.where(wound, wp.vec3(0.0, 0.0, rdrum), wp.vec3(p0[0], p0[1], 0.0))
  end = wp.vec3(p1[0], p1[1], 0.0)

  # a wound spool: straight from the anchor to the drum, then around it to the exit point
  anchor = wp.vec2(p0[0], p0[1])
  dentry, dexit = wp.vec2(0.0), wp.vec2(0.0)
  straight0, arc0 = float(0.0), float(0.0)
  if wound:
    first = _chain_element(xpos, xmat_t, start, end, centers, radii, n, 1)
    ref = wp.vec2(first[0], first[1])
    wind = wp.atan2(anchor[0] * ref[1] - anchor[1] * ref[0], wp.dot(anchor, ref)) + wind_offset
    sqlen0 = wp.dot(anchor, anchor)
    sqrad = rdrum * rdrum
    if sqlen0 > sqrad:
      sqrt0 = wp.sqrt(sqlen0 - sqrad)
      so0 = float(orient[0])
      dentry = (
        wp.vec2(anchor[0] * sqrad - so0 * rdrum * anchor[1] * sqrt0, anchor[1] * sqrad + so0 * rdrum * anchor[0] * sqrt0)
        / sqlen0
      )
    else:
      dentry = anchor * (rdrum / wp.sqrt(sqlen0))
    tan0 = _chain_piece(xpos, xmat_t, start, end, centers, radii, n, elem, orient, 0)
    dexit = wp.vec2(tan0[0], tan0[1])
    a_entry = wp.atan2(anchor[0] * dentry[1] - anchor[1] * dentry[0], wp.dot(anchor, dentry))
    a_exit = wp.atan2(dexit[0] * ref[1] - dexit[1] * ref[0], wp.dot(dexit, ref))
    straight0 = wp.length(anchor - dentry)
    arc0 = rdrum * wp.abs(wind - a_entry - a_exit)

  # planar length, for the axial slope
  total = straight0 + arc0
  prev = wp.vec4(0.0)
  for q in range(wp.static(CHAIN_MAX + 1)):
    if q < npath - 1:
      tan = _chain_piece(xpos, xmat_t, start, end, centers, radii, n, elem, orient, q)
      total += wp.length(wp.vec2(tan[2] - tan[0], tan[3] - tan[1]))
      if q > 0:
        total += _chain_arc(xpos, xmat_t, start, end, centers, radii, n, elem, alpha_offset, q, prev, tan)
      prev = tan
  slope = wp.where(total > MJ_MINVAL, (p1[2] - p0[2]) / wp.max(total, MJ_MINVAL), 0.0)
  helix = wp.sqrt(1.0 + slope * slope)

  # the straight pieces' endpoints, with the axial coordinate linear in the planar length
  starts = _chain_points()
  ends = _chain_points()
  length = float(0.0)
  value = float(0.0)
  cum = straight0
  pnt0 = site0
  if wound:
    entry = xmat @ wp.vec3(dentry[0], dentry[1], p0[2] + slope * cum) + xpos
    cum += arc0
    pnt0 = xmat @ wp.vec3(dexit[0], dexit[1], p0[2] + slope * cum) + xpos
    starts[0] = site0
    ends[0] = entry
    length += wp.length(entry - site0) + arc0 * helix
    value += wp.dot(starts_bar[0], site0) + wp.dot(ends_bar[0], entry)
  prev = wp.vec4(0.0)
  for q in range(wp.static(CHAIN_MAX + 1)):
    if q < npath - 1:
      tan = _chain_piece(xpos, xmat_t, start, end, centers, radii, n, elem, orient, q)
      if q > 0:
        arc = _chain_arc(xpos, xmat_t, start, end, centers, radii, n, elem, alpha_offset, q, prev, tan)
        cum += arc
        pnt0 = xmat @ wp.vec3(tan[0], tan[1], p0[2] + slope * cum) + xpos
        length += arc * helix
      cum += wp.length(wp.vec2(tan[2] - tan[0], tan[3] - tan[1]))
      pnt1 = site1
      if elem[q + 1] <= n:
        pnt1 = xmat @ wp.vec3(tan[2], tan[3], p0[2] + slope * cum) + xpos
      starts[q + 1] = pnt0
      ends[q + 1] = pnt1
      length += wp.length(pnt1 - pnt0)
      value += wp.dot(starts_bar[q + 1], pnt0) + wp.dot(ends_bar[q + 1], pnt1)
      prev = tan
  return value + length_bar * length, starts, ends


@wp.func
def _chain_contract(
  # In:
  site0: wp.vec3,
  site1: wp.vec3,
  xpos: wp.vec3,
  quat: wp.quat,
  centers: _chain_centers,
  radii: _chain_scalars,
  rdrum: float,
  elem: _chain_ints,
  orient: _chain_ints,
  npath: int,
  n: int,
  wound: bool,
  wind_offset: float,
  alpha_offset: _chain_scalars,
  starts_bar: _chain_points,
  ends_bar: _chain_points,
  length_bar: float,
):
  value, _starts, _ends = _chain_eval(
    site0,
    site1,
    xpos,
    quat,
    centers,
    radii,
    rdrum,
    elem,
    orient,
    npath,
    n,
    wound,
    wind_offset,
    alpha_offset,
    starts_bar,
    ends_bar,
    length_bar,
  )
  return value


@wp.func
def _chain_body(
  # Model:
  geom_bodyid: wp.array[int],
  site_bodyid: wp.array[int],
  wrap_objid: wp.array[int],
  # In:
  idler_adr: int,
  n: int,
  e: int,
  site: int,
  wound: bool,
  drumbody: int,
) -> int:
  """The body of chain element e: its site's, or a wound drum's for the start, or an idler's."""
  body = int(site_bodyid[site])
  if e > 0 and e <= n:
    body = geom_bodyid[wrap_objid[idler_adr + e - 1]]
  elif e == 0 and wound:
    body = drumbody
  return body


@wp.kernel(module="unique")
def _chain_vjp(
  # Model:
  qpos0: wp.array2d[float],
  body_rootid: wp.array[int],
  body_jntnum: wp.array[int],
  body_jntadr: wp.array[int],
  jnt_qposadr: wp.array[int],
  dof_bodyid: wp.array[int],
  geom_bodyid: wp.array[int],
  geom_size: wp.array2d[wp.vec3],
  site_bodyid: wp.array[int],
  ten_J_rownnz: wp.array[int],
  ten_J_rowadr: wp.array[int],
  ten_J_colind: wp.array[int],
  wrap_type: wp.array[int],
  wrap_objid: wp.array[int],
  wrap_prm: wp.array2d[float],
  tendon_geom_adr: wp.array[int],
  wrap_geom_adr: wp.array[int],
  wrap_chain_adr: wp.array[int],
  max_wrap_chain: int,
  body_subtreenum: wp.array[int],
  wrap_pulley_scale: wp.array[float],
  # Data in:
  qpos_in: wp.array2d[float],
  xaxis_in: wp.array2d[wp.vec3],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  site_xpos_in: wp.array2d[wp.vec3],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  length_bar: wp.array2d[float],
  jacobian_bar: wp.array2d[float],
  circle_in: wp.array3d[wp.vec3],
  poly_in: wp.array3d[wp.vec2],
  pre_in: wp.array3d[float],
  orient_in: wp.array3d[int],
  node_in: wp.array3d[wp.vec2i],
  tan_in: wp.array3d[wp.vec4],
  best_in: wp.array3d[float],
  arg_in: wp.array3d[int],
  path_in: wp.array3d[wp.vec2i],
  # Out:
  adj_pos_out: wp.array2d[wp.vec3],
  adj_quat_out: wp.array2d[wp.quat],
  adj_com_out: wp.array2d[wp.vec3],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
):
  """Reverses a wrapping chain's length and moments, with the path the forward chose."""
  worldid, chainid = wp.tid()
  elementid = wrap_chain_adr[chainid]
  adr = wrap_geom_adr[elementid]
  tendon = tendon_geom_adr[elementid]
  scale = wrap_pulley_scale[adr]
  spool, nspool, ngeom, n = smooth.chain_count(wrap_type, max_wrap_chain, adr)
  site0, site1 = wrap_objid[adr - 1], wrap_objid[adr + ngeom]
  a, b = site_xpos_in[worldid, site0], site_xpos_in[worldid, site1]

  # The forward's path, in its scratch.
  circle, poly, pre, path = (
    circle_in[worldid, chainid],
    poly_in[worldid, chainid],
    pre_in[worldid, chainid],
    path_in[worldid, chainid],
  )
  geomid0, xpos, _xmat, p0, _p1, wound, wind, r0, chain_end, _dentry, _dexit, _darc, _len0, npath, _slope = smooth.chain_path(
    qpos0,
    body_jntnum,
    body_jntadr,
    jnt_qposadr,
    geom_size,
    geom_bodyid,
    wrap_objid,
    wrap_prm,
    qpos_in,
    xaxis_in,
    geom_xpos_in,
    geom_xquat_in,
    site_xpos_in,
    worldid,
    adr,
    n,
    spool,
    nspool,
    a,
    b,
    circle,
    poly,
    pre,
    orient_in[worldid, chainid],
    node_in[worldid, chainid],
    tan_in[worldid, chainid],
    best_in[worldid, chainid],
    arg_in[worldid, chainid],
    path,
  )
  quat = geom_xquat_in[worldid, geomid0]
  rdrum = wp.where(spool, geom_size[worldid % geom_size.shape[0], geomid0][0], 0.0)
  centers, radii = _chain_centers(), _chain_scalars()
  for k in range(CHAIN_MAX):
    if k < n:
      geom = wrap_objid[adr + nspool + k]
      centers[k] = geom_xpos_in[worldid, geom]
      radii[k] = geom_size[worldid % geom_size.shape[0], geom][0]
  elem, orient = _chain_ints(), _chain_ints()
  for q in range(CHAIN_MAX + 2):
    if q < npath:
      elem[q] = path[q][0]
      orient[q] = path[q][1]

  # The multiples of 2 pi in the arcs' and the drum's winding angles.
  alpha_offset = _chain_scalars()
  prev = wp.vec4(0.0)
  for q in range(npath - 1):
    tan, _u, alpha = util_misc.chain_piece(chain_end, n, circle, poly, pre, path, q, prev, r0)
    if q > 0:
      center = circle[path[q][0] - 1]
      sweep = util_misc._sweep(wp.vec2(center[0], center[1]), wp.vec2(prev[2], prev[3]), wp.vec2(tan[0], tan[1]))
      alpha_offset[q] = alpha - sweep
    prev = tan
  wind_offset = float(0.0)
  if wound:
    anchor, ref = wp.vec2(p0[0], p0[1]), wp.vec2(circle[0][0], circle[0][1])
    wind_offset = wind - wp.atan2(anchor[0] * ref[1] - anchor[1] * ref[0], wp.dot(anchor, ref))

  # The moments' cotangents at the pieces' endpoints.
  _value, starts, ends = _chain_eval(
    a,
    b,
    xpos,
    quat,
    centers,
    radii,
    rdrum,
    elem,
    orient,
    npath,
    n,
    wound,
    wind_offset,
    alpha_offset,
    _chain_points(),
    _chain_points(),
    0.0,
  )
  start, count = ten_J_rowadr[tendon], ten_J_rownnz[tendon]
  drumbody = int(geom_bodyid[geomid0])
  starts_bar, ends_bar = _chain_points(), _chain_points()
  for r in range(CHAIN_MAX + 2):
    if (r == 0 and wound) or (r > 0 and r < npath):
      body0, body1 = int(site_bodyid[site0]), int(drumbody)
      if r > 0:
        body0 = _chain_body(geom_bodyid, site_bodyid, wrap_objid, adr + nspool, n, elem[r - 1], site0, wound, drumbody)
        body1 = _chain_body(geom_bodyid, site_bodyid, wrap_objid, adr + nspool, n, elem[r], site1, False, drumbody)
      ga, gb = _segment_vjp(
        body_rootid,
        dof_bodyid,
        ten_J_colind,
        body_subtreenum,
        subtree_com_in,
        cdof_in,
        jacobian_bar,
        worldid,
        body0,
        body1,
        start,
        count,
        starts[r],
        ends[r],
        0.0,
        scale,
        adj_com_out,
        adj_cdof_out,
      )  # kernel_analyzer: ignore[atomic]
      starts_bar[r] = ga
      ends_bar[r] = gb

  # The length's and the endpoints' cotangents on the sites, the frame and the idlers.
  grads = wp.grad(_chain_contract)(
    a,
    b,
    xpos,
    quat,
    centers,
    radii,
    rdrum,
    elem,
    orient,
    npath,
    n,
    wound,
    wind_offset,
    alpha_offset,
    starts_bar,
    ends_bar,
    scale * length_bar[worldid, tendon],
  )
  _point_vjp(
    xipos_in, xiquat_in, worldid, site_bodyid[site0], a, grads[0], wp.vec3(), adj_pos_out, adj_quat_out
  )  # kernel_analyzer: ignore[atomic]
  _point_vjp(
    xipos_in, xiquat_in, worldid, site_bodyid[site1], b, grads[1], wp.vec3(), adj_pos_out, adj_quat_out
  )  # kernel_analyzer: ignore[atomic]
  _point_vjp(
    xipos_in,
    xiquat_in,
    worldid,
    drumbody,
    xpos,
    grads[2],
    adjoint_util._adj_quat_rotation(quat, grads[3]),
    adj_pos_out,
    adj_quat_out,
  )  # kernel_analyzer: ignore[atomic]
  centers_bar = grads[4]
  for k in range(CHAIN_MAX):
    if k < n:
      geom = wrap_objid[adr + nspool + k]
      _point_vjp(
        xipos_in, xiquat_in, worldid, geom_bodyid[geom], centers[k], centers_bar[k], wp.vec3(), adj_pos_out, adj_quat_out
      )  # kernel_analyzer: ignore[atomic]


def kinematics_vjp(
  m: Model,
  d: Data,
  length_bar: wp.array | None,
  jacobian_bar: wp.array | None,
  qpos_bar: wp.array,
  bc: BackwardContext,
  *,
  mocap_scale: float = 1.0,
):
  """Propagates tendon cotangents through attachment poses, CDOFs and root COMs."""
  if length_bar is None:
    length_bar = bc.res_ten_length
    length_bar.zero_()
  if jacobian_bar is None:
    jacobian_bar = bc.res_ten_J
    jacobian_bar.zero_()
  wp.launch(
    _fixed_vjp,
    (d.nworld, m.wrap_jnt_adr.size),
    inputs=[
      m.jnt_qposadr,
      m.wrap_objid,
      m.wrap_prm,
      m.tendon_jnt_adr,
      m.wrap_jnt_adr,
      length_bar,
    ],
    outputs=[qpos_bar],
  )
  if not (m.wrap_site_pair_adr.size or m.wrap_geom_adr.size):
    return
  for array in (bc.adj_xipos, bc.adj_xiquat, bc.adj_subtree_com, bc.adj_cdof):
    array.zero_()
  for wrapped, tendon_adr, wrap_adr in (
    (False, m.tendon_site_pair_adr, m.wrap_site_pair_adr),
    (True, m.tendon_geom_adr, m.wrap_geom_adr),
  ):
    wp.launch(
      _spatial_vjp(wrapped),
      (d.nworld, wrap_adr.size),
      inputs=[
        m.qpos0,
        m.body_rootid,
        m.body_jntnum,
        m.body_jntadr,
        m.jnt_qposadr,
        m.dof_bodyid,
        m.geom_bodyid,
        m.geom_size,
        m.site_bodyid,
        tendon_adr,
        m.ten_J_rownnz,
        m.ten_J_rowadr,
        m.ten_J_colind,
        m.wrap_type,
        m.wrap_objid,
        m.wrap_prm,
        m.body_subtreenum,
        m.wrap_pulley_scale,
        d.qpos,
        d.xaxis,
        d.xipos,
        d.xiquat,
        d.geom_xpos,
        d.geom_xquat,
        d.site_xpos,
        d.subtree_com,
        d.cdof,
        wrap_adr,
        length_bar,
        jacobian_bar,
      ],
      outputs=[bc.adj_xipos, bc.adj_xiquat, bc.adj_subtree_com, bc.adj_cdof],
    )
  if m.wrap_chain_adr.size:
    # Scratch for the forward's path, as smooth.tendon allocates it.
    nmax = m.max_wrap_chain
    nnode = 2 * nmax + 2
    shape = (d.nworld, m.wrap_chain_adr.size)
    wp.launch(
      _chain_vjp,
      shape,
      inputs=[
        m.qpos0,
        m.body_rootid,
        m.body_jntnum,
        m.body_jntadr,
        m.jnt_qposadr,
        m.dof_bodyid,
        m.geom_bodyid,
        m.geom_size,
        m.site_bodyid,
        m.ten_J_rownnz,
        m.ten_J_rowadr,
        m.ten_J_colind,
        m.wrap_type,
        m.wrap_objid,
        m.wrap_prm,
        m.tendon_geom_adr,
        m.wrap_geom_adr,
        m.wrap_chain_adr,
        m.max_wrap_chain,
        m.body_subtreenum,
        m.wrap_pulley_scale,
        d.qpos,
        d.xaxis,
        d.xipos,
        d.xiquat,
        d.geom_xpos,
        d.geom_xquat,
        d.site_xpos,
        d.subtree_com,
        d.cdof,
        length_bar,
        jacobian_bar,
        wp.empty(shape + (nmax,), dtype=wp.vec3),
        wp.empty(shape + (nmax + 2,), dtype=wp.vec2),
        wp.empty(shape + (nmax * (nmax + 2),), dtype=float),
        wp.empty(shape + (nmax,), dtype=int),
        wp.empty(shape + (nnode,), dtype=wp.vec2i),
        wp.empty(shape + (nnode * nnode,), dtype=wp.vec4),
        wp.empty(shape + (nnode * nnode,), dtype=float),
        wp.empty(shape + (nnode * nnode,), dtype=int),
        wp.empty(shape + (nmax + 2,), dtype=wp.vec2i),
      ],
      outputs=[bc.adj_xipos, bc.adj_xiquat, bc.adj_subtree_com, bc.adj_cdof],
    )
  smooth_kinematics_adjoint.kinematics_qpos_vjp(
    m,
    d,
    d.qpos,
    bc.adj_xipos,
    bc.adj_xiquat,
    bc.adj_cdof,
    bc.adj_subtree_com,
    bc.smooth_ceff,
    bc.smooth_res_dof,
    qpos_bar,
  )
  smooth_kinematics_adjoint.kinematics_mocap_backward(m, d, bc, scale=mocap_scale)


def kinematics_backward(m: Model, d: Data, bc: BackwardContext):
  """Propagates tendon residuals, whose mocap contribution has the implicit-solve minus sign."""
  kinematics_vjp(m, d, bc.res_ten_length, bc.res_ten_J, bc.res_qpos, bc, mocap_scale=-1.0)


@wp.func
def _passive_contract(
  # In:
  length: float,
  velocity: float,
  stiffness: float,
  spoly: wp.vec2,
  damping: float,
  dpoly: wp.vec2,
  spring: wp.vec2,
  flags: int,
  force_bar: float,
  slope_bar: float,
  spatial: bool,
):
  force, slope = float(0.0), float(0.0)
  dsbl_spring = bool(flags & DisableBit.SPRING)
  dsbl_damper = bool(flags & DisableBit.DAMPER)
  if spatial and spring[0] == 0.0 and spring[1] > 0.0:
    # A cable's pull-only tension, whose velocity slope is the implicit damping.
    _cable, force, _spring, _damper, _dtdx, dtdv = util_misc.tendon_cable(
      TendonType.SPATIAL, spring[0], spring[1], length, velocity, stiffness, spoly, damping, dpoly, dsbl_spring, dsbl_damper
    )
    if not dsbl_damper:
      slope = -dtdv
  else:
    if not dsbl_spring:
      displacement = length - wp.clamp(length, spring[0], spring[1])
      force -= displacement * util_misc._poly_force(stiffness, spoly, displacement, 0)
    if not dsbl_damper:
      force -= velocity * util_misc._poly_force(damping, dpoly, velocity, 1)
      slope = -util_misc._poly_force_deriv(damping, dpoly, velocity, 1)
  return force_bar * force + slope_bar * slope


@wp.kernel(enable_backward=False)
def _passive_vjp(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  dof_bodyid: wp.array[int],
  tendon_type: wp.array[int],
  tendon_actuatorid: wp.array[int],
  tendon_plasticadr: wp.array[int],
  ten_J_rownnz: wp.array[int],
  ten_J_rowadr: wp.array[int],
  ten_J_colind: wp.array[int],
  tendon_stiffness: wp.array2d[float],
  tendon_stiffnesspoly: wp.array2d[wp.vec2],
  tendon_damping: wp.array2d[float],
  tendon_dampingpoly: wp.array2d[wp.vec2],
  tendon_lengthspring: wp.array2d[wp.vec2],
  actuator_trntype: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  actuator_damping: wp.array2d[float],
  actuator_dampingpoly: wp.array2d[wp.vec2],
  actuator_gear: wp.array2d[wp.spatial_vector],
  body_is_free: wp.array[bool],
  M_elemid: wp.array2d[int],
  # Data in:
  qvel_in: wp.array2d[float],
  plastic_in: wp.array2d[float],
  ten_J_in: wp.array2d[float],
  ten_length_in: wp.array2d[float],
  ten_velocity_in: wp.array2d[float],
  # In:
  lam: wp.array2d[float],
  acceleration: wp.array2d[float],
  y: wp.array2d[float],
  implicitfast: bool,
  # Out:
  res_length_out: wp.array2d[float],
  res_J_out: wp.array2d[float],
  adj_qvel_out: wp.array2d[float],
  stiffness_grad_out: wp.array2d[float],
  spoly_grad_out: wp.array2d[wp.vec2],
  damping_grad_out: wp.array2d[float],
  dpoly_grad_out: wp.array2d[wp.vec2],
  spring_grad_out: wp.array2d[wp.vec2],
  res_plastic_out: wp.array2d[float],
):
  w, tendon = wp.tid()
  padr = tendon_plasticadr[tendon]
  # A plastic tendon's dead band is its plastic reference.
  band = tendon_lengthspring[w % tendon_lengthspring.shape[0], tendon]
  if padr >= 0:
    band = wp.vec2(plastic_in[w, padr], plastic_in[w, padr + 1])
  stiffness = tendon_stiffness[w % tendon_stiffness.shape[0], tendon]
  spoly = tendon_stiffnesspoly[w % tendon_stiffnesspoly.shape[0], tendon]
  damping, dpoly = util_misc.tendon_damping_total(
    tendon_actuatorid,
    tendon_damping,
    tendon_dampingpoly,
    actuator_trntype,
    actuator_trnid,
    actuator_damping,
    actuator_dampingpoly,
    actuator_gear,
    w,
    tendon,
  )
  spring_active = stiffness != 0.0 or spoly[0] != 0.0 or spoly[1] != 0.0
  damper_active = damping != 0.0 or dpoly[0] != 0.0 or dpoly[1] != 0.0
  # Zero coefficients can still have nonzero parameter derivatives. Skip a force only
  # when both its value and every requested parameter derivative are absent.
  if stiffness_grad_out or spoly_grad_out or spring_grad_out:
    spring_active = True
  if damping_grad_out or dpoly_grad_out:
    damper_active = True
  spring_active = spring_active and not (opt_disableflags & DisableBit.SPRING)
  damper_active = damper_active and not (opt_disableflags & DisableBit.DAMPER)
  if not (spring_active or damper_active):
    return
  start = ten_J_rowadr[tendon]
  count = ten_J_rownnz[tendon]
  dt = opt_timestep[w % opt_timestep.shape[0]]
  matrix_active = implicitfast and damper_active
  # Sorted columns all on one ancestor chain form a complete mass-matrix block:
  # y^T (J^T J) a = (J y) (J a). Branched tendons retain the masked contraction.
  last_dof = ten_J_colind[start + count - 1] if count else 0
  complete_chain = bool(True)
  moment_y, moment_acceleration = float(0.0), float(0.0)
  force_bar, slope_bar = float(0.0), float(0.0)
  for k in range(start, start + count):
    i = ten_J_colind[k]
    Ji = ten_J_in[w, k]
    force_bar += Ji * lam[w, i]
    if matrix_active:
      complete_chain = complete_chain and M_elemid[last_dof, i] >= 0 and not body_is_free[dof_bodyid[i]]
      moment_y += Ji * y[w, i]
      moment_acceleration += Ji * acceleration[w, i]
  if matrix_active and complete_chain:
    slope_bar = dt * moment_y * moment_acceleration
  elif matrix_active:
    # Standalone free-body blocks omit tendon terms in the forward implicit solve.
    for k in range(start, start + count):
      i = ten_J_colind[k]
      if body_is_free[dof_bodyid[i]]:
        continue
      weighted_moment = dt * y[w, i] * ten_J_in[w, k]
      for l in range(start, start + count):
        j = ten_J_colind[l]
        if M_elemid[wp.max(i, j), wp.min(i, j)] >= 0:
          slope_bar += weighted_moment * ten_J_in[w, l] * acceleration[w, j]
  (
    length_grad,
    velocity_grad,
    stiffness_grad,
    spoly_grad,
    damping_grad,
    dpoly_grad,
    spring_grad,
    _flags,
    force,
    force_velocity,
    _spatial,
  ) = wp.grad(_passive_contract)(
    ten_length_in[w, tendon],
    ten_velocity_in[w, tendon],
    stiffness,
    spoly,
    damping,
    dpoly,
    band,
    opt_disableflags,
    force_bar,
    slope_bar,
    tendon_type[tendon] == TendonType.SPATIAL,
  )
  res_length_out[w, tendon] -= length_grad
  matrix_scale = dt * force_velocity
  for k in range(start, start + count):
    i = ten_J_colind[k]
    Ji = ten_J_in[w, k]
    moment_bar = force * lam[w, i] + velocity_grad * qvel_in[w, i]
    if matrix_active and complete_chain:
      moment_bar += matrix_scale * (y[w, i] * moment_acceleration + acceleration[w, i] * moment_y)
    elif matrix_active and not body_is_free[dof_bodyid[i]]:
      y_i, acceleration_i = y[w, i], acceleration[w, i]
      for l in range(start, start + count):
        j = ten_J_colind[l]
        if M_elemid[wp.max(i, j), wp.min(i, j)] >= 0:
          moment_bar += matrix_scale * ten_J_in[w, l] * (y_i * acceleration[w, j] + y[w, j] * acceleration_i)
    res_J_out[w, k] -= moment_bar
    wp.atomic_add(adj_qvel_out, w, i, velocity_grad * Ji)  # kernel_analyzer: ignore[atomic]
  if stiffness_grad_out:
    wp.atomic_add(stiffness_grad_out, w % tendon_stiffness.shape[0], tendon, stiffness_grad)  # kernel_analyzer: ignore[atomic]
  if spoly_grad_out:
    wp.atomic_add(spoly_grad_out, w % tendon_stiffnesspoly.shape[0], tendon, spoly_grad)  # kernel_analyzer: ignore[atomic]
  if damping_grad_out:
    wp.atomic_add(damping_grad_out, w % tendon_damping.shape[0], tendon, damping_grad)  # kernel_analyzer: ignore[atomic]
  if dpoly_grad_out:
    wp.atomic_add(dpoly_grad_out, w % tendon_dampingpoly.shape[0], tendon, dpoly_grad)  # kernel_analyzer: ignore[atomic]
  if padr >= 0:
    res_plastic_out[w, padr] -= spring_grad[0]
    res_plastic_out[w, padr + 1] -= spring_grad[1]
  elif spring_grad_out:
    wp.atomic_add(spring_grad_out, w % tendon_lengthspring.shape[0], tendon, spring_grad)  # kernel_analyzer: ignore[atomic]


def forces_backward(m: Model, d: Data, replay: Data, lam: wp.array, adj_qvel: wp.array, bc: BackwardContext):
  """Differentiates forces and the implicit velocity matrix, retaining off-tree force couplings."""
  # Both integrators' Q holds the tendon damping derivatives.
  implicitfast = m.opt.integrator in (IntegratorType.IMPLICITFAST, IntegratorType.IMPLICIT)
  wp.launch(
    _passive_vjp,
    (d.nworld, m.ntendon),
    inputs=[
      m.opt.timestep,
      m.opt.disableflags,
      m.dof_bodyid,
      m.tendon_type,
      m.tendon_actuatorid,
      m.tendon_plasticadr,
      m.ten_J_rownnz,
      m.ten_J_rowadr,
      m.ten_J_colind,
      m.tendon_stiffness,
      m.tendon_stiffnesspoly,
      m.tendon_damping,
      m.tendon_dampingpoly,
      m.tendon_lengthspring,
      m.actuator_trntype,
      m.actuator_trnid,
      m.actuator_damping,
      m.actuator_dampingpoly,
      m.actuator_gear,
      m.body_is_free,
      m.M_elemid,
      d.qvel,
      d.plastic,
      replay.ten_J,
      replay.ten_length,
      replay.ten_velocity,
      lam,
      bc.qacc_advance,
      bc.y_remap,
      implicitfast,
    ],
    outputs=[
      bc.res_ten_length,
      bc.res_ten_J,
      adj_qvel,
      m.tendon_stiffness.grad,
      m.tendon_stiffnesspoly.grad,
      m.tendon_damping.grad,
      m.tendon_dampingpoly.grad,
      m.tendon_lengthspring.grad,
      bc.res_plastic,
    ],
  )
