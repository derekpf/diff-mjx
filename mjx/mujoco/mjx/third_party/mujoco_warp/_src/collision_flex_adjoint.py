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
"""Contact residual and geometry VJPs for triangular and tetrahedral flexes."""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import adjoint_util
from mujoco.mjx.third_party.mujoco_warp._src import collision_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import collision_flex
from mujoco.mjx.third_party.mujoco_warp._src import collision_gjk
from mujoco.mjx.third_party.mujoco_warp._src import collision_gjk_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import collision_primitive_core
from mujoco.mjx.third_party.mujoco_warp._src import constraint_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import passive
from mujoco.mjx.third_party.mujoco_warp._src import smooth_flex_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import support
from mujoco.mjx.third_party.mujoco_warp._src.collision_core import Geom
from mujoco.mjx.third_party.mujoco_warp._src.math import make_frame
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MAXVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import ConeType
from mujoco.mjx.third_party.mujoco_warp._src.types import ConstraintState
from mujoco.mjx.third_party.mujoco_warp._src.types import ContactType
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import GeomType
from mujoco.mjx.third_party.mujoco_warp._src.types import IntegratorType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import OverflowType
from mujoco.mjx.third_party.mujoco_warp._src.types import mat43
from mujoco.mjx.third_party.mujoco_warp._src.types import vec5
from mujoco.mjx.third_party.mujoco_warp._src.types import vec10
from mujoco.mjx.third_party.mujoco_warp._src.types import vec12
from mujoco.mjx.third_party.mujoco_warp._src.warp_util import cache_kernel

wp.set_module_options({"enable_backward": True})

PARAMETER_FIELDS = ("flex_radius", "flex_friction", "flex_solref", "flex_solimp", "flex_margin")


@wp.func
def _interpolation_coordinate_bar(
  # Model:
  flex_nodebodyid: wp.array[int],
  flex_cellempty: wp.array[bool],
  # In:
  celladr: int,
  coord: wp.vec3,
  cells: wp.vec3i,
  node_start: int,
  shell: bool,
  bodies: support.vec_interp_body,
  seed: support.vec_interp_weight,
) -> wp.vec3:
  grid = wp.cw_mul(coord, wp.vec3(float(cells[0]), float(cells[1]), float(cells[2])))
  ci = wp.clamp(int(wp.floor(grid[0])), 0, cells[0] - 1)
  cj = wp.clamp(int(wp.floor(grid[1])), 0, cells[1] - 1)
  ck = wp.clamp(int(wp.floor(grid[2])), 0, cells[2] - 1)
  lo, hi = float(0.0), float(1.0)
  if celladr >= 0:
    if flex_cellempty[celladr + (ci * cells[1] + cj) * cells[2] + ck]:
      best = float(MJ_MAXVAL)
      for cell in range(cells[0] * cells[1] * cells[2]):
        if not flex_cellempty[celladr + cell]:
          cx, cy, cz = cell // (cells[1] * cells[2]), (cell // cells[2]) % cells[1], cell % cells[2]
          lower = wp.vec3(float(cx), float(cy), float(cz))
          delta = grid - wp.max(lower, wp.min(grid, lower + wp.vec3(1.0)))
          if wp.length_sq(delta) < best:
            best, ci, cj, ck = wp.length_sq(delta), cx, cy, cz
            lo, hi = -0.02, 1.02
  raw = grid - wp.vec3(float(ci), float(cj), float(ck))
  local = wp.vec3(wp.clamp(raw[0], lo, hi), wp.clamp(raw[1], lo, hi), wp.clamp(raw[2], lo, hi))
  result = wp.vec3()
  for corner in range(8):
    if support.eval_basis_trilinear(local, corner) != 0.0:
      gi, gj, gk = ci + (corner >> 2), cj + ((corner >> 1) & 1), ck + (corner & 1)
      interior = shell and gi > 0 and gi < cells[0] and gj > 0 and gj < cells[1] and gk > 0 and gk < cells[2]
      ix, iy, iz = wp.vec3i(0, cells[0], gi), wp.vec3i(0, cells[1], gj), wp.vec3i(0, cells[2], gk)
      sx, sy, sz = float(gi) / float(cells[0]), float(gj) / float(cells[1]), float(gk) / float(cells[2])
      wx, wy, wz = wp.vec3(1.0 - sx, sx, -1.0), wp.vec3(1.0 - sy, sy, -1.0), wp.vec3(1.0 - sz, sz, -1.0)
      start, corner_bar = int(0) if interior else int(2), float(0.0)
      for a in range(start, 3):
        for b in range(start, 3):
          for c in range(start, 3):
            if not (interior and a == 2 and b == 2 and c == 2):
              node = node_start + (ix[a] * (cells[1] + 1) + iy[b]) * (cells[2] + 1) + iz[c]
              body = flex_nodebodyid[node]
              for k in range(wp.static(support.MAX_INTERP_BODIES)):
                if bodies[k] == body:
                  corner_bar += seed[k] * (wx[a] * wy[b] * wz[c] if interior else 1.0)
      bits = wp.vec3i(corner >> 2, (corner >> 1) & 1, corner & 1)
      phi = wp.vec3(support._phi(local[0], bits[0]), support._phi(local[1], bits[1]), support._phi(local[2], bits[2]))
      for axis in range(3):
        if raw[axis] >= lo and raw[axis] <= hi:
          result[axis] += corner_bar * float(cells[axis] * (2 * bits[axis] - 1)) * phi[(axis + 1) % 3] * phi[(axis + 2) % 3]
  return result


@wp.func
def _element_indices(
  # Model:
  flex_dim: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_elem: wp.array[int],
  # In:
  flex: int,
  element: int,
  vertex: int,
) -> wp.vec4i:
  offset = flex_vertadr[flex]
  if vertex >= 0:
    return wp.vec4i(offset + vertex, -1, -1, -1)
  dim = flex_dim[flex]
  start = flex_elemdataadr[flex] + (dim + 1) * element
  ids = wp.vec4i(-1)
  for i in range(4):
    if i <= dim:
      ids[i] = offset + flex_elem[start + i]
  return ids


@wp.func
def _element_points(positions: wp.array2d[wp.vec3], world: int, vertices: wp.vec4i) -> mat43:
  points = mat43()
  for i in range(4):
    if vertices[i] >= 0:
      points[i] = positions[world, vertices[i]]
  return points


@wp.func
def _element_weights(points: mat43, point: wp.vec3, dim: int) -> wp.vec4:
  if dim == 0:
    return wp.vec4(1.0, 0.0, 0.0, 0.0)
  if dim == 1:
    # The closest point on the edge, as support.flex_elem_weights.
    edge = points[1] - points[0]
    length2 = wp.dot(edge, edge)
    t = float(0.0)
    if length2 > MJ_MINVAL:
      t = wp.clamp(wp.dot(point - points[0], edge) / length2, 0.0, 1.0)
    return wp.vec4(1.0 - t, t, 0.0, 0.0)
  if dim == 3:
    weights = support._tet_weights(point, points[0], points[1], points[2], points[3])
  else:
    triangle = collision_primitive_core.tri_weights(point, points[0], points[1], points[2])
    weights = wp.vec4(triangle[0], triangle[1], triangle[2], 0.0)
  for i in range(4):
    if i <= dim and (not wp.isfinite(weights[i]) or wp.abs(weights[i]) > MJ_MAXVAL):
      uniform = 1.0 / float(dim + 1)
      return wp.vec4(uniform, uniform, uniform, uniform if dim == 3 else 0.0)
  return weights


@wp.func
def _distance_seed(
  # Data in:
  contact_type_in: wp.array[int],
  # In:
  distance_bar: wp.array2d[float],
  dist_bar: wp.array[float],
  cid: int,
  world: int,
  row: int,
) -> tuple[bool, float]:
  """A contact's distance cotangent: its first row's, or a passive contact's own (no rows)."""
  if row >= 0:
    return True, distance_bar[world, row]
  if contact_type_in and dist_bar and (contact_type_in[cid] & ContactType.PASSIVE) != 0:
    return True, dist_bar[cid]
  return False, 0.0


@wp.func
def _has_geometry_adjoint(position: wp.vec3, frame: wp.mat33, distance: float) -> bool:
  # First-order VJP only: J.T @ 0 = 0. Exact comparisons retain small nonzero cotangents.
  return not (position == wp.vec3() and frame == wp.mat33() and distance == 0.0)


@wp.func
def _participants(
  # Model:
  geom_bodyid: wp.array[int],
  flex_dim: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_elem: wp.array[int],
  # Data in:
  flexvert_xpos_in: wp.array2d[wp.vec3],
  # In:
  geom: int,
  flex: int,
  elem: int,
  vert: int,
  pos: wp.vec3,
  world: int,
) -> tuple[wp.vec4i, wp.vec4]:
  """Body IDs and interpolation weights for one side of a flex contact."""
  if geom >= 0:
    return wp.vec4i(geom_bodyid[geom], -1, -1, -1), wp.vec4(1.0, 0.0, 0.0, 0.0)
  if vert >= 0:
    return wp.vec4i(flex_vertbodyid[flex_vertadr[flex] + vert], -1, -1, -1), wp.vec4(1.0, 0.0, 0.0, 0.0)
  ids = _element_indices(flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flex, elem, vert)
  points = _element_points(flexvert_xpos_in, world, ids)
  bodies = wp.vec4i(-1)
  for i in range(4):
    if ids[i] >= 0:
      bodies[i] = flex_vertbodyid[ids[i]]
  return bodies, _element_weights(points, pos, flex_dim[flex])


@wp.func
def _weights_contract(points: mat43, point: wp.vec3, seed: wp.vec4, dim: int):
  return wp.dot(_element_weights(points, point, dim), seed)


@wp.func
def _affine_element(points: mat43, ids: wp.vec3i, weights: wp.vec4) -> Geom:
  geom = Geom()
  geom.pos = weights[0] * points[0] + weights[1] * points[1] + weights[2] * points[2] + weights[3] * points[3]
  geom.polyvert = wp.matrix_from_rows(points[ids[0]], points[ids[1]], points[ids[2]], wp.vec3(), wp.vec3(), wp.vec3())
  return geom


@wp.func
def _self_geometry(
  # In:
  a: mat43,
  b: mat43,
  feature0: wp.vec3i,
  feature1: wp.vec3i,
  weight0: wp.vec4,
  weight1: wp.vec4,
  reference: wp.vec3,
  r0: float,
  r1: float,
) -> tuple[float, wp.vec3, wp.vec3]:
  """Differentiable witnesses on the two fixed affine support features."""
  # Keep the direct affine solve: generic Geom replay has a larger measured VJP cost here.
  a0, a1, free_a0, free_a1 = collision_gjk._prism_axes(wp.matrix_from_rows(a[feature0[0]], a[feature0[1]], a[feature0[2]]))
  b0, b1, free_b0, free_b1 = collision_gjk._prism_axes(wp.matrix_from_rows(b[feature1[0]], b[feature1[1]], b[feature1[2]]))
  projection0 = float(free_a0) * wp.outer(a0, a0) + float(free_a1) * wp.outer(a1, a1)
  projection1 = float(free_b0) * wp.outer(b0, b0) + float(free_b1) * wp.outer(b1, b1)
  dim0, dim1 = int(free_a0) + int(free_a1), int(free_b0) + int(free_b1)
  axis0, axis1, dimension = collision_gjk._feature_axes(projection0, dim0, projection1, dim1, 0)
  anchor0 = weight0[0] * a[0] + weight0[1] * a[1] + weight0[2] * a[2] + weight0[3] * a[3]
  anchor1 = weight1[0] * b[0] + weight1[1] * b[1] + weight1[2] * b[2] + weight1[3] * b[3]
  delta = anchor1 - anchor0
  # The contact normal is orthogonal to the selected features' combined tangent space.
  normal = collision_gjk._normal_in_subspace(reference, axis0, axis1, dimension)
  normal = collision_gjk._normal_correction(delta, normal, wp.mat33(), axis0, dimension)
  p0, p1 = anchor0, anchor1
  if dimension == 2 and dim0 == 1 and dim1 == 1:
    # Edge-edge witnesses are the closest points on the two supporting lines.
    other, _ = collision_gjk._projection_axes(projection1, dim1)
    cross = wp.cross(axis0, other)
    denominator = wp.length_sq(cross)
    p0 = anchor0 + (wp.dot(wp.cross(delta, other), cross) / denominator) * axis0
    p1 = anchor1 + (wp.dot(wp.cross(delta, axis0), cross) / denominator) * other
  elif dimension > 0:
    span = wp.outer(axis0, axis0) + wp.outer(axis1, axis1)
    coordinate = wp.inverse(projection0 + projection1 + wp.identity(n=3, dtype=float) - span) * delta
    p0 = anchor0 + projection0 * coordinate
    p1 = anchor1 - projection1 * coordinate
  distance = wp.dot(delta, normal)
  return distance - r0 - r1, 0.5 * (p0 + p1 + (r0 - r1) * normal), normal


@wp.func
def _edge_capsule(points: mat43, radius: float) -> Geom:
  """A 1D element as the capsule forward collides (collision_flex._flex_narrowphase_elem_detect)."""
  edge = points[0] - points[1]
  length = wp.length(edge)
  axis = wp.vec3(0.0, 0.0, 1.0)
  if length > MJ_MINVAL:
    axis = edge / length
  b_axis, c_axis = math.orthogonals(axis)
  geom = Geom()
  geom.pos = 0.5 * (points[0] + points[1])
  geom.rot = wp.matrix_from_cols(b_axis, c_axis, axis)
  geom.size = wp.vec3(radius, 0.5 * length, 0.0)
  geom.index = -1
  return geom


@wp.func
def _segment_triangle(points: mat43, dim: int) -> mat43:
  """An edge as the degenerate triangle whose support map is the segment's.

  Forward collides a 1D element as a capsule: the segment swept by the flex radius.
  """
  if dim == 1:
    points[2] = points[1]
    points[3] = points[1]
  return points


@wp.func
def _uses_ccd(kind: int, dim: int, element: mat43) -> bool:
  if kind == GeomType.PLANE:
    return False
  if dim == 1:
    # Edges collide as capsules: primitives for these, GJK for the rest.
    return kind != GeomType.SPHERE and kind != GeomType.CAPSULE and kind != GeomType.BOX
  if dim == 2:
    return kind == GeomType.CYLINDER or kind == GeomType.ELLIPSOID or kind == GeomType.MESH
  if kind == GeomType.SPHERE or kind == GeomType.CAPSULE:
    a, b, c = element[1] - element[0], element[2] - element[0], element[3] - element[0]
    return wp.abs(wp.dot(wp.cross(a, b), c)) <= 1.0e-6 * wp.length(a) * wp.length(b) * wp.length(c)
  return True


@wp.func
def _feature_weights(points: mat43, anchor: wp.vec3, dim: int, feature: wp.vec3i) -> wp.vec4:
  """Barycentrics restricted to the selected support feature."""
  weights = _element_weights(points, anchor, dim)
  for i in range(4):
    if i != feature[0] and i != feature[1] and i != feature[2]:
      weights[i] = 0.0
  return weights / wp.max(weights[0] + weights[1] + weights[2] + weights[3], 1e-15)


@wp.func
def _element_mesh(vertices: wp.array[wp.vec3], address: int, count: int, margin: float) -> Geom:
  """Wrap a flex element in the mesh support map used by forward self-collision."""
  geom = Geom()
  geom.rot = wp.identity(n=3, dtype=float)
  geom.margin = margin
  geom.vert = vertices
  geom.vertadr = address
  geom.vertnum = count
  geom.graphadr = -1
  geom.index = -1
  return geom


@cache_kernel
def _prepare_features(rigid: bool):
  # Specialize support maps so self-contact GJK/EPA retains its constant mesh types.
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    geom_rbound: wp.array2d[float],
    flex_margin: wp.array[float],
    flex_gap: wp.array[float],
    flex_dim: wp.array[int],
    flex_vertadr: wp.array[int],
    flex_elemdataadr: wp.array[int],
    flex_elem: wp.array[int],
    flex_radius: wp.array[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_hullvertadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_hullblk: wp.array[wp.vec2i],
    mesh_hulledge_vert: wp.array[vec12],
    mesh_hulledge_id: wp.array[wp.vec4i],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    flexvert_xpos_in: wp.array2d[wp.vec3],
    contact_dist_in: wp.array[float],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_geom_in: wp.array[wp.vec2i],
    contact_flex_in: wp.array[wp.vec2i],
    contact_elem_in: wp.array[wp.vec2i],
    contact_vert_in: wp.array[wp.vec2i],
    contact_efc_address_in: wp.array2d[int],
    contact_worldid_in: wp.array[int],
    contact_type_in: wp.array[int],
    nacon_in: wp.array[int],
    # In:
    iterations: int,
    pos_bar: wp.array[wp.vec3],
    frame_bar: wp.array[wp.mat33],
    distance_bar: wp.array2d[float],
    dist_bar: wp.array[float],
    # Data out:
    overflow_out: wp.array[int],
    # Out:
    vertices_out: wp.array[wp.vec3],
    normal_out: wp.array[wp.vec3],
    feature_out: wp.array[wp.vec4i],
    feature0_out: wp.array[wp.vec3i],
    feature1_out: wp.array[wp.vec3i],
    weight0_out: wp.array[wp.vec4],
    weight1_out: wp.array[wp.vec4],
    valid_out: wp.array[bool],
    epa_vert_out: wp.array2d[wp.vec3],
    epa_vert_index_out: wp.array2d[int],
    epa_face_out: wp.array2d[int],
    epa_pr_out: wp.array2d[wp.vec3],
    epa_norm2_out: wp.array2d[float],
    epa_horizon_out: wp.array2d[int],
  ):
    cid = wp.tid()
    if wp.static(not rigid):
      valid_out[cid] = False
    if cid >= nacon_in[0]:
      return
    geom = contact_geom_in[cid]
    row = contact_efc_address_in[cid, 0]
    if geom[1] >= 0 or (geom[0] >= 0) != wp.static(rigid):
      return
    world = contact_worldid_in[cid]
    has_seed, distance_seed = _distance_seed(contact_type_in, distance_bar, dist_bar, cid, world, row)
    if not has_seed or not _has_geometry_adjoint(pos_bar[cid], frame_bar[cid], distance_seed):
      return
    flex, elem, vert = contact_flex_in[cid], contact_elem_in[cid], contact_vert_in[cid]
    dim1 = 0 if vert[1] >= 0 else flex_dim[flex[1]]
    b = _element_points(
      flexvert_xpos_in, world, _element_indices(flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flex[1], elem[1], vert[1])
    )
    center1 = (b[0] + b[1] + b[2] + b[3]) / float(dim1 + 1)
    radius1 = flex_radius[flex[1]]
    a, dim0, radius0 = mat43(), int(0), float(0.0)
    kind0, kind1 = int(GeomType.MESH), int(GeomType.MESH)
    cutoff = float(collision_gjk.FLOAT_MAX)

    # Reproduce forward's support maps and inflation before recovering the active simplex.
    if wp.static(rigid):
      kind0 = int(geom_type[geom[0]])
      if not _uses_ccd(kind0, dim1, b):
        return
      g0 = Geom()
      g0.pos = geom_xpos_in[world, geom[0]]
      g0.rot = math.quat_to_mat(geom_xquat_in[world, geom[0]])
      g0.size = geom_size[world % geom_size.shape[0], geom[0]]
      g0.index = -1
      if kind0 == GeomType.MESH:
        mesh = geom_dataid[world % geom_dataid.shape[0], geom[0]]
        g0.vertadr = mesh_vertadr[mesh]
        g0.vertnum = mesh_vertnum[mesh]
        g0.graphadr = mesh_graphadr[mesh]
        g0.hullvertadr = mesh_hullvertadr[mesh]
        g0.vert = mesh_vert
        g0.graph = mesh_graph
        g0.hullblk = mesh_hullblk
        g0.hulledge_vert = mesh_hulledge_vert
        g0.hulledge_id = mesh_hulledge_id
        g0.mesh_polyadr = mesh_polyadr[mesh]
        g0.mesh_polyvertnum = mesh_polyvertnum
        g0.mesh_polynormal = mesh_polynormal
        g0.mesh_polyvertadr = mesh_polyvertadr
        g0.mesh_polyvert = mesh_polyvert
        g0.mesh_polymapadr = mesh_polymapadr
        g0.mesh_polymapnum = mesh_polymapnum
        g0.mesh_polymap = mesh_polymap
      if dim1 == 1 and kind0 != GeomType.MESH:
        g1 = _edge_capsule(b, radius1)
        kind1 = int(GeomType.CAPSULE)
      else:
        b = _segment_triangle(b, dim1)
        g1 = Geom()
        g1.rot = wp.matrix_from_rows(b[0], b[1], b[2])
        g1.polyvert = wp.matrix_from_rows(b[0], b[1], b[2], b[3], wp.vec3(), wp.vec3())
        g1.margin = 2.0 * radius1
        g1.index = -1
        kind1 = int(GeomType.FLEX) if dim1 == 3 else int(GeomType.TRIANGLE)
      center0 = g0.pos
    else:
      dim0 = 0 if vert[0] >= 0 else flex_dim[flex[0]]
      a = _element_points(
        flexvert_xpos_in,
        world,
        _element_indices(flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flex[0], elem[0], vert[0]),
      )
      for i in range(4):
        vertices_out[8 * cid + i] = a[i]
        vertices_out[8 * cid + 4 + i] = b[i]
      center0 = (a[0] + a[1] + a[2] + a[3]) / float(dim0 + 1)
      radius0 = flex_radius[flex[0]]
      margin = float(0.0)
      if flex[0] != flex[1]:
        margin = flex_margin[flex[0]] + flex_margin[flex[1]] + flex_gap[flex[0]] + flex_gap[flex[1]]
      g0 = _element_mesh(vertices_out, 8 * cid, dim0 + 1, 2.0 * radius0 + margin)
      g1 = _element_mesh(vertices_out, 8 * cid + 4, dim1 + 1, 2.0 * radius1 + margin)
      cutoff = radius0 + radius1 + margin

    dist, count, p0, p1, tag, result, closest, witness = collision_gjk_adjoint._ccd_probe(
      opt_ccd_tolerance[world % opt_ccd_tolerance.shape[0]],
      cutoff,
      iterations,
      iterations,
      g0,
      g1,
      kind0,
      kind1,
      center0,
      center1,
      epa_vert_out[cid],
      epa_vert_index_out[cid],
      epa_face_out[cid],
      epa_pr_out[cid],
      epa_norm2_out[cid],
      epa_horizon_out[cid],
      world,
      overflow_out,
    )
    if count <= 0 or result.dim <= 0 or (tag == collision_gjk_adjoint._TAG_EPA and witness < 0):
      wp.atomic_or(overflow_out, world, int(OverflowType.CCD))
      return
    simplex0, simplex1 = mat43(result.simplex1), mat43(result.simplex2)
    indices0, indices1 = wp.vec4i(result.simplex_index1), wp.vec4i(result.simplex_index2)
    size = int(result.dim)
    if tag == collision_gjk_adjoint._TAG_EPA:
      vertices = collision_gjk._get_face_verts(epa_face_out[cid, witness])
      simplex0, size = mat43(), 3
      for i in range(3):
        if wp.static(rigid):
          simplex0[i] = epa_vert_out[cid, 2 * vertices[i]]
          simplex1[i] = epa_vert_out[cid, 2 * vertices[i] + 1]
        indices0[i] = epa_vert_index_out[cid, 2 * vertices[i]]
        indices1[i] = epa_vert_index_out[cid, 2 * vertices[i] + 1]
    feature0 = wp.vec3i(indices0[0], indices0[wp.min(1, size - 1)], indices0[wp.min(2, size - 1)])
    feature1 = wp.vec3i(indices1[0], indices1[wp.min(1, size - 1)], indices1[wp.min(2, size - 1)])
    if dim1 == 1:
      # The degenerate triangle's third vertex is the edge's second (_segment_triangle).
      for i in range(3):
        feature1[i] = wp.min(feature1[i], 1)

    if wp.static(not rigid):
      # Retain the recorded self-contact witnesses, including forward's margin correction.
      point, normal = contact_pos_in[cid], contact_frame_in[cid][0]
      distance = contact_dist_in[cid]
      weight0_out[cid] = _feature_weights(a, point - (0.5 * distance + radius0) * normal, dim0, feature0)
      weight1_out[cid] = _feature_weights(b, point + (0.5 * distance + radius1) * normal, dim1, feature1)
      feature0_out[cid] = feature0
    else:
      normal = wp.normalize(p0 - p1 if dist < 0.0 else p1 - p0)
      threshold = MJ_MINVAL * MJ_MINVAL if kind0 == GeomType.MESH else 1e-12
      if wp.length_sq(p0 - p1) < threshold:
        fallback = center1 - g0.pos
        normal = wp.normalize(fallback) if wp.length(fallback) >= MJ_MINVAL else wp.vec3(1.0, 0.0, 0.0)
      anchor = p1 + radius1 * normal
      weights = _feature_weights(b, anchor, dim1, feature1)
      affine = _affine_element(b, feature1, weights)
      feature = wp.vec4i(collision_gjk._simplex_feature(g0, kind0, simplex0, indices0, size), 0, 0, 0)
      if kind1 == GeomType.CAPSULE:
        # An edge's capsule side or end, as rigid capsule pairs (collision_convex_adjoint).
        feature[1] = collision_gjk._simplex_feature(g1, kind1, simplex1, indices1, size)
        feature = collision_gjk._cap_features(
          g0, g1, kind0, kind1, feature, normal, dist, 0.5 * (p0 + p1), collision_gjk.MIN_EPATOL
        )
        normal_out[cid] = collision_gjk._refine_normal(g0, g1, kind0, kind1, feature, normal, iterations)
      elif kind0 == GeomType.MESH:
        mesh_points = mat43()
        for i in range(3):
          mesh_points[i] = g0.pos + g0.rot * mesh_vert[g0.vertadr + feature0[i]]
        w0 = collision_primitive_core.tri_weights(p0, mesh_points[0], mesh_points[1], mesh_points[2])
        weights0 = wp.vec4(w0[0], w0[1], w0[2], 0.0)
        affine0 = _affine_element(mesh_points, wp.vec3i(0, 1, 2), weights0)
        _snapped, face = collision_flex.mesh_contact_normal(g0, p0, normal, geom_rbound[world % geom_rbound.shape[0], geom[0]])
        feature[3] = face
        normal_out[cid] = collision_gjk._refine_normal(
          affine0, affine, int(GeomType.HFIELD), int(GeomType.HFIELD), feature, normal, iterations
        )
        feature0_out[cid] = feature0
        weight0_out[cid] = weights0
      else:
        feature = collision_gjk._cap_features(
          g0,
          affine,
          kind0,
          int(GeomType.HFIELD),
          feature,
          normal,
          dist + radius1,
          0.5 * (p0 + anchor),
          collision_gjk.MIN_EPATOL,
        )
        normal_out[cid] = collision_gjk._refine_normal(g0, affine, kind0, int(GeomType.HFIELD), feature, normal, iterations)
      feature_out[cid] = feature
      weight1_out[cid] = weights
    feature1_out[cid] = feature1
    valid_out[cid] = True

  return kernel


def prepare_features(m: Model, d: Data, bc: BackwardContext):
  """Recover active support features once for each contributing flex contact."""
  ctx = bc.collision_ctx
  for rigid in (False, True):
    wp.launch(
      _prepare_features(rigid),
      dim=d.naconmax,
      inputs=[
        m.opt.ccd_tolerance,
        m.geom_type,
        m.geom_dataid,
        m.geom_size,
        m.geom_rbound,
        m.flex_margin,
        m.flex_gap,
        m.flex_dim,
        m.flex_vertadr,
        m.flex_elemdataadr,
        m.flex_elem,
        m.flex_radius,
        m.mesh_vertadr,
        m.mesh_vertnum,
        m.mesh_graphadr,
        m.mesh_hullvertadr,
        m.mesh_vert,
        m.mesh_graph,
        m.mesh_hullblk,
        m.mesh_hulledge_vert,
        m.mesh_hulledge_id,
        m.mesh_polyadr,
        m.mesh_polynormal,
        m.mesh_polyvertadr,
        m.mesh_polyvertnum,
        m.mesh_polyvert,
        m.mesh_polymapadr,
        m.mesh_polymapnum,
        m.mesh_polymap,
        d.geom_xpos,
        d.geom_xquat,
        d.flexvert_xpos,
        d.contact.dist,
        d.contact.pos,
        d.contact.frame,
        d.contact.geom,
        d.contact.flex,
        d.contact.elem,
        d.contact.vert,
        d.contact.efc_address,
        d.contact.worldid,
        d.contact.type,
        d.nacon,
        m.opt.ccd_iterations,
        bc.adj_contact_pos,
        bc.adj_contact_frame,
        bc.adj_efc_pos,
        bc.adj_contact_dist,
      ],
      outputs=[
        ctx.overflow,
        ctx.flex_vertices,
        ctx.normal,
        ctx.contact_feature,
        ctx.flex_feature0,
        ctx.flex_feature1,
        ctx.flex_weight0,
        ctx.flex_weight1,
        ctx.flex_valid,
        ctx.epa_vert,
        ctx.epa_vert_index,
        ctx.epa_face,
        ctx.epa_pr,
        ctx.epa_norm2,
        ctx.epa_horizon,
      ],
    )


@wp.kernel
def _material_contract(
  # Model:
  opt_fricmix: int,
  opt_solmix: int,
  geom_priority: wp.array[int],
  geom_solref: wp.array2d[wp.vec2],
  geom_solimp: wp.array2d[vec5],
  geom_friction: wp.array2d[wp.vec3],
  flex_priority: wp.array[int],
  flex_solref: wp.array[wp.vec2],
  flex_solimp: wp.array[vec5],
  flex_friction: wp.array[wp.vec3],
  flex_margin: wp.array[float],
  # Data in:
  contact_geom_in: wp.array[wp.vec2i],
  contact_flex_in: wp.array[wp.vec2i],
  contact_worldid_in: wp.array[int],
  nacon_in: wp.array[int],
  # In:
  friction_bar: wp.array[vec5],
  solref_bar: wp.array[wp.vec2],
  solimp_bar: wp.array[vec5],
  margin_bar: wp.array[float],
  # Out:
  phi_out: wp.array[float],
):
  cid = wp.tid()
  if cid >= nacon_in[0] or contact_geom_in[cid][1] >= 0:
    return
  geom, flex, world = contact_geom_in[cid][0], contact_flex_in[cid], contact_worldid_in[cid]
  f = flex[1]
  margin = float(0.0)
  if geom >= 0:
    priority = geom_priority[geom]
    ref = geom_solref[world % geom_solref.shape[0], geom]
    imp = geom_solimp[world % geom_solimp.shape[0], geom]
    friction = geom_friction[world % geom_friction.shape[0], geom]
    margin = flex_margin[f]
  else:
    priority = flex_priority[flex[0]]
    ref = flex_solref[flex[0]]
    imp = flex_solimp[flex[0]]
    friction = flex_friction[flex[0]]
    if flex[0] != flex[1]:
      margin = flex_margin[flex[0]] + flex_margin[flex[1]]
  _dim, _gap, mixed_ref, mixed_imp, mixed_friction = collision_flex._mix_flex_contact_params(
    opt_fricmix,
    opt_solmix,
    3,
    priority,
    ref,
    imp,
    friction,
    0.0,
    3,
    flex_priority[f],
    flex_solref[f],
    flex_solimp[f],
    flex_friction[f],
    0.0,
  )
  phi_out[cid] = (
    wp.dot(mixed_ref, solref_bar[cid])
    + wp.dot(mixed_imp, solimp_bar[cid])
    + wp.dot(mixed_friction, friction_bar[cid])
    + margin * margin_bar[cid]
  )


@wp.func
def _rod_side(
  # Model:
  jnt_dofadr: wp.array[int],
  geom_type: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_elemadr: wp.array[int],
  flex_elemnum: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_elem: wp.array[int],
  flex_rod_has_twist: wp.array[bool],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_rodedge_jnt: wp.array[int],
  flex_elem_rodedge: wp.array[wp.vec2i],
  flex_vert_rodelem: wp.array[int],
  # Data in:
  plastic_in: wp.array2d[float],
  flexvert_xpos_in: wp.array2d[wp.vec3],
  # In:
  world: int,
  side: int,
  geom: wp.vec2i,
  flex: wp.vec2i,
  elem: wp.vec2i,
  vert: wp.vec2i,
) -> tuple[bool, bool, wp.vec2i, int, float, int, int, bool]:
  """The discrete part of support.rod_contact_side_params for one contact side.

  Returns whether the side is a twisting rod element, whether its two vertices move separately
  (the lever arms apply), its vertices, its twist joint's dof, the edge's chain sign, the carried
  director's plastic address (-1 if none), the vertex contact's end (-1 for elements), and whether
  a plane is the other side of a vertex contact.
  """
  none = wp.vec2i(-1)
  f = flex[side]
  if f < 0:
    return False, False, none, -1, 1.0, -1, -1, False
  if flex_elemnum[f] <= 0 or not support.rod_has_twist(flex_rod_has_twist, f):
    return False, False, none, -1, 1.0, -1, -1, False
  va = flex_vertadr[f]
  elem_id = elem[side]
  if elem_id < 0 and vert[side] >= 0:
    elem_id = flex_vert_rodelem[va + vert[side]]
  if elem_id < 0 or elem_id >= flex_elemnum[f]:
    return False, False, none, -1, 1.0, -1, -1, False
  ed = flex_elemdataadr[f] + 2 * elem_id
  ev0, ev1 = flex_elem[ed], flex_elem[ed + 1]
  if flex[1 - side] == f and (vert[1 - side] == ev0 or vert[1 - side] == ev1):
    return False, False, none, -1, 1.0, -1, -1, False
  if wp.length(flexvert_xpos_in[world, va + ev1] - flexvert_xpos_in[world, va + ev0]) < MJ_MINVAL:
    return False, False, none, -1, 1.0, -1, -1, False
  jnt, chain = support.rod_edge_twist_jnt(
    flex_elemadr, flex_elemnum, flex_rod_edgeadr, flex_rod_edgenum, flex_rodedge_jnt, flex_elem_rodedge, f, elem_id
  )
  dof = int(-1)
  if jnt >= 0:
    dof = jnt_dofadr[jnt]
  end = int(-1)
  plane = bool(False)
  if vert[side] >= 0:
    end = wp.where(vert[side] == ev1, 1, 0)
    other = geom[1 - side]
    if other >= 0:
      plane = geom_type[other] == GeomType.PLANE
  separate = flex_vertbodyid[va + ev0] != flex_vertbodyid[va + ev1]
  state = int(-1)
  target = flex_elem_rodedge[flex_elemadr[f] + elem_id][0]
  if separate and target >= 0:
    has_state, _t, _u = support.rod_edge_state(plastic_in, world, flex_plasticadr[f], target)
    if has_state:
      state = flex_plasticadr[f] + 6 * target
  return True, separate, wp.vec2i(va + ev0, va + ev1), dof, chain, state, end, plane


@wp.func
def _rod_motion(
  # In:
  x0: wp.vec3,
  x1: wp.vec3,
  point: wp.vec3,
  normal: wp.vec3,
  dist: float,
  t_state: wp.vec3,
  has_state: bool,
  end: int,
  plane: bool,
  sgn: float,
  sgn_chain: float,
  separate: bool,
  jv0: wp.vec3,
  jv1: wp.vec3,
  twist: float,
) -> wp.spatial_vector:
  """A rod contact side's spatial motion (angular, linear) at the contact, as mj_rodContactJac.

  jv0 and jv1 are the edge vertices' motions and twist its twist joint's. The twist joint turns
  the lever arm from the axis to the surface point. With separate vertices, the barycentric body
  motions are replaced by the vertices' and the edge's rotation of the cross-section
  (support.rod_contact_side_params, constraint._tile_rod_jacp and _tile_rod_jacr).
  """
  edge = x1 - x0
  le = wp.length(edge)
  inv_le = 1.0 / le
  t = edge * inv_le
  w1 = float(0.0)
  dvec = wp.vec3(0.0)
  if end >= 0:
    w1 = float(end)
    dvec = point - wp.where(end == 1, x1, x0)
    if plane:
      dvec = dvec + (0.5 * sgn * dist) * normal
  else:
    w1 = wp.clamp(wp.dot(point - x0, t) * inv_le, 0.0, 1.0)
    dvec = point - ((1.0 - w1) * x0 + w1 * x1)
  w0 = 1.0 - w1
  t_cross_r = wp.cross(t, dvec - wp.dot(dvec, t) * t)
  tsgn = sgn * sgn_chain
  linear = (tsgn * twist) * t_cross_r
  angular = (tsgn * twist) * t
  if separate:
    g_psi = wp.vec3(0.0)
    if has_state:
      t_chain = sgn_chain * t
      denom = le * (1.0 + wp.dot(t_state, t_chain))
      if denom >= MJ_MINVAL:
        g_psi = (-1.0 / denom) * wp.cross(t_state, t_chain)
    for k in range(2):
      sgn_esgn = sgn * float(2 * k - 1)
      wk = wp.where(k == 0, w0, w1)
      jv = wp.where(k == 0, jv0, jv1)
      ra = sgn_esgn * inv_le * wp.dot(dvec, t)
      M_p = wp.outer(t, (-sgn_esgn * inv_le) * dvec) + wp.diag(wp.vec3(ra)) + wp.outer(t_cross_r, sgn_esgn * g_psi)
      linear += (sgn * wk) * jv + M_p @ jv
      angular += wp.cross((sgn_esgn * inv_le) * t, jv) + wp.outer(t, sgn_esgn * g_psi) @ jv
  return wp.spatial_vector(angular, linear)


@wp.func
def _rod_motion_contract(
  # In:
  x0: wp.vec3,
  x1: wp.vec3,
  point: wp.vec3,
  normal: wp.vec3,
  dist: float,
  t_state: wp.vec3,
  has_state: bool,
  end: int,
  plane: bool,
  sgn: float,
  sgn_chain: float,
  separate: bool,
  jv0_v: wp.vec3,
  jv1_v: wp.vec3,
  twist_v: float,
  jv0_a: wp.vec3,
  jv1_a: wp.vec3,
  twist_a: float,
  jv0_z: wp.vec3,
  jv1_z: wp.vec3,
  twist_z: float,
  bar_v: wp.spatial_vector,
  bar_a: wp.spatial_vector,
  bar_z: wp.spatial_vector,
):
  """Contracts a rod side's velocity, acceleration and adjoint motions with their cotangents."""
  args_v = _rod_motion(
    x0, x1, point, normal, dist, t_state, has_state, end, plane, sgn, sgn_chain, separate, jv0_v, jv1_v, twist_v
  )
  args_a = _rod_motion(
    x0, x1, point, normal, dist, t_state, has_state, end, plane, sgn, sgn_chain, separate, jv0_a, jv1_a, twist_a
  )
  args_z = _rod_motion(
    x0, x1, point, normal, dist, t_state, has_state, end, plane, sgn, sgn_chain, separate, jv0_z, jv1_z, twist_z
  )
  return wp.dot(args_v, bar_v) + wp.dot(args_a, bar_a) + wp.dot(args_z, bar_z)


@wp.func
def _point_motions(
  # Model:
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_simple: wp.array[int],
  dof_parentid: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  use_lam: bool,
  world: int,
  body: int,
  point: wp.vec3,
) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
  """Velocity, acceleration and adjoint motion of a point on a body."""
  velocity, acceleration, adjoint = wp.vec3(), wp.vec3(), wp.vec3()
  if body <= 0:
    return velocity, acceleration, adjoint
  weld = body_weldid[body]
  start = body_dofadr[weld]
  simple = body_simple[weld] == 2
  dof = start + body_dofnum[weld] - 1
  offset = point - subtree_com_in[world, body_rootid[weld]]
  while dof >= 0:
    column = cdof_in[world, dof]
    axis = wp.spatial_bottom(column) + wp.cross(wp.spatial_top(column), offset)
    velocity += axis * qvel_in[world, dof]
    acceleration += axis * qacc_in[world, dof]
    if use_lam:
      adjoint += axis * lam[world, dof]
    dof = wp.where(simple, wp.where(dof > start, dof - 1, -1), dof_parentid[dof])
  return velocity, acceleration, adjoint


@wp.func
def _point_motions_bar(
  # Model:
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_simple: wp.array[int],
  dof_parentid: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  qacc_only: bool,
  world: int,
  body: int,
  point: wp.vec3,
  velocity_bar: wp.vec3,
  acceleration_bar: wp.vec3,
  adjoint_bar: wp.vec3,
  # Out:
  res_qvel_out: wp.array2d[float],
  res_cdof_out: wp.array2d[wp.spatial_vector],
  res_subtree_com_out: wp.array2d[wp.vec3],
) -> wp.vec3:
  """Reverses _point_motions; returns the point's cotangent.

  With qacc_only, res_qvel_out receives the acceleration's dependence on qacc and nothing else.
  """
  point_bar = wp.vec3()
  if body <= 0:
    return point_bar
  weld = body_weldid[body]
  root = body_rootid[weld]
  start = body_dofadr[weld]
  simple = body_simple[weld] == 2
  dof = start + body_dofnum[weld] - 1
  offset = point - subtree_com_in[world, root]
  while dof >= 0:
    column = cdof_in[world, dof]
    angular = wp.spatial_top(column)
    axis = wp.spatial_bottom(column) + wp.cross(angular, offset)
    if qacc_only:
      wp.atomic_add(res_qvel_out, world, dof, wp.dot(axis, acceleration_bar))  # kernel_analyzer: ignore[atomic]
    else:
      wp.atomic_add(res_qvel_out, world, dof, wp.dot(axis, velocity_bar))  # kernel_analyzer: ignore[atomic]
      linear_bar = qvel_in[world, dof] * velocity_bar + qacc_in[world, dof] * acceleration_bar
      linear_bar += lam[world, dof] * adjoint_bar
      wp.atomic_add(
        res_cdof_out, world, dof, wp.spatial_vector(wp.cross(offset, linear_bar), linear_bar)
      )  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(res_subtree_com_out, world, root, wp.cross(angular, linear_bar))  # kernel_analyzer: ignore[atomic]
      point_bar += wp.cross(linear_bar, angular)
    dof = wp.where(simple, wp.where(dof > start, dof - 1, -1), dof_parentid[dof])
  return point_bar


@wp.func
def _rod_side_bar(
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
  plastic_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  flexvert_xpos_in: wp.array2d[wp.vec3],
  # In:
  lam: wp.array2d[float],
  qacc_only: bool,
  world: int,
  row: int,
  side: int,
  verts: wp.vec2i,
  dof_tw: int,
  sgn_chain: float,
  state_adr: int,
  end: int,
  plane: bool,
  separate: bool,
  point: wp.vec3,
  normal: wp.vec3,
  dist: float,
  velocity_bar: wp.spatial_vector,
  acceleration_bar: wp.spatial_vector,
  adjoint_bar: wp.spatial_vector,
  # Out:
  res_qvel_out: wp.array2d[float],
  res_cdof_out: wp.array2d[wp.spatial_vector],
  res_subtree_com_out: wp.array2d[wp.vec3],
  res_flexvert_xpos_out: wp.array2d[wp.vec3],
  res_efc_pos_out: wp.array2d[float],
  res_contact_dist_out: wp.array[float],
  res_plastic_out: wp.array2d[float],
) -> tuple[wp.vec3, wp.vec3]:
  """Reverses a rod side's _rod_motion; returns the contact point's and normal's cotangents.

  With qacc_only, only the acceleration's dependence on qacc, into res_qvel_out.
  """
  x0, x1 = flexvert_xpos_in[world, verts[0]], flexvert_xpos_in[world, verts[1]]
  b0, b1 = flex_vertbodyid[verts[0]], flex_vertbodyid[verts[1]]
  use_lam = not qacc_only
  v0, a0, z0 = _point_motions(
    body_rootid,
    body_weldid,
    body_dofnum,
    body_dofadr,
    body_simple,
    dof_parentid,
    qvel_in,
    qacc_in,
    subtree_com_in,
    cdof_in,
    lam,
    use_lam,
    world,
    b0,
    x0,
  )
  v1, a1, z1 = _point_motions(
    body_rootid,
    body_weldid,
    body_dofnum,
    body_dofadr,
    body_simple,
    dof_parentid,
    qvel_in,
    qacc_in,
    subtree_com_in,
    cdof_in,
    lam,
    use_lam,
    world,
    b1,
    x1,
  )
  tw_v, tw_a, tw_z = float(0.0), float(0.0), float(0.0)
  if dof_tw >= 0:
    tw_v, tw_a = float(qvel_in[world, dof_tw]), float(qacc_in[world, dof_tw])
    if use_lam:
      tw_z = float(lam[world, dof_tw])
  t_state = wp.vec3(0.0)
  if state_adr >= 0:
    t_state = wp.vec3(plastic_in[world, state_adr], plastic_in[world, state_adr + 1], plastic_in[world, state_adr + 2])
  sgn = wp.where(side == 0, -1.0, 1.0)
  bar_v, bar_z = velocity_bar, adjoint_bar
  if qacc_only:
    bar_v, bar_z = wp.spatial_vector(), wp.spatial_vector()
  grads = wp.grad(_rod_motion_contract)(
    x0,
    x1,
    point,
    normal,
    dist,
    t_state,
    state_adr >= 0,
    end,
    plane,
    sgn,
    sgn_chain,
    separate,
    v0,
    v1,
    tw_v,
    a0,
    a1,
    tw_a,
    z0,
    z1,
    tw_z,
    bar_v,
    acceleration_bar,
    bar_z,
  )
  if qacc_only:
    _point_motions_bar(
      body_rootid,
      body_weldid,
      body_dofnum,
      body_dofadr,
      body_simple,
      dof_parentid,
      qvel_in,
      qacc_in,
      subtree_com_in,
      cdof_in,
      lam,
      True,
      world,
      b0,
      x0,
      wp.vec3(),
      grads[15],
      wp.vec3(),
      res_qvel_out,
      res_cdof_out,
      res_subtree_com_out,
    )
    _point_motions_bar(
      body_rootid,
      body_weldid,
      body_dofnum,
      body_dofadr,
      body_simple,
      dof_parentid,
      qvel_in,
      qacc_in,
      subtree_com_in,
      cdof_in,
      lam,
      True,
      world,
      b1,
      x1,
      wp.vec3(),
      grads[16],
      wp.vec3(),
      res_qvel_out,
      res_cdof_out,
      res_subtree_com_out,
    )
    if dof_tw >= 0:
      wp.atomic_add(res_qvel_out, world, dof_tw, grads[17])  # kernel_analyzer: ignore[atomic]
    return wp.vec3(), wp.vec3()
  x0_bar = grads[0] + _point_motions_bar(
    body_rootid,
    body_weldid,
    body_dofnum,
    body_dofadr,
    body_simple,
    dof_parentid,
    qvel_in,
    qacc_in,
    subtree_com_in,
    cdof_in,
    lam,
    False,
    world,
    b0,
    x0,
    grads[12],
    grads[15],
    grads[18],
    res_qvel_out,
    res_cdof_out,
    res_subtree_com_out,
  )
  x1_bar = grads[1] + _point_motions_bar(
    body_rootid,
    body_weldid,
    body_dofnum,
    body_dofadr,
    body_simple,
    dof_parentid,
    qvel_in,
    qacc_in,
    subtree_com_in,
    cdof_in,
    lam,
    False,
    world,
    b1,
    x1,
    grads[13],
    grads[16],
    grads[19],
    res_qvel_out,
    res_cdof_out,
    res_subtree_com_out,
  )
  wp.atomic_add(res_flexvert_xpos_out, world, verts[0], x0_bar)  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(res_flexvert_xpos_out, world, verts[1], x1_bar)  # kernel_analyzer: ignore[atomic]
  if dof_tw >= 0:
    wp.atomic_add(res_qvel_out, world, dof_tw, grads[14])  # kernel_analyzer: ignore[atomic]
  # The contact distance is its rows' efc_pos; a passive contact (row -1 - cid) has no rows.
  if row >= 0:
    wp.atomic_add(res_efc_pos_out, world, row, grads[4])  # kernel_analyzer: ignore[atomic]
  else:
    wp.atomic_add(res_contact_dist_out, -1 - row, grads[4])  # kernel_analyzer: ignore[atomic]
  if state_adr >= 0:
    t_state_bar = grads[5]
    for i in range(3):
      wp.atomic_add(res_plastic_out, world, state_adr + i, t_state_bar[i])  # kernel_analyzer: ignore[atomic]
  return grads[2], grads[3]


_RESIDUAL, _FORCE_QACC, _NOSLIP_ELLIPTIC = 0, 1, 2


@wp.func
def _passive_contact_contract(
  # In:
  frame: wp.mat33,
  velocity: wp.spatial_vector,
  acceleration: wp.spatial_vector,
  adjoint: wp.spatial_vector,
  gap: float,
  stiffness: float,
  mu: float,
  dt: float,
  tangent: bool,
):
  """A passive flex contact's residual terms, as passive._eff_contact_build has its rows.

  The normal row's force -k min(gap, 0) and the friction rows' -c vt, with c = min(mu fn /
  max(|vt|, 1e-3), h k), enter the forces; the metric adds h^2 k on the normal row and h c on the
  friction rows, and the shift -h k on the normal row (derivative._eff_contact_shift).
  """
  lam_n = constraint_adjoint._proj_row_spatial(adjoint, frame, 0)
  acc_n = constraint_adjoint._proj_row_spatial(acceleration, frame, 0)
  vel_n = constraint_adjoint._proj_row_spatial(velocity, frame, 0)
  normal_force = -stiffness * wp.min(gap, 0.0)
  phi = -lam_n * normal_force + stiffness * dt * lam_n * (dt * acc_n + vel_n)
  if tangent:
    vt1 = constraint_adjoint._proj_row_spatial(velocity, frame, 1)
    vt2 = constraint_adjoint._proj_row_spatial(velocity, frame, 2)
    speed = wp.sqrt(vt1 * vt1 + vt2 * vt2)
    c = wp.min(math.safe_div(mu * normal_force, wp.max(speed, 1.0e-3)), dt * stiffness)
    for t in range(1, 3):
      lam_t = constraint_adjoint._proj_row_spatial(adjoint, frame, t)
      vel_t = constraint_adjoint._proj_row_spatial(velocity, frame, t)
      acc_t = constraint_adjoint._proj_row_spatial(acceleration, frame, t)
      phi += c * lam_t * vel_t + dt * c * lam_t * acc_t
  return phi


@cache_kernel
def _residual(
  interpolated: bool,
  sparse: bool,
  force_cotangent: bool,
  mode: int,
  rods: bool,
  is_discrete: bool = False,
  passive_rows: bool = False,
):
  """Returns the flex-contact residual kernel.

  With mode _FORCE_QACC, the kernel instead adds force_bar_in's dependence through qacc to
  res_qvel_out, as constraint_adjoint._contact_force_qacc does for rigid contacts, before the IFT
  solve. With mode _NOSLIP_ELLIPTIC, it differentiates noslip's elliptic friction terms
  (constraint_adjoint.noslip_elliptic_contract) in place of the force law, as
  noslip_adjoint._elliptic_vjp does for rigid contacts. With passive_rows, passive flex contacts (no
  constraint rows) take _passive_contact_contract, their stiffness held fixed, and their distance
  cotangent goes to res_contact_dist_out.
  """
  qacc_only = mode == _FORCE_QACC
  noslip = mode == _NOSLIP_ELLIPTIC
  count = support.MAX_INTERP_BODIES if interpolated else 4
  body_matrix = wp.types.matrix(shape=(2, count), dtype=int)
  weight_matrix = wp.types.matrix(shape=(2, count), dtype=float)
  weight_vector = wp.types.vector(length=count, dtype=float)

  # wp.grad needs the transitive helper adjoints, including tetrahedral barycentrics.
  @wp.kernel(module="unique", enable_backward=True)
  def kernel(
    # Model:
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    opt_impratio_invsqrt: wp.array[float],
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_simple: wp.array[int],
    body_subtreemass: wp.array2d[float],
    body_invweight0: wp.array2d[wp.vec2],
    jnt_dofadr: wp.array[int],
    dof_parentid: wp.array[int],
    geom_type: wp.array[int],
    geom_bodyid: wp.array[int],
    flex_dim: wp.array[int],
    flex_interp: wp.array[int],
    flex_cellnum: wp.array[wp.vec3i],
    flex_celladr: wp.array[int],
    flex_nodeadr: wp.array[int],
    flex_vertadr: wp.array[int],
    flex_vertnum: wp.array[int],
    flex_elemadr: wp.array[int],
    flex_elemnum: wp.array[int],
    flex_elemdataadr: wp.array[int],
    flex_plasticadr: wp.array[int],
    flex_nodebodyid: wp.array[int],
    flex_vertbodyid: wp.array[int],
    flex_cellempty: wp.array[bool],
    flex_elem: wp.array[int],
    flexvert_weight0: wp.array[float],
    flexelem_weight0: wp.array[float],
    flex_vert0: wp.array[wp.vec3],
    M_rownnz: wp.array[int],
    M_rowadr: wp.array[int],
    efm_con_stride: int,
    flex_rod_has_twist: wp.array[bool],
    flex_rod_edgeadr: wp.array[int],
    flex_rod_edgenum: wp.array[int],
    flex_rodedge_jnt: wp.array[int],
    flex_elem_rodedge: wp.array[wp.vec2i],
    flex_vert_rodelem: wp.array[int],
    # Data in:
    qvel_in: wp.array2d[float],
    plastic_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    flexvert_xpos_in: wp.array2d[wp.vec3],
    M_in: wp.array2d[float],
    contact_dist_in: wp.array[float],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_friction_in: wp.array[vec5],
    contact_solref_in: wp.array[wp.vec2],
    contact_solreffriction_in: wp.array[wp.vec2],
    contact_solimp_in: wp.array[vec5],
    contact_dim_in: wp.array[int],
    contact_geom_in: wp.array[wp.vec2i],
    contact_flex_in: wp.array[wp.vec2i],
    contact_elem_in: wp.array[wp.vec2i],
    contact_vert_in: wp.array[wp.vec2i],
    contact_efc_address_in: wp.array2d[int],
    contact_worldid_in: wp.array[int],
    contact_type_in: wp.array[int],
    contact_adhesion_in: wp.array[float],
    contact_surfacevel_in: wp.array[wp.vec3],
    efc_pos_in: wp.array2d[float],
    efc_margin_in: wp.array2d[float],
    efc_D_in: wp.array2d[float],
    efc_force_in: wp.array2d[float],
    efc_state_in: wp.array2d[int],
    nacon_in: wp.array[int],
    # In:
    lam: wp.array2d[float],
    elliptic: bool,
    force_bar_in: wp.array2d[float],
    noslip_mode_in: wp.array2d[int],
    noslip_v_in: wp.array2d[float],
    noslip_Jw_in: wp.array2d[float],
    noslip_s_in: wp.array2d[float],
    flex_contact_scale_in: wp.array2d[float],
    con_mult_in: wp.array[int],
    # Out:
    res_qvel_out: wp.array2d[float],
    res_cdof_out: wp.array2d[wp.spatial_vector],
    res_subtree_com_out: wp.array2d[wp.vec3],
    res_flexvert_xpos_out: wp.array2d[wp.vec3],
    res_contact_pos_out: wp.array[wp.vec3],
    res_contact_frame_out: wp.array[wp.mat33],
    res_efc_pos_out: wp.array2d[float],
    res_contact_dist_out: wp.array[float],
    res_contact_surfacevel_out: wp.array[wp.vec3],
    res_plastic_out: wp.array2d[float],
    friction_bar_out: wp.array[vec5],
    solref_bar_out: wp.array[wp.vec2],
    solimp_bar_out: wp.array[vec5],
    margin_bar_out: wp.array[float],
  ):
    cid = wp.tid()
    if cid >= nacon_in[0]:
      return
    geom, flex = contact_geom_in[cid], contact_flex_in[cid]
    if geom[0] >= 0 and geom[1] >= 0:
      return
    row = contact_efc_address_in[cid, 0]
    passive_contact = bool(False)
    if wp.static(passive_rows and mode == _RESIDUAL):
      passive_contact = (contact_type_in[cid] & ContactType.PASSIVE) != 0
    if row < 0 and not passive_contact:
      return
    world = contact_worldid_in[cid]
    dim = contact_dim_in[cid]
    state = int(0)
    force_ref = vec10()
    active = int(0)
    if not passive_contact:
      state = efc_state_in[world, row]
      for k in range(10):
        if k < contact_efc_address_in.shape[1]:
          r = contact_efc_address_in[cid, k]
          if r >= 0:
            force_ref[k] = efc_force_in[world, r]
            if efc_state_in[world, r] != ConstraintState.SATISFIED:
              active |= 1 << k
      if wp.static(noslip):
        # Rows noslip re-solved: stuck (1) or sliding (2).
        if dim < 2 or noslip_mode_in[world, row] == 0:
          return
      elif (elliptic and state == ConstraintState.SATISFIED) or (not elliptic and active == 0):
        return
    elem, vert = contact_elem_in[cid], contact_vert_in[cid]
    point = contact_pos_in[cid]
    # The same participants and barycentric weights are used in both residual passes.
    bodies, weights = body_matrix(-1), weight_matrix()
    if wp.static(interpolated):
      full_weights = weight_matrix()
    for side in range(2):
      if geom[side] >= 0 or flex_interp[flex[side]] == 0:
        side_bodies, side_weights = _participants(
          geom_bodyid,
          flex_dim,
          flex_vertadr,
          flex_elemdataadr,
          flex_vertbodyid,
          flex_elem,
          flexvert_xpos_in,
          geom[side],
          flex[side],
          elem[side],
          vert[side],
          point,
          world,
        )
        for k in range(4):
          bodies[side, k] = side_bodies[k]
          weights[side, k] = side_weights[k]
      if wp.static(interpolated):
        if geom[side] < 0 and flex_interp[flex[side]] != 0:
          _count, interp_bodies, interp_weights = support.add_flex_interp_weights(
            body_weldid,
            flex_dim,
            flex_interp,
            flex_cellnum,
            flex_celladr,
            flex_nodeadr,
            flex_vertadr,
            flex_elemdataadr,
            flex_nodebodyid,
            flex_cellempty,
            flex_elem,
            flex_vert0,
            flexvert_xpos_in,
            flex[side],
            elem[side],
            vert[side],
            point,
            world,
            1.0,
            False,
            0,
            support.vec_interp_body(-1),
            support.vec_interp_weight(),
          )
          bodies[side] = interp_bodies
          weights[side] = interp_weights
          full_weights[side] = interp_weights
          if wp.static(not sparse):
            # The dense forward Jacobian retains and renormalizes its top four bodies;
            # its impedance still uses the full interpolation. Differentiate both paths.
            top_bodies, top_weights = support._top4_interp(_count, interp_bodies, interp_weights)
            for k in range(wp.static(count)):
              weights[side, k] = 0.0
              for j in range(4):
                if bodies[side, k] >= 0 and bodies[side, k] == top_bodies[j]:
                  weights[side, k] = top_weights[j]
    # Rod sides (support.rod_contact_side_params): their twist joints, and, for separate
    # vertices, their vertices' motions in place of the barycentric ones.
    rod_on, rod_separate, rod_dof, rod_state, rod_end, rod_plane = (
      wp.vec2i(0),
      wp.vec2i(0),
      wp.vec2i(-1),
      wp.vec2i(-1),
      wp.vec2i(-1),
      wp.vec2i(0),
    )
    rod_v0, rod_v1, rod_chain = wp.vec2i(-1), wp.vec2i(-1), wp.vec2(1.0)
    if wp.static(rods):
      for side in range(2):
        on, separate, verts, dof_tw, chain_sgn, state_adr, end, plane = _rod_side(
          jnt_dofadr,
          geom_type,
          flex_vertadr,
          flex_elemadr,
          flex_elemnum,
          flex_elemdataadr,
          flex_plasticadr,
          flex_vertbodyid,
          flex_elem,
          flex_rod_has_twist,
          flex_rod_edgeadr,
          flex_rod_edgenum,
          flex_rodedge_jnt,
          flex_elem_rodedge,
          flex_vert_rodelem,
          plastic_in,
          flexvert_xpos_in,
          world,
          side,
          geom,
          flex,
          elem,
          vert,
        )
        rod_on[side] = int(on)
        rod_separate[side] = int(separate)
        rod_v0[side] = verts[0]
        rod_v1[side] = verts[1]
        rod_dof[side] = dof_tw
        rod_chain[side] = chain_sgn
        rod_state[side] = state_adr
        rod_end[side] = end
        rod_plane[side] = int(plane)
    # Gather spatial motions at the contact point, including each participant's weight.
    velocity, acceleration, z = wp.spatial_vector(), wp.spatial_vector(), wp.spatial_vector()
    invweight = float(0.0)
    weight_world = world % body_invweight0.shape[0]
    for side in range(2):
      sign = -1.0 if side == 0 else 1.0
      for k in range(wp.static(count)):
        body = bodies[side, k]
        if body >= 0:
          weight = weights[side, k]
          impedance_weight = weight
          if wp.static(interpolated):
            if geom[side] < 0 and flex_interp[flex[side]] != 0:
              impedance_weight = full_weights[side, k]
          invweight += impedance_weight * body_invweight0[weight_world, body][0]
          weld = body_weldid[body]
          start = body_dofadr[weld]
          simple = body_simple[weld] == 2
          dof = start + body_dofnum[weld] - 1
          if rod_separate[side] != 0:
            dof = -1
          offset = point - subtree_com_in[world, body_rootid[body]]
          while dof >= 0:
            column = cdof_in[world, dof]
            angular = wp.spatial_top(column)
            motion = sign * weight * wp.spatial_vector(angular, wp.spatial_bottom(column) + wp.cross(angular, offset))
            velocity += motion * qvel_in[world, dof]
            acceleration += motion * qacc_in[world, dof]
            if wp.static(not qacc_only and not noslip):
              z += motion * lam[world, dof]
            if simple:
              dof = dof - 1 if dof > start else -1
            else:
              dof = dof_parentid[dof]
    normal = contact_frame_in[cid][0]
    dist = contact_dist_in[cid]
    if not passive_contact:
      dist = efc_pos_in[world, row]
    if wp.static(rods):
      for side in range(2):
        if rod_on[side] != 0:
          rod_x0, rod_x1 = wp.vec3(flexvert_xpos_in[world, rod_v0[side]]), wp.vec3(flexvert_xpos_in[world, rod_v1[side]])
          rod_vel0, rod_acc0, rod_adj0 = _point_motions(
            body_rootid,
            body_weldid,
            body_dofnum,
            body_dofadr,
            body_simple,
            dof_parentid,
            qvel_in,
            qacc_in,
            subtree_com_in,
            cdof_in,
            lam,
            wp.static(not qacc_only and not noslip),
            world,
            flex_vertbodyid[rod_v0[side]],
            rod_x0,
          )
          rod_vel1, rod_acc1, rod_adj1 = _point_motions(
            body_rootid,
            body_weldid,
            body_dofnum,
            body_dofadr,
            body_simple,
            dof_parentid,
            qvel_in,
            qacc_in,
            subtree_com_in,
            cdof_in,
            lam,
            wp.static(not qacc_only and not noslip),
            world,
            flex_vertbodyid[rod_v1[side]],
            rod_x1,
          )
          rod_dof_tw = rod_dof[side]
          rod_tw_v, rod_tw_a, rod_tw_z = float(0.0), float(0.0), float(0.0)
          if rod_dof_tw >= 0:
            rod_tw_v, rod_tw_a = float(qvel_in[world, rod_dof_tw]), float(qacc_in[world, rod_dof_tw])
            if wp.static(not qacc_only and not noslip):
              rod_tw_z = float(lam[world, rod_dof_tw])
          rod_state_adr = rod_state[side]
          rod_t_state = wp.vec3(0.0)
          if rod_state_adr >= 0:
            rod_t_state = wp.vec3(
              plastic_in[world, rod_state_adr], plastic_in[world, rod_state_adr + 1], plastic_in[world, rod_state_adr + 2]
            )
          rod_sgn = wp.where(side == 0, -1.0, 1.0)
          rod_sep = rod_separate[side] != 0
          rod_pl = rod_plane[side] != 0
          velocity += _rod_motion(
            rod_x0,
            rod_x1,
            point,
            normal,
            dist,
            rod_t_state,
            rod_state_adr >= 0,
            rod_end[side],
            rod_pl,
            rod_sgn,
            rod_chain[side],
            rod_sep,
            rod_vel0,
            rod_vel1,
            rod_tw_v,
          )
          acceleration += _rod_motion(
            rod_x0,
            rod_x1,
            point,
            normal,
            dist,
            rod_t_state,
            rod_state_adr >= 0,
            rod_end[side],
            rod_pl,
            rod_sgn,
            rod_chain[side],
            rod_sep,
            rod_acc0,
            rod_acc1,
            rod_tw_a,
          )
          z += _rod_motion(
            rod_x0,
            rod_x1,
            point,
            normal,
            dist,
            rod_t_state,
            rod_state_adr >= 0,
            rod_end[side],
            rod_pl,
            rod_sgn,
            rod_chain[side],
            rod_sep,
            rod_adj0,
            rod_adj1,
            rod_tw_z,
          )
    frame, friction = contact_frame_in[cid], contact_friction_in[cid]
    # Under the discrete integrator, regularize_constraint's factor on the rows' D, held fixed.
    regularization = float(1.0)
    if wp.static(is_discrete) and not passive_contact:
      regularization = efc_D_in[world, row] / constraint_adjoint._contact_discrete_D(
        opt_disableflags,
        opt_timestep[world % opt_timestep.shape[0]],
        contact_solref_in[cid],
        contact_solimp_in[cid],
        efc_pos_in[world, row] - efc_margin_in[world, row],
        invweight,
        friction,
        opt_impratio_invsqrt[world % opt_impratio_invsqrt.shape[0]],
        dim,
        elliptic,
      )
    if wp.static(qacc_only):
      sensor_bar = vec10()
      for k in range(10):
        if k < contact_efc_address_in.shape[1]:
          r = contact_efc_address_in[cid, k]
          if r >= 0:
            sensor_bar[k] = force_bar_in[world, r]
      qacc_grad = wp.grad(constraint_adjoint._contact_force_contract)(
        frame,
        friction,
        velocity,
        acceleration,
        efc_pos_in[world, row] - efc_margin_in[world, row],
        opt_timestep[world % opt_timestep.shape[0]],
        opt_impratio_invsqrt[world % opt_impratio_invsqrt.shape[0]],
        invweight,
        contact_solref_in[cid],
        contact_solreffriction_in[cid],
        contact_solimp_in[cid],
        opt_disableflags,
        dim,
        state,
        active,
        sensor_bar,
        elliptic,
        contact_adhesion_in[cid],
        contact_surfacevel_in[cid],
        wp.static(is_discrete),
        regularization,
      )
      for side in range(2):
        sign = -1.0 if side == 0 else 1.0
        for k in range(wp.static(count)):
          body = bodies[side, k]
          if body >= 0:
            weld = body_weldid[body]
            start = body_dofadr[weld]
            simple = body_simple[weld] == 2
            dof = start + body_dofnum[weld] - 1
            if rod_separate[side] != 0:
              dof = -1
            offset = point - subtree_com_in[world, body_rootid[body]]
            while dof >= 0:
              column = cdof_in[world, dof]
              angular = wp.spatial_top(column)
              motion = wp.spatial_vector(angular, wp.spatial_bottom(column) + wp.cross(angular, offset))
              wp.atomic_add(
                res_qvel_out, world, dof, sign * weights[side, k] * wp.dot(motion, qacc_grad[3])
              )  # kernel_analyzer: ignore[atomic]
              if simple:
                dof = dof - 1 if dof > start else -1
              else:
                dof = dof_parentid[dof]
      if wp.static(rods):
        for side in range(2):
          if rod_on[side] != 0:
            _rod_side_bar(
              body_rootid,
              body_weldid,
              body_dofnum,
              body_dofadr,
              body_simple,
              dof_parentid,
              flex_vertbodyid,
              qvel_in,
              plastic_in,
              qacc_in,
              subtree_com_in,
              cdof_in,
              flexvert_xpos_in,
              lam,
              True,
              world,
              row,
              side,
              wp.vec2i(rod_v0[side], rod_v1[side]),
              rod_dof[side],
              rod_chain[side],
              rod_state[side],
              rod_end[side],
              rod_plane[side] != 0,
              rod_separate[side] != 0,
              point,
              normal,
              dist,
              wp.spatial_vector(),
              qacc_grad[3],
              wp.spatial_vector(),
              res_qvel_out,
              res_cdof_out,
              res_subtree_com_out,
              res_flexvert_xpos_out,
              res_efc_pos_out,
              res_contact_dist_out,
              res_plastic_out,
            )
      return
    if passive_contact:
      # The stiffness, a participant mass's, is held fixed (passive._flex_contact_stiffness).
      stiffness = passive._flex_contact_stiffness(
        body_weldid,
        body_dofnum,
        body_dofadr,
        body_subtreemass,
        body_invweight0,
        geom_bodyid,
        flex_dim,
        flex_vertadr,
        flex_vertnum,
        flex_elemadr,
        flex_elemdataadr,
        flex_vertbodyid,
        flex_elem,
        flexvert_weight0,
        flexelem_weight0,
        M_rownnz,
        M_rowadr,
        M_in,
        flex_contact_scale_in,
        world,
        geom[0],
        geom[1],
        flex[0],
        flex[1],
        elem[0],
        elem[1],
        vert[0],
        vert[1],
        con_mult_in[cid],
      )
      if stiffness <= 0.0:
        return
      dt = opt_timestep[world % opt_timestep.shape[0]]
      mu = friction[0]
      normal_force = -stiffness * wp.min(dist, 0.0)
      tangent = efm_con_stride >= 3 and dim >= 3 and normal_force > 0.0 and mu > 0.0
      if tangent:
        tangent = dist - dt * constraint_adjoint._proj_row_spatial(velocity, frame, 0) <= 0.0
      passive_grad = wp.grad(_passive_contact_contract)(frame, velocity, acceleration, z, dist, stiffness, mu, dt, tangent)
      frame_bar, friction_bar = passive_grad[0], vec5(passive_grad[6], 0.0, 0.0, 0.0, 0.0)
      solref_bar, solimp_bar = wp.vec2(), vec5()
      pos_bar, surfacevel_bar = passive_grad[4], wp.vec3()
      velocity_bar, acceleration_bar = passive_grad[1], passive_grad[2]
      adjoint_bar, invweight_bar = passive_grad[3], float(0.0)
    elif wp.static(noslip):
      # Stuck: noslip's multipliers v; sliding: the sensors and J w weight phi.
      sliding = noslip_mode_in[world, row] == 2
      row_weight = vec5(0.0)
      for k in range(1, 6):
        if k < dim:
          if sliding:
            row_weight[k - 1] = noslip_Jw_in[world, row + k] + noslip_s_in[world, row + k]
          else:
            row_weight[k - 1] = noslip_v_in[world, row + k]
      noslip_grad = wp.grad(constraint_adjoint.noslip_elliptic_contract)(
        frame,
        friction,
        velocity,
        acceleration,
        efc_pos_in[world, row] - efc_margin_in[world, row],
        contact_surfacevel_in[cid],
        opt_timestep[world % opt_timestep.shape[0]],
        contact_solref_in[cid],
        contact_solreffriction_in[cid],
        contact_solimp_in[cid],
        opt_disableflags,
        dim,
        sliding,
        efc_force_in[world, row],
        row_weight,
      )
      frame_bar, friction_bar = noslip_grad[0], noslip_grad[1]
      solref_bar, solimp_bar = noslip_grad[7] + noslip_grad[8], noslip_grad[9]
      pos_bar, surfacevel_bar = noslip_grad[4], noslip_grad[5]
      velocity_bar, acceleration_bar = noslip_grad[2], noslip_grad[3]
      adjoint_bar, invweight_bar = wp.spatial_vector(), float(0.0)
    else:
      # Differentiate both factors of -lambda.T J.T force at the saved solver solution.
      jacobian_grad = wp.grad(constraint_adjoint._contact_jacobian_contract)(frame, friction, z, force_ref, dim, elliptic)
      # A sensor's efc_force cotangent adds to the residual's, as in _contact_residual.
      force_bar = jacobian_grad[3]
      if wp.static(force_cotangent):
        for k in range(10):
          if k < contact_efc_address_in.shape[1]:
            r = contact_efc_address_in[cid, k]
            if r >= 0:
              force_bar[k] = force_bar[k] - force_bar_in[world, r]
      force_grad = wp.grad(constraint_adjoint._contact_force_contract)(
        frame,
        friction,
        velocity,
        acceleration,
        efc_pos_in[world, row] - efc_margin_in[world, row],
        opt_timestep[world % opt_timestep.shape[0]],
        opt_impratio_invsqrt[world % opt_impratio_invsqrt.shape[0]],
        invweight,
        contact_solref_in[cid],
        contact_solreffriction_in[cid],
        contact_solimp_in[cid],
        opt_disableflags,
        dim,
        state,
        active,
        force_bar,
        elliptic,
        contact_adhesion_in[cid],
        contact_surfacevel_in[cid],
        wp.static(is_discrete),
        regularization,
      )
      frame_bar, friction_bar = jacobian_grad[0] + force_grad[0], jacobian_grad[1] + force_grad[1]
      solref_bar, solimp_bar = force_grad[8] + force_grad[9], force_grad[10]
      pos_bar, surfacevel_bar = force_grad[4], force_grad[18]
      velocity_bar, acceleration_bar = force_grad[2], force_grad[3]
      adjoint_bar, invweight_bar = jacobian_grad[2], force_grad[7]
    res_contact_frame_out[cid] += frame_bar
    if res_contact_surfacevel_out:
      res_contact_surfacevel_out[cid] += surfacevel_bar
    if friction_bar_out:
      friction_bar_out[cid] += friction_bar
      solref_bar_out[cid] += solref_bar
      solimp_bar_out[cid] += solimp_bar
      if not passive_contact:
        margin_bar_out[cid] -= pos_bar
    if passive_contact:
      res_contact_dist_out[cid] += pos_bar
    else:
      wp.atomic_add(res_efc_pos_out, world, row, pos_bar)  # kernel_analyzer: ignore[atomic]
    # Scatter the motion cotangents, then differentiate the barycentric interpolation.
    point_bar = wp.vec3()
    for side in range(2):
      sign = -1.0 if side == 0 else 1.0
      weight_bar = weight_vector()
      for k in range(wp.static(count)):
        body = bodies[side, k]
        if body >= 0:
          weight = weights[side, k]
          weld = body_weldid[body]
          root = body_rootid[body]
          start = body_dofadr[weld]
          simple = body_simple[weld] == 2
          dof = start + body_dofnum[weld] - 1
          if rod_separate[side] != 0:
            dof = -1
          offset = point - subtree_com_in[world, root]
          while dof >= 0:
            column = cdof_in[world, dof]
            angular = wp.spatial_top(column)
            motion = wp.spatial_vector(angular, wp.spatial_bottom(column) + wp.cross(angular, offset))
            motion_bar = (
              qvel_in[world, dof] * velocity_bar + qacc_in[world, dof] * acceleration_bar + lam[world, dof] * adjoint_bar
            )
            weight_bar[k] += sign * wp.dot(motion, motion_bar)
            wp.atomic_add(
              res_qvel_out, world, dof, sign * weight * wp.dot(motion, velocity_bar)
            )  # kernel_analyzer: ignore[atomic]
            motion_bar *= sign * weight
            angular_bar, linear_bar = wp.spatial_top(motion_bar), wp.spatial_bottom(motion_bar)
            wp.atomic_add(
              res_cdof_out, world, dof, wp.spatial_vector(angular_bar + wp.cross(offset, linear_bar), linear_bar)
            )  # kernel_analyzer: ignore[atomic]
            wp.atomic_add(res_subtree_com_out, world, root, wp.cross(angular, linear_bar))  # kernel_analyzer: ignore[atomic]
            point_bar += wp.cross(linear_bar, angular)
            if simple:
              dof = dof - 1 if dof > start else -1
            else:
              dof = dof_parentid[dof]
      if wp.static(interpolated and not sparse):
        if geom[side] < 0 and flex_interp[flex[side]] != 0:
          selected, contraction = float(0.0), float(0.0)
          for k in range(wp.static(count)):
            if weights[side, k] != 0.0:
              selected += full_weights[side, k]
              contraction += weights[side, k] * weight_bar[k]
          for k in range(wp.static(count)):
            weight_bar[k] = (weight_bar[k] - contraction) / selected if weights[side, k] != 0.0 else 0.0
      for k in range(wp.static(count)):
        if bodies[side, k] >= 0:
          weight_bar[k] += invweight_bar * body_invweight0[weight_world, bodies[side, k]][0]
      if geom[side] < 0 and vert[side] < 0:
        ids = _element_indices(flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flex[side], elem[side], vert[side])
        points = _element_points(flexvert_xpos_in, world, ids)
        element_bar = wp.vec4(weight_bar[0], weight_bar[1], weight_bar[2], weight_bar[3])
        if wp.static(interpolated):
          f = flex[side]
          if flex_interp[f] != 0:
            bary = _element_weights(points, point, flex_dim[f])
            coord = wp.vec3()
            for k in range(4):
              if ids[k] >= 0:
                coord += bary[k] * flex_vert0[ids[k]]
            coord_bar = _interpolation_coordinate_bar(
              flex_nodebodyid,
              flex_cellempty,
              flex_celladr[f],
              coord,
              flex_cellnum[f],
              flex_nodeadr[f],
              flex_interp[f] < 0,
              bodies[side],
              weight_bar,
            )
            for k in range(4):
              element_bar[k] = wp.dot(coord_bar, flex_vert0[ids[k]]) if ids[k] >= 0 else 0.0
        points_bar, weight_point_bar, _seed_bar, _dim_bar = wp.grad(_weights_contract)(
          points, point, element_bar, flex_dim[flex[side]]
        )
        for k in range(4):
          if ids[k] >= 0:
            wp.atomic_add(res_flexvert_xpos_out, world, ids[k], points_bar[k])  # kernel_analyzer: ignore[atomic]
        point_bar += weight_point_bar
    if wp.static(rods):
      for side in range(2):
        if rod_on[side] != 0:
          rod_point_bar, rod_normal_bar = _rod_side_bar(
            body_rootid,
            body_weldid,
            body_dofnum,
            body_dofadr,
            body_simple,
            dof_parentid,
            flex_vertbodyid,
            qvel_in,
            plastic_in,
            qacc_in,
            subtree_com_in,
            cdof_in,
            flexvert_xpos_in,
            lam,
            False,
            world,
            wp.where(passive_contact, -1 - cid, row),
            side,
            wp.vec2i(rod_v0[side], rod_v1[side]),
            rod_dof[side],
            rod_chain[side],
            rod_state[side],
            rod_end[side],
            rod_plane[side] != 0,
            rod_separate[side] != 0,
            point,
            normal,
            dist,
            velocity_bar,
            acceleration_bar,
            adjoint_bar,
            res_qvel_out,
            res_cdof_out,
            res_subtree_com_out,
            res_flexvert_xpos_out,
            res_efc_pos_out,
            res_contact_dist_out,
            res_plastic_out,
          )
          point_bar += rod_point_bar
          res_contact_frame_out[cid] += wp.matrix_from_rows(rod_normal_bar, wp.vec3(), wp.vec3())
    res_contact_pos_out[cid] += point_bar

  return kernel


def _residual_inputs(m: Model, d: Data, efc_state: wp.array, lam: wp.array, force_bar: wp.array, noslip=(None,) * 4):
  # The passive contacts' stiffness inputs, as passive.build_efm_contact computes them.
  if passive.flex_passive_contact(m) and d.naconmax > 0:
    stiffness = passive.flex_contact_stiffness_inputs(m, d)
  else:
    stiffness = (wp.empty((d.nworld, 0), dtype=float), wp.empty(0, dtype=int))
  return [
    m.opt.timestep,
    m.opt.disableflags,
    m.opt.impratio_invsqrt,
    m.body_rootid,
    m.body_weldid,
    m.body_dofnum,
    m.body_dofadr,
    m.body_simple,
    m.body_subtreemass,
    m.body_invweight0,
    m.jnt_dofadr,
    m.dof_parentid,
    m.geom_type,
    m.geom_bodyid,
    m.flex_dim,
    m.flex_interp,
    m.flex_cellnum,
    m.flex_celladr,
    m.flex_nodeadr,
    m.flex_vertadr,
    m.flex_vertnum,
    m.flex_elemadr,
    m.flex_elemnum,
    m.flex_elemdataadr,
    m.flex_plasticadr,
    m.flex_nodebodyid,
    m.flex_vertbodyid,
    m.flex_cellempty,
    m.flex_elem,
    m.flexvert_weight0,
    m.flexelem_weight0,
    m.flex_vert0,
    m.M_rownnz,
    m.M_rowadr,
    m.efm_con_stride,
    m.flex_rod_has_twist,
    m.flex_rod_edgeadr,
    m.flex_rod_edgenum,
    m.flex_rodedge_jnt,
    m.flex_elem_rodedge,
    m.flex_vert_rodelem,
    d.qvel,
    d.plastic,
    d.qacc,
    d.subtree_com,
    d.cdof,
    d.flexvert_xpos,
    d.M,
    d.contact.dist,
    d.contact.pos,
    d.contact.frame,
    d.contact.friction,
    d.contact.solref,
    d.contact.solreffriction,
    d.contact.solimp,
    d.contact.dim,
    d.contact.geom,
    d.contact.flex,
    d.contact.elem,
    d.contact.vert,
    d.contact.efc_address,
    d.contact.worldid,
    d.contact.type,
    d.contact.adhesion,
    d.contact.surfacevel,
    d.efc.pos,
    d.efc.margin,
    d.efc.D,
    d.efc.force,
    efc_state,
    d.nacon,
    lam,
    m.opt.cone == ConeType.ELLIPTIC,
    force_bar,
    *noslip,
    *stiffness,
  ]


def _launch_residual(m: Model, d: Data, mode: int, inputs: list, bc: BackwardContext):
  """Launches the residual kernel in mode, then the contact material parameters' reverse."""
  material_grad = any(getattr(m, name).requires_grad for name in PARAMETER_FIELDS[1:] + ("geom_friction",))
  material_bars = [wp.zeros(d.naconmax, dtype=dtype) if material_grad else None for dtype in (vec5, wp.vec2, vec5, float)]
  wp.launch(
    _residual(
      bool(m.nflexnode),
      m.is_sparse,
      bc.sensor_force_cotangent and mode == _RESIDUAL,
      mode,
      bool(m.nflexrodhinge),
      m.opt.integrator == IntegratorType.DISCRETE,
      passive.flex_passive_contact(m) and m.opt.integrator == IntegratorType.DISCRETE,
    ),
    dim=d.naconmax,
    inputs=inputs,
    outputs=[
      bc.res_qvel,
      bc.adj_cdof,
      bc.adj_subtree_com,
      bc.res_flexvert_xpos,
      bc.adj_contact_pos,
      bc.adj_contact_frame,
      bc.adj_efc_pos,
      bc.adj_contact_dist,
      bc.res_contact_surfacevel if m.flg_surfacevel else None,
      bc.res_plastic,
      *material_bars,
    ],
  )
  if material_grad:
    names = (
      "geom_priority",
      "geom_solref",
      "geom_solimp",
      "geom_friction",
      "flex_priority",
      "flex_solref",
      "flex_solimp",
      "flex_friction",
      "flex_margin",
    )
    pairs = [(m.opt.fricmix, None), (m.opt.solmix, None)]
    pairs += [
      (getattr(m, name), getattr(m, name).grad if name in PARAMETER_FIELDS + ("geom_friction",) else None) for name in names
    ]
    pairs += [(value, None) for value in (d.contact.geom, d.contact.flex, d.contact.worldid, d.nacon, *material_bars)]
    phi = wp.empty(d.naconmax, dtype=float)
    adjoint_util._launch_vjp(_material_contract, d.naconmax, pairs, [phi], [wp.full(d.naconmax, -1.0)])


def residual(m: Model, d: Data, lam: wp.array, bc: BackwardContext):
  """Accumulates flex-contact residual cotangents at the recorded solver solution."""
  force_bar = bc.sensor_adj_efc_force if bc.sensor_force_cotangent else None
  _launch_residual(m, d, _RESIDUAL, _residual_inputs(m, d, d.efc.state, lam, force_bar), bc)


def noslip_elliptic(m: Model, d: Data, mode: wp.array, v: wp.array, Jw: wp.array, s: wp.array, bc: BackwardContext):
  """Adds the noslip final pass's elliptic friction terms of flex contacts (see noslip_adjoint)."""
  # The mode reads no solver adjoint; qvel only fills the unused lam slot.
  _launch_residual(m, d, _NOSLIP_ELLIPTIC, _residual_inputs(m, d, d.efc.state, d.qvel, None, (mode, v, Jw, s)), bc)


@wp.func
def _primitive_geometry(
  # In:
  kind: int,
  pos: wp.vec3,
  quat: wp.quat,
  size: wp.vec3,
  element: mat43,
  dim: int,
  radius: float,
  margin: float,
  reference: wp.vec3,
  nbr_mask: int,
  neighbors: wp.mat33,
) -> tuple[float, wp.vec3, wp.vec3]:
  rotation = math.quat_to_mat(quat)
  a, b, c = element[0], element[1], element[2]
  if kind == GeomType.PLANE:
    normal = rotation[:, 2]
    distance, point = collision_primitive_core.plane_sphere(normal, pos, a, radius)
    return distance, point, normal
  if dim == 1:
    # The edge's capsule, as collision_flex._flex_narrowphase_elem_detect builds it.
    center, edge = 0.5 * (a + b), a - b
    length = wp.length(edge)
    axis = wp.vec3(0.0, 0.0, 1.0)
    if length > MJ_MINVAL:
      axis = edge / length
    if kind == GeomType.SPHERE:
      return collision_primitive_core.sphere_capsule(pos, rotation[:, 2], size[0], center, axis, radius, 0.5 * length)
    if kind == GeomType.CAPSULE:
      edge_distances, edge_points, edge_normals = collision_primitive_core.capsule_capsule(
        pos, rotation[:, 2], size[0], size[1], center, axis, radius, 0.5 * length
      )
    else:
      edge_distances, edge_points, edge_box_normals = collision_primitive_core.capsule_box(
        center, axis, radius, 0.5 * length, pos, rotation, size
      )
      edge_normals = -edge_box_normals
    chosen, best = int(0), float(1.0e30)
    for i in range(2):
      if edge_distances[i] < margin:
        error = wp.length_sq(edge_points[i] - reference)
        if error < best:
          chosen, best = i, error
    return edge_distances[chosen], edge_points[chosen], edge_normals[chosen]
  if dim == 3:
    half = size[1] if kind == GeomType.CAPSULE else 0.0
    axis = rotation[:, 2]
    valid, distance, point, normal = collision_primitive_core.capsule_tetrahedron(
      pos - half * axis, pos + half * axis, size[0], a, b, c, element[3], radius
    )
    if not valid:
      return wp.nan, a * wp.nan, wp.vec3(wp.nan)
    return distance, point, normal
  if kind == GeomType.SPHERE:
    return collision_primitive_core.sphere_triangle(pos, size[0], a, b, c, radius, margin)
  if kind == GeomType.CAPSULE:
    count, distances, points, normals = collision_primitive_core.capsule_triangle(
      pos,
      rotation[:, 2],
      size[0],
      size[1],
      a,
      b,
      c,
      radius,
      margin,
      nbr_mask,
      neighbors[0],
      neighbors[1],
      neighbors[2],
    )
    chosen = int(0)
    best = float(1.0e30)
    for i in range(8):
      if i < count and distances[i] <= margin:
        error = wp.length_sq(points[i] - reference)
        if error < best:
          chosen, best = i, error
    return distances[chosen], points[chosen], normals[chosen]
  # Boxes too: their triangle contacts come from collision_primitive_core's staged SAT and clipping
  # (box_triangle_sat and the stages after it), whose loops the reverse does not replay.
  return wp.nan, wp.vec3(wp.nan), wp.vec3(wp.nan)


@wp.kernel
def _geometry_contract(
  # Model:
  geom_type: wp.array[int],
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  flex_dim: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_elemadr: wp.array[int],
  flex_elemnum: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_elemedgeadr: wp.array[int],
  flex_edgeflap: wp.array[wp.vec2i],
  flex_elem: wp.array[int],
  flex_elemedge: wp.array[int],
  flex_radius: wp.array[float],
  mesh_vertadr: wp.array[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_polynormal: wp.array[wp.vec3],
  flex_rod_is_box: wp.array[bool],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_elem_rodedge: wp.array[wp.vec2i],
  flex_vert_rodelem: wp.array[int],
  # Data in:
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  flexvert_xpos_in: wp.array2d[wp.vec3],
  contact_pos_in: wp.array[wp.vec3],
  contact_frame_in: wp.array[wp.mat33],
  contact_includemargin_in: wp.array[float],
  contact_geom_in: wp.array[wp.vec2i],
  contact_flex_in: wp.array[wp.vec2i],
  contact_elem_in: wp.array[wp.vec2i],
  contact_vert_in: wp.array[wp.vec2i],
  contact_efc_address_in: wp.array2d[int],
  contact_worldid_in: wp.array[int],
  contact_type_in: wp.array[int],
  nacon_in: wp.array[int],
  # In:
  convex_normal: wp.array[wp.vec3],
  convex_feature: wp.array[wp.vec4i],
  self_feature0: wp.array[wp.vec3i],
  self_feature1: wp.array[wp.vec3i],
  self_weight0: wp.array[wp.vec4],
  self_weight1: wp.array[wp.vec4],
  self_valid: wp.array[bool],
  edge_ok: wp.array2d[int],
  pos_bar: wp.array[wp.vec3],
  frame_bar: wp.array[wp.mat33],
  distance_bar: wp.array2d[float],
  dist_bar: wp.array[float],
  # Out:
  phi_out: wp.array[float],
):
  cid = wp.tid()
  if cid >= nacon_in[0]:
    return
  geom, flex = contact_geom_in[cid], contact_flex_in[cid]
  if geom[0] >= 0 and geom[1] >= 0:
    return
  row = contact_efc_address_in[cid, 0]
  world = contact_worldid_in[cid]
  has_seed, distance_seed = _distance_seed(contact_type_in, distance_bar, dist_bar, cid, world, row)
  position_seed, frame_seed = pos_bar[cid], frame_bar[cid]
  if not has_seed or not _has_geometry_adjoint(position_seed, frame_seed, distance_seed):
    return
  elem, vert = contact_elem_in[cid], contact_vert_in[cid]
  b = _element_points(
    flexvert_xpos_in, world, _element_indices(flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flex[1], elem[1], vert[1])
  )
  radius1 = flex_radius[flex[1]]
  if edge_ok:
    boxed, _boxed1 = _rod_box_contact(
      geom_type,
      flex_dim,
      flex_vertadr,
      flex_elemadr,
      flex_elemnum,
      flex_elemdataadr,
      flex_elem,
      flex_rod_is_box,
      flex_rod_edgeadr,
      flex_rod_edgenum,
      flex_elem_rodedge,
      flex_vert_rodelem,
      flexvert_xpos_in,
      edge_ok,
      world,
      geom,
      flex,
      elem,
      vert,
    )
    if boxed:
      return  # _rod_box_geometry
  if geom[0] >= 0:
    kind, dim = geom_type[geom[0]], flex_dim[flex[1]]
    if _uses_ccd(kind, dim, b):
      if not self_valid or not self_valid[cid]:
        phi_out[cid] = wp.dot(b[0], wp.vec3(wp.nan))
        return
      rotation = math.quat_to_mat(geom_xquat_in[world, geom[0]])
      replay_kind = kind
      if kind == GeomType.MESH:
        mesh = geom_dataid[world % geom_dataid.shape[0], geom[0]]
        a = mat43()
        for i in range(3):
          a[i] = geom_xpos_in[world, geom[0]] + rotation * mesh_vert[mesh_vertadr[mesh] + self_feature0[cid][i]]
        g0 = _affine_element(a, wp.vec3i(0, 1, 2), self_weight0[cid])
        replay_kind = int(GeomType.HFIELD)
      else:
        g0 = Geom()
        g0.pos = geom_xpos_in[world, geom[0]]
        g0.rot = rotation
        g0.size = geom_size[world % geom_size.shape[0], geom[0]]
      if dim == 1 and kind != GeomType.MESH:
        # The edge's capsule, its radius in the support (see _prepare_features).
        distance, p0, p1, normal = collision_gjk._contact_geometry(
          g0, _edge_capsule(b, radius1), replay_kind, int(GeomType.CAPSULE), convex_feature[cid], convex_normal[cid]
        )
        point = 0.5 * (p0 + p1)
      else:
        g1 = _affine_element(_segment_triangle(b, dim), self_feature1[cid], self_weight1[cid])
        core_distance, p0, p1, normal = collision_gjk._contact_geometry(
          g0, g1, replay_kind, int(GeomType.HFIELD), convex_feature[cid], convex_normal[cid]
        )
        distance = core_distance - radius1
        point = 0.5 * (p0 + p1 - radius1 * normal)
      if dim == 2:
        if kind == GeomType.CYLINDER:
          normal = collision_flex._fix_cylinder_normal(g0.pos, rotation, g0.size, point, normal)
        elif kind == GeomType.ELLIPSOID:
          normal = collision_flex._fix_ellipsoid_normal(g0.pos, rotation, g0.size, point, normal)
      if kind == GeomType.MESH and convex_feature[cid][3] != 0:
        face = convex_feature[cid][3]
        normal = wp.sign(float(face)) * wp.normalize(rotation * mesh_polynormal[wp.abs(face) - 1])
    else:
      nbr_mask, neighbors = int(0), wp.mat33()
      if dim == 2 and kind == GeomType.CAPSULE:
        flexid = flex[1]
        ee_adr = flex_elemedgeadr[flexid]
        if ee_adr >= 0 and flex_elemedge.shape[0] > 0 and flex_edgeflap.shape[0] > 0:
          vertadr = flex_vertadr[flexid]
          indices = _element_indices(flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flexid, elem[1], -1)
          for k in range(3):
            flap = flex_edgeflap[flex_edgeadr[flexid] + flex_elemedge[ee_adr + elem[1] * 3 + k]]
            if flap[0] >= 0 and flap[1] >= 0:
              vertex = indices[k] - vertadr
              opposite = flap[1] if flap[0] == vertex else flap[0]
              neighbors[k] = flexvert_xpos_in[world, vertadr + opposite]
              nbr_mask = nbr_mask | (1 << k)
      distance, point, normal = _primitive_geometry(
        kind,
        geom_xpos_in[world, geom[0]],
        geom_xquat_in[world, geom[0]],
        geom_size[world % geom_size.shape[0], geom[0]],
        b,
        dim,
        radius1,
        contact_includemargin_in[cid],
        contact_pos_in[cid],
        nbr_mask,
        neighbors,
      )
  else:
    a = _element_points(
      flexvert_xpos_in, world, _element_indices(flex_dim, flex_vertadr, flex_elemdataadr, flex_elem, flex[0], elem[0], vert[0])
    )
    if not self_valid or not self_valid[cid]:
      phi_out[cid] = wp.dot(a[0] + b[0], wp.vec3(wp.nan, wp.nan, wp.nan))
      return
    distance, point, normal = _self_geometry(
      a,
      b,
      self_feature0[cid],
      self_feature1[cid],
      self_weight0[cid],
      self_weight1[cid],
      contact_frame_in[cid][0],
      flex_radius[flex[0]],
      radius1,
    )
  phi_out[cid] = distance * distance_seed + wp.dot(point, position_seed) + wp.ddot(make_frame(normal), frame_seed)


@wp.kernel
def _rod_box_directors(
  # Model:
  flex_vertadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_rod_is_box: wp.array[bool],
  flex_rod_root_clamped: wp.array[bool],
  flex_rod_tail_clamped: wp.array[bool],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_rodedge_vert: wp.array[wp.vec2i],
  # Data in:
  plastic_in: wp.array2d[float],
  xquat_in: wp.array2d[wp.quat],
  flexvert_xpos_in: wp.array2d[wp.vec3],
  flex_rod_frame0_loc_in: wp.array3d[wp.vec3],
  flex_rod_frame0_ref_in: wp.array3d[wp.vec3],
  flex_rod_tail_loc_in: wp.array3d[wp.vec3],
  # Out:
  edge_t_out: wp.array2d[wp.vec3],
  edge_u_out: wp.array2d[wp.vec3],
  edge_v_out: wp.array2d[wp.vec3],
  edge_ok_out: wp.array2d[int],
):
  """The directors of a box-section rod's edges, as support.rod_box_elem reads them.

  support.rod_edge_director walks back to the nearest anchored edge (a clamped end, or one with a
  carried state) and transports forward; streaming the chain as support.rod_chain_edge_director
  does gives the same directors. Warp mis-differentiates variables reassigned inside dynamic loops,
  so each edge reads its predecessor's director and validity from the outputs, which a forward
  launch fills before the reverse replays (it skips array stores).
  """
  w, f = wp.tid()
  eadr = flex_rod_edgeadr[f]
  if not flex_rod_is_box[f] or eadr < 0:
    return
  for e in range(flex_rod_edgenum[f]):
    prev = eadr + wp.max(e - 1, 0)
    ok, anchored, _tp, t, u, v, _l = support.rod_chain_edge_director(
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
      flexvert_xpos_in,
      flex_rod_frame0_loc_in,
      flex_rod_frame0_ref_in,
      flex_rod_tail_loc_in,
      w,
      f,
      e,
      edge_t_out[w, prev],
      edge_u_out[w, prev],
    )
    # An edge transported from its predecessor fails with it.
    if not anchored and e > 0 and edge_ok_out[w, prev] == 0:
      ok = False
    edge_t_out[w, eadr + e] = t
    edge_u_out[w, eadr + e] = u
    edge_v_out[w, eadr + e] = v
    edge_ok_out[w, eadr + e] = wp.where(ok, 1, 0)


@wp.func
def _rod_box_elem(
  # Model:
  flex_dim: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_elemadr: wp.array[int],
  flex_elemnum: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_elem: wp.array[int],
  flex_rod_is_box: wp.array[bool],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_elem_rodedge: wp.array[wp.vec2i],
  # Data in:
  flexvert_xpos_in: wp.array2d[wp.vec3],
  # In:
  edge_ok: wp.array2d[int],
  world: int,
  f: int,
  e: int,
) -> tuple[bool, wp.vec2i, int, float]:
  """Whether element e of flex f collides as a box, as support.rod_box_elem decides.

  Returns the element's vertices, its chain edge and the edge's orientation sign.
  """
  fail = wp.vec2i(-1)
  if f < 0 or flex_dim[f] != 1 or not flex_rod_is_box[f] or e < 0 or e >= flex_elemnum[f]:
    return False, fail, -1, 0.0
  info = flex_elem_rodedge[flex_elemadr[f] + e]
  if info[0] < 0 or info[0] >= flex_rod_edgenum[f]:
    return False, fail, -1, 0.0
  edge = flex_rod_edgeadr[f] + info[0]
  if edge_ok[world, edge] == 0:
    return False, fail, -1, 0.0
  va = flex_vertadr[f]
  ed = flex_elemdataadr[f] + 2 * e
  verts = wp.vec2i(va + flex_elem[ed], va + flex_elem[ed + 1])
  if wp.length(flexvert_xpos_in[world, verts[1]] - flexvert_xpos_in[world, verts[0]]) < MJ_MINVAL:
    return False, fail, -1, 0.0
  return True, verts, edge, float(info[1])


@wp.func
def _rod_box_contact(
  # Model:
  geom_type: wp.array[int],
  flex_dim: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_elemadr: wp.array[int],
  flex_elemnum: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_elem: wp.array[int],
  flex_rod_is_box: wp.array[bool],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_elem_rodedge: wp.array[wp.vec2i],
  flex_vert_rodelem: wp.array[int],
  # Data in:
  flexvert_xpos_in: wp.array2d[wp.vec3],
  # In:
  edge_ok: wp.array2d[int],
  world: int,
  geom: wp.vec2i,
  flex: wp.vec2i,
  elem: wp.vec2i,
  vert: wp.vec2i,
) -> tuple[bool, bool]:
  """Whether a contact involves a box-section rod element's box, and whether its second side does.

  A plane collides a vertex with its element's box corners; spheres, capsules and boxes collide the
  element's box (collision_flex._collide_geom_box_rod_detect), the other geoms its capsule. Rod
  elements collide box-box, or capsule-box when one side is round.
  """
  if geom[0] >= 0:
    if geom[1] >= 0:
      return False, False
    kind = geom_type[geom[0]]
    if kind != GeomType.PLANE and kind != GeomType.SPHERE and kind != GeomType.CAPSULE and kind != GeomType.BOX:
      return False, False
    e = elem[1]
    if kind == GeomType.PLANE:
      if vert[1] < 0 or flex[1] < 0:
        return False, False
      e = flex_vert_rodelem[flex_vertadr[flex[1]] + vert[1]]
    ok, _v, _e, _s = _rod_box_elem(
      flex_dim,
      flex_vertadr,
      flex_elemadr,
      flex_elemnum,
      flex_elemdataadr,
      flex_elem,
      flex_rod_is_box,
      flex_rod_edgeadr,
      flex_rod_edgenum,
      flex_elem_rodedge,
      flexvert_xpos_in,
      edge_ok,
      world,
      flex[1],
      e,
    )
    return ok, ok
  if flex[0] < 0 or flex[1] < 0 or flex_dim[flex[0]] != 1 or flex_dim[flex[1]] != 1:
    return False, False
  ok0, _v0, _e0, _s0 = _rod_box_elem(
    flex_dim,
    flex_vertadr,
    flex_elemadr,
    flex_elemnum,
    flex_elemdataadr,
    flex_elem,
    flex_rod_is_box,
    flex_rod_edgeadr,
    flex_rod_edgenum,
    flex_elem_rodedge,
    flexvert_xpos_in,
    edge_ok,
    world,
    flex[0],
    elem[0],
  )
  ok1, _v1, _e1, _s1 = _rod_box_elem(
    flex_dim,
    flex_vertadr,
    flex_elemadr,
    flex_elemnum,
    flex_elemdataadr,
    flex_elem,
    flex_rod_is_box,
    flex_rod_edgeadr,
    flex_rod_edgenum,
    flex_elem_rodedge,
    flexvert_xpos_in,
    edge_ok,
    world,
    flex[1],
    elem[1],
  )
  return ok0 or ok1, ok1


@wp.func
def _rod_box_pose(x0: wp.vec3, x1: wp.vec3, theta: float, t: wp.vec3, u: wp.vec3, v: wp.vec3, sgn: float, half: wp.vec2):
  """support.rod_box_elem's box: the director turned by the twist, its axis along the edge."""
  ct, st = wp.cos(theta), wp.sin(theta)
  m1 = ct * u + st * v
  m2 = -st * u + ct * v
  rot = wp.matrix_from_cols(m1, sgn * m2, sgn * t)
  return 0.5 * (x0 + x1), rot, wp.vec3(half[0], half[1], 0.5 * wp.length(x1 - x0))


@wp.func
def _rod_box_plane(normal: wp.vec3, plane_pos: wp.vec3, vert: wp.vec3, rot: wp.mat33, half: wp.vec2, corner: int):
  """One of the two box corners collision_flex._flex_plane_narrowphase collides with a plane."""
  m1 = wp.vec3(rot[0, 0], rot[1, 0], rot[2, 0])
  m2 = wp.vec3(rot[0, 1], rot[1, 1], rot[2, 1])
  n1, n2 = wp.dot(normal, m1), wp.dot(normal, m2)
  c1 = wp.where(n1 >= 0.0, -half[0], half[0])
  c2 = wp.where(n2 >= 0.0, -half[1], half[1])
  if corner == 1:
    if half[0] * wp.abs(n1) <= half[1] * wp.abs(n2):
      c1 = -c1
    else:
      c2 = -c2
  offset = c1 * m1 + c2 * m2
  distance = wp.dot(vert - plane_pos, normal) + wp.dot(offset, normal)
  return distance, vert + offset - (0.5 * distance) * normal, normal


# _rod_box_contract's contact kinds.
_BOX_PLANE, _BOX_SPHERE, _BOX_CAPSULE, _BOX_BOX = 0, 1, 2, 3  # a geom and flex[1]'s element box
_BOX_PAIR, _BOX_ROUND1, _BOX_ROUND0 = 4, 5, 6  # two rod elements: boxes, or flex[1]'s or flex[0]'s round


@wp.struct
class _RodSide:
  """A rod element's ends, twist, director and cross-section, as _rod_box_pose reads them."""

  x0: wp.vec3
  x1: wp.vec3
  theta: float
  t: wp.vec3
  u: wp.vec3
  v: wp.vec3
  sgn: float
  half: wp.vec2
  radius: float


@wp.func
def _capsule_of(side: _RodSide):
  """A round rod element's capsule, as collision_flex._flex_narrowphase builds it."""
  edge = side.x1 - side.x0
  return 0.5 * (side.x0 + side.x1), wp.normalize(edge), 0.5 * wp.length(edge)


@wp.func
def _rod_box_geometry_of(
  # In:
  kind: int,
  pos: wp.vec3,
  quat: wp.quat,
  size: wp.vec3,
  vert: wp.vec3,
  side0: _RodSide,
  side1: _RodSide,
  slot: int,
  feature: wp.vec4i,
) -> tuple[float, wp.vec3, wp.vec3]:
  """A box-section rod contact's distance, point and normal, its corner, slot or features fixed."""
  rot = math.quat_to_mat(quat)
  pos1, rot1, size1 = _rod_box_pose(side1.x0, side1.x1, side1.theta, side1.t, side1.u, side1.v, side1.sgn, side1.half)
  pos0, rot0, size0 = _rod_box_pose(side0.x0, side0.x1, side0.theta, side0.t, side0.u, side0.v, side0.sgn, side0.half)
  fixed = wp.vec3i(feature[0], feature[1], feature[2])
  if kind == _BOX_PLANE:
    return _rod_box_plane(rot[:, 2], pos, vert, rot1, side1.half, slot)
  if kind == _BOX_SPHERE:
    return collision_primitive_core.sphere_box(pos, size[0], pos1, rot1, size1)
  if kind == _BOX_CAPSULE:
    return collision_adjoint._capsule_box_from_witness(pos, rot[:, 2], size[0], size[1], pos1, rot1, size1, slot, fixed)
  if kind == _BOX_BOX:
    return collision_adjoint._box_box_from_witness(pos, rot, size, pos1, rot1, size1, fixed, feature[3])
  if kind == _BOX_PAIR:
    return collision_adjoint._box_box_from_witness(pos0, rot0, size0, pos1, rot1, size1, fixed, feature[3])
  if kind == _BOX_ROUND1:
    # collision_flex._flex_narrowphase negates the capsule-box normal to point from flex[0].
    cpos, caxis, chalf = _capsule_of(side1)
    distance, point, normal = collision_adjoint._capsule_box_from_witness(
      cpos, caxis, side1.radius, chalf, pos0, rot0, size0, slot, fixed
    )
    return distance, point, -normal
  cpos, caxis, chalf = _capsule_of(side0)
  return collision_adjoint._capsule_box_from_witness(cpos, caxis, side0.radius, chalf, pos1, rot1, size1, slot, fixed)


@wp.func
def _rod_box_contract(
  # In:
  kind: int,
  pos: wp.vec3,
  quat: wp.quat,
  size: wp.vec3,
  vert: wp.vec3,
  side0: _RodSide,
  side1: _RodSide,
  slot: int,
  feature: wp.vec4i,
  pos_bar: wp.vec3,
  dist_bar: float,
  frame_bar: wp.mat33,
):
  """_rod_box_geometry_of contracted with the contact's cotangents."""
  distance, point, normal = _rod_box_geometry_of(kind, pos, quat, size, vert, side0, side1, slot, feature)
  return distance * dist_bar + wp.dot(point, pos_bar) + wp.ddot(make_frame(normal), frame_bar)


@wp.func
def _box_rod_side(
  # Model:
  qpos0: wp.array2d[float],
  jnt_qposadr: wp.array[int],
  flex_radius: wp.array[float],
  flex_rod_box_size: wp.array[wp.vec2],
  flex_rodedge_jnt: wp.array[int],
  # Data in:
  qpos_in: wp.array2d[float],
  flexvert_xpos_in: wp.array2d[wp.vec3],
  # In:
  edge_t: wp.array2d[wp.vec3],
  edge_u: wp.array2d[wp.vec3],
  edge_v: wp.array2d[wp.vec3],
  world: int,
  f: int,
  verts: wp.vec2i,
  edge: int,
  sgn: float,
) -> tuple[_RodSide, int]:
  """A rod element's side, and its twist joint's qpos address (-1 without one or when round)."""
  side = _RodSide()
  side.x0 = flexvert_xpos_in[world, verts[0]]
  side.x1 = flexvert_xpos_in[world, verts[1]]
  side.radius = flex_radius[f]
  side.sgn = sgn
  qadr = int(-1)
  if edge >= 0:
    side.half = flex_rod_box_size[f]
    side.t = edge_t[world, edge]
    side.u = edge_u[world, edge]
    side.v = edge_v[world, edge]
    jnt = flex_rodedge_jnt[edge]
    if jnt >= 0:
      qadr = jnt_qposadr[jnt]
      side.theta = qpos_in[world, qadr] - qpos0[world % qpos0.shape[0], qadr]
  return side, qadr


@wp.kernel
def _rod_box_geometry(
  # Model:
  qpos0: wp.array2d[float],
  jnt_qposadr: wp.array[int],
  geom_type: wp.array[int],
  geom_size: wp.array2d[wp.vec3],
  flex_dim: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_elemadr: wp.array[int],
  flex_elemnum: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_elem: wp.array[int],
  flex_radius: wp.array[float],
  flex_rod_is_box: wp.array[bool],
  flex_rod_box_size: wp.array[wp.vec2],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_rodedge_jnt: wp.array[int],
  flex_elem_rodedge: wp.array[wp.vec2i],
  flex_vert_rodelem: wp.array[int],
  # Data in:
  qpos_in: wp.array2d[float],
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  flexvert_xpos_in: wp.array2d[wp.vec3],
  contact_dist_in: wp.array[float],
  contact_pos_in: wp.array[wp.vec3],
  contact_includemargin_in: wp.array[float],
  contact_geom_in: wp.array[wp.vec2i],
  contact_flex_in: wp.array[wp.vec2i],
  contact_elem_in: wp.array[wp.vec2i],
  contact_vert_in: wp.array[wp.vec2i],
  contact_efc_address_in: wp.array2d[int],
  contact_worldid_in: wp.array[int],
  contact_type_in: wp.array[int],
  nacon_in: wp.array[int],
  # In:
  edge_t: wp.array2d[wp.vec3],
  edge_u: wp.array2d[wp.vec3],
  edge_v: wp.array2d[wp.vec3],
  edge_ok: wp.array2d[int],
  pos_bar: wp.array[wp.vec3],
  frame_bar: wp.array[wp.mat33],
  distance_bar: wp.array2d[float],
  dist_bar: wp.array[float],
  # Out:
  res_qpos_out: wp.array2d[float],
  res_geom_xpos_out: wp.array2d[wp.vec3],
  res_geom_xquat_out: wp.array2d[wp.quat],
  res_flexvert_xpos_out: wp.array2d[wp.vec3],
  edge_t_bar_out: wp.array2d[wp.vec3],
  edge_u_bar_out: wp.array2d[wp.vec3],
  edge_v_bar_out: wp.array2d[wp.vec3],
  radius_bar_out: wp.array[float],
):
  """Differentiates box-section rod contacts' geometry (_geometry_contract skips them).

  A box turns with its edge's director and twist joint, whose cotangents go to the director
  scratch and qpos. The contact's corner, slot or features are recovered from the recorded contact
  first, as collision_adjoint does for rigid primitives.
  """
  cid = wp.tid()
  if cid >= nacon_in[0]:
    return
  geom, flex = contact_geom_in[cid], contact_flex_in[cid]
  elem, vert = contact_elem_in[cid], contact_vert_in[cid]
  row = contact_efc_address_in[cid, 0]
  world = contact_worldid_in[cid]
  has_seed, distance_seed = _distance_seed(contact_type_in, distance_bar, dist_bar, cid, world, row)
  position_seed, frame_seed = pos_bar[cid], frame_bar[cid]
  if not has_seed or not _has_geometry_adjoint(position_seed, frame_seed, distance_seed):
    return
  boxed, boxed1 = _rod_box_contact(
    geom_type,
    flex_dim,
    flex_vertadr,
    flex_elemadr,
    flex_elemnum,
    flex_elemdataadr,
    flex_elem,
    flex_rod_is_box,
    flex_rod_edgeadr,
    flex_rod_edgenum,
    flex_elem_rodedge,
    flex_vert_rodelem,
    flexvert_xpos_in,
    edge_ok,
    world,
    geom,
    flex,
    elem,
    vert,
  )
  if not boxed:
    return
  # Both sides' elements; a geom contact's flex[0] side is unused.
  verts0, verts1 = wp.vec2i(-1), wp.vec2i(-1)
  sgn0, sgn1 = float(0.0), float(0.0)
  e1 = elem[1]
  if geom[0] >= 0 and geom_type[geom[0]] == GeomType.PLANE:
    e1 = flex_vert_rodelem[flex_vertadr[flex[1]] + vert[1]]
  ok1, verts1, edge1, sgn1 = _rod_box_elem(
    flex_dim,
    flex_vertadr,
    flex_elemadr,
    flex_elemnum,
    flex_elemdataadr,
    flex_elem,
    flex_rod_is_box,
    flex_rod_edgeadr,
    flex_rod_edgenum,
    flex_elem_rodedge,
    flexvert_xpos_in,
    edge_ok,
    world,
    flex[1],
    e1,
  )
  edge0 = int(-1)
  if geom[0] < 0:
    ok0, verts0, edge0, sgn0 = _rod_box_elem(
      flex_dim,
      flex_vertadr,
      flex_elemadr,
      flex_elemnum,
      flex_elemdataadr,
      flex_elem,
      flex_rod_is_box,
      flex_rod_edgeadr,
      flex_rod_edgenum,
      flex_elem_rodedge,
      flexvert_xpos_in,
      edge_ok,
      world,
      flex[0],
      elem[0],
    )
    if not ok0:
      edge0 = -1
      ed0 = flex_elemdataadr[flex[0]] + 2 * elem[0]
      verts0 = wp.vec2i(flex_vertadr[flex[0]] + flex_elem[ed0], flex_vertadr[flex[0]] + flex_elem[ed0 + 1])
    if not ok1:
      edge1 = -1
      ed1 = flex_elemdataadr[flex[1]] + 2 * elem[1]
      verts1 = wp.vec2i(flex_vertadr[flex[1]] + flex_elem[ed1], flex_vertadr[flex[1]] + flex_elem[ed1 + 1])
  else:
    verts0 = verts1
  side1, qadr1 = _box_rod_side(
    qpos0,
    jnt_qposadr,
    flex_radius,
    flex_rod_box_size,
    flex_rodedge_jnt,
    qpos_in,
    flexvert_xpos_in,
    edge_t,
    edge_u,
    edge_v,
    world,
    flex[1],
    verts1,
    edge1,
    sgn1,
  )
  side0, qadr0 = _box_rod_side(
    qpos0,
    jnt_qposadr,
    flex_radius,
    flex_rod_box_size,
    flex_rodedge_jnt,
    qpos_in,
    flexvert_xpos_in,
    edge_t,
    edge_u,
    edge_v,
    world,
    wp.max(flex[0], 0),
    verts0,
    edge0,
    sgn0,
  )
  g = wp.max(geom[0], 0)
  geom_pos, geom_quat = geom_xpos_in[world, g], geom_xquat_in[world, g]
  size = geom_size[world % geom_size.shape[0], g]
  vertex = verts1[0]
  kind = int(_BOX_PAIR)
  if geom[0] >= 0:
    gtype = geom_type[geom[0]]
    if gtype == GeomType.PLANE:
      kind = _BOX_PLANE
      vertex = flex_vertadr[flex[1]] + vert[1]
    elif gtype == GeomType.SPHERE:
      kind = _BOX_SPHERE
    elif gtype == GeomType.CAPSULE:
      kind = _BOX_CAPSULE
    else:
      kind = _BOX_BOX
  elif not boxed1:
    kind = _BOX_ROUND1
  elif edge0 < 0:
    kind = _BOX_ROUND0
  xv = flexvert_xpos_in[world, vertex]
  # The recorded contact's corner, slot or features.
  rot = math.quat_to_mat(geom_quat)
  pos1, rot1, size1 = _rod_box_pose(side1.x0, side1.x1, side1.theta, side1.t, side1.u, side1.v, side1.sgn, side1.half)
  pos0, rot0, size0 = _rod_box_pose(side0.x0, side0.x1, side0.theta, side0.t, side0.u, side0.v, side0.sgn, side0.half)
  reference = contact_pos_in[cid]
  slot = int(0)
  feature = wp.vec4i()
  if kind == _BOX_PLANE:
    _d0, p0, _n0 = _rod_box_plane(rot[:, 2], geom_pos, xv, rot1, side1.half, 0)
    _d1, p1, _n1 = _rod_box_plane(rot[:, 2], geom_pos, xv, rot1, side1.half, 1)
    slot = wp.where(wp.length_sq(p1 - reference) < wp.length_sq(p0 - reference), 1, 0)
  elif kind == _BOX_CAPSULE or kind == _BOX_ROUND1 or kind == _BOX_ROUND0:
    cpos, caxis, cradius, chalf = wp.vec3(geom_pos), wp.vec3(rot[:, 2]), float(size[0]), float(size[1])
    bpos, brot, bsize = wp.vec3(pos1), wp.mat33(rot1), wp.vec3(size1)
    if kind == _BOX_ROUND1:
      cpos, caxis, chalf = _capsule_of(side1)
      cradius = side1.radius
      bpos, brot, bsize = pos0, rot0, size0
    elif kind == _BOX_ROUND0:
      cpos, caxis, chalf = _capsule_of(side0)
      cradius = side0.radius
    _cb_dists, cb_points, _cb_normals = collision_primitive_core.capsule_box(cpos, caxis, cradius, chalf, bpos, brot, bsize)
    slot = wp.where(wp.length_sq(cb_points[1] - reference) < wp.length_sq(cb_points[0] - reference), 1, 0)
    shifted, _shift, _back = collision_primitive_core.capsule_box_shift(cpos, caxis, cradius, chalf, bpos, brot, bsize)
    _, cb_feature = collision_primitive_core.capsule_box_witness(shifted, caxis, chalf, bpos, brot, bsize)
    feature = wp.vec4i(cb_feature[0], cb_feature[1], cb_feature[2], 0)
  elif kind == _BOX_BOX or kind == _BOX_PAIR:
    apos, arot, asize = wp.vec3(geom_pos), wp.mat33(rot), wp.vec3(size)
    if kind == _BOX_PAIR:
      apos, arot, asize = pos0, rot0, size0
    margin = wp.max(contact_includemargin_in[cid], contact_dist_in[cid])
    count, _bb_dists, bb_points, _bb_normal, candidates, bb_feature = collision_primitive_core.box_box_witness(
      apos, arot, asize, pos1, rot1, size1, margin
    )
    best = float(wp.inf)
    for i in range(count):
      error = wp.length_sq(bb_points[i] - reference)
      if error < best:
        best, slot = error, i
    feature = wp.vec4i(bb_feature[0], bb_feature[1], bb_feature[2], candidates[slot])
  grads = wp.grad(_rod_box_contract)(
    kind, geom_pos, geom_quat, size, xv, side0, side1, slot, feature, position_seed, distance_seed, frame_seed
  )
  if geom[0] >= 0:
    wp.atomic_add(res_geom_xpos_out, world, geom[0], grads[1])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(res_geom_xquat_out, world, geom[0], grads[2])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(res_flexvert_xpos_out, world, vertex, grads[4])  # kernel_analyzer: ignore[atomic]
  bar0, bar1 = grads[5], grads[6]
  if geom[0] < 0:
    wp.atomic_add(res_flexvert_xpos_out, world, verts0[0], bar0.x0)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(res_flexvert_xpos_out, world, verts0[1], bar0.x1)  # kernel_analyzer: ignore[atomic]
    if edge0 >= 0:
      if qadr0 >= 0:
        wp.atomic_add(res_qpos_out, world, qadr0, bar0.theta)  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(edge_t_bar_out, world, edge0, bar0.t)  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(edge_u_bar_out, world, edge0, bar0.u)  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(edge_v_bar_out, world, edge0, bar0.v)  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(res_flexvert_xpos_out, world, verts1[0], bar1.x0)  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(res_flexvert_xpos_out, world, verts1[1], bar1.x1)  # kernel_analyzer: ignore[atomic]
  if radius_bar_out:
    # A round rod element's capsule radius (the box sides' is unused).
    if kind == _BOX_ROUND1:
      wp.atomic_add(radius_bar_out, flex[1], bar1.radius)  # kernel_analyzer: ignore[atomic]
    elif kind == _BOX_ROUND0:
      wp.atomic_add(radius_bar_out, flex[0], bar0.radius)  # kernel_analyzer: ignore[atomic]
  if edge1 >= 0:
    if qadr1 >= 0:
      wp.atomic_add(res_qpos_out, world, qadr1, bar1.theta)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(edge_t_bar_out, world, edge1, bar1.t)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(edge_u_bar_out, world, edge1, bar1.u)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(edge_v_bar_out, world, edge1, bar1.v)  # kernel_analyzer: ignore[atomic]


def force_qacc(m: Model, d_out: Data, d_bwd: Data, force_bar: wp.array, adj_qacc: wp.array):
  """Adds a flex-contact efc_force cotangent's dependence through qacc to adj_qacc."""
  wp.launch(
    _residual(
      bool(m.nflexnode), m.is_sparse, True, _FORCE_QACC, bool(m.nflexrodhinge), m.opt.integrator == IntegratorType.DISCRETE
    ),
    dim=d_bwd.naconmax,
    # qacc_only reads no solver adjoint; qvel only fills the unused lam slot.
    inputs=_residual_inputs(m, d_bwd, d_out.efc.state, d_bwd.qvel, force_bar),
    outputs=[adj_qacc] + [None] * 13,
  )


def constant_contacts(m: Model, d: Data, bc: BackwardContext):
  """Projects caller-supplied flex contacts' vertex cotangents, their geometry held fixed.

  With collision detection off, geometry does not run, but the contact Jacobians still move with
  the flex vertices (barycentric weights, rod lever arms), whose cotangents _residual leaves in
  bc.res_flexvert_xpos.
  """
  smooth_flex_adjoint.scatter_vertex_gradients(m, d, bc.res_flexvert_xpos, bc.res_qpos, bc=bc, mocap_scale=-1.0)


def geometry(m: Model, d: Data, bc: BackwardContext):
  """Propagates selected flex contact geometry and participant-weight cotangents.

  Box-section rod contacts go through _rod_box_geometry: their boxes turn with their edges'
  directors (_rod_box_directors), whose reverse carries the cotangents on to the vertices, the
  carried director states and the clamping bodies.
  """
  ctx = bc.collision_ctx
  if ctx is not None and ctx.flex_valid.size:
    prepare_features(m, d, bc)
  radius_bar = wp.zeros_like(m.flex_radius) if m.flex_radius.requires_grad else None
  pairs = [
    (value, radius_bar if value is m.flex_radius else None)
    for value in (
      m.geom_type,
      m.geom_dataid,
      m.geom_size,
      m.flex_dim,
      m.flex_vertadr,
      m.flex_edgeadr,
      m.flex_elemadr,
      m.flex_elemnum,
      m.flex_elemdataadr,
      m.flex_elemedgeadr,
      m.flex_edgeflap,
      m.flex_elem,
      m.flex_elemedge,
      m.flex_radius,
      m.mesh_vertadr,
      m.mesh_vert,
      m.mesh_polynormal,
      m.flex_rod_is_box,
      m.flex_rod_edgeadr,
      m.flex_rod_edgenum,
      m.flex_elem_rodedge,
      m.flex_vert_rodelem,
    )
  ]
  pairs += [
    (d.geom_xpos, bc.res_geom_xpos),
    (d.geom_xquat, bc.res_geom_xquat),
    (d.flexvert_xpos, bc.res_flexvert_xpos),
    (d.contact.pos, None),
    (d.contact.frame, None),
    (d.contact.includemargin, None),
    (d.contact.geom, None),
    (d.contact.flex, None),
    (d.contact.elem, None),
    (d.contact.vert, None),
    (d.contact.efc_address, None),
    (d.contact.worldid, None),
    (d.contact.type, None),
    (d.nacon, None),
    (ctx.normal if ctx else None, None),
    (ctx.contact_feature if ctx else None, None),
    (ctx.flex_feature0 if ctx else None, None),
    (ctx.flex_feature1 if ctx else None, None),
    (ctx.flex_weight0 if ctx else None, None),
    (ctx.flex_weight1 if ctx else None, None),
    (ctx.flex_valid if ctx else None, None),
  ]
  # Box-section rods' element boxes turn with their edges' directors.
  directors = None
  if m.nflexrodedge:
    directors = [wp.zeros((d.nworld, m.nflexrodedge), dtype=dtype) for dtype in (wp.vec3, wp.vec3, wp.vec3, int)]
    director_inputs = [
      m.flex_vertadr,
      m.flex_plasticadr,
      m.flex_vertbodyid,
      m.flex_rod_is_box,
      m.flex_rod_root_clamped,
      m.flex_rod_tail_clamped,
      m.flex_rod_edgeadr,
      m.flex_rod_edgenum,
      m.flex_rodedge_vert,
      d.plastic,
      d.xquat,
      d.flexvert_xpos,
      d.flex_rod_frame0_loc,
      d.flex_rod_frame0_ref,
      d.flex_rod_tail_loc,
    ]
    wp.launch(_rod_box_directors, dim=(d.nworld, m.nflex), inputs=director_inputs, outputs=directors)
  pairs += [
    (directors[3] if directors else None, None),
    (bc.adj_contact_pos, None),
    (bc.adj_contact_frame, None),
    (bc.adj_efc_pos, None),
    (bc.adj_contact_dist, None),
  ]
  phi = wp.empty(d.naconmax, dtype=float)
  adjoint_util._launch_vjp(_geometry_contract, d.naconmax, pairs, [phi], [wp.ones_like(phi)])
  xquat_bar = None
  if directors:
    director_bars = [wp.zeros_like(directors[i]) for i in range(3)]
    wp.launch(
      _rod_box_geometry,
      dim=d.naconmax,
      inputs=[
        m.qpos0,
        m.jnt_qposadr,
        m.geom_type,
        m.geom_size,
        m.flex_dim,
        m.flex_vertadr,
        m.flex_elemadr,
        m.flex_elemnum,
        m.flex_elemdataadr,
        m.flex_elem,
        m.flex_radius,
        m.flex_rod_is_box,
        m.flex_rod_box_size,
        m.flex_rod_edgeadr,
        m.flex_rod_edgenum,
        m.flex_rodedge_jnt,
        m.flex_elem_rodedge,
        m.flex_vert_rodelem,
        d.qpos,
        d.geom_xpos,
        d.geom_xquat,
        d.flexvert_xpos,
        d.contact.dist,
        d.contact.pos,
        d.contact.includemargin,
        d.contact.geom,
        d.contact.flex,
        d.contact.elem,
        d.contact.vert,
        d.contact.efc_address,
        d.contact.worldid,
        d.contact.type,
        d.nacon,
        *directors,
        bc.adj_contact_pos,
        bc.adj_contact_frame,
        bc.adj_efc_pos,
        bc.adj_contact_dist,
      ],
      outputs=[bc.res_qpos, bc.res_geom_xpos, bc.res_geom_xquat, bc.res_flexvert_xpos, *director_bars, radius_bar],
    )
    # The directors' cotangents reach the vertices, the carried state and the clamping bodies.
    plastic_bar, xquat_bar = wp.zeros_like(d.plastic), wp.zeros_like(d.xquat)
    adjoint_util._launch_vjp(
      _rod_box_directors,
      (d.nworld, m.nflex),
      [(value, None) for value in director_inputs[:9]]
      + [(d.plastic, plastic_bar), (d.xquat, xquat_bar), (d.flexvert_xpos, bc.res_flexvert_xpos)]
      + [(value, None) for value in director_inputs[12:]],
      directors,
      [*director_bars, None],
    )
    wp.launch(adjoint_util._accum_cols, dim=plastic_bar.shape, inputs=[plastic_bar], outputs=[bc.res_plastic])
  if radius_bar is not None:
    target, residual = m.flex_radius.grad.reshape((1, -1)), radius_bar.reshape((1, -1))
    wp.launch(adjoint_util._sub_cols, dim=target.shape, inputs=[target, residual], outputs=[target])
  smooth_flex_adjoint.scatter_vertex_gradients(
    m, d, bc.res_flexvert_xpos, bc.res_qpos, bc=bc, mocap_scale=-1.0, xquat_bar=xquat_bar
  )
