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
"""Convex contact adjoints: recover active features, then differentiate contact geometry."""

import numpy as np
import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import collision_clip_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import collision_core
from mujoco.mjx.third_party.mujoco_warp._src import collision_gjk
from mujoco.mjx.third_party.mujoco_warp._src import collision_gjk_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import collision_primitive_core
from mujoco.mjx.third_party.mujoco_warp._src import collision_sdf_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _HFIELD_CLIP
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _HFIELD_EDGE
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _HFIELD_FACE
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _hfield_capsule_feature
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _hfield_clipped_capsule
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _hfield_edge_vertices
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _hfield_face_normal
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _hfield_filter
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _hfield_flat_contact
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _hfield_next_prism
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _hfield_plane
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _hfield_prism_contacts
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _hfield_shared_tangents
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _hfield_subgrid
from mujoco.mjx.third_party.mujoco_warp._src.collision_convex import _HfieldContacts
from mujoco.mjx.third_party.mujoco_warp._src.collision_core import Geom
from mujoco.mjx.third_party.mujoco_warp._src.collision_core import geom_collision_pair
from mujoco.mjx.third_party.mujoco_warp._src.collision_driver import MJ_COLLISION_TABLE
from mujoco.mjx.third_party.mujoco_warp._src.collision_gjk import _get_face_verts
from mujoco.mjx.third_party.mujoco_warp._src.math import make_frame
from mujoco.mjx.third_party.mujoco_warp._src.math import upper_trid_index
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MAX_EPAFACES
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MAX_EPAHORIZON
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MAXCONPAIR
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MAXVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import CollisionBackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import CollisionType
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import GeomType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import OverflowType
from mujoco.mjx.third_party.mujoco_warp._src.types import mat43
from mujoco.mjx.third_party.mujoco_warp._src.types import mat63
from mujoco.mjx.third_party.mujoco_warp._src.types import vec12
from mujoco.mjx.third_party.mujoco_warp._src.warp_util import cache_kernel
from mujoco.mjx.third_party.mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": True})


_JUNK_DIST = 0.5 * MJ_MAXVAL
# A replay matches its forward contact if its distance and position are within _REPLAY_SCALE times
# (1 + |position|) and its normal within _REPLAY_ANGLE (the forward's frame of a clipped pair comes
# from its first point's witnesses, which are noisy at near-zero separation).
_REPLAY_SCALE = wp.constant(5.0e-5)
_REPLAY_ANGLE = wp.constant(0.1)


# Packed feature case: tag, GJK dimension, capsule endpoint signs, and distance sign.
_CASE_DEAD = wp.constant(0)
_CASE_FROZEN = wp.constant(1)
_CASE_GJK_FEATURE = wp.constant(2)
_CASE_PLANE = wp.constant(3)
_CASE_EPA = wp.constant(4)
_CASE_FACE = wp.constant(5)
_CASE_SUPPORT = wp.constant(6)
_CASE_CAPSULE = wp.constant(7)
_CASE_TAG_MASK = wp.constant(7)
_CASE_DIM_MASK = wp.constant(3)
_CASE_DIM_SHIFT = wp.constant(3)
_CASE_SIGN_SHIFT = wp.constant(5)
_CASE_NEG_BIT = wp.constant(1 << 11)
_CASE_EPA_RAY_BIT = wp.constant(1 << 12)
_CASE_SURFACE_FACE_BIT = wp.constant(1 << 13)


def _smooth_convex_pair(geomtype0: int, geomtype1: int) -> bool:
  """Both support maps have no discrete features to recover."""
  smooth = (GeomType.SPHERE, GeomType.ELLIPSOID)
  return geomtype0 in smooth and geomtype1 in smooth


@wp.func
def _smooth_witness_normal(geom: Geom, geomtype: int, point: wp.vec3) -> wp.vec3:
  """Recover an outward normal where forward's support witnesses coincide."""
  offset = point - geom.pos
  if geomtype == GeomType.ELLIPSOID:
    local = wp.transpose(geom.rot) @ offset
    return wp.normalize(geom.rot @ collision_gjk_adjoint._ellipsoid_normal(local, geom.size, geom.margin))
  if geomtype == GeomType.CAPSULE:
    axis = geom.rot[:, 2]
    return wp.normalize(offset - axis * wp.clamp(wp.dot(offset, axis), -geom.size[1], geom.size[1]))
  if geomtype == GeomType.SPHERE:
    return wp.normalize(offset)
  return wp.vec3()


@wp.func
def _capsule_cap_geometry(
  # In:
  capsule: Geom,
  cylinder: Geom,
  witness: wp.vec3,
  cap: int,
  source: int,
  margin: float,
) -> tuple[float, wp.vec3, wp.mat33]:
  """Replays one retained endpoint or edge intersection of a clipped capsule generator."""
  axis = capsule.rot[:, 2]
  center = witness - axis * wp.dot(witness - capsule.pos, axis)
  start = center - capsule.size[1] * axis
  end = center + capsule.size[1] * axis
  normal = cylinder.rot[:, 2] * (1.0 if cap == 0 else -1.0)
  point = start
  if source == -2:
    point = end
  elif source >= 0:
    a = collision_gjk._cylinder_face_vertex(cylinder.rot, cylinder.pos, cylinder.size, cap, source)
    b = collision_gjk._cylinder_face_vertex(cylinder.rot, cylinder.pos, cylinder.size, cap, (source + 1) % 16)
    offset, plane = collision_gjk._plane_normal(a, b, normal)
    parameter = wp.clamp(collision_gjk._plane_intersect(plane, offset, start, end), 0.0, 1.0)
    point = start + parameter * (end - start)
  origin = collision_gjk._cylinder_face_vertex(cylinder.rot, cylinder.pos, cylinder.size, cap, 0)
  cylinder_point, capsule_point, distance = collision_gjk._witness_on_face(point, origin, normal, -normal)
  # The capsule witness already includes its half-margin. The forward clip then inflates
  # the cylinder and restores the full margin to the reported surface distance.
  cylinder_point += 0.5 * margin * normal
  return distance + 0.5 * margin, 0.5 * (capsule_point + cylinder_point), make_frame(-normal)


@wp.func
def _capsule_cap_feature(
  # In:
  capsule: Geom,
  cylinder: Geom,
  witness0: wp.vec3,
  witness1: wp.vec3,
  cap: int,
  point_ref: wp.vec3,
  margin: float,
) -> wp.vec2i:
  """Clips the capsule generator against the forward cap polygon and retains provenance."""
  axis = capsule.rot[:, 2]
  normal = cylinder.rot[:, 2] * (1.0 if cap == 0 else -1.0)
  if wp.dot(normal, witness1 - witness0) <= collision_gjk.MINVAL or wp.abs(wp.dot(axis, normal)) >= collision_gjk.EDGE_TOL:
    return wp.vec2i(0, 0)
  center = witness0 - axis * wp.dot(witness0 - capsule.pos, axis)
  start, end = center - capsule.size[1] * axis, center + capsule.size[1] * axis
  lower, upper = float(0.0), float(1.0)
  lower_source, upper_source = int(-1), int(-2)
  for edge in range(16):
    a = collision_gjk._cylinder_face_vertex(cylinder.rot, cylinder.pos, cylinder.size, cap, edge)
    b = collision_gjk._cylinder_face_vertex(cylinder.rot, cylinder.pos, cylinder.size, cap, (edge + 1) % 16)
    offset, plane = collision_gjk._plane_normal(a, b, normal)
    first, second = collision_gjk._halfspace(a, plane, start), collision_gjk._halfspace(a, plane, end)
    if not first and not second:
      return wp.vec2i(0, 0)
    if first != second:
      t = collision_gjk._plane_intersect(plane, offset, start, end)
      if t > -collision_gjk.INTERSECT_TOL and t < 1.0 + collision_gjk.INTERSECT_TOL:
        t = wp.clamp(t, 0.0, 1.0)
        if not first and t > lower:
          lower, lower_source = t, edge
        if not second and t < upper:
          upper, upper_source = t, edge
      elif first:
        upper, upper_source = float(0.0), int(-1)
      else:
        lower, lower_source = float(1.0), int(-2)
  if lower > upper:
    return wp.vec2i(0, 0)
  origin = collision_gjk._cylinder_face_vertex(cylinder.rot, cylinder.pos, cylinder.size, cap, 0)
  source = int(0)
  best = float(MJ_MAXVAL)
  found = bool(False)
  for side in range(2):
    candidate = lower_source if side == 0 else upper_source
    point = start + (lower if side == 0 else upper) * (end - start)
    if wp.dot(point - origin, normal) > 0.5 * margin:
      continue
    _dist, position, _frame = _capsule_cap_geometry(capsule, cylinder, witness0, cap, candidate, margin)
    error = wp.length_sq(position - point_ref)
    if error < best:
      best, source, found = error, candidate, True
  return wp.vec2i(cap + 1, source) if found else wp.vec2i(0, 0)


@wp.func
def _capsule_cylinder_replay(
  # In:
  pos0: wp.vec3,
  quat0: wp.quat,
  pos1: wp.vec3,
  quat1: wp.quat,
  size0: wp.vec3,
  size1: wp.vec3,
  reference: wp.vec3,
  feature: wp.vec4i,
  margin: float,
) -> tuple[float, wp.vec3, wp.mat33]:
  """Rebuilds a capsule contact clipped by a cylinder cap; the position is in world coordinates."""
  capsule, cylinder = Geom(), Geom()
  capsule.pos = wp.vec3()
  capsule.rot = math.quat_to_mat(quat0)
  capsule.size = size0
  cylinder.pos = pos1 - pos0
  cylinder.rot = math.quat_to_mat(quat1)
  cylinder.size = size1
  if wp.abs(feature[1]) == 2:
    # Axial witness coordinates cancel in the generator projection. Obtain its radial offset
    # directly from the cap normal instead of differentiating the underdetermined line/plane solve.
    normal = -0.5 * float(feature[1]) * cylinder.rot[:, 2]
    point0 = (size0[0] + 0.5 * margin) * normal
  else:
    _distance, point0, _point1, normal = collision_gjk._contact_geometry(
      capsule, cylinder, GeomType.CAPSULE.value, GeomType.CYLINDER.value, feature, reference
    )
    point0 += 0.5 * margin * normal
  distance, position, frame = _capsule_cap_geometry(capsule, cylinder, point0, feature[2] - 1, feature[3], margin)
  return distance, pos0 + position, frame


@wp.func
def _capsule_cylinder_contract(
  # In:
  pos0: wp.vec3,
  quat0: wp.quat,
  pos1: wp.vec3,
  quat1: wp.quat,
  size0: wp.vec3,
  size1: wp.vec3,
  reference: wp.vec3,
  feature: wp.vec4i,
  margin: float,
  pos_bar: wp.vec3,
  dist_bar: float,
  frame_bar: wp.mat33,
):
  distance, position, frame = _capsule_cylinder_replay(pos0, quat0, pos1, quat1, size0, size1, reference, feature, margin)
  return wp.dot(position, pos_bar) + distance * dist_bar + wp.ddot(frame, frame_bar)


@wp.func
def _witness_offset(
  # In:
  geom0: Geom,
  geom1: Geom,
  geomtype0: int,
  geomtype1: int,
  normal: wp.vec3,
  feature: wp.vec4i,
  ref_dist: float,
  ref_point: wp.vec3,
  ref_normal: wp.vec3,
) -> wp.vec4:
  """Returns the tangential offset from a replayed contact position to the forward's.

  Where the support features slide along each other (an edge or face lying nearly flat on a
  face), the forward's GJK/EPA witness is one of many points that share the contact distance and
  normal, and the replay picks another. The offset moves the replay to the forward's point, rigidly
  with the geom whose feature has fewer free directions; [3] names that geom, or is -1 when the
  replay already matches or misses more than the position.
  """
  dist, point, frame = _convex_replay(geom0, geom1, geomtype0, geomtype1, normal, feature)
  delta = ref_point - point
  scale = _REPLAY_SCALE * (1.0 + wp.length(ref_point))
  if wp.length(delta) <= scale or wp.abs(dist - ref_dist) > scale or wp.abs(wp.dot(delta, frame[0])) > scale:
    return wp.vec4(0.0, 0.0, 0.0, -1.0)
  if wp.length(frame[0] - ref_normal) > _REPLAY_ANGLE:
    return wp.vec4(0.0, 0.0, 0.0, -1.0)
  _projection0, dimension0 = collision_gjk._feature_projection(geom0, geomtype0, feature[0])
  _projection1, dimension1 = collision_gjk._feature_projection(geom1, geomtype1, feature[1])
  if dimension0 == 0 and dimension1 == 0:
    return wp.vec4(0.0, 0.0, 0.0, -1.0)  # vertex-vertex: no sliding direction
  if dimension1 <= dimension0 and dimension1 > 0 or dimension0 == 0:
    local = wp.transpose(geom1.rot) @ delta
    return wp.vec4(local[0], local[1], local[2], 1.0)
  local = wp.transpose(geom0.rot) @ delta
  return wp.vec4(local[0], local[1], local[2], 0.0)


@cache_kernel
def _convex_witness(geomtype0: int, geomtype1: int, multiccd: bool = False, clipped: bool = False):
  """Recover support features and refine the forward contact normal.

  For a pair the forward clips, contacts that clipping produced are marked with their provenance
  from the same GJK/EPA search.
  """
  smooth_pair = _smooth_convex_pair(geomtype0, geomtype1)
  capsule_cap = multiccd and geomtype0 == GeomType.CAPSULE and geomtype1 == GeomType.CYLINDER
  has_mesh = geomtype0 == GeomType.MESH or geomtype1 == GeomType.MESH
  clip_feature = collision_clip_adjoint.clip_feature(geomtype0, geomtype1) if clipped else None

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_hullvertadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_hullblk: wp.array[wp.vec2i],
    mesh_hulledge_vert: wp.array[vec12],
    mesh_hulledge_id: wp.array[wp.vec4i],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    mesh_graphvert: wp.array[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    contact_dist_in: wp.array[float],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_includemargin_in: wp.array[float],
    contact_geom_in: wp.array[wp.vec2i],
    contact_worldid_in: wp.array[int],
    nacon_in: wp.array[int],
    # In:
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_pr_in: wp.array2d[wp.vec3],
    epa_norm2_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    probe_count_in: wp.array[int],
    gjk_iterations: int,
    epa_iterations: int,
    clip_n1_in: wp.array2d[wp.vec3],
    clip_n2_in: wp.array2d[wp.vec3],
    clip_idx1_in: wp.array2d[int],
    clip_idx2_in: wp.array2d[int],
    clip_edge_in: wp.array2d[wp.vec3],
    clip_endvert_in: wp.array2d[wp.vec3],
    clip_face1_in: wp.array2d[wp.vec3],
    clip_face2_in: wp.array2d[wp.vec3],
    # Data out:
    overflow_out: wp.array[int],
    # Out:
    normal_out: wp.array[wp.vec3],
    feature_out: wp.array[wp.vec4i],
    offset_out: wp.array[wp.vec4],
    mesh_feature0_out: wp.array[wp.vec3i],
    mesh_feature1_out: wp.array[wp.vec3i],
    mesh_weight0_out: wp.array[wp.vec4],
    mesh_weight1_out: wp.array[wp.vec4],
    mesh_normal0_out: wp.array[wp.vec3],
    mesh_normal1_out: wp.array[wp.vec3],
  ):
    cid = wp.tid()
    if cid >= nacon_in[0]:
      return
    g0, g1 = contact_geom_in[cid][0], contact_geom_in[cid][1]
    if g0 < 0 or g1 < 0:
      return
    if geom_type[g0] != wp.static(geomtype0) or geom_type[g1] != wp.static(geomtype1):
      return
    feature_out[cid] = wp.vec4i(0, 0, -1, 0)
    offset_out[cid] = wp.vec4(0.0, 0.0, 0.0, -1.0)
    worldid = contact_worldid_in[cid]
    gw = worldid % geom_size.shape[0]
    margin = contact_includemargin_in[cid]
    geom0, geom1 = Geom(), Geom()
    # Match forward CCD's translated origin to preserve its support selection.
    geom0.pos = wp.vec3()
    geom0.rot = math.quat_to_mat(geom_xquat_in[worldid, g0])
    geom0.size = geom_size[gw, g0]
    geom0.margin = margin
    geom1.pos = geom_xpos_in[worldid, g1] - geom_xpos_in[worldid, g0]
    geom1.rot = math.quat_to_mat(geom_xquat_in[worldid, g1])
    geom1.size = geom_size[gw, g1]
    geom1.margin = margin
    if wp.static(geomtype0 == GeomType.MESH):
      geom0 = _mesh_geom(
        geom_dataid,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_hullvertadr,
        mesh_vert,
        mesh_graph,
        mesh_hullblk,
        mesh_hulledge_vert,
        mesh_hulledge_id,
        mesh_graphvert,
        geom0,
        worldid,
        g0,
      )
      if wp.static(clipped):
        # Clipping reads a mesh's polygons.
        geom0 = collision_core.set_mesh_poly(
          geom_dataid,
          mesh_polynum,
          mesh_polyadr,
          mesh_polynormal,
          mesh_polyvertadr,
          mesh_polyvertnum,
          mesh_polyvert,
          mesh_polymapadr,
          mesh_polymapnum,
          mesh_polymap,
          geom0,
          g0,
          worldid,
        )
    if wp.static(geomtype1 == GeomType.MESH):
      geom1 = _mesh_geom(
        geom_dataid,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_hullvertadr,
        mesh_vert,
        mesh_graph,
        mesh_hullblk,
        mesh_hulledge_vert,
        mesh_hulledge_id,
        mesh_graphvert,
        geom1,
        worldid,
        g1,
      )
      if wp.static(clipped):
        geom1 = collision_core.set_mesh_poly(
          geom_dataid,
          mesh_polynum,
          mesh_polyadr,
          mesh_polynormal,
          mesh_polyvertadr,
          mesh_polyvertnum,
          mesh_polyvert,
          mesh_polymapadr,
          mesh_polymapnum,
          mesh_polymap,
          geom1,
          g1,
          worldid,
        )
    normal = contact_frame_in[cid][0]
    if wp.length_sq(normal) == 0.0:
      # At exact tangency the forward witnesses coincide. A smooth surface still
      # determines the signed-distance normal at their common point.
      point = contact_pos_in[cid] - geom_xpos_in[worldid, g0]
      normal = _smooth_witness_normal(geom0, wp.static(geomtype0), point)
      if wp.length_sq(normal) == 0.0:
        normal = -_smooth_witness_normal(geom1, wp.static(geomtype1), point)
      if wp.length_sq(normal) == 0.0 and not wp.static(clipped):
        return
    if wp.static(smooth_pair):
      # Smooth support maps need no GJK/EPA feature search.
      feature = wp.vec4i()
      normal_out[cid] = collision_gjk._refine_normal(
        geom0, geom1, wp.static(geomtype0), wp.static(geomtype1), feature, normal, gjk_iterations
      )
      feature_out[cid] = feature
      return
    # A retained contact already passed the cutoff, so no gap lookup is needed.
    tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
    needs_epa, dist, count, point0, point1, result, geom0, geom1 = collision_gjk.gjk_phase(
      tolerance,
      collision_gjk.FLOAT_MAX,
      gjk_iterations,
      geom0,
      geom1,
      wp.static(geomtype0),
      wp.static(geomtype1),
      geom0.pos,
      geom1.pos,
    )
    points0 = result.simplex1
    points1 = result.simplex2
    indices0 = result.simplex_index1
    indices1 = result.simplex_index2
    dim = int(result.dim)
    rowid, closest_idx, witness_idx = int(-1), int(-1), int(-1)
    if needs_epa:
      rowid = wp.atomic_add(probe_count_in, 0, 1)  # kernel_analyzer: ignore[atomic]
      if rowid >= epa_vert_in.shape[0]:
        wp.atomic_or(overflow_out, worldid, OverflowType.CCD)
        return
      dist, count, point0, point1, closest_idx, witness_idx = collision_gjk.epa_phase(
        tolerance,
        epa_iterations,
        result,
        geom0,
        geom1,
        wp.static(geomtype0),
        wp.static(geomtype1),
        epa_vert_in[rowid],
        epa_vert_index_in[rowid],
        epa_face_in[rowid],
        epa_pr_in[rowid],
        epa_norm2_in[rowid],
        epa_horizon_in[rowid],
        False,
        worldid,
        overflow_out,
      )
    elif wp.static(capsule_cap or clipped):
      # The capsule cap's feature and clipping start from the simplex of a GJK penetration.
      if dist < 0.0 and result.dim > 0:
        rowid = wp.atomic_add(probe_count_in, 0, 1)  # kernel_analyzer: ignore[atomic]
        if rowid >= epa_vert_in.shape[0]:
          wp.atomic_or(overflow_out, worldid, OverflowType.CCD)
          return
        closest_idx = collision_gjk._gjk_simplex_to_epa(
          result, epa_vert_in[rowid], epa_vert_index_in[rowid], epa_face_in[rowid]
        )
    clip_found, clip_mesh = bool(False), bool(False)
    if wp.static(clipped):
      # The forward clips from this search's closest face, as in multicontact_from_features.
      if closest_idx >= 0:
        clip_found, clip_mesh = wp.static(clip_feature)(
          mesh_polynormal,
          geom0,
          geom1,
          margin,
          contact_pos_in[cid] - geom_xpos_in[worldid, g0],
          contact_frame_in[cid][0],
          point0,
          point1,
          epa_face_in[rowid],
          epa_vert_index_in[rowid],
          closest_idx,
          clip_n1_in[cid],
          clip_n2_in[cid],
          clip_idx1_in[cid],
          clip_idx2_in[cid],
          clip_edge_in[cid],
          clip_endvert_in[cid],
          clip_face1_in[cid],
          clip_face2_in[cid],
          worldid,
          cid,
          overflow_out,
          feature_out,
          mesh_feature0_out,
          mesh_feature1_out,
          mesh_normal0_out,
          mesh_normal1_out,
        )
    if needs_epa:
      if witness_idx < 0:
        return
      vertices = _get_face_verts(epa_face_in[rowid, witness_idx])
      points0, points1 = mat43(), mat43()
      indices0, indices1 = wp.vec4i(), wp.vec4i()
      dim = 3
      for i in range(3):
        vertex = 2 * vertices[i]
        points0[i] = epa_vert_in[rowid, vertex]
        points1[i] = epa_vert_in[rowid, vertex + 1]
        indices0[i] = epa_vert_index_in[rowid, vertex]
        indices1[i] = epa_vert_index_in[rowid, vertex + 1]
      tolerance = wp.max(tolerance, collision_gjk.MIN_EPATOL)
    if count == 0 or dim == 0 or wp.length_sq(normal) == 0.0:
      return
    if wp.static(has_mesh):
      # A mesh's active feature is a vertex, edge or triangle of its support vertices, replayed
      # affinely: the one whose replay reproduces the forward contact.
      tolerance = wp.max(tolerance, collision_gjk.MIN_EPATOL)
      feature = wp.vec4i()
      if wp.static(geomtype0 != GeomType.MESH):
        feature[0] = collision_gjk._simplex_feature(geom0, wp.static(geomtype0), points0, indices0, dim)
      if wp.static(geomtype1 != GeomType.MESH):
        feature[1] = collision_gjk._simplex_feature(geom1, wp.static(geomtype1), points1, indices1, dim)
      replaytype0 = wp.static(int(GeomType.HFIELD) if geomtype0 == GeomType.MESH else int(geomtype0))
      replaytype1 = wp.static(int(GeomType.HFIELD) if geomtype1 == GeomType.MESH else int(geomtype1))
      replay0, replay1 = geom0, geom1
      if wp.static(geomtype0 == GeomType.MESH):
        ids, points, weights = _mesh_feature(geom0, normal, point0)
        replay0 = _mesh_affine(points, weights)
        if not clip_mesh:
          mesh_feature0_out[cid] = ids
        mesh_weight0_out[cid] = weights
      if wp.static(geomtype1 == GeomType.MESH):
        ids, points, weights = _mesh_feature(geom1, -normal, point1)
        replay1 = _mesh_affine(points, weights)
        if not clip_mesh:
          mesh_feature1_out[cid] = ids
        mesh_weight1_out[cid] = weights
      feature = collision_gjk._cap_features(
        replay0,
        replay1,
        replaytype0,
        replaytype1,
        feature,
        normal,
        contact_dist_in[cid],
        contact_pos_in[cid] - geom_xpos_in[worldid, g0],
        tolerance,
      )
      normal_out[cid] = collision_gjk._refine_normal(
        replay0, replay1, replaytype0, replaytype1, feature, normal, gjk_iterations
      )
      if not clip_found:
        feature_out[cid] = feature
      return
    feature = wp.vec4i(
      collision_gjk._simplex_feature(geom0, wp.static(geomtype0), points0, indices0, dim),
      collision_gjk._simplex_feature(geom1, wp.static(geomtype1), points1, indices1, dim),
      0,
      0,
    )
    reference_dist = contact_dist_in[cid]
    reference_point = contact_pos_in[cid] - geom_xpos_in[worldid, g0]
    if wp.static(capsule_cap):
      direction = point0 - point1 if dist <= 0.0 else point1 - point0
      if wp.length_sq(direction) > 0.0:
        normal = wp.normalize(direction)
      reference_dist = dist + margin
      reference_point = 0.5 * (point0 + point1)
    feature = collision_gjk._cap_features(
      geom0,
      geom1,
      wp.static(geomtype0),
      wp.static(geomtype1),
      feature,
      normal,
      reference_dist,
      reference_point,
      wp.max(tolerance, collision_gjk.MIN_EPATOL),
    )
    refined = collision_gjk._refine_normal(
      geom0, geom1, wp.static(geomtype0), wp.static(geomtype1), feature, normal, gjk_iterations
    )
    normal_out[cid] = refined
    offset_out[cid] = _witness_offset(
      geom0,
      geom1,
      wp.static(geomtype0),
      wp.static(geomtype1),
      refined,
      feature,
      contact_dist_in[cid],
      contact_pos_in[cid] - geom_xpos_in[worldid, g0],
      contact_frame_in[cid][0],
    )
    if wp.static(capsule_cap):
      if closest_idx >= 0:
        cap_dim, cap_index = collision_gjk._feature_dim(
          _get_face_verts(epa_face_in[rowid, closest_idx]), epa_vert_index_in[rowid], 1
        )
        if cap_dim == 1:
          clip = _capsule_cap_feature(
            geom0, geom1, point0, point1, cap_index[0], contact_pos_in[cid] - geom_xpos_in[worldid, g0], margin
          )
          feature[2] = clip[0]
          feature[3] = clip[1]
    if not clip_found:
      feature_out[cid] = feature

  return kernel


def convex_contact_witness(m: Model, d: Data, ctx: CollisionBackwardContext, geomtype0: int, geomtype1: int):
  """Recover one convex pair's active features in reusable backward scratch."""
  if not _smooth_convex_pair(geomtype0, geomtype1):
    ctx.probe_count.zero_()
  multiccd = not bool(m.opt.disableflags & DisableBit.MULTICCD)
  wp.launch(
    _convex_witness(geomtype0, geomtype1, multiccd, _clipped_pair(m, geomtype0, geomtype1)),
    dim=d.contact.pos.shape[0],
    inputs=[
      m.opt.ccd_tolerance,
      m.geom_type,
      m.geom_dataid,
      m.geom_size,
      m.mesh_vertadr,
      m.mesh_vertnum,
      m.mesh_graphadr,
      m.mesh_hullvertadr,
      m.mesh_vert,
      m.mesh_graph,
      m.mesh_hullblk,
      m.mesh_hulledge_vert,
      m.mesh_hulledge_id,
      m.mesh_polynum,
      m.mesh_polyadr,
      m.mesh_polynormal,
      m.mesh_polyvertadr,
      m.mesh_polyvertnum,
      m.mesh_polyvert,
      m.mesh_polymapadr,
      m.mesh_polymapnum,
      m.mesh_polymap,
      m.mesh_graphvert,
      d.geom_xpos,
      d.geom_xquat,
      d.contact.dist,
      d.contact.pos,
      d.contact.frame,
      d.contact.includemargin,
      d.contact.geom,
      d.contact.worldid,
      d.nacon,
      ctx.epa_vert,
      ctx.epa_vert_index,
      ctx.epa_face,
      ctx.epa_pr,
      ctx.epa_norm2,
      ctx.epa_horizon,
      ctx.probe_count,
      ctx.gjk_iterations,
      ctx.epa_iterations,
      ctx.clip_n1,
      ctx.clip_n2,
      ctx.clip_idx1,
      ctx.clip_idx2,
      ctx.clip_edge,
      ctx.clip_endvert,
      ctx.clip_face1,
      ctx.clip_face2,
    ],
    outputs=[
      ctx.overflow,
      ctx.normal,
      ctx.contact_feature,
      ctx.contact_offset,
      ctx.mesh_feature0,
      ctx.mesh_feature1,
      ctx.mesh_weight0,
      ctx.mesh_weight1,
      ctx.mesh_normal0,
      ctx.mesh_normal1,
    ],
    block_dim=m.block_dim.convex_ccd,
  )


@wp.func
def _mesh_geom(
  # Model:
  geom_dataid: wp.array2d[int],
  mesh_vertadr: wp.array[int],
  mesh_vertnum: wp.array[int],
  mesh_graphadr: wp.array[int],
  mesh_hullvertadr: wp.array[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_graph: wp.array[int],
  mesh_hullblk: wp.array[wp.vec2i],
  mesh_hulledge_vert: wp.array[vec12],
  mesh_hulledge_id: wp.array[wp.vec4i],
  mesh_graphvert: wp.array[wp.vec3],
  # In:
  geom: Geom,
  worldid: int,
  geomid: int,
) -> Geom:
  """Adds forward's mesh support fields, as collision_core's geom builder."""
  dataid = geom_dataid[worldid % geom_dataid.shape[0], geomid]
  result = geom
  result.vertadr = -1
  result.vertnum = -1
  result.graphadr = -1
  result.hullvertadr = -1
  if dataid >= 0:
    result.vertadr = mesh_vertadr[dataid]
    result.vertnum = mesh_vertnum[dataid]
    result.graphadr = mesh_graphadr[dataid]
    result.hullvertadr = mesh_hullvertadr[dataid]
  result.vert = mesh_vert
  result.graph = mesh_graph
  result.hullblk = mesh_hullblk
  result.hulledge_vert = mesh_hulledge_vert
  result.hulledge_id = mesh_hulledge_id
  result.graphvert = mesh_graphvert
  result.index = -1
  return result


@wp.func
def _mesh_support_set(geom: Geom, direction: wp.vec3) -> wp.vec4i:
  """Returns up to four mesh vertices most extreme along direction, most extreme first (-1 pads)."""
  local = wp.transpose(geom.rot) @ direction
  extent = float(0.0)
  for i in range(geom.vertnum):
    extent = wp.max(extent, wp.length(geom.vert[geom.vertadr + i]))
  chosen = wp.vec4i(-1, -1, -1, -1)
  best0 = float(-1.0e30)
  for k in range(4):
    best = float(-1.0e30)
    index = int(-1)
    for i in range(geom.vertnum):
      if i != chosen[0] and i != chosen[1] and i != chosen[2]:
        value = wp.dot(geom.vert[geom.vertadr + i], local)
        if value > best:
          best = value
          index = i
    if k == 0:
      best0 = best
    # Forward's float32 EPA normal can tilt a face's support by ~1e-3 of the mesh's size.
    if index >= 0 and best >= best0 - 5.0e-3 * extent:
      chosen[k] = index
  return chosen


@wp.func
def _plane_weights(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec3:
  """Affine weights of p's projection on the plane of triangle abc, unclamped."""
  ab, ac, ap = b - a, c - a, p - a
  d00, d01, d11 = wp.dot(ab, ab), wp.dot(ab, ac), wp.dot(ac, ac)
  d20, d21 = wp.dot(ap, ab), wp.dot(ap, ac)
  denom = d00 * d11 - d01 * d01
  v = (d11 * d20 - d01 * d21) / denom
  w = (d00 * d21 - d01 * d20) / denom
  return wp.vec3(1.0 - v - w, v, w)


@wp.func
def _mesh_feature(geom: Geom, direction: wp.vec3, witness: wp.vec3):
  """Returns a mesh's active feature (padded vertex ids), its points and the witness's weights.

  The support vertices' largest triangle (else longest edge) is the candidate. A triangle whose
  vertices are level along direction to float precision is the support face: its plane is the
  feature, with the witness's unclamped plane weights, since a quad face's witness can lie outside
  the triangle and a triangle's near its edge. Otherwise (support vertices within the tolerance
  of a noisy normal but on different faces) the candidate shrinks to the smallest face holding the
  witness.
  """
  support = _mesh_support_set(geom, direction)
  local_witness = wp.transpose(geom.rot) @ (witness - geom.pos)
  ids = wp.vec3i(support[0], support[0], support[0])
  # The support face.
  far = float(0.0)
  for a in range(3):
    for b in range(a + 1, 4):
      if support[a] >= 0 and support[b] >= 0:
        length = wp.length_sq(geom.vert[geom.vertadr + support[b]] - geom.vert[geom.vertadr + support[a]])
        if length > far:
          far = length
          ids = wp.vec3i(support[a], support[b], support[b])
  area = float(0.0)
  for skip in range(4):
    a, b, c = wp.where(skip == 0, 1, 0), wp.where(skip <= 1, 2, 1), wp.where(skip <= 2, 3, 2)
    if support[a] >= 0 and support[b] >= 0 and support[c] >= 0:
      pa = geom.vert[geom.vertadr + support[a]]
      cross = wp.length(wp.cross(geom.vert[geom.vertadr + support[b]] - pa, geom.vert[geom.vertadr + support[c]] - pa))
      if cross > area and cross > 1.0e-3 * far:
        area = cross
        ids = wp.vec3i(support[a], support[b], support[c])
  pa = geom.vert[geom.vertadr + ids[0]]
  pb = geom.vert[geom.vertadr + ids[1]]
  pc = geom.vert[geom.vertadr + ids[2]]
  local = wp.normalize(wp.transpose(geom.rot) @ direction)
  extent = float(0.0)
  for i in range(geom.vertnum):
    extent = wp.max(extent, wp.length(geom.vert[geom.vertadr + i]))
  level = wp.max(wp.max(wp.dot(pa, local), wp.dot(pb, local)), wp.dot(pc, local))
  low = wp.min(wp.min(wp.dot(pa, local), wp.dot(pb, local)), wp.dot(pc, local))
  face = ids[2] != ids[1] and level - low <= 1.0e-5 * extent
  if not face:
    # Drop the vertices the witness is not near: a triangle to an edge or vertex, an edge to a
    # vertex.
    threshold = 0.02
    w = collision_primitive_core.tri_weights(local_witness, pa, pb, pc)
    if ids[2] != ids[1]:
      if w[0] < threshold and w[1] >= threshold and w[2] >= threshold:
        ids = wp.vec3i(ids[1], ids[2], ids[2])
      elif w[1] < threshold and w[0] >= threshold and w[2] >= threshold:
        ids = wp.vec3i(ids[0], ids[2], ids[2])
      elif w[2] < threshold and w[0] >= threshold and w[1] >= threshold:
        ids = wp.vec3i(ids[0], ids[1], ids[1])
      elif w[0] >= w[1] and w[0] >= w[2] and w[1] < threshold and w[2] < threshold:
        ids = wp.vec3i(ids[0], ids[0], ids[0])
      elif w[1] >= w[2] and w[0] < threshold and w[2] < threshold:
        ids = wp.vec3i(ids[1], ids[1], ids[1])
      elif w[0] < threshold and w[1] < threshold:
        ids = wp.vec3i(ids[2], ids[2], ids[2])
    elif ids[1] != ids[0]:
      edge = pb - pa
      t = wp.dot(local_witness - pa, edge) / wp.dot(edge, edge)
      if t < threshold:
        ids = wp.vec3i(ids[0], ids[0], ids[0])
      elif t > 1.0 - threshold:
        ids = wp.vec3i(ids[1], ids[1], ids[1])
  points = mat43()
  for k in range(3):
    points[k] = geom.pos + geom.rot @ geom.vert[geom.vertadr + ids[k]]
  weights = collision_primitive_core.tri_weights(witness, points[0], points[1], points[2])
  if face:
    weights = _plane_weights(witness, points[0], points[1], points[2])
  return ids, points, wp.vec4(weights[0], weights[1], weights[2], 0.0)


@wp.func
def _mesh_affine(points: mat43, weights: wp.vec4) -> Geom:
  """An affine support feature (as a heightfield prism's) anchored at the witness."""
  geom = Geom()
  geom.pos = weights[0] * points[0] + weights[1] * points[1] + weights[2] * points[2]
  geom.polyvert = wp.matrix_from_rows(points[0], points[1], points[2], wp.vec3(), wp.vec3(), wp.vec3())
  return geom


@wp.func
def _mesh_replay(
  # In:
  pos0: wp.vec3,
  quat0: wp.quat,
  pos1: wp.vec3,
  quat1: wp.quat,
  size0: wp.vec3,
  size1: wp.vec3,
  type0: int,
  type1: int,
  local0: wp.mat33,
  weight0: wp.vec4,
  local1: wp.mat33,
  weight1: wp.vec4,
  face0: wp.vec3,
  face1: wp.vec3,
  normal: wp.vec3,
  feature: wp.vec4i,
) -> tuple[float, wp.vec3, wp.mat33]:
  """A convex contact with a mesh, its mesh features rigid sets of support vertices.

  A clipped contact instead replays its provenance, with face0 and face1 the mesh sides' local
  reference or incident face normals. The position is in world coordinates.
  """
  rot0, rot1 = math.quat_to_mat(quat0), math.quat_to_mat(quat1)
  # Forward CCD's translated origin.
  origin1 = pos1 - pos0
  geom0, geom1 = Geom(), Geom()
  replaytype0, replaytype1 = type0, type1
  if type0 == GeomType.MESH:
    points0 = wp.matrix_from_rows(rot0 @ local0[0], rot0 @ local0[1], rot0 @ local0[2], wp.vec3())
    geom0 = _mesh_affine(points0, weight0)
    replaytype0 = int(GeomType.HFIELD)
  else:
    geom0.rot = rot0
    geom0.size = size0
  if type1 == GeomType.MESH:
    points1 = wp.matrix_from_rows(origin1 + rot1 @ local1[0], origin1 + rot1 @ local1[1], origin1 + rot1 @ local1[2], wp.vec3())
    geom1 = _mesh_affine(points1, weight1)
    replaytype1 = int(GeomType.HFIELD)
  else:
    geom1.pos = origin1
    geom1.rot = rot1
    geom1.size = size1
  dist = float(0.0)
  pos = wp.vec3()
  frame = wp.mat33()
  if feature[3] == collision_clip_adjoint.CLIP:
    dist, pos, frame = collision_clip_adjoint.clip_replay(
      type0, type1, wp.vec3(), rot0, size0, origin1, rot1, size1, feature, local0, face0, local1, face1
    )
  else:
    contact_dist, point0, point1, contact_normal = collision_gjk._contact_geometry(
      geom0, geom1, replaytype0, replaytype1, feature, normal
    )
    dist = contact_dist
    pos = 0.5 * (point0 + point1)
    frame = make_frame(contact_normal)
  return dist, pos + pos0, frame


@wp.func
def _mesh_contract(
  # In:
  pos0: wp.vec3,
  quat0: wp.quat,
  pos1: wp.vec3,
  quat1: wp.quat,
  size0: wp.vec3,
  size1: wp.vec3,
  type0: int,
  type1: int,
  local0: wp.mat33,
  weight0: wp.vec4,
  local1: wp.mat33,
  weight1: wp.vec4,
  face0: wp.vec3,
  face1: wp.vec3,
  normal: wp.vec3,
  feature: wp.vec4i,
  pos_bar: wp.vec3,
  dist_bar: float,
  frame_bar: wp.mat33,
):
  dist, pos, frame = _mesh_replay(
    pos0, quat0, pos1, quat1, size0, size1, type0, type1, local0, weight0, local1, weight1, face0, face1, normal, feature
  )
  return wp.dot(pos, pos_bar) + dist * dist_bar + wp.ddot(frame, frame_bar)


@wp.func
def _convex_replay(
  # In:
  geom0: Geom,
  geom1: Geom,
  geomtype0: int,
  geomtype1: int,
  reference: wp.vec3,
  feature: wp.vec4i,
) -> tuple[float, wp.vec3, wp.mat33]:
  """Assemble a single convex contact from shared support-feature derivatives."""
  dist, point0, point1, normal = collision_gjk._contact_geometry(geom0, geom1, geomtype0, geomtype1, feature, reference)
  # As in forward convex_narrowphase, contact assembly follows GJK/EPA witnesses.
  # Clipped box, cylinder and capsule/cylinder contacts have separate replays.
  return dist, 0.5 * (point0 + point1), make_frame(normal)


@wp.func
def _convex_contact(
  # In:
  pos0: wp.vec3,
  quat0: wp.quat,
  pos1: wp.vec3,
  quat1: wp.quat,
  size0: wp.vec3,
  size1: wp.vec3,
  type0: int,
  type1: int,
  normal: wp.vec3,
  feature: wp.vec4i,
  offset: wp.vec4,
) -> tuple[float, wp.vec3, wp.mat33]:
  """Rebuilds a convex contact from its recovered features; the position is in world coordinates.

  offset[0:3] moves the position in the frame of geom offset[3] (none if negative); see
  _convex_witness.
  """
  geom0, geom1 = Geom(), Geom()
  # Use forward CCD's translated origin for the contact geometry as well as its search.
  geom0.pos = wp.vec3()
  geom0.rot = math.quat_to_mat(quat0)
  geom0.size = size0
  geom1.pos = pos1 - pos0
  geom1.rot = math.quat_to_mat(quat1)
  geom1.size = size1
  if feature[3] == collision_clip_adjoint.CLIP:
    dist, pos, frame = collision_clip_adjoint.clip_replay(
      type0,
      type1,
      geom0.pos,
      geom0.rot,
      size0,
      geom1.pos,
      geom1.rot,
      size1,
      feature,
      wp.mat33(),
      wp.vec3(),
      wp.mat33(),
      wp.vec3(),
    )
  else:
    dist, pos, frame = _convex_replay(geom0, geom1, type0, type1, normal, feature)
    if offset[3] == 0.0:
      pos += geom0.rot @ wp.vec3(offset[0], offset[1], offset[2])
    elif offset[3] == 1.0:
      pos += geom1.rot @ wp.vec3(offset[0], offset[1], offset[2])
  return dist, pos + pos0, frame


@wp.func
def _convex_contract(
  # In:
  pos0: wp.vec3,
  quat0: wp.quat,
  pos1: wp.vec3,
  quat1: wp.quat,
  size0: wp.vec3,
  size1: wp.vec3,
  type0: int,
  type1: int,
  slot: int,
  normal: wp.vec3,
  feature: wp.vec4i,
  offset: wp.vec4,
  pos_bar: wp.vec3,
  dist_bar: float,
  frame_bar: wp.mat33,
):
  """Convex contact contraction with the driver's common contact-slot interface."""
  dist, pos, frame = _convex_contact(pos0, quat0, pos1, quat1, size0, size1, type0, type1, normal, feature, offset)
  return wp.dot(pos, pos_bar) + dist * dist_bar + wp.ddot(frame, frame_bar)


def create_collision_backward_context(m: Model, d: Data, nprobe: int | None = None) -> CollisionBackwardContext | None:
  """Creates shared feature-recovery scratch for convex rigid and flex contacts."""
  pair_counts = m.geom_pair_type_count
  pairs = [
    pair
    for pair, kind in MJ_COLLISION_TABLE.items()
    if kind == CollisionType.CONVEX
    and pair_counts[upper_trid_index(len(GeomType), pair[0].value, pair[1].value)]
    and not (pair == (GeomType.BOX, GeomType.BOX) and m.opt.disableflags & DisableBit.NATIVECCD)
  ]
  needs_flex_probe = bool(
    m.nflex
    and (m.has_3d_flex or m.has_flex_selfcollide or m.nflex > 1 or m.nmesh or np.any(m.geom_type.numpy() == GeomType.ELLIPSOID))
  )
  if not pairs and not needs_flex_probe and not m.has_sdf_geom:
    return None
  naconmax = d.contact.pos.shape[0]
  nflex = naconmax if needs_flex_probe else 0
  nconvex = naconmax if needs_flex_probe or any(pair[0] != GeomType.HFIELD for pair in pairs) else 0
  nhfield = naconmax if any(pair[0] == GeomType.HFIELD for pair in pairs) else 0
  nmesh = naconmax if any(GeomType.MESH in pair and pair[0] != GeomType.HFIELD for pair in pairs) else 0
  needs_convex_probe = any(first != GeomType.HFIELD and not _smooth_convex_pair(first, second) for first, second in pairs)
  gjk_iterations = int(m.opt.ccd_iterations)
  epa_iterations = int(m.opt.ccd_iterations)
  if nprobe is None:
    maxconpair = 4 if nhfield else 1
    nprobe = min(naconmax, max(maxconpair * d.naccdmax, 1)) if nhfield or needs_convex_probe else 0
    if (GeomType.CAPSULE, GeomType.CYLINDER) in pairs and not (m.opt.disableflags & DisableBit.MULTICCD):
      nprobe = naconmax  # Each retained clipped point recovers the pair's feature independently.
    if any(_clipped_pair(m, *pair) for pair in pairs):
      nprobe = naconmax  # So does each clipped box or cylinder point.
    nprobe = max(nprobe, nflex)
  if nprobe < nflex:
    raise ValueError("flex feature recovery requires naconmax scratch rows")
  if needs_convex_probe and nprobe < min(naconmax, d.naccdmax):
    raise ValueError("convex feature recovery requires at least min(naconmax, naccdmax) scratch rows")
  return CollisionBackwardContext(
    normal=wp.empty(nconvex, dtype=wp.vec3),
    contact_feature=wp.empty(nconvex, dtype=wp.vec4i),
    contact_offset=wp.empty(nconvex, dtype=wp.vec4),
    case=wp.zeros(nhfield, dtype=int),
    prism=wp.zeros(nhfield, dtype=wp.mat33),
    top=wp.zeros(nhfield, dtype=wp.mat33),
    feature=wp.zeros(nhfield, dtype=wp.vec4i),
    direction=wp.zeros(nhfield, dtype=wp.mat33),
    reference=wp.zeros(nhfield, dtype=wp.vec3),
    closest_prism=wp.empty(nhfield, dtype=wp.mat33),
    closest_direction=wp.empty(nhfield, dtype=wp.mat33),
    closest_feature=wp.empty(nhfield, dtype=wp.vec4i),
    epa_vert=wp.empty(shape=(nprobe, 10 + 2 * epa_iterations), dtype=wp.vec3),
    epa_vert_index=wp.empty(shape=(nprobe, 10 + 2 * epa_iterations), dtype=int),
    epa_face=wp.empty(shape=(nprobe, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=int),
    epa_pr=wp.empty(shape=(nprobe, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=wp.vec3),
    epa_norm2=wp.empty(shape=(nprobe, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=float),
    epa_horizon=wp.empty(shape=(nprobe, MJ_MAX_EPAHORIZON), dtype=int),
    probe_count=wp.zeros(1, dtype=int),
    overflow=wp.zeros(d.nworld, dtype=int),
    gjk_iterations=gjk_iterations,
    epa_iterations=epa_iterations,
    flex_vertices=wp.empty(nflex * 8, dtype=wp.vec3),
    flex_feature0=wp.empty(nflex, dtype=wp.vec3i),
    flex_feature1=wp.empty(nflex, dtype=wp.vec3i),
    flex_weight0=wp.empty(nflex, dtype=wp.vec4),
    flex_weight1=wp.empty(nflex, dtype=wp.vec4),
    flex_valid=wp.zeros(nflex, dtype=bool),
    mesh_feature0=wp.zeros(nmesh, dtype=wp.vec3i),
    mesh_feature1=wp.zeros(nmesh, dtype=wp.vec3i),
    mesh_weight0=wp.zeros(nmesh, dtype=wp.vec4),
    mesh_weight1=wp.zeros(nmesh, dtype=wp.vec4),
    mesh_normal0=wp.zeros(nmesh, dtype=wp.vec3),
    mesh_normal1=wp.zeros(nmesh, dtype=wp.vec3),
    **_clip_scratch(m, pairs, naconmax),
    **collision_sdf_adjoint.create_scratch(m, naconmax),
  )


def _clipped_pair(m: Model, geomtype0: int, geomtype1: int) -> bool:
  """Returns True for pairs the forward clips: convex box-box always, others with multiccd."""
  if not collision_clip_adjoint.clip_pair(geomtype0, geomtype1):
    return False
  if (geomtype0, geomtype1) == (GeomType.BOX, GeomType.BOX):
    return not (m.opt.disableflags & DisableBit.NATIVECCD)  # else the primitive box-box collider
  return not (m.opt.disableflags & DisableBit.MULTICCD)


def _clip_scratch(m: Model, pairs: list[tuple[GeomType, GeomType]], naconmax: int) -> dict[str, wp.array]:
  """Allocates per-contact scratch for the forward multicontact helpers the clip replay calls."""
  clipped = [pair for pair in pairs if _clipped_pair(m, *pair)]
  nrow = naconmax if clipped else 0
  nface = 16 if any(GeomType.CYLINDER in pair for pair in clipped) else 4  # a cylinder cap is a 16-gon
  ndeg = 3
  if any(GeomType.MESH in pair for pair in clipped):
    nface = max(nface, m.npolygonmax)
    ndeg = max(ndeg, m.nmeshdegmax)
  return {
    "clip_n1": wp.empty((nrow, ndeg), dtype=wp.vec3),
    "clip_n2": wp.empty((nrow, ndeg), dtype=wp.vec3),
    "clip_idx1": wp.empty((nrow, ndeg), dtype=int),
    "clip_idx2": wp.empty((nrow, ndeg), dtype=int),
    "clip_edge": wp.empty((nrow, ndeg), dtype=wp.vec3),
    "clip_endvert": wp.empty((nrow, ndeg), dtype=wp.vec3),
    "clip_face1": wp.empty((nrow, nface), dtype=wp.vec3),
    "clip_face2": wp.empty((nrow, nface), dtype=wp.vec3),
  }


@wp.func
def _hfield_simplex(
  # In:
  geom2: Geom,
  geomtype2: int,
  reference: wp.vec3,
  result: collision_gjk.GJKResult,
  is_gjk: bool,
  face_vertices: wp.vec3i,
  epa_vert: wp.array[wp.vec3],
  epa_vert_index: wp.array[int],
) -> tuple[bool, wp.mat33, wp.mat33, wp.vec4i]:
  """Recover prism points, support directions, and support IDs of a GJK simplex or EPA face."""
  prism = wp.mat33()
  directions = wp.mat33()
  features = wp.vec4i(-1, -1, -1, -1)
  axial_cap = bool(False)
  if geomtype2 == GeomType.CYLINDER and geom2.margin == 0.0:
    local_ref = wp.transpose(geom2.rot) @ wp.normalize(reference)
    axial_cap = local_ref[2] != 0.0 and wp.length_sq(wp.vec2(local_ref[0], local_ref[1])) <= collision_gjk._NORMAL_EPS2
  for k in range(3):
    if is_gjk:
      vertex = wp.min(k, result.dim - 1)
      point1 = result.simplex1[vertex]
      point2 = result.simplex2[vertex]
      feature = result.simplex_index2[vertex]
    else:
      vertex = face_vertices[k]
      point1 = epa_vert[2 * vertex]
      point2 = epa_vert[2 * vertex + 1]
      feature = epa_vert_index[2 * vertex + 1]
    if geomtype2 == GeomType.CAPSULE:
      axis = wp.vec3(geom2.rot[0, 2], geom2.rot[1, 2], geom2.rot[2, 2])
      height = wp.dot(point2 - geom2.pos, axis)
      feature = wp.where(height > 0.0, 0, wp.where(height < 0.0, 1, 2))
    elif axial_cap:
      feature += collision_gjk_adjoint._CYLINDER_AXIAL_CAP
    ok, direction = collision_gjk_adjoint._recover_direction(
      geom2.vert, geomtype2, point2, feature, geom2.pos, geom2.rot, geom2.size, geom2.margin, geom2.vertadr, reference
    )
    if not ok:
      return False, prism, directions, features
    prism[k] = point1
    directions[k] = direction
    features[k] = feature
  return True, prism, directions, features


# Isolate iterative collision code from replay adjoint code generation.
@wp.kernel(module="unique", enable_backward=False)
def _hfield_witness(
  # Model:
  opt_ccd_tolerance: wp.array[float],
  geom_type: wp.array[int],
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  geom_rbound: wp.array2d[float],
  geom_gap: wp.array2d[float],
  mesh_vertadr: wp.array[int],
  mesh_vertnum: wp.array[int],
  mesh_graphadr: wp.array[int],
  mesh_hullvertadr: wp.array[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_graph: wp.array[int],
  mesh_hullblk: wp.array[wp.vec2i],
  mesh_hulledge_vert: wp.array[vec12],
  mesh_hulledge_id: wp.array[wp.vec4i],
  mesh_polynum: wp.array[int],
  mesh_polyadr: wp.array[int],
  mesh_polynormal: wp.array[wp.vec3],
  mesh_polyvertadr: wp.array[int],
  mesh_polyvertnum: wp.array[int],
  mesh_polyvert: wp.array[int],
  mesh_polymapadr: wp.array[int],
  mesh_polymapnum: wp.array[int],
  mesh_polymap: wp.array[int],
  hfield_size: wp.array[wp.vec4],
  hfield_nrow: wp.array[int],
  hfield_ncol: wp.array[int],
  hfield_adr: wp.array[int],
  hfield_data: wp.array[float],
  pair_geom1: wp.array[int],
  pair_geom2: wp.array[int],
  pair_gap: wp.array2d[float],
  mesh_graphvert: wp.array[wp.vec3],
  # Data in:
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  contact_dist_in: wp.array[float],
  contact_pos_in: wp.array[wp.vec3],
  contact_frame_in: wp.array[wp.mat33],
  contact_includemargin_in: wp.array[float],
  contact_geom_in: wp.array[wp.vec2i],
  contact_worldid_in: wp.array[int],
  contact_geomcollisionid_in: wp.array[int],
  nacon_in: wp.array[int],
  # In:
  epa_vert_in: wp.array2d[wp.vec3],
  epa_vert_index_in: wp.array2d[int],
  epa_face_in: wp.array2d[int],
  epa_pr_in: wp.array2d[wp.vec3],
  epa_norm2_in: wp.array2d[float],
  epa_horizon_in: wp.array2d[int],
  probe_count_in: wp.array[int],
  gjk_iterations: int,
  epa_iterations: int,
  # Data out:
  overflow_out: wp.array[int],
  # Out:
  case_out: wp.array[int],
  prism_out: wp.array[wp.mat33],
  top_out: wp.array[wp.mat33],
  feature_out: wp.array[wp.vec4i],
  direction_out: wp.array[wp.mat33],
  reference_out: wp.array[wp.vec3],
  closest_prism_out: wp.array[wp.mat33],
  closest_direction_out: wp.array[wp.mat33],
  closest_feature_out: wp.array[wp.vec4i],
):
  cid = wp.tid()
  if cid >= nacon_in[0]:
    return
  case_out[cid] = _CASE_DEAD
  geoms = contact_geom_in[cid]
  g1 = geoms[0]
  g2 = geoms[1]
  if g1 < 0 or g2 < 0:
    return
  if geom_type[g1] != GeomType.HFIELD:
    return
  contact_dist = contact_dist_in[cid]
  if wp.abs(contact_dist) >= _JUNK_DIST:
    return

  worldid = contact_worldid_in[cid]
  contact_pos = contact_pos_in[cid]
  contact_frame = contact_frame_in[cid]
  normal = wp.vec3(contact_frame[0, 0], contact_frame[0, 1], contact_frame[0, 2])
  half_dist = -0.5 * contact_dist
  witness1 = contact_pos + half_dist * normal
  witness2 = contact_pos - half_dist * normal
  geom1_pos = geom_xpos_in[worldid, g1]
  geom1_mat = math.quat_to_mat(geom_xquat_in[worldid, g1])
  geom2_pos = geom_xpos_in[worldid, g2]
  geom2_mat = math.quat_to_mat(geom_xquat_in[worldid, g2])
  local1 = wp.transpose(geom1_mat) @ (witness1 - geom1_pos)
  local2 = wp.transpose(geom2_mat) @ (witness2 - geom2_pos)
  prism_out[cid] = wp.matrix_from_rows(local1, local2, wp.vec3(0.0, 0.0, 0.0))
  case_out[cid] = int(_CASE_FROZEN) | wp.where(contact_dist < 0.0, _CASE_NEG_BIT, 0)

  geomtype2 = geom_type[g2]
  supported = (
    geomtype2 == GeomType.SPHERE
    or geomtype2 == GeomType.CAPSULE
    or geomtype2 == GeomType.ELLIPSOID
    or geomtype2 == GeomType.CYLINDER
    or geomtype2 == GeomType.BOX
    or geomtype2 == GeomType.MESH
  )
  if not supported:
    return
  margin = contact_includemargin_in[cid]
  tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
  # Contacts retain the margin, but not the gap or explicit pair id.
  gap_worldid = worldid % geom_gap.shape[0]
  gap = geom_gap[gap_worldid, g1] + geom_gap[gap_worldid, g2]
  # Match nxn_pairid in io.py, where the last explicit pair for a geom pair wins.
  for p in range(pair_geom1.shape[0]):
    pair1, pair2 = pair_geom1[p], pair_geom2[p]
    if (pair1 == g1 and pair2 == g2) or (pair1 == g2 and pair2 == g1):
      gap = pair_gap[worldid % pair_gap.shape[0], p]

  # Bound the prism search for this retained contact.
  no_hf_collision, xmin, xmax, ymin, ymax, zmin, zmax = _hfield_filter(
    geom_dataid,
    geom_size,
    geom_rbound,
    mesh_vertadr,
    mesh_vertnum,
    mesh_graphadr,
    mesh_hullvertadr,
    mesh_vert,
    mesh_graph,
    mesh_hullblk,
    mesh_hulledge_vert,
    mesh_hulledge_id,
    hfield_size,
    mesh_graphvert,
    geom_xpos_in,
    geom_xquat_in,
    geomtype2,
    worldid,
    g1,
    g2,
    margin + gap,
  )
  if no_hf_collision:
    return

  geom1, geom2 = geom_collision_pair(
    geom_type,
    geom_dataid,
    geom_size,
    mesh_vertadr,
    mesh_vertnum,
    mesh_graphadr,
    mesh_hullvertadr,
    mesh_vert,
    mesh_graph,
    mesh_hullblk,
    mesh_hulledge_vert,
    mesh_hulledge_id,
    mesh_polynum,
    mesh_polyadr,
    mesh_polynormal,
    mesh_polyvertadr,
    mesh_polyvertnum,
    mesh_polyvert,
    mesh_polymapadr,
    mesh_polymapnum,
    mesh_polymap,
    mesh_graphvert,
    geom_xpos_in,
    geom_xquat_in,
    geoms,
    worldid,
  )

  hfield_mat_t = wp.transpose(geom1_mat)
  geom2.pos = hfield_mat_t @ (geom2.pos - geom1_pos)
  geom2.rot = hfield_mat_t @ geom2.rot
  geom1.pos = wp.vec3(0.0, 0.0, 0.0)
  geom1.rot = wp.identity(n=3, dtype=float)

  hfield_id = geom_dataid[worldid % geom_dataid.shape[0], g1]
  nrow = hfield_nrow[hfield_id]
  ncol = hfield_ncol[hfield_id]
  size = hfield_size[hfield_id]

  planar, plane_face = _hfield_plane(
    hfield_data,
    hfield_adr[hfield_id],
    nrow,
    ncol,
    size,
    wp.vec3(xmin, ymin, zmin),
    wp.vec3(xmax, ymax, zmax),
    geom2,
    geomtype2,
    margin + gap,
  )
  if planar:
    top_out[cid] = plane_face
    feature_out[cid] = wp.vec4i(contact_geomcollisionid_in[cid], 0, 0, 0)
    case_out[cid] = _CASE_PLANE
    return

  cmin, cmax, rmin, rmax = _hfield_subgrid(nrow, ncol, size, xmin, xmax, ymin, ymax)
  dx = (2.0 * size[0]) / float(ncol - 1)
  dy = (2.0 * size[1]) / float(nrow - 1)
  adr = hfield_adr[hfield_id]
  geom2.margin = 2.0 * margin

  geom2_axis = wp.vec3(geom2.rot[0, 2], geom2.rot[1, 2], geom2.rot[2, 2])

  # Each contact uses its own scratch row for feature recovery.
  rowid = wp.atomic_add(probe_count_in, 0, 1)  # kernel_analyzer: ignore[atomic]
  if rowid >= epa_vert_in.shape[0]:
    return  # Keep the frozen-witness replay when scratch is exhausted.

  epa_vert = epa_vert_in[rowid]
  epa_vert_index = epa_vert_index_in[rowid]
  epa_face = epa_face_in[rowid]
  epa_pr = epa_pr_in[rowid]
  epa_norm2 = epa_norm2_in[rowid]
  epa_horizon = epa_horizon_in[rowid]

  radius = geom_rbound[worldid % geom_rbound.shape[0], g2]
  radius2 = radius * radius
  best_error = float(MJ_MAXVAL)
  winner = _HfieldContacts()
  winning_slot = int(-1)
  winning_prism = mat63()
  clipped_error = float(MJ_MAXVAL)
  clipped_slot = int(-1)
  clipped_surface = wp.mat33()
  count = int(0)
  clipped_count = int(0)
  hfield_prism = mat63()
  prism_grid = wp.vec3i()

  # Match forward's candidates, including make_frame's world-normal normalization.
  for r in range(rmin, rmax):
    if count >= MJ_MAXCONPAIR or best_error == 0.0:
      break
    for i in range(2):
      hfield_prism, prism_grid = _hfield_next_prism(
        hfield_data, adr, ncol, size, dx, dy, hfield_prism, prism_grid, r + 1 - i, cmin
      )

    for c in range(cmin + 1, cmax + 1):
      if count >= MJ_MAXCONPAIR or best_error == 0.0:
        break
      for i in range(2):
        if count >= MJ_MAXCONPAIR or best_error == 0.0:
          break
        hfield_prism, prism_grid = _hfield_next_prism(
          hfield_data, adr, ncol, size, dx, dy, hfield_prism, prism_grid, r + 1 - i, c
        )
        contacts = _hfield_prism_contacts(
          hfield_data,
          adr,
          nrow,
          ncol,
          size,
          geom1,
          geom2,
          geomtype2,
          hfield_prism,
          prism_grid,
          zmin,
          margin,
          gap,
          tolerance,
          gjk_iterations,
          epa_iterations,
          count == 0,
          epa_vert,
          epa_vert_index,
          epa_face,
          epa_pr,
          epa_norm2,
          epa_horizon,
          False,
          worldid,
          overflow_out,
        )
        for slot in range(8):
          if (contacts.mask & (1 << slot)) == 0:
            continue
          pos = geom1_mat @ contacts.pos[slot] + geom1_pos
          distance_error = contacts.dist[slot] - contact_dist
          error = wp.length_sq(pos - contact_pos) + distance_error * distance_error
          error += radius2 * wp.length_sq(wp.normalize(geom1_mat @ contacts.normal[slot]) - normal)
          if contacts.source == _HFIELD_CLIP:
            if clipped_count >= MJ_MAXCONPAIR:
              break
            clipped_count += 1
            if error < clipped_error:
              clipped_error = error
              clipped_slot = slot
              clipped_surface = contacts.surface
          else:
            if count >= MJ_MAXCONPAIR or best_error == 0.0:
              break
            count += 1
            if error < best_error:
              best_error = error
              winner = contacts
              winning_slot = slot
              winning_prism = hfield_prism

  if best_error == MJ_MAXVAL:
    flat, flat_geom, _flat_dist, _flat_pos, _flat_normal, flat_face = _hfield_flat_contact(
      hfield_data,
      adr,
      nrow,
      ncol,
      size,
      cmin,
      cmax,
      rmin,
      rmax,
      geom2,
      geomtype2,
      margin,
      gap,
      tolerance,
      gjk_iterations,
      epa_iterations,
      epa_vert,
      epa_vert_index,
      epa_face,
      epa_pr,
      epa_norm2,
      epa_horizon,
      False,
      worldid,
      overflow_out,
    )
    if not flat:
      if clipped_slot < 0:
        return
      top_out[cid] = clipped_surface
      # Slots 0..7 belong to the primitive plane manifold.
      feature_out[cid] = wp.vec4i(8 + clipped_slot, 0, 0, 0)
      case_out[cid] = _CASE_FACE
      return
    geom1 = flat_geom
    winner.center = flat_geom.pos
    winner.surface = flat_face
  elif winner.source == _HFIELD_FACE:
    top_out[cid] = winner.surface
    feature_out[cid] = wp.vec4i(winning_slot, 0, 0, 0)
    case_out[cid] = _CASE_FACE
    return
  elif winner.source == _HFIELD_EDGE or winner.sign != 0:
    if winner.source == _HFIELD_EDGE:
      vertices = _hfield_edge_vertices(3 + winning_slot // 2)
      winner.capsule = wp.matrix_from_rows(winning_prism[vertices[0]], winning_prism[vertices[1]], wp.vec3())
      winner.sign = 1 - 2 * (winning_slot % 2)
    prism_out[cid] = winner.capsule
    feature_out[cid] = wp.vec4i(winner.sign, 0, 0, 0)
    top_out[cid] = wp.mat33()
    case_out[cid] = _CASE_CAPSULE
    return
  else:
    geom1.polyvert = winning_prism
  _probe_dist, ncontact, _probe_point1, _probe_point2, tag, result, closest_idx, witness_idx = collision_gjk_adjoint._ccd_probe(
    tolerance,
    gap,
    gjk_iterations,
    epa_iterations,
    geom1,
    geom2,
    GeomType.HFIELD.value,
    geomtype2,
    winner.center,
    geom2.pos,
    epa_vert,
    epa_vert_index,
    epa_face,
    epa_pr,
    epa_norm2,
    epa_horizon,
    worldid,
    overflow_out,
  )
  if ncontact == 0:
    return

  top_out[cid] = winner.surface
  surface_case = wp.where(wp.length_sq(winner.surface[1] - winner.surface[0]) > 0.0, int(_CASE_SURFACE_FACE_BIT), 0)

  if geomtype2 == GeomType.SPHERE or geomtype2 == GeomType.CAPSULE:
    if tag == collision_gjk_adjoint._TAG_GJK_FEATURE:
      dim = result.dim
      if dim < 1 or dim > 3:
        return
      signs = int(0)
      points = wp.mat33()
      for i in range(3):
        if i < dim:
          points[i] = result.simplex1[i]
          height = wp.dot(result.simplex2[i] - geom2.pos, geom2_axis)
          code = wp.where(height > 0.0, 1, wp.where(height < 0.0, 2, 0))
          signs |= code << (2 * i)
      prism_out[cid] = points
      case_out[cid] = surface_case | int(_CASE_GJK_FEATURE) | (dim << _CASE_DIM_SHIFT) | (signs << _CASE_SIGN_SHIFT)
      return

  is_gjk = tag == collision_gjk_adjoint._TAG_GJK_FEATURE
  face_vertices = wp.vec3i()
  reference = wp.vec3()
  if is_gjk:
    if result.dim < 1 or result.dim > 3:
      return
    reference = result.x2 - result.x1
  elif tag == collision_gjk_adjoint._TAG_EPA and witness_idx >= 0:
    face_vertices = _get_face_verts(epa_face[witness_idx])
    reference = epa_pr[closest_idx]
  else:
    return

  ok, prism, directions, features = _hfield_simplex(
    geom2, geomtype2, reference, result, is_gjk, face_vertices, epa_vert, epa_vert_index
  )
  if not ok:
    return
  use_ray = witness_idx != closest_idx
  if use_ray:
    closest_vertices = _get_face_verts(epa_face[closest_idx])
    ok, closest_prism, closest_direction, closest_feature = _hfield_simplex(
      geom2, geomtype2, reference, result, False, closest_vertices, epa_vert, epa_vert_index
    )
    if not ok:
      return
    closest_prism_out[cid] = closest_prism
    closest_direction_out[cid] = closest_direction
    closest_feature_out[cid] = closest_feature

  prism_out[cid] = prism
  direction_out[cid] = directions
  feature_out[cid] = features
  if geomtype2 == GeomType.ELLIPSOID or geomtype2 == GeomType.CYLINDER or geomtype2 == GeomType.BOX:
    # Use the shared support derivative against the selected affine prism feature.
    prism_geom = collision_gjk._prism_feature(prism)
    analytic_feature = wp.vec4i()
    unique_witness = bool(True)
    if geomtype2 == GeomType.BOX:
      analytic_feature[1] = collision_gjk._simplex_feature(
        geom2, GeomType.BOX.value, mat43(), features, result.dim if is_gjk else 3
      )
      # Overlapping flat features leave tangent coordinates undetermined. Keep
      # forward's EPA witness there instead of choosing a different point.
      _projection0, _projection1, shared = _hfield_shared_tangents(prism_geom, geom2, geomtype2, analytic_feature[1])
      unique_witness = shared == 0
    elif geomtype2 == GeomType.CYLINDER:
      cylinder_features = features
      for i in range(3):
        cylinder_features[i] = features[i] % 2
      analytic_feature[1] = collision_gjk._simplex_feature(
        geom2, GeomType.CYLINDER.value, mat43(), cylinder_features, result.dim if is_gjk else 3
      )
      analytic_feature = collision_gjk._cap_features(
        prism_geom,
        geom2,
        GeomType.HFIELD.value,
        geomtype2,
        analytic_feature,
        wp.normalize(reference),
        contact_dist,
        hfield_mat_t @ (contact_pos - geom1_pos),
        tolerance,
      )
      # Record the interpolation that selects coordinates along shared tangents.
      _projection0, _projection1, shared = _hfield_shared_tangents(prism_geom, geom2, geomtype2, analytic_feature[1])
      analytic_feature[2] = shared
      if shared > 0:
        # Retain each sampled cap ID and axial flag in two bits for tangent replay.
        for i in range(3):
          analytic_feature[3] |= features[i] << (2 * i)
    if unique_witness:
      reference_out[cid] = collision_gjk._refine_normal(
        prism_geom, geom2, GeomType.HFIELD.value, geomtype2, analytic_feature, reference, gjk_iterations
      )
      feature_out[cid] = analytic_feature
      support_case = surface_case | int(_CASE_SUPPORT)
      if geomtype2 == GeomType.CYLINDER and analytic_feature[2] > 0:
        if is_gjk:
          support_case |= result.dim << _CASE_DIM_SHIFT
        elif use_ray:
          support_case |= int(_CASE_EPA_RAY_BIT)
      case_out[cid] = support_case
      return
  reference_out[cid] = reference
  if is_gjk:
    case_out[cid] = surface_case | int(_CASE_GJK_FEATURE) | (result.dim << _CASE_DIM_SHIFT)
  else:
    case_out[cid] = surface_case | int(_CASE_EPA) | wp.where(use_ray, int(_CASE_EPA_RAY_BIT), 0)


@wp.func
def _plane_replay(
  # In:
  normal: wp.vec3,
  point: wp.vec3,
  geom: Geom,
  geomtype: int,
  slot: int,
  mesh_point: wp.vec3,
) -> tuple[float, wp.vec3, wp.mat33]:
  """Replay a plane contact with the retained primitive contact slot."""
  dist, pos = float(0.0), wp.vec3()
  frame = make_frame(normal)
  if geomtype == GeomType.SPHERE:
    dist, pos = collision_primitive_core.plane_sphere(normal, point, geom.pos, geom.size[0])
  elif geomtype == GeomType.CAPSULE:
    cap_dist, cap_pos, frame = collision_primitive_core.plane_capsule(
      normal, point, geom.pos, geom.rot[:, 2], geom.size[0], geom.size[1]
    )
    if slot == 0:
      dist, pos = cap_dist[0], cap_pos[0]
    else:
      dist, pos = cap_dist[1], cap_pos[1]
  elif geomtype == GeomType.ELLIPSOID:
    dist, pos, _normal = collision_primitive_core.plane_ellipsoid(normal, point, geom.pos, geom.rot, geom.size)
  elif geomtype == GeomType.CYLINDER:
    cyl_dist, cyl_pos, _normal = collision_primitive_core.plane_cylinder(
      normal, point, geom.pos, geom.rot, geom.size[0], geom.size[1]
    )
    for i in range(4):
      if i == slot:
        dist, pos = cyl_dist[i], cyl_pos[i]
  elif geomtype == GeomType.BOX:
    box_dist, box_pos, _normal = collision_primitive_core.plane_box(normal, point, geom.pos, geom.rot, geom.size)
    for i in range(8):
      if i == slot:
        dist, pos = box_dist[i], box_pos[i]
  elif geomtype == GeomType.MESH:
    vertex = geom.pos + geom.rot @ mesh_point
    dist, pos = collision_primitive_core.plane_sphere(normal, point, vertex, 0.0)
  return dist, pos, frame


@wp.func
def _hfield_contact_geometry(
  # In:
  distance: float,
  point1: wp.vec3,
  point2: wp.vec3,
  normal: wp.vec3,
  margin: float,
  hfield_pos: wp.vec3,
  hfield_mat: wp.mat33,
  surface: wp.mat33,
  contact_case: int,
) -> tuple[float, wp.vec3, wp.mat33]:
  normal = wp.normalize(normal)
  if (contact_case & _CASE_SURFACE_FACE_BIT) != 0:
    normal = _hfield_face_normal(surface)
    distance = wp.dot(point2 - point1, normal)
  pos = hfield_mat @ (0.5 * (point1 + point2 + margin * normal)) + hfield_pos
  return distance + margin, pos, make_frame(hfield_mat @ normal)


# One contact's recovered heightfield replay inputs, as stored in CollisionBackwardContext.
@wp.struct
class _HfieldReplay:
  contact_case: int
  prism: wp.mat33
  top: wp.mat33
  feature: wp.vec4i
  direction: wp.mat33
  reference: wp.vec3
  closest_prism: wp.mat33
  closest_direction: wp.mat33
  closest_feature: wp.vec4i


@wp.func
def _hfield_tangent_point(geom: Geom, replay: _HfieldReplay) -> tuple[int, wp.vec3]:
  """Retained cylinder support interpolation along a shared contact tangent."""
  sampled_feature = wp.vec4i()
  for i in range(3):
    sampled_feature[i] = (replay.feature[3] >> (2 * i)) & 3
  dim = (replay.contact_case >> _CASE_DIM_SHIFT) & _CASE_DIM_MASK
  normal = wp.vec3()
  point1, point2 = wp.vec3(), wp.vec3()
  if dim > 0:
    ok, _distance, point1, point2, normal = collision_gjk_adjoint._replay_gjk(
      geom.vert,
      dim,
      GeomType.CYLINDER.value,
      sampled_feature,
      replay.prism,
      replay.direction,
      geom.pos,
      geom.rot,
      geom.size,
      2.0 * geom.margin,
      geom.vertadr,
    )
  else:
    ok, _distance, point1, point2 = collision_gjk_adjoint._replay_epa(
      geom.vert,
      GeomType.CYLINDER.value,
      sampled_feature,
      replay.prism,
      replay.direction,
      replay.reference,
      geom.pos,
      geom.rot,
      geom.size,
      2.0 * geom.margin,
      geom.vertadr,
      bool(replay.contact_case & _CASE_EPA_RAY_BIT),
      replay.closest_prism,
      replay.closest_direction,
      replay.closest_feature,
    )
    normal = wp.normalize(point1 - point2)
  return ok, 0.5 * (point1 + point2 + geom.margin * normal)


@wp.func(inline=False)
def _hfield_support_geometry(
  # In:
  geom: Geom,
  geomtype: int,
  replay: _HfieldReplay,
  interpolation_offset: wp.vec3,
) -> tuple[float, wp.vec3, wp.vec3, wp.vec3]:
  """Evaluate retained support features separately from the primitive heightfield paths."""
  feature = replay.feature
  prism_geom = collision_gjk._prism_feature(replay.prism)
  dist, x1, x2, support_normal = collision_gjk._contact_geometry(
    prism_geom, geom, GeomType.HFIELD.value, geomtype, feature, replay.reference
  )
  if geomtype == GeomType.CYLINDER and feature[2] > 0:
    # Stationarity leaves shared tangent coordinates free. Preserve the
    # interpolation selected by forward GJK/EPA, including its derivative.
    ok, tangent_point = _hfield_tangent_point(geom, replay)
    if ok != 0:
      projection0, dimension0 = collision_gjk._feature_projection(prism_geom, GeomType.HFIELD.value, feature[0])
      projection1, dimension1 = collision_gjk._feature_projection(geom, geomtype, feature[1])
      shared = projection0 if dimension0 <= dimension1 else projection1
      offset = shared @ (tangent_point - 0.5 * (x1 + x2) + interpolation_offset)
      x1 += offset
      x2 += offset
  return dist, x1, x2, support_normal


@wp.func
def _hfield_replay(
  # In:
  geom1_pos: wp.vec3,
  geom1_quat: wp.quat,
  geom2: Geom,
  geom2_quat: wp.quat,
  geomtype2: int,
  replay: _HfieldReplay,
  interpolation_offset: wp.vec3,
) -> tuple[float, wp.vec3, wp.mat33]:
  """Evaluates heightfield contact geometry with the recovered feature fixed."""
  contact_case, prism, top, feature = replay.contact_case, replay.prism, replay.top, replay.feature
  tag = contact_case & _CASE_TAG_MASK
  if tag == _CASE_DEAD:
    return 0.0, wp.vec3(), wp.mat33()

  geom1_mat = math.quat_to_mat(geom1_quat)
  geom2_mat = math.quat_to_mat(geom2_quat)
  geom2_pos = geom2.pos
  geom2_size = geom2.size
  margin = geom2.margin
  mesh_vert, vertadr = geom2.vert, geom2.vertadr

  if tag == _CASE_PLANE or tag == _CASE_FACE:
    plane_normal = _hfield_face_normal(top)
    plane_geom = geom2
    plane_geom.pos = wp.transpose(geom1_mat) @ (geom2_pos - geom1_pos)
    plane_geom.rot = wp.transpose(geom1_mat) @ geom2_mat
    if tag == _CASE_FACE and geomtype2 == GeomType.CAPSULE and feature[0] >= 8:
      _hit, plane_dist, plane_point, plane_normal = _hfield_clipped_capsule(plane_geom, top, feature[0] - 8)
      return plane_dist, geom1_mat @ plane_point + geom1_pos, make_frame(geom1_mat @ plane_normal)
    plane_dist, plane_point, plane_frame = _plane_replay(plane_normal, top[0], plane_geom, geomtype2, feature[0], prism[1])
    if geomtype2 == GeomType.CYLINDER:
      plane_point += interpolation_offset - wp.dot(interpolation_offset, plane_normal) * plane_normal
    return plane_dist, geom1_mat @ plane_point + geom1_pos, make_frame(geom1_mat @ plane_normal)

  if tag == _CASE_FROZEN:
    dist0, x1w, x2w = collision_gjk_adjoint._replay_frozen(
      prism, (contact_case & _CASE_NEG_BIT) != 0, geom1_pos, geom1_mat, geom2_pos, geom2_mat
    )
    return dist0, 0.5 * (x1w + x2w), make_frame(x1w - x2w if dist0 <= 0.0 else x2w - x1w)

  hfield_mat_t = wp.transpose(geom1_mat)
  local_pos = hfield_mat_t @ (geom2_pos - geom1_pos)
  local_mat = hfield_mat_t @ geom2_mat
  shape_margin = 2.0 * margin

  if tag == _CASE_CAPSULE:
    capsule_geom = geom2
    capsule_geom.pos = local_pos
    capsule_geom.rot = local_mat
    _hit, edge_dist, edge_pos, edge_normal = _hfield_capsule_feature(capsule_geom, prism[0], prism[1], feature[0])
    return edge_dist, geom1_mat @ edge_pos + geom1_pos, make_frame(geom1_mat @ edge_normal)

  ok = int(0)
  dist = float(0.0)
  x1 = wp.vec3(0.0, 0.0, 0.0)
  x2 = wp.vec3(0.0, 0.0, 0.0)

  if tag == _CASE_SUPPORT:
    local_geom = geom2
    local_geom.pos = local_pos
    local_geom.rot = local_mat
    dist, x1, x2, support_normal = _hfield_support_geometry(local_geom, geomtype2, replay, interpolation_offset)
    return _hfield_contact_geometry(
      dist - margin, x1, x2 - margin * support_normal, support_normal, margin, geom1_pos, geom1_mat, top, contact_case
    )
  elif tag == _CASE_GJK_FEATURE:
    dim = (contact_case >> _CASE_DIM_SHIFT) & _CASE_DIM_MASK
    normal_f = wp.vec3()
    if geomtype2 == GeomType.SPHERE or geomtype2 == GeomType.CAPSULE:
      axis_f = wp.vec3(local_mat[0, 2], local_mat[1, 2], local_mat[2, 2])
      half_f = wp.where(geomtype2 == GeomType.CAPSULE, geom2_size[1], 0.0)
      ok, dist, x1, x2, normal_f = collision_gjk_adjoint._replay_gjk_feature(
        dim,
        contact_case >> _CASE_SIGN_SHIFT,
        prism,
        local_pos,
        axis_f,
        geom2_size[0],
        half_f,
        shape_margin,
      )
    else:
      ok, dist, x1, x2, normal_f = collision_gjk_adjoint._replay_gjk(
        mesh_vert,
        dim,
        geomtype2,
        feature,
        prism,
        replay.direction,
        local_pos,
        local_mat,
        geom2_size,
        shape_margin,
        vertadr,
      )
    if ok != 0:
      return _hfield_contact_geometry(dist, x1, x2, normal_f, margin, geom1_pos, geom1_mat, top, contact_case)
    return 0.0, wp.vec3(), wp.mat33()
  elif tag == _CASE_EPA:
    ok, dist, x1, x2 = collision_gjk_adjoint._replay_epa(
      mesh_vert,
      geomtype2,
      feature,
      prism,
      replay.direction,
      replay.reference,
      local_pos,
      local_mat,
      geom2_size,
      shape_margin,
      vertadr,
      bool(contact_case & _CASE_EPA_RAY_BIT),
      replay.closest_prism,
      replay.closest_direction,
      replay.closest_feature,
    )

  if ok == 0:
    return 0.0, wp.vec3(), wp.mat33()

  normal = x1 - x2 if dist <= 0.0 else x2 - x1
  return _hfield_contact_geometry(dist, x1, x2, normal, margin, geom1_pos, geom1_mat, top, contact_case)


@wp.func
def _hfield_interpolation_offset(
  # In:
  geom1_pos: wp.vec3,
  geom1_quat: wp.quat,
  geom2: Geom,
  geom2_quat: wp.quat,
  replay: _HfieldReplay,
  reference_pos: wp.vec3,
) -> wp.vec3:
  """Cylinder replay roundoff to the forward contact, which is held fixed by differentiation."""
  tag = replay.contact_case & _CASE_TAG_MASK
  if tag == _CASE_PLANE or tag == _CASE_FACE or (tag == _CASE_SUPPORT and replay.feature[2] > 0):
    # Retain the forward-selected tangent position and its interpolation derivative.
    _dist, point, _frame = _hfield_replay(geom1_pos, geom1_quat, geom2, geom2_quat, GeomType.CYLINDER.value, replay, wp.vec3())
    return wp.transpose(math.quat_to_mat(geom1_quat)) @ (reference_pos - point)
  return wp.vec3()


@wp.func
def _hfield_contract(
  # In:
  geom1_pos: wp.vec3,
  geom1_quat: wp.quat,
  geom2: Geom,
  geom2_quat: wp.quat,
  geomtype2: int,
  replay: _HfieldReplay,
  pos_bar: wp.vec3,
  dist_bar: float,
  frame_bar: wp.mat33,
  interpolation_offset: wp.vec3,
):
  dist, pos, frame = _hfield_replay(geom1_pos, geom1_quat, geom2, geom2_quat, geomtype2, replay, interpolation_offset)
  phi = wp.dot(pos, pos_bar) + dist * dist_bar
  return phi + wp.ddot(frame, frame_bar)


@event_scope
def hfield_contact_witness(m: Model, d_out: Data, ctx: CollisionBackwardContext):
  """Recover heightfield prism features in reusable backward scratch."""
  naconmax = ctx.case.shape[0]
  ctx.probe_count.zero_()

  wp.launch(
    _hfield_witness,
    dim=naconmax,
    inputs=[
      m.opt.ccd_tolerance,
      m.geom_type,
      m.geom_dataid,
      m.geom_size,
      m.geom_rbound,
      m.geom_gap,
      m.mesh_vertadr,
      m.mesh_vertnum,
      m.mesh_graphadr,
      m.mesh_hullvertadr,
      m.mesh_vert,
      m.mesh_graph,
      m.mesh_hullblk,
      m.mesh_hulledge_vert,
      m.mesh_hulledge_id,
      m.mesh_polynum,
      m.mesh_polyadr,
      m.mesh_polynormal,
      m.mesh_polyvertadr,
      m.mesh_polyvertnum,
      m.mesh_polyvert,
      m.mesh_polymapadr,
      m.mesh_polymapnum,
      m.mesh_polymap,
      m.hfield_size,
      m.hfield_nrow,
      m.hfield_ncol,
      m.hfield_adr,
      m.hfield_data,
      m.pair_geom1,
      m.pair_geom2,
      m.pair_gap,
      m.mesh_graphvert,
      d_out.geom_xpos,
      d_out.geom_xquat,
      d_out.contact.dist,
      d_out.contact.pos,
      d_out.contact.frame,
      d_out.contact.includemargin,
      d_out.contact.geom,
      d_out.contact.worldid,
      d_out.contact.geomcollisionid,
      d_out.nacon,
      ctx.epa_vert,
      ctx.epa_vert_index,
      ctx.epa_face,
      ctx.epa_pr,
      ctx.epa_norm2,
      ctx.epa_horizon,
      ctx.probe_count,
      ctx.gjk_iterations,
      ctx.epa_iterations,
    ],
    outputs=[
      ctx.overflow,
      ctx.case,
      ctx.prism,
      ctx.top,
      ctx.feature,
      ctx.direction,
      ctx.reference,
      ctx.closest_prism,
      ctx.closest_direction,
      ctx.closest_feature,
    ],
    block_dim=m.block_dim.convex_ccd,
  )
