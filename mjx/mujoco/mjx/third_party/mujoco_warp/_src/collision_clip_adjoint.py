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
"""Reverse mode for box and cylinder contacts clipped by multicontact.

Multicontact clips the incident face or edge of one geom against the side planes of the other
geom's reference face: a box face, or a cylinder cap approximated as a 16-gon. Each clipped contact
point is either an incident vertex, an incident edge crossing a reference side plane, or a
reference vertex moved along the reference normal onto the incident face. The witness pass replays
the forward's GJK/EPA, face selection and clipping in the same float32 operations, records that
provenance with vertex codes, and matches it to the stored contact. The contract then rebuilds the
point from the geom poses with the provenance fixed.

Vertex codes: a box corner is 0-7 (bits 0-2 select +x, +y and +z), a cylinder cap vertex is
16 * cap + k, and the two ends of a cylinder's or capsule's side edge, placed by the reference face
normal, are 32 and 33. A mesh side instead records its vertex ids (incident a and b, or reference c,
c + 1 and a face point) and the local normal of its reference or incident face.
"""

from typing import Tuple

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import collision_core
from mujoco.mjx.third_party.mujoco_warp._src import collision_gjk
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src.collision_core import Geom
from mujoco.mjx.third_party.mujoco_warp._src.collision_gjk import _get_face_verts
from mujoco.mjx.third_party.mujoco_warp._src.types import GeomType
from mujoco.mjx.third_party.mujoco_warp._src.types import OverflowType
from mujoco.mjx.third_party.mujoco_warp._src.warp_util import cache_kernel

wp.set_module_options({"enable_backward": False})

CLIP = wp.constant(1 << 20)  # feature[3] of a clipped contact

# provenance types
_VERTEX = wp.constant(0)  # incident vertex
_CORNER = wp.constant(1)  # reference vertex moved onto the incident face
_CROSSING = wp.constant(2)  # incident edge crossing a reference side plane

# incident feature types
_EDGE = wp.constant(0)  # an edge between two vertex codes
_FACE = wp.constant(1)  # a face
_SIDE = wp.constant(2)  # a cylinder's side edge

_SIDE_CODE = wp.constant(32)  # vertex code of a cylinder side edge's first end

MAXFACE = 16  # vertices of a clipped face
_MAXFACE = wp.constant(MAXFACE)
_MAXPOLY = 32
mat163 = wp.types.matrix(shape=(MAXFACE, 3), dtype=float)
mat323 = wp.types.matrix(shape=(_MAXPOLY, 3), dtype=float)
vec32i = wp.types.vector(length=_MAXPOLY, dtype=int)


def clip_pair(geomtype0: int, geomtype1: int) -> bool:
  """Returns True for geom pairs whose clipped contacts this module replays."""
  faces = (GeomType.BOX, GeomType.CYLINDER, GeomType.MESH)
  if (geomtype0, geomtype1) == (GeomType.CAPSULE, GeomType.MESH):
    return True  # a capsule's side edge on a mesh face; capsule-cylinder clips through its cap contract
  return geomtype0 in faces and geomtype1 in faces


@wp.func
def _corner(pos: wp.vec3, rot: wp.mat33, size: wp.vec3, code: int) -> wp.vec3:
  """Returns a box corner; code bits 0-2 select +x, +y and +z."""
  local = wp.vec3(
    wp.where((code & 1) != 0, size[0], -size[0]),
    wp.where((code & 2) != 0, size[1], -size[1]),
    wp.where((code & 4) != 0, size[2], -size[2]),
  )
  return rot @ local + pos


@wp.func
def _corner_code(pos: wp.vec3, rot: wp.mat33, point: wp.vec3) -> int:
  local = wp.transpose(rot) @ (point - pos)
  return wp.where(local[0] > 0.0, 1, 0) | wp.where(local[1] > 0.0, 2, 0) | wp.where(local[2] > 0.0, 4, 0)


@wp.func
def _face_normal(geomtype: int, rot: wp.mat33, face: int) -> wp.vec3:
  """Returns the outward normal of box face 0..5 (+x, -x, +y, -y, +z, -z) or cylinder cap 0..1."""
  if geomtype == GeomType.CYLINDER:
    return wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2]) * wp.where(face != 0, -1.0, 1.0)
  axis = face // 2
  sign = wp.where(face % 2 == 0, 1.0, -1.0)
  return sign * wp.vec3(rot[0, axis], rot[1, axis], rot[2, axis])


@wp.func
def _face_point(geomtype: int, pos: wp.vec3, rot: wp.mat33, size: wp.vec3, face: int) -> wp.vec3:
  """Returns a point on box face 0..5 or cylinder cap 0..1."""
  if geomtype == GeomType.CYLINDER:
    return pos + _face_normal(geomtype, rot, face) * size[1]
  return _corner(pos, rot, size, wp.where(face % 2 == 0, 7, 0))


@wp.func
def _vertex(geomtype: int, pos: wp.vec3, rot: wp.mat33, size: wp.vec3, code: int, normal: wp.vec3) -> wp.vec3:
  """Returns the point of a vertex code; normal is the reference face normal for side edges."""
  if geomtype == GeomType.CAPSULE:
    # collision_gjk._capsule_edge_normals: the axis line through the support point along -normal.
    axis = wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2])
    center = pos - size[0] * (normal - wp.dot(normal, axis) * axis)
    return center + wp.where(code == _SIDE_CODE, -size[1], size[1]) * axis
  if geomtype == GeomType.CYLINDER:
    if code >= _SIDE_CODE:
      # collision_gjk._cylinder_edge: the side line facing the reference face.
      axis = wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2])
      projection = normal - wp.dot(normal, axis) * axis
      center = pos - (size[0] / wp.norm_l2(projection)) * projection
      return center + wp.where(code == _SIDE_CODE, -size[1], size[1]) * axis
    return collision_gjk._cylinder_face_vertex(rot, pos, size, code >> 4, code & 15)
  return _corner(pos, rot, size, code & 7)


@wp.func
def _side_vertex(
  geomtype: int, pos: wp.vec3, rot: wp.mat33, size: wp.vec3, code: int, normal: wp.vec3, local: wp.mat33, slot: int
) -> wp.vec3:
  """Returns a vertex code's point, or a mesh's recorded vertex slot."""
  if geomtype == GeomType.MESH:
    return pos + rot @ local[slot]
  return _vertex(geomtype, pos, rot, size, code, normal)


@wp.func
def _side_normal(geomtype: int, rot: wp.mat33, face: int, local_normal: wp.vec3) -> wp.vec3:
  """Returns a face's outward normal, or a mesh's recorded face normal."""
  if geomtype == GeomType.MESH:
    return rot @ local_normal
  return _face_normal(geomtype, rot, face)


@wp.func
def clip_replay(
  # In:
  type0: int,
  type1: int,
  pos0: wp.vec3,
  rot0: wp.mat33,
  size0: wp.vec3,
  pos1: wp.vec3,
  rot1: wp.mat33,
  size1: wp.vec3,
  feature: wp.vec4i,
  local0: wp.mat33,
  normal0: wp.vec3,
  local1: wp.mat33,
  normal1: wp.vec3,
) -> Tuple[float, wp.vec3, wp.mat33]:
  """Rebuilds a clipped contact's distance, position and frame from its provenance.

  local and normal give a mesh side's recorded vertices and face normal in its frame.
  """
  code = feature[0]
  clip_side = code & 1
  clip_face = (code >> 1) & 7
  incident = (code >> 4) & 3
  incident_face = (code >> 6) & 7
  sign = wp.where(((code >> 9) & 1) != 0, 1.0, -1.0)
  kind = (code >> 10) & 3

  clip_type = int(type0)
  clip_pos = wp.vec3(pos0)
  clip_rot = wp.mat33(rot0)
  clip_size = wp.vec3(size0)
  clip_local = wp.mat33(local0)
  clip_normal = wp.vec3(normal0)
  inc_type = int(type1)
  inc_pos = wp.vec3(pos1)
  inc_rot = wp.mat33(rot1)
  inc_size = wp.vec3(size1)
  inc_local = wp.mat33(local1)
  inc_normal = wp.vec3(normal1)
  if clip_side == 1:
    clip_type = int(type1)
    clip_pos = wp.vec3(pos1)
    clip_rot = wp.mat33(rot1)
    clip_size = wp.vec3(size1)
    clip_local = wp.mat33(local1)
    clip_normal = wp.vec3(normal1)
    inc_type = int(type0)
    inc_pos = wp.vec3(pos0)
    inc_rot = wp.mat33(rot0)
    inc_size = wp.vec3(size0)
    inc_local = wp.mat33(local0)
    inc_normal = wp.vec3(normal0)

  n = _side_normal(clip_type, clip_rot, clip_face, clip_normal)
  direction = -n
  if incident == _FACE:
    direction = _side_normal(inc_type, inc_rot, incident_face, inc_normal)

  a = _side_vertex(inc_type, inc_pos, inc_rot, inc_size, feature[1] & 63, n, inc_local, 0)
  if kind == _VERTEX:
    point = a
  elif kind == _CROSSING:
    b = _side_vertex(inc_type, inc_pos, inc_rot, inc_size, (feature[1] >> 6) & 63, n, inc_local, 1)
    e0 = _side_vertex(clip_type, clip_pos, clip_rot, clip_size, feature[2] & 63, n, clip_local, 0)
    e1 = _side_vertex(clip_type, clip_pos, clip_rot, clip_size, (feature[2] >> 6) & 63, n, clip_local, 1)
    plane = wp.cross(e1 - e0, n)
    t = (wp.dot(plane, e0) - wp.dot(plane, a)) / wp.dot(plane, b - a)
    point = a + t * (b - a)
  else:
    corner = _side_vertex(clip_type, clip_pos, clip_rot, clip_size, feature[2] & 63, n, clip_local, 0)
    incident_normal = _side_normal(inc_type, inc_rot, incident_face, inc_normal)
    point = corner + (wp.dot(a - corner, incident_normal) / wp.dot(n, incident_normal)) * n

  # Witnesses on the reference face and along the witness direction, as in _polygon_clip; the
  # geoms' equal half margins cancel in the midpoint and the reported distance.
  face_point = wp.vec3()
  if clip_type == GeomType.MESH:
    face_point = clip_pos + clip_rot @ clip_local[2]
  else:
    face_point = _face_point(clip_type, clip_pos, clip_rot, clip_size, clip_face)
  witness = point - wp.dot(point - face_point, n) * n
  dist = wp.dot(witness - point, direction)
  return dist, witness - 0.5 * dist * direction, math.make_frame(sign * direction)


# A clipped vertex lies on up to two incident edges (edge k joins vertices k and k + 1) and up to
# two reference side planes (plane e joins vertices e and e + 1); its tag packs them, offset by one.


@wp.func
def _tag(edge0: int, edge1: int, plane0: int, plane1: int) -> int:
  return (edge0 + 1) | ((edge1 + 1) << 6) | ((plane0 + 1) << 12) | ((plane1 + 1) << 18)


@wp.func
def _tag_field(tag: int, field: int) -> int:
  return ((tag >> (6 * field)) & 63) - 1


@wp.func
def _shared_line(p: int, q: int) -> Tuple[int, int]:
  """Returns (incident edge, -1) or (-1, side plane) that both clipped vertices lie on."""
  for i in range(2):
    edge = _tag_field(p, i)
    if edge >= 0 and (edge == _tag_field(q, 0) or edge == _tag_field(q, 1)):
      return edge, -1
  for i in range(2):
    plane = _tag_field(p, 2 + i)
    if plane >= 0 and (plane == _tag_field(q, 2) or plane == _tag_field(q, 3)):
      return -1, plane
  return -1, -1


@wp.func
def _quad_area(poly: mat323, a: int, b: int, c: int, d: int) -> float:
  return collision_gjk._area4(poly[a], poly[b], poly[c], poly[d])


@wp.func
def _polygon_quad(poly: mat323, npoly: int) -> wp.vec4i:
  """Mirrors collision_gjk._polygon_quad on a local polygon."""
  b = int(1)
  c = int(2)
  d = int(3)
  res = wp.vec4i(0, b, c, d)
  m = _quad_area(poly, 0, b, c, d)
  for a in range(npoly):
    while True:
      m_next = _quad_area(poly, a, b, c, (d + 1) % npoly)
      if m_next <= m:
        break
      m = m_next
      d = (d + 1) % npoly
      res = wp.vec4i(a, b, c, d)
      while True:
        m_next = _quad_area(poly, a, b, (c + 1) % npoly, d)
        if m_next <= m:
          break
        m = m_next
        c = (c + 1) % npoly
        res = wp.vec4i(a, b, c, d)
      while True:
        m_next = _quad_area(poly, a, (b + 1) % npoly, c, d)
        if m_next <= m:
          break
        m = m_next
        b = (b + 1) % npoly
        res = wp.vec4i(a, b, c, d)
    if b == a:
      b = (b + 1) % npoly
      if c == b:
        c = (c + 1) % npoly
        if d == c:
          d = (d + 1) % npoly
  return res


@wp.func
def _clip_provenance(
  # In:
  clip: mat163,
  nclip: int,
  incident: mat163,
  nincident: int,
  n: wp.vec3,
  direction: wp.vec3,
  margin: float,
  target: wp.vec3,
) -> Tuple[int, wp.vec4i]:
  """Mirrors collision_gjk._polygon_clip and returns the provenance of the output nearest target.

  Returns (found, (kind, a, b, c)): a and b index incident vertices, c and c + 1 the reference
  face's vertices; target is the stored contact position relative to the clipping origin.
  """
  none = wp.vec4i(-1, -1, -1, -1)
  if nclip < 3:
    return 0, none

  poly, out = mat323(), mat323()
  poly_tag, out_tag = vec32i(), vec32i()
  npoly = nincident
  for i in range(nincident):
    poly[i] = incident[i]
    poly_tag[i] = wp.where(nincident == 2, _tag(0, 0, -1, -1), _tag((i + nincident - 1) % nincident, i, -1, -1))

  for e in range(nclip):
    plane_d, plane_n = collision_gjk._plane_normal(clip[e], clip[(e + 1) % nclip], n)
    nout = int(0)
    for i in range(npoly):
      j = (i + 1) % npoly
      p = poly[i]
      q = poly[j]
      inside1 = collision_gjk._halfspace(clip[e], plane_n, p)
      inside2 = collision_gjk._halfspace(clip[e], plane_n, q)
      if not inside1 and not inside2:
        continue
      if inside1 and inside2:
        if nout < _MAXPOLY:
          out[nout] = q
          out_tag[nout] = poly_tag[j]
        nout += 1
        continue
      t = collision_gjk._plane_intersect(plane_n, plane_d, p, q)
      if t > -collision_gjk.INTERSECT_TOL and t < 1.0 + collision_gjk.INTERSECT_TOL:
        t = wp.clamp(t, 0.0, 1.0)
        edge, plane = _shared_line(poly_tag[i], poly_tag[j])
        if nout < _MAXPOLY:
          out[nout] = p + t * (q - p)
          out_tag[nout] = wp.where(edge >= 0, _tag(edge, -1, e, -1), _tag(-1, -1, plane, e))
        nout += 1
      if inside2:
        if nout < _MAXPOLY:
          out[nout] = q
          out_tag[nout] = poly_tag[j]
        nout += 1
    if nout > _MAXPOLY:
      return 0, none
    for k in range(nout):
      poly[k] = out[k]
      poly_tag[k] = out_tag[k]
    npoly = nout

  # prune vertices farther from the reference face than the margin
  m = npoly
  npoly = int(0)
  for i in range(m):
    if wp.dot(poly[i] - clip[0], n) <= margin:
      poly[npoly] = poly[i]
      poly_tag[npoly] = poly_tag[i]
      npoly += 1
  if npoly < 1:
    return 0, none

  selected = wp.vec4i(0, 1, 2, 3)
  nselected = wp.min(npoly, 4)
  if nincident == 2 and npoly > 2:
    best1, best2, max_d = int(0), int(1), float(0.0)
    for i in range(npoly):
      for j in range(i + 1, npoly):
        diff = poly[j] - poly[i]
        d2 = wp.dot(diff, diff)
        if d2 > max_d:
          max_d = d2
          best1 = i
          best2 = j
    selected = wp.vec4i(best1, best2, 0, 0)
    nselected = 2
  elif npoly > 4:
    selected = _polygon_quad(poly, npoly)

  # the output whose witness midpoint is the stored contact
  best, best_d2 = int(-1), float(collision_gjk.FLOAT_MAX)
  for k in range(nselected):
    w1, w2, _d = collision_gjk._witness_on_face(poly[selected[k]], clip[0], n, direction)
    diff = 0.5 * (w1 + w2) - target
    if wp.dot(diff, diff) < best_d2:
      best_d2 = wp.dot(diff, diff)
      best = selected[k]
  scale = wp.max(wp.length(target), 1.0)
  if best < 0 or best_d2 > 1.0e-8 * scale * scale:
    return 0, none

  tag = poly_tag[best]
  edge0, edge1 = _tag_field(tag, 0), _tag_field(tag, 1)
  plane0, plane1 = _tag_field(tag, 2), _tag_field(tag, 3)
  if plane0 < 0 and edge0 < 0 and edge1 < 0:
    # A crossing between two clipped vertices that share no line (a near-parallel crossing the
    # forward skipped within INTERSECT_TOL): no provenance to replay.
    return 0, none
  if plane0 < 0:
    vertex = wp.where(nincident == 2 or edge0 == (edge1 + nincident - 1) % nincident, edge1, edge0)
    if nincident == 2:
      # An edge's endpoints are both on edge 0; recover which one by position.
      d0 = wp.length_sq(poly[best] - incident[0])
      d1 = wp.length_sq(poly[best] - incident[1])
      vertex = wp.where(d0 <= d1, 0, 1)
    return 1, wp.vec4i(_VERTEX, vertex, -1, -1)
  if edge0 >= 0:
    return 1, wp.vec4i(_CROSSING, edge0, (edge0 + 1) % nincident, plane0)
  # The vertex shared by side planes plane0 and plane1.
  corner = wp.where((plane0 + 1) % nclip == plane1, plane1, plane0)
  if (plane0 + 1) % nclip != plane1 and (plane1 + 1) % nclip != plane0:
    return 0, none
  return 1, wp.vec4i(_CORNER, -1, -1, corner)


@wp.func
def _vertex_code(geomtype: int, pos: wp.vec3, rot: wp.mat33, point: wp.vec3, index: int, nface: int, face: int) -> int:
  """Returns the vertex code of vertex index of a face or edge with nface vertices."""
  if geomtype == GeomType.CAPSULE:
    return _SIDE_CODE + index
  if geomtype == GeomType.CYLINDER:
    if nface == 2:
      return _SIDE_CODE + index
    return 16 * wp.where(face != 0, 1, 0) + index
  return _corner_code(pos, rot, point)


@wp.func
def _mesh_clip_geom(
  # Model:
  geom_dataid: wp.array2d[int],
  mesh_vertadr: wp.array[int],
  mesh_vertnum: wp.array[int],
  mesh_graphadr: wp.array[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_graph: wp.array[int],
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
  # In:
  geom: Geom,
  worldid: int,
  geomid: int,
) -> Geom:
  """Adds the forward's mesh support and polygon fields to a translated geom."""
  dataid = geom_dataid[worldid % geom_dataid.shape[0], geomid]
  result = geom
  result.vertadr = -1
  result.vertnum = -1
  result.graphadr = -1
  if dataid >= 0:
    result.vertadr = mesh_vertadr[dataid]
    result.vertnum = mesh_vertnum[dataid]
    result.graphadr = mesh_graphadr[dataid]
  result.vert = mesh_vert
  result.graph = mesh_graph
  result.graphvert = mesh_graphvert
  return collision_core.set_mesh_poly(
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
    result,
    geomid,
    worldid,
  )


@wp.func
def _mesh_vertex_id(geom: Geom, point: wp.vec3) -> int:
  """Returns the mesh vertex nearest a world point; clipped faces' vertices are mesh vertices."""
  local = wp.transpose(geom.rot) @ (point - geom.pos)
  best = int(-1)
  best_d2 = float(collision_gjk.FLOAT_MAX)
  for i in range(wp.max(geom.vertnum, 0)):
    d2 = wp.length_sq(geom.vert[geom.vertadr + i] - local)
    if d2 < best_d2:
      best_d2 = d2
      best = i
  return best


@cache_kernel
def clip_witness(geomtype0: int, geomtype1: int):
  """Marks contacts of one geom pair produced by multicontact clipping with their provenance."""
  # Discrete box-box pairs test one box's edges only, as in multicontact_from_features.
  ntest = 1 if geomtype0 == GeomType.BOX and geomtype1 == GeomType.BOX else 2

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
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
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
    n1_in: wp.array2d[wp.vec3],
    n2_in: wp.array2d[wp.vec3],
    idx1_in: wp.array2d[int],
    idx2_in: wp.array2d[int],
    edge_in: wp.array2d[wp.vec3],
    endvert_in: wp.array2d[wp.vec3],
    face1_in: wp.array2d[wp.vec3],
    face2_in: wp.array2d[wp.vec3],
    # Data out:
    overflow_out: wp.array[int],
    # Out:
    feature_out: wp.array[wp.vec4i],
    mesh_feature0_out: wp.array[wp.vec3i],
    mesh_feature1_out: wp.array[wp.vec3i],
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
    worldid = contact_worldid_in[cid]
    gw = worldid % geom_size.shape[0]
    margin = contact_includemargin_in[cid]

    # Match the forward CCD kernel's geoms and translated origin.
    origin = geom_xpos_in[worldid, g0]
    geom1, geom2 = Geom(), Geom()
    geom1.pos = wp.vec3()
    geom1.rot = math.quat_to_mat(geom_xquat_in[worldid, g0])
    geom1.size = geom_size[gw, g0]
    geom1.margin = margin
    geom1.index = -1
    geom2.pos = geom_xpos_in[worldid, g1] - origin
    geom2.rot = math.quat_to_mat(geom_xquat_in[worldid, g1])
    geom2.size = geom_size[gw, g1]
    geom2.margin = margin
    geom2.index = -1
    if wp.static(geomtype0 == GeomType.MESH):
      geom1 = _mesh_clip_geom(
        geom_dataid,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_vert,
        mesh_graph,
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
        geom1,
        worldid,
        g0,
      )
    if wp.static(geomtype1 == GeomType.MESH):
      geom2 = _mesh_clip_geom(
        geom_dataid,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_vert,
        mesh_graph,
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
        geom2,
        worldid,
        g1,
      )
    tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
    needs_epa, dist, _count, x1, x2, result, geom1, geom2 = collision_gjk.gjk_phase(
      tolerance,
      collision_gjk.FLOAT_MAX,
      gjk_iterations,
      geom1,
      geom2,
      wp.static(geomtype0),
      wp.static(geomtype1),
      geom1.pos,
      geom2.pos,
    )
    if not needs_epa and not (dist < 0.0 and result.dim > 0):
      return  # a single GJK witness, replayed by the generic convex contract
    row = wp.atomic_add(probe_count_in, 0, 1)  # kernel_analyzer: ignore[atomic]
    if row >= epa_vert_in.shape[0]:
      wp.atomic_or(overflow_out, worldid, OverflowType.CCD)
      return
    idx = int(-1)
    if needs_epa:
      dist, _count, x1, x2, idx, _witness_idx = collision_gjk.epa_phase(
        tolerance,
        epa_iterations,
        result,
        geom1,
        geom2,
        wp.static(geomtype0),
        wp.static(geomtype1),
        epa_vert_in[row],
        epa_vert_index_in[row],
        epa_face_in[row],
        epa_pr_in[row],
        epa_norm2_in[row],
        epa_horizon_in[row],
        False,
        worldid,
        overflow_out,
      )
    else:
      idx = collision_gjk._gjk_simplex_to_epa(result, epa_vert_in[row], epa_vert_index_in[row], epa_face_in[row])
    if idx < 0:
      return

    # Face selection of collision_gjk.multicontact_from_features.
    face = _get_face_verts(epa_face_in[row, idx])
    nface1, feature1 = collision_gjk._feature_dim(face, epa_vert_index_in[row], 0)
    nface2, feature2 = collision_gjk._feature_dim(face, epa_vert_index_in[row], 1)
    if nface1 < 1 or nface2 < 1:
      return
    n1, n2, idx1, idx2 = n1_in[cid], n2_in[cid], idx1_in[cid], idx2_in[cid]
    edge, endvert = edge_in[cid], endvert_in[cid]
    direction = x2 - x1
    nnorms1 = collision_gjk._geom_face_normals(geom1, wp.static(geomtype0), nface1, feature1, -direction, n1, idx1)
    nnorms2 = collision_gjk._geom_face_normals(geom2, wp.static(geomtype1), nface2, feature2, direction, n2, idx2)
    edge_geom1 = int(0)
    edge_geom2 = int(0)
    v1 = wp.vec3()
    v2 = wp.vec3()
    nres, res = collision_gjk._aligned_faces(n1, nnorms1, n2, nnorms2, direction, collision_gjk.FACE_TOL)
    if not nres:
      geom2_first = (nface2 < nface1 or nnorms2 == 0) and nface2 < 3 and nnorms1 > 0
      edge_dir_tol = collision_gjk.EDGE_TOL * wp.norm_l2(direction)
      for k in range(wp.static(ntest)):
        dir_tol = wp.where(k == 0, collision_gjk.MINVAL, edge_dir_tol)
        test_geom1 = (k == 0) != geom2_first
        if test_geom1:
          if nface1 < 3 and nnorms2 > 0:
            nedge, v1 = collision_gjk._geom_edge_normals(geom1, wp.static(geomtype0), nface1, feature1, x1, edge, endvert)
            nres, res = collision_gjk._aligned_face_edge(edge, nedge, n2, nnorms2, direction, dir_tol)
            if nres:
              edge_geom1 = 1
              break
        elif nface2 < 3 and nnorms1 > 0:
          nedge, v2 = collision_gjk._geom_edge_normals(geom2, wp.static(geomtype1), nface2, feature2, x2, edge, endvert)
          nres, res = collision_gjk._aligned_face_edge(edge, nedge, n1, nnorms1, -direction, dir_tol)
          if nres:
            edge_geom2 = 1
            break
      if not nres:
        return
    i, j = res[0], res[1]

    # Each geom's face or edge, as multicontact_from_features recovers them.
    face1, face2 = face1_in[cid], face2_in[cid]
    face_index1 = int(idx1[wp.where(edge_geom2 != 0, j, i)])
    face_index2 = int(idx2[j])
    if edge_geom1:
      if wp.static(geomtype0 == GeomType.CYLINDER):
        nface1 = collision_gjk._cylinder_edge(geom1.rot, geom1.pos, geom1.size, n2[j], face1)
        if nface1 == 0:
          return
      else:
        nface1 = collision_gjk._set_edge(v1, endvert, i, face1)
    else:
      nface1 = collision_gjk._geom_face(geom1, wp.static(geomtype0), face_index1, face1)
    if edge_geom2:
      if wp.static(geomtype1 == GeomType.CYLINDER):
        nface2 = collision_gjk._cylinder_edge(geom2.rot, geom2.pos, geom2.size, n1[j], face2)
        if nface2 == 0:
          return
      else:
        nface2 = collision_gjk._set_edge(v2, endvert, i, face2)
    else:
      nface2 = collision_gjk._geom_face(geom2, wp.static(geomtype1), face_index2, face2)

    # The reference (clipping) face, the incident face or edge, and their geoms.
    if nface1 > _MAXFACE or nface2 > _MAXFACE:
      wp.atomic_or(overflow_out, worldid, OverflowType.CCD)
      return
    clip, incident = mat163(), mat163()
    clip_side = int(0)
    clip_face = int(face_index1)
    incident_face = int(0)
    incident_kind = int(_EDGE)
    nclip = int(nface1)
    nincident = int(nface2)
    n = wp.vec3()
    wit_dir = wp.vec3()
    if edge_geom1:
      clip_side = 1
      clip_face = face_index2
      incident_face = face_index1
      nclip = nface2
      nincident = nface1
      incident_kind = wp.where(wp.static(geomtype0 == GeomType.CYLINDER), _SIDE, _EDGE)
      for k in range(nface2):
        clip[k] = face2[k]
      for k in range(nface1):
        incident[k] = face1[k]
      n = wp.vec3(n2[j])
      wit_dir = -n
    else:
      incident_face = face_index2
      for k in range(nface1):
        clip[k] = face1[k]
      for k in range(nface2):
        incident[k] = face2[k]
      if edge_geom2:
        incident_kind = wp.where(wp.static(geomtype1 == GeomType.CYLINDER), _SIDE, _EDGE)
        n = wp.vec3(n1[j])
        wit_dir = -n
      else:
        incident_kind = _FACE
        n = wp.vec3(n1[i])
        wit_dir = wp.vec3(n2[j])

    # The forward prunes with the sum of the geoms' half margins, leaving out a capsule's, which its
    # edge already carries (multicontact_from_features).
    prune = margin
    if wp.static(geomtype0 == GeomType.CAPSULE or geomtype1 == GeomType.CAPSULE):
      prune = 0.5 * margin
    found, provenance = _clip_provenance(clip, nclip, incident, nincident, n, wit_dir, prune, contact_pos_in[cid] - origin)
    if not found:
      return

    clip_type, inc_type = wp.static(geomtype0), wp.static(geomtype1)
    clip_pos, clip_rot = wp.vec3(geom1.pos), wp.mat33(geom1.rot)
    inc_pos, inc_rot = wp.vec3(geom2.pos), wp.mat33(geom2.rot)
    if clip_side == 1:
      clip_type, inc_type = wp.static(geomtype1), wp.static(geomtype0)
      clip_pos, clip_rot = wp.vec3(geom2.pos), wp.mat33(geom2.rot)
      inc_pos, inc_rot = wp.vec3(geom1.pos), wp.mat33(geom1.rot)
    kind = provenance[0]
    if wp.static(geomtype0 == GeomType.MESH or geomtype1 == GeomType.MESH):
      # Mesh sides record vertex ids and their face's local normal; slots follow clip_replay.
      inc_geom, clip_geom = geom2, geom1
      if clip_side == 1:
        inc_geom, clip_geom = geom1, geom2
      inc_ids, clip_ids = wp.vec3i(), wp.vec3i()
      if kind == _VERTEX or kind == _CROSSING:
        inc_ids[0] = _mesh_vertex_id(inc_geom, incident[provenance[1]])
      else:
        inc_ids[0] = _mesh_vertex_id(inc_geom, incident[0])
      if kind == _CROSSING:
        inc_ids[1] = _mesh_vertex_id(inc_geom, incident[provenance[2]])
        clip_ids[0] = _mesh_vertex_id(clip_geom, clip[provenance[3]])
        clip_ids[1] = _mesh_vertex_id(clip_geom, clip[(provenance[3] + 1) % nclip])
      elif kind == _CORNER:
        clip_ids[0] = _mesh_vertex_id(clip_geom, clip[provenance[3]])
      clip_ids[2] = _mesh_vertex_id(clip_geom, clip[0])
      inc_normal = wp.vec3()
      clip_normal = wp.vec3()
      if incident_kind == _FACE and inc_geom.mesh_polyadr >= 0:
        inc_normal = mesh_polynormal[inc_geom.mesh_polyadr + incident_face]
      if clip_geom.mesh_polyadr >= 0:
        clip_normal = mesh_polynormal[clip_geom.mesh_polyadr + clip_face]
      inc_is_mesh = (clip_side == 0 and wp.static(geomtype1 == GeomType.MESH)) or (
        clip_side == 1 and wp.static(geomtype0 == GeomType.MESH)
      )
      clip_is_mesh = (clip_side == 0 and wp.static(geomtype0 == GeomType.MESH)) or (
        clip_side == 1 and wp.static(geomtype1 == GeomType.MESH)
      )
      if clip_side == 0:
        if clip_is_mesh:
          mesh_feature0_out[cid] = clip_ids
          mesh_normal0_out[cid] = clip_normal
        if inc_is_mesh:
          mesh_feature1_out[cid] = inc_ids
          mesh_normal1_out[cid] = inc_normal
      else:
        if clip_is_mesh:
          mesh_feature1_out[cid] = clip_ids
          mesh_normal1_out[cid] = clip_normal
        if inc_is_mesh:
          mesh_feature0_out[cid] = inc_ids
          mesh_normal0_out[cid] = inc_normal
    codes_inc, codes_clip = int(0), int(0)
    if kind == _VERTEX:
      codes_inc = _vertex_code(inc_type, inc_pos, inc_rot, incident[provenance[1]], provenance[1], nincident, incident_face)
    elif kind == _CROSSING:
      codes_inc = _vertex_code(inc_type, inc_pos, inc_rot, incident[provenance[1]], provenance[1], nincident, incident_face) | (
        _vertex_code(inc_type, inc_pos, inc_rot, incident[provenance[2]], provenance[2], nincident, incident_face) << 6
      )
      corner = (provenance[3] + 1) % nclip
      codes_clip = _vertex_code(clip_type, clip_pos, clip_rot, clip[provenance[3]], provenance[3], nclip, clip_face) | (
        _vertex_code(clip_type, clip_pos, clip_rot, clip[corner], corner, nclip, clip_face) << 6
      )
    else:
      if incident_kind != _FACE:
        return  # an edge has no incident face plane
      codes_inc = _vertex_code(inc_type, inc_pos, inc_rot, incident[0], 0, nincident, incident_face)
      codes_clip = _vertex_code(clip_type, clip_pos, clip_rot, clip[provenance[3]], provenance[3], nclip, clip_face)
    sign = wp.where(wp.dot(contact_frame_in[cid][0], wit_dir) >= 0.0, 1, 0)
    # Cylinder caps are indexed 0 (+z) and 1 (-z) in the replay; mesh faces are recorded normals.
    if clip_type == GeomType.CYLINDER or clip_type == GeomType.MESH:
      clip_face = wp.where(clip_face != 0 and clip_type == GeomType.CYLINDER, 1, 0)
    if inc_type == GeomType.CYLINDER or inc_type == GeomType.MESH:
      incident_face = wp.where(incident_face != 0 and inc_type == GeomType.CYLINDER, 1, 0)
    code = clip_side | (clip_face << 1) | (incident_kind << 4) | (incident_face << 6) | (sign << 9) | (kind << 10)
    feature_out[cid] = wp.vec4i(code, codes_inc, codes_clip, CLIP)

  return kernel
