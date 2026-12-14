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

"""Reverse of tactile sensors.

A tactile sensor reports, at each vertex (taxel) of a mesh on a sensor geom, the deepest
penetration of the taxel into the signed distance fields of the geoms its weld body touches and,
with a frame per taxel, the summed tangential speeds of the taxel relative to them. The backward
rebuilds the touched geoms from the contacts, picks the deepest geom and the clamped channels
of each taxel once, and then differentiates each (taxel, geom) pair through the geoms' poses
(rebuilt from their bodies' inertial frames), the bodies' velocities and their subtree COMs.
Touched geoms are primitives, octree volumes (meshes and SDF geoms) or SDF plugins, whose
registered collision_sdf.user_sdf wp.grad differentiates.
"""

import dataclasses

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import collision_sdf
from mujoco.mjx.third_party.mujoco_warp._src import collision_sdf_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import model_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import sensor
from mujoco.mjx.third_party.mujoco_warp._src.collision_sdf import VolumeData
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MAXCONPAIR
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import GeomType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import vec8
from mujoco.mjx.third_party.mujoco_warp._src.types import vec8i
from mujoco.mjx.third_party.mujoco_warp._src.types import vec_pluginattr


@wp.func
def _box_sdf(point: wp.vec3, size: wp.vec3) -> float:
  """collision_sdf.box, its radial field built at once: Warp doubles in-place updates' adjoints."""
  a = wp.abs(point) - size
  if a[0] >= 0 or a[1] >= 0 or a[2] >= 0:
    return wp.norm_l2(wp.max(a, wp.vec3(0.0))) + wp.min(wp.max(a), 0.0)
  field = wp.normalize(wp.cw_div(-size, a))
  b = wp.vec3(field[0] * wp.sign(point[0]), field[1] * wp.sign(point[1]), field[2] * wp.sign(point[2]))
  return -wp.min(-wp.cw_div(a, wp.abs(b))) * wp.norm_l2(b)


@wp.func
def _primitive_sdf(shape: int, point: wp.vec3, size: wp.vec3) -> float:
  """collision_sdf.sdf of a primitive geom, in its frame."""
  if shape == GeomType.PLANE:
    return point[2]
  if shape == GeomType.SPHERE:
    return collision_sdf.sphere(point, size)
  if shape == GeomType.CAPSULE:
    return collision_sdf.capsule(point, size)
  if shape == GeomType.CYLINDER:
    return collision_sdf.cylinder(point, size)
  if shape == GeomType.BOX:
    return _box_sdf(point, size)
  return collision_sdf.ellipsoid(point, size)


@wp.func
def _frame(inertial_pos: wp.vec3, inertial_quat: wp.quat, local_pos: wp.vec3, local_quat: wp.quat) -> tuple[wp.vec3, wp.quat]:
  """A body-fixed frame's world pose from the body's inertial frame."""
  return inertial_pos + math.rot_vec_quat(local_pos, inertial_quat), math.mul_quat(inertial_quat, local_quat)


@wp.func
def _local_frame(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  geom_bodyid: wp.array[int],
  geom_pos: wp.array2d[wp.vec3],
  geom_quat: wp.array2d[wp.quat],
  # In:
  worldid: int,
  geomid: int,
) -> tuple[int, wp.vec3, wp.quat]:
  """A geom's body and its frame in the body's inertial frame."""
  body = geom_bodyid[geomid]
  inverse = math.quat_inv(body_iquat[worldid % body_iquat.shape[0], body])
  ipos = body_ipos[worldid % body_ipos.shape[0], body]
  local_pos = math.rot_vec_quat(geom_pos[worldid % geom_pos.shape[0], geomid] - ipos, inverse)
  return body, local_pos, math.mul_quat(inverse, geom_quat[worldid % geom_quat.shape[0], geomid])


@wp.func
def _pair_contract(
  # In:
  sensor_xipos: wp.vec3,
  sensor_xiquat: wp.quat,
  sensor_pos: wp.vec3,
  sensor_quat: wp.quat,
  other_xipos: wp.vec3,
  other_xiquat: wp.quat,
  other_pos: wp.vec3,
  other_quat: wp.quat,
  sensor_cvel: wp.spatial_vector,
  sensor_com: wp.vec3,
  other_cvel: wp.spatial_vector,
  other_com: wp.vec3,
  taxel: wp.vec3,
  other_type: int,
  other_size: wp.vec3,
  volume: VolumeData,
  attr: vec_pluginattr,
  sdf_type: int,
  plugin_pos: wp.vec3,
  plugin_quat: wp.quat,
  normal1: wp.vec3,
  normal2: wp.vec3,
  frame: bool,
  depth_bar: float,
  tangent1_bar: float,
  tangent2_bar: float,
):
  """Contracts a taxel's depth into a geom and its tangential speeds against it with cotangents."""
  geom_pos, geom_quat = _frame(sensor_xipos, sensor_xiquat, sensor_pos, sensor_quat)
  rotation = math.quat_to_mat(geom_quat)
  point = rotation @ taxel + geom_pos
  other_center, other_rotation = _frame(other_xipos, other_xiquat, other_pos, other_quat)
  local = wp.transpose(math.quat_to_mat(other_rotation)) @ (point - other_center)
  distance = float(0.0)
  if sdf_type >= 0:
    # SDF plugins are in their mesh's original frame, as sensor._sensor_tactile.
    distance = collision_sdf.user_sdf(math.rot_vec_quat(local, plugin_quat) + plugin_pos, attr, sdf_type)
  elif volume.valid:
    distance = collision_sdf_adjoint._volume_value(volume, local)
  else:
    distance = _primitive_sdf(other_type, local, other_size)
  value = float(0.0)
  if distance < 0.0:
    value = -depth_bar * distance
    if frame:
      # sensor._transform_spatial of both bodies' motions at the taxel.
      sensor_vel = wp.spatial_bottom(sensor_cvel) - wp.cross(point - sensor_com, wp.spatial_top(sensor_cvel))
      other_vel = wp.spatial_bottom(other_cvel) - wp.cross(point - other_com, wp.spatial_top(other_cvel))
      relative = wp.transpose(rotation) @ (sensor_vel - other_vel)
      value += tangent1_bar * wp.abs(wp.dot(relative, normal1)) + tangent2_bar * wp.abs(wp.dot(relative, normal2))
  return value


@wp.func
def _frame_contract(ipos: wp.vec3, iquat: wp.quat, pos: wp.vec3, quat: wp.quat, pos_bar: wp.vec3, quat_bar: wp.quat):
  return model_adjoint.local_frame_contract(ipos, iquat, pos, quat, pos_bar, quat_bar)


@wp.func
def _frame_param_vjp(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  # In:
  worldid: int,
  body: int,
  pos: wp.vec3,
  quat: wp.quat,
  pos_bar: wp.vec3,
  quat_bar: wp.quat,
  # Out:
  body_ipos_grad_out: wp.array2d[wp.vec3],
  body_iquat_grad_out: wp.array2d[wp.quat],
):
  """Adds a body-fixed frame's cotangents, in the body's inertial frame, to ipos and iquat."""
  if body <= 0:
    return
  grads = wp.grad(_frame_contract)(
    body_ipos[worldid % body_ipos.shape[0], body], body_iquat[worldid % body_iquat.shape[0], body], pos, quat, pos_bar, quat_bar
  )
  if body_ipos_grad_out:
    wp.atomic_add(body_ipos_grad_out, worldid % body_ipos_grad_out.shape[0], body, grads[0])  # kernel_analyzer: ignore[atomic]
  if body_iquat_grad_out:
    wp.atomic_add(
      body_iquat_grad_out, worldid % body_iquat_grad_out.shape[0], body, grads[1]
    )  # kernel_analyzer: ignore[atomic]


# A function this kernel calls directly would lose its adjoint in _tactile_vjp's module.
@wp.kernel(enable_backward=False, module="unique")
def _tactile_select(
  # Model:
  body_weldid: wp.array[int],
  oct_child: wp.array[vec8i],
  oct_aabb: wp.array2d[wp.vec3],
  oct_coeff: wp.array[vec8],
  geom_type: wp.array[int],
  geom_bodyid: wp.array[int],
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  mesh_vertadr: wp.array[int],
  mesh_vertnum: wp.array[int],
  mesh_octadr: wp.array[int],
  mesh_normalnum: wp.array[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_pos: wp.array[wp.vec3],
  mesh_quat: wp.array[wp.quat],
  sensor_objid: wp.array[int],
  sensor_refid: wp.array[int],
  sensor_dim: wp.array[int],
  sensor_adr: wp.array[int],
  sensor_cutoff: wp.array[float],
  plugin: wp.array[int],
  plugin_attr: wp.array[vec_pluginattr],
  geom_plugin_index: wp.array[int],
  weld_tactile_id: wp.array[int],
  taxel_vertadr: wp.array[int],
  taxel_sensorid: wp.array[int],
  # Data in:
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  # In:
  weld_geom_count: wp.array2d[int],
  weld_geom_list: wp.array3d[int],
  sensordata_bar: wp.array2d[float],
  # Out:
  deepest_out: wp.array2d[int],
  bar_out: wp.array2d[wp.vec3],
):
  """Picks each taxel's deepest geom, and its channels' cotangents unless their cutoff clamps."""
  worldid, taxelid = wp.tid()
  deepest_out[worldid, taxelid] = -1
  bar_out[worldid, taxelid] = wp.vec3(0.0)
  sensorid = taxel_sensorid[taxelid]
  meshid, geomid = sensor_objid[sensorid], sensor_refid[sensorid]
  tactile = weld_tactile_id[body_weldid[geom_bodyid[geomid]]]
  if tactile < 0:
    return
  ncon = mesh_vertnum[meshid]
  nchannel = sensor_dim[sensorid] // ncon
  vertid = taxel_vertadr[taxelid] - mesh_vertadr[meshid]
  frame = mesh_normalnum[meshid] == 3 * ncon and nchannel >= 3
  rotation = math.quat_to_mat(geom_xquat_in[worldid, geomid])
  point = rotation @ mesh_vert[taxel_vertadr[taxelid]] + geom_xpos_in[worldid, geomid]
  depth, deepest = float(0.0), int(-1)
  touching = int(0)
  for slot in range(wp.min(weld_geom_count[worldid, tactile], MJ_MAXCONPAIR)):
    other = weld_geom_list[worldid, tactile, slot]
    if other < 0 or other == geomid:
      continue
    # As sensor._sensor_tactile: meshes without an octree are skipped.
    shape = geom_type[other]
    dataid = geom_dataid[worldid % geom_dataid.shape[0], other]
    if shape == GeomType.MESH and mesh_octadr[dataid] == -1:
      continue
    local = wp.transpose(math.quat_to_mat(geom_xquat_in[worldid, other])) @ (point - geom_xpos_in[worldid, other])
    attr, sdf_type, volume, mesh = collision_sdf.get_sdf_params(
      oct_child,
      oct_aabb,
      oct_coeff,
      mesh_octadr,
      plugin,
      plugin_attr,
      shape,
      geom_size[worldid % geom_size.shape[0], other],
      geom_plugin_index[other],
      dataid,
    )
    if shape == GeomType.SDF and geom_plugin_index[other] != -1 and dataid >= 0:
      # SDF plugins are in their mesh's original frame, as sensor._sensor_tactile.
      local = math.rot_vec_quat(local, mesh_quat[dataid]) + mesh_pos[dataid]
    distance = collision_sdf.sdf(shape, local, attr, sdf_type, volume, mesh)
    if distance < 0.0:
      touching += 1
      if -distance > depth:
        depth = -distance
        deepest = slot
  if touching == 0:
    return
  # A clamped channel has no gradient; the tangential sums are clamped as a whole.
  adr = sensor_adr[sensorid] + vertid
  cutoff = sensor_cutoff[sensorid]
  bar = wp.vec3(sensordata_bar[worldid, adr], 0.0, 0.0)
  if frame:
    bar = wp.vec3(bar[0], sensordata_bar[worldid, adr + ncon], sensordata_bar[worldid, adr + 2 * ncon])
  if cutoff > 0.0 and depth > cutoff:
    bar = wp.vec3(0.0, bar[1], bar[2])
  deepest_out[worldid, taxelid] = deepest
  bar_out[worldid, taxelid] = bar


@wp.kernel(enable_backward=False)
def _tactile_vjp(
  # Model:
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  oct_child: wp.array[vec8i],
  oct_aabb: wp.array2d[wp.vec3],
  oct_coeff: wp.array[vec8],
  geom_type: wp.array[int],
  geom_bodyid: wp.array[int],
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  geom_pos: wp.array2d[wp.vec3],
  geom_quat: wp.array2d[wp.quat],
  mesh_vertadr: wp.array[int],
  mesh_vertnum: wp.array[int],
  mesh_octadr: wp.array[int],
  mesh_normaladr: wp.array[int],
  mesh_normalnum: wp.array[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_normal: wp.array[wp.vec3],
  mesh_pos: wp.array[wp.vec3],
  mesh_quat: wp.array[wp.quat],
  sensor_objid: wp.array[int],
  sensor_refid: wp.array[int],
  sensor_dim: wp.array[int],
  sensor_cutoff: wp.array[float],
  plugin: wp.array[int],
  plugin_attr: wp.array[vec_pluginattr],
  geom_plugin_index: wp.array[int],
  weld_tactile_id: wp.array[int],
  taxel_vertadr: wp.array[int],
  taxel_sensorid: wp.array[int],
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cvel_in: wp.array2d[wp.spatial_vector],
  # In:
  weld_geom_count: wp.array2d[int],
  weld_geom_list: wp.array3d[int],
  tangent_sum: wp.array2d[wp.vec2],
  deepest: wp.array2d[int],
  bar: wp.array2d[wp.vec3],
  # Out:
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  body_ipos_grad_out: wp.array2d[wp.vec3],
  body_iquat_grad_out: wp.array2d[wp.quat],
):
  worldid, taxelid, slot = wp.tid()
  weights = bar[worldid, taxelid]
  if wp.dot(weights, weights) == 0.0:
    return
  sensorid = taxel_sensorid[taxelid]
  meshid, geomid = sensor_objid[sensorid], sensor_refid[sensorid]
  sensor_body = geom_bodyid[geomid]
  weld = body_weldid[sensor_body]
  tactile = weld_tactile_id[weld]
  if slot >= wp.min(weld_geom_count[worldid, tactile], MJ_MAXCONPAIR):
    return
  other = weld_geom_list[worldid, tactile, slot]
  if other < 0 or other == geomid:
    return
  shape = geom_type[other]
  dataid = geom_dataid[worldid % geom_dataid.shape[0], other]
  if shape == GeomType.MESH and mesh_octadr[dataid] == -1:
    return
  # SDF plugins, else octree volumes of meshes and SDF geoms, as collision_sdf.get_sdf_params
  # picks them.
  attr = vec_pluginattr()
  sdf_type = int(-1)
  plugin_id = geom_plugin_index[other]
  volume = VolumeData()
  plugin_pos, plugin_quat = wp.vec3(0.0), wp.quat(1.0, 0.0, 0.0, 0.0)
  if shape == GeomType.SDF and plugin_id >= 0:
    attr = plugin_attr[plugin_id]
    sdf_type = plugin[plugin_id]
    if dataid >= 0:
      plugin_pos = mesh_pos[dataid]
      plugin_quat = mesh_quat[dataid]
  elif (shape == GeomType.MESH or shape == GeomType.SDF) and dataid >= 0 and mesh_octadr[dataid] >= 0:
    octadr = mesh_octadr[dataid]
    volume.center = oct_aabb[octadr, 0]
    volume.half_size = oct_aabb[octadr, 1]
    volume.root = octadr
    volume.oct_aabb = oct_aabb
    volume.oct_child = oct_child
    volume.oct_coeff = oct_coeff
    volume.valid = True
  ncon = mesh_vertnum[meshid]
  vertid = taxel_vertadr[taxelid] - mesh_vertadr[meshid]
  frame = mesh_normalnum[meshid] == 3 * ncon and sensor_dim[sensorid] // ncon >= 3
  normal1, normal2 = wp.vec3(0.0), wp.vec3(0.0)
  if frame:
    normal1 = mesh_normal[mesh_normaladr[meshid] + 3 * vertid + 1]
    normal2 = mesh_normal[mesh_normaladr[meshid] + 3 * vertid + 2]
  # The tangential sums' cutoff clamps them as a whole: a clamped sum reads the cutoff.
  cutoff = sensor_cutoff[sensorid]
  sums = tangent_sum[worldid, taxelid]
  tangent1_bar = wp.where(cutoff > 0.0 and sums[0] >= cutoff, 0.0, weights[1])
  tangent2_bar = wp.where(cutoff > 0.0 and sums[1] >= cutoff, 0.0, weights[2])
  depth_bar = wp.where(slot == deepest[worldid, taxelid], weights[0], 0.0)
  _body, sensor_pos, sensor_quat = _local_frame(body_ipos, body_iquat, geom_bodyid, geom_pos, geom_quat, worldid, geomid)
  other_body, other_pos, other_quat = _local_frame(body_ipos, body_iquat, geom_bodyid, geom_pos, geom_quat, worldid, other)
  sensor_root, other_root = body_rootid[weld], body_rootid[other_body]
  grads = wp.grad(_pair_contract)(
    xipos_in[worldid, sensor_body],
    xiquat_in[worldid, sensor_body],
    sensor_pos,
    sensor_quat,
    xipos_in[worldid, other_body],
    xiquat_in[worldid, other_body],
    other_pos,
    other_quat,
    cvel_in[worldid, weld],
    subtree_com_in[worldid, sensor_root],
    cvel_in[worldid, other_body],
    subtree_com_in[worldid, other_root],
    mesh_vert[taxel_vertadr[taxelid]],
    shape,
    geom_size[worldid % geom_size.shape[0], other],
    volume,
    attr,
    sdf_type,
    plugin_pos,
    plugin_quat,
    normal1,
    normal2,
    frame,
    depth_bar,
    tangent1_bar,
    tangent2_bar,
  )
  # Bind the gradients to locals before use: indexing wp.grad's tuple in a call can drop them.
  sensor_xipos_bar, sensor_xiquat_bar, sensor_pos_bar, sensor_quat_bar = grads[0], grads[1], grads[2], grads[3]
  other_xipos_bar, other_xiquat_bar, other_pos_bar, other_quat_bar = grads[4], grads[5], grads[6], grads[7]
  sensor_cvel_bar, sensor_com_bar, other_cvel_bar, other_com_bar = grads[8], grads[9], grads[10], grads[11]
  if sensor_body > 0:
    wp.atomic_add(adj_xipos_out, worldid, sensor_body, sensor_xipos_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, worldid, sensor_body, sensor_xiquat_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_cvel_out, worldid, weld, sensor_cvel_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_subtree_com_out, worldid, sensor_root, sensor_com_bar)  # kernel_analyzer: ignore[atomic]
  if other_body > 0:
    wp.atomic_add(adj_xipos_out, worldid, other_body, other_xipos_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, worldid, other_body, other_xiquat_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_cvel_out, worldid, other_body, other_cvel_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_subtree_com_out, worldid, other_root, other_com_bar)  # kernel_analyzer: ignore[atomic]
  if body_ipos_grad_out or body_iquat_grad_out:
    _frame_param_vjp(
      body_ipos,
      body_iquat,
      worldid,
      sensor_body,
      sensor_pos,
      sensor_quat,
      sensor_pos_bar,
      sensor_quat_bar,
      body_ipos_grad_out,
      body_iquat_grad_out,
    )
    _frame_param_vjp(
      body_ipos,
      body_iquat,
      worldid,
      other_body,
      other_pos,
      other_quat,
      other_pos_bar,
      other_quat_bar,
      body_ipos_grad_out,
      body_iquat_grad_out,
    )


@dataclasses.dataclass
class TactileContext:
  """Workspace of the tactile sensor reverse.

  Attributes:
    count: number of geoms each tactile weld body touches              (nworld, ntactileweld)
    geoms: the geoms each tactile weld body touches         (nworld, ntactileweld, MJ_MAXCONPAIR)
    seen: bit set of the touched geoms                     (nworld, ntactileweld, ceil(ngeom / 32))
    overflow: discarded overflow flags                                  (nworld,)
    deepest: each taxel's deepest geom slot                            (nworld, nsensortaxel)
    bar: each taxel's channel cotangents                               (nworld, nsensortaxel, 3)
    sums: each taxel's reported tangential channels                    (nworld, nsensortaxel, 2)
  """

  count: wp.array
  geoms: wp.array
  seen: wp.array
  overflow: wp.array
  deepest: wp.array
  bar: wp.array
  sums: wp.array


def create_context(m: Model, d: Data) -> TactileContext | None:
  """Returns the workspace of the tactile sensor reverse, None for models without taxels."""
  if not m.nsensortaxel:
    return None
  nworld = d.nworld
  return TactileContext(
    count=wp.zeros((nworld, m.ntactileweld), dtype=int),
    geoms=wp.zeros((nworld, m.ntactileweld, MJ_MAXCONPAIR), dtype=int),
    seen=wp.zeros((nworld, m.ntactileweld, (m.ngeom + 31) // 32), dtype=wp.uint32),
    overflow=wp.zeros(nworld, dtype=int),
    deepest=wp.zeros((nworld, m.nsensortaxel), dtype=int),
    bar=wp.zeros((nworld, m.nsensortaxel), dtype=wp.vec3),
    sums=wp.zeros((nworld, m.nsensortaxel), dtype=wp.vec2),
  )


def tactile_backward(
  m: Model,
  d_out: Data,
  d_bwd: Data,
  sensordata: wp.array,
  sensordata_bar: wp.array,
  bc: BackwardContext,
  ctx: TactileContext | None,
):
  """Adds tactile sensors' cotangents to body poses, velocities, COMs and inertial frames.

  d_out holds the step's contacts and d_bwd its replay at the step's input.
  """
  if not m.nsensortaxel:
    return
  nworld = d_bwd.nworld
  # The geoms each tactile weld body touches, as sensor.sensor_vel lists them.
  count, geoms, seen = ctx.count, ctx.geoms, ctx.seen
  seen.zero_()
  wp.launch(
    sensor._mark_tactile_contacts,
    dim=d_out.naconmax,
    inputs=[
      m.body_weldid,
      m.geom_bodyid,
      m.weld_tactile_id,
      d_out.contact.geom,
      d_out.contact.worldid,
      d_out.contact.type,
      d_out.nacon,
    ],
    outputs=[seen],
  )
  wp.launch(
    sensor._collect_tactile_contacts_kernel(0),
    dim=(nworld, m.ntactileweld),
    inputs=[m.ngeom, seen],
    outputs=[ctx.overflow, count, geoms],
  )
  deepest, bar = ctx.deepest, ctx.bar
  wp.launch(
    _tactile_select,
    dim=(nworld, m.nsensortaxel),
    inputs=[
      m.body_weldid,
      m.oct_child,
      m.oct_aabb,
      m.oct_coeff,
      m.geom_type,
      m.geom_bodyid,
      m.geom_dataid,
      m.geom_size,
      m.mesh_vertadr,
      m.mesh_vertnum,
      m.mesh_octadr,
      m.mesh_normalnum,
      m.mesh_vert,
      m.mesh_pos,
      m.mesh_quat,
      m.sensor_objid,
      m.sensor_refid,
      m.sensor_dim,
      m.sensor_adr,
      m.sensor_cutoff,
      m.plugin,
      m.plugin_attr,
      m.geom_plugin_index,
      m.weld_tactile_id,
      m.taxel_vertadr,
      m.taxel_sensorid,
      d_bwd.geom_xpos,
      d_bwd.geom_xquat,
      count,
      geoms,
      sensordata_bar,
    ],
    outputs=[deepest, bar],
  )
  sums = ctx.sums
  wp.launch(
    _tactile_sums,
    dim=(nworld, m.nsensortaxel),
    inputs=[
      m.mesh_vertadr,
      m.mesh_vertnum,
      m.sensor_objid,
      m.sensor_dim,
      m.sensor_adr,
      m.taxel_vertadr,
      m.taxel_sensorid,
      sensordata,
    ],
    outputs=[sums],
  )
  wp.launch(
    _tactile_vjp,
    dim=(nworld, m.nsensortaxel, MJ_MAXCONPAIR),
    inputs=[
      m.body_rootid,
      m.body_weldid,
      m.body_ipos,
      m.body_iquat,
      m.oct_child,
      m.oct_aabb,
      m.oct_coeff,
      m.geom_type,
      m.geom_bodyid,
      m.geom_dataid,
      m.geom_size,
      m.geom_pos,
      m.geom_quat,
      m.mesh_vertadr,
      m.mesh_vertnum,
      m.mesh_octadr,
      m.mesh_normaladr,
      m.mesh_normalnum,
      m.mesh_vert,
      m.mesh_normal,
      m.mesh_pos,
      m.mesh_quat,
      m.sensor_objid,
      m.sensor_refid,
      m.sensor_dim,
      m.sensor_cutoff,
      m.plugin,
      m.plugin_attr,
      m.geom_plugin_index,
      m.weld_tactile_id,
      m.taxel_vertadr,
      m.taxel_sensorid,
      d_bwd.xipos,
      d_bwd.xiquat,
      d_bwd.subtree_com,
      d_bwd.cvel,
      count,
      geoms,
      sums,
      deepest,
      bar,
    ],
    outputs=[
      bc.adj_xipos,
      bc.adj_xiquat,
      bc.adj_subtree_com,
      bc.sensor_adj_cvel,
      m.body_ipos.grad if m.body_ipos.requires_grad else None,
      m.body_iquat.grad if m.body_iquat.requires_grad else None,
    ],
  )


@wp.kernel(enable_backward=False, module="unique")
def _tactile_sums(
  # Model:
  mesh_vertadr: wp.array[int],
  mesh_vertnum: wp.array[int],
  sensor_objid: wp.array[int],
  sensor_dim: wp.array[int],
  sensor_adr: wp.array[int],
  taxel_vertadr: wp.array[int],
  taxel_sensorid: wp.array[int],
  # In:
  values: wp.array2d[float],
  # Out:
  sums_out: wp.array2d[wp.vec2],
):
  """The tangential channels each taxel reported, which read the cutoff where it clamps them."""
  worldid, taxelid = wp.tid()
  sensorid = taxel_sensorid[taxelid]
  meshid = sensor_objid[sensorid]
  ncon = mesh_vertnum[meshid]
  adr = sensor_adr[sensorid] + taxel_vertadr[taxelid] - mesh_vertadr[meshid]
  if sensor_dim[sensorid] // ncon < 3:
    sums_out[worldid, taxelid] = wp.vec2(0.0)
    return
  sums_out[worldid, taxelid] = wp.vec2(values[worldid, adr + ncon], values[worldid, adr + 2 * ncon])
