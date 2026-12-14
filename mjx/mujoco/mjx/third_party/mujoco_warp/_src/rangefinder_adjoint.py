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
"""Reverse of rangefinder sensors.

A rangefinder casts a ray from a site along its z axis, or one per pixel from a fixed camera,
and reports the requested fields of the nearest hit: distance, direction, origin, point,
surface normal and depth. The backward rebuilds each ray from its object's frame and casts it
again to find the hit geom. With n the hit normal and x the hit point moving with the geom, the
distance t = n . (x - p) / (n . v) has the true first derivative (the normal's own variation
multiplies x - p - t v = 0), and the normal is reevaluated at the moving hit point: analytically
on spheres, capsules, ellipsoids and cylinder sides, and constant in the geom frame on flat
surfaces. Rays that miss, and clamped fields, have no gradient.
"""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import camera_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import model_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import ray
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MAXVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import CamLightType
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import GeomType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import ObjType
from mujoco.mjx.third_party.mujoco_warp._src.types import ProjectionType
from mujoco.mjx.third_party.mujoco_warp._src.types import RayDataField
from mujoco.mjx.third_party.mujoco_warp._src.types import vec6

wp.set_module_options({"enable_backward": True})


@wp.func
def _ray_local(
  # Model:
  cam_projection: wp.array[int],
  cam_fovy: wp.array2d[float],
  cam_resolution: wp.array[wp.vec2i],
  cam_sensorsize: wp.array[wp.vec2],
  cam_intrinsic: wp.array2d[wp.vec4],
  # In:
  worldid: int,
  is_camera: bool,
  camid: int,
  pixelid: int,
):
  """Returns a ray's origin and direction in its site or camera frame, as the forward's init."""
  if not is_camera:
    return wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0)
  res = cam_resolution[camid]
  width = float(res[0])
  height = float(res[1])
  row = pixelid // res[0]
  col = pixelid - row * res[0]
  proj = cam_projection[camid]
  fx = 0.5 * width
  fy = 0.5 * height
  cx = fx
  cy = fy
  if proj == ProjectionType.PERSPECTIVE:
    sensorsize = cam_sensorsize[camid]
    if sensorsize[0] != 0.0 and sensorsize[1] != 0.0:
      intrinsic = cam_intrinsic[worldid % cam_intrinsic.shape[0], camid]
      inv_sx = math.safe_div(width, sensorsize[0])
      inv_sy = math.safe_div(height, sensorsize[1])
      fx = intrinsic[0] * inv_sx
      fy = intrinsic[1] * inv_sy
      cx = intrinsic[2] * inv_sx
      cy = intrinsic[3] * inv_sy
    else:
      fovy = cam_fovy[worldid % cam_fovy.shape[0], camid]
      fx = math.safe_div(fy, wp.tan(fovy * wp.static(wp.pi / 360.0)))
      fy = fx
  dx = math.safe_div(float(col) + 0.5 - cx, fx)
  dy = -math.safe_div(float(row) + 0.5 - cy, fy)
  if proj == ProjectionType.PERSPECTIVE:
    return wp.vec3(0.0), wp.normalize(wp.vec3(dx, dy, -1.0))
  half_extent = 0.5 * cam_fovy[worldid % cam_fovy.shape[0], camid]
  return wp.vec3(dx * half_extent, dy * half_extent, 0.0), wp.vec3(0.0, 0.0, -1.0)


@wp.func
def _surface_normal(shape: int, size: wp.vec3, local: wp.vec3, fixed: wp.vec3) -> wp.vec3:
  """A geom's outward normal at a local surface point; fixed on flat surfaces."""
  if shape == GeomType.SPHERE:
    return wp.normalize(local)
  if shape == GeomType.CAPSULE:
    return wp.normalize(local - wp.vec3(0.0, 0.0, wp.clamp(local[2], -size[1], size[1])))
  if shape == GeomType.ELLIPSOID:
    return wp.normalize(wp.vec3(local[0] / (size[0] * size[0]), local[1] / (size[1] * size[1]), local[2] / (size[2] * size[2])))
  if shape == GeomType.CYLINDER and wp.abs(fixed[2]) < 0.5:
    return wp.normalize(wp.vec3(local[0], local[1], 0.0))
  return fixed


@wp.func
def _ray_contract(
  # In:
  mode: int,
  frame_body_pos: wp.vec3,
  frame_body_quat: wp.quat,
  local_pos: wp.vec3,
  local_quat: wp.quat,
  origin: wp.vec3,
  com: wp.vec3,
  target_pos: wp.vec3,
  target_quat: wp.quat,
  target_origin: wp.vec3,
  target_com: wp.vec3,
  pos0: wp.vec3,
  poscom0: wp.vec3,
  mat0: wp.mat33,
  origin_local: wp.vec3,
  direction_local: wp.vec3,
  geom_body_pos: wp.vec3,
  geom_body_quat: wp.quat,
  surface_offset: wp.vec3,
  surface_rotation: wp.quat,
  hit_local: wp.vec3,
  normal_local: wp.vec3,
  shape: int,
  size: wp.vec3,
  is_camera: bool,
  is_hit: bool,
  dist_bar: float,
  dir_bar: wp.vec3,
  origin_bar: wp.vec3,
  point_bar: wp.vec3,
  normal_bar: wp.vec3,
  depth_bar: float,
):
  """Contracts a ray's fields, with its site or camera and its hit geom placed on their bodies.

  A ray that misses reports only its origin.
  """
  sensor_pos, sensor_mat = camera_adjoint.camera_pose(
    mode,
    frame_body_pos,
    frame_body_quat,
    local_pos,
    local_quat,
    origin,
    com,
    target_pos,
    target_quat,
    target_origin,
    target_com,
    pos0,
    poscom0,
    mat0,
  )
  ray_origin = sensor_pos + sensor_mat @ origin_local
  if not is_hit:
    return wp.dot(origin_bar, ray_origin)
  direction = sensor_mat @ direction_local
  surface_quat = math.mul_quat(geom_body_quat, surface_rotation)
  surface_pos = geom_body_pos + math.rot_vec_quat(surface_offset, geom_body_quat)
  hit = surface_pos + math.rot_vec_quat(hit_local, surface_quat)
  normal = math.rot_vec_quat(normal_local, surface_quat)
  dist = wp.dot(normal, hit - ray_origin) / wp.dot(normal, direction)
  point = ray_origin + dist * direction
  local = math.rot_vec_quat(point - surface_pos, math.quat_inv(surface_quat))
  surface_normal = math.rot_vec_quat(_surface_normal(shape, size, local, normal_local), surface_quat)
  depth = dist
  if is_camera:
    depth = -dist * wp.dot(direction, wp.vec3(sensor_mat[0, 2], sensor_mat[1, 2], sensor_mat[2, 2]))
  return (
    dist_bar * dist
    + wp.dot(dir_bar, direction)
    + wp.dot(origin_bar, ray_origin)
    + wp.dot(point_bar, point)
    + wp.dot(normal_bar, surface_normal)
    + depth_bar * depth
  )


@wp.func
def _field_bar(values: wp.array[float], bar: wp.array[float], adr: int, cutoff: float) -> float:
  """A field's cotangent, zero where sensor._clamp_real clamped it."""
  if cutoff > 0.0 and wp.abs(values[adr]) >= cutoff:
    return 0.0
  return bar[adr]


@wp.func
def _field_bar3(values: wp.array[float], bar: wp.array[float], adr: int, cutoff: float) -> wp.vec3:
  return wp.vec3(
    _field_bar(values, bar, adr, cutoff),
    _field_bar(values, bar, adr + 1, cutoff),
    _field_bar(values, bar, adr + 2, cutoff),
  )


@wp.func
def _geom_frame(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  geom_bodyid: wp.array[int],
  geom_pos: wp.array2d[wp.vec3],
  geom_quat: wp.array2d[wp.quat],
  # In:
  worldid: int,
  geomid: int,
):
  """Returns a geom's body and its frame in the body's inertial frame."""
  bodyid = geom_bodyid[geomid]
  inverse = math.quat_inv(body_iquat[worldid % body_iquat.shape[0], bodyid])
  ipos = body_ipos[worldid % body_ipos.shape[0], bodyid]
  local_pos = math.rot_vec_quat(geom_pos[worldid % geom_pos.shape[0], geomid] - ipos, inverse)
  return bodyid, local_pos, math.mul_quat(inverse, geom_quat[worldid % geom_quat.shape[0], geomid])


@wp.func
def _sensor_frame(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  cam_mode: wp.array[int],
  cam_bodyid: wp.array[int],
  cam_targetbodyid: wp.array[int],
  cam_pos: wp.array2d[wp.vec3],
  cam_quat: wp.array2d[wp.quat],
  # In:
  worldid: int,
  is_camera: bool,
  objid: int,
):
  """Returns a site's or camera's mode, body, target body and local frames, as camera_locals."""
  if is_camera:
    return camera_adjoint.camera_locals(
      body_ipos, body_iquat, cam_mode, cam_bodyid, cam_targetbodyid, cam_pos, cam_quat, worldid, objid
    )
  body = site_bodyid[objid]
  inverse = math.quat_inv(body_iquat[worldid % body_iquat.shape[0], body])
  ipos = body_ipos[worldid % body_ipos.shape[0], body]
  local_pos = math.rot_vec_quat(site_pos[worldid % site_pos.shape[0], objid] - ipos, inverse)
  local_quat = math.mul_quat(inverse, site_quat[worldid % site_quat.shape[0], objid])
  return int(CamLightType.FIXED), body, int(0), local_pos, local_quat, wp.vec3(0.0), wp.vec3(0.0)


@wp.kernel(enable_backward=False)
def _rangefinder_rays(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  cam_mode: wp.array[int],
  cam_bodyid: wp.array[int],
  cam_targetbodyid: wp.array[int],
  cam_pos: wp.array2d[wp.vec3],
  cam_quat: wp.array2d[wp.quat],
  cam_poscom0: wp.array2d[wp.vec3],
  cam_pos0: wp.array2d[wp.vec3],
  cam_mat0: wp.array2d[wp.mat33],
  cam_projection: wp.array[int],
  cam_fovy: wp.array2d[float],
  cam_resolution: wp.array[wp.vec2i],
  cam_sensorsize: wp.array[wp.vec2],
  cam_intrinsic: wp.array2d[wp.vec4],
  sensor_objtype: wp.array[int],
  sensor_objid: wp.array[int],
  sensor_rangefinder_adr: wp.array[int],
  rangefinder_sensor_adr: wp.array[int],
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  # Out:
  pnt_out: wp.array2d[wp.vec3],
  vec_out: wp.array2d[wp.vec3],
):
  """Rebuilds the forward's rays from the replayed inertial frames and COMs."""
  worldid, rfid = wp.tid()
  sensorid = sensor_rangefinder_adr[rfid]
  objid = sensor_objid[sensorid]
  is_camera = sensor_objtype[sensorid] == ObjType.CAMERA
  origin_local, direction_local = _ray_local(
    cam_projection,
    cam_fovy,
    cam_resolution,
    cam_sensorsize,
    cam_intrinsic,
    worldid,
    is_camera,
    objid,
    rfid - rangefinder_sensor_adr[sensorid],
  )
  mode, body, target, local_pos, local_quat, origin, target_origin = _sensor_frame(
    body_ipos,
    body_iquat,
    site_bodyid,
    site_pos,
    site_quat,
    cam_mode,
    cam_bodyid,
    cam_targetbodyid,
    cam_pos,
    cam_quat,
    worldid,
    is_camera,
    objid,
  )
  camid = wp.where(is_camera, objid, 0)
  sensor_pos, sensor_mat = camera_adjoint.camera_pose(
    mode,
    xipos_in[worldid, body],
    xiquat_in[worldid, body],
    local_pos,
    local_quat,
    origin,
    subtree_com_in[worldid, body],
    xipos_in[worldid, target],
    xiquat_in[worldid, target],
    target_origin,
    subtree_com_in[worldid, target],
    cam_pos0[worldid % cam_pos0.shape[0], camid],
    cam_poscom0[worldid % cam_poscom0.shape[0], camid],
    cam_mat0[worldid % cam_mat0.shape[0], camid],
  )
  pnt_out[worldid, rfid] = sensor_pos + sensor_mat @ origin_local
  vec_out[worldid, rfid] = sensor_mat @ direction_local


@wp.func
def _ray_frame_contract(ipos: wp.vec3, iquat: wp.quat, pos: wp.vec3, quat: wp.quat, pos_bar: wp.vec3, quat_bar: wp.quat):
  return model_adjoint.local_frame_contract(ipos, iquat, pos, quat, pos_bar, quat_bar)


@wp.func
def _ray_frame_param_vjp(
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
  # A function calling wp.grad is emitted only for kernels of its module that call it directly,
  # so each module has its own, named apart, over a local wrapper of the shared contract.
  grads = wp.grad(_ray_frame_contract)(
    body_ipos[worldid % body_ipos.shape[0], body], body_iquat[worldid % body_iquat.shape[0], body], pos, quat, pos_bar, quat_bar
  )
  if body_ipos_grad_out:
    wp.atomic_add(body_ipos_grad_out, worldid % body_ipos_grad_out.shape[0], body, grads[0])  # kernel_analyzer: ignore[atomic]
  if body_iquat_grad_out:
    wp.atomic_add(
      body_iquat_grad_out, worldid % body_iquat_grad_out.shape[0], body, grads[1]
    )  # kernel_analyzer: ignore[atomic]


@wp.kernel(enable_backward=False)
def _rangefinder_vjp(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  geom_type: wp.array[int],
  geom_bodyid: wp.array[int],
  geom_size: wp.array2d[wp.vec3],
  geom_pos: wp.array2d[wp.vec3],
  geom_quat: wp.array2d[wp.quat],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  cam_mode: wp.array[int],
  cam_bodyid: wp.array[int],
  cam_targetbodyid: wp.array[int],
  cam_pos: wp.array2d[wp.vec3],
  cam_quat: wp.array2d[wp.quat],
  cam_poscom0: wp.array2d[wp.vec3],
  cam_pos0: wp.array2d[wp.vec3],
  cam_mat0: wp.array2d[wp.mat33],
  cam_projection: wp.array[int],
  cam_fovy: wp.array2d[float],
  cam_resolution: wp.array[wp.vec2i],
  cam_sensorsize: wp.array[wp.vec2],
  cam_intrinsic: wp.array2d[wp.vec4],
  sensor_objtype: wp.array[int],
  sensor_objid: wp.array[int],
  sensor_intprm: wp.array2d[int],
  sensor_adr: wp.array[int],
  sensor_cutoff: wp.array[float],
  sensor_rangefinder_adr: wp.array[int],
  rangefinder_sensor_adr: wp.array[int],
  # Data in:
  sensordata_in: wp.array2d[float],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  # In:
  pnt: wp.array2d[wp.vec3],
  vec: wp.array2d[wp.vec3],
  hit_dist: wp.array2d[float],
  hit_geom: wp.array2d[int],
  hit_normal: wp.array2d[wp.vec3],
  sensordata_bar: wp.array2d[float],
  # Out:
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  body_ipos_grad_out: wp.array2d[wp.vec3],
  body_iquat_grad_out: wp.array2d[wp.quat],
):
  worldid, rfid = wp.tid()
  dist = hit_dist[worldid, rfid]
  geomid = hit_geom[worldid, rfid]
  hit = dist >= 0.0 and geomid >= 0
  sensorid = sensor_rangefinder_adr[rfid]
  dataspec = sensor_intprm[sensorid, 0]
  pixelid = rfid - rangefinder_sensor_adr[sensorid]
  has_dist = bool(dataspec & (1 << RayDataField.DIST))
  has_dir = bool(dataspec & (1 << RayDataField.DIR))
  has_origin = bool(dataspec & (1 << RayDataField.ORIGIN))
  has_point = bool(dataspec & (1 << RayDataField.POINT))
  has_normal = bool(dataspec & (1 << RayDataField.NORMAL))
  has_depth = bool(dataspec & (1 << RayDataField.DEPTH))
  stride = (
    wp.where(has_dist, 1, 0)
    + wp.where(has_dir, 3, 0)
    + wp.where(has_origin, 3, 0)
    + wp.where(has_point, 3, 0)
    + wp.where(has_normal, 3, 0)
    + wp.where(has_depth, 1, 0)
  )
  ptr = sensor_adr[sensorid] + pixelid * stride
  cutoff = sensor_cutoff[sensorid]
  data, bar = sensordata_in[worldid], sensordata_bar[worldid]
  dist_bar, depth_bar = float(0.0), float(0.0)
  dir_bar, origin_bar, point_bar, normal_bar = wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
  if has_dist:
    dist_bar = _field_bar(data, bar, ptr, cutoff)
    ptr += 1
  if has_dir:
    dir_bar = _field_bar3(data, bar, ptr, cutoff)
    ptr += 3
  if has_origin:
    origin_bar = _field_bar3(data, bar, ptr, cutoff)
    ptr += 3
  if has_point:
    point_bar = _field_bar3(data, bar, ptr, cutoff)
    ptr += 3
  if has_normal:
    normal_bar = _field_bar3(data, bar, ptr, cutoff)
    ptr += 3
  if has_depth:
    depth_bar = _field_bar(data, bar, ptr, cutoff)
  if not hit:
    # A ray that misses reports its origin only.
    if not has_origin:
      return
    dist_bar, depth_bar = 0.0, 0.0
    dir_bar, point_bar, normal_bar = wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)

  objid = sensor_objid[sensorid]
  is_camera = sensor_objtype[sensorid] == ObjType.CAMERA
  origin_local, direction_local = _ray_local(
    cam_projection, cam_fovy, cam_resolution, cam_sensorsize, cam_intrinsic, worldid, is_camera, objid, pixelid
  )
  mode, body, target, local_pos, local_quat, origin, target_origin = _sensor_frame(
    body_ipos,
    body_iquat,
    site_bodyid,
    site_pos,
    site_quat,
    cam_mode,
    cam_bodyid,
    cam_targetbodyid,
    cam_pos,
    cam_quat,
    worldid,
    is_camera,
    objid,
  )
  camid = wp.where(is_camera, objid, 0)
  # A missed ray has no geom; the contract then reads only the origin.
  geom_body, shape, size = int(0), int(GeomType.PLANE), wp.vec3(0.0)
  geom_local_pos, geom_local_quat = wp.vec3(0.0), wp.quat(1.0, 0.0, 0.0, 0.0)
  geom_body_pos, geom_body_quat = wp.vec3(0.0), wp.quat(1.0, 0.0, 0.0, 0.0)
  hit_local, normal_local = wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0)
  if hit:
    geom_body, geom_local_pos, geom_local_quat = _geom_frame(
      body_ipos, body_iquat, geom_bodyid, geom_pos, geom_quat, worldid, geomid
    )
    shape = int(geom_type[geomid])
    size = wp.vec3(geom_size[worldid % geom_size.shape[0], geomid])
    # The hit point and normal in the geom frame.
    geom_body_pos = wp.vec3(xipos_in[worldid, geom_body])
    geom_body_quat = wp.quat(xiquat_in[worldid, geom_body])
    surface_quat = math.mul_quat(geom_body_quat, geom_local_quat)
    surface_pos = geom_body_pos + math.rot_vec_quat(geom_local_pos, geom_body_quat)
    inverse = math.quat_inv(surface_quat)
    hit_local = math.rot_vec_quat(pnt[worldid, rfid] + dist * vec[worldid, rfid] - surface_pos, inverse)
    normal_local = math.rot_vec_quat(hit_normal[worldid, rfid], inverse)
  grads = wp.grad(_ray_contract)(
    mode,
    xipos_in[worldid, body],
    xiquat_in[worldid, body],
    local_pos,
    local_quat,
    origin,
    subtree_com_in[worldid, body],
    xipos_in[worldid, target],
    xiquat_in[worldid, target],
    target_origin,
    subtree_com_in[worldid, target],
    cam_pos0[worldid % cam_pos0.shape[0], camid],
    cam_poscom0[worldid % cam_poscom0.shape[0], camid],
    cam_mat0[worldid % cam_mat0.shape[0], camid],
    origin_local,
    direction_local,
    geom_body_pos,
    geom_body_quat,
    geom_local_pos,
    geom_local_quat,
    hit_local,
    normal_local,
    shape,
    size,
    is_camera,
    hit,
    dist_bar,
    dir_bar,
    origin_bar,
    point_bar,
    normal_bar,
    depth_bar,
  )
  if body > 0:
    wp.atomic_add(adj_xipos_out, worldid, body, grads[1])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, worldid, body, grads[2])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_subtree_com_out, worldid, body, grads[6])  # kernel_analyzer: ignore[atomic]
  if target > 0:
    wp.atomic_add(adj_xipos_out, worldid, target, grads[7])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, worldid, target, grads[8])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_subtree_com_out, worldid, target, grads[10])  # kernel_analyzer: ignore[atomic]
  if geom_body > 0:
    wp.atomic_add(adj_xipos_out, worldid, geom_body, grads[16])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, worldid, geom_body, grads[17])  # kernel_analyzer: ignore[atomic]
  if body_ipos_grad_out or body_iquat_grad_out:
    # The sensor, the camera's body origins and the hit geom are placed from inertial frames.
    identity = wp.quat(1.0, 0.0, 0.0, 0.0)
    no_quat_bar = wp.quat(0.0, 0.0, 0.0, 0.0)
    sensor_pos = site_pos[worldid % site_pos.shape[0], objid]
    sensor_quat = site_quat[worldid % site_quat.shape[0], objid]
    if is_camera:
      sensor_pos = cam_pos[worldid % cam_pos.shape[0], objid]
      sensor_quat = cam_quat[worldid % cam_quat.shape[0], objid]
      _ray_frame_param_vjp(
        body_ipos,
        body_iquat,
        worldid,
        body,
        wp.vec3(0.0),
        identity,
        grads[5],
        no_quat_bar,
        body_ipos_grad_out,
        body_iquat_grad_out,
      )
      _ray_frame_param_vjp(
        body_ipos,
        body_iquat,
        worldid,
        target,
        wp.vec3(0.0),
        identity,
        grads[9],
        no_quat_bar,
        body_ipos_grad_out,
        body_iquat_grad_out,
      )
    _ray_frame_param_vjp(
      body_ipos, body_iquat, worldid, body, sensor_pos, sensor_quat, grads[3], grads[4], body_ipos_grad_out, body_iquat_grad_out
    )
    if geom_body > 0:
      _ray_frame_param_vjp(
        body_ipos,
        body_iquat,
        worldid,
        geom_body,
        geom_pos[worldid % geom_pos.shape[0], geomid],
        geom_quat[worldid % geom_quat.shape[0], geomid],
        grads[18],
        grads[19],
        body_ipos_grad_out,
        body_iquat_grad_out,
      )


def rangefinder_backward(m: Model, d_bwd: Data, sensordata: wp.array, sensordata_bar: wp.array, bc: BackwardContext):
  """Adds rangefinder sensordata cotangents to the sensor's frame and COM cotangents."""
  if not m.nrangefinder:
    return
  sites = [m.site_bodyid, m.site_pos, m.site_quat]
  cameras = [
    m.cam_mode,
    m.cam_bodyid,
    m.cam_targetbodyid,
    m.cam_pos,
    m.cam_quat,
    m.cam_poscom0,
    m.cam_pos0,
    m.cam_mat0,
    m.cam_projection,
    m.cam_fovy,
    m.cam_resolution,
    m.cam_sensorsize,
    m.cam_intrinsic,
  ]
  wp.launch(
    _rangefinder_rays,
    dim=(d_bwd.nworld, m.nrangefinder),
    inputs=[
      m.body_ipos,
      m.body_iquat,
      *sites,
      *cameras,
      m.sensor_objtype,
      m.sensor_objid,
      m.sensor_rangefinder_adr,
      m.rangefinder_sensor_adr,
      d_bwd.xipos,
      d_bwd.xiquat,
      d_bwd.subtree_com,
    ],
    outputs=[bc.rangefinder_pnt, bc.rangefinder_vec],
  )
  ray.rays(
    m,
    d_bwd,
    bc.rangefinder_pnt,
    bc.rangefinder_vec,
    vec6(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL),
    True,
    m.sensor_rangefinder_bodyid,
    bc.rangefinder_dist,
    bc.rangefinder_geomid,
    bc.rangefinder_normal,
  )
  wp.launch(
    _rangefinder_vjp,
    dim=(d_bwd.nworld, m.nrangefinder),
    inputs=[
      m.body_ipos,
      m.body_iquat,
      m.geom_type,
      m.geom_bodyid,
      m.geom_size,
      m.geom_pos,
      m.geom_quat,
      *sites,
      *cameras,
      m.sensor_objtype,
      m.sensor_objid,
      m.sensor_intprm,
      m.sensor_adr,
      m.sensor_cutoff,
      m.sensor_rangefinder_adr,
      m.rangefinder_sensor_adr,
      sensordata,
      d_bwd.xipos,
      d_bwd.xiquat,
      d_bwd.subtree_com,
      bc.rangefinder_pnt,
      bc.rangefinder_vec,
      bc.rangefinder_dist,
      bc.rangefinder_geomid,
      bc.rangefinder_normal,
      sensordata_bar,
    ],
    outputs=[
      bc.adj_xipos,
      bc.adj_xiquat,
      bc.adj_subtree_com,
      m.body_ipos.grad if m.body_ipos.requires_grad else None,
      m.body_iquat.grad if m.body_iquat.requires_grad else None,
    ],
  )
