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
"""Camera poses for sensor reverses, and the reverse of camera projection sensors.

smooth._cam_local_to_global places a fixed camera on its body, a tracking camera at its body's
origin or subtree COM plus a constant offset with a constant orientation, and a targeting
camera on its body looking at another body's origin or subtree COM. camera_pose rebuilds the
pose from body inertial frames and COMs, so the generated adjoints of a sensor contract reach
them.

Frame sensors read a camera's position and orientation from that pose, its velocity and
acceleration from its body's at that position, and its quaternion (sensor._get_quat) from its
body as if it were fixed. Frame sensors on or relative to a camera that is not fixed to its body
are reversed here; sensor_adjoint reverses the rest.
"""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import model_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import sensor
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import CamLightType
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import ObjType
from mujoco.mjx.third_party.mujoco_warp._src.types import SensorType

wp.set_module_options({"enable_backward": True})


@wp.func
def _local_in_inertial(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  # In:
  worldid: int,
  bodyid: int,
  pos: wp.vec3,
  quat: wp.quat,
):
  """Expresses a frame given in a body's frame in that body's inertial frame."""
  inverse = math.quat_inv(body_iquat[worldid % body_iquat.shape[0], bodyid])
  ipos = body_ipos[worldid % body_ipos.shape[0], bodyid]
  return math.rot_vec_quat(pos - ipos, inverse), math.mul_quat(inverse, quat)


@wp.func
def camera_locals(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  cam_mode: wp.array[int],
  cam_bodyid: wp.array[int],
  cam_targetbodyid: wp.array[int],
  cam_pos: wp.array2d[wp.vec3],
  cam_quat: wp.array2d[wp.quat],
  # In:
  worldid: int,
  camid: int,
):
  """Returns a camera's mode, body, target body and their frames in the bodies' inertial frames.

  The camera's own frame and its body's origin are local to the camera body; the target's origin
  is local to the target body. A targeting camera without a target is fixed.
  """
  mode = cam_mode[camid]
  body = cam_bodyid[camid]
  target = cam_targetbodyid[camid]
  if (mode == CamLightType.TARGETBODY or mode == CamLightType.TARGETBODYCOM) and target < 0:
    mode = int(CamLightType.FIXED)
  target = wp.max(target, 0)
  identity = wp.quat(1.0, 0.0, 0.0, 0.0)
  local_pos, local_quat = _local_in_inertial(
    body_ipos,
    body_iquat,
    worldid,
    body,
    cam_pos[worldid % cam_pos.shape[0], camid],
    cam_quat[worldid % cam_quat.shape[0], camid],
  )
  origin, _q = _local_in_inertial(body_ipos, body_iquat, worldid, body, wp.vec3(0.0), identity)
  target_origin, _t = _local_in_inertial(body_ipos, body_iquat, worldid, target, wp.vec3(0.0), identity)
  return mode, body, target, local_pos, local_quat, origin, target_origin


@wp.func
def _look_axis(vec: wp.vec3) -> wp.vec3:
  """smooth._normalize3."""
  length = wp.length(vec)
  if length < MJ_MINVAL:
    return wp.vec3(1.0, 0.0, 0.0)
  return vec / length


@wp.func
def camera_pose(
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
):
  """Returns a camera's position and orientation, as smooth._cam_local_to_global.

  frame_body_pos and frame_body_quat are the camera body's inertial frame and com its subtree
  COM; target_* likewise for the target body.
  """
  if mode == CamLightType.TRACK:
    return frame_body_pos + math.rot_vec_quat(origin, frame_body_quat) + pos0, mat0
  if mode == CamLightType.TRACKCOM:
    return com + poscom0, mat0
  pos = frame_body_pos + math.rot_vec_quat(local_pos, frame_body_quat)
  if mode == CamLightType.TARGETBODY or mode == CamLightType.TARGETBODYCOM:
    look = target_com
    if mode == CamLightType.TARGETBODY:
      look = target_pos + math.rot_vec_quat(target_origin, target_quat)
    z = _look_axis(pos - look)
    x = _look_axis(wp.cross(wp.vec3(0.0, 0.0, 1.0), z))
    y = _look_axis(wp.cross(z, x))
    return pos, wp.mat33(x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2])
  return pos, math.quat_to_mat(math.mul_quat(frame_body_quat, local_quat))


@wp.func
def _projection_contract(
  # In:
  point_pos: wp.vec3,
  point_quat: wp.quat,
  point_local: wp.vec3,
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
  intrinsics: wp.vec4,
  bar: wp.vec2,
):
  """Contracts sensor._cam_projection; intrinsics holds the focal lengths and principal point."""
  cam_pos, cam_mat = camera_pose(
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
  v = wp.transpose(cam_mat) @ (point_pos + math.rot_vec_quat(point_local, point_quat) - cam_pos)
  denom = v[2]
  if wp.abs(denom) < MJ_MINVAL:
    denom = wp.where(denom < 0.0, -MJ_MINVAL, MJ_MINVAL)
  pixel = wp.vec2(-intrinsics[0] * v[0] / denom + intrinsics[2], intrinsics[1] * v[1] / denom + intrinsics[3])
  return wp.dot(pixel, bar)


@wp.func
def _camera_frame_contract(ipos: wp.vec3, iquat: wp.quat, pos: wp.vec3, quat: wp.quat, pos_bar: wp.vec3, quat_bar: wp.quat):
  return model_adjoint.local_frame_contract(ipos, iquat, pos, quat, pos_bar, quat_bar)


@wp.func
def _camera_frame_param_vjp(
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
  grads = wp.grad(_camera_frame_contract)(
    body_ipos[worldid % body_ipos.shape[0], body], body_iquat[worldid % body_iquat.shape[0], body], pos, quat, pos_bar, quat_bar
  )
  if body_ipos_grad_out:
    wp.atomic_add(body_ipos_grad_out, worldid % body_ipos_grad_out.shape[0], body, grads[0])  # kernel_analyzer: ignore[atomic]
  if body_iquat_grad_out:
    wp.atomic_add(
      body_iquat_grad_out, worldid % body_iquat_grad_out.shape[0], body, grads[1]
    )  # kernel_analyzer: ignore[atomic]


@wp.kernel(enable_backward=False)
def _camprojection_vjp(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  cam_mode: wp.array[int],
  cam_bodyid: wp.array[int],
  cam_targetbodyid: wp.array[int],
  cam_pos: wp.array2d[wp.vec3],
  cam_quat: wp.array2d[wp.quat],
  cam_poscom0: wp.array2d[wp.vec3],
  cam_pos0: wp.array2d[wp.vec3],
  cam_mat0: wp.array2d[wp.mat33],
  cam_fovy: wp.array2d[float],
  cam_resolution: wp.array[wp.vec2i],
  cam_sensorsize: wp.array[wp.vec2],
  cam_intrinsic: wp.array2d[wp.vec4],
  sensor_type: wp.array[int],
  sensor_datatype: wp.array[int],
  sensor_objid: wp.array[int],
  sensor_refid: wp.array[int],
  sensor_adr: wp.array[int],
  sensor_cutoff: wp.array[float],
  # Data in:
  sensordata_in: wp.array2d[float],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  # In:
  sensordata_bar: wp.array2d[float],
  # Out:
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  body_ipos_grad_out: wp.array2d[wp.vec3],
  body_iquat_grad_out: wp.array2d[wp.quat],
):
  worldid, sensorid = wp.tid()
  if sensor_type[sensorid] != SensorType.CAMPROJECTION:
    return
  adr = sensor_adr[sensorid]
  cutoff = sensor_cutoff[sensorid]
  bar = wp.vec2(sensordata_bar[worldid, adr], sensordata_bar[worldid, adr + 1])
  for i in range(2):
    if sensor.cutoff_clamped(sensordata_in[worldid, adr + i], cutoff, sensor_datatype[sensorid]):
      bar[i] = 0.0
  if bar == wp.vec2(0.0):
    return
  siteid, camid = sensor_objid[sensorid], sensor_refid[sensorid]
  point_body = site_bodyid[siteid]
  point_local, _q = _local_in_inertial(
    body_ipos, body_iquat, worldid, point_body, site_pos[worldid % site_pos.shape[0], siteid], wp.quat(1.0, 0.0, 0.0, 0.0)
  )
  mode, body, target, local_pos, local_quat, origin, target_origin = camera_locals(
    body_ipos, body_iquat, cam_mode, cam_bodyid, cam_targetbodyid, cam_pos, cam_quat, worldid, camid
  )
  sensorsize = cam_sensorsize[camid]
  resolution = cam_resolution[camid]
  intrinsics = wp.vec4(0.0, 0.0, 0.5 * float(resolution[0]), 0.5 * float(resolution[1]))
  if sensorsize[0] != 0.0 and sensorsize[1] != 0.0:
    intrinsic = cam_intrinsic[worldid % cam_intrinsic.shape[0], camid]
    intrinsics[0] = intrinsic[0] / (sensorsize[0] + MJ_MINVAL) * float(resolution[0])
    intrinsics[1] = intrinsic[1] / (sensorsize[1] + MJ_MINVAL) * float(resolution[1])
  else:
    focal = 0.5 / wp.tan(cam_fovy[worldid % cam_fovy.shape[0], camid] * wp.static(wp.pi / 360.0)) * float(resolution[1])
    intrinsics[0] = focal
    intrinsics[1] = focal
  grads = wp.grad(_projection_contract)(
    xipos_in[worldid, point_body],
    xiquat_in[worldid, point_body],
    point_local,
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
    intrinsics,
    bar,
  )
  if point_body > 0:
    wp.atomic_add(adj_xipos_out, worldid, point_body, grads[0])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, worldid, point_body, grads[1])  # kernel_analyzer: ignore[atomic]
  if body > 0:
    wp.atomic_add(adj_xipos_out, worldid, body, grads[4])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, worldid, body, grads[5])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_subtree_com_out, worldid, body, grads[9])  # kernel_analyzer: ignore[atomic]
  if target > 0:
    wp.atomic_add(adj_xipos_out, worldid, target, grads[10])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, worldid, target, grads[11])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_subtree_com_out, worldid, target, grads[13])  # kernel_analyzer: ignore[atomic]
  if body_ipos_grad_out or body_iquat_grad_out:
    # The site, camera and body origins are placed from inertial frames by ipos and iquat.
    identity = wp.quat(1.0, 0.0, 0.0, 0.0)
    no_quat_bar = wp.quat(0.0, 0.0, 0.0, 0.0)
    site = site_pos[worldid % site_pos.shape[0], siteid]
    _camera_frame_param_vjp(
      body_ipos, body_iquat, worldid, point_body, site, identity, grads[2], no_quat_bar, body_ipos_grad_out, body_iquat_grad_out
    )
    _camera_frame_param_vjp(
      body_ipos,
      body_iquat,
      worldid,
      body,
      cam_pos[worldid % cam_pos.shape[0], camid],
      cam_quat[worldid % cam_quat.shape[0], camid],
      grads[6],
      grads[7],
      body_ipos_grad_out,
      body_iquat_grad_out,
    )
    _camera_frame_param_vjp(
      body_ipos,
      body_iquat,
      worldid,
      body,
      wp.vec3(0.0),
      identity,
      grads[8],
      no_quat_bar,
      body_ipos_grad_out,
      body_iquat_grad_out,
    )
    _camera_frame_param_vjp(
      body_ipos,
      body_iquat,
      worldid,
      target,
      wp.vec3(0.0),
      identity,
      grads[12],
      no_quat_bar,
      body_ipos_grad_out,
      body_iquat_grad_out,
    )


@wp.func
def _moving_camera(
  # Model:
  cam_mode: wp.array[int],
  cam_targetbodyid: wp.array[int],
  # In:
  objtype: int,
  objid: int,
) -> bool:
  """Returns whether an object is a camera that smooth._cam_local_to_global moves on its body."""
  if objtype != ObjType.CAMERA or objid < 0:
    return False
  mode = cam_mode[objid]
  if mode == CamLightType.TRACK or mode == CamLightType.TRACKCOM:
    return True
  return (mode == CamLightType.TARGETBODY or mode == CamLightType.TARGETBODYCOM) and cam_targetbodyid[objid] >= 0


@wp.func
def moving_camera_frame(
  # Model:
  cam_mode: wp.array[int],
  cam_targetbodyid: wp.array[int],
  # In:
  stype: int,
  objtype: int,
  objid: int,
  reftype: int,
  refid: int,
) -> bool:
  """Returns whether _frame_vjp, not sensor_adjoint, reverses a sensor."""
  if stype == SensorType.FRAMELINACC or stype == SensorType.FRAMEANGACC:
    # Frame accelerations have no reference frame in sensor.py.
    refid = -1
  elif not (
    stype == SensorType.FRAMEPOS
    or stype == SensorType.FRAMEXAXIS
    or stype == SensorType.FRAMEYAXIS
    or stype == SensorType.FRAMEZAXIS
    or stype == SensorType.FRAMELINVEL
    or stype == SensorType.FRAMEANGVEL
  ):
    return False
  return _moving_camera(cam_mode, cam_targetbodyid, objtype, objid) or _moving_camera(
    cam_mode, cam_targetbodyid, reftype, refid
  )


@wp.func
def _frame_locals(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  geom_bodyid: wp.array[int],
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
  # In:
  worldid: int,
  objtype: int,
  objid: int,
):
  """Returns camera_locals for any frame object, with the object's frame in its body frame.

  Objects other than cameras are fixed; attached is false for a body's inertial frame, which has
  no frame in the body frame.
  """
  identity = wp.quat(1.0, 0.0, 0.0, 0.0)
  if objtype == ObjType.CAMERA:
    mode, body, target, local_pos, local_quat, origin, target_origin = camera_locals(
      body_ipos, body_iquat, cam_mode, cam_bodyid, cam_targetbodyid, cam_pos, cam_quat, worldid, objid
    )
    pos = cam_pos[worldid % cam_pos.shape[0], objid]
    quat = cam_quat[worldid % cam_quat.shape[0], objid]
    return mode, body, target, local_pos, local_quat, origin, target_origin, True, pos, quat
  mode = int(CamLightType.FIXED)
  if objtype == ObjType.BODY:
    return mode, objid, int(0), wp.vec3(0.0), identity, wp.vec3(0.0), wp.vec3(0.0), False, wp.vec3(0.0), identity
  body = objid
  pos = wp.vec3(0.0)
  quat = identity
  if objtype == ObjType.GEOM:
    body = geom_bodyid[objid]
    pos = geom_pos[worldid % geom_pos.shape[0], objid]
    quat = geom_quat[worldid % geom_quat.shape[0], objid]
  elif objtype == ObjType.SITE:
    body = site_bodyid[objid]
    pos = site_pos[worldid % site_pos.shape[0], objid]
    quat = site_quat[worldid % site_quat.shape[0], objid]
  local_pos, local_quat = _local_in_inertial(body_ipos, body_iquat, worldid, body, pos, quat)
  return mode, body, int(0), local_pos, local_quat, wp.vec3(0.0), wp.vec3(0.0), True, pos, quat


@wp.func
def _pose_contract(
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
  pos_bar: wp.vec3,
  mat_bar: wp.mat33,
):
  pos, mat = camera_pose(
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
  return wp.dot(pos, pos_bar) + wp.ddot(mat, mat_bar)


@wp.func
def _velocity_at(velocity: wp.spatial_vector, offset: wp.vec3) -> wp.vec3:
  """Returns the linear part of a com-based spatial velocity at an offset from the COM."""
  return wp.spatial_bottom(velocity) - wp.cross(offset, wp.spatial_top(velocity))


@wp.func
def _frame_contract(
  # In:
  kind: int,
  has_ref: bool,
  pos: wp.vec3,
  mat: wp.mat33,
  ref_pos: wp.vec3,
  ref_mat: wp.mat33,
  com: wp.vec3,
  ref_com: wp.vec3,
  velocity: wp.spatial_vector,
  ref_velocity: wp.spatial_vector,
  acceleration: wp.spatial_vector,
  sensor_bar: wp.vec3,
):
  """Contracts a frame sensor of sensor.py, given its object's and reference's poses.

  com and ref_com are the COMs of the bodies' trees; velocity and acceleration are com-based.
  """
  v = wp.vec3(0.0)
  if kind == SensorType.FRAMEPOS:
    v = pos
    if has_ref:
      v = wp.transpose(ref_mat) @ (pos - ref_pos)
  elif kind == SensorType.FRAMEXAXIS or kind == SensorType.FRAMEYAXIS or kind == SensorType.FRAMEZAXIS:
    axis = int(0)
    if kind == SensorType.FRAMEYAXIS:
      axis = 1
    elif kind == SensorType.FRAMEZAXIS:
      axis = 2
    v = wp.vec3(mat[0, axis], mat[1, axis], mat[2, axis])
    if has_ref:
      v = wp.transpose(ref_mat) @ v
  elif kind == SensorType.FRAMELINVEL:
    v = _velocity_at(velocity, pos - com)
    if has_ref:
      ref_ang = wp.spatial_top(ref_velocity)
      v = wp.transpose(ref_mat) @ (v - _velocity_at(ref_velocity, ref_pos - ref_com) + wp.cross(pos - ref_pos, ref_ang))
  elif kind == SensorType.FRAMEANGVEL:
    v = wp.spatial_top(velocity)
    if has_ref:
      v = wp.transpose(ref_mat) @ (v - wp.spatial_top(ref_velocity))
  elif kind == SensorType.FRAMELINACC:
    offset = pos - com
    v = _velocity_at(acceleration, offset) + wp.cross(wp.spatial_top(velocity), _velocity_at(velocity, offset))
  elif kind == SensorType.FRAMEANGACC:
    v = wp.spatial_top(acceleration)
  return wp.dot(v, sensor_bar)


@wp.func
def _add_pose_grads(
  # In:
  worldid: int,
  body: int,
  target: int,
  body_pos_bar: wp.vec3,
  body_quat_bar: wp.quat,
  com_bar: wp.vec3,
  target_pos_bar: wp.vec3,
  target_quat_bar: wp.quat,
  target_com_bar: wp.vec3,
  # Out:
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
):
  if body > 0:
    wp.atomic_add(adj_xipos_out, worldid, body, body_pos_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, worldid, body, body_quat_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_subtree_com_out, worldid, body, com_bar)  # kernel_analyzer: ignore[atomic]
  if target > 0:
    wp.atomic_add(adj_xipos_out, worldid, target, target_pos_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, worldid, target, target_quat_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_subtree_com_out, worldid, target, target_com_bar)  # kernel_analyzer: ignore[atomic]


# Backward stays enabled: a kernel without it emits camera_pose, which it calls, without an adjoint,
# and wp.grad(_pose_contract) then reverses through that empty adjoint.
@wp.kernel
def _frame_vjp(
  # Model:
  body_rootid: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  geom_bodyid: wp.array[int],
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
  sensor_type: wp.array[int],
  sensor_datatype: wp.array[int],
  sensor_objtype: wp.array[int],
  sensor_objid: wp.array[int],
  sensor_reftype: wp.array[int],
  sensor_refid: wp.array[int],
  sensor_adr: wp.array[int],
  sensor_cutoff: wp.array[float],
  # Data in:
  sensordata_in: wp.array2d[float],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cvel_in: wp.array2d[wp.spatial_vector],
  cacc_in: wp.array2d[wp.spatial_vector],
  # In:
  sensordata_bar: wp.array2d[float],
  # Out:
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  adj_cacc_out: wp.array2d[wp.spatial_vector],
  body_ipos_grad_out: wp.array2d[wp.vec3],
  body_iquat_grad_out: wp.array2d[wp.quat],
):
  worldid, sensorid = wp.tid()
  stype = sensor_type[sensorid]
  objtype, objid = sensor_objtype[sensorid], sensor_objid[sensorid]
  reftype, refid = sensor_reftype[sensorid], sensor_refid[sensorid]
  if not moving_camera_frame(cam_mode, cam_targetbodyid, stype, objtype, objid, reftype, refid):
    return
  adr = sensor_adr[sensorid]
  cutoff = sensor_cutoff[sensorid]
  # Saturated components of a clipped sensor are constant.
  bar = wp.vec3(0.0)
  for i in range(3):
    bar[i] = sensordata_bar[worldid, adr + i]
    if sensor.cutoff_clamped(sensordata_in[worldid, adr + i], cutoff, sensor_datatype[sensorid]):
      bar[i] = 0.0
  if bar == wp.vec3(0.0):
    return
  has_ref = refid >= 0 and stype != SensorType.FRAMELINACC and stype != SensorType.FRAMEANGACC

  mode, body, target, local_pos, local_quat, origin, target_origin, attached, raw_pos, raw_quat = _frame_locals(
    body_ipos,
    body_iquat,
    geom_bodyid,
    geom_pos,
    geom_quat,
    site_bodyid,
    site_pos,
    site_quat,
    cam_mode,
    cam_bodyid,
    cam_targetbodyid,
    cam_pos,
    cam_quat,
    worldid,
    objtype,
    objid,
  )
  pos0, poscom0, mat0 = wp.vec3(0.0), wp.vec3(0.0), wp.identity(3, dtype=float)
  if objtype == ObjType.CAMERA:
    pos0 = cam_pos0[worldid % cam_pos0.shape[0], objid]
    poscom0 = cam_poscom0[worldid % cam_poscom0.shape[0], objid]
    mat0 = cam_mat0[worldid % cam_mat0.shape[0], objid]
  pos, mat = camera_pose(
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
    pos0,
    poscom0,
    mat0,
  )

  ref_mode, ref_body, ref_target = int(CamLightType.FIXED), int(0), int(0)
  ref_local_pos, ref_local_quat = wp.vec3(0.0), wp.quat(1.0, 0.0, 0.0, 0.0)
  ref_origin, ref_target_origin = wp.vec3(0.0), wp.vec3(0.0)
  ref_attached, ref_raw_pos, ref_raw_quat = False, wp.vec3(0.0), wp.quat(1.0, 0.0, 0.0, 0.0)
  ref_pos0, ref_poscom0, ref_mat0 = wp.vec3(0.0), wp.vec3(0.0), wp.identity(3, dtype=float)
  if has_ref:
    (
      ref_mode,
      ref_body,
      ref_target,
      ref_local_pos,
      ref_local_quat,
      ref_origin,
      ref_target_origin,
      ref_attached,
      ref_raw_pos,
      ref_raw_quat,
    ) = _frame_locals(
      body_ipos,
      body_iquat,
      geom_bodyid,
      geom_pos,
      geom_quat,
      site_bodyid,
      site_pos,
      site_quat,
      cam_mode,
      cam_bodyid,
      cam_targetbodyid,
      cam_pos,
      cam_quat,
      worldid,
      reftype,
      refid,
    )
    if reftype == ObjType.CAMERA:
      ref_pos0 = cam_pos0[worldid % cam_pos0.shape[0], refid]
      ref_poscom0 = cam_poscom0[worldid % cam_poscom0.shape[0], refid]
      ref_mat0 = cam_mat0[worldid % cam_mat0.shape[0], refid]
  ref_pos, ref_mat = camera_pose(
    ref_mode,
    xipos_in[worldid, ref_body],
    xiquat_in[worldid, ref_body],
    ref_local_pos,
    ref_local_quat,
    ref_origin,
    subtree_com_in[worldid, ref_body],
    xipos_in[worldid, ref_target],
    xiquat_in[worldid, ref_target],
    ref_target_origin,
    subtree_com_in[worldid, ref_target],
    ref_pos0,
    ref_poscom0,
    ref_mat0,
  )

  root, ref_root = body_rootid[body], body_rootid[ref_body]
  grads = wp.grad(_frame_contract)(
    stype,
    has_ref,
    pos,
    mat,
    ref_pos,
    ref_mat,
    subtree_com_in[worldid, root],
    subtree_com_in[worldid, ref_root],
    cvel_in[worldid, body],
    cvel_in[worldid, ref_body],
    cacc_in[worldid, body],
    bar,
  )
  wp.atomic_add(adj_subtree_com_out, worldid, root, grads[6])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_cvel_out, worldid, body, grads[8])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_cacc_out, worldid, body, grads[10])  # kernel_analyzer: ignore[atomic]

  pose = wp.grad(_pose_contract)(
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
    pos0,
    poscom0,
    mat0,
    grads[2],
    grads[3],
  )
  _add_pose_grads(
    worldid,
    body,
    target,
    pose[1],
    pose[2],
    pose[6],
    pose[7],
    pose[8],
    pose[10],
    adj_xipos_out,
    adj_xiquat_out,
    adj_subtree_com_out,
  )
  ref_pose = wp.grad(_pose_contract)(
    ref_mode,
    xipos_in[worldid, ref_body],
    xiquat_in[worldid, ref_body],
    ref_local_pos,
    ref_local_quat,
    ref_origin,
    subtree_com_in[worldid, ref_body],
    xipos_in[worldid, ref_target],
    xiquat_in[worldid, ref_target],
    ref_target_origin,
    subtree_com_in[worldid, ref_target],
    ref_pos0,
    ref_poscom0,
    ref_mat0,
    grads[4],
    grads[5],
  )
  if has_ref:
    wp.atomic_add(adj_subtree_com_out, worldid, ref_root, grads[7])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_cvel_out, worldid, ref_body, grads[9])  # kernel_analyzer: ignore[atomic]
    _add_pose_grads(
      worldid,
      ref_body,
      ref_target,
      ref_pose[1],
      ref_pose[2],
      ref_pose[6],
      ref_pose[7],
      ref_pose[8],
      ref_pose[10],
      adj_xipos_out,
      adj_xiquat_out,
      adj_subtree_com_out,
    )

  if body_ipos_grad_out or body_iquat_grad_out:
    # Frames, body origins and target origins are placed from inertial frames by ipos and iquat.
    identity = wp.quat(1.0, 0.0, 0.0, 0.0)
    no_quat_bar = wp.quat(0.0, 0.0, 0.0, 0.0)
    if not attached:
      body = 0
    _camera_frame_param_vjp(
      body_ipos, body_iquat, worldid, body, raw_pos, raw_quat, pose[3], pose[4], body_ipos_grad_out, body_iquat_grad_out
    )
    _camera_frame_param_vjp(
      body_ipos,
      body_iquat,
      worldid,
      body,
      wp.vec3(0.0),
      identity,
      pose[5],
      no_quat_bar,
      body_ipos_grad_out,
      body_iquat_grad_out,
    )
    _camera_frame_param_vjp(
      body_ipos,
      body_iquat,
      worldid,
      target,
      wp.vec3(0.0),
      identity,
      pose[9],
      no_quat_bar,
      body_ipos_grad_out,
      body_iquat_grad_out,
    )
    if not (has_ref and ref_attached):
      ref_body = 0
    if not has_ref:
      ref_target = 0
    _camera_frame_param_vjp(
      body_ipos,
      body_iquat,
      worldid,
      ref_body,
      ref_raw_pos,
      ref_raw_quat,
      ref_pose[3],
      ref_pose[4],
      body_ipos_grad_out,
      body_iquat_grad_out,
    )
    _camera_frame_param_vjp(
      body_ipos,
      body_iquat,
      worldid,
      ref_body,
      wp.vec3(0.0),
      identity,
      ref_pose[5],
      no_quat_bar,
      body_ipos_grad_out,
      body_iquat_grad_out,
    )
    _camera_frame_param_vjp(
      body_ipos,
      body_iquat,
      worldid,
      ref_target,
      wp.vec3(0.0),
      identity,
      ref_pose[9],
      no_quat_bar,
      body_ipos_grad_out,
      body_iquat_grad_out,
    )


def frame_backward(m: Model, d_out: Data, d_bwd: Data, sensordata: wp.array, sensordata_bar: wp.array, bc: BackwardContext):
  """Adds cotangents of frame sensors on or relative to moving cameras to frames and motion."""
  wp.launch(
    _frame_vjp,
    dim=(d_bwd.nworld, m.nsensor),
    inputs=[
      m.body_rootid,
      m.body_ipos,
      m.body_iquat,
      m.geom_bodyid,
      m.geom_pos,
      m.geom_quat,
      m.site_bodyid,
      m.site_pos,
      m.site_quat,
      m.cam_mode,
      m.cam_bodyid,
      m.cam_targetbodyid,
      m.cam_pos,
      m.cam_quat,
      m.cam_poscom0,
      m.cam_pos0,
      m.cam_mat0,
      m.sensor_type,
      m.sensor_datatype,
      m.sensor_objtype,
      m.sensor_objid,
      m.sensor_reftype,
      m.sensor_refid,
      m.sensor_adr,
      m.sensor_cutoff,
      sensordata,
      d_bwd.xipos,
      d_bwd.xiquat,
      d_bwd.subtree_com,
      d_bwd.cvel,
      d_out.cacc,
      sensordata_bar,
    ],
    outputs=[
      bc.adj_xipos,
      bc.adj_xiquat,
      bc.adj_subtree_com,
      bc.sensor_adj_cvel,
      bc.sensor_adj_cacc,
      m.body_ipos.grad if m.body_ipos.requires_grad else None,
      m.body_iquat.grad if m.body_iquat.requires_grad else None,
    ],
  )


def camprojection_backward(m: Model, d_bwd: Data, sensordata: wp.array, sensordata_bar: wp.array, bc: BackwardContext):
  """Adds camera projection sensor cotangents to the sensor's frame and COM cotangents."""
  wp.launch(
    _camprojection_vjp,
    dim=(d_bwd.nworld, m.nsensor),
    inputs=[
      m.body_ipos,
      m.body_iquat,
      m.site_bodyid,
      m.site_pos,
      m.cam_mode,
      m.cam_bodyid,
      m.cam_targetbodyid,
      m.cam_pos,
      m.cam_quat,
      m.cam_poscom0,
      m.cam_pos0,
      m.cam_mat0,
      m.cam_fovy,
      m.cam_resolution,
      m.cam_sensorsize,
      m.cam_intrinsic,
      m.sensor_type,
      m.sensor_datatype,
      m.sensor_objid,
      m.sensor_refid,
      m.sensor_adr,
      m.sensor_cutoff,
      sensordata,
      d_bwd.xipos,
      d_bwd.xiquat,
      d_bwd.subtree_com,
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
