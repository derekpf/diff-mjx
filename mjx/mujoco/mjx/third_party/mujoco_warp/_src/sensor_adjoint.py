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
"""Reverse mode for sensordata written by a step.

Supported sensors are recomputed from body inertial frames, root subtree COMs, `cvel` and `cacc`,
and differentiated with `wp.grad`. Their cotangents then follow the reverses the step backward
already has: `cacc` to `qacc`, `qvel`, `cdof` and `cdof_dot`; `cvel` and `cdof_dot` through the
com-velocity reverse; and poses, `cdof` and COMs through the kinematics reverse to `qpos` and mocap.
Contact sensors that report only `found` are piecewise constant and contribute no gradient.

FORCE and TORQUE read cfrc_int, a subtree sum of body inertial forces minus cfrc_ext. Its
cotangent reaches each body's inertial force, xfrc_applied, and the contact forces in cfrc_ext,
whose efc_force cotangent enters qacc before the IFT solve and the force law's direct partials in
the contact residual.
"""

import dataclasses

import numpy as np
import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import camera_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import collision_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import collision_flex_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import constraint_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import equality_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import history
from mujoco.mjx.third_party.mujoco_warp._src import history_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src import model_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import model_cache
from mujoco.mjx.third_party.mujoco_warp._src import rangefinder_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import ray
from mujoco.mjx.third_party.mujoco_warp._src import sensor
from mujoco.mjx.third_party.mujoco_warp._src import smooth
from mujoco.mjx.third_party.mujoco_warp._src import smooth_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import smooth_flex_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import smooth_kinematics_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import support
from mujoco.mjx.third_party.mujoco_warp._src import tactile_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import tendon_force_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import transmission_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import util_misc
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MINVAL
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import CamLightType
from mujoco.mjx.third_party.mujoco_warp._src.types import ConDataField
from mujoco.mjx.third_party.mujoco_warp._src.types import ConeType
from mujoco.mjx.third_party.mujoco_warp._src.types import ConstraintType
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DataType
from mujoco.mjx.third_party.mujoco_warp._src.types import DeterminismType
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import EqType
from mujoco.mjx.third_party.mujoco_warp._src.types import JointType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import ObjType
from mujoco.mjx.third_party.mujoco_warp._src.types import SensorType
from mujoco.mjx.third_party.mujoco_warp._src.types import TendonType
from mujoco.mjx.third_party.mujoco_warp._src.types import TrnType
from mujoco.mjx.third_party.mujoco_warp._src.types import WrapType
from mujoco.mjx.third_party.mujoco_warp._src.types import vec5
from mujoco.mjx.third_party.mujoco_warp._src.types import vec6
from mujoco.mjx.third_party.mujoco_warp._src.types import vec10
from mujoco.mjx.third_party.mujoco_warp._src.types import vec12

wp.set_module_options({"enable_backward": False})

# Sensors whose values the reverse recomputes.
_POSE_SENSORS = (
  SensorType.FRAMEPOS,
  SensorType.FRAMEXAXIS,
  SensorType.FRAMEYAXIS,
  SensorType.FRAMEZAXIS,
  SensorType.FRAMEQUAT,
)
_MOTION_SENSORS = (
  SensorType.FRAMELINVEL,
  SensorType.FRAMEANGVEL,
  SensorType.GYRO,
  SensorType.VELOCIMETER,
  SensorType.ACCELEROMETER,
  SensorType.FRAMELINACC,
  SensorType.FRAMEANGACC,
)
_JOINT_SENSORS = (SensorType.JOINTPOS, SensorType.JOINTVEL)
_FORCE_SENSORS = (SensorType.FORCE, SensorType.TORQUE)
# Sensors of joint, tendon and subtree state, and piecewise-constant ones (zero gradient).
_ACTUATOR_SENSORS = (
  SensorType.ACTUATORPOS,
  SensorType.ACTUATORVEL,
  SensorType.ACTUATORFRC,
  SensorType.JOINTACTFRC,
  SensorType.TENDONACTFRC,
)
_STATE_SENSORS = (
  SensorType.MAGNETOMETER,
  SensorType.BALLQUAT,
  SensorType.BALLANGVEL,
  SensorType.TENDONPOS,
  SensorType.TENDONVEL,
  SensorType.SUBTREECOM,
  SensorType.SUBTREELINVEL,
  SensorType.SUBTREEANGMOM,
  SensorType.CLOCK,
  SensorType.INSIDESITE,
)
_FRAME_OBJECTS = (ObjType.BODY, ObjType.XBODY, ObjType.GEOM, ObjType.SITE, ObjType.CAMERA)
_CONTACT_FOUND = 1  # sensor_intprm[0] data bit for `found`
# Model fields with each stage's contact sensors; the reverse keys its workspace by these names.
_CONTACT_STAGES = ("sensor_contact_pos_adr", "sensor_contact_vel_adr", "sensor_contact_acc_adr")
vec24 = wp.types.vector(length=24, dtype=float)  # a contact sensor slot's data after `found`

_SUPPORTED_SENSORS = frozenset(
  _POSE_SENSORS
  + _MOTION_SENSORS
  + _JOINT_SENSORS
  + _FORCE_SENSORS
  + _ACTUATOR_SENSORS
  + _STATE_SENSORS
  + (
    SensorType.JOINTLIMITPOS,
    SensorType.JOINTLIMITVEL,
    SensorType.JOINTLIMITFRC,
    SensorType.TENDONLIMITPOS,
    SensorType.TENDONLIMITVEL,
    SensorType.TENDONLIMITFRC,
    SensorType.E_POTENTIAL,
    SensorType.E_KINETIC,
    SensorType.RANGEFINDER,
    SensorType.GEOMDIST,
    SensorType.GEOMNORMAL,
    SensorType.GEOMFROMTO,
    SensorType.CAMPROJECTION,
    SensorType.TOUCH,
    SensorType.CONTACT,
    SensorType.TACTILE,
  )
)


@dataclasses.dataclass(frozen=True)
class SensorFlags:
  """Fixed sensor metadata of a model, read on the host by the sensordata reverse.

  Attributes:
    reasons: why the model's sensordata cannot be differentiated
    force_torque: whether the model has FORCE or TORQUE sensors
    touch: whether the model has TOUCH sensors
    actuator: whether the model has actuator, joint or tendon actuator force sensors
    geom_distance: whether the model has geom distance, normal or from-to sensors
    contact_data: whether a contact sensor reports data other than its found count
    camprojection: whether the model has camera projection sensors
    moving_cameras: whether the model has sensors and cameras not fixed to their bodies
    spatial_tendons: whether the model has spatial tendons
    history: whether a sensor has a delay or interval history
  """

  reasons: tuple[str, ...]
  force_torque: bool
  touch: bool
  actuator: bool
  geom_distance: bool
  contact_data: bool
  camprojection: bool
  moving_cameras: bool
  spatial_tendons: bool
  history: bool


_FLAGS: dict = {}


def sensor_flags(m: Model) -> SensorFlags:
  """Returns the model's sensor flags, cached per model and shared by its diff API copies."""
  arrays = (
    m.sensor_type,
    m.sensor_objtype,
    m.sensor_objid,
    m.sensor_reftype,
    m.sensor_refid,
    m.sensor_intprm,
    m.sensor_history,
    m.jnt_type,
    m.cam_mode,
    m.tendon_type,
    m.wrap_type,
  )
  return model_cache.cached(_FLAGS, arrays, lambda: _compute_flags(m))


def _compute_flags(m: Model) -> SensorFlags:
  sensor_type = m.sensor_type.numpy()
  intprm = m.sensor_intprm.numpy()
  objtype, objid = m.sensor_objtype.numpy(), m.sensor_objid.numpy()
  reftype, refid = m.sensor_reftype.numpy(), m.sensor_refid.numpy()
  jnt_type = m.jnt_type.numpy()
  unsupported = set()
  for i, t in enumerate(sensor_type):
    t = SensorType(int(t))
    if t not in _SUPPORTED_SENSORS:
      unsupported.add(t.name)
    elif t in _POSE_SENSORS or t in _MOTION_SENSORS:
      for kind, obj, ident in (("on", objtype[i], objid[i]), ("relative to", reftype[i], refid[i])):
        if (kind == "on" or ident >= 0) and ObjType(int(obj)) not in _FRAME_OBJECTS:
          unsupported.add(f"{t.name} {kind} a {ObjType(int(obj)).name} object")
    elif t in _JOINT_SENSORS and jnt_type[objid[i]] not in (JointType.HINGE, JointType.SLIDE):
      unsupported.add(f"{t.name} of a ball or free joint")
  reasons = ("sensordata gradients for " + ", ".join(sorted(unsupported)),) if unsupported else ()

  def has(*types):
    return bool(np.isin(sensor_type, [int(t) for t in types]).any())

  if has(*_FORCE_SENSORS) and (m.wrap_chain_adr.size or np.any(m.wrap_type.numpy() == WrapType.SPOOL)):
    # tendon_force_adjoint's path walk takes one wrapped geom between two sites at a time.
    reasons += ("FORCE and TORQUE sensors with tendons wrapping spools or chains of geoms",)

  contact = sensor_type == SensorType.CONTACT
  history = bool(m.nhistory and np.any(m.sensor_history.numpy()[..., 0] > 0))
  return SensorFlags(
    reasons=reasons,
    force_torque=has(*_FORCE_SENSORS),
    touch=has(SensorType.TOUCH),
    actuator=has(*_ACTUATOR_SENSORS),
    geom_distance=has(SensorType.GEOMDIST, SensorType.GEOMNORMAL, SensorType.GEOMFROMTO),
    contact_data=bool(np.any(contact & ((intprm[:, 0] & ~_CONTACT_FOUND) != 0))),
    camprojection=has(SensorType.CAMPROJECTION),
    moving_cameras=bool(m.nsensor and m.ncam and np.any(m.cam_mode.numpy() != CamLightType.FIXED)),
    spatial_tendons=bool(m.ntendon and np.any(m.tendon_type.numpy() == TendonType.SPATIAL)),
    history=history,
  )


def model_reasons(m: Model) -> tuple[str, ...]:
  """Returns why the model's sensordata cannot be differentiated, cached per model."""
  return sensor_flags(m).reasons


@dataclasses.dataclass
class SensorContext:
  """Flags and workspace of the sensordata reverse, kept in BackwardContext.sensor_ctx.

  Attributes:
    flags: the model's sensor flags
    fresh: sensors' values before delay and interval                  (nworld, nsensordata)
    fresh_bar: cotangents of fresh                                     (nworld, nsensordata)
    contact_match: per contact sensor stage, keyed by its Model address field's name, the
      forward's match count, ids and criteria
    vertex_bar: flex vertex cotangents from potential energy sensors    (nworld, nflexvert, 3)
    tactile: tactile_adjoint.TactileContext, for models with tactile sensors
    cotangent: whether any sensordata cotangent is nonzero              (1,)
  """

  flags: SensorFlags
  fresh: wp.array | None
  fresh_bar: wp.array | None
  contact_match: dict[str, tuple[wp.array, wp.array, wp.array]]
  vertex_bar: wp.array | None
  tactile: tactile_adjoint.TactileContext | None
  cotangent: wp.array


def create_context(m: Model, d: Data) -> SensorContext | None:
  """Returns the workspace of the sensordata reverse, None for models without sensors."""
  if not m.nsensor:
    return None
  flags = sensor_flags(m)
  nworld, maxmatch = d.nworld, m.opt.contact_sensor_maxmatch
  fresh, fresh_bar = None, None
  if flags.history:
    fresh = wp.zeros((nworld, m.nsensordata), dtype=float)
    fresh_bar = wp.zeros((nworld, m.nsensordata), dtype=float)
  contact_match = {}
  if flags.contact_data:
    for name in _CONTACT_STAGES:
      adr = getattr(m, name)
      if adr.size:
        contact_match[name] = (
          wp.zeros((nworld, adr.size), dtype=int),
          wp.zeros((nworld, adr.size, maxmatch), dtype=int),
          wp.zeros((nworld, adr.size, maxmatch), dtype=float),
        )
  vertex_bar = None
  if m.sensor_e_potential and m.nflexedge:
    vertex_bar = wp.zeros((nworld, m.nflexvert), dtype=wp.vec3)
  return SensorContext(
    flags=flags,
    fresh=fresh,
    fresh_bar=fresh_bar,
    contact_match=contact_match,
    vertex_bar=vertex_bar,
    tactile=tactile_adjoint.create_context(m, d),
    cotangent=wp.zeros(1, dtype=wp.int32),
  )


@wp.func
def _object_local(
  # Model:
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  geom_bodyid: wp.array[int],
  geom_pos: wp.array2d[wp.vec3],
  geom_quat: wp.array2d[wp.quat],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  cam_bodyid: wp.array[int],
  cam_pos: wp.array2d[wp.vec3],
  cam_quat: wp.array2d[wp.quat],
  # In:
  worldid: int,
  objtype: int,
  objid: int,
):
  """Returns an object's body and its frame relative to that body's inertial frame."""
  bodyid = int(0)
  local_pos = wp.vec3(0.0)
  local_quat = wp.quat(1.0, 0.0, 0.0, 0.0)
  if objtype == ObjType.BODY:
    return objid, local_pos, local_quat
  if objtype == ObjType.XBODY:
    bodyid = objid
  elif objtype == ObjType.GEOM:
    bodyid = geom_bodyid[objid]
    local_pos = geom_pos[worldid % geom_pos.shape[0], objid]
    local_quat = geom_quat[worldid % geom_quat.shape[0], objid]
  elif objtype == ObjType.SITE:
    bodyid = site_bodyid[objid]
    local_pos = site_pos[worldid % site_pos.shape[0], objid]
    local_quat = site_quat[worldid % site_quat.shape[0], objid]
  elif objtype == ObjType.CAMERA:
    # A fixed camera; camera_adjoint reverses frames from moving cameras but for quaternions.
    bodyid = cam_bodyid[objid]
    local_pos = cam_pos[worldid % cam_pos.shape[0], objid]
    local_quat = cam_quat[worldid % cam_quat.shape[0], objid]
  else:
    return bodyid, local_pos, local_quat
  # The body frame is the inertial frame moved by -ipos and rotated by iquat^-1.
  inverse = math.quat_inv(body_iquat[worldid % body_iquat.shape[0], bodyid])
  offset = local_pos - body_ipos[worldid % body_ipos.shape[0], bodyid]
  return bodyid, math.rot_vec_quat(offset, inverse), math.mul_quat(inverse, local_quat)


@wp.func
def _object_attachment(
  # Model:
  geom_pos: wp.array2d[wp.vec3],
  geom_quat: wp.array2d[wp.quat],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  cam_pos: wp.array2d[wp.vec3],
  cam_quat: wp.array2d[wp.quat],
  # In:
  worldid: int,
  objtype: int,
  objid: int,
):
  """Returns whether _object_local places an object from its body frame, with that frame."""
  pos = wp.vec3(0.0)
  quat = wp.quat(1.0, 0.0, 0.0, 0.0)
  attached = True
  if objtype == ObjType.GEOM:
    pos = geom_pos[worldid % geom_pos.shape[0], objid]
    quat = geom_quat[worldid % geom_quat.shape[0], objid]
  elif objtype == ObjType.SITE:
    pos = site_pos[worldid % site_pos.shape[0], objid]
    quat = site_quat[worldid % site_quat.shape[0], objid]
  elif objtype == ObjType.CAMERA:
    pos = cam_pos[worldid % cam_pos.shape[0], objid]
    quat = cam_quat[worldid % cam_quat.shape[0], objid]
  elif objtype != ObjType.XBODY:
    attached = False
  return attached, pos, quat


@wp.func
def _sensor_frame_contract(ipos: wp.vec3, iquat: wp.quat, pos: wp.vec3, quat: wp.quat, pos_bar: wp.vec3, quat_bar: wp.quat):
  return model_adjoint.local_frame_contract(ipos, iquat, pos, quat, pos_bar, quat_bar)


@wp.func
def _velocity_at(velocity: wp.spatial_vector, offset: wp.vec3) -> wp.vec3:
  """Returns the linear part of a com-based spatial velocity at an offset from the COM."""
  return wp.spatial_bottom(velocity) - wp.cross(offset, wp.spatial_top(velocity))


@wp.func
def _sensor_contract(
  # In:
  kind: int,
  has_ref: bool,
  pos: wp.vec3,
  quat: wp.quat,
  ref_pos: wp.vec3,
  ref_quat: wp.quat,
  local_pos: wp.vec3,
  local_quat: wp.quat,
  ref_local_pos: wp.vec3,
  ref_local_quat: wp.quat,
  com: wp.vec3,
  ref_com: wp.vec3,
  velocity: wp.spatial_vector,
  ref_velocity: wp.spatial_vector,
  acceleration: wp.spatial_vector,
  internal: wp.spatial_vector,
  sensor_bar: wp.vec4,
  field: wp.vec3,
):
  """Contracts a sensor computed as in sensor.py with its cotangent.

  pos and quat are the body's inertial frame; local_pos and local_quat place the object in it.
  """
  # Unannotated return: Warp 1.19 seeds wp.grad of a `-> float` function with an undefined cast.
  obj_pos = pos + math.rot_vec_quat(local_pos, quat)
  obj_quat = math.mul_quat(quat, local_quat)
  obj_rotT = wp.transpose(math.quat_to_mat(obj_quat))
  frame_pos = ref_pos + math.rot_vec_quat(ref_local_pos, ref_quat)
  frame_quat = math.mul_quat(ref_quat, ref_local_quat)
  frame_rotT = wp.transpose(math.quat_to_mat(frame_quat))
  value = wp.vec4(0.0)
  if kind == SensorType.FRAMEPOS:
    v = obj_pos
    if has_ref:
      v = frame_rotT @ (obj_pos - frame_pos)
    value = wp.vec4(v[0], v[1], v[2], 0.0)
  elif kind == SensorType.FRAMEXAXIS or kind == SensorType.FRAMEYAXIS or kind == SensorType.FRAMEZAXIS:
    axis = int(0)
    if kind == SensorType.FRAMEYAXIS:
      axis = 1
    elif kind == SensorType.FRAMEZAXIS:
      axis = 2
    v = wp.vec3(obj_rotT[axis, 0], obj_rotT[axis, 1], obj_rotT[axis, 2])
    if has_ref:
      v = frame_rotT @ v
    value = wp.vec4(v[0], v[1], v[2], 0.0)
  elif kind == SensorType.FRAMEQUAT:
    q = obj_quat
    if has_ref:
      q = math.mul_quat(math.quat_inv(frame_quat), obj_quat)
    value = wp.vec4(q[0], q[1], q[2], q[3])
  elif kind == SensorType.FRAMELINVEL:
    v = _velocity_at(velocity, obj_pos - com)
    if has_ref:
      ref_ang = wp.spatial_top(ref_velocity)
      v = frame_rotT @ (v - _velocity_at(ref_velocity, frame_pos - ref_com) + wp.cross(obj_pos - frame_pos, ref_ang))
    value = wp.vec4(v[0], v[1], v[2], 0.0)
  elif kind == SensorType.FRAMEANGVEL:
    v = wp.spatial_top(velocity)
    if has_ref:
      v = frame_rotT @ (v - wp.spatial_top(ref_velocity))
    value = wp.vec4(v[0], v[1], v[2], 0.0)
  elif kind == SensorType.GYRO:
    v = obj_rotT @ wp.spatial_top(velocity)
    value = wp.vec4(v[0], v[1], v[2], 0.0)
  elif kind == SensorType.VELOCIMETER:
    v = obj_rotT @ _velocity_at(velocity, obj_pos - com)
    value = wp.vec4(v[0], v[1], v[2], 0.0)
  elif kind == SensorType.ACCELEROMETER:
    offset = obj_pos - com
    ang = obj_rotT @ wp.spatial_top(velocity)
    lin = obj_rotT @ _velocity_at(velocity, offset)
    v = obj_rotT @ _velocity_at(acceleration, offset) + wp.cross(ang, lin)
    value = wp.vec4(v[0], v[1], v[2], 0.0)
  elif kind == SensorType.FRAMELINACC:
    offset = obj_pos - com
    v = _velocity_at(acceleration, offset) + wp.cross(wp.spatial_top(velocity), _velocity_at(velocity, offset))
    value = wp.vec4(v[0], v[1], v[2], 0.0)
  elif kind == SensorType.FRAMEANGACC:
    v = wp.spatial_top(acceleration)
    value = wp.vec4(v[0], v[1], v[2], 0.0)
  elif kind == SensorType.FORCE:
    v = obj_rotT @ wp.spatial_bottom(internal)
    value = wp.vec4(v[0], v[1], v[2], 0.0)
  elif kind == SensorType.TORQUE:
    v = obj_rotT @ (wp.spatial_top(internal) - wp.cross(obj_pos - com, wp.spatial_bottom(internal)))
    value = wp.vec4(v[0], v[1], v[2], 0.0)
  elif kind == SensorType.MAGNETOMETER:
    v = obj_rotT @ field
    value = wp.vec4(v[0], v[1], v[2], 0.0)
  return wp.dot(value, sensor_bar)


@wp.func
def _subtree_contract(
  # In:
  kind: int,
  pos: wp.vec3,
  quat: wp.quat,
  root_com: wp.vec3,
  velocity: wp.spatial_vector,
  com: wp.vec3,
  mass: float,
  inertia: wp.vec3,
  inv_mass: float,
  sensor_bar: wp.vec3,
):
  """Contracts one body's share of a subtree sensor, as in smooth.subtree_vel, with its cotangent.

  pos and quat are the body's inertial frame, root_com its tree's COM, com the subtree COM and
  inv_mass the inverse subtree mass.
  """
  value = mass * inv_mass * pos
  if kind != SensorType.SUBTREECOM:
    ang = wp.spatial_top(velocity)
    momentum = mass * (wp.spatial_bottom(velocity) - wp.cross(pos - root_com, ang))
    value = momentum * inv_mass
    if kind == SensorType.SUBTREEANGMOM:
      rot = math.quat_to_mat(quat)
      value = rot @ wp.cw_mul(inertia, wp.transpose(rot) @ ang) + wp.cross(pos - com, momentum)
  return wp.dot(value, sensor_bar)


@wp.func
def _ball_quat_contract(quat: wp.quat, sensor_bar: wp.vec4):
  q = wp.normalize(quat)
  return wp.dot(wp.vec4(q[0], q[1], q[2], q[3]), sensor_bar)


@wp.kernel
def _sensor_vjp(
  # Model:
  opt_magnetic: wp.array[wp.vec3],
  body_rootid: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  body_mass: wp.array2d[float],
  body_subtreemass: wp.array2d[float],
  body_inertia: wp.array2d[wp.vec3],
  jnt_qposadr: wp.array[int],
  jnt_dofadr: wp.array[int],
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
  ten_J_rownnz: wp.array[int],
  ten_J_rowadr: wp.array[int],
  ten_J_colind: wp.array[int],
  actuator_trntype: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  sensor_type: wp.array[int],
  sensor_datatype: wp.array[int],
  sensor_objtype: wp.array[int],
  sensor_objid: wp.array[int],
  sensor_reftype: wp.array[int],
  sensor_refid: wp.array[int],
  sensor_dim: wp.array[int],
  sensor_adr: wp.array[int],
  sensor_cutoff: wp.array[float],
  body_subtreenum: wp.array[int],
  # Data in:
  qpos_in: wp.array2d[float],
  qvel_in: wp.array2d[float],
  sensordata_in: wp.array2d[float],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  ten_J_in: wp.array2d[float],
  cvel_in: wp.array2d[wp.spatial_vector],
  cacc_in: wp.array2d[wp.spatial_vector],
  cfrc_int_in: wp.array2d[wp.spatial_vector],
  # In:
  sensordata_bar: wp.array2d[float],
  # Out:
  adj_qpos_out: wp.array2d[float],
  adj_qvel_out: wp.array2d[float],
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  adj_cacc_out: wp.array2d[wp.spatial_vector],
  adj_cfrc_int_out: wp.array2d[wp.spatial_vector],
  res_ten_length_out: wp.array2d[float],
  res_ten_J_out: wp.array2d[float],
  adj_actuator_length_out: wp.array2d[float],
  adj_actuator_velocity_out: wp.array2d[float],
  adj_actuator_force_out: wp.array2d[float],
  adj_qfrc_actuator_out: wp.array2d[float],
  res_body_mass_out: wp.array2d[float],
  res_body_inertia_out: wp.array2d[wp.vec3],
  body_ipos_grad_out: wp.array2d[wp.vec3],
  body_iquat_grad_out: wp.array2d[wp.quat],
):
  worldid, sensorid = wp.tid()
  stype = sensor_type[sensorid]
  adr = sensor_adr[sensorid]
  dim = sensor_dim[sensorid]
  cutoff = sensor_cutoff[sensorid]
  datatype = sensor_datatype[sensorid]

  # Saturated components of a clipped sensor are constant.
  sensor_bar = wp.vec4(0.0)
  for i in range(wp.min(dim, 4)):
    bar = sensordata_bar[worldid, adr + i]
    if sensor.cutoff_clamped(sensordata_in[worldid, adr + i], cutoff, datatype):
      bar = 0.0
    sensor_bar[i] = bar

  objid = sensor_objid[sensorid]
  if stype == SensorType.JOINTPOS:
    wp.atomic_add(adj_qpos_out, worldid, jnt_qposadr[objid], sensor_bar[0])  # kernel_analyzer: ignore[atomic]
    return
  if stype == SensorType.JOINTVEL:
    wp.atomic_add(adj_qvel_out, worldid, jnt_dofadr[objid], sensor_bar[0])  # kernel_analyzer: ignore[atomic]
    return
  # Actuator sensors pass their cotangents to the actuator reverse.
  if stype == SensorType.ACTUATORPOS:
    wp.atomic_add(adj_actuator_length_out, worldid, objid, sensor_bar[0])  # kernel_analyzer: ignore[atomic]
    return
  if stype == SensorType.ACTUATORVEL:
    wp.atomic_add(adj_actuator_velocity_out, worldid, objid, sensor_bar[0])  # kernel_analyzer: ignore[atomic]
    return
  if stype == SensorType.ACTUATORFRC:
    wp.atomic_add(adj_actuator_force_out, worldid, objid, sensor_bar[0])  # kernel_analyzer: ignore[atomic]
    return
  if stype == SensorType.JOINTACTFRC:
    wp.atomic_add(adj_qfrc_actuator_out, worldid, jnt_dofadr[objid], sensor_bar[0])  # kernel_analyzer: ignore[atomic]
    return
  if stype == SensorType.TENDONACTFRC:
    # The sum of the forces of the tendon's actuators.
    for uid in range(actuator_trntype.shape[0]):
      if actuator_trntype[uid] == TrnType.TENDON and actuator_trnid[uid][0] == objid:
        wp.atomic_add(adj_actuator_force_out, worldid, uid, sensor_bar[0])  # kernel_analyzer: ignore[atomic]
    return
  if stype == SensorType.BALLQUAT:
    adr = jnt_qposadr[objid]
    quat = wp.quat(qpos_in[worldid, adr], qpos_in[worldid, adr + 1], qpos_in[worldid, adr + 2], qpos_in[worldid, adr + 3])
    quat_bar = wp.grad(_ball_quat_contract)(quat, sensor_bar)[0]
    for i in range(4):
      wp.atomic_add(adj_qpos_out, worldid, adr + i, quat_bar[i])  # kernel_analyzer: ignore[atomic]
    return
  if stype == SensorType.BALLANGVEL:
    for i in range(3):
      wp.atomic_add(adj_qvel_out, worldid, jnt_dofadr[objid] + i, sensor_bar[i])  # kernel_analyzer: ignore[atomic]
    return
  if stype == SensorType.TENDONPOS:
    # Residual buffers enter input gradients with a minus sign.
    wp.atomic_sub(res_ten_length_out, worldid, objid, sensor_bar[0])  # kernel_analyzer: ignore[atomic]
    return
  if stype == SensorType.TENDONVEL:
    # ten_velocity = ten_J @ qvel
    rowadr = ten_J_rowadr[objid]
    for k in range(ten_J_rownnz[objid]):
      dofid = ten_J_colind[rowadr + k]
      wp.atomic_add(
        adj_qvel_out, worldid, dofid, sensor_bar[0] * ten_J_in[worldid, rowadr + k]
      )  # kernel_analyzer: ignore[atomic]
      wp.atomic_sub(
        res_ten_J_out, worldid, rowadr + k, sensor_bar[0] * qvel_in[worldid, dofid]
      )  # kernel_analyzer: ignore[atomic]
    return
  if stype == SensorType.SUBTREECOM or stype == SensorType.SUBTREELINVEL or stype == SensorType.SUBTREEANGMOM:
    subtreemass = body_subtreemass[worldid % body_subtreemass.shape[0], objid]
    inv_mass = 1.0 / wp.max(MJ_MINVAL, subtreemass)
    com = subtree_com_in[worldid, objid]
    bar3 = wp.vec3(sensor_bar[0], sensor_bar[1], sensor_bar[2])
    if stype == SensorType.SUBTREECOM and subtreemass < MJ_MINVAL:
      # A massless subtree's COM is its body's inertial frame (smooth._subtree_com).
      wp.atomic_add(adj_xipos_out, worldid, objid, bar3)  # kernel_analyzer: ignore[atomic]
      return
    com_bar = wp.vec3(0.0)
    end = objid + body_subtreenum[objid]
    for j in range(objid, end):
      mass = body_mass[worldid % body_mass.shape[0], j]
      rootj = body_rootid[j]
      subtree_grads = wp.grad(_subtree_contract)(
        stype,
        xipos_in[worldid, j],
        xiquat_in[worldid, j],
        subtree_com_in[worldid, rootj],
        cvel_in[worldid, j],
        com,
        mass,
        body_inertia[worldid % body_inertia.shape[0], j],
        inv_mass,
        bar3,
      )
      wp.atomic_add(adj_xipos_out, worldid, j, subtree_grads[1])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_xiquat_out, worldid, j, subtree_grads[2])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_subtree_com_out, worldid, rootj, subtree_grads[3])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_cvel_out, worldid, j, subtree_grads[4])  # kernel_analyzer: ignore[atomic]
      com_bar += subtree_grads[5]
      if res_body_mass_out:
        wp.atomic_add(
          res_body_mass_out, worldid % res_body_mass_out.shape[0], j, subtree_grads[6]
        )  # kernel_analyzer: ignore[atomic]
      if res_body_inertia_out:
        wp.atomic_add(
          res_body_inertia_out, worldid % res_body_inertia_out.shape[0], j, subtree_grads[7]
        )  # kernel_analyzer: ignore[atomic]
    # The subtree COM is the subtree's mass-weighted body COMs over its fixed subtree mass.
    for j in range(objid, end):
      weight = body_mass[worldid % body_mass.shape[0], j] * inv_mass
      wp.atomic_add(adj_xipos_out, worldid, j, weight * com_bar)  # kernel_analyzer: ignore[atomic]
      if res_body_mass_out:
        wp.atomic_add(
          res_body_mass_out, worldid % res_body_mass_out.shape[0], j, inv_mass * wp.dot(xipos_in[worldid, j], com_bar)
        )  # kernel_analyzer: ignore[atomic]
    return
  if not (
    stype == SensorType.FRAMEPOS
    or stype == SensorType.FRAMEXAXIS
    or stype == SensorType.FRAMEYAXIS
    or stype == SensorType.FRAMEZAXIS
    or stype == SensorType.FRAMEQUAT
    or stype == SensorType.FRAMELINVEL
    or stype == SensorType.FRAMEANGVEL
    or stype == SensorType.GYRO
    or stype == SensorType.VELOCIMETER
    or stype == SensorType.ACCELEROMETER
    or stype == SensorType.FRAMELINACC
    or stype == SensorType.FRAMEANGACC
    or stype == SensorType.FORCE
    or stype == SensorType.TORQUE
    or stype == SensorType.MAGNETOMETER
  ):
    return
  refid = sensor_refid[sensorid]
  if camera_adjoint.moving_camera_frame(
    cam_mode, cam_targetbodyid, stype, sensor_objtype[sensorid], objid, sensor_reftype[sensorid], refid
  ):
    return

  body, local_pos, local_quat = _object_local(
    body_ipos,
    body_iquat,
    geom_bodyid,
    geom_pos,
    geom_quat,
    site_bodyid,
    site_pos,
    site_quat,
    cam_bodyid,
    cam_pos,
    cam_quat,
    worldid,
    sensor_objtype[sensorid],
    objid,
  )
  # Frame accelerations have no reference frame in sensor.py.
  has_ref = refid >= 0 and stype != SensorType.FRAMELINACC and stype != SensorType.FRAMEANGACC
  ref_body, ref_local_pos, ref_local_quat = int(0), wp.vec3(0.0), wp.quat(1.0, 0.0, 0.0, 0.0)
  if has_ref:
    ref_body, ref_local_pos, ref_local_quat = _object_local(
      body_ipos,
      body_iquat,
      geom_bodyid,
      geom_pos,
      geom_quat,
      site_bodyid,
      site_pos,
      site_quat,
      cam_bodyid,
      cam_pos,
      cam_quat,
      worldid,
      sensor_reftype[sensorid],
      refid,
    )
  root, ref_root = body_rootid[body], body_rootid[ref_body]
  grads = wp.grad(_sensor_contract)(
    stype,
    has_ref,
    xipos_in[worldid, body],
    xiquat_in[worldid, body],
    xipos_in[worldid, ref_body],
    xiquat_in[worldid, ref_body],
    local_pos,
    local_quat,
    ref_local_pos,
    ref_local_quat,
    subtree_com_in[worldid, root],
    subtree_com_in[worldid, ref_root],
    cvel_in[worldid, body],
    cvel_in[worldid, ref_body],
    cacc_in[worldid, body],
    cfrc_int_in[worldid, body],
    sensor_bar,
    opt_magnetic[worldid % opt_magnetic.shape[0]],
  )
  wp.atomic_add(adj_xipos_out, worldid, body, grads[2])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xiquat_out, worldid, body, grads[3])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_subtree_com_out, worldid, root, grads[10])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_cvel_out, worldid, body, grads[12])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_cacc_out, worldid, body, grads[14])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_cfrc_int_out, worldid, body, grads[15])  # kernel_analyzer: ignore[atomic]
  if has_ref:
    wp.atomic_add(adj_xipos_out, worldid, ref_body, grads[4])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_xiquat_out, worldid, ref_body, grads[5])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_subtree_com_out, worldid, ref_root, grads[11])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_cvel_out, worldid, ref_body, grads[13])  # kernel_analyzer: ignore[atomic]
  if body_ipos_grad_out or body_iquat_grad_out:
    # Attached objects sit at their body frame, placed from the inertial frame by ipos and iquat.
    attached, pos, quat = _object_attachment(
      geom_pos, geom_quat, site_pos, site_quat, cam_pos, cam_quat, worldid, sensor_objtype[sensorid], objid
    )
    if attached:
      _sensor_body_frame_vjp(
        body_ipos, body_iquat, worldid, body, pos, quat, grads[6], grads[7], body_ipos_grad_out, body_iquat_grad_out
      )
    if has_ref:
      attached, pos, quat = _object_attachment(
        geom_pos, geom_quat, site_pos, site_quat, cam_pos, cam_quat, worldid, sensor_reftype[sensorid], refid
      )
      if attached:
        _sensor_body_frame_vjp(
          body_ipos, body_iquat, worldid, ref_body, pos, quat, grads[8], grads[9], body_ipos_grad_out, body_iquat_grad_out
        )


@wp.kernel
def _cacc_vjp(
  # Model:
  dof_bodyid: wp.array[int],
  body_subtreenum: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  cdof_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  # In:
  adj_cacc: wp.array2d[wp.spatial_vector],
  # Out:
  adj_qvel_out: wp.array2d[float],
  adj_qacc_out: wp.array2d[float],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_cdof_dot_out: wp.array2d[wp.spatial_vector],
):
  """Reverses cacc[b] = cacc[parent] + sum over b's dofs of cdof_dot * qvel + cdof * qacc."""
  worldid, dofid = wp.tid()
  body = dof_bodyid[dofid]
  # A dof moves the accelerations of its body's subtree.
  subtree_bar = wp.spatial_vector()
  for child in range(body, body + body_subtreenum[body]):
    subtree_bar += adj_cacc[worldid, child]
  adj_qvel_out[worldid, dofid] += wp.dot(cdof_dot_in[worldid, dofid], subtree_bar)
  adj_qacc_out[worldid, dofid] += wp.dot(cdof_in[worldid, dofid], subtree_bar)
  adj_cdof_out[worldid, dofid] += qacc_in[worldid, dofid] * subtree_bar
  adj_cdof_dot_out[worldid, dofid] += qvel_in[worldid, dofid] * subtree_bar


@wp.kernel
def _limit_sensor_vjp(
  # Model:
  jnt_type: wp.array[int],
  jnt_qposadr: wp.array[int],
  jnt_dofadr: wp.array[int],
  ten_J_rownnz: wp.array[int],
  ten_J_rowadr: wp.array[int],
  ten_J_colind: wp.array[int],
  tendon_range: wp.array2d[wp.vec2],
  sensor_type: wp.array[int],
  sensor_datatype: wp.array[int],
  sensor_objid: wp.array[int],
  sensor_adr: wp.array[int],
  sensor_cutoff: wp.array[float],
  is_sparse: bool,
  # Data in:
  ne_in: wp.array[int],
  nf_in: wp.array[int],
  nl_in: wp.array[int],
  qpos_in: wp.array2d[float],
  qvel_in: wp.array2d[float],
  sensordata_in: wp.array2d[float],
  ten_length_in: wp.array2d[float],
  efc_type_in: wp.array2d[int],
  efc_id_in: wp.array2d[int],
  efc_J_rownnz_in: wp.array2d[int],
  efc_J_rowadr_in: wp.array2d[int],
  efc_J_colind_in: wp.array3d[int],
  efc_J_in: wp.array3d[float],
  efc_pos_in: wp.array2d[float],
  # In:
  sensordata_bar: wp.array2d[float],
  # Out:
  adj_dof_out: wp.array2d[float],
  adj_qvel_out: wp.array2d[float],
  res_ten_J_out: wp.array2d[float],
):
  """Joint and tendon limit position and velocity sensors: efc_pos - margin and efc_vel = J @ qvel.

  A limit row's efc_J is the derivative of its position, so the position cotangent goes to the
  DOFs along it. A spatial tendon's row is +-ten_J, whose qpos dependence the velocity adds.
  """
  worldid, sensorid = wp.tid()
  stype = sensor_type[sensorid]
  joint = stype == SensorType.JOINTLIMITPOS or stype == SensorType.JOINTLIMITVEL
  position = stype == SensorType.JOINTLIMITPOS or stype == SensorType.TENDONLIMITPOS
  if not (joint or position or stype == SensorType.TENDONLIMITVEL):
    return
  adr = sensor_adr[sensorid]
  bar = sensordata_bar[worldid, adr]
  cutoff = sensor_cutoff[sensorid]
  if sensor.cutoff_clamped(sensordata_in[worldid, adr], cutoff, sensor_datatype[sensorid]):
    return
  if bar == 0.0:
    return
  objid = sensor_objid[sensorid]
  limit_type = wp.where(joint, int(ConstraintType.LIMIT_JOINT), int(ConstraintType.LIMIT_TENDON))
  # The first row of the object's limit: the lower limit when both sides are active.
  begin = ne_in[worldid] + nf_in[worldid]
  row = int(-1)
  for r in range(begin, begin + nl_in[worldid]):
    if row < 0 and efc_type_in[worldid, r] == limit_type and efc_id_in[worldid, r] == objid:
      row = r
  if row < 0:
    return  # an inactive limit reads zero
  if is_sparse:
    rowadr = efc_J_rowadr_in[worldid, row]
    for k in range(efc_J_rownnz_in[worldid, row]):
      dofid = efc_J_colind_in[worldid, 0, rowadr + k]
      jac = efc_J_in[worldid, 0, rowadr + k]
      if position:
        wp.atomic_add(adj_dof_out, worldid, dofid, bar * jac)  # kernel_analyzer: ignore[atomic]
      else:
        wp.atomic_add(adj_qvel_out, worldid, dofid, bar * jac)  # kernel_analyzer: ignore[atomic]
  else:
    for dofid in range(efc_J_in.shape[2]):
      jac = efc_J_in[worldid, row, dofid]
      if jac != 0.0:
        if position:
          wp.atomic_add(adj_dof_out, worldid, dofid, bar * jac)  # kernel_analyzer: ignore[atomic]
        else:
          wp.atomic_add(adj_qvel_out, worldid, dofid, bar * jac)  # kernel_analyzer: ignore[atomic]
  if stype == SensorType.JOINTLIMITVEL and jnt_type[objid] == JointType.BALL:
    # A ball limit's row is minus its rotation axis, which turns with the joint.
    qadr, dadr = jnt_qposadr[objid], jnt_dofadr[objid]
    quat = wp.quat(qpos_in[worldid, qadr], qpos_in[worldid, qadr + 1], qpos_in[worldid, qadr + 2], qpos_in[worldid, qadr + 3])
    axis_bar = bar * wp.vec3(qvel_in[worldid, dadr], qvel_in[worldid, dadr + 1], qvel_in[worldid, dadr + 2])
    rotation_grad = wp.grad(constraint_adjoint._ball_jacobian_contract)(wp.vec3(), quat, axis_bar)[0]
    for i in range(3):
      wp.atomic_add(adj_dof_out, worldid, dadr + i, rotation_grad[i])  # kernel_analyzer: ignore[atomic]
  if stype == SensorType.TENDONLIMITVEL:
    # efc_J = side * ten_J, with the side the limit whose distance efc_pos holds.
    length = ten_length_in[worldid, objid]
    bounds = tendon_range[worldid % tendon_range.shape[0], objid]
    pos = efc_pos_in[worldid, row]
    side = wp.where(wp.abs(pos - (length - bounds[0])) <= wp.abs(pos - (bounds[1] - length)), 1.0, -1.0)
    tenadr = ten_J_rowadr[objid]
    for k in range(ten_J_rownnz[objid]):
      dofid = ten_J_colind[tenadr + k]
      wp.atomic_sub(res_ten_J_out, worldid, tenadr + k, side * bar * qvel_in[worldid, dofid])  # kernel_analyzer: ignore[atomic]


@wp.kernel
def _energy_sensor_bar(
  # Model:
  sensor_type: wp.array[int],
  sensor_datatype: wp.array[int],
  sensor_adr: wp.array[int],
  sensor_cutoff: wp.array[float],
  # Data in:
  sensordata_in: wp.array2d[float],
  # In:
  sensordata_bar: wp.array2d[float],
  # Out:
  energy_bar_out: wp.array[wp.vec2],
):
  """Sums the cotangents of the potential and kinetic energy sensors."""
  worldid, sensorid = wp.tid()
  stype = sensor_type[sensorid]
  if stype != SensorType.E_POTENTIAL and stype != SensorType.E_KINETIC:
    return
  adr = sensor_adr[sensorid]
  cutoff = sensor_cutoff[sensorid]
  if sensor.cutoff_clamped(sensordata_in[worldid, adr], cutoff, sensor_datatype[sensorid]):
    return
  bar = sensordata_bar[worldid, adr]
  if stype == SensorType.E_POTENTIAL:
    wp.atomic_add(energy_bar_out, worldid, wp.vec2(bar, 0.0))  # kernel_analyzer: ignore[atomic]
  else:
    wp.atomic_add(energy_bar_out, worldid, wp.vec2(0.0, bar))  # kernel_analyzer: ignore[atomic]


@wp.func
def _body_kinetic(mass: float, inertia: wp.vec3, orientation: wp.quat, offset: wp.vec3, velocity: wp.spatial_vector):
  # 0.5 cvel' cinert cvel: summed over bodies, with the armature terms, 0.5 qvel' M qvel.
  cinert = smooth.inert_com(mass, inertia, math.quat_to_mat(orientation), offset)
  return 0.5 * wp.dot(velocity, math.inert_vec(cinert, velocity))


@wp.func
def _spring_slope(stiffness: float, poly: wp.vec2, x: float) -> float:
  """Returns d/dx of util_misc.poly_potential, x^2 (k/2 + p0 x/3 + p1 x^2/4), divided by x."""
  return stiffness + poly[0] * x + poly[1] * x * x


@wp.kernel
def _energy_body_vjp(
  # Model:
  opt_gravity: wp.array[wp.vec3],
  body_rootid: wp.array[int],
  body_mass: wp.array2d[float],
  body_inertia: wp.array2d[wp.vec3],
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cvel_in: wp.array2d[wp.spatial_vector],
  # In:
  gravity_on: bool,
  energy_bar: wp.array[wp.vec2],
  # Out:
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  res_body_mass_out: wp.array2d[float],
  res_body_inertia_out: wp.array2d[wp.vec3],
):
  """A body's gravitational potential -mass g . xipos and kinetic energy 0.5 cvel' cinert cvel."""
  worldid, bodyid = wp.tid()
  if bodyid == 0:
    return
  bar = energy_bar[worldid]
  mass = body_mass[worldid % body_mass.shape[0], bodyid]
  if gravity_on and bar[0] != 0.0:
    gravity = opt_gravity[worldid % opt_gravity.shape[0]]
    wp.atomic_sub(adj_xipos_out, worldid, bodyid, bar[0] * mass * gravity)  # kernel_analyzer: ignore[atomic]
    if res_body_mass_out:
      wp.atomic_sub(
        res_body_mass_out, worldid % res_body_mass_out.shape[0], bodyid, bar[0] * wp.dot(gravity, xipos_in[worldid, bodyid])
      )  # kernel_analyzer: ignore[atomic]
  if bar[1] == 0.0:
    return
  root = body_rootid[bodyid]
  grads = wp.grad(_body_kinetic)(
    mass,
    body_inertia[worldid % body_inertia.shape[0], bodyid],
    xiquat_in[worldid, bodyid],
    xipos_in[worldid, bodyid] - subtree_com_in[worldid, root],
    cvel_in[worldid, bodyid],
  )
  wp.atomic_add(adj_xiquat_out, worldid, bodyid, bar[1] * grads[2])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xipos_out, worldid, bodyid, bar[1] * grads[3])  # kernel_analyzer: ignore[atomic]
  wp.atomic_sub(adj_subtree_com_out, worldid, root, bar[1] * grads[3])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_cvel_out, worldid, bodyid, bar[1] * grads[4])  # kernel_analyzer: ignore[atomic]
  if res_body_mass_out:
    wp.atomic_add(
      res_body_mass_out, worldid % res_body_mass_out.shape[0], bodyid, bar[1] * grads[0]
    )  # kernel_analyzer: ignore[atomic]
  if res_body_inertia_out:
    wp.atomic_add(
      res_body_inertia_out, worldid % res_body_inertia_out.shape[0], bodyid, bar[1] * grads[1]
    )  # kernel_analyzer: ignore[atomic]


@wp.func
def _rotation_potential(quat: wp.quat, reference: wp.quat, stiffness: float, poly: wp.vec2):
  rotation = math.quat_sub(wp.normalize(quat), reference)
  return util_misc.poly_potential(stiffness, poly, wp.length(rotation), 0)


@wp.kernel
def _energy_joint_vjp(
  # Model:
  qpos_spring: wp.array2d[float],
  jnt_type: wp.array[int],
  jnt_qposadr: wp.array[int],
  jnt_dofadr: wp.array[int],
  jnt_actuatorid: wp.array[int],
  jnt_plasticadr: wp.array[int],
  jnt_stiffness: wp.array2d[float],
  jnt_stiffnesspoly: wp.array2d[wp.vec2],
  dof_jntid: wp.array[int],
  dof_armature: wp.array2d[float],
  actuator_trntype: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  actuator_armature: wp.array2d[float],
  actuator_gear: wp.array2d[wp.spatial_vector],
  # Data in:
  qpos_in: wp.array2d[float],
  qvel_in: wp.array2d[float],
  plastic_in: wp.array2d[float],
  # In:
  spring_on: bool,
  energy_bar: wp.array[wp.vec2],
  # Out:
  adj_dof_out: wp.array2d[float],
  adj_qvel_out: wp.array2d[float],
  adj_plastic_out: wp.array2d[float],
):
  """A joint's spring potential, as in sensor._energy_pos_passive_joint, and armature energy.

  A ball rotation's spring potential depends on v = quat_sub(quat, quat_spring), whose derivative
  over the joint's local angular DOFs satisfies v' dv/dw = v', so the DOF gradient is slope * v.
  A plastic joint's reference, for free joints too, is its plastic state.
  """
  worldid, jntid = wp.tid()
  bar = energy_bar[worldid]
  jnttype = jnt_type[jntid]
  qadr = jnt_qposadr[jntid]
  dadr = jnt_dofadr[jntid]
  ndof = int(1)
  if jnttype == JointType.FREE:
    ndof = 6
  elif jnttype == JointType.BALL:
    ndof = 3
  if bar[1] != 0.0:
    for i in range(ndof):
      armature = util_misc.dof_armature_total(
        jnt_actuatorid,
        dof_jntid,
        dof_armature,
        actuator_trntype,
        actuator_trnid,
        actuator_armature,
        actuator_gear,
        worldid,
        dadr + i,
      )
      adj_qvel_out[worldid, dadr + i] += bar[1] * armature * qvel_in[worldid, dadr + i]
  stiffness = jnt_stiffness[worldid % jnt_stiffness.shape[0], jntid]
  poly = jnt_stiffnesspoly[worldid % jnt_stiffnesspoly.shape[0], jntid]
  if not spring_on or bar[0] == 0.0 or (stiffness == 0.0 and poly[0] == 0.0 and poly[1] == 0.0):
    return
  springid = worldid % qpos_spring.shape[0]
  padr = jnt_plasticadr[jntid]
  # The reference's address in qpos_spring or, for plastic joints, in plastic.
  radr = wp.where(padr >= 0, padr, qadr)
  if jnttype == JointType.SLIDE or jnttype == JointType.HINGE:
    reference = qpos_spring[springid, qadr]
    if padr >= 0:
      reference = plastic_in[worldid, padr]
    x = qpos_in[worldid, qadr] - reference
    grad_scalar = bar[0] * _spring_slope(stiffness, poly, x) * x
    adj_dof_out[worldid, dadr] += grad_scalar
    if padr >= 0:
      adj_plastic_out[worldid, padr] -= grad_scalar
    return
  if jnttype == JointType.FREE:
    reference_pos = wp.vec3(qpos_spring[springid, qadr], qpos_spring[springid, qadr + 1], qpos_spring[springid, qadr + 2])
    if padr >= 0:
      reference_pos = wp.vec3(plastic_in[worldid, padr], plastic_in[worldid, padr + 1], plastic_in[worldid, padr + 2])
    offset = wp.vec3(qpos_in[worldid, qadr], qpos_in[worldid, qadr + 1], qpos_in[worldid, qadr + 2]) - reference_pos
    grad = bar[0] * _spring_slope(stiffness, poly, wp.length(offset)) * offset
    for i in range(3):
      adj_dof_out[worldid, dadr + i] += grad[i]
      if padr >= 0:
        adj_plastic_out[worldid, padr + i] -= grad[i]
    qadr += 3
    dadr += 3
    radr += 3
  raw = wp.quat(qpos_in[worldid, qadr], qpos_in[worldid, qadr + 1], qpos_in[worldid, qadr + 2], qpos_in[worldid, qadr + 3])
  quat_spring = wp.quat(
    qpos_spring[springid, qadr],
    qpos_spring[springid, qadr + 1],
    qpos_spring[springid, qadr + 2],
    qpos_spring[springid, qadr + 3],
  )
  if padr >= 0:
    quat_spring = wp.quat(
      plastic_in[worldid, radr], plastic_in[worldid, radr + 1], plastic_in[worldid, radr + 2], plastic_in[worldid, radr + 3]
    )
  rotation = math.quat_sub(wp.normalize(raw), quat_spring)
  rotation_grad = bar[0] * _spring_slope(stiffness, poly, wp.length(rotation)) * rotation
  for i in range(3):
    adj_dof_out[worldid, dadr + i] += rotation_grad[i]
  if padr >= 0:
    reference_bar = bar[0] * wp.grad(_rotation_potential)(raw, quat_spring, stiffness, poly)[1]
    for i in range(4):
      adj_plastic_out[worldid, radr + i] += reference_bar[i]


@wp.kernel
def _energy_flexedge_vjp(
  # Model:
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edge: wp.array[wp.vec2i],
  flexedge_length0: wp.array[float],
  flex_edgestiffness: wp.array[float],
  flexedge_rigid: wp.array[bool],
  flex_edgeflexid: wp.array[int],
  # Data in:
  flexvert_xpos_in: wp.array2d[wp.vec3],
  # In:
  spring_on: bool,
  energy_bar: wp.array[wp.vec2],
  # Out:
  vertex_bar_out: wp.array2d[wp.vec3],
  flex_edgestiffness_grad_out: wp.array[float],
  flexedge_length0_grad_out: wp.array[float],
):
  """An edge spring's potential 0.5 k (length0 - length)^2 (sensor._energy_pos_passive_flex)."""
  worldid, edgeid = wp.tid()
  bar = energy_bar[worldid][0]
  if not spring_on or bar == 0.0 or flexedge_rigid[edgeid]:
    return
  f = flex_edgeflexid[edgeid]
  stiffness = flex_edgestiffness[f]
  if flex_interp[f] != 0 or stiffness == 0.0:
    return
  vertices = flex_edge[edgeid]
  v0, v1 = flex_vertadr[f] + vertices[0], flex_vertadr[f] + vertices[1]
  direction, length = math.normalize_with_norm(flexvert_xpos_in[worldid, v1] - flexvert_xpos_in[worldid, v0])
  displacement = flexedge_length0[edgeid] - length
  length_bar = -stiffness * displacement * bar
  wp.atomic_add(vertex_bar_out, worldid, v1, length_bar * direction)  # kernel_analyzer: ignore[atomic]
  wp.atomic_sub(vertex_bar_out, worldid, v0, length_bar * direction)  # kernel_analyzer: ignore[atomic]
  if flex_edgestiffness_grad_out:
    wp.atomic_add(flex_edgestiffness_grad_out, f, 0.5 * displacement * displacement * bar)  # kernel_analyzer: ignore[atomic]
  if flexedge_length0_grad_out:
    wp.atomic_add(flexedge_length0_grad_out, edgeid, stiffness * displacement * bar)  # kernel_analyzer: ignore[atomic]


@wp.kernel
def _energy_tendon_vjp(
  # Model:
  dof_parentid: wp.array[int],
  tendon_actuatorid: wp.array[int],
  tendon_plasticadr: wp.array[int],
  ten_J_rownnz: wp.array[int],
  ten_J_rowadr: wp.array[int],
  ten_J_colind: wp.array[int],
  tendon_stiffness: wp.array2d[float],
  tendon_stiffnesspoly: wp.array2d[wp.vec2],
  tendon_armature: wp.array2d[float],
  tendon_lengthspring: wp.array2d[wp.vec2],
  actuator_trntype: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  actuator_armature: wp.array2d[float],
  actuator_gear: wp.array2d[wp.spatial_vector],
  # Data in:
  qvel_in: wp.array2d[float],
  plastic_in: wp.array2d[float],
  ten_J_in: wp.array2d[float],
  ten_length_in: wp.array2d[float],
  # In:
  spring_on: bool,
  energy_bar: wp.array[wp.vec2],
  # Out:
  adj_qvel_out: wp.array2d[float],
  adj_plastic_out: wp.array2d[float],
  res_ten_length_out: wp.array2d[float],
  res_ten_J_out: wp.array2d[float],
):
  """A tendon's dead-band spring potential and its armature's kinetic energy.

  smooth._tendon_armature adds armature * J_i * J_j to M only where DOF j is DOF i or one of its
  ancestors, so the kinetic energy's armature terms are summed over those pairs. A spatial
  tendon's J depends on qpos, through res_ten_J.
  """
  worldid, tenid = wp.tid()
  bar = energy_bar[worldid]
  rowadr = ten_J_rowadr[tenid]
  rownnz = ten_J_rownnz[tenid]
  armature = util_misc.tendon_armature_total(
    tendon_actuatorid, tendon_armature, actuator_trntype, actuator_trnid, actuator_armature, actuator_gear, worldid, tenid
  )
  if bar[1] != 0.0 and armature != 0.0:
    scale = bar[1] * armature
    for a in range(rownnz):
      dofi = ten_J_colind[rowadr + a]
      Ji = ten_J_in[worldid, rowadr + a]
      vi = qvel_in[worldid, dofi]
      wp.atomic_add(adj_qvel_out, worldid, dofi, scale * Ji * Ji * vi)  # kernel_analyzer: ignore[atomic]
      # Residual buffers enter input gradients with a minus sign.
      wp.atomic_sub(res_ten_J_out, worldid, rowadr + a, scale * Ji * vi * vi)  # kernel_analyzer: ignore[atomic]
      for b in range(rownnz):
        dofj = ten_J_colind[rowadr + b]
        ancestor = bool(False)
        walk = dof_parentid[dofi]
        while walk >= 0 and not ancestor:
          ancestor = walk == dofj
          walk = dof_parentid[walk]
        if ancestor:
          Jj, vj = ten_J_in[worldid, rowadr + b], qvel_in[worldid, dofj]
          wp.atomic_add(adj_qvel_out, worldid, dofi, scale * Ji * Jj * vj)  # kernel_analyzer: ignore[atomic]
          wp.atomic_add(adj_qvel_out, worldid, dofj, scale * Ji * Jj * vi)  # kernel_analyzer: ignore[atomic]
          wp.atomic_sub(res_ten_J_out, worldid, rowadr + a, scale * Jj * vi * vj)  # kernel_analyzer: ignore[atomic]
          wp.atomic_sub(res_ten_J_out, worldid, rowadr + b, scale * Ji * vi * vj)  # kernel_analyzer: ignore[atomic]
  stiffness = tendon_stiffness[worldid % tendon_stiffness.shape[0], tenid]
  poly = tendon_stiffnesspoly[worldid % tendon_stiffnesspoly.shape[0], tenid]
  if not spring_on or bar[0] == 0.0 or (stiffness == 0.0 and poly[0] == 0.0 and poly[1] == 0.0):
    return
  length = ten_length_in[worldid, tenid]
  bounds = tendon_lengthspring[worldid % tendon_lengthspring.shape[0], tenid]
  padr = tendon_plasticadr[tenid]
  if padr >= 0:
    bounds = wp.vec2(plastic_in[worldid, padr], plastic_in[worldid, padr + 1])
  x = float(0.0)
  side = int(-1)
  if length > bounds[1]:
    x = length - bounds[1]
    side = 1
  elif length < bounds[0]:
    x = length - bounds[0]
    side = 0
  length_bar = bar[0] * _spring_slope(stiffness, poly, x) * x
  # Residual buffers enter input gradients with a minus sign.
  res_ten_length_out[worldid, tenid] -= length_bar
  if padr >= 0 and side >= 0:
    adj_plastic_out[worldid, padr + side] -= length_bar


@wp.kernel
def _limit_force_vjp(
  # Model:
  sensor_type: wp.array[int],
  sensor_datatype: wp.array[int],
  sensor_objid: wp.array[int],
  sensor_adr: wp.array[int],
  sensor_cutoff: wp.array[float],
  sensor_limitfrc_adr: wp.array[int],
  # Data in:
  ne_in: wp.array[int],
  nf_in: wp.array[int],
  nl_in: wp.array[int],
  sensordata_in: wp.array2d[float],
  efc_type_in: wp.array2d[int],
  efc_id_in: wp.array2d[int],
  # In:
  sensordata_bar: wp.array2d[float],
  # Out:
  adj_efc_force_out: wp.array2d[float],
):
  """Joint and tendon limit force sensors read the efc_force of the object's first limit row."""
  worldid, index = wp.tid()
  sensorid = sensor_limitfrc_adr[index]
  adr = sensor_adr[sensorid]
  cutoff = sensor_cutoff[sensorid]
  if sensor.cutoff_clamped(sensordata_in[worldid, adr], cutoff, sensor_datatype[sensorid]):
    return
  bar = sensordata_bar[worldid, adr]
  if bar == 0.0:
    return
  limit_type = wp.where(
    sensor_type[sensorid] == SensorType.JOINTLIMITFRC, int(ConstraintType.LIMIT_JOINT), int(ConstraintType.LIMIT_TENDON)
  )
  objid = sensor_objid[sensorid]
  begin = ne_in[worldid] + nf_in[worldid]
  for row in range(begin, begin + nl_in[worldid]):
    if efc_type_in[worldid, row] == limit_type and efc_id_in[worldid, row] == objid:
      wp.atomic_add(adj_efc_force_out, worldid, row, bar)  # kernel_analyzer: ignore[atomic]
      return


@wp.func
def _cfrc_equality_contract(
  # In:
  pos1: wp.vec3,
  quat1: wp.quat,
  local_pos1: wp.vec3,
  local_quat1: wp.quat,
  pos2: wp.vec3,
  quat2: wp.quat,
  local_pos2: wp.vec3,
  local_quat2: wp.quat,
  com1: wp.vec3,
  com2: wp.vec3,
  force: vec6,
  torquescale: float,
  weld: bool,
  bar1: wp.spatial_vector,
  bar2: wp.spatial_vector,
):
  """Contracts smooth._cfrc_ext_equality's wrenches with cfrc_body cotangents.

  cfrc_body = ... - cfrc_ext, and cfrc_ext gains wrench1 on body 1 and loses wrench2 on body 2.
  """
  frame_pos1 = pos1 + math.rot_vec_quat(local_pos1, quat1)
  frame_pos2 = pos2 + math.rot_vec_quat(local_pos2, quat2)
  linear = wp.vec3(force[0], force[1], force[2])
  torque = wp.vec3(0.0)
  if weld:
    frame_quat1 = math.mul_quat(quat1, local_quat1)
    frame_quat2 = math.mul_quat(quat2, local_quat2)
    rotated = math.mul_quat(math.quat_mul_axis(frame_quat2, wp.vec3(force[3], force[4], force[5])), math.quat_inv(frame_quat1))
    torque = 0.5 * torquescale * wp.vec3(rotated[1], rotated[2], rotated[3])
  wrench1 = wp.spatial_vector(torque - wp.cross(com1 - frame_pos1, linear), linear)
  wrench2 = wp.spatial_vector(torque - wp.cross(com2 - frame_pos2, linear), linear)
  return wp.dot(wrench2, bar2) - wp.dot(wrench1, bar1)


@wp.func
def _sensor_body_frame_vjp(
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
  """Adds a body-frame pose's cotangents, in the body's inertial frame, to ipos and iquat."""
  if body <= 0:
    return
  grads = wp.grad(_sensor_frame_contract)(
    body_ipos[worldid % body_ipos.shape[0], body], body_iquat[worldid % body_iquat.shape[0], body], pos, quat, pos_bar, quat_bar
  )
  if body_ipos_grad_out:
    wp.atomic_add(body_ipos_grad_out, worldid % body_ipos_grad_out.shape[0], body, grads[0])  # kernel_analyzer: ignore[atomic]
  if body_iquat_grad_out:
    wp.atomic_add(
      body_iquat_grad_out, worldid % body_iquat_grad_out.shape[0], body, grads[1]
    )  # kernel_analyzer: ignore[atomic]


@wp.kernel
def _cfrc_ext_equality_vjp(
  # Model:
  nsite: int,
  body_rootid: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  body_iquat: wp.array2d[wp.quat],
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  site_quat: wp.array2d[wp.quat],
  eq_type: wp.array[int],
  eq_obj1id: wp.array[int],
  eq_obj2id: wp.array[int],
  eq_objtype: wp.array[int],
  eq_data: wp.array2d[vec12],
  # Data in:
  ne_in: wp.array[int],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  efc_type_in: wp.array2d[int],
  efc_id_in: wp.array2d[int],
  efc_force_in: wp.array2d[float],
  # In:
  adj_cfrc_body: wp.array2d[wp.spatial_vector],
  # Out:
  adj_efc_force_out: wp.array2d[float],
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  body_ipos_grad_out: wp.array2d[wp.vec3],
  body_iquat_grad_out: wp.array2d[wp.quat],
):
  """Reverses a connect or weld constraint's equal and opposite wrenches in cfrc_ext."""
  worldid, eqid = wp.tid()
  weld = eq_type[eqid] == EqType.WELD
  if not weld and eq_type[eqid] != EqType.CONNECT:
    return
  row = int(-1)
  for r in range(ne_in[worldid]):
    if row < 0 and efc_type_in[worldid, r] == ConstraintType.EQUALITY and efc_id_in[worldid, r] == eqid:
      row = r
  if row < 0:
    return
  nrow = wp.where(weld, 6, 3)
  force = vec6(0.0)
  for i in range(6):
    if i < nrow:
      force[i] = efc_force_in[worldid, row + i]
  data = eq_data[worldid % eq_data.shape[0], eqid]
  is_site = nsite > 0 and eq_objtype[eqid] == ObjType.SITE
  identity = wp.quat(1.0, 0.0, 0.0, 0.0)
  anchor1, quat1, anchor2 = wp.vec3(data[0], data[1], data[2]), identity, wp.vec3(data[3], data[4], data[5])
  if weld:
    # A weld places anchor2 and relpose on body1, and anchor1 on body2.
    anchor1, quat1, anchor2 = anchor2, wp.quat(data[6], data[7], data[8], data[9]), anchor1
  body1, local_pos1, local_quat1 = equality_adjoint._frame_local(
    body_ipos, body_iquat, site_bodyid, site_pos, site_quat, worldid, is_site, eq_obj1id[eqid], anchor1, quat1
  )
  body2, local_pos2, local_quat2 = equality_adjoint._frame_local(
    body_ipos, body_iquat, site_bodyid, site_pos, site_quat, worldid, is_site, eq_obj2id[eqid], anchor2, identity
  )
  # The world body's cfrc_ext is not written.
  bar1, bar2 = wp.spatial_vector(), wp.spatial_vector()
  if body1 > 0:
    bar1 = adj_cfrc_body[worldid, body1]
  if body2 > 0:
    bar2 = adj_cfrc_body[worldid, body2]
  root1, root2 = body_rootid[body1], body_rootid[body2]
  grads = wp.grad(_cfrc_equality_contract)(
    xipos_in[worldid, body1],
    xiquat_in[worldid, body1],
    local_pos1,
    local_quat1,
    xipos_in[worldid, body2],
    xiquat_in[worldid, body2],
    local_pos2,
    local_quat2,
    subtree_com_in[worldid, root1],
    subtree_com_in[worldid, root2],
    force,
    data[10],
    weld,
    bar1,
    bar2,
  )
  force_bar = grads[10]
  for i in range(6):
    if i < nrow:
      wp.atomic_add(adj_efc_force_out, worldid, row + i, force_bar[i])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xipos_out, worldid, body1, grads[0])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xiquat_out, worldid, body1, grads[1])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xipos_out, worldid, body2, grads[4])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xiquat_out, worldid, body2, grads[5])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_subtree_com_out, worldid, root1, grads[8])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_subtree_com_out, worldid, root2, grads[9])  # kernel_analyzer: ignore[atomic]
  if body_ipos_grad_out or body_iquat_grad_out:
    # The constraint frames sit in their body frames, placed from inertial frames by ipos and iquat.
    pos1, frame_quat1 = wp.vec3(anchor1), wp.quat(quat1)
    pos2, frame_quat2 = wp.vec3(anchor2), wp.quat(identity)
    if is_site:
      obj1, obj2 = eq_obj1id[eqid], eq_obj2id[eqid]
      pos1 = wp.vec3(site_pos[worldid % site_pos.shape[0], obj1])
      frame_quat1 = wp.quat(site_quat[worldid % site_quat.shape[0], obj1])
      pos2 = wp.vec3(site_pos[worldid % site_pos.shape[0], obj2])
      frame_quat2 = wp.quat(site_quat[worldid % site_quat.shape[0], obj2])
    _sensor_body_frame_vjp(
      body_ipos, body_iquat, worldid, body1, pos1, frame_quat1, grads[2], grads[3], body_ipos_grad_out, body_iquat_grad_out
    )
    _sensor_body_frame_vjp(
      body_ipos, body_iquat, worldid, body2, pos2, frame_quat2, grads[6], grads[7], body_ipos_grad_out, body_iquat_grad_out
    )


@wp.kernel
def _geom_distance_vjp(
  # Model:
  ngeom: int,
  body_geomnum: wp.array[int],
  body_geomadr: wp.array[int],
  geom_type: wp.array[int],
  sensor_type: wp.array[int],
  sensor_datatype: wp.array[int],
  sensor_objtype: wp.array[int],
  sensor_objid: wp.array[int],
  sensor_reftype: wp.array[int],
  sensor_refid: wp.array[int],
  sensor_adr: wp.array[int],
  sensor_cutoff: wp.array[float],
  nxn_pairid: wp.array[wp.vec2i],
  # Data in:
  sensordata_in: wp.array2d[float],
  contact_dist_in: wp.array[float],
  contact_frame_in: wp.array[wp.mat33],
  # In:
  sensor_collision: wp.array2d[wp.uint64],
  sensordata_bar: wp.array2d[float],
  # Out:
  adj_contact_dist_out: wp.array[float],
  adj_contact_pos_out: wp.array[wp.vec3],
  adj_contact_frame_out: wp.array[wp.mat33],
):
  """Geom distance, normal and from-to sensors: the nearest sensor contact's dist, normal, pos."""
  worldid, sensorid = wp.tid()
  stype = sensor_type[sensorid]
  if stype != SensorType.GEOMDIST and stype != SensorType.GEOMNORMAL and stype != SensorType.GEOMFROMTO:
    return
  cutoff = sensor_cutoff[sensorid]
  # The forward's selection of the nearest contact over the objects' geom pairs.
  objtype, objid = sensor_objtype[sensorid], sensor_objid[sensorid]
  reftype, refid = sensor_reftype[sensorid], sensor_refid[sensorid]
  n1, id1 = int(1), int(objid)
  if objtype == ObjType.BODY:
    n1, id1 = int(body_geomnum[objid]), int(body_geomadr[objid])
  n2, id2 = int(1), int(refid)
  if reftype == ObjType.BODY:
    n2, id2 = int(body_geomnum[refid]), int(body_geomadr[refid])
  dist = cutoff
  best = int(-1)
  flip = bool(False)
  for geom1 in range(n1):
    geomid1 = id1 + geom1
    for geom2 in range(n2):
      geomid2 = id2 + geom2
      pairid = math.upper_tri_index(ngeom, wp.min(geomid1, geomid2), wp.max(geomid1, geomid2))
      packed = sensor_collision[worldid, nxn_pairid[pairid][1]]
      if packed != ~wp.uint64(0):
        conid = int(wp.uint32(packed))
        if contact_dist_in[conid] < dist:
          dist = contact_dist_in[conid]
          best = conid
          if geom_type[geomid1] > geom_type[geomid2]:
            flip = True
          elif geom_type[geomid1] == geom_type[geomid2]:
            flip = geomid1 > geomid2
          else:
            flip = False
  if best < 0 or dist >= cutoff:
    return
  adr = sensor_adr[sensorid]
  datatype = sensor_datatype[sensorid]
  data, bar = sensordata_in[worldid], sensordata_bar[worldid]
  if stype == SensorType.GEOMDIST:
    if not sensor.cutoff_clamped(data[adr], cutoff, datatype):
      wp.atomic_add(adj_contact_dist_out, best, bar[adr])  # kernel_analyzer: ignore[atomic]
    return
  if dist == 0.0:
    return  # the segment is zero
  sign = wp.where(flip != (dist < 0.0), -1.0, 1.0)
  normal_bar = wp.vec3(0.0)
  if stype == SensorType.GEOMNORMAL:
    for i in range(3):
      if not sensor.cutoff_clamped(data[adr + i], cutoff, datatype):
        normal_bar[i] = sign * bar[adr + i]
  else:
    # from = pos - half, to = pos + half, half = 0.5 |dist| segment, segment = sign * normal.
    from_bar = wp.vec3(bar[adr], bar[adr + 1], bar[adr + 2])
    to_bar = wp.vec3(bar[adr + 3], bar[adr + 4], bar[adr + 5])
    wp.atomic_add(adj_contact_pos_out, best, from_bar + to_bar)  # kernel_analyzer: ignore[atomic]
    half_bar = to_bar - from_bar
    normal = contact_frame_in[best][0]
    normal_bar = sign * 0.5 * wp.abs(dist) * half_bar
    wp.atomic_add(
      adj_contact_dist_out, best, 0.5 * wp.sign(dist) * sign * wp.dot(normal, half_bar)
    )  # kernel_analyzer: ignore[atomic]
  frame_bar = wp.mat33(normal_bar[0], normal_bar[1], normal_bar[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  wp.atomic_add(adj_contact_frame_out, best, frame_bar)  # kernel_analyzer: ignore[atomic]


@wp.kernel
def _touch_vjp(
  # Model:
  opt_cone: int,
  body_treeid: wp.array[int],
  geom_bodyid: wp.array[int],
  site_type: wp.array[int],
  site_bodyid: wp.array[int],
  site_size: wp.array[wp.vec3],
  flex_dim: wp.array[int],
  flex_interp: wp.array[int],
  flex_nodeadr: wp.array[int],
  flex_nodenum: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_nodebodyid: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_elem: wp.array[int],
  sensor_objid: wp.array[int],
  sensor_adr: wp.array[int],
  sensor_cutoff: wp.array[float],
  sensor_touch_adr: wp.array[int],
  # Data in:
  sensordata_in: wp.array2d[float],
  site_xpos_in: wp.array2d[wp.vec3],
  site_xquat_in: wp.array2d[wp.quat],
  contact_pos_in: wp.array[wp.vec3],
  contact_frame_in: wp.array[wp.mat33],
  contact_dim_in: wp.array[int],
  contact_geom_in: wp.array[wp.vec2i],
  contact_flex_in: wp.array[wp.vec2i],
  contact_elem_in: wp.array[wp.vec2i],
  contact_vert_in: wp.array[wp.vec2i],
  contact_efc_address_in: wp.array2d[int],
  contact_worldid_in: wp.array[int],
  efc_force_in: wp.array2d[float],
  nacon_in: wp.array[int],
  # In:
  sensordata_bar: wp.array2d[float],
  # Out:
  adj_efc_force_out: wp.array2d[float],
):
  """Sends a touch sensor's cotangent to the normal forces that sensor._sensor_touch sums."""
  conid, touchid = wp.tid()
  if conid >= nacon_in[0]:
    return
  sensorid = sensor_touch_adr[touchid]
  objid = sensor_objid[sensorid]
  bodyid = site_bodyid[objid]
  conbody = wp.vec2i()
  for side in range(2):
    conbody[side] = support.contact_body(
      body_treeid,
      geom_bodyid,
      flex_dim,
      flex_interp,
      flex_nodeadr,
      flex_nodenum,
      flex_vertadr,
      flex_elemdataadr,
      flex_nodebodyid,
      flex_vertbodyid,
      flex_elem,
      contact_geom_in[conid],
      contact_flex_in[conid],
      contact_elem_in[conid],
      contact_vert_in[conid],
      side,
    )
  body0, body1 = conbody[0], conbody[1]
  worldid = contact_worldid_in[conid]
  address = contact_efc_address_in[conid, 0]
  if address < 0 or (bodyid != body0 and bodyid != body1):
    return
  adr = sensor_adr[sensorid]
  bar = sensordata_bar[worldid, adr]
  cutoff = sensor_cutoff[sensorid]
  if sensor.cutoff_clamped(sensordata_in[worldid, adr], cutoff, int(DataType.POSITIVE)):
    return  # the clipped sensor is constant
  if bar == 0.0:
    return
  # The pyramidal normal force sums the contact's edges.
  rows = int(1)
  if opt_cone == ConeType.PYRAMIDAL:
    rows = wp.max(1, 2 * (contact_dim_in[conid] - 1))
  normalforce = float(0.0)
  for i in range(rows):
    normalforce += efc_force_in[worldid, contact_efc_address_in[conid, i]]
  if normalforce <= 0.0:
    return
  frame = contact_frame_in[conid]
  ray_dir, _norm = math.normalize_with_norm(wp.vec3(frame[0, 0], frame[0, 1], frame[0, 2]) * normalforce)
  if bodyid == body1:
    ray_dir = -ray_dir
  dist, _normal = ray.ray_geom(
    site_xpos_in[worldid, objid],
    math.quat_to_mat(site_xquat_in[worldid, objid]),
    site_size[objid],
    contact_pos_in[conid],
    ray_dir,
    site_type[objid],
  )
  if dist < 0.0:
    return
  for i in range(rows):
    wp.atomic_add(adj_efc_force_out, worldid, contact_efc_address_in[conid, i], bar)  # kernel_analyzer: ignore[atomic]


@wp.func
def _body_force_contract(
  # In:
  mass: float,
  inertia: wp.vec3,
  pos: wp.vec3,
  quat: wp.quat,
  com: wp.vec3,
  velocity: wp.spatial_vector,
  acceleration: wp.spatial_vector,
  applied: wp.spatial_vector,
  force_bar: wp.spatial_vector,
):
  """Contracts a body's cfrc_int term (smooth._cfrc with its xfrc_applied part of cfrc_ext)."""
  cinert = smooth.inert_com(mass, inertia, math.quat_to_mat(quat), pos - com)
  force = math.inert_vec(cinert, acceleration) + math.motion_cross_force(velocity, math.inert_vec(cinert, velocity))
  force -= support.transform_force(applied, com - pos)
  return wp.dot(force, force_bar)


@wp.kernel
def _cfrc_body_vjp(
  # Model:
  body_parentid: wp.array[int],
  body_rootid: wp.array[int],
  body_mass: wp.array2d[float],
  body_inertia: wp.array2d[wp.vec3],
  # Data in:
  xfrc_applied_in: wp.array2d[wp.spatial_vector],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cvel_in: wp.array2d[wp.spatial_vector],
  cacc_in: wp.array2d[wp.spatial_vector],
  # In:
  adj_cfrc_int: wp.array2d[wp.spatial_vector],
  # Out:
  adj_cfrc_body_out: wp.array2d[wp.spatial_vector],
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_xiquat_out: wp.array2d[wp.quat],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  adj_cacc_out: wp.array2d[wp.spatial_vector],
  adj_xfrc_applied_out: wp.array2d[wp.spatial_vector],
  res_body_mass_out: wp.array2d[float],
  res_body_inertia_out: wp.array2d[wp.vec3],
):
  """Reverses cfrc_int, the subtree sum of each body's cfrc_body, onto that term's inputs."""
  worldid, body = wp.tid()
  if body == 0:
    return
  # A body's term is summed into the cfrc_int of every ancestor.
  force_bar = wp.spatial_vector()
  ancestor = body
  while ancestor > 0:
    force_bar += adj_cfrc_int[worldid, ancestor]
    ancestor = body_parentid[ancestor]
  adj_cfrc_body_out[worldid, body] = force_bar
  root = body_rootid[body]
  grads = wp.grad(_body_force_contract)(
    body_mass[worldid % body_mass.shape[0], body],
    body_inertia[worldid % body_inertia.shape[0], body],
    xipos_in[worldid, body],
    xiquat_in[worldid, body],
    subtree_com_in[worldid, root],
    cvel_in[worldid, body],
    cacc_in[worldid, body],
    xfrc_applied_in[worldid, body],
    force_bar,
  )
  wp.atomic_add(adj_xipos_out, worldid, body, grads[2])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_xiquat_out, worldid, body, grads[3])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_subtree_com_out, worldid, root, grads[4])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_cvel_out, worldid, body, grads[5])  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(adj_cacc_out, worldid, body, grads[6])  # kernel_analyzer: ignore[atomic]
  if adj_xfrc_applied_out:
    wp.atomic_add(adj_xfrc_applied_out, worldid, body, grads[7])  # kernel_analyzer: ignore[atomic]
  if res_body_mass_out:
    wp.atomic_add(res_body_mass_out, worldid % res_body_mass_out.shape[0], body, grads[0])  # kernel_analyzer: ignore[atomic]
  if res_body_inertia_out:
    wp.atomic_add(
      res_body_inertia_out, worldid % res_body_inertia_out.shape[0], body, grads[1]
    )  # kernel_analyzer: ignore[atomic]


@wp.func
def _contact_local_wrench(rows: vec10, friction: vec5, adhesion: float, condim: int, elliptic: bool) -> wp.spatial_vector:
  """support.contact_force_fn's contact-frame force and torque from a contact's efc_force rows."""
  local = wp.spatial_vector()
  if elliptic:
    for i in range(6):
      if i < condim:
        local[i] = rows[i]
  elif condim == 1:
    local[0] = rows[0]
  else:
    for i in range(5):
      if i < condim - 1:
        local[0] += rows[2 * i] + rows[2 * i + 1]
        local[i + 1] = (rows[2 * i] - rows[2 * i + 1]) * friction[i]
  local[0] -= adhesion
  return local


@wp.func
def _contact_rows(
  # Data in:
  contact_efc_address_in: wp.array2d[int],
  efc_force_in: wp.array2d[float],
  # In:
  worldid: int,
  cid: int,
) -> vec10:
  rows = vec10()
  for i in range(contact_efc_address_in.shape[1]):
    row = contact_efc_address_in[cid, i]
    if row >= 0:
      rows[i] = efc_force_in[worldid, row]
  return rows


@wp.func
def _contact_ext_contract(
  # In:
  rows: vec10,
  frame: wp.mat33,
  friction: vec5,
  adhesion: float,
  condim: int,
  elliptic: bool,
  pos: wp.vec3,
  com1: wp.vec3,
  com2: wp.vec3,
  bar1: wp.spatial_vector,
  bar2: wp.spatial_vector,
):
  """Contracts a contact's cfrc_ext terms (smooth._cfrc_ext_contact) with -cfrc_body cotangents."""
  local = _contact_local_wrench(rows, friction, adhesion, condim, elliptic)
  force = wp.spatial_vector(wp.spatial_top(local) @ frame, wp.spatial_bottom(local) @ frame)
  # cfrc_body = ... - cfrc_ext, and cfrc_ext loses the force on body 1 and gains it on body 2.
  return wp.dot(support.transform_force(force, com1 - pos), bar1) - wp.dot(support.transform_force(force, com2 - pos), bar2)


@wp.kernel
def _cfrc_ext_contact_vjp(
  # Model:
  ngeom: int,
  opt_cone: int,
  body_rootid: wp.array[int],
  geom_bodyid: wp.array[int],
  geom_priority: wp.array[int],
  geom_friction: wp.array2d[wp.vec3],
  pair_friction: wp.array2d[vec5],
  nxn_pairid: wp.array[wp.vec2i],
  # Data in:
  subtree_com_in: wp.array2d[wp.vec3],
  contact_pos_in: wp.array[wp.vec3],
  contact_frame_in: wp.array[wp.mat33],
  contact_friction_in: wp.array[vec5],
  contact_dim_in: wp.array[int],
  contact_geom_in: wp.array[wp.vec2i],
  contact_efc_address_in: wp.array2d[int],
  contact_worldid_in: wp.array[int],
  contact_adhesion_in: wp.array[float],
  efc_force_in: wp.array2d[float],
  nacon_in: wp.array[int],
  # In:
  adj_cfrc_body: wp.array2d[wp.spatial_vector],
  # Out:
  adj_efc_force_out: wp.array2d[float],
  adj_contact_pos_out: wp.array[wp.vec3],
  adj_contact_frame_out: wp.array[wp.mat33],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  geom_friction_grad_out: wp.array2d[wp.vec3],
  pair_friction_grad_out: wp.array2d[vec5],
):
  cid = wp.tid()
  if cid >= nacon_in[0]:
    return
  geom = contact_geom_in[cid]
  if geom[0] < 0 or geom[1] < 0:
    return
  body1, body2 = geom_bodyid[geom[0]], geom_bodyid[geom[1]]
  if (body1 == 0 and body2 == 0) or contact_efc_address_in[cid, 0] < 0:
    return
  worldid = contact_worldid_in[cid]
  rows = _contact_rows(contact_efc_address_in, efc_force_in, worldid, cid)
  root1, root2 = body_rootid[body1], body_rootid[body2]
  bar1 = wp.where(body1 > 0, adj_cfrc_body[worldid, body1], wp.spatial_vector())
  bar2 = wp.where(body2 > 0, adj_cfrc_body[worldid, body2], wp.spatial_vector())
  grads = wp.grad(_contact_ext_contract)(
    rows,
    contact_frame_in[cid],
    contact_friction_in[cid],
    contact_adhesion_in[cid],
    contact_dim_in[cid],
    opt_cone == ConeType.ELLIPTIC,
    contact_pos_in[cid],
    subtree_com_in[worldid, root1],
    subtree_com_in[worldid, root2],
    bar1,
    bar2,
  )
  rows_bar = grads[0]
  for i in range(contact_efc_address_in.shape[1]):
    row = contact_efc_address_in[cid, i]
    if row >= 0:
      wp.atomic_add(adj_efc_force_out, worldid, row, rows_bar[i])  # kernel_analyzer: ignore[atomic]
  # Contact sensors have already added their cotangents of the contact's frame and position.
  adj_contact_frame_out[cid] += grads[1]
  adj_contact_pos_out[cid] += grads[6]
  if body1 > 0:
    wp.atomic_add(adj_subtree_com_out, worldid, root1, grads[7])  # kernel_analyzer: ignore[atomic]
  if body2 > 0:
    wp.atomic_add(adj_subtree_com_out, worldid, root2, grads[8])  # kernel_analyzer: ignore[atomic]
  geom_grad, pair_grad = bool(False), bool(False)
  if geom_friction_grad_out:
    geom_grad = True
  if pair_friction_grad_out:
    pair_grad = True
  if geom_grad or pair_grad:
    # The pyramid decode scales by the contact's friction; the helper's IFT sign is negated.
    constraint_adjoint._contact_material_vjp(
      ngeom,
      geom_priority,
      geom_friction,
      pair_friction,
      nxn_pairid,
      geom,
      worldid,
      -grads[2],
      geom_grad,
      pair_grad,
      geom_friction_grad_out,
      pair_friction_grad_out,
    )


@wp.func
def _contact_slot_contract(
  # In:
  rows: vec10,
  friction: vec5,
  dist: float,
  pos: wp.vec3,
  frame: wp.mat33,
  cvel0: wp.spatial_vector,
  cvel1: wp.spatial_vector,
  com0: wp.vec3,
  com1: wp.vec3,
  adhesion: float,
  condim: int,
  elliptic: bool,
  sign: float,
  force_bar: wp.vec3,
  torque_bar: wp.vec3,
  dist_bar: float,
  pos_bar: wp.vec3,
  normal_bar: wp.vec3,
  tangent_bar: wp.vec3,
  linvel_bar: wp.vec3,
  angvel_bar: wp.vec3,
):
  """Contracts one slot of sensor._sensor_contact with its cotangents.

  sign is -1 for a contact matched with its geoms swapped, which flips normal components.
  """
  local = _contact_local_wrench(rows, friction, adhesion, condim, elliptic)
  value = wp.dot(wp.vec3(local[0], local[1], sign * local[2]), force_bar)
  value += wp.dot(wp.vec3(local[3], local[4], sign * local[5]), torque_bar)
  value += dist * dist_bar + wp.dot(pos, pos_bar)
  value += sign * (wp.dot(frame[0], normal_bar) + wp.dot(frame[1], tangent_bar))
  rel_lin = sensor._transform_spatial(cvel1, pos - com1) - sensor._transform_spatial(cvel0, pos - com0)
  lin = frame @ rel_lin
  ang = frame @ (wp.spatial_top(cvel1) - wp.spatial_top(cvel0))
  value += wp.dot(wp.vec3(lin[0], lin[1], sign * lin[2]), linvel_bar)
  value += wp.dot(wp.vec3(ang[0], ang[1], sign * ang[2]), angvel_bar)
  return value


@wp.func
def _contact_net_contract(
  # In:
  rows: vec10,
  friction: vec5,
  pos: wp.vec3,
  frame: wp.mat33,
  adhesion: float,
  condim: int,
  elliptic: bool,
  sign: float,
  force_bar: wp.vec3,
  moment_bar: wp.vec3,
  centroid_bar: wp.vec3,
  weight_bar: float,
):
  """Contracts one match's terms of the netforce totals with the totals' cotangents.

  The totals are the global force, the torque about the origin, the force-weighted position and
  the weight, the force magnitude.
  """
  local = _contact_local_wrench(rows, friction, adhesion, condim, elliptic)
  weight = wp.length(wp.spatial_top(local))
  force = sign * (wp.spatial_top(local) @ frame)
  torque = sign * (wp.spatial_bottom(local) @ frame) + wp.cross(pos, force)
  return wp.dot(force, force_bar) + wp.dot(torque, moment_bar) + weight * (wp.dot(pos, centroid_bar) + weight_bar)


@wp.func
def _contact_adhesion(contact_efc_address_in: wp.array2d[int], contact_adhesion_in: wp.array[float], cid: int) -> float:
  """The adhesion support.contact_force_fn subtracts: none for a contact without efc rows."""
  return wp.where(contact_efc_address_in[cid, 0] >= 0, contact_adhesion_in[cid], 0.0)


@wp.kernel
def _contact_sensor_vjp(
  # Model:
  ngeom: int,
  opt_cone: int,
  opt_contact_sensor_maxmatch: int,
  body_rootid: wp.array[int],
  geom_bodyid: wp.array[int],
  geom_priority: wp.array[int],
  geom_friction: wp.array2d[wp.vec3],
  pair_friction: wp.array2d[vec5],
  sensor_intprm: wp.array2d[int],
  sensor_dim: wp.array[int],
  sensor_adr: wp.array[int],
  nxn_pairid: wp.array[wp.vec2i],
  # Data in:
  subtree_com_in: wp.array2d[wp.vec3],
  cvel_in: wp.array2d[wp.spatial_vector],
  contact_dist_in: wp.array[float],
  contact_pos_in: wp.array[wp.vec3],
  contact_frame_in: wp.array[wp.mat33],
  contact_friction_in: wp.array[vec5],
  contact_dim_in: wp.array[int],
  contact_geom_in: wp.array[wp.vec2i],
  contact_efc_address_in: wp.array2d[int],
  contact_adhesion_in: wp.array[float],
  efc_force_in: wp.array2d[float],
  # In:
  sensor_contact_adr: wp.array[int],
  sensor_contact_nmatch: wp.array2d[int],
  sensor_contact_matchid: wp.array3d[int],
  sensordata_bar: wp.array2d[float],
  # Out:
  adj_efc_force_out: wp.array2d[float],
  adj_contact_dist_out: wp.array[float],
  adj_contact_pos_out: wp.array[wp.vec3],
  adj_contact_frame_out: wp.array[wp.mat33],
  adj_cvel_out: wp.array2d[wp.spatial_vector],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  geom_friction_grad_out: wp.array2d[wp.vec3],
  pair_friction_grad_out: wp.array2d[vec5],
):
  """Reverses sensor._sensor_contact over the forward's matches, recomputed as in the forward."""
  worldid, contactsensorid = wp.tid()
  sensorid = sensor_contact_adr[contactsensorid]
  dataspec = sensor_intprm[sensorid, 0]
  reduce = sensor_intprm[sensorid, 1]
  found = (dataspec & (1 << ConDataField.FOUND)) != 0
  force = (dataspec & (1 << ConDataField.FORCE)) != 0
  torque = (dataspec & (1 << ConDataField.TORQUE)) != 0
  dist = (dataspec & (1 << ConDataField.DIST)) != 0
  pos = (dataspec & (1 << ConDataField.POS)) != 0
  normal = (dataspec & (1 << ConDataField.NORMAL)) != 0
  tangent = (dataspec & (1 << ConDataField.TANGENT)) != 0
  linvel = (dataspec & (1 << ConDataField.LINVEL)) != 0
  angvel = (dataspec & (1 << ConDataField.ANGVEL)) != 0
  size = (
    wp.where(found, 1, 0)
    + wp.where(force, 3, 0)
    + wp.where(torque, 3, 0)
    + wp.where(dist, 1, 0)
    + wp.where(pos, 3, 0)
    + wp.where(normal, 3, 0)
    + wp.where(tangent, 3, 0)
    + wp.where(linvel, 3, 0)
    + wp.where(angvel, 3, 0)
  )
  adr = sensor_adr[sensorid]
  nmatch = wp.min(sensor_contact_nmatch[worldid, contactsensorid], opt_contact_sensor_maxmatch)
  elliptic = opt_cone == ConeType.ELLIPTIC
  geom_grad, pair_grad = bool(False), bool(False)
  if geom_friction_grad_out:
    geom_grad = True
  if pair_friction_grad_out:
    pair_grad = True

  if reduce == 3:  # netforce: the totals' cotangents, then each match's share
    if nmatch == 0:
      return
    total_force, moment, centroid, weight = wp.vec3(), wp.vec3(), wp.vec3(), float(0.0)
    for i in range(nmatch):
      matchid = sensor_contact_matchid[worldid, contactsensorid, i]
      cid = wp.where(matchid < 0, ~matchid, matchid)
      sign = wp.where(matchid < 0, -1.0, 1.0)
      local = _contact_local_wrench(
        _contact_rows(contact_efc_address_in, efc_force_in, worldid, cid),
        contact_friction_in[cid],
        _contact_adhesion(contact_efc_address_in, contact_adhesion_in, cid),
        contact_dim_in[cid],
        elliptic,
      )
      w = wp.length(wp.spatial_top(local))
      frame = contact_frame_in[cid]
      f = sign * (wp.spatial_top(local) @ frame)
      total_force += f
      moment += sign * (wp.spatial_bottom(local) @ frame) + wp.cross(contact_pos_in[cid], f)
      centroid += w * contact_pos_in[cid]
      weight += w
    net_pos = centroid / wp.max(weight, MJ_MINVAL)
    slot = adr + wp.where(found, 1, 0)
    force_bar, torque_bar, pos_bar = wp.vec3(), wp.vec3(), wp.vec3()
    if force:
      force_bar = wp.vec3(sensordata_bar[worldid, slot], sensordata_bar[worldid, slot + 1], sensordata_bar[worldid, slot + 2])
      slot += 3
    if torque:
      torque_bar = wp.vec3(sensordata_bar[worldid, slot], sensordata_bar[worldid, slot + 1], sensordata_bar[worldid, slot + 2])
      slot += 3
    if dist:
      slot += 1
    if pos:
      pos_bar = wp.vec3(sensordata_bar[worldid, slot], sensordata_bar[worldid, slot + 1], sensordata_bar[worldid, slot + 2])
    # net_torque = moment - net_pos x total_force, net_pos = centroid / max(weight, MJ_MINVAL)
    force_total_bar = force_bar + wp.cross(net_pos, torque_bar)
    net_pos_bar = pos_bar - wp.cross(total_force, torque_bar)
    centroid_bar = wp.vec3()
    weight_bar = float(0.0)
    if weight > MJ_MINVAL:
      centroid_bar = net_pos_bar / weight
      weight_bar = -wp.dot(net_pos_bar, centroid) / (weight * weight)
    for i in range(nmatch):
      matchid = sensor_contact_matchid[worldid, contactsensorid, i]
      cid = wp.where(matchid < 0, ~matchid, matchid)
      sign = wp.where(matchid < 0, -1.0, 1.0)
      net_grads = wp.grad(_contact_net_contract)(
        _contact_rows(contact_efc_address_in, efc_force_in, worldid, cid),
        contact_friction_in[cid],
        contact_pos_in[cid],
        contact_frame_in[cid],
        _contact_adhesion(contact_efc_address_in, contact_adhesion_in, cid),
        contact_dim_in[cid],
        elliptic,
        sign,
        force_total_bar,
        torque_bar,
        centroid_bar,
        weight_bar,
      )
      net_rows_bar = net_grads[0]
      for k in range(contact_efc_address_in.shape[1]):
        row = contact_efc_address_in[cid, k]
        if row >= 0:
          wp.atomic_add(adj_efc_force_out, worldid, row, net_rows_bar[k])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_contact_pos_out, cid, net_grads[2])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_contact_frame_out, cid, net_grads[3])  # kernel_analyzer: ignore[atomic]
      if geom_grad or pair_grad:
        constraint_adjoint._contact_material_vjp(
          ngeom,
          geom_priority,
          geom_friction,
          pair_friction,
          nxn_pairid,
          contact_geom_in[cid],
          worldid,
          -net_grads[1],
          geom_grad,
          pair_grad,
          geom_friction_grad_out,
          pair_friction_grad_out,
        )
    return

  num = sensor_dim[sensorid] // size
  for i in range(wp.min(nmatch, num)):
    matchid = sensor_contact_matchid[worldid, contactsensorid, i]
    cid = wp.where(matchid < 0, ~matchid, matchid)
    sign = wp.where(matchid < 0, -1.0, 1.0)
    slot = adr + i * size + wp.where(found, 1, 0)
    bars = vec24()
    for k in range(24):
      if k < size - wp.where(found, 1, 0):
        bars[k] = sensordata_bar[worldid, slot + k]
    ptr = int(0)
    force_bar, torque_bar, pos_bar = wp.vec3(), wp.vec3(), wp.vec3()
    normal_bar, tangent_bar, linvel_bar, angvel_bar = wp.vec3(), wp.vec3(), wp.vec3(), wp.vec3()
    dist_bar = float(0.0)
    if force:
      force_bar = wp.vec3(bars[ptr], bars[ptr + 1], bars[ptr + 2])
      ptr += 3
    if torque:
      torque_bar = wp.vec3(bars[ptr], bars[ptr + 1], bars[ptr + 2])
      ptr += 3
    if dist:
      dist_bar = bars[ptr]
      ptr += 1
    if pos:
      pos_bar = wp.vec3(bars[ptr], bars[ptr + 1], bars[ptr + 2])
      ptr += 3
    if normal:
      normal_bar = wp.vec3(bars[ptr], bars[ptr + 1], bars[ptr + 2])
      ptr += 3
    if tangent:
      tangent_bar = wp.vec3(bars[ptr], bars[ptr + 1], bars[ptr + 2])
      ptr += 3
    if linvel:
      linvel_bar = wp.vec3(bars[ptr], bars[ptr + 1], bars[ptr + 2])
      ptr += 3
    if angvel:
      angvel_bar = wp.vec3(bars[ptr], bars[ptr + 1], bars[ptr + 2])
    geoms = contact_geom_in[cid]
    body0, body1 = geom_bodyid[geoms[0]], geom_bodyid[geoms[1]]
    root0, root1 = body_rootid[body0], body_rootid[body1]
    slot_grads = wp.grad(_contact_slot_contract)(
      _contact_rows(contact_efc_address_in, efc_force_in, worldid, cid),
      contact_friction_in[cid],
      contact_dist_in[cid],
      contact_pos_in[cid],
      contact_frame_in[cid],
      cvel_in[worldid, body0],
      cvel_in[worldid, body1],
      subtree_com_in[worldid, root0],
      subtree_com_in[worldid, root1],
      _contact_adhesion(contact_efc_address_in, contact_adhesion_in, cid),
      contact_dim_in[cid],
      elliptic,
      sign,
      force_bar,
      torque_bar,
      dist_bar,
      pos_bar,
      normal_bar,
      tangent_bar,
      linvel_bar,
      angvel_bar,
    )
    rows_bar = slot_grads[0]
    for k in range(contact_efc_address_in.shape[1]):
      row = contact_efc_address_in[cid, k]
      if row >= 0:
        wp.atomic_add(adj_efc_force_out, worldid, row, rows_bar[k])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_contact_dist_out, cid, slot_grads[2])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_contact_pos_out, cid, slot_grads[3])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_contact_frame_out, cid, slot_grads[4])  # kernel_analyzer: ignore[atomic]
    if body0 > 0:
      wp.atomic_add(adj_cvel_out, worldid, body0, slot_grads[5])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_subtree_com_out, worldid, root0, slot_grads[7])  # kernel_analyzer: ignore[atomic]
    if body1 > 0:
      wp.atomic_add(adj_cvel_out, worldid, body1, slot_grads[6])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_subtree_com_out, worldid, root1, slot_grads[8])  # kernel_analyzer: ignore[atomic]
    if geom_grad or pair_grad:
      constraint_adjoint._contact_material_vjp(
        ngeom,
        geom_priority,
        geom_friction,
        pair_friction,
        nxn_pairid,
        geoms,
        worldid,
        -slot_grads[1],
        geom_grad,
        pair_grad,
        geom_friction_grad_out,
        pair_friction_grad_out,
      )


def _contact_sensor_backward(
  m: Model,
  d_out: Data,
  d_bwd: Data,
  adr: wp.array,
  sensordata_bar: wp.array,
  bc: BackwardContext,
  match: tuple[wp.array, wp.array, wp.array],
):
  """Recomputes one stage's contact sensor matches as the forward does and reverses them."""
  ncontact, maxmatch = adr.size, m.opt.contact_sensor_maxmatch
  nmatch, matchid, criteria = match
  nmatch.zero_()
  matchid.fill_(-1)
  criteria.fill_(1.0e32)
  wp.launch(
    sensor._contact_match_builder(int(m.opt.warn_overflow), bool(m.opt.deterministic & DeterminismType.ATOMICS)),
    dim=(ncontact, d_out.naconmax),
    inputs=[
      m.opt.cone,
      maxmatch,
      m.body_parentid,
      m.geom_bodyid,
      m.site_type,
      m.site_size,
      m.sensor_objtype,
      m.sensor_objid,
      m.sensor_reftype,
      m.sensor_refid,
      m.sensor_intprm,
      d_bwd.site_xpos,
      d_bwd.site_xquat,
      d_out.contact.dist,
      d_out.contact.pos,
      d_out.contact.frame,
      d_out.contact.friction,
      d_out.contact.dim,
      d_out.contact.geom,
      d_out.contact.efc_address,
      d_out.contact.worldid,
      d_out.contact.type,
      d_out.contact.adhesion,
      d_out.efc.force,
      d_out.nacon,
      adr,
    ],
    # Overflow flags were set by the forward's identical match.
    outputs=[d_out.overflow, nmatch, matchid, criteria],
  )
  wp.launch_tiled(
    sensor._contact_sort(maxmatch),
    dim=(d_bwd.nworld, ncontact),
    inputs=[m.sensor_intprm, adr, nmatch, matchid, criteria],
    outputs=[matchid],
    block_dim=m.block_dim.contact_sort,
  )
  wp.launch(
    _contact_sensor_vjp,
    dim=(d_bwd.nworld, ncontact),
    inputs=[
      m.ngeom,
      m.opt.cone,
      maxmatch,
      m.body_rootid,
      m.geom_bodyid,
      m.geom_priority,
      m.geom_friction,
      m.pair_friction,
      m.sensor_intprm,
      m.sensor_dim,
      m.sensor_adr,
      m.nxn_pairid,
      d_bwd.subtree_com,
      d_bwd.cvel,
      d_out.contact.dist,
      d_out.contact.pos,
      d_out.contact.frame,
      d_out.contact.friction,
      d_out.contact.dim,
      d_out.contact.geom,
      d_out.contact.efc_address,
      d_out.contact.adhesion,
      d_out.efc.force,
      adr,
      nmatch,
      matchid,
      sensordata_bar,
    ],
    outputs=[
      bc.sensor_adj_efc_force,
      bc.sensor_adj_contact_dist,
      bc.sensor_adj_contact_pos,
      bc.sensor_adj_contact_frame,
      bc.sensor_adj_cvel,
      bc.adj_subtree_com,
      m.geom_friction.grad if m.geom_friction.requires_grad else None,
      m.pair_friction.grad if m.pair_friction.requires_grad else None,
    ],
  )


@wp.kernel
def _subtree_com_vjp(
  # Model:
  body_parentid: wp.array[int],
  body_rootid: wp.array[int],
  body_mass: wp.array2d[float],
  body_subtreemass: wp.array2d[float],
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  # In:
  adj_subtree_com: wp.array2d[wp.vec3],
  # Out:
  adj_xipos_out: wp.array2d[wp.vec3],
  res_body_mass_out: wp.array2d[float],
):
  """Spreads non-root subtree COM cotangents, which the kinematics reverse ignores, onto xipos.

  A subtree COM is its bodies' sum of mass * xipos over the fixed body_subtreemass.
  """
  worldid, bodyid = wp.tid()
  if bodyid == 0:
    return
  root = body_rootid[bodyid]
  mass = body_mass[worldid % body_mass.shape[0], bodyid]
  pos_bar = wp.vec3(0.0)
  mass_bar = float(0.0)
  ancestor = bodyid
  while ancestor != root:
    subtreemass = body_subtreemass[worldid % body_subtreemass.shape[0], ancestor]
    if subtreemass >= MJ_MINVAL:
      com_bar = adj_subtree_com[worldid, ancestor]
      pos_bar += (mass / subtreemass) * com_bar
      mass_bar += wp.dot(com_bar, xipos_in[worldid, bodyid]) / subtreemass
    ancestor = body_parentid[ancestor]
  adj_xipos_out[worldid, bodyid] += pos_bar
  if res_body_mass_out:
    wp.atomic_add(res_body_mass_out, worldid % res_body_mass_out.shape[0], bodyid, mass_bar)  # kernel_analyzer: ignore[atomic]


@wp.kernel
def _root_com_vjp(
  # Model:
  body_rootid: wp.array[int],
  body_mass: wp.array2d[float],
  body_subtreemass: wp.array2d[float],
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  # In:
  ceff: wp.array2d[wp.vec3],
  # Out:
  res_body_mass_out: wp.array2d[float],
  adj_xipos_out: wp.array2d[wp.vec3],
):
  """Adds root COM cotangents' inertial parameter terms after the kinematics reverse.

  The kinematics reverse maps a root COM's total cotangent, with cdof origins, in ceff to qpos.
  Origin-free sensors leave it zero; a camera tracking a COM does not. This adds its mass terms
  and its xipos terms, which reach only the inertial frame writeback.
  """
  worldid, bodyid = wp.tid()
  root = body_rootid[bodyid]
  subtreemass = body_subtreemass[worldid % body_subtreemass.shape[0], root]
  if bodyid == 0 or subtreemass < MJ_MINVAL:
    return
  com_bar = ceff[worldid, root]
  if res_body_mass_out:
    wp.atomic_add(
      res_body_mass_out, worldid % res_body_mass_out.shape[0], bodyid, wp.dot(com_bar, xipos_in[worldid, bodyid]) / subtreemass
    )  # kernel_analyzer: ignore[atomic]
  if adj_xipos_out:
    mass = body_mass[worldid % body_mass.shape[0], bodyid]
    adj_xipos_out[worldid, bodyid] += (mass / subtreemass) * com_bar


@wp.kernel
def _sensor_history_vjp(
  # Model:
  sensor_dim: wp.array[int],
  sensor_adr: wp.array[int],
  sensor_history: wp.array2d[wp.vec2i],
  sensor_historyadr: wp.array2d[int],
  sensor_delay: wp.array2d[float],
  sensor_interval: wp.array2d[wp.vec2],
  # Data in:
  time_in: wp.array[float],
  history_in: wp.array2d[float],
  # In:
  history_next: wp.array2d[float],
  sensordata_bar: wp.array2d[float],
  adj_history_next: wp.array2d[float],
  # Out:
  fresh_out: wp.array2d[float],
  fresh_bar_out: wp.array2d[float],
  adj_history_out: wp.array2d[float],
):
  """Reverses history.apply_sensor_delay: the delayed read and the fresh value's insert.

  A sensor with a delay, or an interval whose period has not elapsed, reports a read of the input
  history, so its output cotangent goes to the read samples and its fresh value gets none. The
  fresh value is inserted when the interval allows, so it gets the inserted sample's cotangent,
  which the history pass-through must not also give the overwritten input sample. fresh_out gets
  the inserted value, which the sensor's cutoff clipped, from the output history.
  """
  worldid, sid = wp.tid()
  hist = sensor_history[worldid % sensor_history.shape[0], sid]
  n = hist[0]
  if n <= 0:
    return
  adr, dim = sensor_adr[sid], sensor_dim[sid]
  delay = sensor_delay[worldid % sensor_delay.shape[0], sid]
  period = sensor_interval[worldid % sensor_interval.shape[0], sid][0]
  buf_offset = sensor_historyadr[worldid % sensor_historyadr.shape[0], sid]
  values_offset = buf_offset + 2 + n
  t = time_in[worldid]
  time_prev = history_in[worldid, buf_offset]
  reads = delay > 0.0 or (period > 0.0 and time_prev + period > t)
  inserts = period <= 0.0 or time_prev + period <= t
  if reads:
    phys, weight = history_adjoint._read_weights(
      history_in, worldid, buf_offset, n, wp.where(delay > 0.0, t - delay, t), hist[1]
    )
    for k in range(4):
      if phys[k] >= 0 and adj_history_out:
        for j in range(dim):
          adj_history_out[worldid, values_offset + phys[k] * dim + j] += weight[k] * sensordata_bar[worldid, adr + j]
    for j in range(dim):
      fresh_bar_out[worldid, adr + j] = 0.0
  if not inserts:
    return
  # history._history_insert_vector's slot and, for an out-of-order insert, its shifted range.
  cursor = int(history_in[worldid, buf_offset + 1])
  i = history._history_find_index(history_in, worldid, buf_offset, n, cursor, t)
  slot = int(-1)
  shift = int(0)
  if i < n:
    phys_i = history._history_physical_index(cursor, n, i)
    if wp.abs(t - history_in[worldid, buf_offset + 2 + phys_i]) < 1.0e-6:
      slot = phys_i
  if slot < 0:
    if i == 0:
      slot = history._history_physical_index(cursor, n, 0)
    elif i == n:
      slot = (cursor + 1) % n
    else:
      slot = history._history_physical_index(cursor, n, i - 1)
      shift = i - 1
  for j in range(dim):
    fresh_out[worldid, adr + j] = history_next[worldid, values_offset + slot * dim + j]
  if not adj_history_next:
    return
  for j in range(dim):
    adj_inserted = adj_history_next[worldid, values_offset + slot * dim + j]
    fresh_bar_out[worldid, adr + j] += adj_inserted
    if adj_history_out:
      adj_history_out[worldid, values_offset + slot * dim + j] -= adj_inserted
      for k in range(shift):
        dst = history._history_physical_index(cursor, n, k)
        src = history._history_physical_index(cursor, n, k + 1)
        adj_dst = adj_history_next[worldid, values_offset + dst * dim + j]
        adj_history_out[worldid, values_offset + dst * dim + j] -= adj_dst
        adj_history_out[worldid, values_offset + src * dim + j] += adj_dst


@wp.kernel
def _any_nonzero(
  # In:
  values: wp.array2d[float],
  # Out:
  any_out: wp.array[int],
):
  worldid, i = wp.tid()
  if values[worldid, i] != 0.0:
    any_out[0] = 1


def _fresh_sensordata(m: Model, d: Data, d_out: Data, ctx: SensorContext) -> tuple[wp.array, wp.array]:
  """Returns the sensors' fresh values, before delay and interval, and their cotangent.

  Cutoffs clip fresh values, so the reverses test them, not the reported values.
  """
  sensordata_bar = d_out.sensordata.grad
  if not ctx.flags.history:
    return d_out.sensordata, sensordata_bar
  fresh, fresh_bar = ctx.fresh, ctx.fresh_bar
  wp.copy(fresh, d_out.sensordata)
  wp.copy(fresh_bar, sensordata_bar)
  wp.launch(
    _sensor_history_vjp,
    dim=(d.nworld, m.nsensor),
    inputs=[
      m.sensor_dim,
      m.sensor_adr,
      m.sensor_history,
      m.sensor_historyadr,
      m.sensor_delay,
      m.sensor_interval,
      d.time,
      d.history,
      d_out.history,
      sensordata_bar,
      d_out.history.grad,
    ],
    outputs=[fresh, fresh_bar, d.history.grad],
  )
  return fresh, fresh_bar


def inertial_backward(m: Model, d_bwd: Data, bc: BackwardContext, res_mass: wp.array | None):
  """Maps the cotangents in bc.adj_xipos, adj_xiquat, adj_subtree_com and adj_cdof to qpos.

  Also to mocap poses, and to inertial parameters whose gradients are enabled. res_mass, when
  body_mass gradients are enabled, holds direct body_mass cotangents, and bc.res_body_inertia those
  of body_inertia; both are written back.
  """
  wp.launch(
    _subtree_com_vjp,
    dim=(d_bwd.nworld, m.nbody),
    inputs=[m.body_parentid, m.body_rootid, m.body_mass, m.body_subtreemass, d_bwd.xipos, bc.adj_subtree_com],
    outputs=[bc.adj_xipos, res_mass],
  )
  smooth_kinematics_adjoint.kinematics_qpos_vjp(
    m,
    d_bwd,
    d_bwd.qpos,
    bc.adj_xipos,
    bc.adj_xiquat,
    bc.adj_cdof,
    bc.adj_subtree_com,
    bc.smooth_ceff,
    bc.smooth_res_dof,
    bc.adj_qpos,
  )
  smooth_kinematics_adjoint.kinematics_mocap_backward(m, d_bwd, bc, scale=1.0)
  ipos_grad = m.body_ipos.requires_grad or m.body_iquat.requires_grad
  if res_mass is not None or ipos_grad:
    wp.launch(
      _root_com_vjp,
      dim=(d_bwd.nworld, m.nbody),
      inputs=[m.body_rootid, m.body_mass, m.body_subtreemass, d_bwd.xipos, bc.smooth_ceff],
      outputs=[res_mass, bc.adj_xipos if ipos_grad else None],
    )
  model_adjoint.inertia_vjp(m, d_bwd, bc, scale=1.0)


def sensor_backward(m: Model, d: Data, d_out: Data, d_bwd: Data, adj_qacc: wp.array, bc: BackwardContext):
  """Adds the sensordata cotangent's qpos, qvel, mocap, qacc and xfrc_applied contributions."""
  ctx = bc.sensor_ctx
  flags = ctx.flags
  sensordata, sensordata_bar = _fresh_sensordata(m, d, d_out, ctx)
  shared = (bc.adj_xipos, bc.adj_xiquat, bc.adj_subtree_com, bc.adj_cdof)
  for array in shared + (bc.sensor_adj_cvel, bc.sensor_adj_cacc, bc.sensor_adj_cdof_dot, bc.sensor_adj_cfrc_int):
    array.zero_()
  for array in (
    bc.sensor_adj_actuator_length,
    bc.sensor_adj_actuator_velocity,
    bc.sensor_adj_actuator_force,
    bc.sensor_adj_qfrc_actuator,
  ):
    array.zero_()
  force_torque, touch = flags.force_torque, flags.touch
  contact_data = flags.contact_data and d_bwd.naconmax
  geometry = contact_data or (flags.geom_distance and d_bwd.naconmax)
  limit_forces = bool(m.sensor_limitfrc_adr.size)
  if force_torque or touch or geometry:
    # Contact sensors, force sensors and geom distance sensors share these contact cotangents.
    for array in (bc.sensor_adj_efc_force, bc.sensor_adj_contact_pos, bc.sensor_adj_contact_frame):
      array.zero_()
  elif limit_forces:
    bc.sensor_adj_efc_force.zero_()
  if geometry:
    bc.sensor_adj_contact_dist.zero_()
  # Direct inertial parameter cotangents, written back before the IFT reuses these buffers.
  res_mass = bc.res_body_mass if m.body_mass.requires_grad else None
  res_inertia = bc.res_body_inertia if m.body_inertia.requires_grad else None
  for array in (res_mass, res_inertia):
    if array is not None:
      array.zero_()
  # The buffers later reverses read when these flags are set are zeroed above, so the reverse below
  # can be skipped without a sensordata cotangent.
  bc.sensor_actuator_cotangent = flags.actuator or (force_torque and flags.spatial_tendons and bool(m.nactuator))
  contact_forces = (force_torque or touch or contact_data) and d_bwd.naconmax and d_bwd.njmax
  noncontact_forces = (force_torque or limit_forces) and d_bwd.njmax
  noslip = m.opt.noslip_iterations > 0
  if noslip and (contact_forces or noncontact_forces):
    # The sensors read noslip's forces, whose reverse consumes this cotangent.
    bc.noslip_sensor_force = True
  elif contact_forces or noncontact_forces:
    bc.sensor_force_cotangent = True

  def reverse():
    _reverse(m, d, d_out, d_bwd, adj_qacc, bc, sensordata, sensordata_bar, res_mass, res_inertia, shared)

  if m.opt.graph_conditional and sensordata_bar.device.is_cuda:
    # Skips the reverse, under graph capture too, when no sensordata cotangent was seeded.
    ctx.cotangent.zero_()
    wp.launch(_any_nonzero, dim=sensordata_bar.shape, inputs=[sensordata_bar], outputs=[ctx.cotangent])
    wp.capture_if(ctx.cotangent, on_true=reverse)
  else:
    reverse()


def _reverse(
  m: Model,
  d: Data,
  d_out: Data,
  d_bwd: Data,
  adj_qacc: wp.array,
  bc: BackwardContext,
  sensordata: wp.array,
  sensordata_bar: wp.array,
  res_mass: wp.array | None,
  res_inertia: wp.array | None,
  shared: tuple[wp.array, ...],
):
  """The sensordata reverse of sensor_backward, which has zeroed its outputs and set its flags."""
  ctx = bc.sensor_ctx
  flags = ctx.flags
  force_torque, touch = flags.force_torque, flags.touch
  contact_data = flags.contact_data and d_bwd.naconmax
  geometry = contact_data or (flags.geom_distance and d_bwd.naconmax)
  limit_forces = bool(m.sensor_limitfrc_adr.size)
  contact_forces = (force_torque or touch or contact_data) and d_bwd.naconmax and d_bwd.njmax
  noncontact_forces = (force_torque or limit_forces) and d_bwd.njmax
  noslip = m.opt.noslip_iterations > 0
  wp.launch(
    _sensor_vjp,
    dim=(d_bwd.nworld, m.nsensor),
    inputs=[
      m.opt.magnetic,
      m.body_rootid,
      m.body_ipos,
      m.body_iquat,
      m.body_mass,
      m.body_subtreemass,
      m.body_inertia,
      m.jnt_qposadr,
      m.jnt_dofadr,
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
      m.ten_J_rownnz,
      m.ten_J_rowadr,
      m.ten_J_colind,
      m.actuator_trntype,
      m.actuator_trnid,
      m.sensor_type,
      m.sensor_datatype,
      m.sensor_objtype,
      m.sensor_objid,
      m.sensor_reftype,
      m.sensor_refid,
      m.sensor_dim,
      m.sensor_adr,
      m.sensor_cutoff,
      m.body_subtreenum,
      d.qpos,
      d.qvel,
      sensordata,
      d_bwd.xipos,
      d_bwd.xiquat,
      d_bwd.subtree_com,
      d_bwd.ten_J,
      d_bwd.cvel,
      d_out.cacc,
      d_out.cfrc_int,
      sensordata_bar,
    ],
    outputs=[
      bc.adj_qpos,
      bc.adj_qvel,
      bc.adj_xipos,
      bc.adj_xiquat,
      bc.adj_subtree_com,
      bc.sensor_adj_cvel,
      bc.sensor_adj_cacc,
      bc.sensor_adj_cfrc_int,
      bc.res_ten_length,
      bc.res_ten_J,
      bc.sensor_adj_actuator_length,
      bc.sensor_adj_actuator_velocity,
      bc.sensor_adj_actuator_force,
      bc.sensor_adj_qfrc_actuator,
      res_mass,
      res_inertia,
      m.body_ipos.grad if m.body_ipos.requires_grad else None,
      m.body_iquat.grad if m.body_iquat.requires_grad else None,
    ],
  )
  if flags.actuator:
    # Actuatorgravcomp joints' qfrc_actuator holds their gravity compensation.
    transmission_adjoint.joint_actuator_gravcomp_backward(m, d_bwd, bc.sensor_adj_qfrc_actuator, bc)
  rangefinder_adjoint.rangefinder_backward(m, d_bwd, sensordata, sensordata_bar, bc)
  tactile_adjoint.tactile_backward(m, d_out, d_bwd, sensordata, sensordata_bar, bc, ctx.tactile)
  if flags.camprojection:
    camera_adjoint.camprojection_backward(m, d_bwd, sensordata, sensordata_bar, bc)
  if flags.moving_cameras:
    camera_adjoint.frame_backward(m, d_out, d_bwd, sensordata, sensordata_bar, bc)
  energy = bool(m.sensor_e_potential or m.sensor_e_kinetic)
  limits = bool(m.sensor_limitpos_adr.size or m.sensor_limitvel_adr.size)
  if energy or limits:
    bc.sensor_adj_dof.zero_()
  if energy:
    bc.sensor_energy_bar.zero_()
    wp.launch(
      _energy_sensor_bar,
      dim=(d_bwd.nworld, m.nsensor),
      inputs=[m.sensor_type, m.sensor_datatype, m.sensor_adr, m.sensor_cutoff, sensordata, sensordata_bar],
      outputs=[bc.sensor_energy_bar],
    )
    gravity_on = not (m.opt.disableflags & DisableBit.GRAVITY)
    spring_on = not (m.opt.disableflags & DisableBit.SPRING)
    wp.launch(
      _energy_body_vjp,
      dim=(d_bwd.nworld, m.nbody),
      inputs=[
        m.opt.gravity,
        m.body_rootid,
        m.body_mass,
        m.body_inertia,
        d_bwd.xipos,
        d_bwd.xiquat,
        d_bwd.subtree_com,
        d_bwd.cvel,
        gravity_on,
        bc.sensor_energy_bar,
      ],
      outputs=[bc.adj_xipos, bc.adj_xiquat, bc.adj_subtree_com, bc.sensor_adj_cvel, res_mass, res_inertia],
    )
    wp.launch(
      _energy_joint_vjp,
      dim=(d_bwd.nworld, m.njnt),
      inputs=[
        m.qpos_spring,
        m.jnt_type,
        m.jnt_qposadr,
        m.jnt_dofadr,
        m.jnt_actuatorid,
        m.jnt_plasticadr,
        m.jnt_stiffness,
        m.jnt_stiffnesspoly,
        m.dof_jntid,
        m.dof_armature,
        m.actuator_trntype,
        m.actuator_trnid,
        m.actuator_armature,
        m.actuator_gear,
        d.qpos,
        d.qvel,
        d.plastic,
        spring_on,
        bc.sensor_energy_bar,
      ],
      outputs=[bc.sensor_adj_dof, bc.adj_qvel, d.plastic.grad],
    )
    if m.ntendon:
      wp.launch(
        _energy_tendon_vjp,
        dim=(d_bwd.nworld, m.ntendon),
        inputs=[
          m.dof_parentid,
          m.tendon_actuatorid,
          m.tendon_plasticadr,
          m.ten_J_rownnz,
          m.ten_J_rowadr,
          m.ten_J_colind,
          m.tendon_stiffness,
          m.tendon_stiffnesspoly,
          m.tendon_armature,
          m.tendon_lengthspring,
          m.actuator_trntype,
          m.actuator_trnid,
          m.actuator_armature,
          m.actuator_gear,
          d.qvel,
          d.plastic,
          d_bwd.ten_J,
          d_bwd.ten_length,
          spring_on,
          bc.sensor_energy_bar,
        ],
        outputs=[bc.adj_qvel, d.plastic.grad, bc.res_ten_length, bc.res_ten_J],
      )
    if m.nflexedge:
      vertex_bar = ctx.vertex_bar
      vertex_bar.zero_()
      wp.launch(
        _energy_flexedge_vjp,
        dim=(d_bwd.nworld, m.nflexedge),
        inputs=[
          m.flex_interp,
          m.flex_vertadr,
          m.flex_edge,
          m.flexedge_length0,
          m.flex_edgestiffness,
          m.flexedge_rigid,
          m.flex_edgeflexid,
          d_bwd.flexvert_xpos,
          spring_on,
          bc.sensor_energy_bar,
        ],
        outputs=[
          vertex_bar,
          m.flex_edgestiffness.grad if m.flex_edgestiffness.requires_grad else None,
          m.flexedge_length0.grad if m.flexedge_length0.requires_grad else None,
        ],
      )
      smooth_flex_adjoint.scatter_vertex_gradients(m, d_bwd, vertex_bar, bc.adj_qpos, bc=bc)
  if limits:
    wp.launch(
      _limit_sensor_vjp,
      dim=(d_bwd.nworld, m.nsensor),
      inputs=[
        m.jnt_type,
        m.jnt_qposadr,
        m.jnt_dofadr,
        m.ten_J_rownnz,
        m.ten_J_rowadr,
        m.ten_J_colind,
        m.tendon_range,
        m.sensor_type,
        m.sensor_datatype,
        m.sensor_objid,
        m.sensor_adr,
        m.sensor_cutoff,
        m.is_sparse,
        d_out.ne,
        d_out.nf,
        d_out.nl,
        d.qpos,
        d.qvel,
        sensordata,
        d_bwd.ten_length,
        d_out.efc.type,
        d_out.efc.id,
        d_out.efc.J_rownnz,
        d_out.efc.J_rowadr,
        d_out.efc.J_colind,
        d_out.efc.J,
        d_out.efc.pos,
        sensordata_bar,
      ],
      outputs=[bc.sensor_adj_dof, bc.adj_qvel, bc.res_ten_J],
    )
  if energy or limits:
    wp.launch(
      smooth_kinematics_adjoint._dof_to_qpos,
      dim=(d_bwd.nworld, m.njnt),
      inputs=[m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d.qpos, bc.sensor_adj_dof],
      outputs=[bc.adj_qpos],
    )
  if contact_data:
    for name in _CONTACT_STAGES:
      adr = getattr(m, name)
      if adr.size:
        _contact_sensor_backward(m, d_out, d_bwd, adr, sensordata_bar, bc, ctx.contact_match[name])
  if force_torque:
    wp.launch(
      _cfrc_body_vjp,
      dim=(d_bwd.nworld, m.nbody),
      inputs=[
        m.body_parentid,
        m.body_rootid,
        m.body_mass,
        m.body_inertia,
        d.xfrc_applied,
        d_bwd.xipos,
        d_bwd.xiquat,
        d_bwd.subtree_com,
        d_bwd.cvel,
        d_out.cacc,
        bc.sensor_adj_cfrc_int,
      ],
      outputs=[
        bc.sensor_adj_cfrc_body,
        bc.adj_xipos,
        bc.adj_xiquat,
        bc.adj_subtree_com,
        bc.sensor_adj_cvel,
        bc.sensor_adj_cacc,
        d.xfrc_applied.grad,
        res_mass,
        res_inertia,
      ],
    )
    wp.launch(
      _cfrc_ext_contact_vjp,
      dim=d_bwd.naconmax,
      inputs=[
        m.ngeom,
        m.opt.cone,
        m.body_rootid,
        m.geom_bodyid,
        m.geom_priority,
        m.geom_friction,
        m.pair_friction,
        m.nxn_pairid,
        d_bwd.subtree_com,
        d_bwd.contact.pos,
        d_bwd.contact.frame,
        d_bwd.contact.friction,
        d_bwd.contact.dim,
        d_bwd.contact.geom,
        d_bwd.contact.efc_address,
        d_bwd.contact.worldid,
        d_out.contact.adhesion,
        d_out.efc.force,
        d_bwd.nacon,
        bc.sensor_adj_cfrc_body,
      ],
      outputs=[
        bc.sensor_adj_efc_force,
        bc.sensor_adj_contact_pos,
        bc.sensor_adj_contact_frame,
        bc.adj_subtree_com,
        m.geom_friction.grad if m.geom_friction.requires_grad else None,
        m.pair_friction.grad if m.pair_friction.requires_grad else None,
      ],
    )
    if m.eq_connect_adr.size or m.eq_wld_adr.size:
      wp.launch(
        _cfrc_ext_equality_vjp,
        dim=(d_bwd.nworld, m.neq),
        inputs=[
          m.nsite,
          m.body_rootid,
          m.body_ipos,
          m.body_iquat,
          m.site_bodyid,
          m.site_pos,
          m.site_quat,
          m.eq_type,
          m.eq_obj1id,
          m.eq_obj2id,
          m.eq_objtype,
          m.eq_data,
          d_out.ne,
          d_bwd.xipos,
          d_bwd.xiquat,
          d_bwd.subtree_com,
          d_out.efc.type,
          d_out.efc.id,
          d_out.efc.force,
          bc.sensor_adj_cfrc_body,
        ],
        outputs=[
          bc.sensor_adj_efc_force,
          bc.adj_xipos,
          bc.adj_xiquat,
          bc.adj_subtree_com,
          m.body_ipos.grad if m.body_ipos.requires_grad else None,
          m.body_iquat.grad if m.body_iquat.requires_grad else None,
        ],
      )
    if flags.spatial_tendons:
      # Their actuators' force cotangents go through the actuator reverse.
      tendon_force_adjoint.wrench_backward(m, d, d_out, d_bwd, adj_qacc, bc)
  if touch:
    wp.launch(
      _touch_vjp,
      dim=(d_bwd.naconmax, m.sensor_touch_adr.size),
      inputs=[
        m.opt.cone,
        m.body_treeid,
        m.geom_bodyid,
        m.site_type,
        m.site_bodyid,
        m.site_size,
        m.flex_dim,
        m.flex_interp,
        m.flex_nodeadr,
        m.flex_nodenum,
        m.flex_vertadr,
        m.flex_elemdataadr,
        m.flex_nodebodyid,
        m.flex_vertbodyid,
        m.flex_elem,
        m.sensor_objid,
        m.sensor_adr,
        m.sensor_cutoff,
        m.sensor_touch_adr,
        sensordata,
        d_bwd.site_xpos,
        d_bwd.site_xquat,
        d_bwd.contact.pos,
        d_bwd.contact.frame,
        d_bwd.contact.dim,
        d_bwd.contact.geom,
        d_bwd.contact.flex,
        d_bwd.contact.elem,
        d_bwd.contact.vert,
        d_bwd.contact.efc_address,
        d_bwd.contact.worldid,
        d_out.efc.force,
        d_bwd.nacon,
        sensordata_bar,
      ],
      outputs=[bc.sensor_adj_efc_force],
    )
  if limit_forces:
    wp.launch(
      _limit_force_vjp,
      dim=(d_bwd.nworld, m.sensor_limitfrc_adr.size),
      inputs=[
        m.sensor_type,
        m.sensor_datatype,
        m.sensor_objid,
        m.sensor_adr,
        m.sensor_cutoff,
        m.sensor_limitfrc_adr,
        d_out.ne,
        d_out.nf,
        d_out.nl,
        sensordata,
        d_out.efc.type,
        d_out.efc.id,
        sensordata_bar,
      ],
      outputs=[bc.sensor_adj_efc_force],
    )
  if m.nv:
    wp.launch(
      _cacc_vjp,
      dim=(d_bwd.nworld, m.nv),
      inputs=[m.dof_bodyid, m.body_subtreenum, d_bwd.qvel, d_bwd.qacc, d_bwd.cdof, d_bwd.cdof_dot, bc.sensor_adj_cacc],
      outputs=[bc.adj_qvel, adj_qacc, bc.adj_cdof, bc.sensor_adj_cdof_dot],
    )
  smooth_adjoint.comvel_backward(m, d_bwd, bc.sensor_adj_cvel, bc.sensor_adj_cdof_dot, bc.adj_qvel, bc)
  inertial_backward(m, d_bwd, bc, res_mass)
  # Later reverses accumulate into these shared buffers.
  for array in shared:
    array.zero_()
  distances = flags.geom_distance and d_bwd.naconmax
  if distances:
    # The forward's per-pair nearest sensor contacts.
    bc.sensor_collision.fill_(0xFFFFFFFFFFFFFFFF)
    wp.launch(
      sensor._sensor_collision,
      dim=d_bwd.naconmax,
      inputs=[
        m.ngeom,
        m.nxn_pairid,
        d_out.contact.dist,
        d_out.contact.geom,
        d_out.contact.worldid,
        d_out.contact.type,
        d_out.nacon,
      ],
      outputs=[bc.sensor_collision],
    )
    wp.launch(
      _geom_distance_vjp,
      dim=(d_bwd.nworld, m.nsensor),
      inputs=[
        m.ngeom,
        m.body_geomnum,
        m.body_geomadr,
        m.geom_type,
        m.sensor_type,
        m.sensor_datatype,
        m.sensor_objtype,
        m.sensor_objid,
        m.sensor_reftype,
        m.sensor_refid,
        m.sensor_adr,
        m.sensor_cutoff,
        m.nxn_pairid,
        sensordata,
        d_out.contact.dist,
        d_out.contact.frame,
        bc.sensor_collision,
        sensordata_bar,
      ],
      outputs=[bc.sensor_adj_contact_dist, bc.sensor_adj_contact_pos, bc.sensor_adj_contact_frame],
    )
  if contact_forces or geometry:
    # Contact geometry, as in contact_constraint_backward but with a direct (positive) cotangent.
    bc.adj_efc_pos.zero_()
    collision_adjoint.contact_qpos_vjp(
      m,
      d_bwd,
      d_bwd.qpos,
      bc.sensor_adj_contact_pos,
      bc.sensor_adj_contact_frame,
      bc.adj_efc_pos,
      bc.adj_subtree_com,
      bc.adj_cdof,
      bc.adj_qpos,
      bc,
      res_contact_dist=bc.sensor_adj_contact_dist if geometry else None,
    )
    if d.mocap_pos.grad is not None or d.mocap_quat.grad is not None:
      smooth_kinematics_adjoint.kinematics_mocap_backward(m, d_bwd, bc, contact=True, scale=1.0)
    for array in shared:
      array.zero_()
  if contact_forces and not noslip:
    # efc_force depends on qacc; its direct partials enter the contact residual.
    constraint_adjoint.contact_force_qacc(m, d_out, d_bwd, bc.sensor_adj_efc_force, adj_qacc)
    if m.nflex:
      collision_flex_adjoint.force_qacc(m, d_out, d_bwd, bc.sensor_adj_efc_force, adj_qacc)
  if noncontact_forces and not noslip:
    # Likewise for limit, friction and equality rows, whose direct partials enter their residuals.
    constraint_adjoint.noncontact_force_qacc(m, d_out, d_bwd, bc.sensor_adj_efc_force, adj_qacc)
