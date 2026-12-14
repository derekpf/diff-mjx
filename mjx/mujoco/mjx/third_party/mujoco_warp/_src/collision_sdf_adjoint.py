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
"""Reverse mode for SDF contacts.

The forward finds each SDF contact by line-searched gradient descent from a Halton point in the
geoms' bounding box overlap: sdf_iterations steps on the sum objective, then one step on the
intersection objective. The contact is that iteration's output, not a converged optimum, so the
reverse differentiates the iteration itself. A witness pass reruns the forward's descents for the
contact's pair, matches the contact to its starting point, and records the accepted iterates and
step sizes. The reverse then walks the steps backwards: each step x' = x - alpha * g(x, pose) is
differentiated at its recorded iterate with its step size fixed, as are the starting point and
the contact's final distance, position and frame.

Octree leaves are found by an integer search with no derivative; the trilinear weights at them are
differentiated. Meshes are not supported: the forward evaluates their SDF by ray casting with a
sign-only gradient, which disagrees with MuJoCo.
"""

import numpy as np
import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import collision_sdf
from mujoco.mjx.third_party.mujoco_warp._src import math
from mujoco.mjx.third_party.mujoco_warp._src.collision_sdf import MeshData
from mujoco.mjx.third_party.mujoco_warp._src.collision_sdf import OptimizationParams
from mujoco.mjx.third_party.mujoco_warp._src.collision_sdf import VolumeData
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import GeomType
from mujoco.mjx.third_party.mujoco_warp._src.types import Model
from mujoco.mjx.third_party.mujoco_warp._src.types import vec8
from mujoco.mjx.third_party.mujoco_warp._src.types import vec8i
from mujoco.mjx.third_party.mujoco_warp._src.types import vec_pluginattr
from mujoco.mjx.third_party.mujoco_warp._src.util_misc import halton
from mujoco.mjx.third_party.mujoco_warp._src.warp_util import cache_kernel
from mujoco.mjx.third_party.mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": False})

# collision_sdf.gradient_step's line search and sdf_narrowphase's initial step.
_ALPHA0 = collision_sdf.LINESEARCH_ALPHA0
_AMIN = collision_sdf.LINESEARCH_AMIN
_RHO = collision_sdf.LINESEARCH_RHO
_WOLFE = collision_sdf.LINESEARCH_C


@wp.struct
class _SdfPair:
  """One SDF contact's geom data, as sdf_narrowphase gathers it."""

  type1: int
  sdf_type1: int
  sdf_type2: int
  attr1: vec_pluginattr
  attr2: vec_pluginattr
  volume1: VolumeData
  volume2: VolumeData


@wp.func(inline=False)
def _leaf(volume: VolumeData, p: wp.vec3) -> int:
  """Returns the octree leaf of collision_sdf.find_oct; an integer search, not differentiated.

  It loops with for, not while: in differentiated callers, Warp's adjoint of a while loop
  replays its condition without its body, which never ends.
  """
  stack = volume.root
  niter = int(100)
  eps = 1.0e-6
  for _iter in range(niter):
    node = stack
    if node == -1:
      return -1
    vmin = volume.oct_aabb[node, 0] - volume.oct_aabb[node, 1]
    vmax = volume.oct_aabb[node, 0] + volume.oct_aabb[node, 1]
    if (
      p[0] + eps < vmin[0]
      or p[0] - eps > vmax[0]
      or p[1] + eps < vmin[1]
      or p[1] - eps > vmax[1]
      or p[2] + eps < vmin[2]
      or p[2] - eps > vmax[2]
    ):
      continue
    coord = wp.cw_div(p - vmin, vmax - vmin)
    leaf = True
    for j in range(8):
      if volume.oct_child[node][j] != -1:
        leaf = False
    if leaf:
      return node
    x = wp.where(coord[0] < 0.5, 0, 1)
    y = wp.where(coord[1] < 0.5, 0, 1)
    z = wp.where(coord[2] < 0.5, 0, 1)
    child = volume.oct_child[node][4 * z + 2 * y + x]
    stack = wp.where(child != -1, child + volume.root, -1)
  return -1


@wp.func
def _trilinear(volume: VolumeData, node: int, point: wp.vec3) -> float:
  """The leaf's trilinear interpolation of collision_sdf.find_oct."""
  vmin = volume.oct_aabb[node, 0] - volume.oct_aabb[node, 1]
  vmax = volume.oct_aabb[node, 0] + volume.oct_aabb[node, 1]
  coord = wp.cw_div(point - vmin, vmax - vmin)
  coeff = volume.oct_coeff[node]
  value = float(0.0)
  for j in range(8):
    weight = (
      wp.where((j & 1) != 0, coord[0], 1.0 - coord[0])
      * wp.where((j & 2) != 0, coord[1], 1.0 - coord[1])
      * wp.where((j & 4) != 0, coord[2], 1.0 - coord[2])
    )
    value += weight * coeff[j]
  return value


@wp.func
def _trilinear_gradient(volume: VolumeData, node: int, point: wp.vec3) -> wp.vec3:
  """The leaf's interpolation gradient of collision_sdf.find_oct with grad=True."""
  vmin = volume.oct_aabb[node, 0] - volume.oct_aabb[node, 1]
  vmax = volume.oct_aabb[node, 0] + volume.oct_aabb[node, 1]
  coord = wp.cw_div(point - vmin, vmax - vmin)
  inv_cell = wp.cw_div(wp.vec3(1.0), vmax - vmin)
  coeff = volume.oct_coeff[node]
  grad = wp.vec3()
  for j in range(8):
    cx = wp.where((j & 1) != 0, coord[0], 1.0 - coord[0])
    cy = wp.where((j & 2) != 0, coord[1], 1.0 - coord[1])
    cz = wp.where((j & 4) != 0, coord[2], 1.0 - coord[2])
    sx = wp.where((j & 1) != 0, 1.0, -1.0)
    sy = wp.where((j & 2) != 0, 1.0, -1.0)
    sz = wp.where((j & 4) != 0, 1.0, -1.0)
    grad += coeff[j] * wp.vec3(sx * cy * cz * inv_cell[0], cx * sy * cz * inv_cell[1], cx * cy * sz * inv_cell[2])
  return grad


@wp.func(inline=False)
def _volume_value(volume: VolumeData, p: wp.vec3) -> float:
  """collision_sdf.sample_volume_sdf with its leaf's trilinear weights differentiable."""
  dist0, point = collision_sdf.box_project(volume.center, volume.half_size, p)
  node = _leaf(volume, point)
  value = dist0 * 1.0
  if node >= 0:
    value += _trilinear(volume, node, point)
  return value


@wp.func(inline=False)
def _volume_gradient(volume: VolumeData, p: wp.vec3) -> wp.vec3:
  """collision_sdf.sample_volume_grad, outside the octree by its forward differences."""
  dist0, point = collision_sdf.box_project(volume.center, volume.half_size, p)
  grad = wp.vec3()
  if dist0 > 0.0:
    h = 1.0e-4
    f = _volume_value(volume, p)
    grad = wp.vec3(
      (_volume_value(volume, p + wp.vec3(h, 0.0, 0.0)) - f) / h,
      (_volume_value(volume, p + wp.vec3(0.0, h, 0.0)) - f) / h,
      (_volume_value(volume, p + wp.vec3(0.0, 0.0, h)) - f) / h,
    )
  else:
    node = _leaf(volume, point)
    if node >= 0:
      grad = _trilinear_gradient(volume, node, point)
  return grad


# collision_sdf's box functions scale vector components in place, whose adjoint Warp doubles.


@wp.func
def _radial_field(a: wp.vec3, x: wp.vec3, size: wp.vec3) -> wp.vec3:
  field = wp.normalize(wp.cw_div(-size, a))
  return wp.vec3(field[0] * wp.sign(x[0]), field[1] * wp.sign(x[1]), field[2] * wp.sign(x[2]))


@wp.func
def _box_value(p: wp.vec3, size: wp.vec3) -> float:
  """collision_sdf.box."""
  a = wp.abs(p) - size
  result = float(0.0)
  if a[0] >= 0.0 or a[1] >= 0.0 or a[2] >= 0.0:
    result = wp.norm_l2(wp.max(a, wp.vec3(0.0))) + wp.min(wp.max(a), 0.0)
  else:
    b = _radial_field(a, p, size)
    t = -wp.cw_div(a, wp.abs(b))
    result = -wp.min(t) * wp.norm_l2(b)
  return result


@wp.func
def _box_gradient(p: wp.vec3, size: wp.vec3) -> wp.vec3:
  """collision_sdf.grad_box."""
  a = wp.abs(p) - size
  result = wp.vec3()
  if wp.max(a) < 0.0:
    result = _radial_field(a, p, size)
  else:
    b = wp.max(a, wp.vec3(0.0))
    c = wp.norm_l2(b)
    s = wp.vec3(wp.where(p[0] < 0.0, -1.0, 1.0), wp.where(p[1] < 0.0, -1.0, 1.0), wp.where(p[2] < 0.0, -1.0, 1.0))
    if c == 0.0:
      g = wp.vec3(wp.where(a[0] == 0.0, s[0], 0.0), wp.where(a[1] == 0.0, s[1], 0.0), wp.where(a[2] == 0.0, s[2], 0.0))
      result = wp.normalize(g)
    else:
      result = wp.vec3(
        wp.where(a[0] > 0.0, b[0] / c * s[0], 0.0),
        wp.where(a[1] > 0.0, b[1] / c * s[1], 0.0),
        wp.where(a[2] > 0.0, b[2] / c * s[2], 0.0),
      )
  return result


def _sdf_functions(type1: int, volume: bool, user: bool):
  """Returns the step and final contracts for a first geom type.

  volume and user say whether SDF geoms may be octree volumes or plugins.
  """

  @wp.func
  def sdf_value(volume_data: VolumeData, attr: vec_pluginattr, sdf_type: int, p: wp.vec3) -> float:
    result = float(0.0)
    if wp.static(volume):
      if sdf_type == -1:
        result = _volume_value(volume_data, p)
    if wp.static(user):
      if sdf_type != -1:
        result = collision_sdf.user_sdf(p, attr, sdf_type)
    return result

  @wp.func
  def sdf_gradient(volume_data: VolumeData, attr: vec_pluginattr, sdf_type: int, p: wp.vec3) -> wp.vec3:
    result = wp.vec3()
    if wp.static(volume):
      if sdf_type == -1:
        result = _volume_gradient(volume_data, p)
    if wp.static(user):
      if sdf_type != -1:
        result = collision_sdf.user_sdf_grad(p, attr, sdf_type)
    return result

  @wp.func
  def value1(pair: _SdfPair, p: wp.vec3, size1: wp.vec3) -> float:
    """collision_sdf.sdf for the first geom; primitives read their size."""
    result = float(0.0)
    if wp.static(type1 == GeomType.PLANE):
      result = p[2]
    if wp.static(type1 == GeomType.SPHERE):
      result = collision_sdf.sphere(p, size1)
    if wp.static(type1 == GeomType.CAPSULE):
      result = collision_sdf.capsule(p, size1)
    if wp.static(type1 == GeomType.CYLINDER):
      result = collision_sdf.cylinder(p, size1)
    if wp.static(type1 == GeomType.BOX):
      result = _box_value(p, size1)
    if wp.static(type1 == GeomType.ELLIPSOID):
      result = collision_sdf.ellipsoid(p, size1)
    if wp.static(type1 == GeomType.SDF):
      result = sdf_value(pair.volume1, pair.attr1, pair.sdf_type1, p)
    return result

  @wp.func
  def gradient1(pair: _SdfPair, p: wp.vec3, size1: wp.vec3) -> wp.vec3:
    """collision_sdf.sdf_grad for the first geom."""
    result = wp.vec3()
    if wp.static(type1 == GeomType.PLANE):
      result = wp.vec3(0.0, 0.0, 1.0)
    if wp.static(type1 == GeomType.SPHERE):
      result = collision_sdf.grad_sphere(p)
    if wp.static(type1 == GeomType.CAPSULE):
      result = collision_sdf.grad_capsule(p, size1)
    if wp.static(type1 == GeomType.CYLINDER):
      result = collision_sdf.grad_cylinder(p, size1)
    if wp.static(type1 == GeomType.BOX):
      result = _box_gradient(p, size1)
    if wp.static(type1 == GeomType.ELLIPSOID):
      result = collision_sdf.grad_ellipsoid(p, size1)
    if wp.static(type1 == GeomType.SDF):
      result = sdf_gradient(pair.volume1, pair.attr1, pair.sdf_type1, p)
    return result

  @wp.func
  def direction(
    # In:
    pair: _SdfPair,
    x: wp.vec3,
    rel_mat: wp.mat33,
    rel_pos: wp.vec3,
    size1: wp.vec3,
    pos1: wp.vec3,
    rot1: wp.mat33,
    intersection: bool,
  ) -> wp.vec3:
    """collision_sdf.compute_grad's objective gradient in the second geom's frame."""
    x1 = rel_mat @ x + rel_pos
    a = value1(pair, x1, size1)
    b = sdf_value(pair.volume2, pair.attr2, pair.sdf_type2, x)
    grad1 = wp.transpose(rel_mat) @ gradient1(pair, x1, size1)
    grad2 = sdf_gradient(pair.volume2, pair.attr2, pair.sdf_type2, x)
    gradient = wp.vec3()
    if intersection:
      if a > b:
        gradient = grad1
      else:
        gradient = grad2
    else:
      gradient = grad2 + grad1
      max_grad = grad2
      if a > b:
        max_grad = grad1
      gradient += max_grad * wp.sign(wp.max(a, b))
    return gradient

  @wp.func
  def step_contract(
    # In:
    x: wp.vec3,
    pos1: wp.vec3,
    quat1: wp.quat,
    pos2: wp.vec3,
    quat2: wp.quat,
    size1: wp.vec3,
    pair: _SdfPair,
    alpha: float,
    intersection: bool,
    x_bar: wp.vec3,
  ):
    """One accepted descent step x - alpha * g(x), contracted with the next iterate's cotangent."""
    rot1 = math.quat_to_mat(quat1)
    rot2 = math.quat_to_mat(quat2)
    rel_mat = wp.transpose(rot1) @ rot2
    rel_pos = wp.transpose(rot1) @ (pos2 - pos1)
    g = direction(pair, x, rel_mat, rel_pos, size1, pos1, rot1, intersection)
    return wp.dot(x - alpha * g, x_bar)

  @wp.func
  def final_contract(
    # In:
    x: wp.vec3,
    pos1: wp.vec3,
    quat1: wp.quat,
    pos2: wp.vec3,
    quat2: wp.quat,
    size1: wp.vec3,
    pair: _SdfPair,
    pos_bar: wp.vec3,
    dist_bar: float,
    frame_bar: wp.mat33,
  ):
    """collision_sdf.gradient_descent's contact from its last iterate, contracted."""
    rot1 = math.quat_to_mat(quat1)
    rot2 = math.quat_to_mat(quat2)
    rel_mat = wp.transpose(rot1) @ rot2
    rel_pos = wp.transpose(rot1) @ (pos2 - pos1)
    x1 = rel_mat @ x + rel_pos
    # Every exit of the intersection step reports max(A, B) at its iterate.
    dist = wp.max(value1(pair, x1, size1), sdf_value(pair.volume2, pair.attr2, pair.sdf_type2, x))
    grad1 = wp.normalize(wp.transpose(rel_mat) @ gradient1(pair, x1, size1))
    grad2 = wp.normalize(sdf_gradient(pair.volume2, pair.attr2, pair.sdf_type2, x))
    normal = rot2 @ wp.normalize(grad1 - grad2)
    pos = rot2 @ x + pos2 - normal * dist / 2.0
    return wp.dot(pos, pos_bar) + dist * dist_bar + wp.ddot(math.make_frame(normal), frame_bar)

  return step_contract, final_contract


@wp.func
def _initial_contract(
  # In:
  pos1: wp.vec3,
  quat1: wp.quat,
  pos2: wp.vec3,
  quat2: wp.quat,
  aabb_pos1: wp.vec3,
  aabb_size1: wp.vec3,
  aabb_pos2: wp.vec3,
  aabb_size2: wp.vec3,
  sample: wp.vec3,
  x_bar: wp.vec3,
):
  """sdf_narrowphase's starting point in the bounding box overlap, contracted."""
  rot1 = math.quat_to_mat(quat1)
  rot2 = math.quat_to_mat(quat2)
  aabb1 = collision_sdf.transform_aabb(aabb_pos1, aabb_size1, wp.vec3(0.0), wp.identity(3, dtype=float))
  aabb2 = collision_sdf.transform_aabb(aabb_pos2, aabb_size2, wp.transpose(rot1) @ (pos2 - pos1), wp.transpose(rot1) @ rot2)
  lower = wp.max(aabb1.min, aabb2.min)
  upper = wp.min(aabb1.max, aabb2.max)
  x_g2 = lower + wp.cw_mul(upper - lower, sample)
  x0 = wp.transpose(rot2) @ (rot1 @ x_g2 + pos1 - pos2)
  return wp.dot(x0, x_bar)


@wp.func
def _halton3(i: int) -> wp.vec3:
  return wp.vec3(halton(i, 2), halton(i, 3), halton(i, 5))


@wp.func
def _pair(
  # Model:
  oct_child: wp.array[vec8i],
  oct_aabb: wp.array2d[wp.vec3],
  oct_coeff: wp.array[vec8],
  geom_type: wp.array[int],
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  mesh_octadr: wp.array[int],
  plugin: wp.array[int],
  plugin_attr: wp.array[vec_pluginattr],
  geom_plugin_index: wp.array[int],
  # In:
  g1: int,
  g2: int,
  worldid: int,
) -> _SdfPair:
  """Gathers a pair's SDF data as sdf_narrowphase does."""
  dataid1 = geom_dataid[worldid % geom_dataid.shape[0], g1]
  dataid2 = geom_dataid[worldid % geom_dataid.shape[0], g2]
  gw = worldid % geom_size.shape[0]
  pair = _SdfPair()
  pair.type1 = geom_type[g1]
  attr1, sdf_type1, volume1, _mesh1 = collision_sdf.get_sdf_params(
    oct_child,
    oct_aabb,
    oct_coeff,
    mesh_octadr,
    plugin,
    plugin_attr,
    pair.type1,
    geom_size[gw, g1],
    geom_plugin_index[g1],
    dataid1,
  )
  attr2, sdf_type2, volume2, _mesh2 = collision_sdf.get_sdf_params(
    oct_child,
    oct_aabb,
    oct_coeff,
    mesh_octadr,
    plugin,
    plugin_attr,
    GeomType.SDF,
    geom_size[gw, g2],
    geom_plugin_index[g2],
    dataid2,
  )
  pair.attr1 = attr1
  pair.attr2 = attr2
  pair.sdf_type1 = sdf_type1
  pair.sdf_type2 = sdf_type2
  pair.volume1 = volume1
  pair.volume2 = volume2
  return pair


@wp.func
def _forward_data(pair: _SdfPair, pos1: wp.vec3, rot1: wp.mat33, pos2: wp.vec3, rot2: wp.mat33):
  """The forward's MeshData arguments; mesh first geoms are refused, so the first is unused."""
  mesh1 = MeshData()
  mesh2 = MeshData()
  mesh2.valid = True
  mesh2.pos = pos2
  mesh2.mat = rot2
  return mesh1, mesh2


@wp.func
def _descent(
  # In:
  pair: _SdfPair,
  x0: wp.vec3,
  pos1: wp.vec3,
  rot1: wp.mat33,
  pos2: wp.vec3,
  rot2: wp.mat33,
  sdf_iterations: int,
  record: bool,
  cid: int,
  # Out:
  point_out: wp.array2d[wp.vec3],
  alpha_out: wp.array2d[float],
):
  """collision_sdf.gradient_descent, recording its accepted iterates and step sizes.

  Returns the contact's distance, position and normal, the number of accepted steps, and the
  number of them on the sum objective.
  """
  mesh1, mesh2 = _forward_data(pair, pos1, rot1, pos2, rot2)
  params = OptimizationParams()
  params.rel_mat = wp.transpose(rot1) * rot2
  params.rel_pos = wp.transpose(rot1) * (pos2 - pos1)
  params.attr1 = pair.attr1
  params.attr2 = pair.attr2
  x = x0
  dist = float(0.0)
  nstep = int(0)
  nsum = int(0)
  for phase in range(2):
    niter = wp.where(phase == 0, sdf_iterations, 1)
    intersection = phase == 1
    dist = float(1.0e10)
    done = bool(False)
    for _i in range(niter):
      if done:
        break
      alpha = float(_ALPHA0)
      x2 = wp.vec3(x[0], x[1], x[2])
      x1 = params.rel_mat * x2 + params.rel_pos
      grad, dist0 = collision_sdf.compute_grad(
        pair.type1,
        x1,
        x2,
        params,
        pair.sdf_type1,
        pair.sdf_type2,
        intersection,
        pair.volume1,
        pair.volume2,
        mesh1,
        mesh2,
      )
      grad_dot = wp.dot(grad, grad)
      if grad_dot < 1.0e-12:
        dist = dist0
        done = True
        continue
      wolfe = -_WOLFE * alpha * grad_dot
      while True:
        alpha *= _RHO
        wolfe *= _RHO
        x = x2 - grad * alpha
        x1 = params.rel_mat * x + params.rel_pos
        dist = collision_sdf.clearance(
          pair.type1,
          x1,
          x,
          params.attr1,
          params.attr2,
          pair.sdf_type1,
          pair.sdf_type2,
          intersection,
          pair.volume1,
          pair.volume2,
          mesh1,
          mesh2,
        )
        if alpha <= _AMIN or (dist - dist0) <= wolfe:
          break
      if dist > dist0:
        dist = dist0
        x = x2
        done = True
        continue
      if record and nstep < alpha_out.shape[1]:
        point_out[cid, nstep] = x2
        alpha_out[cid, nstep] = alpha
      nstep += 1
      if phase == 0:
        nsum += 1
  if record and nstep < point_out.shape[1]:
    point_out[cid, nstep] = x
  x_1 = params.rel_mat * x + params.rel_pos
  grad1 = collision_sdf.sdf_grad(pair.type1, x_1, params.attr1, pair.sdf_type1, pair.volume1, mesh1)
  grad1 = wp.normalize(wp.transpose(params.rel_mat) * grad1)
  grad2 = wp.normalize(collision_sdf.sdf_grad(GeomType.SDF, x, params.attr2, pair.sdf_type2, pair.volume2, mesh2))
  n = rot2 * wp.normalize(grad1 - grad2)
  pos = rot2 * x + pos2 - n * dist / 2.0
  return dist, pos, n, nstep, nsum


@wp.func
def _initial_point(
  # In:
  pos1: wp.vec3,
  rot1: wp.mat33,
  pos2: wp.vec3,
  rot2: wp.mat33,
  aabb_pos1: wp.vec3,
  aabb_size1: wp.vec3,
  aabb_pos2: wp.vec3,
  aabb_size2: wp.vec3,
  i: int,
):
  """sdf_narrowphase's starting point i, or ok=False without bounding box overlap."""
  identity = wp.identity(3, dtype=float)
  aabb1 = collision_sdf.transform_aabb(aabb_pos1, aabb_size1, wp.vec3(0.0), identity)
  aabb2 = collision_sdf.transform_aabb(aabb_pos2, aabb_size2, wp.transpose(rot1) * (pos2 - pos1), wp.transpose(rot1) * rot2)
  lower = wp.max(aabb1.min, aabb2.min)
  upper = wp.min(aabb1.max, aabb2.max)
  ok = lower[0] <= upper[0] and lower[1] <= upper[1] and lower[2] <= upper[2]
  x_g2 = wp.vec3(
    lower[0] + (upper[0] - lower[0]) * halton(i, 2),
    lower[1] + (upper[1] - lower[1]) * halton(i, 3),
    lower[2] + (upper[2] - lower[2]) * halton(i, 5),
  )
  x = rot1 * x_g2 + pos1
  return ok, wp.transpose(rot2) * (x - pos2)


@wp.kernel(module="unique", enable_backward=False)
def _sdf_witness(
  # Model:
  opt_sdf_initpoints: int,
  opt_sdf_iterations: int,
  oct_child: wp.array[vec8i],
  oct_aabb: wp.array2d[wp.vec3],
  oct_coeff: wp.array[vec8],
  geom_type: wp.array[int],
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  geom_aabb: wp.array3d[wp.vec3],
  mesh_octadr: wp.array[int],
  plugin: wp.array[int],
  plugin_attr: wp.array[vec_pluginattr],
  geom_plugin_index: wp.array[int],
  # Data in:
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  contact_dist_in: wp.array[float],
  contact_pos_in: wp.array[wp.vec3],
  contact_frame_in: wp.array[wp.mat33],
  contact_geom_in: wp.array[wp.vec2i],
  contact_worldid_in: wp.array[int],
  nacon_in: wp.array[int],
  # Out:
  sdf_meta_out: wp.array[wp.vec4i],
  sdf_point_out: wp.array2d[wp.vec3],
  sdf_alpha_out: wp.array2d[float],
):
  cid = wp.tid()
  if cid >= nacon_in[0]:
    return
  sdf_meta_out[cid] = wp.vec4i(-1, 0, 0, 0)
  g1, g2 = contact_geom_in[cid][0], contact_geom_in[cid][1]
  if g1 < 0 or g2 < 0 or geom_type[g2] != GeomType.SDF:
    return
  worldid = contact_worldid_in[cid]
  pair = _pair(
    oct_child,
    oct_aabb,
    oct_coeff,
    geom_type,
    geom_dataid,
    geom_size,
    mesh_octadr,
    plugin,
    plugin_attr,
    geom_plugin_index,
    g1,
    g2,
    worldid,
  )
  pos1, pos2 = geom_xpos_in[worldid, g1], geom_xpos_in[worldid, g2]
  rot1, rot2 = math.quat_to_mat(geom_xquat_in[worldid, g1]), math.quat_to_mat(geom_xquat_in[worldid, g2])
  aabbid = worldid % geom_aabb.shape[0]
  target_dist = contact_dist_in[cid]
  target_pos = contact_pos_in[cid]
  target_normal = contact_frame_in[cid][0]

  # The starting point whose descent wrote this contact.
  best = int(-1)
  best_error = float(1.0e30)
  for i in range(opt_sdf_initpoints):
    ok, x0 = _initial_point(
      pos1,
      rot1,
      pos2,
      rot2,
      geom_aabb[aabbid, g1, 0],
      geom_aabb[aabbid, g1, 1],
      geom_aabb[aabbid, g2, 0],
      geom_aabb[aabbid, g2, 1],
      i,
    )
    if not ok:
      return
    dist, pos, n, _nstep, _nsum = _descent(
      pair, x0, pos1, rot1, pos2, rot2, opt_sdf_iterations, False, cid, sdf_point_out, sdf_alpha_out
    )
    error = wp.abs(dist - target_dist) + wp.length(pos - target_pos) + wp.length(math.make_frame(n)[0] - target_normal)
    if error < best_error:
      best_error = error
      best = i
      if error == 0.0:
        break
  scale = wp.max(1.0, wp.length(target_pos))
  if best < 0 or best_error > 1.0e-5 * scale:
    return
  _ok, x0 = _initial_point(
    pos1,
    rot1,
    pos2,
    rot2,
    geom_aabb[aabbid, g1, 0],
    geom_aabb[aabbid, g1, 1],
    geom_aabb[aabbid, g2, 0],
    geom_aabb[aabbid, g2, 1],
    best,
  )
  _dist, _pos, _n, nstep, nsum = _descent(
    pair, x0, pos1, rot1, pos2, rot2, opt_sdf_iterations, True, cid, sdf_point_out, sdf_alpha_out
  )
  sdf_meta_out[cid] = wp.vec4i(best, nstep, nsum, 1)


@cache_kernel
def _sdf_vjp(type1: int, volume: bool, user: bool):
  """Differentiates SDF contacts whose first geom has type1 through their recorded descents."""
  step_contract, final_contract = _sdf_functions(type1, volume, user)

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    oct_child: wp.array[vec8i],
    oct_aabb: wp.array2d[wp.vec3],
    oct_coeff: wp.array[vec8],
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    geom_aabb: wp.array3d[wp.vec3],
    mesh_octadr: wp.array[int],
    plugin: wp.array[int],
    plugin_attr: wp.array[vec_pluginattr],
    geom_plugin_index: wp.array[int],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    contact_geom_in: wp.array[wp.vec2i],
    contact_efc_address_in: wp.array2d[int],
    contact_worldid_in: wp.array[int],
    nacon_in: wp.array[int],
    # In:
    sdf_meta: wp.array[wp.vec4i],
    sdf_point: wp.array2d[wp.vec3],
    sdf_alpha: wp.array2d[float],
    adj_contact_pos: wp.array[wp.vec3],
    adj_contact_frame: wp.array[wp.mat33],
    res_efc_pos: wp.array2d[float],
    adj_contact_dist: wp.array[float],
    # Out:
    geom_size_grad_out: wp.array2d[wp.vec3],
    adj_geom_xpos_out: wp.array2d[wp.vec3],
    adj_geom_xquat_out: wp.array2d[wp.quat],
    unmatched_out: wp.array[int],
  ):
    cid = wp.tid()
    if cid >= nacon_in[0]:
      return
    g1, g2 = contact_geom_in[cid][0], contact_geom_in[cid][1]
    if g1 < 0 or g2 < 0 or geom_type[g2] != GeomType.SDF or geom_type[g1] != wp.static(type1):
      return
    worldid = contact_worldid_in[cid]
    pos_bar = adj_contact_pos[cid] if adj_contact_pos else wp.vec3()
    frame_bar = adj_contact_frame[cid] if adj_contact_frame else wp.mat33()
    efc = contact_efc_address_in[cid, 0]
    dist_bar = float(0.0)
    if efc >= 0:
      dist_bar = res_efc_pos[worldid, efc]
    if adj_contact_dist:
      dist_bar += adj_contact_dist[cid]
    if dist_bar == 0.0 and pos_bar == wp.vec3() and frame_bar == wp.mat33():
      return
    meta = sdf_meta[cid]
    if meta[3] == 0:
      # No descent reproduced the contact.
      wp.atomic_add(unmatched_out, worldid, 1)  # kernel_analyzer: ignore[atomic]
      return
    pair = _pair(
      oct_child,
      oct_aabb,
      oct_coeff,
      geom_type,
      geom_dataid,
      geom_size,
      mesh_octadr,
      plugin,
      plugin_attr,
      geom_plugin_index,
      g1,
      g2,
      worldid,
    )
    p1, p2 = geom_xpos_in[worldid, g1], geom_xpos_in[worldid, g2]
    q1, q2 = geom_xquat_in[worldid, g1], geom_xquat_in[worldid, g2]
    s1 = geom_size[worldid % geom_size.shape[0], g1]
    nstep, nsum = meta[1], meta[2]

    final = wp.grad(final_contract)(sdf_point[cid, nstep], p1, q1, p2, q2, s1, pair, pos_bar, dist_bar, frame_bar)
    x_bar = final[0]
    p1_bar, q1_bar, p2_bar, q2_bar, s1_bar = final[1], final[2], final[3], final[4], final[5]
    for k in range(nstep - 1, -1, -1):
      step = wp.grad(step_contract)(sdf_point[cid, k], p1, q1, p2, q2, s1, pair, sdf_alpha[cid, k], k >= nsum, x_bar)
      x_bar = step[0]
      p1_bar += step[1]
      q1_bar += step[2]
      p2_bar += step[3]
      q2_bar += step[4]
      s1_bar += step[5]
    aabbid = worldid % geom_aabb.shape[0]
    start = wp.grad(_initial_contract)(
      p1,
      q1,
      p2,
      q2,
      geom_aabb[aabbid, g1, 0],
      geom_aabb[aabbid, g1, 1],
      geom_aabb[aabbid, g2, 0],
      geom_aabb[aabbid, g2, 1],
      _halton3(meta[0]),
      x_bar,
    )
    p1_bar += start[0]
    q1_bar += start[1]
    p2_bar += start[2]
    q2_bar += start[3]

    wp.atomic_add(adj_geom_xpos_out, worldid, g1, p1_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_geom_xquat_out, worldid, g1, q1_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_geom_xpos_out, worldid, g2, p2_bar)  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_geom_xquat_out, worldid, g2, q2_bar)  # kernel_analyzer: ignore[atomic]
    if wp.static(type1 != GeomType.SDF and type1 != GeomType.MESH and type1 != GeomType.PLANE):
      if geom_size_grad_out:
        wp.atomic_add(geom_size_grad_out, worldid % geom_size_grad_out.shape[0], g1, s1_bar)  # kernel_analyzer: ignore[atomic]

  return kernel


def create_scratch(m: Model, naconmax: int) -> dict:
  """Allocates per-contact descent records for SDF contacts."""
  nrow = naconmax if m.has_sdf_geom else 0
  nstep = int(m.opt.sdf_iterations) + 1
  return {
    "sdf_meta": wp.zeros(nrow, dtype=wp.vec4i),
    "sdf_point": wp.zeros((nrow, nstep + 1), dtype=wp.vec3),
    "sdf_alpha": wp.zeros((nrow, nstep), dtype=float),
  }


@event_scope
def contact_vjp(
  m: Model,
  d_out: Data,
  ctx,
  adj_contact_pos: wp.array,
  adj_contact_frame: wp.array,
  res_efc_pos: wp.array2d[float],
  adj_contact_dist: wp.array | None,
  adj_geom_xpos: wp.array2d[wp.vec3],
  adj_geom_xquat: wp.array2d[wp.quat],
  unmatched: wp.array[int],
):
  """Accumulates SDF contacts' pose cotangents through their recorded descents.

  Contacts with a cotangent that no recorded descent reproduces are counted in unmatched.
  """
  if ctx.sdf_alpha.shape[1] < int(m.opt.sdf_iterations) + 1:
    raise ValueError("opt.sdf_iterations grew after the backward context was created; create a new context")
  model = [
    m.oct_child,
    m.oct_aabb,
    m.oct_coeff,
    m.geom_type,
    m.geom_dataid,
    m.geom_size,
    m.geom_aabb,
    m.mesh_octadr,
    m.plugin,
    m.plugin_attr,
    m.geom_plugin_index,
  ]
  naconmax = d_out.contact.pos.shape[0]
  wp.launch(
    _sdf_witness,
    dim=naconmax,
    inputs=[int(m.opt.sdf_initpoints), int(m.opt.sdf_iterations)]
    + model
    + [d_out.geom_xpos, d_out.geom_xquat, d_out.contact.dist, d_out.contact.pos, d_out.contact.frame, d_out.contact.geom]
    + [d_out.contact.worldid, d_out.nacon],
    outputs=[ctx.sdf_meta, ctx.sdf_point, ctx.sdf_alpha],
  )
  types = m.geom_type.numpy()
  plugins = m.geom_plugin_index.numpy()
  sdf_geom = types == GeomType.SDF
  volume, user = bool(np.any(sdf_geom & (plugins < 0))), bool(np.any(sdf_geom & (plugins >= 0)))
  # Heightfield-SDF and mesh-SDF pairs are refused upstream.
  pair_count = m.geom_pair_type_count
  for type1 in sorted(set(int(t) for t in types) - {int(GeomType.HFIELD), int(GeomType.MESH)}):
    if not pair_count[math.upper_trid_index(len(GeomType), type1, int(GeomType.SDF))]:
      continue
    wp.launch(
      _sdf_vjp(type1, volume, user),
      dim=naconmax,
      inputs=model
      + [d_out.geom_xpos, d_out.geom_xquat, d_out.contact.geom, d_out.contact.efc_address, d_out.contact.worldid, d_out.nacon]
      + [ctx.sdf_meta, ctx.sdf_point, ctx.sdf_alpha, adj_contact_pos, adj_contact_frame, res_efc_pos, adj_contact_dist],
      outputs=[m.geom_size.grad, adj_geom_xpos, adj_geom_xquat, unmatched],
    )
