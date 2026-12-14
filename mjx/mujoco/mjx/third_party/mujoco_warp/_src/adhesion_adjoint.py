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
"""Residual reverse of passive contact adhesion and body (adhesion actuator) transmissions.

passive._qfrc_adhesion applies adhesion * normal at each adhesive contact to the contact's two
bodies, and smooth._transmission_body_moment makes a body transmission's moment -1/ncon times the
sum of its contacts' normal Jacobians (pyramid rows average back to the normal row). Both are
c * n . (J2 w - J1 w) at a contact point for a weight w over DOFs (lam, or the actuator moment's
cotangent): chain sums of w * cdof. Their contact frame and position cotangents, and the cdof and
root COM cotangents, map to qpos through collision_adjoint.contact_qpos_vjp.
"""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import collision_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import equality_adjoint
from mujoco.mjx.third_party.mujoco_warp._src import smooth_kinematics_adjoint
from mujoco.mjx.third_party.mujoco_warp._src.types import BackwardContext
from mujoco.mjx.third_party.mujoco_warp._src.types import ContactType
from mujoco.mjx.third_party.mujoco_warp._src.types import Data
from mujoco.mjx.third_party.mujoco_warp._src.types import DisableBit
from mujoco.mjx.third_party.mujoco_warp._src.types import Model

wp.set_module_options({"enable_backward": False})


@wp.func
def _normal_contract(
  # In:
  pos: wp.vec3,
  frame: wp.mat33,
  com1: wp.vec3,
  com2: wp.vec3,
  chain1: wp.spatial_vector,
  chain2: wp.spatial_vector,
  scale: float,
):
  """Returns scale * n . (J2 w - J1 w) at a contact, with chainN = sum w * cdof for body N."""
  normal = wp.vec3(frame[0, 0], frame[0, 1], frame[0, 2])
  relative = equality_adjoint._point_motion(chain2, pos - com2) - equality_adjoint._point_motion(chain1, pos - com1)
  return scale * wp.dot(normal, relative)


@wp.func
def _chain(
  # Model:
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  dof_parentid: wp.array[int],
  # Data in:
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  weight: wp.array2d[float],
  offset: int,
  worldid: int,
  bodyid: int,
) -> wp.spatial_vector:
  """Returns sum weight[offset + dof] * cdof over the body's ancestor DOFs."""
  chain = wp.spatial_vector()
  weld = body_weldid[bodyid]
  if weld <= 0:
    return chain
  dofid = body_dofadr[weld] + body_dofnum[weld] - 1
  while dofid >= 0:
    chain += weight[worldid, offset + dofid] * cdof_in[worldid, dofid]
    dofid = dof_parentid[dofid]
  return chain


@wp.func
def _scatter(
  # Model:
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  dof_parentid: wp.array[int],
  # In:
  weight: wp.array2d[float],
  offset: int,
  worldid: int,
  bodyid: int,
  chain_bar: wp.spatial_vector,
  # Out:
  adj_cdof_out: wp.array2d[wp.spatial_vector],
):
  weld = body_weldid[bodyid]
  if weld <= 0:
    return
  dofid = body_dofadr[weld] + body_dofnum[weld] - 1
  while dofid >= 0:
    wp.atomic_add(adj_cdof_out, worldid, dofid, weight[worldid, offset + dofid] * chain_bar)  # kernel_analyzer: ignore[atomic]
    dofid = dof_parentid[dofid]


@wp.func
def _body_contact(
  # Model:
  geom_bodyid: wp.array[int],
  flg_adhesion: bool,
  # Data in:
  contact_dist_in: wp.array[float],
  contact_includemargin_in: wp.array[float],
  contact_geom_in: wp.array[wp.vec2i],
  contact_efc_address_in: wp.array2d[int],
  contact_type_in: wp.array[int],
  contact_adhesion_in: wp.array[float],
  # In:
  conid: int,
  bodyid: int,
) -> bool:
  """Whether smooth._transmission_body_moment counts a contact for a body."""
  ctype = contact_type_in[conid]
  if not (ctype & ContactType.CONSTRAINT):
    return False
  geom = contact_geom_in[conid]
  if geom[0] < 0 or geom[1] < 0:
    return False
  if geom_bodyid[geom[0]] != bodyid and geom_bodyid[geom[1]] != bodyid:
    return False
  exclude = contact_dist_in[conid] >= contact_includemargin_in[conid]
  if flg_adhesion:
    exclude = exclude and contact_adhesion_in[conid] == 0.0
  exclude = exclude and not (ctype & ContactType.SPECULATIVE)
  return exclude or contact_efc_address_in[conid, 0] >= 0


@wp.kernel
def _body_ncon(
  # Model:
  geom_bodyid: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  nacttrnbody: int,
  flg_adhesion: bool,
  actuator_trntype_body_adr: wp.array[int],
  # Data in:
  contact_dist_in: wp.array[float],
  contact_includemargin_in: wp.array[float],
  contact_geom_in: wp.array[wp.vec2i],
  contact_efc_address_in: wp.array2d[int],
  contact_worldid_in: wp.array[int],
  contact_type_in: wp.array[int],
  contact_adhesion_in: wp.array[float],
  nacon_in: wp.array[int],
  # Out:
  ncon_out: wp.array2d[int],
):
  conid = wp.tid()
  if conid >= nacon_in[0]:
    return
  for k in range(nacttrnbody):
    bodyid = actuator_trnid[actuator_trntype_body_adr[k]][0]
    if _body_contact(
      geom_bodyid,
      flg_adhesion,
      contact_dist_in,
      contact_includemargin_in,
      contact_geom_in,
      contact_efc_address_in,
      contact_type_in,
      contact_adhesion_in,
      conid,
      bodyid,
    ):
      wp.atomic_add(ncon_out, contact_worldid_in[conid], k, 1)  # kernel_analyzer: ignore[atomic]


@wp.kernel
def _adhesion_vjp(
  # Model:
  opt_disableflags: int,
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  dof_parentid: wp.array[int],
  geom_bodyid: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  nacttrnbody: int,
  flg_adhesion: bool,
  actuator_trntype_body_adr: wp.array[int],
  # Data in:
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  moment_rowadr_in: wp.array2d[int],
  contact_dist_in: wp.array[float],
  contact_pos_in: wp.array[wp.vec3],
  contact_frame_in: wp.array[wp.mat33],
  contact_includemargin_in: wp.array[float],
  contact_geom_in: wp.array[wp.vec2i],
  contact_efc_address_in: wp.array2d[int],
  contact_worldid_in: wp.array[int],
  contact_type_in: wp.array[int],
  contact_adhesion_in: wp.array[float],
  nacon_in: wp.array[int],
  # In:
  lam: wp.array2d[float],
  adj_moment: wp.array2d[float],
  ncon: wp.array2d[int],
  passive: bool,
  # Out:
  adj_cdof_out: wp.array2d[wp.spatial_vector],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  adj_contact_pos_out: wp.array[wp.vec3],
  adj_contact_frame_out: wp.array[wp.mat33],
):
  conid = wp.tid()
  if conid >= nacon_in[0]:
    return
  geom = contact_geom_in[conid]
  if geom[0] < 0 or geom[1] < 0:
    return
  worldid = contact_worldid_in[conid]
  pos = contact_pos_in[conid]
  frame = contact_frame_in[conid]
  pos_bar = wp.vec3(0.0)
  frame_bar = wp.mat33(0.0)

  # Passive adhesion: -(lam . qfrc) with qfrc = J1^T (a n) - J2^T (a n) on the weld bodies.
  adhesion = contact_adhesion_in[conid]
  if passive and adhesion != 0.0 and (contact_type_in[conid] & ContactType.CONSTRAINT):
    body1 = body_weldid[geom_bodyid[geom[0]]]
    body2 = body_weldid[geom_bodyid[geom[1]]]
    root1, root2 = body_rootid[body1], body_rootid[body2]
    chain1 = _chain(body_weldid, body_dofnum, body_dofadr, dof_parentid, cdof_in, lam, 0, worldid, body1)
    chain2 = _chain(body_weldid, body_dofnum, body_dofadr, dof_parentid, cdof_in, lam, 0, worldid, body2)
    grads = wp.grad(_normal_contract)(
      pos, frame, subtree_com_in[worldid, root1], subtree_com_in[worldid, root2], chain1, chain2, adhesion
    )
    pos_bar += grads[0]
    frame_bar += grads[1]
    wp.atomic_add(adj_subtree_com_out, worldid, root1, grads[2])  # kernel_analyzer: ignore[atomic]
    wp.atomic_add(adj_subtree_com_out, worldid, root2, grads[3])  # kernel_analyzer: ignore[atomic]
    _scatter(body_weldid, body_dofnum, body_dofadr, dof_parentid, lam, 0, worldid, body1, grads[4], adj_cdof_out)
    _scatter(body_weldid, body_dofnum, body_dofadr, dof_parentid, lam, 0, worldid, body2, grads[5], adj_cdof_out)

  # Body transmissions: -(moment_bar . moment) with moment = -(1/ncon) sum n . (J2 - J1).
  if not (opt_disableflags & DisableBit.ACTUATION):
    for k in range(nacttrnbody):
      actid = actuator_trntype_body_adr[k]
      bodyid = actuator_trnid[actid][0]
      if not _body_contact(
        geom_bodyid,
        flg_adhesion,
        contact_dist_in,
        contact_includemargin_in,
        contact_geom_in,
        contact_efc_address_in,
        contact_type_in,
        contact_adhesion_in,
        conid,
        bodyid,
      ):
        continue
      count = ncon[worldid, k]
      offset = moment_rowadr_in[worldid, actid]  # dense rows: entry offset + dof
      trn_body1, trn_body2 = int(geom_bodyid[geom[0]]), int(geom_bodyid[geom[1]])
      trn_root1, trn_root2 = body_rootid[trn_body1], body_rootid[trn_body2]
      trn_chain1 = _chain(body_weldid, body_dofnum, body_dofadr, dof_parentid, cdof_in, adj_moment, offset, worldid, trn_body1)
      trn_chain2 = _chain(body_weldid, body_dofnum, body_dofadr, dof_parentid, cdof_in, adj_moment, offset, worldid, trn_body2)
      trn_grads = wp.grad(_normal_contract)(
        pos,
        frame,
        subtree_com_in[worldid, trn_root1],
        subtree_com_in[worldid, trn_root2],
        trn_chain1,
        trn_chain2,
        1.0 / float(count),
      )
      pos_bar += trn_grads[0]
      frame_bar += trn_grads[1]
      wp.atomic_add(adj_subtree_com_out, worldid, trn_root1, trn_grads[2])  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(adj_subtree_com_out, worldid, trn_root2, trn_grads[3])  # kernel_analyzer: ignore[atomic]
      _scatter(
        body_weldid, body_dofnum, body_dofadr, dof_parentid, adj_moment, offset, worldid, trn_body1, trn_grads[4], adj_cdof_out
      )
      _scatter(
        body_weldid, body_dofnum, body_dofadr, dof_parentid, adj_moment, offset, worldid, trn_body2, trn_grads[5], adj_cdof_out
      )
  adj_contact_pos_out[conid] = pos_bar
  adj_contact_frame_out[conid] = frame_bar


def adhesion_backward(m: Model, d: Data, d_bwd: Data, lam: wp.array, bc: BackwardContext):
  """Adds passive adhesion's and body transmissions' residual VJPs to bc.res_qpos."""
  passive = bool(m.flg_adhesion) and (m.opt.disableflags & (DisableBit.SPRING | DisableBit.DAMPER)) != (
    DisableBit.SPRING | DisableBit.DAMPER
  )
  if not (passive or m.nacttrnbody) or not d_bwd.naconmax:
    return
  bc.adh_ncon.zero_()
  if m.nacttrnbody:
    wp.launch(
      _body_ncon,
      dim=d_bwd.naconmax,
      inputs=[
        m.geom_bodyid,
        m.actuator_trnid,
        m.nacttrnbody,
        m.flg_adhesion,
        m.actuator_trntype_body_adr,
        d_bwd.contact.dist,
        d_bwd.contact.includemargin,
        d_bwd.contact.geom,
        d_bwd.contact.efc_address,
        d_bwd.contact.worldid,
        d_bwd.contact.type,
        d_bwd.contact.adhesion,
        d_bwd.nacon,
      ],
      outputs=[bc.adh_ncon],
    )
  shared = (bc.adj_cdof, bc.adj_subtree_com, bc.adj_efc_pos)
  for array in shared:
    array.zero_()
  wp.launch(
    _adhesion_vjp,
    dim=d_bwd.naconmax,
    inputs=[
      m.opt.disableflags,
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.dof_parentid,
      m.geom_bodyid,
      m.actuator_trnid,
      m.nacttrnbody,
      m.flg_adhesion,
      m.actuator_trntype_body_adr,
      d_bwd.subtree_com,
      d_bwd.cdof,
      d_bwd.moment_rowadr,
      d_bwd.contact.dist,
      d_bwd.contact.pos,
      d_bwd.contact.frame,
      d_bwd.contact.includemargin,
      d_bwd.contact.geom,
      d_bwd.contact.efc_address,
      d_bwd.contact.worldid,
      d_bwd.contact.type,
      d_bwd.contact.adhesion,
      d_bwd.nacon,
      lam,
      bc.trn_adj_moment,
      bc.adh_ncon,
      passive,
    ],
    outputs=[bc.adj_cdof, bc.adj_subtree_com, bc.adh_adj_contact_pos, bc.adh_adj_contact_frame],
  )
  collision_adjoint.contact_qpos_vjp(
    m,
    d_bwd,
    d.qpos,
    bc.adh_adj_contact_pos,
    bc.adh_adj_contact_frame,
    bc.adj_efc_pos,
    bc.adj_subtree_com,
    bc.adj_cdof,
    bc.res_qpos,
    bc,
  )
  if d.mocap_pos.grad is not None or d.mocap_quat.grad is not None:
    smooth_kinematics_adjoint.kinematics_mocap_backward(m, d_bwd, bc, contact=True)
  # Later reverses accumulate into these shared buffers.
  for array in shared:
    array.zero_()
