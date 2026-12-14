//! The M2 pose evaluator: poses each rig from its `AnimationPlayer` and the baked [`PoseSource`],
//! matching `bevy_animation` 0.18.1's `animate_targets` bit for bit. Per bone and property, the
//! contributing nodes (weight not 0, mask clear, channel keyed) fold in ascending node index by
//! `acc = interpolate(acc, v, w / total)`, and an unkeyed property keeps its value.

use benilla_assets::{ModelAnimations, ModelSkeleton, PoseSource};
use bevy::animation::animatable::Animatable;
use bevy::app::AnimationSystems;
use bevy::math::Affine3A;
use bevy::prelude::*;
use bevy::transform::TransformSystems;

use super::AnimParked;
use crate::vis_chain::VisChainOnly;

/// A rig's pose buffer, one local per bone in skeleton order, on the `AnimationPlayer`'s entity;
/// writers raise [`Self::pose_dirty`], and `compose` folds the locals into model space.
#[derive(Component)]
pub struct RigPose {
    /// The model frame: the holder, its conform node or a mounted rider's seat anchor.
    pub joints_root: Entity,
    /// Per-bone local TRS, in skeleton order.
    pub locals: Vec<Transform>,
    /// Per-bone model-space affines, `flags & 0x7` arm included; the anchors are seated from these.
    pub model: Vec<Affine3A>,
    pub parents: Vec<i16>,
    /// The bone's billboard flag (`0x08/0x10/0x20/0x40`), faced to the camera by the world pass.
    pub(crate) kinds: Vec<Option<benilla_formats::BillboardKind>>,
    /// Bone flags `0x1/0x2/0x4`: how the parent matrix is rebuilt from the model root.
    pub(crate) arms: Vec<Option<benilla_formats::ParentArm>>,
    /// Bind-pose local translations, the pivots the arm preserves; `locals` hold the animated ones.
    pub(crate) binds: Vec<Vec3>,
    pub(crate) has_billboard: bool,
    /// A bone carries a `flags & 0x7` parent arm, so [`Self::compose`] runs the arm loop.
    pub(crate) has_parent_arm: bool,
    /// A bone billboards or uses `ParentBasis::UnitNormalize` (which does not commute with
    /// non-unit root scale), so the world pass must run `rig_worlds_slices` instead of
    /// `root_aff * model[b]`.
    pub(crate) needs_world_walk: bool,
    /// Consumer anchors by bone, children of [`Self::joints_root`], re-seated by the compose pass.
    pub anchors: Vec<(u16, Entity)>,
    /// Last composed model affine per anchor in [`Self::anchors`]: skips `to_scale_rotation_translation`
    /// when an anchor's bone matrix did not change.
    pub(crate) last_anchor_models: Vec<Option<Affine3A>>,
    /// Pre-decomposed anchor transforms written in parallel by `compose_rig_models`.
    pub(crate) anchor_transforms: Vec<(Entity, Transform)>,
    /// `locals` changed since the last world pass; starts raised so the bind pose is written.
    pub pose_dirty: bool,
    /// True when every bone's parent precedes it (`parents[i] < i`), enabling partial-prefix
    /// [`Self::compose`] starting at [`Self::compose_from`].
    pub(crate) all_parent_sorted: bool,
    /// Earliest bone index dirtied since the last [`Self::compose`]; defaults to `0` so direct
    /// external `pose_dirty = true` writes always compose from bone 0.
    pub(crate) compose_from: u16,
    /// Last single-clip `(clip_idx, mask)` evaluated on this rig; allows skipping constant bones
    /// on consecutive frames of the same clip when [`Self::post_touched`] is false.
    pub(crate) last_single_clip: Option<(usize, u64)>,
    /// Set by `PosePost` writers (`apply_global_sequences`, `apply_body_twist`) whenever they
    /// mutate `locals`, ensuring the next evaluation restores any constant channels they touched.
    pub post_touched: bool,
    /// Distance-LOD rate gate: when set for this frame, pose evaluation, global sequences, and
    /// model compose skip this rig while its clocks keep advancing.
    pub lod_skip: bool,
    /// Reusable scratch buffer for parallel palette-row computation in `finalize_rig_worlds`.
    pub(crate) palette_scratch: Vec<[f32; 4]>,
    /// Origin paired with `palette_scratch` on the parallel finalize lane.
    pub(crate) palette_origin: Vec3,
    /// Bone count written to `palette_scratch` this frame (0 when not queued).
    pub(crate) palette_n: u32,
    /// Reusable per-rig scratch buffers for special-bone (`billboard`/`parent_arm`) world passes.
    pub(crate) worlds_scratch: Vec<GlobalTransform>,
    pub(crate) touched_scratch: Vec<bool>,
    /// Memoized `(node_idx, seek_bits, weight_bits)` of the last pose evaluation (up to 4 active
    /// clips, covering single-clip + hand-grip overlays): skips re-sampling clamped/corpse/paused
    /// rigs whose active inputs did not advance.
    pub(crate) last_eval: [(usize, u32, u32); 4],
    pub(crate) last_eval_len: u8,
    /// Last camera orientation basis finalized for billboard rigs; skips billboard-only world
    /// passes when the camera did not rotate.
    pub(crate) last_cam_basis: Option<(Vec3, Vec3, Vec3)>,
    /// Last `joints_root` affine finalized into `RigPalettes`: ignores spurious `Changed<GlobalTransform>`
    /// ticks from Bevy's transform propagation on stationary roots.
    pub(crate) last_root_affine: Option<Affine3A>,
    /// Last rebased `root_rel` affine finalized into `RigPalettes`: when a non-special-bone rig
    /// translates without rotating or changing pose, `root_rel` is identical and only the 16-byte
    /// rig origin needs updating (skipping all bone matrix multiplies and palette row uploads).
    pub(crate) last_root_rel: Option<Affine3A>,
    /// Transient per-frame marker set by `finalize_rig_worlds` Pass 2 when only `palette_origin`
    /// changed and existing palette rows remain bit-exact.
    pub(crate) origin_only: bool,
    /// Transient per-frame marker set by `finalize_rig_worlds` Pass 1 and consumed by Pass 2.
    pub(crate) needs_finalize: bool,
    /// Bumped each time [`Self::compose`] writes `model`, letting `write_rig_riders` skip
    /// stationary rigs without recomposing attachment transforms.
    pub(crate) model_version: u32,
    /// Bumped each time `finalize_rig_worlds` refreshes this rig's world pose or `last_root_affine`.
    pub(crate) world_version: u32,
    /// Cached `(ibp_asset_id, Some(pivots))` when all inverse bind poses are pure translations
    /// (reading 16-byte `Vec3A` pivots instead of 64-byte `Mat4`s in `finalize_rig_worlds`), or
    /// `None` when any matrix has rotation/scale.
    pub(crate) ibp_pivots_cache: Option<(
        AssetId<bevy::mesh::skinning::SkinnedMeshInverseBindposes>,
        Option<Vec<bevy::math::Vec3A>>,
    )>,
}

impl RigPose {
    /// The rig at bind pose, composed; anchors come from [`Self::anchor_for`].
    pub fn new(joints_root: Entity, skeleton: &ModelSkeleton) -> Self {
        let locals: Vec<Transform> = skeleton
            .joints
            .iter()
            .map(|j| Transform::from_translation(j.local_translation))
            .collect();
        let parents: Vec<i16> = skeleton.joints.iter().map(|j| j.parent).collect();
        let all_parent_sorted = parents
            .iter()
            .enumerate()
            .all(|(i, &p)| p < 0 || (p as usize) < i);
        let mut rig = Self {
            joints_root,
            model: vec![Affine3A::IDENTITY; locals.len()],
            locals,
            parents,
            kinds: skeleton.joints.iter().map(|j| j.billboard).collect(),
            arms: skeleton.joints.iter().map(|j| j.parent_arm).collect(),
            binds: skeleton
                .joints
                .iter()
                .map(|j| j.local_translation)
                .collect(),
            has_billboard: skeleton.joints.iter().any(|j| j.billboard.is_some()),
            has_parent_arm: skeleton.joints.iter().any(|j| j.parent_arm.is_some()),
            needs_world_walk: skeleton.joints.iter().any(|j| {
                j.billboard.is_some()
                    || matches!(
                        j.parent_arm,
                        Some(a) if a.basis == benilla_formats::ParentBasis::UnitNormalize
                    )
            }),
            anchors: Vec::new(),
            last_anchor_models: Vec::new(),
            anchor_transforms: Vec::new(),
            pose_dirty: true,
            all_parent_sorted,
            compose_from: 0,
            last_single_clip: None,
            post_touched: false,
            lod_skip: false,
            palette_scratch: Vec::new(),
            palette_origin: Vec3::ZERO,
            palette_n: 0,
            worlds_scratch: Vec::new(),
            touched_scratch: Vec::new(),
            last_eval: [(0, 0, 0); 4],
            last_eval_len: 0,
            last_cam_basis: None,
            last_root_affine: None,
            last_root_rel: None,
            origin_only: false,
            needs_finalize: false,
            model_version: 0,
            world_version: 0,
            ibp_pivots_cache: None,
        };
        rig.compose();
        rig
    }

    /// Mark a bone mutated by a `PosePost` writer (e.g. body twist) so the model compose includes
    /// it and the next clip evaluation restores any constant channel it overwrote.
    #[inline]
    pub fn mark_post_bone_dirty(&mut self, bone: usize) {
        let b = bone as u16;
        if self.pose_dirty {
            self.compose_from = self.compose_from.min(b);
        } else {
            self.compose_from = b;
            self.pose_dirty = true;
        }
        self.post_touched = true;
    }

    /// Fold `locals` into `model`, the `flags & 0x7` arm included since the anchors are seated
    /// from it; a model frame is a similarity, so this agrees with the world pass's arm. M2 bones
    /// are parent-sorted; a malformed child whose parent follows it composes from the root.
    pub(crate) fn compose(&mut self) {
        self.model_version = self.model_version.wrapping_add(1);
        let start = if self.all_parent_sorted {
            (self.compose_from as usize).min(self.locals.len())
        } else {
            0
        };
        self.compose_from = 0;
        #[inline(always)]
        fn mul_local(parent: Affine3A, tf: &Transform) -> Affine3A {
            if tf.rotation == Quat::IDENTITY && tf.scale == Vec3::ONE {
                Affine3A {
                    matrix3: parent.matrix3,
                    translation: parent.matrix3 * bevy::math::Vec3A::from(tf.translation)
                        + parent.translation,
                }
            } else if tf.scale == Vec3::ONE {
                let local = Affine3A::from_rotation_translation(tf.rotation, tf.translation);
                parent * local
            } else {
                parent * tf.compute_affine()
            }
        }
        #[inline(always)]
        fn to_affine(tf: &Transform) -> Affine3A {
            if tf.rotation == Quat::IDENTITY && tf.scale == Vec3::ONE {
                Affine3A::from_translation(tf.translation)
            } else if tf.scale == Vec3::ONE {
                Affine3A::from_rotation_translation(tf.rotation, tf.translation)
            } else {
                tf.compute_affine()
            }
        }
        if !self.has_parent_arm {
            for i in start..self.locals.len() {
                let tf = &self.locals[i];
                let p = self.parents[i];
                self.model[i] = if p >= 0 && (p as usize) < i {
                    mul_local(self.model[p as usize], tf)
                } else {
                    to_affine(tf)
                };
            }
            return;
        }
        for i in start..self.locals.len() {
            let tf = &self.locals[i];
            let p = self.parents[i];
            let has_parent = p >= 0 && (p as usize) < i;
            self.model[i] = match self.arms[i] {
                Some(arm) => {
                    let parent = if has_parent {
                        self.model[p as usize]
                    } else {
                        Affine3A::IDENTITY
                    };
                    let arm_mx = crate::billboard::parent_arm_matrix(
                        arm,
                        parent,
                        Affine3A::IDENTITY,
                        self.binds[i],
                    );
                    mul_local(arm_mx, tf)
                }
                None if has_parent => mul_local(self.model[p as usize], tf),
                None => to_affine(tf),
            };
        }
    }

    /// For a rig drawn by an off-world camera (a portrait booth): drops the billboard kinds, which
    /// the world pass would face to the `WorldCamera`; the camera-free parent arms stay.
    pub fn without_camera_billboards(mut self) -> Self {
        self.kinds.iter_mut().for_each(|k| *k = None);
        self.has_billboard = false;
        self.needs_world_walk = self.arms.iter().any(|a| {
            matches!(
                a,
                Some(a) if a.basis == benilla_formats::ParentBasis::UnitNormalize
            )
        });
        self
    }

    /// The anchor entity for `bone`, spawned on first demand at the current composed pose under
    /// [`Self::joints_root`]; `rig` is the [`RigPose`] holder.
    pub fn anchor_for(
        &mut self,
        commands: &mut Commands,
        rig: Entity,
        bone: u16,
    ) -> Option<Entity> {
        if let Some(&(_, anchor)) = self.anchors.iter().find(|&&(b, _)| b == bone) {
            return Some(anchor);
        }
        let m = self.model.get(bone as usize)?;
        let (scale, rotation, translation) = m.to_scale_rotation_translation();
        // Chain-only visibility: the anchor draws nothing, but its subtree inherits the hide.
        let anchor = commands
            .spawn((
                Transform {
                    translation,
                    rotation,
                    scale,
                },
                Visibility::default(),
                RigAnchor { rig, bone },
            ))
            .vis_chain_only()
            .id();
        commands.entity(self.joints_root).add_child(anchor);
        self.anchors.push((bone, anchor));
        Some(anchor)
    }

    /// The world point `offset` under `bone` at the composed pose, without an anchor entity; it
    /// skips the camera billboard, which no attachment point or event marker sits on.
    pub fn posed_point(
        &self,
        root_global: &GlobalTransform,
        bone: u16,
        offset: Vec3,
    ) -> Option<Vec3> {
        let m = self.model.get(bone as usize)?;
        Some(
            root_global
                .affine()
                .transform_point3(m.transform_point3(offset)),
        )
    }
}

/// On every consumer anchor: the rig and bone it stands for. The body twist's model-frame walk
/// splices through it (a mounted rider's chain crosses the mount's seat bone).
#[derive(Component)]
pub struct RigAnchor {
    /// The rig holder, the entity carrying [`RigPose`].
    pub rig: Entity,
    pub bone: u16,
}

/// On a rig's `joints_root` inside another rig's anchor subtree (a rider's seat anchor under the
/// mount's attachment-0 anchor): the world pass re-finalizes the rig after re-seating the subtree.
#[derive(Component)]
pub struct RigFrame(pub Entity);

/// One active animation's evaluation inputs, resolved against the rig's [`PoseSource`].
#[derive(Clone, Copy)]
struct Active {
    /// `AnimationNodeIndex::index()`, the sort key that reproduces Bevy's blend order.
    node: usize,
    clip: usize,
    mask: u64,
    weight: f32,
    seek: f32,
    /// The merge walk's position in the clip's bone list.
    cursor: usize,
}

/// Pose every live rig where `animate_targets` runs, after `advance_animations`.
fn evaluate_rig_poses(
    mut rigs: Query<(&AnimationPlayer, &ModelAnimations, &mut RigPose), Without<AnimParked>>,
) {
    // Parallel with fixed small batches so 150-bone players spread evenly across threads instead
    // of clumping behind a large low-bone doodad archetype.
    rigs.par_iter_mut()
        .batching_strategy(bevy::ecs::batching::BatchingStrategy::fixed(8))
        .for_each(|(player, anims, mut rig)| {
            if rig.lod_skip {
                return;
            }
            let src = &anims.pose;
            // Fast stack storage for up to 4 active animations (covers 99.99% of rigs: base +
            // cross-fade + hand-grip/upper overlays), avoiding `thread_local! RefCell` overhead.
            let mut stack_buf = [Active {
                node: 0,
                clip: 0,
                mask: 0,
                weight: 0.0,
                seek: 0.0,
                cursor: 0,
            }; 4];
            let mut stack_len = 0usize;
            let mut spill: Option<Vec<Active>> = None;
            for (&node, anim) in player.playing_animations() {
                // Bevy's exact gate: a weight of literal 0.0 skips the node (paused does not).
                if anim.weight() == 0.0 {
                    continue;
                }
                let Some(pn) = src.node(node) else { continue };
                if src.clips.get(pn.clip as usize).is_none() {
                    continue;
                }
                let entry = Active {
                    node: node.index(),
                    clip: pn.clip as usize,
                    mask: pn.mask,
                    weight: anim.weight(),
                    seek: anim.seek_time(),
                    cursor: 0,
                };
                if let Some(ref mut v) = spill {
                    v.push(entry);
                } else if stack_len < 4 {
                    stack_buf[stack_len] = entry;
                    stack_len += 1;
                } else {
                    let mut v = Vec::with_capacity(8);
                    v.extend_from_slice(&stack_buf);
                    v.push(entry);
                    spill = Some(v);
                }
            }
            let active: &mut [Active] = match spill.as_mut() {
                Some(v) => v.as_mut_slice(),
                None => &mut stack_buf[..stack_len],
            };
            if active.len() > 1 {
                active.sort_unstable_by_key(|a| a.node);
            }
            if active.is_empty() {
                rig.last_eval_len = 0;
                rig.last_single_clip = None;
                return;
            }
            // Skip re-sampling clamped/corpse/paused rigs (including weapon-holding rigs with
            // constant hand-grip overlays) when all active `(node, seek, weight)` match.
            if active.len() <= 4 {
                let same = rig.last_eval_len as usize == active.len()
                    && !rig.pose_dirty
                    && !rig.post_touched
                    && active.iter().enumerate().all(|(i, a)| {
                        let w = if active.len() == 1 {
                            0
                        } else {
                            a.weight.to_bits()
                        };
                        rig.last_eval[i] == (a.node, a.seek.to_bits(), w)
                    });
                if same {
                    return;
                }
                rig.last_eval_len = active.len() as u8;
                for (i, a) in active.iter().enumerate() {
                    let w = if active.len() == 1 {
                        0
                    } else {
                        a.weight.to_bits()
                    };
                    rig.last_eval[i] = (a.node, a.seek.to_bits(), w);
                }
            } else {
                rig.last_eval_len = 0;
            }
            let was_dirty = rig.pose_dirty;
            let mut min_dirty = u16::MAX;
            match active {
                [one] => {
                    let clip = &src.clips[one.clip];
                    let same_clip =
                        rig.last_single_clip == Some((one.clip, one.mask)) && !rig.post_touched;
                    rig.last_single_clip = Some((one.clip, one.mask));
                    rig.post_touched = false;
                    let mut any_changed = false;
                    #[inline(always)]
                    fn apply_bone(
                        clip: &benilla_assets::PoseClip,
                        pb: &benilla_assets::FlatPoseBone,
                        seek: f32,
                        locals: &mut [Transform],
                        any_changed: &mut bool,
                        min_dirty: &mut u16,
                    ) {
                        let Some(tf) = locals.get_mut(pb.bone as usize) else {
                            return;
                        };
                        let mut touched = false;
                        if let Some(v) = clip.sample_vec3(pb.translation, seek) {
                            if tf.translation != v {
                                tf.translation = v;
                                touched = true;
                            }
                        }
                        if let Some(v) = clip.sample_quat(pb.rotation, seek) {
                            if tf.rotation != v {
                                tf.rotation = v;
                                touched = true;
                            }
                        }
                        if let Some(v) = clip.sample_vec3(pb.scale, seek) {
                            if tf.scale != v {
                                tf.scale = v;
                                touched = true;
                            }
                        }
                        if touched {
                            *any_changed = true;
                            *min_dirty = (*min_dirty).min(pb.bone);
                        }
                    }
                    if same_clip {
                        if one.mask == 0 {
                            for &idx in &clip.animated_bones {
                                apply_bone(
                                    clip,
                                    &clip.bones[idx as usize],
                                    one.seek,
                                    &mut rig.locals,
                                    &mut any_changed,
                                    &mut min_dirty,
                                );
                            }
                        } else {
                            for &idx in &clip.animated_bones {
                                let pb = &clip.bones[idx as usize];
                                if src.bone_masks.get(pb.bone as usize).copied().unwrap_or(0)
                                    & one.mask
                                    != 0
                                {
                                    continue;
                                }
                                apply_bone(
                                    clip,
                                    pb,
                                    one.seek,
                                    &mut rig.locals,
                                    &mut any_changed,
                                    &mut min_dirty,
                                );
                            }
                        }
                    } else if one.mask == 0 {
                        for pb in &clip.bones {
                            apply_bone(
                                clip,
                                pb,
                                one.seek,
                                &mut rig.locals,
                                &mut any_changed,
                                &mut min_dirty,
                            );
                        }
                    } else {
                        for pb in &clip.bones {
                            if src.bone_masks.get(pb.bone as usize).copied().unwrap_or(0)
                                & one.mask
                                != 0
                            {
                                continue;
                            }
                            apply_bone(
                                clip,
                                pb,
                                one.seek,
                                &mut rig.locals,
                                &mut any_changed,
                                &mut min_dirty,
                            );
                        }
                    }
                    if any_changed {
                        if !was_dirty {
                            rig.compose_from = min_dirty;
                        }
                        rig.pose_dirty = true;
                    }
                }
                many => {
                    rig.last_single_clip = None;
                    rig.post_touched = false;
                    if let Some(first_dirty) = blend_rig(src, many, &mut rig) {
                        if !was_dirty {
                            rig.compose_from = first_dirty;
                        }
                        rig.pose_dirty = true;
                    }
                }
            }
        });
}

/// Several animations: merge-walk the bone-sorted clips, folding each property in node order.
/// Fast-paths the common character case (1 unmasked base clip + 1..N single-bit masked overlays
/// such as `hand_close`): writes the ~95% of bones masked out by every overlay directly from the
/// base clip in a single scan while recording the ~5–15 unmasked base indices for the exact
/// node-ordered blend, and tracks `min_dirty` so constant overlays never spuriously dirty poses.
fn blend_rig(src: &PoseSource, active: &mut [Active], rig: &mut RigPose) -> Option<u16> {
    let mut min_dirty = u16::MAX;
    if let Some(base_idx) = active.iter().position(|a| a.mask == 0) {
        if active
            .iter()
            .enumerate()
            .all(|(i, a)| i == base_idx || a.mask.is_power_of_two())
        {
            let combined_mask = active.iter().fold(0u64, |acc, a| acc | a.mask);
            if combined_mask != 0 {
                let base_clip = &src.clips[active[base_idx].clip];
                let base_seek = active[base_idx].seek;
                let base_bones = &base_clip.bones;
                // Collect indices of base bones touched by at least one overlay during the single
                // pass over `base_bones`, avoiding a second full scan of ~150 base bones.
                let mut base_unmasked_stack = [0usize; 32];
                let mut base_unmasked_len = 0usize;
                let mut base_unmasked_spill: Option<Vec<usize>> = None;
                for (pb_idx, pb) in base_bones.iter().enumerate() {
                    let b = pb.bone as usize;
                    let bm = src.bone_masks.get(b).copied().unwrap_or(0);
                    if (bm & combined_mask) == combined_mask {
                        if let Some(tf) = rig.locals.get_mut(b) {
                            let mut touched = false;
                            if let Some(v) = base_clip.sample_vec3(pb.translation, base_seek) {
                                if tf.translation != v {
                                    tf.translation = v;
                                    touched = true;
                                }
                            }
                            if let Some(v) = base_clip.sample_quat(pb.rotation, base_seek) {
                                if tf.rotation != v {
                                    tf.rotation = v;
                                    touched = true;
                                }
                            }
                            if let Some(v) = base_clip.sample_vec3(pb.scale, base_seek) {
                                if tf.scale != v {
                                    tf.scale = v;
                                    touched = true;
                                }
                            }
                            if touched {
                                min_dirty = min_dirty.min(pb.bone);
                            }
                        }
                    } else if let Some(ref mut v) = base_unmasked_spill {
                        v.push(pb_idx);
                    } else if base_unmasked_len < 32 {
                        base_unmasked_stack[base_unmasked_len] = pb_idx;
                        base_unmasked_len += 1;
                    } else {
                        let mut v = Vec::with_capacity(64);
                        v.extend_from_slice(&base_unmasked_stack);
                        v.push(pb_idx);
                        base_unmasked_spill = Some(v);
                    }
                }
                let base_unmasked: &[usize] = match base_unmasked_spill.as_deref() {
                    Some(v) => v,
                    None => &base_unmasked_stack[..base_unmasked_len],
                };
                // Advance overlay cursors past bones masked out by all overlays.
                for (i, a) in active.iter_mut().enumerate() {
                    if i == base_idx {
                        continue;
                    }
                    let bones = &src.clips[a.clip].bones;
                    while let Some(pb) = bones.get(a.cursor) {
                        let bm = src.bone_masks.get(pb.bone as usize).copied().unwrap_or(0);
                        if (bm & combined_mask) == combined_mask {
                            a.cursor += 1;
                        } else {
                            break;
                        }
                    }
                }
                let mut base_pos = 0usize;
                loop {
                    let mut min_bone: Option<u16> =
                        base_unmasked.get(base_pos).map(|&idx| base_bones[idx].bone);
                    for (i, a) in active.iter().enumerate() {
                        if i == base_idx {
                            continue;
                        }
                        if let Some(pb) = src.clips[a.clip].bones.get(a.cursor) {
                            min_bone = Some(match min_bone {
                                Some(m) => m.min(pb.bone),
                                None => pb.bone,
                            });
                        }
                    }
                    let Some(bone) = min_bone else { break };
                    let bone_mask = src.bone_masks.get(bone as usize).copied().unwrap_or(0);
                    let mut translation: Option<(Vec3, f32)> = None;
                    let mut rotation: Option<(Quat, f32)> = None;
                    let mut scale: Option<(Vec3, f32)> = None;
                    for (i, a) in active.iter_mut().enumerate() {
                        if i == base_idx {
                            let Some(&idx) = base_unmasked.get(base_pos) else {
                                continue;
                            };
                            let pb = &base_bones[idx];
                            if pb.bone != bone {
                                continue;
                            }
                            base_pos += 1;
                            fold(
                                &mut translation,
                                base_clip.sample_vec3(pb.translation, a.seek),
                                a.weight,
                            );
                            fold(
                                &mut rotation,
                                base_clip.sample_quat(pb.rotation, a.seek),
                                a.weight,
                            );
                            fold(
                                &mut scale,
                                base_clip.sample_vec3(pb.scale, a.seek),
                                a.weight,
                            );
                            continue;
                        }
                        let clip = &src.clips[a.clip];
                        let bones = &clip.bones;
                        let Some(pb) = bones.get(a.cursor).filter(|b| b.bone == bone) else {
                            continue;
                        };
                        a.cursor += 1;
                        while let Some(next_pb) = bones.get(a.cursor) {
                            let nbm = src
                                .bone_masks
                                .get(next_pb.bone as usize)
                                .copied()
                                .unwrap_or(0);
                            if (nbm & combined_mask) == combined_mask {
                                a.cursor += 1;
                            } else {
                                break;
                            }
                        }
                        if bone_mask & a.mask != 0 {
                            continue;
                        }
                        fold(
                            &mut translation,
                            clip.sample_vec3(pb.translation, a.seek),
                            a.weight,
                        );
                        fold(
                            &mut rotation,
                            clip.sample_quat(pb.rotation, a.seek),
                            a.weight,
                        );
                        fold(&mut scale, clip.sample_vec3(pb.scale, a.seek), a.weight);
                    }
                    if translation.is_none() && rotation.is_none() && scale.is_none() {
                        continue;
                    }
                    let Some(tf) = rig.locals.get_mut(bone as usize) else {
                        continue;
                    };
                    let mut touched = false;
                    if let Some((v, _)) = translation {
                        if tf.translation != v {
                            tf.translation = v;
                            touched = true;
                        }
                    }
                    if let Some((v, _)) = rotation {
                        if tf.rotation != v {
                            tf.rotation = v;
                            touched = true;
                        }
                    }
                    if let Some((v, _)) = scale {
                        if tf.scale != v {
                            tf.scale = v;
                            touched = true;
                        }
                    }
                    if touched {
                        min_dirty = min_dirty.min(bone);
                    }
                }
                return (min_dirty != u16::MAX).then_some(min_dirty);
            }
        }
    }
    while let Some(bone) = active
        .iter()
        .filter_map(|a| src.clips[a.clip].bones.get(a.cursor).map(|b| b.bone))
        .min()
    {
        let bone_mask = src.bone_masks.get(bone as usize).copied().unwrap_or(0);
        let mut translation: Option<(Vec3, f32)> = None;
        let mut rotation: Option<(Quat, f32)> = None;
        let mut scale: Option<(Vec3, f32)> = None;
        for a in active.iter_mut() {
            let clip = &src.clips[a.clip];
            let Some(pb) = clip.bones.get(a.cursor).filter(|b| b.bone == bone) else {
                continue;
            };
            a.cursor += 1;
            if bone_mask & a.mask != 0 {
                continue; // masked out: no contribution, but the cursor advanced
            }
            fold(
                &mut translation,
                clip.sample_vec3(pb.translation, a.seek),
                a.weight,
            );
            fold(
                &mut rotation,
                clip.sample_quat(pb.rotation, a.seek),
                a.weight,
            );
            fold(&mut scale, clip.sample_vec3(pb.scale, a.seek), a.weight);
        }
        if translation.is_none() && rotation.is_none() && scale.is_none() {
            continue;
        }
        let Some(tf) = rig.locals.get_mut(bone as usize) else {
            continue;
        };
        let mut touched = false;
        if let Some((v, _)) = translation {
            if tf.translation != v {
                tf.translation = v;
                touched = true;
            }
        }
        if let Some((v, _)) = rotation {
            if tf.rotation != v {
                tf.rotation = v;
                touched = true;
            }
        }
        if let Some((v, _)) = scale {
            if tf.scale != v {
                tf.scale = v;
                touched = true;
            }
        }
        if touched {
            min_dirty = min_dirty.min(bone);
        }
    }
    (min_dirty != u16::MAX).then_some(min_dirty)
}

/// Bevy's blend register: the first contribution lands whole, each later one at `w / total`.
#[inline]
fn fold<T: Animatable>(register: &mut Option<(T, f32)>, sample: Option<T>, weight: f32) {
    let Some(v) = sample else { return };
    *register = Some(match register.take() {
        None => (v, weight),
        Some((acc, total)) => {
            let total = total + weight;
            (T::interpolate(&acc, &v, weight / total), total)
        }
    });
}

/// Register the evaluator in `animate_targets`' window, before the pose post-passes.
pub fn plugin(app: &mut App) {
    app.add_systems(
        PostUpdate,
        evaluate_rig_poses
            .in_set(AnimationSystems)
            .after(bevy::animation::advance_animations)
            .before(TransformSystems::Propagate),
    );
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use benilla_assets::{bone_target_id, PoseBone, PoseClip, PoseTrack};
    use bevy::animation::animation_curves::{AnimatableCurve, AnimatableKeyframeCurve};
    use bevy::animation::graph::{AnimationGraph, AnimationGraphHandle, AnimationNodeIndex};
    use bevy::animation::transition::AnimationTransitions;
    use bevy::animation::{animated_field, AnimatedBy, AnimationClip};

    use super::*;

    #[derive(Clone, Default)]
    struct ClipSpec {
        bones: Vec<(u16, BoneSpec)>,
        /// The `add_clip_with_mask` mask (0 = unmasked).
        mask: u64,
    }
    #[derive(Clone, Default)]
    struct BoneSpec {
        t: Vec<(f32, Vec3)>,
        r: Vec<(f32, Quat)>,
        s: Vec<(f32, Vec3)>,
    }

    /// Build the graph, clips and pose source from specs, as `m2.rs` does.
    fn build(
        app: &mut App,
        specs: &[ClipSpec],
        bone_masks: Vec<u64>,
    ) -> (Handle<AnimationGraph>, Vec<AnimationNodeIndex>, PoseSource) {
        let mut graph = AnimationGraph::new();
        let root = graph.root;
        let mut pose = PoseSource {
            bone_masks,
            ..Default::default()
        };
        // Mirror the graph's mask groups from the baked bone bits (group g ⇔ bit g).
        for (i, &bits) in pose.bone_masks.iter().enumerate() {
            for g in 0..8 {
                if bits & (1 << g) != 0 {
                    graph.add_target_to_mask_group(bone_target_id(i as u16), g);
                }
            }
        }
        let mut nodes = Vec::new();
        for spec in specs {
            let mut clip = AnimationClip::default();
            let mut pclip = PoseClip::default();
            for (bone, bs) in &spec.bones {
                let target = bone_target_id(*bone);
                if bs.t.len() >= 2 {
                    clip.add_curve_to_target(
                        target,
                        AnimatableCurve::new(
                            animated_field!(Transform::translation),
                            AnimatableKeyframeCurve::new(bs.t.iter().copied()).unwrap(),
                        ),
                    );
                }
                if bs.r.len() >= 2 {
                    clip.add_curve_to_target(
                        target,
                        AnimatableCurve::new(
                            animated_field!(Transform::rotation),
                            AnimatableKeyframeCurve::new(bs.r.iter().copied()).unwrap(),
                        ),
                    );
                }
                if bs.s.len() >= 2 {
                    clip.add_curve_to_target(
                        target,
                        AnimatableCurve::new(
                            animated_field!(Transform::scale),
                            AnimatableKeyframeCurve::new(bs.s.iter().copied()).unwrap(),
                        ),
                    );
                }
                pclip.push(PoseBone {
                    bone: *bone,
                    translation: if bs.t.len() >= 2 {
                        PoseTrack::new(&bs.t)
                    } else {
                        PoseTrack::default()
                    },
                    rotation: if bs.r.len() >= 2 {
                        PoseTrack::new(&bs.r)
                    } else {
                        PoseTrack::default()
                    },
                    scale: if bs.s.len() >= 2 {
                        PoseTrack::new(&bs.s)
                    } else {
                        PoseTrack::default()
                    },
                });
            }
            let handle = app
                .world_mut()
                .resource_mut::<Assets<AnimationClip>>()
                .add(clip);
            let clip_idx = pose.clips.len() as u32;
            pose.clips.push(pclip);
            let node = if spec.mask == 0 {
                graph.add_clip(handle, 1.0, root)
            } else {
                graph.add_clip_with_mask(handle, spec.mask, 1.0, root)
            };
            pose.set_node(node, clip_idx, spec.mask);
            nodes.push(node);
        }
        let graph = app
            .world_mut()
            .resource_mut::<Assets<AnimationGraph>>()
            .add(graph);
        (graph, nodes, pose)
    }

    fn model_anims(graph: Handle<AnimationGraph>, pose: PoseSource) -> ModelAnimations {
        ModelAnimations {
            graph,
            clips: Vec::new(),
            playable_animation_lookup: Vec::new(),
            animation_lookup: Vec::new(),
            hand_close: [None, None],
            global_bones: Vec::new(),
            first_seq: None,
            pose: std::sync::Arc::new(pose),
        }
    }

    /// The Bevy oracle rig and the evaluator's joint-less rig: `(oracle, oracle_joints, ours)`.
    fn twin_rigs(
        app: &mut App,
        nbones: u16,
        graph: &Handle<AnimationGraph>,
        pose: &PoseSource,
    ) -> (Entity, Vec<Entity>, Entity) {
        let spawn_root = |app: &mut App| {
            app.world_mut()
                .spawn((
                    Transform::default(),
                    AnimationPlayer::default(),
                    AnimationTransitions::new(),
                    AnimationGraphHandle(graph.clone()),
                ))
                .id()
        };
        let oracle = spawn_root(app);
        let oracle_joints: Vec<Entity> = (0..nbones)
            .map(|i| {
                app.world_mut()
                    .spawn((
                        Transform::default(),
                        ChildOf(oracle),
                        bone_target_id(i),
                        AnimatedBy(oracle),
                    ))
                    .id()
            })
            .collect();
        let ours = spawn_root(app);
        let skeleton = ModelSkeleton {
            joints: (0..nbones)
                .map(|_| benilla_assets::ModelJoint {
                    parent: -1,
                    local_translation: Vec3::ZERO,
                    billboard: None,
                    parent_arm: None,
                })
                .collect(),
            spine_bone: None,
            head_bone: None,
        };
        app.world_mut().entity_mut(ours).insert((
            model_anims(graph.clone(), pose.clone()),
            RigPose::new(ours, &skeleton),
        ));
        (oracle, oracle_joints, ours)
    }

    fn app() -> App {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            bevy::animation::AnimationPlugin,
        ));
        plugin(&mut app);
        app
    }

    /// Every bone's local is bit-equal between the oracle's joints and the evaluator's `locals`.
    #[track_caller]
    fn assert_twins_equal(app: &mut App, oracle_joints: &[Entity], ours: Entity) {
        let rig = app.world().entity(ours).get::<RigPose>().unwrap();
        for (i, &a) in oracle_joints.iter().enumerate() {
            let ta = *app.world().entity(a).get::<Transform>().unwrap();
            assert_eq!(ta, rig.locals[i], "bone {i} diverged (oracle vs evaluator)");
        }
    }

    fn step(app: &mut App, secs: f32) {
        std::thread::sleep(Duration::from_secs_f32(secs));
        app.update();
    }

    fn drive(
        app: &mut App,
        rigs: &[Entity],
        f: impl Fn(&mut AnimationPlayer, &mut AnimationTransitions),
    ) {
        for &rig in rigs {
            let mut e = app.world_mut().entity_mut(rig);
            // Take transitions out to appease the borrow checker, run, put back.
            let mut tr = e.take::<AnimationTransitions>().unwrap();
            {
                let player = e.get_mut::<AnimationPlayer>().unwrap();
                f(player.into_inner(), &mut tr);
            }
            e.insert(tr);
        }
    }

    /// One looping clip, with a bone it never keys: both paths leave that bone at its spawn value.
    #[test]
    fn single_clip_matches_animate_targets() {
        let mut app = app();
        let spec = ClipSpec {
            bones: vec![
                (
                    0,
                    BoneSpec {
                        t: vec![(0.0, Vec3::ZERO), (0.4, Vec3::X), (0.8, Vec3::Y)],
                        r: vec![(0.0, Quat::IDENTITY), (0.8, Quat::from_rotation_y(2.0))],
                        s: vec![],
                    },
                ),
                (
                    1,
                    BoneSpec {
                        t: vec![],
                        r: vec![
                            (0.1, Quat::from_rotation_x(0.4)),
                            (0.5, Quat::from_rotation_z(-1.2)),
                        ],
                        s: vec![(0.0, Vec3::ONE), (0.8, Vec3::splat(2.0))],
                    },
                ),
            ],
            mask: 0,
        };
        let (graph, nodes, pose) = build(&mut app, &[spec], vec![0, 0, 0]);
        let (oracle, oj, ours) = twin_rigs(&mut app, 3, &graph, &pose);
        // One warm-up frame: Bevy's `ThreadedAnimationGraphs` builds on the graph asset's `Added`
        // event, so `animate_targets` skips the spawn frame.
        app.update();
        drive(&mut app, &[oracle, ours], |p, _| {
            p.play(nodes[0]).repeat();
        });
        for _ in 0..5 {
            step(&mut app, 0.05);
            assert_twins_equal(&mut app, &oj, ours);
        }
    }

    #[test]
    fn crossfade_matches_animate_targets() {
        let mut app = app();
        let walk = ClipSpec {
            bones: vec![(
                0,
                BoneSpec {
                    t: vec![(0.0, Vec3::ZERO), (0.6, Vec3::X * 3.0)],
                    r: vec![(0.0, Quat::IDENTITY), (0.6, Quat::from_rotation_z(1.0))],
                    s: vec![],
                },
            )],
            mask: 0,
        };
        let run = ClipSpec {
            bones: vec![(
                0,
                BoneSpec {
                    t: vec![(0.0, Vec3::Y), (0.3, Vec3::NEG_Y)],
                    r: vec![
                        (0.0, Quat::from_rotation_x(0.5)),
                        (0.3, Quat::from_rotation_x(-0.5)),
                    ],
                    s: vec![],
                },
            )],
            mask: 0,
        };
        let (graph, nodes, pose) = build(&mut app, &[walk, run], vec![0]);
        let (oracle, oj, ours) = twin_rigs(&mut app, 1, &graph, &pose);
        app.update(); // warm-up: see single_clip_matches_animate_targets
        drive(&mut app, &[oracle, ours], |p, tr| {
            tr.play(p, nodes[0], Duration::ZERO).repeat();
        });
        step(&mut app, 0.1);
        drive(&mut app, &[oracle, ours], |p, tr| {
            tr.play(p, nodes[1], Duration::from_secs_f32(0.25)).repeat();
        });
        for _ in 0..6 {
            step(&mut app, 0.06);
            assert_twins_equal(&mut app, &oj, ours);
        }
    }

    #[test]
    fn masked_overlay_matches_animate_targets() {
        let mut app = app();
        let base = ClipSpec {
            bones: vec![
                (
                    0, // "legs": in mask group 2, so the overlay must not touch it
                    BoneSpec {
                        t: vec![(0.0, Vec3::ZERO), (0.5, Vec3::X)],
                        r: vec![(0.0, Quat::IDENTITY), (0.5, Quat::from_rotation_y(1.0))],
                        s: vec![],
                    },
                ),
                (
                    1, // "torso": both drive it, the 8:1 blend
                    BoneSpec {
                        t: vec![(0.0, Vec3::ZERO), (0.5, Vec3::Z)],
                        r: vec![(0.0, Quat::IDENTITY), (0.5, Quat::from_rotation_z(0.7))],
                        s: vec![],
                    },
                ),
            ],
            mask: 0,
        };
        let overlay = ClipSpec {
            bones: vec![
                (
                    0,
                    BoneSpec {
                        t: vec![(0.0, Vec3::splat(9.0)), (0.4, Vec3::splat(9.0))],
                        r: vec![],
                        s: vec![],
                    },
                ),
                (
                    1,
                    BoneSpec {
                        t: vec![(0.0, Vec3::NEG_Z), (0.4, Vec3::NEG_X)],
                        r: vec![
                            (0.0, Quat::from_rotation_x(1.2)),
                            (0.4, Quat::from_rotation_x(0.2)),
                        ],
                        s: vec![],
                    },
                ),
            ],
            mask: 1 << 2,
        };
        let idle = ClipSpec {
            bones: vec![(
                1,
                BoneSpec {
                    t: vec![(0.0, Vec3::splat(50.0)), (0.4, Vec3::splat(50.0))],
                    r: vec![],
                    s: vec![],
                },
            )],
            mask: 0,
        };
        let (graph, nodes, pose) = build(&mut app, &[base, overlay, idle], vec![1 << 2, 0]);
        let (oracle, oj, ours) = twin_rigs(&mut app, 2, &graph, &pose);
        app.update(); // warm-up: see single_clip_matches_animate_targets
        drive(&mut app, &[oracle, ours], |p, _| {
            p.play(nodes[0]).repeat();
            p.play(nodes[1]).repeat().set_weight(8.0);
            p.play(nodes[2]).repeat().set_weight(0.0); // must be skipped entirely
        });
        for _ in 0..4 {
            step(&mut app, 0.07);
            assert_twins_equal(&mut app, &oj, ours);
        }
        // The masked bone is base-only: it never took the overlay's 9.0 constant.
        let t0 = app.world().entity(ours).get::<RigPose>().unwrap().locals[0];
        assert_ne!(
            t0.translation,
            Vec3::splat(9.0),
            "mask kept the overlay off bone 0"
        );
    }

    /// Parked bones freeze while the clock advances; unparking resumes at the absolute clock.
    #[test]
    fn parked_rig_freezes_bones_only() {
        let mut app = app();
        let spec = ClipSpec {
            bones: vec![(
                0,
                BoneSpec {
                    t: vec![(0.0, Vec3::ZERO), (0.4, Vec3::X)],
                    r: vec![],
                    s: vec![],
                },
            )],
            mask: 0,
        };
        let (graph, nodes, pose) = build(&mut app, &[spec], vec![0]);
        let (oracle, oj, ours) = twin_rigs(&mut app, 1, &graph, &pose);
        // The oracle runs unparked throughout: the absolute-clock witness.
        drive(&mut app, &[oracle, ours], |p, _| {
            p.play(nodes[0]).repeat();
        });
        step(&mut app, 0.05);
        app.world_mut().entity_mut(ours).insert(AnimParked);
        let bone0 =
            |app: &App| app.world().entity(ours).get::<RigPose>().unwrap().locals[0].translation;
        let frozen = bone0(&app);
        step(&mut app, 0.1);
        assert_eq!(bone0(&app), frozen, "parked bones hold");
        app.world_mut().entity_mut(ours).remove::<AnimParked>();
        step(&mut app, 0.05);
        assert_twins_equal(&mut app, &oj, ours); // woke to the absolute-clock pose
    }

    /// The doodad lane's three player mutations: the first-sequence arm, the variation re-roll's
    /// snap (`stop_all`, replay) and the draw gate's hide and resume (`stop_all`, re-arm, seek).
    #[test]
    fn doodad_drive_pattern_matches_animate_targets() {
        let mut app = app();
        // Clip A keys bones 0 and 1, clip B only bone 1: the re-roll leaves bone 0 on A's last
        // value on both paths.
        let spec_a = ClipSpec {
            bones: vec![
                (
                    0,
                    BoneSpec {
                        t: vec![(0.0, Vec3::ZERO), (0.4, Vec3::X), (0.8, Vec3::Y)],
                        r: vec![(0.0, Quat::IDENTITY), (0.8, Quat::from_rotation_y(1.1))],
                        s: vec![],
                    },
                ),
                (
                    1,
                    BoneSpec {
                        t: vec![(0.1, Vec3::Z), (0.7, Vec3::splat(0.3))],
                        r: vec![],
                        s: vec![(0.0, Vec3::ONE), (0.8, Vec3::splat(1.5))],
                    },
                ),
            ],
            mask: 0,
        };
        let spec_b = ClipSpec {
            bones: vec![(
                1,
                BoneSpec {
                    t: vec![(0.0, Vec3::NEG_Y), (0.5, Vec3::NEG_X)],
                    r: vec![(0.0, Quat::from_rotation_z(0.3)), (0.5, Quat::IDENTITY)],
                    s: vec![],
                },
            )],
            mask: 0,
        };
        let (graph, nodes, pose) = build(&mut app, &[spec_a, spec_b], vec![0, 0]);
        let (oracle, oj, ours) = twin_rigs(&mut app, 2, &graph, &pose);
        let rigs = [oracle, ours];
        app.update(); // ThreadedAnimationGraphs warm-up (see single_clip's note)

        // 1 · the FirstSeq arm, mid-loop and across the loop wrap.
        drive(&mut app, &rigs, |p, _| {
            p.play(nodes[0]).repeat();
        });
        step(&mut app, 0.3);
        assert_twins_equal(&mut app, &oj, ours);
        step(&mut app, 0.6); // past 0.8: the repeat wrap
        assert_twins_equal(&mut app, &oj, ours);

        // 2 · the re-roll snap: stop everything, hard-play the new variation.
        drive(&mut app, &rigs, |p, _| {
            p.stop_all();
            p.play(nodes[1]).repeat();
        });
        step(&mut app, 0.2);
        assert_twins_equal(&mut app, &oj, ours); // bone 0 untouched-by-B on both paths

        // 3 · the draw gate's hide: stop, not pause, since a paused animation is still sampled.
        drive(&mut app, &rigs, |p, _| {
            p.stop_all();
        });
        step(&mut app, 0.15);
        assert_twins_equal(&mut app, &oj, ours);

        // 4 · the resume: re-arm and seek to the shared-clock cursor, the gate's exact calls.
        drive(&mut app, &rigs, |p, _| {
            p.stop_all();
            p.play(nodes[0]).repeat().seek_to(0.37);
        });
        step(&mut app, 0.1);
        assert_twins_equal(&mut app, &oj, ours);
    }
}
