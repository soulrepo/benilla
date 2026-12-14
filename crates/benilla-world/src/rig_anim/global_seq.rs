//! Global-sequence bone channels: loops on a free clock (the eyelid blink, fidget pulses, an
//! effect's twinkles), which the per-sequence reader drops. The reference's cursor is
//! `(sceneClock − attachTime) % duration`, one ms clock per scene (`[scene+0xc]`) snapshotted once
//! per model instance at attach (`CM2Model+0x68`, `0x70eae1`); a spell effect is a fresh instance
//! per play (`0x707350`, freed at `0x70e170`, no pooling).

use bevy::prelude::*;

use benilla_assets::GlobalBone;

/// A joint entity (doodad, effect, booth) or a bone of the host's [`super::RigPose`].
enum SeqTarget {
    Joint(Entity),
    Bone(u16),
}

/// A model instance's global-sequence channels and clock anchor.
#[derive(Component)]
pub struct GlobalSeqDrive {
    bones: Vec<(SeqTarget, GlobalBone)>,
    /// The scene clock at attach (secs), stamped once, like the reference's `+0x68`. The clock is
    /// the host's [`super::SceneClock`] when it carries one (the reference reads
    /// `[[model+0x2c]+0xc]`, its own scene's), else the world's.
    anchor: Option<f64>,
    /// Skip the writes: the doodad lane pauses culled instances, as the reference evaluates a
    /// model only when drawn (`0x707680`). The cursor is absolute, so a resume needs no seek.
    paused: bool,
}

impl GlobalSeqDrive {
    /// Map the model's global-sequence bones to this instance's joint entities.
    pub fn new(global_bones: &[GlobalBone], joints: &[Entity]) -> Option<Self> {
        let bones: Vec<_> = global_bones
            .iter()
            .filter_map(|g| {
                joints
                    .get(g.bone as usize)
                    .map(|&e| (SeqTarget::Joint(e), g.clone()))
            })
            .collect();
        (!bones.is_empty()).then_some(Self {
            bones,
            anchor: None,
            paused: false,
        })
    }

    /// The collapsed-rig lane: channels write the host's [`super::RigPose`] locals by bone index.
    pub fn new_rig(global_bones: &[GlobalBone], nbones: usize) -> Option<Self> {
        let bones: Vec<_> = global_bones
            .iter()
            .filter(|g| (g.bone as usize) < nbones)
            .map(|g| (SeqTarget::Bone(g.bone), g.clone()))
            .collect();
        (!bones.is_empty()).then_some(Self {
            bones,
            anchor: None,
            paused: false,
        })
    }

    /// Hold only the writes, for the doodad draw gate; [`super::AnimParked`] also holds the pose.
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }
}

/// Stamp [`GlobalSeqDrive::anchor`] once when a drive is first attached, even if the entity is
/// already [`AnimParked`] (the reference stamps `+0x68` at attach, not at first draw).
fn stamp_global_seq_anchors(
    time: Res<Time>,
    mut drives: Query<(&mut GlobalSeqDrive, Option<&super::SceneClock>), Added<GlobalSeqDrive>>,
) {
    let now = time.elapsed_secs_f64();
    for (mut drive, clock) in &mut drives {
        if drive.as_ref().anchor.is_none() {
            drive.anchor = Some(clock.map_or(now, |c| c.0));
        }
    }
}

/// Sample each unparked drive at `sceneNow − anchor`, wrapped in f64 for a long uptime, and write
/// only the driven components, so the eyelid blinks over any gait. Runs serially over only
/// unparked rigs to avoid spawning a `ComputeTaskPool` barrier for 1–4 eyelid/fidget bones per rig.
fn apply_global_sequences(
    time: Res<Time>,
    mut rig_drives: Query<
        (
            &mut GlobalSeqDrive,
            Option<&super::SceneClock>,
            &mut super::RigPose,
        ),
        Without<super::AnimParked>,
    >,
    mut joint_drives: Query<
        (
            &mut GlobalSeqDrive,
            Option<&super::SceneClock>,
        ),
        (Without<super::RigPose>, Without<super::AnimParked>),
    >,
    mut joints: Query<&mut Transform>,
) {
    /// Sample each unparked drive at `sceneNow − anchor`, wrapped in f64 for a long uptime, and
    /// write only the driven components, so the eyelid blinks over any gait.
    #[inline]
    fn wrap_period(t: f64, period: f32) -> f32 {
        let p = f64::from(period.max(1e-3));
        let mut w = t - (t / p).floor() * p;
        if w < 0.0 || w >= p {
            w = w.rem_euclid(p);
        }
        w as f32
    }

    let now = time.elapsed_secs_f64();
    rig_drives
        .par_iter_mut()
        .batching_strategy(bevy::ecs::batching::BatchingStrategy::fixed(32))
        .for_each(|(mut drive, clock, mut rig)| {
            let scene_now = clock.map_or(now, |c| c.0);
            let anchor = match drive.as_ref().anchor {
                Some(a) => a,
                None => {
                    drive.anchor = Some(scene_now);
                    scene_now
                }
            };
            let drive_ref = drive.as_ref();
            if drive_ref.paused || rig.as_ref().lod_skip {
                return;
            }
            let t = scene_now - anchor;
            let rig = rig.bypass_change_detection();
            let mut any_changed = false;
            let mut cached_period = f32::NAN;
            let mut cached_t = 0.0f32;
            let mut at = |period: f32| {
                if period != cached_period {
                    cached_period = period;
                    cached_t = wrap_period(t, period);
                }
                cached_t
            };
            for (target, bone) in &drive_ref.bones {
                let SeqTarget::Bone(b) = target else {
                    continue;
                };
                let Some(tf) = rig.locals.get_mut(*b as usize) else {
                    continue;
                };
                if let Some(c) = &bone.translation {
                    let v = c.sample_wrapped(at(c.period));
                    if tf.translation != v {
                        tf.translation = v;
                        any_changed = true;
                    }
                }
                if let Some(c) = &bone.rotation {
                    let v = c.sample_wrapped(at(c.period));
                    if tf.rotation != v {
                        tf.rotation = v;
                        any_changed = true;
                    }
                }
                if let Some(c) = &bone.scale {
                    let v = c.sample_wrapped(at(c.period));
                    if tf.scale != v {
                        tf.scale = v;
                        any_changed = true;
                    }
                }
            }
            if any_changed {
                rig.pose_dirty = true;
                rig.post_touched = true;
                rig.compose_from = 0;
            }
        });
    // Legacy joint-entity drives (effects, tests).
    for (mut drive, clock) in &mut joint_drives {
        let scene_now = clock.map_or(now, |c| c.0);
        let anchor = match drive.as_ref().anchor {
            Some(a) => a,
            None => {
                drive.anchor = Some(scene_now);
                scene_now
            }
        };
        let t = scene_now - anchor;
        let drive_ref = drive.as_ref();
        if drive_ref.paused {
            continue;
        }
        for (target, bone) in &drive_ref.bones {
            let SeqTarget::Joint(joint) = target else {
                continue;
            };
            let Ok(mut tf) = joints.get_mut(*joint) else {
                continue;
            };
            let at = |period: f32| (t % f64::from(period.max(1e-3))) as f32;
            if let Some(c) = &bone.translation {
                let v = c.sample(at(c.period));
                if tf.as_ref().translation != v {
                    tf.translation = v;
                }
            }
            if let Some(c) = &bone.rotation {
                let v = c.sample(at(c.period));
                if tf.as_ref().rotation != v {
                    tf.rotation = v;
                }
            }
            if let Some(c) = &bone.scale {
                let v = c.sample(at(c.period));
                if tf.as_ref().scale != v {
                    tf.scale = v;
                }
            }
        }
    }
}

/// Register [`apply_global_sequences`] in the pose post-pass window (beside the body twist).
pub fn plugin(app: &mut App) {
    app.add_systems(
        PostUpdate,
        (stamp_global_seq_anchors, apply_global_sequences)
            .chain()
            .in_set(super::PosePost),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rig_anim::RigPose;
    use benilla_assets::GlobalSeqChannel;

    fn eyelid_bone() -> GlobalBone {
        GlobalBone {
            bone: 75,
            translation: None,
            rotation: None,
            // The eyelid's shape: open (0), shut (1) for the blink, open again.
            scale: Some(GlobalSeqChannel {
                period: 6.633,
                keys: vec![
                    (0.0, Vec3::ZERO),
                    (0.033, Vec3::ONE),
                    (0.100, Vec3::ONE),
                    (0.133, Vec3::ZERO),
                ],
            }),
        }
    }

    /// A linear ramp (`scale = t`, long period), so a phase difference shows at any elapsed time.
    fn ramp() -> GlobalBone {
        GlobalBone {
            bone: 0,
            translation: None,
            rotation: None,
            scale: Some(GlobalSeqChannel {
                period: 100.0,
                keys: vec![(0.0, Vec3::ZERO), (100.0, Vec3::splat(100.0))],
            }),
        }
    }

    /// A drive whose host stands in a scene with its own clock samples that clock, not the
    /// world's: a hidden pane's scene stops (`0x76d7f0`), and its eyelids with it.
    #[test]
    fn a_drive_samples_its_scenes_clock_when_it_has_one() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(60),
        ));
        app.add_systems(Update, apply_global_sequences);
        let joint = app.world_mut().spawn(Transform::default()).id();
        let host = app
            .world_mut()
            .spawn((
                GlobalSeqDrive::new(&[ramp()], &[joint]).expect("a keyed channel maps"),
                crate::rig_anim::SceneClock(2.0),
            ))
            .id();
        app.update(); // attach: the anchor is the scene's 2.0
        let scale = |app: &App| app.world().get::<Transform>(joint).unwrap().scale.x;
        for _ in 0..5 {
            app.update();
        }
        assert_eq!(
            scale(&app),
            0.0,
            "the world ran on, the scene's clock did not"
        );
        app.world_mut()
            .get_mut::<crate::rig_anim::SceneClock>(host)
            .unwrap()
            .0 = 2.5;
        app.update();
        assert!(
            (scale(&app) - 0.5).abs() < 1e-4,
            "half a second of the scene's clock past attach: {}",
            scale(&app)
        );
    }

    /// A drive spawned later reads a smaller cursor: the phase is per instance.
    #[test]
    fn fresh_drives_anchor_at_attach() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(60),
        ));
        app.add_systems(Update, apply_global_sequences);

        let early_joint = app.world_mut().spawn(Transform::default()).id();
        app.world_mut()
            .spawn(GlobalSeqDrive::new(&[ramp()], &[early_joint]).expect("a keyed channel maps"));
        app.update();
        app.update();
        let late_joint = app.world_mut().spawn(Transform::default()).id();
        app.world_mut()
            .spawn(GlobalSeqDrive::new(&[ramp()], &[late_joint]).expect("a keyed channel maps"));
        app.update();
        app.update();

        let s = |e: Entity| app.world().entity(e).get::<Transform>().unwrap().scale.x;
        assert!(
            s(early_joint) > s(late_joint),
            "the later attach reads a smaller cursor (per-instance anchor): early {} vs late {}",
            s(early_joint),
            s(late_joint)
        );
        assert!(
            s(late_joint) > 0.0,
            "the late drive did tick from its own anchor (got {})",
            s(late_joint)
        );
    }

    #[test]
    fn eyelid_channel_samples_by_clock_value() {
        let bone = eyelid_bone();
        let c = bone.scale.as_ref().unwrap();
        assert!(
            c.sample(0.06).abs_diff_eq(Vec3::ONE, 1e-3),
            "shut mid-blink"
        );
        assert!(
            c.sample(3.0).abs_diff_eq(Vec3::ZERO, 1e-3),
            "open in the tail"
        );
        assert!(
            c.sample(3.0 + 2.0 * 6.633).abs_diff_eq(Vec3::ZERO, 1e-3),
            "wraps on its period"
        );
    }

    /// Both drives spawn on the same frame, so their anchors coincide.
    #[test]
    fn joint_and_rig_targets_write_the_same_pose() {
        let full = GlobalBone {
            bone: 0,
            translation: Some(benilla_assets::GlobalSeqChannel {
                period: 2.5,
                keys: vec![(0.0, Vec3::ZERO), (1.2, Vec3::X), (2.5, Vec3::NEG_Z)],
            }),
            rotation: Some(benilla_assets::GlobalSeqChannel {
                period: 1.7,
                keys: vec![(0.0, Quat::IDENTITY), (1.7, Quat::from_rotation_y(0.9))],
            }),
            scale: Some(benilla_assets::GlobalSeqChannel {
                period: 100.0,
                keys: vec![(0.0, Vec3::ONE), (100.0, Vec3::splat(3.0))],
            }),
        };
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(47),
        ));
        app.add_systems(Update, apply_global_sequences);

        let joint = app.world_mut().spawn(Transform::default()).id();
        app.world_mut().spawn(
            GlobalSeqDrive::new(std::slice::from_ref(&full), &[joint]).expect("keyed channels map"),
        );
        let skeleton = benilla_assets::ModelSkeleton {
            joints: vec![benilla_assets::ModelJoint {
                parent: -1,
                local_translation: Vec3::ZERO,
                billboard: None,
                parent_arm: None,
            }],
            spine_bone: None,
            head_bone: None,
        };
        let host = app.world_mut().spawn_empty().id();
        app.world_mut().entity_mut(host).insert((
            RigPose::new(host, &skeleton),
            GlobalSeqDrive::new_rig(&[full], 1).expect("keyed channels map"),
        ));

        for frame in 0..6 {
            app.update();
            let jt = *app.world().entity(joint).get::<Transform>().unwrap();
            let rl = app.world().entity(host).get::<RigPose>().unwrap().locals[0];
            assert_eq!(jt, rl, "frame {frame}: joint target vs rig target diverged");
        }
    }
}
