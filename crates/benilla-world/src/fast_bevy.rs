//! Targeted replacements and housekeeping for Bevy 0.18 core systems that hit pathological
//! overhead on Benilla's ~30k-entity Stormwind scene:
//!
//! 1. **Transform propagation** (`mark_dirty_trees_hier`, `propagate_parent_transforms_fast`,
//!    `sync_simple_transforms_fast`): restricts dirty-tree marking to hierarchy entities, uses
//!    `set_if_neq` on roots so animating child anchors do not spuriously dirty stationary roots,
//!    and walks dirty subtrees inline without Bevy's `max_depth = 1` spin-locking worker pool.
//! 2. **Visibility propagation & culling** (`visibility_propagate_fast`, `check_visibility_fast`):
//!    replaces Bevy's `visibility_propagate_system`, `reset_view_visibility`, `check_visibility`,
//!    and `mark_newly_hidden_entities_invisible`. Standalone roots sync `InheritedVisibility` via a
//!    linear `Changed<Visibility>` slice without `Or<...>` or random access; immutable leaf meshes
//!    (`StaticUnitVisPart`, `ZfillTwinOf`, `StraddleTwinOf`) settle into `StaticVisSettled` while
//!    still inheriting parent hides; and `check_visibility_fast` tracks the ~2k previously visible
//!    entities directly, eliminating both 25k-entity `par_iter_mut()` `ViewVisibility` sweeps.
//! 3. **Inactive camera bindings** (`strip_inactive_view_bindings`): removes stale
//!    `ViewShadowBindings` / `ViewClusterBindings` / `MeshViewBindGroup` from sleeping `Camera3d`
//!    render entities (`Without<ExtractedView>`) so `prepare_mesh_view_bind_groups` does not
//!    rebuild ~45+ bind groups every frame for inactive portrait/UI-model booths.
//! 4. **Unused prepass tracking**: removes `update_mesh_previous_global_transforms` from
//!    `PreUpdate` (Benilla uses no motion-vector/TAA/depth prepass).
//! 5. **Deferred-material re-extraction spin** (`prune_hidden_reextract_meshes`): drops
//!    `ViewVisibility == false` entities from `MeshesToReextractNextFrame` before extraction so
//!    behind-camera deferred materials do not spin every frame (when they enter the frustum,
//!    `Changed<ViewVisibility>` re-extracts them and `lazy::realize_bound` materializes them).
//! 6. **Unused indirect-draw preprocessing & parameter upload** (`install_fast_render_schedules`):
//!    when `WOW_INDIRECT` is unset (every camera carries `NoIndirectDrawing`), caps
//!    `GpuPreprocessingSupport::max_supported_mode` to `PreprocessingOnly` (shrinking per-draw
//!    `PreprocessPipelines::pipelines_are_loaded` from 12 pipeline-cache checks to 2 and skipping
//!    unused culling compute pipelines) and removes `write_indirect_parameters_buffers` /
//!    `clear_indirect_parameters_buffers` from `Render`.
//! 7. **Material specialization check** (`check_wow_model_specialization_fast`): replaces Bevy's
//!    `check_entities_needing_specialization::<WowModelMaterial>` (which runs `par_iter()` across
//!    all ~10k model meshes every time any `Mesh` or `WowModelMaterial` asset changes — including
//!    unrelated UI/ribbon/particle `Mesh` mutations) with a serial `Changed<Mesh3d> |
//!    Changed<MeshMaterial3d<WowModelMaterial>>` fast path plus `AssetEvent` tracking filtered to
//!    mesh/material IDs actually bound to pre-existing `WowModelMaterial` entities.
//!
//! `WOW_STOCK_BEVY_CORE=1` opts out and leaves Bevy's stock systems intact.

use bevy::camera::primitives::{Aabb, Frustum, Sphere};
use bevy::camera::visibility::{
    NoCpuCulling, NoFrustumCulling, RenderLayers, SetViewVisibility, VisibilityClass,
    VisibilityRange, VisibilitySystems, VisibleEntities, VisibleEntityRanges,
};
use bevy::ecs::batching::BatchingStrategy;
use bevy::ecs::schedule::{ScheduleCleanupPolicy, ScheduleLabel};
use bevy::prelude::*;
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems};
use bevy::transform::TransformSystems;
use bevy::utils::{Parallel, TypeIdMap};

use crate::interact::PickBox;
use crate::model_render::park::ParkedMesh;

/// Installs Benilla's fast transform/visibility replacements and render-world housekeeping.
/// Which Bevy built-in schedules to swap on the first `PreStartup` tick.
///
/// Deferring the schedule swaps from `Plugin::cleanup` to `PreStartup` avoids forcing
/// `Schedule::initialize` before app startup (which would move systems out of `ScheduleGraph`
/// prior to static schedule-inspection guards) while still running before `PostStartup`,
/// `PreUpdate`, and `PostUpdate` ever execute.
#[derive(Resource)]
struct FastBevyTargets {
    transform: bool,
    visibility: bool,
    pbr: bool,
    animation: bool,
}

pub(crate) struct FastBevyPlugin;

impl Plugin for FastBevyPlugin {
    fn build(&self, app: &mut App) {
        if std::env::var_os("WOW_STOCK_BEVY_CORE").is_some() {
            return;
        }
        app.add_systems(PreStartup, install_fast_bevy_schedules)
            .add_observer(unmark_static_vis_settled);
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .add_systems(
                    ExtractSchedule,
                    prune_hidden_reextract_meshes
                        .before(bevy::pbr::extract_meshes_for_gpu_building),
                )
                .add_systems(
                    Render,
                    strip_inactive_view_bindings
                        .in_set(RenderSystems::PrepareResources)
                        .after(bevy::pbr::prepare_clusters),
                );
            if std::env::var_os("WOW_INDIRECT").is_none() {
                render_app.add_systems(RenderStartup, install_fast_render_schedules);
            }
        }
    }

    fn cleanup(&self, app: &mut App) {
        if std::env::var_os("WOW_STOCK_BEVY_CORE").is_some() {
            return;
        }
        let targets = FastBevyTargets {
            transform: app.is_plugin_added::<bevy::transform::TransformPlugin>(),
            visibility: app.is_plugin_added::<bevy::camera::visibility::VisibilityPlugin>(),
            pbr: app.is_plugin_added::<bevy::pbr::PbrPlugin>(),
            animation: app.is_plugin_added::<bevy::animation::AnimationPlugin>(),
        };
        app.world_mut().insert_resource(targets);
    }
}

/// When `WOW_INDIRECT` is unset (`NoIndirectDrawing` is on every `Camera`), caps
/// `GpuPreprocessingSupport` to `PreprocessingOnly` (cutting `pipelines_are_loaded` from 12
/// pipeline-cache checks per draw call to 2 and skipping unused culling compute pipelines) and
/// removes indirect-draw parameter upload/clear systems from `Render`.
fn install_fast_render_schedules(world: &mut World) {
    use bevy::render::batching::gpu_preprocessing::{
        GpuPreprocessingMode, GpuPreprocessingSupport,
    };
    if let Some(mut support) = world.get_resource_mut::<GpuPreprocessingSupport>() {
        support.max_supported_mode = support.min(GpuPreprocessingMode::PreprocessingOnly);
    }
    let _ = world.try_schedule_scope(Render, |world, schedule| {
        let _ = schedule.remove_systems_in_set(
            bevy::render::batching::gpu_preprocessing::write_indirect_parameters_buffers,
            world,
            ScheduleCleanupPolicy::RemoveSystemsOnly,
        );
        let _ = schedule.remove_systems_in_set(
            bevy::render::batching::gpu_preprocessing::clear_indirect_parameters_buffers,
            world,
            ScheduleCleanupPolicy::RemoveSystemsOnly,
        );
    });
}

fn install_fast_bevy_schedules(world: &mut World) {
    let Some(targets) = world.remove_resource::<FastBevyTargets>() else {
        return;
    };
    // 1. Replace Bevy's TransformPlugin systems in PostStartup & PostUpdate when
    //    TransformPlugin was registered.
    if targets.transform {
        for schedule_label in [PostStartup.intern(), PostUpdate.intern()] {
            let _ = world.try_schedule_scope(schedule_label, |world, schedule| {
                let mut removed = 0usize;
                removed += schedule
                    .remove_systems_in_set(
                        bevy::transform::systems::mark_dirty_trees,
                        world,
                        ScheduleCleanupPolicy::RemoveSystemsOnly,
                    )
                    .unwrap_or(0);
                removed += schedule
                    .remove_systems_in_set(
                        bevy::transform::systems::propagate_parent_transforms,
                        world,
                        ScheduleCleanupPolicy::RemoveSystemsOnly,
                    )
                    .unwrap_or(0);
                removed += schedule
                    .remove_systems_in_set(
                        bevy::transform::systems::sync_simple_transforms,
                        world,
                        ScheduleCleanupPolicy::RemoveSystemsOnly,
                    )
                    .unwrap_or(0);
                if removed > 0 {
                    schedule.add_systems(
                        (
                            mark_dirty_trees_hier,
                            propagate_parent_transforms_fast,
                            sync_simple_transforms_fast,
                        )
                            .chain()
                            .in_set(TransformSystems::Propagate),
                    );
                }
            });
        }
    }

    // 2. Replace Bevy's visibility propagation, view-visibility reset/clear sweeps, and
    //    `check_visibility` in PostUpdate when VisibilityPlugin ran.
    if targets.visibility {
        let _ = world.try_schedule_scope(PostUpdate, |world, schedule| {
            let removed_check = schedule
                .remove_systems_in_set(
                    bevy::camera::visibility::check_visibility,
                    world,
                    ScheduleCleanupPolicy::RemoveSystemsOnly,
                )
                .unwrap_or(0);
            let removed_prop = schedule
                .remove_systems_in_set(
                    VisibilitySystems::VisibilityPropagate,
                    world,
                    ScheduleCleanupPolicy::RemoveSystemsOnly,
                )
                .unwrap_or(0);
            let _ = schedule.remove_systems_in_set(
                VisibilitySystems::MarkNewlyHiddenEntitiesInvisible,
                world,
                ScheduleCleanupPolicy::RemoveSystemsOnly,
            );
            if removed_prop > 0 {
                schedule.add_systems(
                    visibility_propagate_fast.in_set(VisibilitySystems::VisibilityPropagate),
                );
            }
            if removed_check > 0 {
                schedule.add_systems(
                    check_visibility_fast
                        .in_set(VisibilitySystems::CheckVisibility)
                        .after(bevy::camera::visibility::check_visibility_ranges),
                );
            }
        });
    }

    // 3. Remove unused Prepass previous-transform sweep in PreUpdate when PbrPlugin ran, and
    //    replace Bevy's unconditional par_iter `check_entities_needing_specialization` for
    //    `WowModelMaterial` with an AssetEvent-filtered fast path.
    if targets.pbr {
        let _ = world.try_schedule_scope(PreUpdate, |world, schedule| {
            let _ = schedule.remove_systems_in_set(
                bevy::pbr::update_mesh_previous_global_transforms,
                world,
                ScheduleCleanupPolicy::RemoveSystemsOnly,
            );
        });
        let _ = world.try_schedule_scope(PostUpdate, |world, schedule| {
            let removed = schedule
                .remove_systems_in_set(
                    bevy::pbr::check_entities_needing_specialization::<
                        benilla_assets::materials::WowModelMaterial,
                    >,
                    world,
                    ScheduleCleanupPolicy::RemoveSystemsOnly,
                )
                .unwrap_or(0);
            if removed > 0 {
                schedule.add_systems(
                    check_wow_model_specialization_fast
                        .after(bevy::asset::AssetEventSystems)
                        .after(bevy::mesh::mark_3d_meshes_as_changed_if_their_assets_changed),
                );
            }
        });
    }

    // 4. Replace Bevy's O(graph_nodes) `advance_animations` with O(active_animations) fast
    //    advancement in PostUpdate when AnimationPlugin ran. On character M2s (~480 graph nodes
    //    with 1-2 active clips), this avoids ~100k+ HashMap probes/frame.
    if targets.animation {
        let _ = world.try_schedule_scope(PostUpdate, |world, schedule| {
            let removed = schedule
                .remove_systems_in_set(
                    bevy::animation::advance_animations,
                    world,
                    ScheduleCleanupPolicy::RemoveSystemsOnly,
                )
                .unwrap_or(0);
            if removed > 0 {
                schedule.add_systems(
                    advance_animations_fast
                        .in_set(bevy::app::AnimationSystems)
                        .after(bevy::animation::transition::advance_transitions)
                        .before(bevy::animation::animate_targets),
                );
            }
        });
    }
}

/// Exact reflected wrap/completion update matching Bevy 0.18's private `ActiveAnimation::update`,
/// executed only on the ~1-2% of active animations that cross `0` or `clip_duration` this frame.
#[cold]
fn advance_wrapping_active_animation(
    active: &mut bevy::animation::ActiveAnimation,
    delta: f32,
    clip_duration: f32,
) {
    use bevy::reflect::Struct;
    let old_seek = active.seek_time();
    let mut seek_time = old_seek + delta * active.speed();
    let new_completions = active.completions() + 1;
    let finished = match active.repeat_mode() {
        bevy::animation::RepeatAnimation::Forever => false,
        bevy::animation::RepeatAnimation::Never => new_completions >= 1,
        bevy::animation::RepeatAnimation::Count(n) => new_completions >= n,
    };
    if !finished {
        if seek_time >= clip_duration {
            if clip_duration > 0.0 {
                seek_time %= clip_duration;
            } else {
                seek_time = 0.0;
            }
        }
        if seek_time < 0.0 {
            seek_time += clip_duration;
        }
    }
    if let Some(f) = active
        .field_mut("last_seek_time")
        .and_then(|f| f.try_downcast_mut::<Option<f32>>())
    {
        *f = Some(old_seek);
    }
    if let Some(f) = active
        .field_mut("elapsed")
        .and_then(|f| f.try_downcast_mut::<f32>())
    {
        *f += delta;
    }
    if let Some(f) = active
        .field_mut("seek_time")
        .and_then(|f| f.try_downcast_mut::<f32>())
    {
        *f = seek_time;
    }
    if let Some(f) = active
        .field_mut("completions")
        .and_then(|f| f.try_downcast_mut::<u32>())
    {
        *f = new_completions;
    }
    if let Some(f) = active
        .field_mut("just_completed")
        .and_then(|f| f.try_downcast_mut::<bool>())
    {
        *f = true;
    }
}

/// O(active_animations) replacement for `bevy::animation::advance_animations`: iterates only
/// `player.playing_animations_mut()` (typically 1-2 clips) instead of scanning all ~480 nodes of
/// every M2 `AnimationGraph`.
fn advance_animations_fast(
    time: Res<Time>,
    animation_clips: Res<Assets<AnimationClip>>,
    animation_graphs: Res<Assets<AnimationGraph>>,
    mut players: Query<(&mut AnimationPlayer, &AnimationGraphHandle)>,
) {
    let delta_seconds = time.delta_secs();
    let advance_one = |(mut player, graph_handle): (Mut<AnimationPlayer>, &AnimationGraphHandle)| {
        let Some(animation_graph) = animation_graphs.get(graph_handle) else {
            return;
        };
        for (&node_index, active) in player.playing_animations_mut() {
            if active.is_paused() || active.is_finished() {
                continue;
            }
            let Some(node) = animation_graph.get(node_index) else {
                continue;
            };
            let bevy::animation::graph::AnimationNodeType::Clip(ref clip_handle) = node.node_type
            else {
                continue;
            };
            let Some(clip) = animation_clips.get(clip_handle) else {
                continue;
            };
            let dur = clip.duration();
            let speed = active.speed();
            let next = active.seek_time() + delta_seconds * speed;
            let over_time = speed > 0.0 && next >= dur;
            let under_time = speed < 0.0 && next < 0.0;
            if !over_time && !under_time {
                active.seek_to(next);
            } else {
                advance_wrapping_active_animation(active, delta_seconds, dur);
            }
        }
    };
    players
        .par_iter_mut()
        .batching_strategy(BatchingStrategy::fixed(16))
        .for_each(advance_one);
}

/// ZST marker for static hierarchy leaf entities whose own `Transform` and `ChildOf` never change
/// after spawn (clutter tufts, terrain cells, zfill/straddle twins); settled into
/// [`StaticTransformSettled`] after their initial propagation while still inheriting parent moves.
#[derive(Component)]
pub(crate) struct StaticTransformLeaf;

/// ZST marker placed on static leaf world/model meshes ([`crate::model_render::StaticWorldVisPart`],
/// [`StaticTransformLeaf`], or non-billboard [`crate::model_render::ModelPart`] with `ChildOf` and
/// no `Children`) after their initial transform propagation so [`mark_dirty_trees_hier`] skips tens
/// of thousands of immutable static and skinned submesh leaves at archetype level while still
/// inheriting parent moves in [`propagate_parent_transforms_fast`].
#[derive(Component)]
struct StaticTransformSettled;

/// Hierarchy-filtered dirty-tree marker: skips standalone root entities (`Without<ChildOf>,
/// Without<Children>`) and settled static leaf meshes (`Without<StaticTransformSettled>`).
#[allow(clippy::type_complexity)]
fn mark_dirty_trees_hier(
    changed_transforms: Query<
        Entity,
        (
            Or<(Changed<Transform>, Changed<ChildOf>, Added<GlobalTransform>)>,
            Or<(With<ChildOf>, With<Children>)>,
            Without<StaticTransformSettled>,
        ),
    >,
    static_leaves: Query<
        (),
        (
            Or<(
                With<crate::model_render::StaticWorldVisPart>,
                With<StaticTransformLeaf>,
                With<crate::model_render::ModelPart>,
            )>,
            With<ChildOf>,
            Without<Children>,
            Without<crate::billboard::BillboardCard>,
        ),
    >,
    mut orphaned: RemovedComponents<ChildOf>,
    mut transforms: Query<&mut TransformTreeChanged>,
    parents: Query<&ChildOf>,
    mut commands: Commands,
) {
    for entity in changed_transforms.iter() {
        if static_leaves.contains(entity) {
            commands.entity(entity).try_insert(StaticTransformSettled);
        }
        let mut next = entity;
        while let Ok(mut tree) = transforms.get_mut(next) {
            if tree.is_changed() && !tree.is_added() {
                break;
            }
            tree.set_changed();
            if let Ok(parent) = parents.get(next).map(ChildOf::parent) {
                next = parent;
            } else {
                break;
            }
        }
    }
    for entity in orphaned.read() {
        let mut next = entity;
        while let Ok(mut tree) = transforms.get_mut(next) {
            if tree.is_changed() && !tree.is_added() {
                break;
            }
            tree.set_changed();
            if let Ok(parent) = parents.get(next).map(ChildOf::parent) {
                next = parent;
            } else {
                break;
            }
        }
    }
}

#[allow(clippy::type_complexity)]
type FastNodeQuery<'w, 's> = Query<
    'w,
    's,
    (
        Ref<'static, Transform>,
        &'static mut GlobalTransform,
        Ref<'static, TransformTreeChanged>,
        Option<&'static Children>,
        &'static ChildOf,
    ),
    With<ChildOf>,
>;

/// Fast replacement for `bevy::pbr::check_entities_needing_specialization::<WowModelMaterial>`:
/// - Collects `Changed<Mesh3d> | Changed<MeshMaterial3d<WowModelMaterial>>` serially without
///   spawning a ComputeTaskPool parallel sweep across all ~10k static model entities every frame.
/// - Filters `AssetEvent<Mesh>` and `AssetEvent<WowModelMaterial>` against the sets of asset IDs
///   bound to pre-existing `WowModelMaterial` entities, so unrelated UI/nameplate/particle `Mesh`
///   mutations and brand-new same-frame spawns (already caught by `changed_components`) skip
///   scanning `all_entities` completely.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn check_wow_model_specialization_fast(
    changed_components: Query<
        (
            Entity,
            &Mesh3d,
            &MeshMaterial3d<benilla_assets::materials::WowModelMaterial>,
        ),
        (
            Or<(
                Changed<Mesh3d>,
                Changed<MeshMaterial3d<benilla_assets::materials::WowModelMaterial>>,
            )>,
            With<MeshMaterial3d<benilla_assets::materials::WowModelMaterial>>,
        ),
    >,
    all_entities: Query<(
        Entity,
        &Mesh3d,
        &MeshMaterial3d<benilla_assets::materials::WowModelMaterial>,
    )>,
    mut mesh_events: MessageReader<AssetEvent<Mesh>>,
    mut mat_events: MessageReader<AssetEvent<benilla_assets::materials::WowModelMaterial>>,
    mut entities_needing_specialization: ResMut<
        bevy::pbr::EntitiesNeedingSpecialization<benilla_assets::materials::WowModelMaterial>,
    >,
    mut known_model_meshes: Local<bevy::platform::collections::HashSet<AssetId<Mesh>>>,
    mut known_model_mats: Local<
        bevy::platform::collections::HashSet<
            AssetId<benilla_assets::materials::WowModelMaterial>,
        >,
    >,
    mut changed_meshes: Local<bevy::platform::collections::HashSet<AssetId<Mesh>>>,
    mut changed_mats: Local<
        bevy::platform::collections::HashSet<
            AssetId<benilla_assets::materials::WowModelMaterial>,
        >,
    >,
    mut seen: Local<bevy::ecs::entity::EntityHashSet>,
) {
    entities_needing_specialization.clear();

    // Check asset events against IDs already bound to pre-existing `WowModelMaterial` entities.
    // Entities spawned or re-bound this frame are caught directly by `changed_components` below,
    // so brand-new assets created alongside their entity do not trigger a full-scene scan.
    changed_meshes.clear();
    for event in mesh_events.read() {
        match event {
            AssetEvent::Added { id }
            | AssetEvent::Modified { id }
            | AssetEvent::LoadedWithDependencies { id }
                if known_model_meshes.contains(id) =>
            {
                changed_meshes.insert(*id);
            }
            _ => {}
        }
    }

    changed_mats.clear();
    for event in mat_events.read() {
        match event {
            AssetEvent::Added { id }
            | AssetEvent::Modified { id }
            | AssetEvent::LoadedWithDependencies { id }
                if known_model_mats.contains(id) =>
            {
                changed_mats.insert(*id);
            }
            _ => {}
        }
    }

    for (entity, mesh, mat) in &changed_components {
        known_model_meshes.insert(mesh.id());
        known_model_mats.insert(mat.id());
        entities_needing_specialization.push(entity);
    }

    if changed_meshes.is_empty() && changed_mats.is_empty() {
        return;
    }

    seen.clear();
    seen.extend(entities_needing_specialization.iter().copied());
    for (entity, mesh, mat) in &all_entities {
        if (changed_meshes.contains(&mesh.id()) || changed_mats.contains(&mat.id()))
            && seen.insert(entity)
        {
            entities_needing_specialization.push(entity);
        }
    }
}

/// Fast hierarchical transform propagation:
/// - Queries only dirty roots (`Changed<TransformTreeChanged>`).
/// - Uses `set_if_neq` on roots so moving child anchors under a stationary unit/doodad root do not
///   emit spurious `Changed<GlobalTransform>` on the root or re-walk unchanged sibling meshes.
/// - Walks each dirty root's shallow subtree iteratively inline (serial below 32 dirty roots,
///   parallel directly over the collected dirty root list at 32+ without re-scanning all static
///   roots in `roots.par_iter_mut()`).
#[allow(clippy::type_complexity)]
fn propagate_parent_transforms_fast(
    mut roots: Query<
        (Entity, Ref<Transform>, &mut GlobalTransform, &Children),
        (Without<ChildOf>, Changed<TransformTreeChanged>),
    >,
    nodes: FastNodeQuery,
    mut dirty_roots: Local<Vec<Entity>>,
    mut serial_stack: Local<Vec<(Entity, GlobalTransform, bool)>>,
    par_stacks: Local<Parallel<Vec<(Entity, GlobalTransform, bool)>>>,
) {
    const PAR_ROOT_THRESHOLD: usize = 32;

    dirty_roots.clear();
    for (root, _, _, _) in roots.iter() {
        dirty_roots.push(root);
    }
    if dirty_roots.is_empty() {
        return;
    }

    let nodes_ref = &nodes;
    if dirty_roots.len() < PAR_ROOT_THRESHOLD {
        let stack = &mut *serial_stack;
        for &root_e in dirty_roots.iter() {
            let Ok((root, transform, mut root_global, root_children)) = roots.get_mut(root_e)
            else {
                continue;
            };
            stack.clear();
            let root_changed =
                root_global.set_if_neq(GlobalTransform::from(*transform)) || transform.is_changed();
            let root_gt = *root_global;
            // SAFETY: `dirty_roots` holds distinct root entities (`Without<ChildOf>`), run
            // sequentially, and `propagate_children_unchecked` asserts `child_of.parent() == parent`
            // before mutating each child.
            unsafe {
                propagate_children_unchecked(
                    root,
                    root_gt,
                    root_changed,
                    root_children,
                    nodes_ref,
                    stack,
                );
            }
        }
        return;
    }

    // Parallel path: dispatch directly over the collected dirty root entities instead of scanning
    // all unchanged static roots a second time via `roots.par_iter_mut()`.
    let pool = bevy::tasks::ComputeTaskPool::get();
    let threads = pool.thread_num().max(1);
    let chunk_size = dirty_roots.len().div_ceil(threads * 2).clamp(4, 16);
    let roots_ref = &roots;
    let par_stacks_ref = &par_stacks;
    pool.scope(|scope| {
        for chunk in dirty_roots.chunks(chunk_size) {
            scope.spawn(async move {
                let mut stack = par_stacks_ref.borrow_local_mut();
                for &root_e in chunk {
                    // SAFETY: `dirty_roots` came from `roots.iter()`, so every entity across all
                    // chunks is distinct (`Without<ChildOf>`), and `propagate_children_unchecked`
                    // asserts `child_of.parent() == parent` before mutating each descendant.
                    let Ok((root, transform, mut root_global, root_children)) =
                        (unsafe { roots_ref.get_unchecked(root_e) })
                    else {
                        continue;
                    };
                    stack.clear();
                    let root_changed =
                root_global.set_if_neq(GlobalTransform::from(*transform)) || transform.is_changed();
                    let root_gt = *root_global;
                    unsafe {
                        propagate_children_unchecked(
                            root,
                            root_gt,
                            root_changed,
                            root_children,
                            nodes_ref,
                            &mut stack,
                        );
                    }
                }
            });
        }
    });
}

/// # Safety
/// The caller must guarantee `root` is unique across concurrent invocations and no other live
/// mutable references alias any descendant of `root` in `nodes`.
#[inline]
unsafe fn propagate_children_unchecked(
    root: Entity,
    root_gt: GlobalTransform,
    root_changed: bool,
    root_children: &Children,
    nodes: &FastNodeQuery,
    stack: &mut Vec<(Entity, GlobalTransform, bool)>,
) {
    for child in root_children.iter() {
        // SAFETY: Disjoint forest verified by `assert_eq!(child_of.parent(), root)`.
        if let Ok((tf, mut gt, tree, children, child_of)) = unsafe { nodes.get_unchecked(child) } {
            if !root_changed && !tree.is_changed() {
                continue;
            }
            assert_eq!(
                child_of.parent(),
                root,
                "Malformed hierarchy: child's ChildOf does not match parent"
            );
            let child_changed = gt.set_if_neq(root_gt.mul_transform(*tf));
            if children.is_some() && (child_changed || tree.is_changed()) {
                stack.push((child, *gt, child_changed));
            }
        }
    }
    while let Some((parent, parent_gt, parent_changed)) = stack.pop() {
        // SAFETY: `parent` was pushed from a verified child of this root's disjoint tree.
        let Ok((_, _, _, Some(p_children), _)) = (unsafe { nodes.get_unchecked(parent) }) else {
            continue;
        };
        for child in p_children.iter() {
            // SAFETY: Disjoint forest verified by `assert_eq!(child_of.parent(), parent)`.
            if let Ok((tf, mut gt, tree, children, child_of)) =
                unsafe { nodes.get_unchecked(child) }
            {
                if !parent_changed && !tree.is_changed() {
                    continue;
                }
                assert_eq!(
                    child_of.parent(),
                    parent,
                    "Malformed hierarchy: child's ChildOf does not match parent"
                );
                let child_changed = gt.set_if_neq(parent_gt.mul_transform(*tf));
                if children.is_some() && (child_changed || tree.is_changed()) {
                    stack.push((child, *gt, child_changed));
                }
            }
        }
    }
}

/// Standalone-entity transform sync (`Without<ChildOf>, Without<Children>`): runs serially without
/// a `ComputeTaskPool` barrier on normal frames and uses `set_if_neq` to avoid redundant
/// `Changed<GlobalTransform>` notifications when a post-propagation writer already synced it.
#[allow(clippy::type_complexity)]
fn sync_simple_transforms_fast(
    mut query: ParamSet<(
        Query<
            (&Transform, &mut GlobalTransform),
            (
                Or<(Changed<Transform>, Added<GlobalTransform>)>,
                Without<ChildOf>,
                Without<Children>,
            ),
        >,
        Query<(Ref<Transform>, &mut GlobalTransform), (Without<ChildOf>, Without<Children>)>,
    )>,
    mut orphaned: RemovedComponents<ChildOf>,
) {
    let mut p0 = query.p0();
    for (transform, mut global_transform) in &mut p0 {
        global_transform.set_if_neq(GlobalTransform::from(*transform));
    }
    let mut p1 = query.p1();
    let mut iter = p1.iter_many_mut(orphaned.read());
    while let Some((transform, mut global_transform)) = iter.fetch_next() {
        if !transform.is_changed() && !global_transform.is_added() {
            global_transform.set_if_neq(GlobalTransform::from(*transform));
        }
    }
}

/// ZST marker placed on static leaf child meshes (`StaticUnitVisPart`, `ZfillTwinOf`,
/// `StraddleTwinOf` with `ChildOf` and no `Children`) after their initial visibility propagation
/// so [`visibility_propagate_fast`] skips per-frame `Changed<Visibility>` / `Changed<ChildOf>`
/// scans on thousands of immutable character/equipment/twin submeshes while still propagating
/// parent `Visibility` changes down into them.
#[derive(Component)]
struct StaticVisSettled;

/// Strips [`StaticVisSettled`] if [`crate::model_render::StaticUnitVisPart`] is removed post-spawn
/// (e.g., when a dynamic `MatAnim` is attached after initial spawn).
fn unmark_static_vis_settled(
    trigger: On<Remove, crate::model_render::StaticUnitVisPart>,
    settled: Query<(), With<StaticVisSettled>>,
    mut commands: Commands,
) {
    if settled.contains(trigger.entity) {
        commands.entity(trigger.entity).try_remove::<StaticVisSettled>();
    }
}

/// Fast replacement for Bevy's `visibility_propagate_system`:
/// - Syncs standalone roots (`Without<ChildOf>, Without<Children>`) via a linear `Changed<Visibility>`
///   slice with zero `Or<...>` tick checks and zero random entity lookups.
/// - Scans hierarchy entities (`Or<(With<ChildOf>, With<Children>)>`) excluding [`StaticVisSettled`]
///   leaves, settling eligible immutable leaves after their first propagation (with a `DebugState`
///   change fallback so dev-panel visibility toggles still reach settled parts).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn visibility_propagate_fast(
    mut vis_set: ParamSet<(
        Query<
            (&Visibility, &mut InheritedVisibility),
            (Changed<Visibility>, Without<ChildOf>, Without<Children>),
        >,
        Query<(&Visibility, &mut InheritedVisibility)>,
    )>,
    changed_hier: Query<
        (Entity, &Visibility, Option<&ChildOf>, Option<&Children>),
        (
            With<InheritedVisibility>,
            Or<(Changed<Visibility>, Changed<ChildOf>)>,
            Or<(With<ChildOf>, With<Children>)>,
            Without<StaticVisSettled>,
        ),
    >,
    changed_settled_debug: Query<
        (Entity, &Visibility, Option<&ChildOf>, Option<&Children>),
        (
            With<InheritedVisibility>,
            Changed<Visibility>,
            With<StaticVisSettled>,
        ),
    >,
    settle_candidates: Query<
        (),
        (
            Or<(
                With<crate::model_render::StaticUnitVisPart>,
                With<crate::zfill::ZfillTwinOf>,
                With<crate::straddle::StraddleTwinOf>,
            )>,
            With<ChildOf>,
            Without<Children>,
        ),
    >,
    children_query: Query<&Children, (With<Visibility>, With<InheritedVisibility>)>,
    mut orphaned: RemovedComponents<ChildOf>,
    debug: Option<Res<crate::dev_state::DebugState>>,
    mut commands: Commands,
) {
    // 1. Standalone roots: direct linear slice without hierarchy lookups.
    for (vis, mut inherited) in &mut vis_set.p0() {
        let want = !matches!(*vis, Visibility::Hidden);
        if inherited.get() != want {
            *inherited = if want {
                InheritedVisibility::VISIBLE
            } else {
                InheritedVisibility::HIDDEN
            };
        }
    }

    // 2. Hierarchy entities (and settled leaves if debug-panel visibility toggles changed).
    let mut visibility_query = vis_set.p1();
    let propagate_root = |entity: Entity,
                          visibility: &Visibility,
                          child_of: Option<&ChildOf>,
                          children: Option<&Children>,
                          visibility_query: &mut Query<(&Visibility, &mut InheritedVisibility)>,
                          children_query: &Query<
                              &Children,
                              (With<Visibility>, With<InheritedVisibility>),
                          >| {
        let is_visible = match visibility {
            Visibility::Visible => true,
            Visibility::Hidden => false,
            Visibility::Inherited => child_of
                .and_then(|c| visibility_query.get(c.parent()).ok())
                .is_none_or(|(_, x)| x.get()),
        };
        let Ok((_, mut inherited_visibility)) = visibility_query.get_mut(entity) else {
            return;
        };
        if inherited_visibility.get() != is_visible {
            *inherited_visibility = if is_visible {
                InheritedVisibility::VISIBLE
            } else {
                InheritedVisibility::HIDDEN
            };
            for &child in children.into_iter().flatten() {
                propagate_vis_recursive(is_visible, child, visibility_query, children_query);
            }
        }
    };

    for (entity, visibility, child_of, children) in &changed_hier {
        if settle_candidates.contains(entity) {
            commands.entity(entity).try_insert(StaticVisSettled);
        }
        propagate_root(
            entity,
            visibility,
            child_of,
            children,
            &mut visibility_query,
            &children_query,
        );
    }

    if debug.as_ref().is_some_and(|d| d.is_changed()) {
        for (entity, visibility, child_of, children) in &changed_settled_debug {
            propagate_root(
                entity,
                visibility,
                child_of,
                children,
                &mut visibility_query,
                &children_query,
            );
        }
    }

    // 3. Entities orphaned from a hidden parent (`RemovedComponents<ChildOf>`).
    for entity in orphaned.read() {
        let Ok((visibility, mut inherited_visibility)) = visibility_query.get_mut(entity) else {
            continue;
        };
        let is_visible = !matches!(*visibility, Visibility::Hidden);
        if inherited_visibility.get() != is_visible {
            *inherited_visibility = if is_visible {
                InheritedVisibility::VISIBLE
            } else {
                InheritedVisibility::HIDDEN
            };
            if let Ok(children) = children_query.get(entity) {
                for child in children.iter() {
                    propagate_vis_recursive(
                        is_visible,
                        child,
                        &mut visibility_query,
                        &children_query,
                    );
                }
            }
        }
    }
}

fn propagate_vis_recursive(
    parent_is_visible: bool,
    entity: Entity,
    visibility_query: &mut Query<(&Visibility, &mut InheritedVisibility)>,
    children_query: &Query<&Children, (With<Visibility>, With<InheritedVisibility>)>,
) {
    let Ok((visibility, mut inherited_visibility)) = visibility_query.get_mut(entity) else {
        return;
    };
    let is_visible = match visibility {
        Visibility::Visible => true,
        Visibility::Hidden => false,
        Visibility::Inherited => parent_is_visible,
    };
    if inherited_visibility.get() != is_visible {
        *inherited_visibility = if is_visible {
            InheritedVisibility::VISIBLE
        } else {
            InheritedVisibility::HIDDEN
        };
        if let Ok(children) = children_query.get(entity) {
            for child in children.iter() {
                propagate_vis_recursive(is_visible, child, visibility_query, children_query);
            }
        }
    }
}

/// Layer-partitioned, `VisibilityClass`/`PickBox`-filtered replacement for Bevy's
/// `check_visibility` + `reset_view_visibility` + `mark_newly_hidden_entities_invisible`:
/// - Non-layer-0 cameras (UI pass, portrait booths, UI model tiles, debug panel) never scan the
///   layer-0 world query at all.
/// - Non-renderable hierarchy roots (`Without<VisibilityClass>, Without<PickBox>`) and
///   [`ParkedMesh`] entities are excluded at the archetype level.
/// - Tracks the ~2k entities visible in any view from the previous frame using a dense
///   entity-index generation stamp (zero hashing, zero hash-table resizes) and clears only those
///   that left all active views this frame, preserving exact `Changed<ViewVisibility>` semantics
///   without Bevy's two 25k-entity `par_iter_mut()` sweeps (`reset_view_visibility` and
///   `mark_newly_hidden_entities_invisible`).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn check_visibility_fast(
    mut thread_queues: Local<Parallel<(TypeIdMap<Vec<Entity>>, Vec<Entity>)>>,
    mut prev_visible: Local<Vec<Entity>>,
    mut next_visible: Local<Vec<Entity>>,
    mut visible_stamp: Local<Vec<u32>>,
    mut visible_gen: Local<u32>,
    mut vis_initialized: Local<bool>,
    mut view_query: Query<(
        Entity,
        &mut VisibleEntities,
        &Frustum,
        Option<&RenderLayers>,
        &Camera,
        Has<NoCpuCulling>,
    )>,
    mut vis_queries: ParamSet<(
        Query<
            (
                Entity,
                &InheritedVisibility,
                &mut ViewVisibility,
                Option<&VisibilityClass>,
                Option<&Aabb>,
                &GlobalTransform,
                Has<NoFrustumCulling>,
                Has<VisibilityRange>,
            ),
            (
                Or<(With<VisibilityClass>, With<PickBox>)>,
                Without<RenderLayers>,
                Without<ParkedMesh>,
            ),
        >,
        Query<
            (
                Entity,
                &InheritedVisibility,
                &mut ViewVisibility,
                Option<&VisibilityClass>,
                &RenderLayers,
                Option<&Aabb>,
                &GlobalTransform,
                Has<NoFrustumCulling>,
                Has<VisibilityRange>,
            ),
            (
                Or<(With<VisibilityClass>, With<PickBox>)>,
                Without<ParkedMesh>,
            ),
        >,
        Query<(Entity, &mut ViewVisibility)>,
    )>,
    visible_entity_ranges: Option<Res<VisibleEntityRanges>>,
) {
    let visible_entity_ranges = visible_entity_ranges.as_deref();
    let default_mask = RenderLayers::default();

    // Seed `prev_visible` once on frame 1 in case any entity entered already marked visible.
    if !*vis_initialized {
        *vis_initialized = true;
        for (entity, vv) in vis_queries.p2().iter() {
            if vv.get() {
                prev_visible.push(entity);
            }
        }
    }

    *visible_gen = visible_gen.wrapping_add(1);
    if *visible_gen == 0 {
        visible_stamp.fill(0);
        *visible_gen = 1;
    }
    let gen = *visible_gen;
    next_visible.clear();

    #[inline]
    fn record_visible(
        entity: Entity,
        gen: u32,
        stamp: &mut Vec<u32>,
        next_visible: &mut Vec<Entity>,
    ) {
        let idx = entity.index_u32() as usize;
        if idx >= stamp.len() {
            stamp.resize(idx + 1, 0);
        }
        if stamp[idx] != gen {
            stamp[idx] = gen;
            next_visible.push(entity);
        }
    }

    for (view, mut visible_entities, frustum, maybe_view_mask, camera, no_cpu_culling) in
        &mut view_query
    {
        if !camera.is_active {
            continue;
        }

        let view_mask = maybe_view_mask.unwrap_or(&default_mask);
        visible_entities.clear_all();

        // Layer-0 world entities: only test for views that intersect layer 0 (WorldCamera).
        if view_mask.intersects(&default_mask) {
            let mut default_layer = vis_queries.p0();
            default_layer
                .par_iter_mut()
                .batching_strategy(BatchingStrategy::fixed(256))
                .for_each_init(
                    || thread_queues.borrow_local_mut(),
                    |local,
                     (
                        entity,
                        inherited_visibility,
                        mut view_visibility,
                        visibility_class,
                        maybe_model_aabb,
                        transform,
                        no_frustum_culling,
                        has_visibility_range,
                    )| {
                        if !inherited_visibility.get() {
                            return;
                        }
                        if has_visibility_range
                            && visible_entity_ranges.is_some_and(|ranges| {
                                !ranges.entity_is_in_range_of_view(entity, view)
                            })
                        {
                            return;
                        }
                        if !no_frustum_culling && !no_cpu_culling {
                            if let Some(model_aabb) = maybe_model_aabb {
                                let world_from_local = transform.affine();
                                let model_sphere = Sphere {
                                    center: world_from_local.transform_point3a(model_aabb.center),
                                    radius: transform.radius_vec3a(model_aabb.half_extents),
                                };
                                if !frustum.intersects_sphere(&model_sphere, false) {
                                    return;
                                }
                                if !frustum.intersects_obb(
                                    model_aabb,
                                    &world_from_local,
                                    true,
                                    false,
                                ) {
                                    return;
                                }
                            }
                        }

                        // Already `0b01` → no-op (no `Changed`); `HIDDEN` (`0b00`) → `0b01` + `Changed`.
                        view_visibility.set_visible();
                        local.1.push(entity);
                        if let Some(visibility_class) = visibility_class {
                            for visibility_class_id in visibility_class.iter() {
                                local
                                    .0
                                    .entry(*visibility_class_id)
                                    .or_default()
                                    .push(entity);
                            }
                        }
                    },
                );

            for (class_queues, seen) in thread_queues.iter_mut() {
                for (class, entities) in class_queues {
                    if !entities.is_empty() {
                        visible_entities.get_mut(*class).append(entities);
                    }
                }
                for entity in seen.drain(..) {
                    record_visible(entity, gen, &mut visible_stamp, &mut next_visible);
                }
            }
        }

        // Layered entities (UI, portrait booths, UI models, debug panel): small pool, serial scan.
        let mut layered = vis_queries.p1();
        for (
            entity,
            inherited_visibility,
            mut view_visibility,
            visibility_class,
            entity_mask,
            maybe_model_aabb,
            transform,
            no_frustum_culling,
            has_visibility_range,
        ) in &mut layered
        {
            if !inherited_visibility.get() || !view_mask.intersects(entity_mask) {
                continue;
            }
            if has_visibility_range
                && visible_entity_ranges
                    .is_some_and(|ranges| !ranges.entity_is_in_range_of_view(entity, view))
            {
                continue;
            }
            if !no_frustum_culling && !no_cpu_culling {
                if let Some(model_aabb) = maybe_model_aabb {
                    let world_from_local = transform.affine();
                    let model_sphere = Sphere {
                        center: world_from_local.transform_point3a(model_aabb.center),
                        radius: transform.radius_vec3a(model_aabb.half_extents),
                    };
                    if !frustum.intersects_sphere(&model_sphere, false) {
                        continue;
                    }
                    if !frustum.intersects_obb(model_aabb, &world_from_local, true, false) {
                        continue;
                    }
                }
            }

            view_visibility.set_visible();
            record_visible(entity, gen, &mut visible_stamp, &mut next_visible);
            if let Some(visibility_class) = visibility_class {
                for visibility_class_id in visibility_class.iter() {
                    visible_entities.get_mut(*visibility_class_id).push(entity);
                }
            }
        }
    }

    // Transition entities that were visible last frame and are no longer visible in any active
    // view to `ViewVisibility::HIDDEN` (triggering `Changed<ViewVisibility>` only on that flip).
    let mut all_view_vis = vis_queries.p2();
    for &entity in prev_visible.iter() {
        let idx = entity.index_u32() as usize;
        if visible_stamp.get(idx).copied() != Some(gen) {
            if let Ok((_, mut vv)) = all_view_vis.get_mut(entity) {
                if vv.get() {
                    *vv = ViewVisibility::HIDDEN;
                }
            }
        }
    }
    std::mem::swap(&mut *prev_visible, &mut *next_visible);
}

/// Strips stale `ViewShadowBindings`, `ViewClusterBindings`, and `MeshViewBindGroup` from
/// inactive `Camera3d` render entities (`Without<ExtractedView>`). Bevy removes `ExtractedView`
/// when `Camera::is_active` flips false, but leaves the PBR view binding components attached, so
/// `prepare_mesh_view_bind_groups` would otherwise recreate bind groups every frame for every
/// sleeping portrait and UI-model booth.
#[allow(clippy::type_complexity)]
fn strip_inactive_view_bindings(
    mut commands: Commands,
    stale: Query<
        Entity,
        (
            Without<bevy::render::view::ExtractedView>,
            Or<(
                With<bevy::pbr::ViewShadowBindings>,
                With<bevy::pbr::ViewClusterBindings>,
            )>,
        ),
    >,
) {
    for entity in &stale {
        commands.entity(entity).try_remove::<(
            bevy::pbr::ViewShadowBindings,
            bevy::pbr::ViewClusterBindings,
            bevy::pbr::MeshViewBindGroup,
        )>();
    }
}

/// Drops frustum-culled (`ViewVisibility == false`) and despawned entities from Bevy's
/// `MeshesToReextractNextFrame` before `extract_meshes_for_gpu_building` runs. Entities whose
/// `WowModelMaterial` is lazily deferred while behind the camera would otherwise spin forever in
/// `extract_meshes_for_gpu_building` → `collect_meshes_for_gpu_building`; once they rotate into
/// view, `Changed<ViewVisibility>` re-extracts them and `lazy::realize_bound` materializes them.
fn prune_hidden_reextract_meshes(
    mut meshes: ResMut<bevy::pbr::MeshesToReextractNextFrame>,
    vis: Extract<Query<&ViewVisibility>>,
) {
    if meshes.is_empty() {
        return;
    }
    meshes.retain(|main_entity| vis.get(**main_entity).is_ok_and(|v| v.get()));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transform_app() -> App {
        let mut app = App::new();
        app.add_plugins(bevy::transform::TransformPlugin);
        app.add_plugins(FastBevyPlugin);
        app.finish();
        app.cleanup();
        app
    }

    #[test]
    fn stationary_root_does_not_mark_global_transform_changed_when_child_moves() {
        let mut app = transform_app();
        let root = app.world_mut().spawn(Transform::from_xyz(10.0, 0.0, 0.0)).id();
        let mover = app
            .world_mut()
            .spawn((Transform::from_xyz(1.0, 0.0, 0.0), ChildOf(root)))
            .id();
        let sibling = app
            .world_mut()
            .spawn((Transform::from_xyz(0.0, 2.0, 0.0), ChildOf(root)))
            .id();
        app.update();

        assert_eq!(
            app.world().get::<GlobalTransform>(mover).unwrap().translation(),
            Vec3::new(11.0, 0.0, 0.0)
        );
        assert_eq!(
            app.world().get::<GlobalTransform>(sibling).unwrap().translation(),
            Vec3::new(10.0, 2.0, 0.0)
        );

        let root_tick_before = app
            .world()
            .entity(root)
            .get_ref::<GlobalTransform>()
            .unwrap()
            .last_changed();
        let sibling_tick_before = app
            .world()
            .entity(sibling)
            .get_ref::<GlobalTransform>()
            .unwrap()
            .last_changed();

        // Move only `mover`.
        app.world_mut().get_mut::<Transform>(mover).unwrap().translation.x = 3.0;
        app.update();

        assert_eq!(
            app.world().get::<GlobalTransform>(mover).unwrap().translation(),
            Vec3::new(13.0, 0.0, 0.0)
        );
        assert_eq!(
            app.world()
                .entity(root)
                .get_ref::<GlobalTransform>()
                .unwrap()
                .last_changed(),
            root_tick_before,
            "stationary root GlobalTransform must not be marked changed when only a child moved"
        );
        assert_eq!(
            app.world()
                .entity(sibling)
                .get_ref::<GlobalTransform>()
                .unwrap()
                .last_changed(),
            sibling_tick_before,
            "unchanged sibling GlobalTransform must not be marked changed"
        );
    }

    #[test]
    fn deep_hierarchy_and_parallel_burst_propagate_accurately() {
        let mut app = transform_app();
        let mut leaves = Vec::new();
        for i in 0..40 {
            let root = app
                .world_mut()
                .spawn(Transform::from_xyz(i as f32, 0.0, 0.0))
                .id();
            let mid = app
                .world_mut()
                .spawn((Transform::from_xyz(0.0, 2.0, 0.0), ChildOf(root)))
                .id();
            let leaf = app
                .world_mut()
                .spawn((Transform::from_xyz(0.0, 0.0, 3.0), ChildOf(mid)))
                .id();
            leaves.push((root, mid, leaf, i as f32));
        }
        app.update();

        for &(_, _, leaf, x) in &leaves {
            assert_eq!(
                app.world().get::<GlobalTransform>(leaf).unwrap().translation(),
                Vec3::new(x, 2.0, 3.0)
            );
        }

        // Move all 40 roots (hits parallel threshold >= 32).
        for &(root, _, _, x) in &leaves {
            app.world_mut().get_mut::<Transform>(root).unwrap().translation.x = x + 100.0;
        }
        app.update();

        for &(_, _, leaf, x) in &leaves {
            assert_eq!(
                app.world().get::<GlobalTransform>(leaf).unwrap().translation(),
                Vec3::new(x + 100.0, 2.0, 3.0)
            );
        }
    }

    #[test]
    fn reparent_and_orphan_update_global_transforms() {
        let mut app = transform_app();
        let parent_a = app.world_mut().spawn(Transform::from_xyz(10.0, 0.0, 0.0)).id();
        let parent_b = app.world_mut().spawn(Transform::from_xyz(50.0, 0.0, 0.0)).id();
        let child = app
            .world_mut()
            .spawn((Transform::from_xyz(1.0, 0.0, 0.0), ChildOf(parent_a)))
            .id();
        let grandchild = app
            .world_mut()
            .spawn((Transform::from_xyz(0.0, 5.0, 0.0), ChildOf(child)))
            .id();
        app.update();
        assert_eq!(
            app.world().get::<GlobalTransform>(grandchild).unwrap().translation(),
            Vec3::new(11.0, 5.0, 0.0)
        );

        // Reparent `child` from `parent_a` to `parent_b`.
        app.world_mut().entity_mut(child).insert(ChildOf(parent_b));
        app.update();
        assert_eq!(
            app.world().get::<GlobalTransform>(grandchild).unwrap().translation(),
            Vec3::new(51.0, 5.0, 0.0)
        );

        // Orphan `child` (now a root with Children).
        app.world_mut().entity_mut(child).remove::<ChildOf>();
        app.update();
        assert_eq!(
            app.world().get::<GlobalTransform>(child).unwrap().translation(),
            Vec3::new(1.0, 0.0, 0.0)
        );
        assert_eq!(
            app.world().get::<GlobalTransform>(grandchild).unwrap().translation(),
            Vec3::new(1.0, 5.0, 0.0)
        );
    }

    #[test]
    fn check_visibility_fast_partitions_layers_and_keeps_pickbox() {
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>();
        app.add_plugins((
            bevy::transform::TransformPlugin,
            bevy::camera::visibility::VisibilityPlugin,
            FastBevyPlugin,
        ));
        app.finish();
        app.cleanup();

        let world_cam = app
            .world_mut()
            .spawn((
                Camera::default(),
                VisibleEntities::default(),
                Frustum::default(),
                NoCpuCulling,
            ))
            .id();
        let ui_cam = app
            .world_mut()
            .spawn((
                Camera::default(),
                VisibleEntities::default(),
                Frustum::default(),
                RenderLayers::layer(1),
                NoCpuCulling,
            ))
            .id();

        let world_mesh = app
            .world_mut()
            .spawn((
                Mesh3d::default(),
                Transform::default(),
                Visibility::Visible,
            ))
            .id();
        let parked_mesh = app
            .world_mut()
            .spawn((
                Mesh3d::default(),
                ParkedMesh(Handle::default()),
                Transform::default(),
                Visibility::Visible,
            ))
            .id();
        let pick_box = app
            .world_mut()
            .spawn((
                PickBox,
                Transform::default(),
                Visibility::Visible,
            ))
            .id();
        let ui_quad = app
            .world_mut()
            .spawn((
                Mesh2d::default(),
                RenderLayers::layer(1),
                Transform::default(),
                Visibility::Visible,
            ))
            .id();

        app.update();

        assert!(app.world().get::<ViewVisibility>(world_mesh).unwrap().get());
        assert!(app.world().get::<ViewVisibility>(pick_box).unwrap().get());
        assert!(app.world().get::<ViewVisibility>(ui_quad).unwrap().get());
        assert!(
            !app.world().get::<ViewVisibility>(parked_mesh).unwrap().get(),
            "ParkedMesh must be excluded from check_visibility_fast"
        );

        let world_vis = app.world().get::<VisibleEntities>(world_cam).unwrap();
        assert!(world_vis.entities.values().any(|v| v.contains(&world_mesh)));
        assert!(!world_vis.entities.values().any(|v| v.contains(&ui_quad)));

        let ui_vis = app.world().get::<VisibleEntities>(ui_cam).unwrap();
        assert!(ui_vis.entities.values().any(|v| v.contains(&ui_quad)));
        assert!(!ui_vis.entities.values().any(|v| v.contains(&world_mesh)));
    }

    #[test]
    fn advance_animations_fast_matches_bevy_wrap_and_completion_semantics() {
        use bevy::animation::graph::{AnimationGraph, AnimationGraphHandle};
        use bevy::animation::{AnimationClip, RepeatAnimation};
        use bevy::time::TimeUpdateStrategy;
        use std::time::Duration;

        let mut fast_app = App::new();
        fast_app
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
                100,
            )))
            .add_plugins((
                MinimalPlugins,
                bevy::asset::AssetPlugin::default(),
                bevy::animation::AnimationPlugin,
                FastBevyPlugin,
            ));
        let mut stock_app = App::new();
        stock_app
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
                100,
            )))
            .add_plugins((
                MinimalPlugins,
                bevy::asset::AssetPlugin::default(),
                bevy::animation::AnimationPlugin,
            ));

        let spawn_cases = |app: &mut App| {
            let mut clip = AnimationClip::default();
            clip.set_duration(0.3);
            let ch = app.world_mut().resource_mut::<Assets<AnimationClip>>().add(clip);
            let mut graph = AnimationGraph::new();
            let n_never = graph.add_clip(ch.clone(), 1.0, graph.root);
            let n_forever = graph.add_clip(ch.clone(), 1.0, graph.root);
            let n_count = graph.add_clip(ch.clone(), 1.0, graph.root);
            let n_rev = graph.add_clip(ch.clone(), 1.0, graph.root);
            let n_paused = graph.add_clip(ch, 1.0, graph.root);
            let gh = app
                .world_mut()
                .resource_mut::<Assets<AnimationGraph>>()
                .add(graph);
            let mut player = AnimationPlayer::default();
            player.play(n_never);
            player.play(n_forever).repeat();
            player.play(n_count).set_repeat(RepeatAnimation::Count(2));
            player.play(n_rev).repeat().set_speed(-1.0).set_seek_time(0.2);
            player.play(n_paused).repeat().pause();
            let e = app
                .world_mut()
                .spawn((player, AnimationGraphHandle(gh)))
                .id();
            (e, [n_never, n_forever, n_count, n_rev, n_paused])
        };

        let (ef, nf) = spawn_cases(&mut fast_app);
        let (es, ns) = spawn_cases(&mut stock_app);
        // Step 8 fixed 0.1s ticks across multiple wraps and completions.
        for _ in 0..8 {
            fast_app.update();
            stock_app.update();
            let pf = fast_app.world().get::<AnimationPlayer>(ef).unwrap();
            let ps = stock_app.world().get::<AnimationPlayer>(es).unwrap();
            for (a, b) in nf.iter().zip(&ns) {
                let af = pf.animation(*a).unwrap();
                let as_ = ps.animation(*b).unwrap();
                assert!(
                    (af.seek_time() - as_.seek_time()).abs() < 1e-5,
                    "seek_time mismatch: fast={} stock={}",
                    af.seek_time(),
                    as_.seek_time()
                );
                assert_eq!(af.completions(), as_.completions());
                assert_eq!(af.is_finished(), as_.is_finished());
            }
        }
    }

    #[test]
    fn install_fast_render_schedules_caps_gpu_preprocessing_to_preprocessing_only() {
        use bevy::render::batching::gpu_preprocessing::{
            GpuPreprocessingMode, GpuPreprocessingSupport,
        };

        let mut world = World::new();
        world.insert_resource(GpuPreprocessingSupport {
            max_supported_mode: GpuPreprocessingMode::Culling,
        });
        install_fast_render_schedules(&mut world);
        assert!(
            world.resource::<GpuPreprocessingSupport>().max_supported_mode
                == GpuPreprocessingMode::PreprocessingOnly,
            "Culling must cap to PreprocessingOnly when WOW_INDIRECT is unset"
        );

        let mut none_world = World::new();
        none_world.insert_resource(GpuPreprocessingSupport {
            max_supported_mode: GpuPreprocessingMode::None,
        });
        install_fast_render_schedules(&mut none_world);
        assert!(
            none_world
                .resource::<GpuPreprocessingSupport>()
                .max_supported_mode
                == GpuPreprocessingMode::None,
            "None must stay None"
        );
    }

    #[test]
    fn static_transform_leaf_settles_and_still_inherits_parent_moves() {
        let mut app = transform_app();
        let parent = app.world_mut().spawn(Transform::from_xyz(5.0, 0.0, 0.0)).id();
        let leaf = app
            .world_mut()
            .spawn((
                Transform::from_xyz(0.0, 2.0, 0.0),
                ChildOf(parent),
                StaticTransformLeaf,
            ))
            .id();
        app.update();

        assert!(
            app.world().get::<StaticTransformSettled>(leaf).is_some(),
            "StaticTransformLeaf must settle after initial propagation"
        );
        assert_eq!(
            app.world().get::<GlobalTransform>(leaf).unwrap().translation(),
            Vec3::new(5.0, 2.0, 0.0)
        );

        // Moving the parent still updates the settled leaf's GlobalTransform.
        app.world_mut().get_mut::<Transform>(parent).unwrap().translation.x = 12.0;
        app.update();
        assert_eq!(
            app.world().get::<GlobalTransform>(leaf).unwrap().translation(),
            Vec3::new(12.0, 2.0, 0.0)
        );
    }

    #[test]
    fn propagate_parent_transforms_fast_parallel_path_updates_all_dirty_roots() {
        let mut app = transform_app();
        let mut pairs = Vec::new();
        for i in 0..48 {
            let root = app
                .world_mut()
                .spawn(Transform::from_xyz(i as f32, 0.0, 0.0))
                .id();
            let child = app
                .world_mut()
                .spawn((Transform::from_xyz(0.0, 3.0, 0.0), ChildOf(root)))
                .id();
            pairs.push((root, child));
        }
        app.update();

        for (i, &(root, _)) in pairs.iter().enumerate() {
            app.world_mut().get_mut::<Transform>(root).unwrap().translation.z = (i * 2) as f32;
        }
        app.update();

        for (i, &(_, child)) in pairs.iter().enumerate() {
            assert_eq!(
                app.world().get::<GlobalTransform>(child).unwrap().translation(),
                Vec3::new(i as f32, 3.0, (i * 2) as f32)
            );
        }
    }

    #[test]
    fn check_wow_model_specialization_fast_tracks_components_and_bound_assets() {
        use benilla_assets::materials::WowModelMaterial;
        use bevy::asset::uuid::Uuid;

        let mut app = App::new();
        app.add_plugins((MinimalPlugins, bevy::asset::AssetPlugin::default()))
            .init_asset::<Mesh>()
            .init_asset::<WowModelMaterial>()
            .init_resource::<bevy::pbr::EntitiesNeedingSpecialization<WowModelMaterial>>()
            .add_systems(
                PostUpdate,
                check_wow_model_specialization_fast.after(bevy::asset::AssetEventSystems),
            );

        let bound_mesh = app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .add(Mesh::new(
                bevy::mesh::PrimitiveTopology::TriangleList,
                default(),
            ));
        let unrelated_mesh = app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .add(Mesh::new(
                bevy::mesh::PrimitiveTopology::TriangleList,
                default(),
            ));
        let mat_uuid = Uuid::from_u128(0x1111_2222_3333_4444_5555_6666_7777_8888);
        let mat_id = AssetId::<WowModelMaterial>::Uuid { uuid: mat_uuid };
        let unrelated_mat_id = AssetId::<WowModelMaterial>::Uuid {
            uuid: Uuid::from_u128(0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000),
        };
        let mat: Handle<WowModelMaterial> = Handle::Uuid(mat_uuid, std::marker::PhantomData);

        let entity = app
            .world_mut()
            .spawn((Mesh3d(bound_mesh.clone()), MeshMaterial3d(mat.clone())))
            .id();

        // 1. Newly spawned entity is collected via Changed<Mesh3d> / Changed<MeshMaterial3d>.
        app.update();
        assert_eq!(
            app.world()
                .resource::<bevy::pbr::EntitiesNeedingSpecialization<WowModelMaterial>>()
                .entities,
            vec![entity]
        );

        // 2. Steady frame with unrelated Mesh / WowModelMaterial events emits nothing.
        let _ = app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .get_mut(&unrelated_mesh);
        app.world_mut()
            .write_message(AssetEvent::Modified { id: unrelated_mat_id });
        app.update();
        assert!(
            app.world()
                .resource::<bevy::pbr::EntitiesNeedingSpecialization<WowModelMaterial>>()
                .entities
                .is_empty(),
            "unrelated asset events must not trigger WowModelMaterial specialization"
        );

        // 3. Modifying the bound Mesh catches the entity.
        let _ = app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .get_mut(&bound_mesh);
        app.update();
        assert_eq!(
            app.world()
                .resource::<bevy::pbr::EntitiesNeedingSpecialization<WowModelMaterial>>()
                .entities,
            vec![entity]
        );

        // 4. Modifying the bound WowModelMaterial catches the entity.
        app.world_mut()
            .write_message(AssetEvent::Modified { id: mat_id });
        app.update();
        assert_eq!(
            app.world()
                .resource::<bevy::pbr::EntitiesNeedingSpecialization<WowModelMaterial>>()
                .entities,
            vec![entity]
        );

        // 5. Next quiet frame clears the list.
        app.update();
        assert!(app
            .world()
            .resource::<bevy::pbr::EntitiesNeedingSpecialization<WowModelMaterial>>()
            .entities
            .is_empty());
    }

    #[test]
    fn fast_visibility_preserves_view_visibility_change_ticks_and_settled_parent_propagation() {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            bevy::asset::AssetPlugin::default(),
            bevy::transform::TransformPlugin,
            bevy::camera::visibility::VisibilityPlugin,
            FastBevyPlugin,
        ))
        .init_asset::<Mesh>();
        app.finish();
        app.cleanup();

        let _cam = app
            .world_mut()
            .spawn((
                Camera::default(),
                VisibleEntities::default(),
                Frustum::default(),
                NoCpuCulling,
                Transform::default(),
            ))
            .id();
        let parent = app
            .world_mut()
            .spawn((Visibility::Inherited, Transform::default()))
            .id();
        let leaf = app
            .world_mut()
            .spawn((
                Visibility::Inherited,
                VisibilityClass::default(),
                Transform::default(),
                ChildOf(parent),
                crate::model_render::StaticUnitVisPart,
            ))
            .id();
        app.world_mut()
            .get_mut::<VisibilityClass>(leaf)
            .unwrap()
            .0
            .push(std::any::TypeId::of::<Mesh3d>());

        // Frame 1: becomes visible, settles into StaticVisSettled.
        app.update();
        assert!(app.world().get::<StaticVisSettled>(leaf).is_some());
        assert!(app.world().get::<InheritedVisibility>(leaf).unwrap().get());
        assert!(app.world().get::<ViewVisibility>(leaf).unwrap().get());
        let tick_visible = app
            .world()
            .entity(leaf)
            .get_ref::<ViewVisibility>()
            .unwrap()
            .last_changed();

        // Frame 2: stays visible -> ViewVisibility change tick must NOT advance.
        app.update();
        assert!(app.world().get::<ViewVisibility>(leaf).unwrap().get());
        assert_eq!(
            app.world()
                .entity(leaf)
                .get_ref::<ViewVisibility>()
                .unwrap()
                .last_changed(),
            tick_visible,
            "steady visible entity must not trigger Changed<ViewVisibility>"
        );

        // Frame 3: hide parent -> settled leaf inherits Hidden and ViewVisibility flips + changes.
        *app.world_mut().get_mut::<Visibility>(parent).unwrap() = Visibility::Hidden;
        app.update();
        assert!(!app.world().get::<InheritedVisibility>(leaf).unwrap().get());
        assert!(!app.world().get::<ViewVisibility>(leaf).unwrap().get());
        let tick_hidden = app
            .world()
            .entity(leaf)
            .get_ref::<ViewVisibility>()
            .unwrap()
            .last_changed();
        assert_ne!(
            tick_hidden, tick_visible,
            "visible -> hidden transition must trigger Changed<ViewVisibility>"
        );

        // Frame 4: stays hidden -> ViewVisibility change tick must NOT advance.
        app.update();
        assert_eq!(
            app.world()
                .entity(leaf)
                .get_ref::<ViewVisibility>()
                .unwrap()
                .last_changed(),
            tick_hidden,
            "steady hidden entity must not trigger Changed<ViewVisibility>"
        );

        // Frame 5: show parent -> settled leaf inherits Visible again.
        *app.world_mut().get_mut::<Visibility>(parent).unwrap() = Visibility::Inherited;
        app.update();
        assert!(app.world().get::<InheritedVisibility>(leaf).unwrap().get());
        assert!(app.world().get::<ViewVisibility>(leaf).unwrap().get());
        assert_ne!(
            app.world()
                .entity(leaf)
                .get_ref::<ViewVisibility>()
                .unwrap()
                .last_changed(),
            tick_hidden,
            "hidden -> visible transition must trigger Changed<ViewVisibility>"
        );
    }
}

/// The vendored bevy_ecs (`third_party/bevy_ecs/BENILLA.md`).
#[cfg(test)]
mod vendored_ecs_tests {
    use bevy::ecs::system::SystemState;
    use bevy::prelude::*;

    #[derive(Component)]
    struct Unit;
    #[derive(Component)]
    struct A;
    #[derive(Component)]
    #[component(storage = "SparseSet")]
    struct B;
    #[derive(Component)]
    struct C;

    /// Spawn set `bits` of the markers, on a unit or not.
    fn spawn(world: &mut World, bits: u32) {
        let mut e = world.spawn_empty();
        if bits & 1 != 0 {
            e.insert(Unit);
        }
        if bits & 2 != 0 {
            e.insert(A);
        }
        if bits & 4 != 0 {
            e.insert(B);
        }
        if bits & 8 != 0 {
            e.insert(C);
        }
    }

    type Held = (
        Query<'static, 'static, Entity, With<Unit>>,
        Query<'static, 'static, Entity, (With<Unit>, Without<A>)>,
        Query<'static, 'static, (Entity, Option<&'static A>), (With<B>, With<Unit>)>,
        Query<'static, 'static, Entity, Or<(With<A>, With<C>)>>,
    );

    fn found(world: &World, state: &mut SystemState<Held>) -> [Vec<Entity>; 4] {
        let (a, b, c, d) = state.get(world);
        let sorted = |mut v: Vec<Entity>| {
            v.sort();
            v
        };
        [
            sorted(a.iter().collect()),
            sorted(b.iter().collect()),
            sorted(c.iter().map(|(e, _)| e).collect()),
            sorted(d.iter().collect()),
        ]
    }

    /// A system's queries, brought up to date one archetype at a time, in one go, or built after
    /// them all, match the same entities.
    #[test]
    fn a_querys_archetypes_do_not_depend_on_when_it_saw_them() {
        let mut world = World::new();
        let mut each = SystemState::<Held>::new(&mut world);
        let mut late = SystemState::<Held>::new(&mut world);
        // Every order of adding matters to neither: the wide sets come first and last.
        for bits in [15, 1, 3, 8, 5, 7, 2, 9, 4, 11, 13, 6, 10, 12, 14, 0] {
            spawn(&mut world, bits);
            let mut fresh = SystemState::<Held>::new(&mut world);
            assert_eq!(found(&world, &mut each), found(&world, &mut fresh));
        }
        let all = found(&world, &mut late);
        assert_eq!(all, found(&world, &mut each));
        assert_eq!(all.map(|v| v.len()), [8, 4, 4, 12]);
    }

    /// The lock resolves bevy_ecs to `third_party/bevy_ecs`, at its version, with every hunk.
    #[test]
    fn bevy_ecs_resolves_to_the_vendored_patch() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let read = |rel: &str| {
            std::fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"))
        };
        let lock = read("Cargo.lock");
        let entry = lock
            .split("[[package]]")
            .find(|p| p.trim_start().starts_with("name = \"bevy_ecs\"\n"))
            .expect("Cargo.lock has no bevy_ecs");
        assert!(
            !entry.lines().any(|l| l.starts_with("source = ")),
            "bevy_ecs resolves to a registry copy, not the path patch:{entry}"
        );
        let version = |manifest: &str| {
            manifest
                .lines()
                .find_map(|l| l.strip_prefix("version = "))
                .map(str::to_owned)
        };
        assert_eq!(
            version(entry),
            version(&read("third_party/bevy_ecs/Cargo.toml"))
        );
        for (file, hunk) in [
            ("query/state.rs", "fresh < held.len()"),
            (
                "system/system_param.rs",
                "QueryState::new_uninitialized(world)",
            ),
            (
                "schedule/schedule.rs",
                "ambiguity_detection == LogLevel::Ignore",
            ),
            (
                "schedule/executor/multi_threaded.rs",
                "conflicting_pairs(&accesses)",
            ),
        ] {
            assert!(
                read(&format!("third_party/bevy_ecs/src/{file}")).contains(hunk),
                "third_party/bevy_ecs/src/{file} lost its hunk"
            );
        }
    }
}
