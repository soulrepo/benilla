//! Targeted replacements and housekeeping for Bevy 0.18 core systems that hit pathological
//! overhead on Benilla's ~30k-entity Stormwind scene:
//!
//! 1. **Transform propagation** (`mark_dirty_trees_hier`, `propagate_parent_transforms_fast`,
//!    `sync_simple_transforms_fast`): restricts dirty-tree marking to hierarchy entities, uses
//!    `set_if_neq` on roots so animating child anchors do not spuriously dirty stationary roots,
//!    and walks dirty subtrees inline without Bevy's `max_depth = 1` spin-locking worker pool.
//! 2. **Visibility culling** (`check_visibility_fast`): filters to renderable/pickable entities
//!    (`VisibilityClass` or `PickBox`, excluding `ParkedMesh`), skips all layer-0 world entities for
//!    non-layer-0 cameras (UI/booths), and scans the small layered pool serially.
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
        app.add_systems(PreStartup, install_fast_bevy_schedules);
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

    // 2. Replace Bevy's check_visibility in PostUpdate when VisibilityPlugin ran.
    if targets.visibility {
        let _ = world.try_schedule_scope(PostUpdate, |world, schedule| {
            let removed = schedule
                .remove_systems_in_set(
                    bevy::camera::visibility::check_visibility,
                    world,
                    ScheduleCleanupPolicy::RemoveSystemsOnly,
                )
                .unwrap_or(0);
            if removed > 0 {
                schedule.add_systems(
                    check_visibility_fast
                        .in_set(VisibilitySystems::CheckVisibility)
                        .after(bevy::camera::visibility::check_visibility_ranges),
                );
            }
        });
    }

    // 3. Remove unused Prepass previous-transform sweep in PreUpdate when PbrPlugin ran.
    if targets.pbr {
        let _ = world.try_schedule_scope(PreUpdate, |world, schedule| {
            let _ = schedule.remove_systems_in_set(
                bevy::pbr::update_mesh_previous_global_transforms,
                world,
                ScheduleCleanupPolicy::RemoveSystemsOnly,
            );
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

/// ZST marker placed on static leaf world meshes ([`crate::model_render::StaticWorldVisPart`] or
/// [`StaticTransformLeaf`] with `ChildOf` and no `Children`) after their initial transform
/// propagation so [`mark_dirty_trees_hier`] skips tens of thousands of immutable static meshes at
/// archetype level.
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
            )>,
            With<ChildOf>,
            Without<Children>,
        ),
    >,
    mut orphaned: RemovedComponents<ChildOf>,
    mut transforms: Query<&mut TransformTreeChanged>,
    parents: Query<&ChildOf>,
    mut commands: Commands,
) {
    for entity in changed_transforms.iter() {
        if static_leaves.contains(entity) {
            commands.entity(entity).insert(StaticTransformSettled);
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

/// Fast hierarchical transform propagation:
/// - Queries only dirty roots (`Changed<TransformTreeChanged>`).
/// - Uses `set_if_neq` on roots so moving child anchors under a stationary unit/doodad root do not
///   emit spurious `Changed<GlobalTransform>` on the root or re-walk unchanged sibling meshes.
/// - Walks each dirty root's shallow subtree iteratively inline (serial below 32 dirty roots,
///   parallel across roots at 32+), avoiding Bevy's `max_depth = 1` spin-locking worker pool.
#[allow(clippy::type_complexity)]
fn propagate_parent_transforms_fast(
    mut roots: Query<
        (Entity, Ref<Transform>, &mut GlobalTransform, &Children),
        (Without<ChildOf>, Changed<TransformTreeChanged>),
    >,
    nodes: FastNodeQuery,
    mut serial_roots: Local<Vec<Entity>>,
    mut serial_stack: Local<Vec<(Entity, GlobalTransform, bool)>>,
    par_stacks: Local<Parallel<Vec<(Entity, GlobalTransform, bool)>>>,
) {
    const PAR_ROOT_THRESHOLD: usize = 32;

    // Collect up to the parallel threshold in a single scan over `roots`, avoiding a second
    // full-table scan on steady-state frames with fewer than 32 dirty roots.
    serial_roots.clear();
    for (root, _, _, _) in roots.iter() {
        serial_roots.push(root);
        if serial_roots.len() >= PAR_ROOT_THRESHOLD {
            break;
        }
    }
    if serial_roots.is_empty() {
        return;
    }

    if serial_roots.len() < PAR_ROOT_THRESHOLD {
        let stack = &mut *serial_stack;
        let nodes_ref = &nodes;
        for &root_e in serial_roots.iter() {
            let Ok((root, transform, mut root_global, root_children)) = roots.get_mut(root_e)
            else {
                continue;
            };
            stack.clear();
            let root_changed = root_global.set_if_neq(GlobalTransform::from(*transform));
            let root_gt = *root_global;
            // SAFETY: `serial_roots` holds distinct root entities (`Without<ChildOf>`), run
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

    // Parallel path for large dirty bursts (ADT tile spawns, teleports).
    let nodes_ref = &nodes;
    roots.par_iter_mut().for_each_init(
        || par_stacks.borrow_local_mut(),
        |stack, (root, transform, mut root_global, root_children)| {
            stack.clear();
            let root_changed = root_global.set_if_neq(GlobalTransform::from(*transform));
            let root_gt = *root_global;
            // SAFETY: Each root entity is unique (`Without<ChildOf>`). Before mutating any child
            // we assert `child_of.parent() == parent`, verifying the traversed edges form a
            // disjoint forest with no cycles or shared descendants across roots.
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
        },
    );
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

/// Layer-partitioned, `VisibilityClass`/`PickBox`-filtered replacement for Bevy's
/// `check_visibility`:
/// - Non-layer-0 cameras (UI pass, portrait booths, UI model tiles, debug panel) never scan the
///   layer-0 world query at all.
/// - Non-renderable hierarchy roots (`Without<VisibilityClass>, Without<PickBox>`) and
///   [`ParkedMesh`] entities are excluded at the archetype level.
/// - The small `With<RenderLayers>` pool (~300–500 UI/booth entities) runs serially with zero
///   `ComputeTaskPool` barrier.
#[allow(clippy::type_complexity)]
fn check_visibility_fast(
    mut thread_queues: Local<Parallel<TypeIdMap<Vec<Entity>>>>,
    mut view_query: Query<(
        Entity,
        &mut VisibleEntities,
        &Frustum,
        Option<&RenderLayers>,
        &Camera,
        Has<NoCpuCulling>,
    )>,
    mut default_layer: Query<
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
    mut layered: Query<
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
    visible_entity_ranges: Option<Res<VisibleEntityRanges>>,
) {
    let visible_entity_ranges = visible_entity_ranges.as_deref();
    let default_mask = RenderLayers::default();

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
            default_layer
                .par_iter_mut()
                .batching_strategy(BatchingStrategy::fixed(256))
                .for_each_init(
                    || thread_queues.borrow_local_mut(),
                    |queue,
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

                        view_visibility.set_visible();
                        if let Some(visibility_class) = visibility_class {
                            for visibility_class_id in visibility_class.iter() {
                                queue.entry(*visibility_class_id).or_default().push(entity);
                            }
                        }
                    },
                );

            for class_queues in thread_queues.iter_mut() {
                for (class, entities) in class_queues {
                    if !entities.is_empty() {
                        visible_entities.get_mut(*class).append(entities);
                    }
                }
            }
        }

        // Layered entities (UI, portrait booths, UI models, debug panel): small pool, serial scan.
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
            if let Some(visibility_class) = visibility_class {
                for visibility_class_id in visibility_class.iter() {
                    visible_entities.get_mut(*visibility_class_id).push(entity);
                }
            }
        }
    }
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
        commands.entity(entity).remove::<(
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
}
