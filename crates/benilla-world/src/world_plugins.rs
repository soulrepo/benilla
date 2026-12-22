//! [`WorldPlugins`]: the world engine as one plugin group, instruments left to the program. The
//! order is the client's own, so the client and `benilla-worldview` stay diffable.

use avian3d::prelude::*;
use bevy::app::{MainScheduleOrder, PluginGroupBuilder};
use bevy::ecs::schedule::ScheduleLabel;
use bevy::prelude::*;

use benilla_assets::materials::{TerrainMaterial, WowModelMaterial};

/// Physics' own place in the frame, right before `PostUpdate`: in `PostUpdate` itself its systems
/// would run in no declared order against the ones that read or write what they touch.
#[derive(ScheduleLabel, Debug, Clone, PartialEq, Eq, Hash)]
struct PhysicsFrame;

/// The engine in one group; nothing in it may reach for a server, a player or a UI.
pub struct WorldPlugins;

impl PluginGroup for WorldPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            // The engine's WGSL first: every material below specializes against it, and an
            // unregistered shader fails silently.
            .add(crate::shaders::plugin)
            .add(MaterialPlugin::<TerrainMaterial>::default())
            .add(MaterialPlugin::<WowModelMaterial>::default())
            // Physics (avian3d): colliders, their BVH and the shape-casts of controller and picker.
            // With all dynamics/solver/contact plugins disabled below, running on [`PhysicsFrame`]
            // keeps `FixedMain` empty (avoiding 64 Hz fixed-schedule overhead) and delivers
            // streamed colliders to the spatial trees on the same frame. `WOW_PHYS_HZ` restores
            // the `FixedPostUpdate` schedule as a measurement lever.
            .add_group(if std::env::var_os("WOW_PHYS_HZ").is_some() {
                PhysicsPlugins::default()
            } else {
                PhysicsPlugins::new(PhysicsFrame)
            })
            // No contact pipeline: nothing reads a contact (the player is a shape-cast controller,
            // units carry no colliders), and trimesh pairs against terrain tiles cost whole ticks.
            // The collider BVH the shape-casts ride is `ColliderTreePlugin`'s, kept.
            .disable::<BvhBroadPhasePlugin>()
            // `SpatialQuery` reads `ColliderTrees` directly; nothing uses `RayCaster`/`ShapeCaster`
            // components.
            .disable::<SpatialQueryPlugin>()
            // No dynamics either: the world has no dynamic bodies, joints or force consumers, only
            // static colliders and kinematic transports that write `Position` directly, and no
            // `TransformInterpolation` user. Re-enable when a dynamic body enters the world.
            .disable::<ForcePlugin>()
            .disable::<MassPropertyPlugin>()
            .disable::<NarrowPhasePlugin<Collider>>()
            .disable::<JointPlugin>()
            .disable::<PhysicsInterpolationPlugin>()
            // `SolverSchedulePlugin` stays: it owns the step sets every kept system orders on.
            .disable::<SolverBodyPlugin>()
            .disable::<IntegratorPlugin>()
            .disable::<SolverPlugin>()
            .disable::<XpbdSolverPlugin>()
            .disable::<CcdPlugin>()
            .disable::<IslandPlugin>()
            .disable::<IslandSleepingPlugin>()
            .disable::<avian3d::dynamics::solver::joint_graph::JointGraphPlugin<FixedJoint>>()
            .disable::<avian3d::dynamics::solver::joint_graph::JointGraphPlugin<RevoluteJoint>>()
            .disable::<avian3d::dynamics::solver::joint_graph::JointGraphPlugin<PrismaticJoint>>()
            .disable::<avian3d::dynamics::solver::joint_graph::JointGraphPlugin<DistanceJoint>>()
            .disable::<avian3d::dynamics::solver::joint_graph::JointGraphPlugin<SphericalJoint>>()
            .add(WorldFoundation)
            // The per-frame transition order (Input → Stream → Present) by which the loading
            // screen covers a teleport the frame it happens.
            .add(crate::schedule::SchedulePlugin)
            // M2 billboard cards (glow halos, chains), faced to the camera each frame.
            .add(crate::billboard::BillboardPlugin)
            // The ground-fx decal lane, which orders itself on the billboard place set.
            .add(crate::ground_fx::plugin)
            .add(crate::frame_pace::plugin)
            // The skin palette: every rig's joint matrices, skinned in `wow_model.wgsl` in place of
            // Bevy's `SkinnedMesh`.
            .add(crate::rig_palette::plugin)
            // The rig machinery the palette reads: pose evaluation, composition and the global
            // sequences; the game decides which clip plays.
            .add(crate::rig_anim::plugin)
            // The per-instance body tint (a state kit's CharProc-1 colour), on the palette's slot.
            .add(crate::instance_tint::plugin)
            // The mat-anim table: each frame's UV and tint samples, so no material is mutated.
            .add(crate::mat_anim_table::plugin)
            // The M2 render lane: render alpha, water far-side twins and depth-prime twins.
            .add(crate::model_fade::plugin)
            .add(crate::model_render::plugin)
            .add(crate::zfill::plugin)
            // The straddle split, beside the two lanes it composes with.
            .add(crate::straddle::plugin)
            // Within-map art residency: the dedup caches expire by distance.
            .add(crate::art_scope::ArtScopePlugin)
            // Opens the patch chain (`AssetSet::Open`), which every other startup runs after.
            .add(crate::assets::AssetPlugin)
            // Map.dbc and the current map, keyed off by the streamers, loading screen and lighting.
            .add(crate::world_map::WorldMapPlugin)
            .add(crate::lighting::LightingPlugin)
            // Sky dome: the Light.dbc gradient backdrop (camera-centred), driven by the lighting.
            .add(crate::sky::SkyPlugin)
            // The WMO skybox, after `SkyPlugin`, whose dome it stands down.
            .add(crate::skybox::SkyboxPlugin)
            // Clouds: the reference's procedural field, glare occlusion and the visible layer.
            .add(crate::clouds::CloudsPlugin)
            // Weather (`SMSG_WEATHER`): the storm light blend and precipitation.
            .add(crate::weather::WeatherPlugin)
            // The sun disc and glow halo (`CSky::Render`).
            .add(crate::sun::SunPlugin)
            // The interior classifier: M2 entities in a WMO room lit off its baked floor colour.
            .add(crate::interior::InteriorPlugin)
            .add(crate::entity_shade::EntityShadePlugin)
            // The world camera's pose, published before the viewer authorities below read it.
            .add(crate::view::ViewPlugin)
            // The WMO portal PVS: groups reachable from the camera's, applied by `model_render`.
            .add(crate::wmo_portal::WmoPortalPlugin)
            // From inside a building, the exterior draws only through the flood's portal windows.
            .add(crate::exterior_cull::ExteriorCullPlugin)
            // Doodad animation: placed M2s loop their first and global sequences while drawn.
            .add(crate::doodad_anim::DoodadAnimPlugin)
            // Ground clutter: the catalog and per-chunk build; the active streamer scatters.
            .add(crate::clutter::ClutterPlugin)
            // Distant low-detail terrain (WDL): the fogged horizon hills beyond the streamed tiles.
            .add(crate::wdl::WdlPlugin)
            // Liquid: animated lake/river/ocean water surfaces (MCLQ), spawned with their tile.
            .add(crate::liquid::LiquidPlugin)
            .add(crate::particles::ParticlePlugin)
            // Water foam decals (`CWater0Ripple`): wake, ring and step-in splash.
            .add(crate::water_fx::WaterFxPlugin)
            .add(crate::ffx_glow::FfxGlowPlugin)
            .add(crate::ribbons::RibbonPlugin)
            // Stuck-modifier reconciliation: macOS system shortcuts (⇧⌘5) swallow modifier
            // releases without a focus loss, wedging every bare-key binding.
            .add(crate::modkeys::ModKeysPlugin)
            // Off macOS: a named key the keyboard layout moved (`caps:escape`) acts as that key.
            .add(crate::layout_keys::LayoutKeysPlugin)
            // Terrain streaming (`AdtTile` through the `AssetServer`): tiles with their doodads,
            // WMOs, liquid and clutter.
            .add(crate::terrain_stream::TerrainPlugin)
    }
}

/// The engine's bare settings, after `PhysicsPlugins`: [`SubstepCount`] overwrites its default.
struct WorldFoundation;

impl Plugin for WorldFoundation {
    fn build(&self, app: &mut App) {
        // One solver substep, not avian's 6: with no dynamic bodies, kinematic motion is exact at
        // any count. Revisit when a dynamic body enters the world.
        app.insert_resource(SubstepCount(1))
            // WoW's 19.29 yd/s² gravity for avian's 9.81; a feel knob, not a fidelity target.
            .insert_resource(Gravity(Vec3::NEG_Y * 19.291_105))
            // The view distance (`farclip`), one source for the far wall and the per-object cull.
            .init_resource::<crate::view::ViewDistance>()
            // `gxMultisample`, read once at the camera's spawn, as the reference latches it.
            .init_resource::<crate::view::MsaaSetting>()
            .init_resource::<crate::view::MsaaFormats>()
            // The texture filter (`trilinear`, `anisotropic`), read once at the CVar load: the
            // reference applies it on restart.
            .init_resource::<benilla_assets::TexFilterSetting>()
            // Its clamp to what this GPU accepts, in `finish()`, between the adapter and `Startup`.
            .add_plugins(crate::view::MsaaSupportPlugin)
            // The viewer's body, empty in a program with no avatar.
            .init_resource::<crate::view::Viewer>()
            // The dev state, whose defaults are the player's; the debug panel only edits it.
            .init_resource::<crate::dev_state::DebugState>()
            // The collider-set stamp cached collision answers are dated by; a removal is stamped in
            // `First`, before any consumer.
            .init_resource::<crate::collision::ColliderEpoch>()
            .init_resource::<crate::collision::MoverTraceExclusions>()
            .add_systems(First, crate::collision::track_collider_removals);
        // `STILL_INPUTS_CHANGED` is read only by the live FPS probes (`WOW_LIVE_FPS` /
        // `WOW_FPS_PROBE`); omit its full-world `Changed<InheritedVisibility>` scan otherwise.
        if std::env::var_os("WOW_LIVE_FPS").is_some() || std::env::var_os("WOW_FPS_PROBE").is_some()
        {
            app.add_systems(Last, crate::dev_state::count_still_inputs);
        }
        app.init_schedule(PhysicsFrame);
        app.world_mut()
            .resource_mut::<MainScheduleOrder>()
            .insert_before(PostUpdate, PhysicsFrame);
        // No pre-step transform propagation and reactive `GlobalTransform -> Position/Rotation`
        // sync: avian's built-in `transform_to_position` scans every static terrain/WMO/doodad
        // collider every tick calling `compute_transform()`. With `transform_to_position: false`,
        // `sync_changed_collider_transforms` visits only newly added or moved colliders.
        // `WOW_PHYS_PREPROP=1` restores avian's defaults.
        if std::env::var_os("WOW_PHYS_PREPROP").is_none() {
            app.insert_resource(avian3d::physics_transform::PhysicsTransformConfig {
                propagate_before_physics: false,
                transform_to_position: false,
                ..Default::default()
            });
            if std::env::var_os("WOW_PHYS_HZ").is_some() {
                app.add_systems(
                    FixedPostUpdate,
                    sync_changed_collider_transforms
                        .in_set(avian3d::physics_transform::PhysicsTransformSystems::TransformToPosition),
                );
                app.configure_sets(
                    FixedPostUpdate,
                    PhysicsSystems::StepSimulation.run_if(physics_step_needed),
                );
            } else {
                app.add_systems(
                    PhysicsFrame,
                    sync_changed_collider_transforms
                        .in_set(avian3d::physics_transform::PhysicsTransformSystems::TransformToPosition),
                );
                app.configure_sets(
                    PhysicsFrame,
                    PhysicsSystems::StepSimulation.run_if(physics_step_needed),
                );
            }
        }
        // Narrow phase and solver are disabled, so no spatial queries run during the physics step:
        // optimize the collider tree in place on the main thread without cloning subtrees or
        // spawning/blocking async tasks 64 times/second.
        app.insert_resource(ColliderTreeOptimization {
            optimize_in_place: true,
            use_async_tasks: false,
            ..Default::default()
        });
        // `WOW_PHYS_HZ=<hz>`: the fixed loop's rate, a measurement lever and never a setting (at
        // 8 Hz streamed colliders reach the spatial trees up to 125 ms late).
        if let Some(hz) = std::env::var("WOW_PHYS_HZ")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
        {
            app.insert_resource(bevy::time::Time::<bevy::time::Fixed>::from_hz(hz));
        }
        // Static transform tracking always on: movers are 1–3% of the world, so the adaptive
        // check's two full scans a frame could only ever conclude "track".
        app.insert_resource(bevy::transform::systems::StaticTransformOptimizations::enabled());
        // Fast replacements for Bevy's transform propagation, visibility culling, prepass, and
        // inactive-camera / deferred-material render-world housekeeping.
        app.add_plugins(crate::fast_bevy::FastBevyPlugin);
        // The retained static-world pass; `WOW_STATIC_GX=0` opts out, registering nothing.
        app.add_plugins(crate::static_gx::StaticGxPlugin);
        // `WOW_MERGE_CENSUS=1`: the merge census printer.
        if crate::static_merge::census_enabled() {
            app.add_systems(bevy::app::Update, crate::static_merge::log_merge_census);
        }
        // `WOW_UPLOAD_BUDGET=<MB>`: cap the per-frame GPU upload of meshes and images (bevy's
        // `RenderAssetBytesPerFrame`, unlimited by default), a measurement lever.
        if let Some(mb) = std::env::var("WOW_UPLOAD_BUDGET")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            app.insert_resource(bevy::render::render_asset::RenderAssetBytesPerFrame::new(
                mb * 1024 * 1024,
            ));
        }
        // Direct draws on every camera: Bevy's indirect lane is a per-draw encode loop on Metal
        // (no MULTI_DRAW_INDIRECT) plus GPU preprocessing; `WOW_INDIRECT=1` restores it. A
        // required component, as `NoIndirectDrawing` must ride a camera's spawn: the work-item
        // buffers latch the first time a view is seen, and a later insert panics in wgpu.
        if std::env::var_os("WOW_INDIRECT").is_none() {
            app.register_required_components::<bevy::camera::Camera, bevy::render::view::NoIndirectDrawing>();
        }
        // Benilla uses its own `SharedLightBuffer` rather than Bevy shadow-casting lights. Bevy's
        // `check_dir_light_mesh_visibility` otherwise queues an exclusive `world.query::<&mut
        // ViewVisibility>()` command every frame even with zero `DirectionalLight`s; gate the
        // three shadow/frusta/visibility sets on any shadow-casting Bevy light (with one cleanup
        // frame if toggled off).
        app.configure_sets(
            PostUpdate,
            (
                bevy::light::SimulationLightSystems::UpdateDirectionalLightCascades,
                bevy::light::SimulationLightSystems::UpdateLightFrusta,
                bevy::light::SimulationLightSystems::CheckLightVisibility,
            )
                .run_if(any_bevy_shadow_light),
        );
    }
}

/// Skip `run_physics_schedule` (`PhysicsSystems::StepSimulation`) on settled frames where no
/// collider spawned, despawned, changed, or moved for several ticks (with a short cooldown so
/// avian's incremental BVH optimization finishes after streaming or movement). Keep
/// `SubstepCount(1)` untouched (avian divides by substeps).
#[allow(clippy::type_complexity)]
fn physics_step_needed(
    changed: Query<
        (),
        (
            With<Collider>,
            Or<(
                Added<Collider>,
                Changed<Collider>,
                Changed<Position>,
                Changed<Rotation>,
                Changed<ColliderTransform>,
                Changed<CollisionLayers>,
                Changed<ColliderDisabled>,
                Changed<ColliderOf>,
                Changed<GlobalTransform>,
            )>,
        ),
    >,
    mut removed_colliders: RemovedComponents<Collider>,
    mut removed_disabled: RemovedComponents<ColliderDisabled>,
    mut initialized: Local<bool>,
    mut cooldown: Local<u8>,
) -> bool {
    let dirty = !*initialized
        || !changed.is_empty()
        || removed_colliders.read().last().is_some()
        || removed_disabled.read().last().is_some();
    *initialized = true;
    if dirty {
        *cooldown = 4;
    }
    if *cooldown > 0 {
        *cooldown -= 1;
        true
    } else {
        false
    }
}

/// Reactive replacement for avian's unfiltered `transform_to_position`: copies [`GlobalTransform`]
/// into [`Position`] and [`Rotation`] only when `GlobalTransform` changed or physics pose
/// components were just added, skipping thousands of static terrain/WMO/doodad colliders.
#[allow(clippy::type_complexity)]
fn sync_changed_collider_transforms(
    mut query: Query<
        (&GlobalTransform, &mut Position, &mut Rotation),
        Or<(Changed<GlobalTransform>, Added<Position>, Added<Rotation>)>,
    >,
    length_unit: Res<PhysicsLengthUnit>,
    last_physics_tick: Res<avian3d::schedule::LastPhysicsTick>,
    system_tick: bevy::ecs::system::SystemChangeTick,
) {
    let this_run = if last_physics_tick.0.get() == 0 {
        bevy::ecs::change_detection::Tick::new(1)
    } else {
        system_tick.this_run()
    };
    let distance_tolerance = length_unit.0 * 1e-5;
    let rotation_tolerance = 0.1_f32.to_radians();

    for (global_transform, mut position, mut rotation) in &mut query {
        let tf = global_transform.compute_transform();
        let transform_translation = tf.translation;
        let transform_rotation = Rotation::from(tf.rotation);

        let position_changed = !position.is_added()
            && position
                .last_changed()
                .is_newer_than(last_physics_tick.0, this_run);
        if !position_changed
            && (position.0 - transform_translation).abs().max_element() > distance_tolerance
        {
            position.0 = transform_translation;
        }

        let rotation_changed = !rotation.is_added()
            && rotation
                .last_changed()
                .is_newer_than(last_physics_tick.0, this_run);
        if !rotation_changed
            && rotation.angle_between(transform_rotation).abs() > rotation_tolerance
        {
            *rotation = transform_rotation;
        }
    }
}

/// True while any Bevy light has shadows enabled (plus one trailing frame if disabled so
/// visibility lists clear).
fn any_bevy_shadow_light(
    dir: Query<&bevy::light::DirectionalLight>,
    point: Query<&bevy::light::PointLight>,
    spot: Query<&bevy::light::SpotLight>,
    mut was_active: Local<bool>,
) -> bool {
    let active = dir.iter().any(|l| l.shadows_enabled)
        || point.iter().any(|l| l.shadows_enabled)
        || spot.iter().any(|l| l.shadows_enabled);
    let run = active || *was_active;
    *was_active = active;
    run
}
