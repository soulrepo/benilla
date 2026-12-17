//! The render-world half of the retained pass: extraction of the published set, per-region GPU
//! assembly against the shared texture pool, the pipelines, and the draw node before the main
//! opaque pass. Texture dims and formats exist only here (BLP images are `RENDER_WORLD`-only), so
//! a region draws once every member's `GpuImage` is resident.

use bevy::camera::primitives::Aabb;
use bevy::camera::{MainPassResolutionOverride, Viewport};
use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
use bevy::core_pipeline::core_3d::{AlphaMask3d, Opaque3d, CORE_3D_DEPTH_FORMAT};
use bevy::ecs::query::QueryItem;
use bevy::image::Image;
use bevy::mesh::VertexBufferLayout;
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::render::camera::ExtractedCamera;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::mesh::allocator::MeshAllocator;
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_graph::{
    Node, NodeRunError, RenderGraph, RenderGraphContext, RenderLabel, RenderSubGraph, ViewNode,
    ViewNodeRunner,
};
use bevy::render::render_phase::{TrackedRenderPass, ViewBinnedRenderPhases};
use bevy::render::render_resource::binding_types::{
    sampler, storage_buffer_read_only_sized, texture_2d_array, uniform_buffer, uniform_buffer_sized,
};
use bevy::render::render_resource::*;
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue};
use bevy::render::texture::GpuImage;
use bevy::render::view::{
    ExtractedView, Msaa, ViewDepthTexture, ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms,
};
use bevy::render::{Render, RenderSystems};
use bevy::shader::ShaderDefVal;
use std::ops::Range;

/// One baked item's draw facts, in bake order: the vertex word's low bits index its record.
#[derive(Clone)]
pub(crate) struct GxItemDraw {
    pub index_range: Range<u32>,
    pub texture: Option<AssetId<Image>>,
    pub cutout: bool,
    pub two_sided: bool,
    #[allow(dead_code)] // bake-side bookkeeping; the node draws by index range alone
    pub vertex_range: Range<u32>,
    /// The selection key (a WMO group or a prop referrer set); `None` on cell items.
    pub group: Option<u16>,
    /// The authored batch order (the coplanar-MOBA clip-z nudge; 0 on cell items).
    pub order: u16,
    /// The MOMT SIDN night-glow colour (gamma bytes; zero on cell items).
    pub sidn: [u8; 3],
    /// The interior prop's SH-probe slot, record column w bits 1..=13; 0 elsewhere.
    pub slot: u16,
}

/// One baked cell or region, published by the main-world flush.
#[derive(Clone)]
pub(crate) struct GxCellDraw {
    pub mesh: Handle<Mesh>,
    /// Bake-order triangle indices; `assemble_region` reorders them by `(bucket, pool_slot, group)`
    /// into a region-owned GPU index buffer so all items sharing a texture-array class coalesce.
    pub indices: std::sync::Arc<[u32]>,
    /// The recentring origin: shader world = vertex + origin.
    pub origin: Vec3,
    /// Mesh-local bound (recentred); world bound = origin + this.
    pub aabb: Aabb,
    pub draws: Vec<GxItemDraw>,
    /// The exile kill bitmap, bit i dropping item i; all-zero on regions.
    pub killed: Vec<u64>,
    /// Bumped on every bitmap change; the render side re-syncs the kill column on a new one.
    pub killed_rev: u32,
    /// Mesh-local bounds per selection key (group or referrer set) for the cull; empty on cells.
    pub groups: Vec<(u16, Aabb)>,
    /// A prop region's distinct referrer sets, indexed like `groups`.
    pub sets: Vec<std::sync::Arc<[u16]>>,
}

/// Marks the world camera, the one view the pass draws into, so no portrait-booth view gets
/// world cells.
#[derive(Component, Clone, Copy, Default, ExtractComponent)]
pub(crate) struct StaticGxView;

/// Mark the world camera, again whenever it respawns.
fn mark_world_camera(
    mut commands: Commands,
    cam: Query<Entity, (With<crate::view::WorldCamera>, Without<StaticGxView>)>,
) {
    for e in &cam {
        commands.entity(e).insert(StaticGxView);
    }
}

/// One entry of the doodad-phase draw list: ADT-doodad cells and WMO-prop regions are one phase
/// in the 1.12 order (the M2 scene, after the WMOs), so they sort near-first together.
#[derive(Clone, PartialEq)]
pub(crate) enum GxDoodadVis {
    Cell((i32, i32)),
    Prop(Entity, GxSel),
}

/// One region's verdicts this frame, indexed by group (WMO) or referrer set (props).
#[derive(Clone, Default, PartialEq)]
pub(crate) struct GxSel {
    /// Drawn this frame: PVS ∧ frustum ∧ farclip ∧ the exterior window gate.
    pub drawn: Vec<bool>,
    /// On the interior fog lane: the client's per-group `[0xca7f00]`, from the portal flood
    /// ([`crate::wmo_portal::GroupPvs::interior_fog`]).
    pub fog: Vec<bool>,
}

/// The published half the render world clones each frame. Both the maps and their regions sit
/// behind `Arc`, so camera-driven `visible` updates clone three pointer bumps instead of three
/// `HashMap`s, and `publish_gx_world` checks map identity in O(1).
#[derive(Clone, Default, Resource, ExtractResource)]
pub(crate) struct GxWorld {
    pub cells: std::sync::Arc<HashMap<(i32, i32), std::sync::Arc<GxCellDraw>>>,
    /// This frame's doodad-phase draw list, near-first across cells and prop regions.
    pub visible: Vec<GxDoodadVis>,
    pub wmos: std::sync::Arc<HashMap<Entity, std::sync::Arc<GxCellDraw>>>,
    /// The prop regions, keyed like `wmos` but apart, so a prop arrival never re-bakes a building.
    pub props: std::sync::Arc<HashMap<Entity, std::sync::Arc<GxCellDraw>>>,
    /// This frame's per-group admission per WMO region; the node draws only admitted runs.
    pub visible_wmos: Vec<(Entity, GxSel)>,
}

use super::pool::GxTexturePool;

/// Record column w, bit 14: the item's interior fog lane, read by `static_gx.wgsl`. Bit 0 is the
/// kill bit and bits 1..=13 the probe slot.
const RECORD_FOG_BIT: u32 = 1 << 14;

/// One coalesced draw run of adjacent live items sharing bind-group slot, pipeline bucket and
/// selection key; a killed item is never in one.
struct GxRun {
    /// Index into the region's `bind_groups`, not a pool class.
    slot: usize,
    cutout: bool,
    two_sided: bool,
    index_range: Range<u32>,
    /// The run's selection key; `None` for a cell run, which always draws.
    group: Option<u16>,
}

/// One item's position inside the pool-slot-sorted GPU index buffer, kept for kill-driven run
/// rebuilds without re-uploading indices.
struct GxOrderedItem {
    /// Original bake-order index into `GxCellDraw::killed` / `records`.
    orig_idx: usize,
    slot: u16,
    cutout: bool,
    two_sided: bool,
    group: Option<u16>,
    index_range: Range<u32>,
}

/// A region's assembled GPU state, cached until its bake (mesh handle) changes.
struct GxCellGpu {
    mesh: AssetId<Mesh>,
    /// Pool-slot-ordered GPU index buffer (`IndexFormat::Uint32`).
    index_buffer: Buffer,
    /// One bind group per pool class the region's items touch: (pool class, bind group).
    bind_groups: Vec<(u16, BindGroup)>,
    record_table: Buffer,
    #[allow(dead_code)] // held alive for the bind groups that reference it
    cell_uniform: Buffer,
    /// Items in sorted index-buffer order, kept for kill-driven run rebuilds.
    ordered_items: Vec<GxOrderedItem>,
    runs: Vec<GxRun>,
    /// CPU copy of the record table, which the kill and fog syncs rewrite and re-upload.
    records: Vec<[u32; 4]>,
    killed_applied: u32,
    /// The [`GxSel::fog`] the records were last written from; empty until the first sync.
    fog_applied: Vec<bool>,
}

#[derive(Resource, Default)]
struct GxGpuCache {
    cells: HashMap<(i32, i32), GxCellGpu>,
    wmos: HashMap<Entity, GxCellGpu>,
    props: HashMap<Entity, GxCellGpu>,
    /// Last published `Arc` map pointers; `.retain()` only runs when a map actually changed.
    last_cells_ptr: usize,
    last_wmos_ptr: usize,
    last_props_ptr: usize,
}

#[derive(Resource)]
struct GxPipelines {
    view_layout: BindGroupLayoutDescriptor,
    cell_layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    sampler_clamp: Sampler,
    /// Keyed `(cutout, two_sided)`, re-specialized if the world view's (samples, format) changes.
    pipelines: HashMap<(bool, bool), CachedRenderPipelineId>,
    specialized_for: Option<(u32, TextureFormat)>,
}

fn init_pipelines(mut commands: Commands, render_device: Res<RenderDevice>) {
    let view_layout = BindGroupLayoutDescriptor::new(
        "static_gx_view_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::VERTEX_FRAGMENT,
            (
                uniform_buffer::<ViewUniform>(true),
                storage_buffer_read_only_sized(false, None),
            ),
        ),
    );
    let cell_layout = BindGroupLayoutDescriptor::new(
        "static_gx_cell_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::VERTEX_FRAGMENT,
            (
                // origin (xyz) + pad
                uniform_buffer_sized(false, Some(std::num::NonZero::new(16).unwrap())),
                // the per-item record table
                storage_buffer_read_only_sized(false, None),
                texture_2d_array(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                sampler(SamplerBindingType::Filtering),
            ),
        ),
    );
    // Repeat and clamp samplers, picked by the vertex word's wrap bits since a shared array has no
    // per-layer address mode. Mip filter and anisotropy come from `benilla_assets::tex_filter`,
    // the policy the reference applies to every texture from `[0x835250]`/`[0x835254]`. A
    // mixed-wrap batch takes the repeat sampler and the shader clamps its clamped axis a half
    // texel in; the reference clamps that axis in the sampler.
    let filter = benilla_assets::tex_filter();
    let make = |label: &'static str, mode: AddressMode| {
        render_device.create_sampler(&SamplerDescriptor {
            label: Some(label),
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            mipmap_filter: filter.gpu_mipmap_filter(),
            address_mode_u: mode,
            address_mode_v: mode,
            anisotropy_clamp: filter.anisotropy_clamp(),
            ..Default::default()
        })
    };
    commands.insert_resource(GxPipelines {
        view_layout,
        cell_layout,
        sampler: make("static_gx_repeat", AddressMode::Repeat),
        sampler_clamp: make("static_gx_clamp", AddressMode::ClampToEdge),
        pipelines: HashMap::default(),
        specialized_for: None,
    });
}

/// The world view's pipeline-key inputs.
type GxViewKey = (
    &'static ExtractedView,
    &'static Msaa,
    &'static ViewTarget,
    &'static StaticGxView,
);

/// The bake's interleaved vertex layout, in the attribute-id order Bevy interleaves by: position,
/// normal, uv, colour, then the word and anchor (988_101, 988_102). Keep in sync with `bake_cell`
/// and `static_gx.wgsl`.
fn vertex_layout() -> VertexBufferLayout {
    VertexBufferLayout {
        array_stride: 64,
        step_mode: VertexStepMode::Vertex,
        attributes: vec![
            VertexAttribute {
                format: VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            VertexAttribute {
                format: VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
            VertexAttribute {
                format: VertexFormat::Float32x2,
                offset: 24,
                shader_location: 2,
            },
            VertexAttribute {
                format: VertexFormat::Float32x4,
                offset: 32,
                shader_location: 5,
            },
            VertexAttribute {
                format: VertexFormat::Uint32,
                offset: 48,
                shader_location: 3,
            },
            VertexAttribute {
                format: VertexFormat::Float32x3,
                offset: 52,
                shader_location: 4,
            },
        ],
    }
}

/// Specialize the four pipelines for the world view, and assemble visible regions' GPU state.
fn prepare_static_gx(
    gx: Res<GxWorld>,
    mut cache: ResMut<GxGpuCache>,
    mut pool: ResMut<GxTexturePool>,
    mut pipes: ResMut<GxPipelines>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    asset_server: Res<AssetServer>,
    images: Res<RenderAssets<GpuImage>>,
    views: Query<GxViewKey>,
) {
    let _t = super::gx_perf_guard(3);
    let Some((view, msaa, _, _)) = views.iter().next() else {
        return;
    };
    let format = if view.hdr {
        ViewTarget::TEXTURE_FORMAT_HDR
    } else {
        TextureFormat::bevy_default()
    };
    let key = (msaa.samples(), format);
    if pipes.specialized_for != Some(key) {
        let shader: Handle<Shader> =
            asset_server.load("embedded://benilla_world/shaders/static_gx.wgsl");
        pipes.pipelines.clear();
        for cutout in [false, true] {
            for two_sided in [false, true] {
                let mut defs = vec![];
                if cutout {
                    defs.push(ShaderDefVal::from("GX_CUTOUT"));
                }
                let id = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
                    label: Some(
                        format!("static_gx c{} t{}", u8::from(cutout), u8::from(two_sided)).into(),
                    ),
                    layout: vec![pipes.view_layout.clone(), pipes.cell_layout.clone()],
                    vertex: VertexState {
                        shader: shader.clone(),
                        shader_defs: defs.clone(),
                        entry_point: Some("vertex".into()),
                        buffers: vec![vertex_layout()],
                    },
                    fragment: Some(FragmentState {
                        shader: shader.clone(),
                        shader_defs: defs,
                        entry_point: Some("fragment".into()),
                        targets: vec![Some(ColorTargetState {
                            format,
                            blend: None,
                            write_mask: ColorWrites::ALL,
                        })],
                    }),
                    primitive: PrimitiveState {
                        cull_mode: (!two_sided).then_some(Face::Back),
                        ..Default::default()
                    },
                    depth_stencil: Some(DepthStencilState {
                        format: CORE_3D_DEPTH_FORMAT,
                        depth_write_enabled: true,
                        depth_compare: CompareFunction::GreaterEqual,
                        stencil: StencilState::default(),
                        bias: DepthBiasState::default(),
                    }),
                    multisample: MultisampleState {
                        count: msaa.samples(),
                        ..Default::default()
                    },
                    ..default()
                });
                pipes.pipelines.insert((cutout, two_sided), id);
            }
        }
        pipes.specialized_for = Some(key);
    }

    // Every published map empty is a map change (`StaticGx::clear`): reset the pool and cache.
    if gx.cells.is_empty() && gx.wmos.is_empty() && gx.props.is_empty() {
        if !pool.is_empty() {
            *pool = GxTexturePool::default();
        }
        cache.cells.clear();
        cache.wmos.clear();
        cache.props.clear();
        cache.last_cells_ptr = 0;
        cache.last_wmos_ptr = 0;
        cache.last_props_ptr = 0;
        return;
    }

    // Drop cache entries whose region vanished or re-baked (only when the published Arc moved).
    let cells_ptr = std::sync::Arc::as_ptr(&gx.cells) as usize;
    if cache.last_cells_ptr != cells_ptr {
        cache
            .cells
            .retain(|c, gpu| gx.cells.get(c).is_some_and(|d| d.mesh.id() == gpu.mesh));
        cache.last_cells_ptr = cells_ptr;
    }
    let wmos_ptr = std::sync::Arc::as_ptr(&gx.wmos) as usize;
    if cache.last_wmos_ptr != wmos_ptr {
        cache
            .wmos
            .retain(|e, gpu| gx.wmos.get(e).is_some_and(|d| d.mesh.id() == gpu.mesh));
        cache.last_wmos_ptr = wmos_ptr;
    }
    let props_ptr = std::sync::Arc::as_ptr(&gx.props) as usize;
    if cache.last_props_ptr != props_ptr {
        cache
            .props
            .retain(|e, gpu| gx.props.get(e).is_some_and(|d| d.mesh.id() == gpu.mesh));
        cache.last_props_ptr = props_ptr;
    }

    for vis in &gx.visible {
        match vis {
            GxDoodadVis::Cell(cell) => {
                if cache.cells.contains_key(cell) {
                    continue;
                }
                let Some(draw) = gx.cells.get(cell) else {
                    continue;
                };
                if let Some(gpu) = assemble_region(
                    draw,
                    &mut pool,
                    &pipes,
                    &pipeline_cache,
                    &render_device,
                    &render_queue,
                    &images,
                ) {
                    cache.cells.insert(*cell, gpu);
                }
            }
            GxDoodadVis::Prop(entity, _) => {
                if cache.props.contains_key(entity) {
                    continue;
                }
                let Some(draw) = gx.props.get(entity) else {
                    continue;
                };
                if let Some(gpu) = assemble_region(
                    draw,
                    &mut pool,
                    &pipes,
                    &pipeline_cache,
                    &render_device,
                    &render_queue,
                    &images,
                ) {
                    cache.props.insert(*entity, gpu);
                }
            }
        }
    }
    for (entity, _) in &gx.visible_wmos {
        if cache.wmos.contains_key(entity) {
            continue;
        }
        let Some(draw) = gx.wmos.get(entity) else {
            continue;
        };
        if let Some(gpu) = assemble_region(
            draw,
            &mut pool,
            &pipes,
            &pipeline_cache,
            &render_device,
            &render_queue,
            &images,
        ) {
            cache.wmos.insert(*entity, gpu);
        }
    }
    pool.drain_pending(&render_device, &render_queue);

    // The kill-bit sync: on a new bitmap revision, rewrite the kill column, re-upload and rebuild
    // the runs. A cell that changed out of view syncs on re-entry.
    for vis in &gx.visible {
        let GxDoodadVis::Cell(cell) = vis else {
            continue; // prop regions carry no faders
        };
        let (Some(gpu), Some(draw)) = (cache.cells.get_mut(cell), gx.cells.get(cell)) else {
            continue;
        };
        if gpu.killed_applied == draw.killed_rev {
            continue;
        }
        for (i, rec) in gpu.records.iter_mut().enumerate() {
            // Column w also carries the probe slot and fog bit: rewrite bit 0 alone.
            rec[3] = (rec[3] & !1) | kill_bit(&draw.killed, i);
        }
        render_queue.write_buffer(&gpu.record_table, 0, bytemuck::cast_slice(&gpu.records));
        gpu.runs = build_runs(&gpu.ordered_items, &draw.killed);
        gpu.killed_applied = draw.killed_rev;
    }

    // The interior-fog sync: the client's per-group `[0xca7f00]` picks a WMO group's and its
    // props' fog triple per frame; rewritten only when the verdict moves, runs untouched.
    let sync_fog = |gpu: &mut GxCellGpu, draw: &GxCellDraw, sel: &GxSel| {
        if gpu.fog_applied == sel.fog {
            return;
        }
        for (rec, item) in gpu.records.iter_mut().zip(&draw.draws) {
            let on = item
                .group
                .is_some_and(|g| sel.fog.get(usize::from(g)).copied().unwrap_or(false));
            rec[3] = (rec[3] & !RECORD_FOG_BIT) | (u32::from(on) * RECORD_FOG_BIT);
        }
        render_queue.write_buffer(&gpu.record_table, 0, bytemuck::cast_slice(&gpu.records));
        gpu.fog_applied.clone_from(&sel.fog);
    };
    for (entity, sel) in &gx.visible_wmos {
        if let (Some(gpu), Some(draw)) = (cache.wmos.get_mut(entity), gx.wmos.get(entity)) {
            sync_fog(gpu, draw, sel);
        }
    }
    for vis in &gx.visible {
        let GxDoodadVis::Prop(entity, sel) = vis else {
            continue; // cell items are never on the interior lane
        };
        if let (Some(gpu), Some(draw)) = (cache.props.get_mut(entity), gx.props.get(entity)) {
            sync_fog(gpu, draw, sel);
        }
    }
}

/// Assemble one region's GPU state against the shared pool; `None`, and undrawn this frame, while
/// any member texture is not resident (slots already assigned stay assigned).
fn assemble_region(
    draw: &GxCellDraw,
    pool: &mut GxTexturePool,
    pipes: &GxPipelines,
    pipeline_cache: &PipelineCache,
    render_device: &RenderDevice,
    render_queue: &RenderQueue,
    images: &RenderAssets<GpuImage>,
) -> Option<GxCellGpu> {
    // Each item's pool slot, deduped by texture id; untextured items take the white class.
    let mut white: Option<u16> = None;
    let mut item_class_layer: Vec<(u16, u16)> = Vec::with_capacity(draw.draws.len());
    for item in &draw.draws {
        item_class_layer.push(match item.texture {
            Some(tex) => pool.assign(tex, images.get(tex)?, render_device),
            None => {
                let w = *white.get_or_insert_with(|| pool.white(render_device, render_queue));
                (w, 0)
            }
        });
    }
    // The per-item record table, indexed by the word's low bits: [layer, batch-order nudge, SIDN,
    // flags]. Flags: bit 0 the kill bit, re-synced by revision (hence COPY_DST); bits 1..=13 the
    // probe slot, 13 bits being `MAX_PROP_PROBES` exactly.
    let records: Vec<[u32; 4]> = draw
        .draws
        .iter()
        .enumerate()
        .map(|(i, item)| {
            [
                u32::from(item_class_layer[i].1),
                u32::from(item.order),
                u32::from(item.sidn[0])
                    | (u32::from(item.sidn[1]) << 8)
                    | (u32::from(item.sidn[2]) << 16),
                kill_bit(&draw.killed, i) | (u32::from(item.slot) << 1),
            ]
        })
        .collect();
    let record_table = render_device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("static_gx_records"),
        contents: bytemuck::cast_slice(&records),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
    });
    let cell_uniform = render_device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("static_gx_cell"),
        contents: bytemuck::cast_slice(&[draw.origin.x, draw.origin.y, draw.origin.z, 0.0f32]),
        usage: BufferUsages::UNIFORM,
    });
    // One bind group per distinct pool class the region touches.
    let cell_layout = pipeline_cache.get_bind_group_layout(&pipes.cell_layout);
    let mut bind_groups: Vec<(u16, BindGroup)> = Vec::new();
    let mut item_slot: Vec<u16> = Vec::with_capacity(draw.draws.len());
    for &(class, _) in &item_class_layer {
        let slot = match bind_groups.iter().position(|(c, _)| *c == class) {
            Some(s) => s,
            None => {
                let bg = render_device.create_bind_group(
                    "static_gx_cell",
                    &cell_layout,
                    &BindGroupEntries::sequential((
                        cell_uniform.as_entire_binding(),
                        record_table.as_entire_binding(),
                        pool.view(class),
                        &pipes.sampler,
                        &pipes.sampler_clamp,
                    )),
                );
                bind_groups.push((class, bg));
                bind_groups.len() - 1
            }
        };
        item_slot.push(u16::try_from(slot).expect("gx region under u16 slots"));
    }
    let (sorted_indices, ordered_items) =
        order_items_and_indices(&draw.draws, &item_slot, &draw.indices);
    let index_buffer = render_device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("static_gx_indices"),
        contents: bytemuck::cast_slice(&sorted_indices),
        usage: BufferUsages::INDEX,
    });
    let runs = build_runs(&ordered_items, &draw.killed);
    Some(GxCellGpu {
        mesh: draw.mesh.id(),
        index_buffer,
        bind_groups,
        record_table,
        cell_uniform,
        ordered_items,
        runs,
        records,
        killed_applied: draw.killed_rev,
        // Empty, so the first fog sync always writes.
        fog_applied: Vec::new(),
    })
}

/// Reorder triangle indices by `(pipeline_bucket, bind_group_slot, group)` so all items sharing a
/// texture-array pool class become contiguous ranges; vertices stay untouched because each
/// vertex's word low bits still index `records[orig_idx]`.
fn order_items_and_indices(
    draws: &[GxItemDraw],
    item_slot: &[u16],
    indices: &[u32],
) -> (Vec<u32>, Vec<GxOrderedItem>) {
    let mut order: Vec<usize> = (0..draws.len()).collect();
    order.sort_by_key(|&i| {
        let item = &draws[i];
        (
            (u8::from(item.cutout) << 1) | u8::from(item.two_sided),
            item_slot[i],
            item.group,
        )
    });
    let mut sorted_indices: Vec<u32> = Vec::with_capacity(indices.len());
    let mut ordered_items: Vec<GxOrderedItem> = Vec::with_capacity(draws.len());
    for i in order {
        let item = &draws[i];
        let src = &indices[item.index_range.start as usize..item.index_range.end as usize];
        let start = sorted_indices.len() as u32;
        sorted_indices.extend_from_slice(src);
        let end = sorted_indices.len() as u32;
        ordered_items.push(GxOrderedItem {
            orig_idx: i,
            slot: item_slot[i],
            cutout: item.cutout,
            two_sided: item.two_sided,
            group: item.group,
            index_range: start..end,
        });
    }
    (sorted_indices, ordered_items)
}

/// Coalesce adjacent live items sharing (slot, bucket, group) into draw runs; a killed item is
/// skipped, so a fully gone cell submits nothing.
fn build_runs(ordered: &[GxOrderedItem], killed: &[u64]) -> Vec<GxRun> {
    let mut runs: Vec<GxRun> = Vec::new();
    for item in ordered {
        if kill_bit(killed, item.orig_idx) != 0 {
            continue;
        }
        let slot = usize::from(item.slot);
        match runs.last_mut() {
            Some(r)
                if r.slot == slot
                    && r.cutout == item.cutout
                    && r.two_sided == item.two_sided
                    && r.group == item.group
                    && r.index_range.end == item.index_range.start =>
            {
                r.index_range.end = item.index_range.end;
            }
            _ => runs.push(GxRun {
                slot,
                cutout: item.cutout,
                two_sided: item.two_sided,
                index_range: item.index_range.clone(),
                group: item.group,
            }),
        }
    }
    runs
}

/// Record-table column 3: item `i`'s exile kill bit from the published bitmap.
fn kill_bit(killed: &[u64], i: usize) -> u32 {
    u32::from(
        killed
            .get(i / 64)
            .is_some_and(|w| w & (1u64 << (i % 64)) != 0),
    )
}

/// Group 0: bevy's view uniform and the `wow_shared_light` storage every material binds.
#[derive(Resource)]
struct GxViewBind {
    bind_group: BindGroup,
    view_buf: BufferId,
    light_buf: BufferId,
}

fn prepare_view_bind(
    mut commands: Commands,
    existing: Option<Res<GxViewBind>>,
    pipes: Res<GxPipelines>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    view_uniforms: Res<ViewUniforms>,
    light: Option<Res<crate::lighting::SharedLightBuffer>>,
) {
    let (Some(view_buf), Some(view_binding), Some(light)) = (
        view_uniforms.uniforms.buffer(),
        view_uniforms.uniforms.binding(),
        light,
    ) else {
        return;
    };
    let view_id = view_buf.id();
    let light_id = light.0.id();
    if existing
        .as_ref()
        .is_some_and(|b| b.view_buf == view_id && b.light_buf == light_id)
    {
        return;
    }
    let layout = pipeline_cache.get_bind_group_layout(&pipes.view_layout);
    commands.insert_resource(GxViewBind {
        bind_group: render_device.create_bind_group(
            "static_gx_view",
            &layout,
            &BindGroupEntries::sequential((view_binding, light.0.as_entire_binding())),
        ),
        view_buf: view_id,
        light_buf: light_id,
    });
}

/// Draw all visible `StaticGx` regions into an already-open opaque render pass, coalescing
/// consecutive admitted runs that share `(pipeline, bind_group_slot)` and contiguous index ranges.
fn draw_static_gx<'w>(
    pass: &mut TrackedRenderPass<'w>,
    view_offset: &ViewUniformOffset,
    world: &'w World,
) {
    let _t = super::gx_perf_guard(4);
    let gx = world.resource::<GxWorld>();
    if gx.visible.is_empty() && gx.visible_wmos.is_empty() {
        return;
    }
    let cache = world.resource::<GxGpuCache>();
    let pipes = world.resource::<GxPipelines>();
    let pipeline_cache = world.resource::<PipelineCache>();
    let Some(view_bind) = world.get_resource::<GxViewBind>() else {
        return;
    };
    // All four pipelines or none: a region drawing only its opaque half would flash its
    // cutout content off for a frame. Indexed by `(cutout << 1) | two_sided` on the stack.
    let mut ready: [Option<&RenderPipeline>; 4] = [None; 4];
    for (&k, &id) in &pipes.pipelines {
        let idx = (usize::from(k.0) << 1) | usize::from(k.1);
        match pipeline_cache.get_render_pipeline(id) {
            Some(p) => ready[idx] = Some(p),
            None => return,
        }
    }
    let ready: [&RenderPipeline; 4] = [
        ready[0].unwrap(),
        ready[1].unwrap(),
        ready[2].unwrap(),
        ready[3].unwrap(),
    ];
    let allocator = world.resource::<MeshAllocator>();
    let mut view_bound = false;
    let mut cur_pipe: Option<usize> = None;

    let mut draw_region = |gpu: &'w GxCellGpu, draw: &'w GxCellDraw, sel: Option<&'w GxSel>| {
        if gpu.runs.is_empty() {
            return;
        }
        let Some(vslice) = allocator.mesh_vertex_slice(&draw.mesh.id()) else {
            return;
        };
        if !view_bound {
            pass.set_bind_group(0, &view_bind.bind_group, &[view_offset.offset]);
            view_bound = true;
        }
        let vbase = i32::try_from(vslice.range.start).unwrap_or(0);
        pass.set_vertex_buffer(0, vslice.buffer.slice(..));
        pass.set_index_buffer(gpu.index_buffer.slice(..), IndexFormat::Uint32);
        let mut cur_slot: Option<usize> = None;
        let mut pending: Option<(usize, usize, Range<u32>)> = None;
        for run in &gpu.runs {
            if let (Some(sel), Some(group)) = (sel, run.group) {
                if !sel.drawn.get(usize::from(group)).copied().unwrap_or(false) {
                    continue;
                }
            }
            let pipe_idx = (usize::from(run.cutout) << 1) | usize::from(run.two_sided);
            match &mut pending {
                Some((p_pipe, p_slot, p_range))
                    if *p_pipe == pipe_idx
                        && *p_slot == run.slot
                        && p_range.end == run.index_range.start =>
                {
                    p_range.end = run.index_range.end;
                }
                _ => {
                    if let Some((p_pipe, p_slot, p_range)) = pending.take() {
                        if cur_pipe != Some(p_pipe) {
                            pass.set_render_pipeline(ready[p_pipe]);
                            cur_pipe = Some(p_pipe);
                        }
                        if cur_slot != Some(p_slot) {
                            pass.set_bind_group(1, &gpu.bind_groups[p_slot].1, &[]);
                            cur_slot = Some(p_slot);
                        }
                        pass.draw_indexed(p_range, vbase, 0..1);
                    }
                    pending = Some((pipe_idx, run.slot, run.index_range.clone()));
                }
            }
        }
        if let Some((p_pipe, p_slot, p_range)) = pending {
            if cur_pipe != Some(p_pipe) {
                pass.set_render_pipeline(ready[p_pipe]);
                cur_pipe = Some(p_pipe);
            }
            if cur_slot != Some(p_slot) {
                pass.set_bind_group(1, &gpu.bind_groups[p_slot].1, &[]);
            }
            pass.draw_indexed(p_range, vbase, 0..1);
        }
    };

    // WMO regions first, then the doodad phase near-first, the 1.12 client's WMO-then-doodad
    // drain order. Cells draw whole; a region draws only its admitted runs.
    for (entity, sel) in &gx.visible_wmos {
        if let (Some(gpu), Some(draw)) = (cache.wmos.get(entity), gx.wmos.get(entity)) {
            draw_region(gpu, draw, Some(sel));
        }
    }
    for vis in &gx.visible {
        match vis {
            GxDoodadVis::Cell(cell) => {
                if let (Some(gpu), Some(draw)) = (cache.cells.get(cell), gx.cells.get(cell)) {
                    draw_region(gpu, draw, None);
                }
            }
            GxDoodadVis::Prop(entity, sel) => {
                if let (Some(gpu), Some(draw)) = (cache.props.get(entity), gx.props.get(entity)) {
                    draw_region(gpu, draw, Some(sel));
                }
            }
        }
    }
}

/// Replaces Bevy's `MainOpaquePass3dNode` under `Node3d::MainOpaquePass`: draws `StaticGx` first
/// (as early-Z occluders for terrain) then `Opaque3d` and `AlphaMask3d` inside a single render
/// pass on a parallel command-buffer generation task, eliminating the extra full-res `static_gx`
/// render pass while encoding in parallel with `MainTransparentPass3dNode`.
#[derive(Default)]
struct WorldMainOpaquePass3dNode;

impl ViewNode for WorldMainOpaquePass3dNode {
    type ViewQuery = (
        &'static ExtractedCamera,
        &'static ExtractedView,
        &'static ViewTarget,
        &'static ViewDepthTexture,
        &'static ViewUniformOffset,
        Option<&'static MainPassResolutionOverride>,
        Option<&'static StaticGxView>,
    );

    fn run<'w>(
        &self,
        graph: &mut RenderGraphContext,
        render_context: &mut RenderContext<'w>,
        (
            camera,
            extracted_view,
            target,
            depth,
            view_uniform_offset,
            resolution_override,
            static_gx_view,
        ): QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        let (Some(opaque_phases), Some(alpha_mask_phases)) = (
            world.get_resource::<ViewBinnedRenderPhases<Opaque3d>>(),
            world.get_resource::<ViewBinnedRenderPhases<AlphaMask3d>>(),
        ) else {
            return Ok(());
        };
        let (Some(opaque_phase), Some(alpha_mask_phase)) = (
            opaque_phases.get(&extracted_view.retained_view_entity),
            alpha_mask_phases.get(&extracted_view.retained_view_entity),
        ) else {
            return Ok(());
        };

        let diagnostics = render_context.diagnostic_recorder();
        let color_attachments = [Some(target.get_color_attachment())];
        let depth_stencil_attachment = Some(depth.get_attachment(StoreOp::Store));
        let view_entity = graph.view_entity();
        let draw_gx = static_gx_view.is_some();

        render_context.add_command_buffer_generation_task(move |render_device| {
            let mut command_encoder =
                render_device.create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("main_opaque_pass_3d_command_encoder"),
                });

            let render_pass = command_encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("main_opaque_pass_3d"),
                color_attachments: &color_attachments,
                depth_stencil_attachment,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut render_pass = TrackedRenderPass::new(&render_device, render_pass);
            let pass_span = diagnostics.pass_span(&mut render_pass, "main_opaque_pass_3d");

            if let Some(viewport) =
                Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution_override)
            {
                render_pass.set_camera_viewport(&viewport);
            }

            if draw_gx {
                draw_static_gx(&mut render_pass, view_uniform_offset, world);
            }

            if !opaque_phase.is_empty() {
                if let Err(err) = opaque_phase.render(&mut render_pass, world, view_entity) {
                    error!("Error encountered while rendering the opaque phase {err:?}");
                }
            }

            if !alpha_mask_phase.is_empty() {
                if let Err(err) = alpha_mask_phase.render(&mut render_pass, world, view_entity) {
                    error!("Error encountered while rendering the alpha mask phase {err:?}");
                }
            }

            pass_span.end(&mut render_pass);
            drop(render_pass);
            command_encoder.finish()
        });
        Ok(())
    }
}

/// Swap the [`Node`] implementation inside an existing render-graph [`NodeState`] without
/// discarding its incoming/outgoing edges (`RenderGraph::add_node` overwrites `NodeState` with
/// empty edges, which would detach `Node3d::MainOpaquePass` from `StartMainPass` and let it run
/// before `EarlyGpuPreprocess`).
fn replace_sub_graph_node<N: Node>(
    graph: &mut RenderGraph,
    sub_graph: impl RenderSubGraph,
    label: impl RenderLabel,
    node: N,
) {
    let label = label.intern();
    if let Some(sub) = graph.get_sub_graph_mut(sub_graph) {
        if let Ok(state) = sub.get_node_state_mut(label) {
            state.node = Box::new(node);
            state.type_name = std::any::type_name::<N>();
        } else {
            sub.add_node(label, node);
        }
    }
}

/// Wire the render half (called by the plugin only when armed).
pub(super) fn build(app: &mut App) {
    // The shader registers in `crate::shaders`: `embedded_asset!` prefixes by the calling file.
    // `publish_gx_world` mirrors `StaticGx`'s published half into this resource for extraction.
    app.add_plugins((
        ExtractResourcePlugin::<GxWorld>::default(),
        ExtractComponentPlugin::<StaticGxView>::default(),
    ));
    app.init_resource::<GxWorld>();
    app.add_systems(Update, mark_world_camera);
    let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) else {
        return;
    };
    render_app
        .init_resource::<GxGpuCache>()
        .init_resource::<GxTexturePool>()
        .add_systems(bevy::render::RenderStartup, init_pipelines)
        .add_systems(
            Render,
            (
                prepare_static_gx.in_set(RenderSystems::PrepareResources),
                prepare_view_bind.in_set(RenderSystems::PrepareBindGroups),
            ),
        );
    // Replace Bevy's opaque 3D node in place so every incoming and outgoing edge
    // (`StartMainPass -> MainOpaquePass -> MainTransmissivePass`, `EarlyGpuPreprocess`, etc.)
    // survives while folding `StaticGx` directly into `main_opaque_pass_3d`.
    let node = ViewNodeRunner::<WorldMainOpaquePass3dNode>::from_world(render_app.world_mut());
    let mut graph = render_app.world_mut().resource_mut::<RenderGraph>();
    replace_sub_graph_node(&mut graph, Core3d, Node3d::MainOpaquePass, node);
}

/// Copy the collector's published half into the extractable resource.
pub(super) fn publish_gx_world(gx: Res<super::StaticGx>, mut out: ResMut<GxWorld>) {
    let _t = super::gx_perf_guard(2);
    // Write only what changed: a write through `ResMut` marks the resource changed, which triggers
    // extraction. Maps are `Arc`-wrapped, so identity is an O(1) pointer check and map extraction
    // is a refcount bump even when `visible`/`visible_wmos` change.
    let w = &gx.world;
    if !std::sync::Arc::ptr_eq(&out.cells, &w.cells) {
        out.cells = std::sync::Arc::clone(&w.cells);
    }
    if out.visible != w.visible {
        out.visible.clone_from(&w.visible);
    }
    if !std::sync::Arc::ptr_eq(&out.wmos, &w.wmos) {
        out.wmos = std::sync::Arc::clone(&w.wmos);
    }
    if !std::sync::Arc::ptr_eq(&out.props, &w.props) {
        out.props = std::sync::Arc::clone(&w.props);
    }
    if out.visible_wmos != w.visible_wmos {
        out.visible_wmos.clone_from(&w.visible_wmos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(index_range: Range<u32>, cutout: bool) -> GxItemDraw {
        GxItemDraw {
            index_range,
            texture: None,
            cutout,
            two_sided: false,
            vertex_range: 0..0,
            group: None,
            order: 0,
            sidn: [0; 3],
            slot: 0,
        }
    }

    #[test]
    fn runs_fuse_live_items_and_split_at_kills() {
        let draws = vec![
            item(0..3, false),
            item(3..6, false),
            item(6..9, false),
            item(9..12, true), // bucket change
            item(12..15, true),
        ];
        let indices: Vec<u32> = (0..15).collect();
        let slots = vec![0, 0, 0, 0, 1]; // the last item binds another pool class
        let (_, ordered) = order_items_and_indices(&draws, &slots, &indices);
        let runs = build_runs(&ordered, &[]);
        assert_eq!(runs.len(), 3, "opaque span fused; cutout split by slot");
        assert_eq!(runs[0].index_range, 0..9);
        assert_eq!(runs[1].index_range, 9..12);
        assert!(runs[1].cutout);
        assert_eq!(runs[2].slot, 1);
        // Kill the middle opaque item: the fused run splits around it.
        let runs = build_runs(&ordered, &[0b010u64]);
        assert_eq!(runs.len(), 4);
        assert_eq!(runs[0].index_range, 0..3);
        assert_eq!(runs[1].index_range, 6..9);
        // Kill everything: nothing is submitted.
        assert!(build_runs(&ordered, &[0b11111u64]).is_empty());
    }

    #[test]
    fn interleaved_pool_slots_reorder_into_contiguous_runs_preserving_orig_kills() {
        // Items alternate slots 0, 1, 0, 1 in bake order (as random AssetId<Image> sorting yields).
        let draws = vec![
            item(0..3, false),
            item(3..6, false),
            item(6..9, false),
            item(9..12, false),
        ];
        let indices: Vec<u32> = (0..12).collect();
        let slots = vec![0, 1, 0, 1];
        let (sorted_indices, ordered) = order_items_and_indices(&draws, &slots, &indices);
        assert_eq!(sorted_indices, vec![0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11]);
        let runs = build_runs(&ordered, &[]);
        assert_eq!(runs.len(), 2, "4 interleaved items collapse into 2 slot runs");
        assert_eq!(runs[0].slot, 0);
        assert_eq!(runs[0].index_range, 0..6);
        assert_eq!(runs[1].slot, 1);
        assert_eq!(runs[1].index_range, 6..12);
        // Killing original item 2 (slot 0, second half) removes indices 3..6 while keeping 0..3.
        let runs = build_runs(&ordered, &[1u64 << 2]);
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].index_range, 0..3);
        assert_eq!(runs[1].index_range, 6..12);
    }

    #[test]
    fn replacing_main_opaque_pass_preserves_graph_edges() {
        use bevy::render::render_graph::EmptyNode;
        let mut graph = RenderGraph::default();
        let mut core_3d = RenderGraph::default();
        core_3d.add_node(Node3d::StartMainPass, EmptyNode);
        core_3d.add_node(Node3d::MainOpaquePass, EmptyNode);
        core_3d.add_node(Node3d::MainTransmissivePass, EmptyNode);
        core_3d.add_node_edges((
            Node3d::StartMainPass,
            Node3d::MainOpaquePass,
            Node3d::MainTransmissivePass,
        ));
        graph.add_sub_graph(Core3d, core_3d);

        let mut world = World::new();
        let replacement = ViewNodeRunner::<WorldMainOpaquePass3dNode>::from_world(&mut world);
        replace_sub_graph_node(&mut graph, Core3d, Node3d::MainOpaquePass, replacement);

        let sub = graph.get_sub_graph(Core3d).unwrap();
        let state = sub.get_node_state(Node3d::MainOpaquePass).unwrap();
        assert_eq!(
            state.edges.input_edges().len(),
            1,
            "incoming edge from StartMainPass must survive node replacement"
        );
        assert_eq!(
            state.edges.output_edges().len(),
            1,
            "outgoing edge to MainTransmissivePass must survive node replacement"
        );
    }
}
