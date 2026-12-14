//! Direct GPU vertex-stream render lane for player-UI quad batches (`ui_pass`).
//!
//! Renders all player-UI runs inside `Transparent2d` from two persistent `RawBufferVec` vertex
//! streams (`base` and `overlay`) and a shared static quad index buffer, bypassing `Assets<Mesh>`,
//! `Mesh2d`, `MeshAllocator`, and `Material2d` entirely. Updating a UI quad therefore never emits
//! `AssetEvent<Mesh>::Modified` and never wakes Bevy's 3D `mark_3d_meshes_as_changed` or
//! `check_entities_needing_specialization` sweeps.

use bevy::core_pipeline::core_2d::{Transparent2d, CORE_2D_DEPTH_FORMAT};
use bevy::ecs::system::lifetimeless::{Read, SRes};
use bevy::ecs::system::SystemParamItem;
use bevy::mesh::VertexBufferLayout;
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_phase::{
    AddRenderCommand, DrawFunctions, PhaseItem, RenderCommand, RenderCommandResult,
    TrackedRenderPass, ViewSortedRenderPhases,
};
use bevy::render::render_resource::binding_types::{sampler, texture_2d, uniform_buffer};
use bevy::render::render_resource::*;
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::sync_world::MainEntity;
use bevy::render::texture::GpuImage;
use bevy::render::view::{
    ExtractedView, Msaa, ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms,
};
use bevy::render::{ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems};
use bytemuck::{Pod, Zeroable};

/// Marks `PlayerUiCamera` as the target of [`UiQuadStream`].
#[derive(Component, Clone, Copy, Default, ExtractComponent)]
pub(crate) struct UiStreamView;

/// One vertex of a player-UI quad in world XY space (52 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct UiStreamVertex {
    pub(crate) pos: [f32; 2],
    pub(crate) uv: [f32; 2],
    pub(crate) color: [f32; 4],
    pub(crate) uv_clamp: [f32; 4],
    pub(crate) quad_flags: u32,
}

/// One painter's-order UI draw run published by [`crate::ui_pass`].
#[derive(Clone)]
pub(crate) struct UiStreamRun {
    pub(crate) is_overlay: bool,
    pub(crate) z: f32,
    pub(crate) first_quad: u32,
    pub(crate) quad_count: u32,
    /// Strong handle keeping the `GpuImage` alive while drawn.
    pub(crate) texture: Handle<Image>,
    /// Optional screen-mask texture (`MinimapMask.blp`).
    pub(crate) mask: Option<Handle<Image>>,
    /// Screen-anchored mask span in physical px (`z <= x` disables).
    pub(crate) mask_rect: [f32; 4],
    pub(crate) mask_rgb: u32,
    pub(crate) modulate: bool,
    pub(crate) offset: [f32; 2],
    /// Complemented RGBA8 tint tag (`crate::ui_pass::tint_tag`).
    pub(crate) tint_tag: u32,
}

/// Main-world published player-UI stream, extracted incrementally to the render world.
#[derive(Resource, Default)]
pub(crate) struct UiQuadStream {
    pub(crate) base_verts: Vec<UiStreamVertex>,
    pub(crate) base_rev: u64,
    /// When `Some(lo..hi)`, only `base_verts[lo..hi]` changed since the previous `base_rev`
    /// (and `base_verts.len()` did not change), enabling a sub-range `queue.write_buffer`.
    pub(crate) base_dirty: Option<std::ops::Range<usize>>,
    pub(crate) overlay_verts: Vec<UiStreamVertex>,
    pub(crate) overlay_rev: u64,
    /// Runs in exact painter's order (sorted by `z`), mixing base and overlay runs.
    pub(crate) runs: Vec<UiStreamRun>,
    pub(crate) runs_rev: u64,
    /// Shared 1×1 white fallback image for unmasked runs' `mask_texture` binding.
    pub(crate) white: Option<Handle<Image>>,
    /// Image IDs removed or modified in the main world; render world evicts cached bind groups.
    pub(crate) invalidate_images: Vec<AssetId<Image>>,
}

impl UiQuadStream {
    pub(crate) fn run_count(&self) -> usize {
        self.runs.len()
    }
}

/// Per-run dynamic uniform (`@group(2) @binding(0)`), matching `UiRunUniform` in `ui_stream.wgsl`.
#[derive(Clone, Copy, ShaderType)]
struct UiRunUniform {
    offset_z_tint: Vec4,
    mask_rect: Vec4,
    flags: UVec4,
}

#[derive(Resource, Default)]
struct ExtractedUiStream {
    base_verts: Vec<UiStreamVertex>,
    base_rev: u64,
    base_dirty: Option<std::ops::Range<usize>>,
    base_len_changed: bool,
    overlay_verts: Vec<UiStreamVertex>,
    overlay_rev: u64,
    runs: Vec<UiStreamRun>,
    runs_rev: u64,
    white_id: Option<AssetId<Image>>,
    invalidate_images: Vec<AssetId<Image>>,
}

struct PreparedUiDraw {
    is_overlay: bool,
    modulate: bool,
    first_index: u32,
    end_index: u32,
    tex_key: (AssetId<Image>, AssetId<Image>),
    params_offset: u32,
    bind_group: Option<BindGroup>,
}

#[derive(Resource)]
struct UiStreamGpu {
    base_buf: Option<Buffer>,
    base_cap: usize,
    base_rev: u64,
    overlay_buf: Option<Buffer>,
    overlay_cap: usize,
    overlay_rev: u64,
    index_buf: Option<Buffer>,
    index_quad_cap: usize,
    params_buf: DynamicUniformBuffer<UiRunUniform>,
    runs_rev: u64,
    view_bind: Option<(BufferId, BindGroup)>,
    params_bind: Option<(BufferId, BindGroup)>,
    tex_binds: HashMap<(AssetId<Image>, AssetId<Image>), BindGroup>,
    draws: Vec<PreparedUiDraw>,
    /// Pipeline IDs for `(standard, modulate)` specialized for the active `PlayerUiCamera`.
    pipelines: Option<(CachedRenderPipelineId, CachedRenderPipelineId)>,
}

impl Default for UiStreamGpu {
    fn default() -> Self {
        Self {
            base_buf: None,
            base_cap: 0,
            base_rev: 0,
            overlay_buf: None,
            overlay_cap: 0,
            overlay_rev: 0,
            index_buf: None,
            index_quad_cap: 0,
            params_buf: DynamicUniformBuffer::default(),
            runs_rev: 0,
            view_bind: None,
            params_bind: None,
            tex_binds: HashMap::default(),
            draws: Vec::new(),
            pipelines: None,
        }
    }
}

#[derive(Resource)]
struct UiStreamPipeline {
    view_layout: BindGroupLayoutDescriptor,
    tex_layout: BindGroupLayoutDescriptor,
    params_layout: BindGroupLayoutDescriptor,
    shader: Handle<Shader>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct UiStreamPipelineKey {
    format: TextureFormat,
    samples: u32,
    modulate: bool,
}

impl SpecializedRenderPipeline for UiStreamPipeline {
    type Key = UiStreamPipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        let blend = if key.modulate {
            BlendState {
                color: BlendComponent {
                    src_factor: BlendFactor::Dst,
                    dst_factor: BlendFactor::Zero,
                    operation: BlendOperation::Add,
                },
                alpha: BlendComponent {
                    src_factor: BlendFactor::Zero,
                    dst_factor: BlendFactor::One,
                    operation: BlendOperation::Add,
                },
            }
        } else {
            BlendState::PREMULTIPLIED_ALPHA_BLENDING
        };
        RenderPipelineDescriptor {
            label: Some(if key.modulate {
                "ui_stream_mod".into()
            } else {
                "ui_stream".into()
            }),
            layout: vec![
                self.view_layout.clone(),
                self.tex_layout.clone(),
                self.params_layout.clone(),
            ],
            vertex: VertexState {
                shader: self.shader.clone(),
                shader_defs: Vec::new(),
                entry_point: Some("vertex".into()),
                buffers: vec![VertexBufferLayout {
                    array_stride: std::mem::size_of::<UiStreamVertex>() as u64,
                    step_mode: VertexStepMode::Vertex,
                    attributes: vec![
                        VertexAttribute {
                            format: VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        VertexAttribute {
                            format: VertexFormat::Float32x2,
                            offset: 8,
                            shader_location: 1,
                        },
                        VertexAttribute {
                            format: VertexFormat::Float32x4,
                            offset: 16,
                            shader_location: 2,
                        },
                        VertexAttribute {
                            format: VertexFormat::Float32x4,
                            offset: 32,
                            shader_location: 3,
                        },
                        VertexAttribute {
                            format: VertexFormat::Uint32,
                            offset: 48,
                            shader_location: 4,
                        },
                    ],
                }],
            },
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                shader_defs: Vec::new(),
                entry_point: Some("fragment".into()),
                targets: vec![Some(ColorTargetState {
                    format: key.format,
                    blend: Some(blend),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: CORE_2D_DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: CompareFunction::GreaterEqual,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState {
                count: key.samples,
                ..Default::default()
            },
            ..default()
        }
    }
}

fn init_ui_stream_pipeline(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
) {
    let view_layout = BindGroupLayoutDescriptor::new(
        "ui_stream_view_layout",
        &BindGroupLayoutEntries::single(
            ShaderStages::VERTEX,
            uniform_buffer::<ViewUniform>(true),
        ),
    );
    let tex_layout = BindGroupLayoutDescriptor::new(
        "ui_stream_tex_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
            ),
        ),
    );
    let params_layout = BindGroupLayoutDescriptor::new(
        "ui_stream_params_layout",
        &BindGroupLayoutEntries::single(
            ShaderStages::VERTEX_FRAGMENT,
            uniform_buffer::<UiRunUniform>(true),
        ),
    );
    commands.insert_resource(UiStreamPipeline {
        view_layout,
        tex_layout,
        params_layout,
        shader: asset_server.load("embedded://benilla_app/shaders/ui_stream.wgsl"),
    });
}

fn extract_ui_stream(
    mut main_world: ResMut<MainWorld>,
    mut out: ResMut<ExtractedUiStream>,
) {
    let Some(mut src) = main_world.get_resource_mut::<UiQuadStream>() else {
        return;
    };
    out.white_id = src.white.as_ref().map(Handle::id);
    if !src.invalidate_images.is_empty() {
        out.invalidate_images.append(&mut src.invalidate_images);
    }
    if out.base_rev != src.base_rev {
        let dirty = src.base_dirty.take();
        match dirty {
            Some(range)
                if range.end <= src.base_verts.len()
                    && out.base_verts.len() == src.base_verts.len() =>
            {
                out.base_verts[range.clone()].copy_from_slice(&src.base_verts[range.clone()]);
                out.base_dirty = Some(match out.base_dirty.take() {
                    Some(prev) => prev.start.min(range.start)..prev.end.max(range.end),
                    None => range,
                });
                out.base_len_changed = false;
            }
            _ => {
                out.base_len_changed = out.base_verts.len() != src.base_verts.len();
                out.base_verts.clone_from(&src.base_verts);
                out.base_dirty = None;
            }
        }
        out.base_rev = src.base_rev;
    }
    if out.overlay_rev != src.overlay_rev {
        out.overlay_verts.clone_from(&src.overlay_verts);
        out.overlay_rev = src.overlay_rev;
    }
    if out.runs_rev != src.runs_rev {
        out.runs.clone_from(&src.runs);
        out.runs_rev = src.runs_rev;
    }
}

fn upload_vertex_buffer(
    buf: &mut Option<Buffer>,
    cap: &mut usize,
    verts: &[UiStreamVertex],
    dirty: Option<std::ops::Range<usize>>,
    label: &'static str,
    device: &RenderDevice,
    queue: &RenderQueue,
) {
    if verts.is_empty() {
        return;
    }
    let stride = std::mem::size_of::<UiStreamVertex>();
    if buf.is_none() || *cap < verts.len() {
        let new_cap = verts.len().next_power_of_two().max(256);
        let b = device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size: (new_cap * stride) as u64,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&b, 0, bytemuck::cast_slice(verts));
        *buf = Some(b);
        *cap = new_cap;
        return;
    }
    let b = buf.as_ref().unwrap();
    match dirty {
        Some(range) if range.start < range.end && range.end <= verts.len() => {
            queue.write_buffer(
                b,
                (range.start * stride) as u64,
                bytemuck::cast_slice(&verts[range]),
            );
        }
        _ => {
            queue.write_buffer(b, 0, bytemuck::cast_slice(verts));
        }
    }
}

fn prepare_ui_stream(
    mut extracted: ResMut<ExtractedUiStream>,
    mut gpu: ResMut<UiStreamGpu>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    if !extracted.invalidate_images.is_empty() {
        let dead = &extracted.invalidate_images;
        gpu.tex_binds
            .retain(|&(t, m), _| !dead.contains(&t) && !dead.contains(&m));
        extracted.invalidate_images.clear();
    }
    if gpu.tex_binds.len() > 4096 {
        gpu.tex_binds.clear();
    }

    let gpu = &mut *gpu;
    if gpu.base_rev != extracted.base_rev {
        let dirty = if extracted.base_len_changed {
            None
        } else {
            extracted.base_dirty.take()
        };
        upload_vertex_buffer(
            &mut gpu.base_buf,
            &mut gpu.base_cap,
            &extracted.base_verts,
            dirty,
            "ui_stream_base_verts",
            &render_device,
            &render_queue,
        );
        gpu.base_rev = extracted.base_rev;
    }
    if gpu.overlay_rev != extracted.overlay_rev {
        upload_vertex_buffer(
            &mut gpu.overlay_buf,
            &mut gpu.overlay_cap,
            &extracted.overlay_verts,
            None,
            "ui_stream_overlay_verts",
            &render_device,
            &render_queue,
        );
        gpu.overlay_rev = extracted.overlay_rev;
    }

    let max_quads = (extracted.base_verts.len() / 4).max(extracted.overlay_verts.len() / 4);
    if max_quads > gpu.index_quad_cap {
        let new_cap = max_quads.next_power_of_two().max(256);
        let mut indices = Vec::with_capacity(new_cap * 6);
        for qi in 0..new_cap as u32 {
            let b = qi * 4;
            indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        gpu.index_buf = Some(render_device.create_buffer_with_data(
            &BufferInitDescriptor {
                label: Some("ui_stream_indices"),
                contents: bytemuck::cast_slice(&indices),
                usage: BufferUsages::INDEX,
            },
        ));
        gpu.index_quad_cap = new_cap;
    }

    if gpu.runs_rev != extracted.runs_rev {
        gpu.runs_rev = extracted.runs_rev;
        gpu.params_buf.clear();
        gpu.draws.clear();
        let Some(white_id) = extracted.white_id else {
            return;
        };
        for run in &extracted.runs {
            if run.quad_count == 0 {
                continue;
            }
            let params_offset = gpu.params_buf.push(&UiRunUniform {
                offset_z_tint: Vec4::new(run.offset[0], run.offset[1], run.z, 0.0),
                mask_rect: Vec4::from_array(run.mask_rect),
                flags: UVec4::new(run.mask_rgb, run.tint_tag, 0, 0),
            });
            let tex_id = run.texture.id();
            let mask_id = run.mask.as_ref().map_or(white_id, Handle::id);
            gpu.draws.push(PreparedUiDraw {
                is_overlay: run.is_overlay,
                modulate: run.modulate,
                first_index: run.first_quad * 6,
                end_index: (run.first_quad + run.quad_count) * 6,
                tex_key: (tex_id, mask_id),
                params_offset,
                bind_group: None,
            });
        }
        if !gpu.draws.is_empty() {
            gpu.params_buf.write_buffer(&render_device, &render_queue);
        }
    }
}

fn prepare_ui_stream_bind_groups(
    mut gpu: ResMut<UiStreamGpu>,
    pipeline: Res<UiStreamPipeline>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    view_uniforms: Res<ViewUniforms>,
    gpu_images: Res<RenderAssets<GpuImage>>,
) {
    if gpu.draws.is_empty() {
        return;
    }
    if let (Some(buf), Some(binding)) = (
        view_uniforms.uniforms.buffer(),
        view_uniforms.uniforms.binding(),
    ) {
        let id = buf.id();
        if gpu.view_bind.as_ref().is_none_or(|(k, _)| *k != id) {
            let layout = pipeline_cache.get_bind_group_layout(&pipeline.view_layout);
            let bg = render_device.create_bind_group(
                "ui_stream_view",
                &layout,
                &BindGroupEntries::single(binding),
            );
            gpu.view_bind = Some((id, bg));
        }
    }
    if let (Some(buf), Some(binding)) = (gpu.params_buf.buffer(), gpu.params_buf.binding()) {
        let id = buf.id();
        if gpu.params_bind.as_ref().is_none_or(|(k, _)| *k != id) {
            let layout = pipeline_cache.get_bind_group_layout(&pipeline.params_layout);
            let bg = render_device.create_bind_group(
                "ui_stream_params",
                &layout,
                &BindGroupEntries::single(binding),
            );
            gpu.params_bind = Some((id, bg));
        }
    }
    let tex_layout = pipeline_cache.get_bind_group_layout(&pipeline.tex_layout);
    let UiStreamGpu {
        tex_binds, draws, ..
    } = &mut *gpu;
    for draw in draws.iter_mut() {
        if let Some(bg) = tex_binds.get(&draw.tex_key) {
            draw.bind_group = Some(bg.clone());
            continue;
        }
        let (Some(tex), Some(mask)) = (
            gpu_images.get(draw.tex_key.0),
            gpu_images.get(draw.tex_key.1),
        ) else {
            draw.bind_group = None;
            continue;
        };
        let bg = render_device.create_bind_group(
            "ui_stream_tex",
            &tex_layout,
            &BindGroupEntries::sequential((
                &tex.texture_view,
                &tex.sampler,
                &mask.texture_view,
                &mask.sampler,
            )),
        );
        tex_binds.insert(draw.tex_key, bg.clone());
        draw.bind_group = Some(bg);
    }
}

fn queue_ui_stream(
    extracted: Res<ExtractedUiStream>,
    mut gpu: ResMut<UiStreamGpu>,
    pipeline: Res<UiStreamPipeline>,
    mut pipelines: ResMut<SpecializedRenderPipelines<UiStreamPipeline>>,
    pipeline_cache: Res<PipelineCache>,
    draw_functions: Res<DrawFunctions<Transparent2d>>,
    mut phases: ResMut<ViewSortedRenderPhases<Transparent2d>>,
    views: Query<(Entity, &ExtractedView, &ViewTarget, &Msaa), With<UiStreamView>>,
) {
    if extracted.runs.is_empty() {
        return;
    }
    let draw_fn = draw_functions.read().id::<DrawUiQuadStream>();
    for (view_entity, view, target, msaa) in &views {
        let Some(phase) = phases.get_mut(&view.retained_view_entity) else {
            continue;
        };
        let format = target.main_texture_format();
        let samples = msaa.samples();
        let std_id = pipelines.specialize(
            &pipeline_cache,
            &pipeline,
            UiStreamPipelineKey {
                format,
                samples,
                modulate: false,
            },
        );
        let mod_id = pipelines.specialize(
            &pipeline_cache,
            &pipeline,
            UiStreamPipelineKey {
                format,
                samples,
                modulate: true,
            },
        );
        gpu.pipelines = Some((std_id, mod_id));
        phase.add(Transparent2d {
            sort_key: bevy::math::FloatOrd(0.0),
            entity: (view_entity, MainEntity::from(Entity::PLACEHOLDER)),
            pipeline: std_id,
            draw_function: draw_fn,
            batch_range: 0..1,
            extra_index: bevy::render::render_phase::PhaseItemExtraIndex::None,
            extracted_index: usize::MAX,
            indexed: true,
        });
    }
}

struct DrawUiQuadStream;

impl<P: PhaseItem> RenderCommand<P> for DrawUiQuadStream {
    type Param = (SRes<UiStreamGpu>, SRes<PipelineCache>);
    type ViewQuery = Read<ViewUniformOffset>;
    type ItemQuery = ();

    fn render<'w>(
        _item: &P,
        view_offset: &ViewUniformOffset,
        _entity: Option<()>,
        (gpu, pipeline_cache): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let gpu = gpu.into_inner();
        let pipeline_cache = pipeline_cache.into_inner();
        if gpu.draws.is_empty() {
            return RenderCommandResult::Success;
        }
        let (Some((std_id, mod_id)), Some((_, view_bind)), Some((_, params_bind)), Some(index_buf)) = (
            gpu.pipelines,
            gpu.view_bind.as_ref(),
            gpu.params_bind.as_ref(),
            gpu.index_buf.as_ref(),
        ) else {
            return RenderCommandResult::Success;
        };
        let std_pipe = pipeline_cache.get_render_pipeline(std_id);
        let mod_pipe = pipeline_cache.get_render_pipeline(mod_id);
        let Some(std_pipe) = std_pipe else {
            return RenderCommandResult::Success;
        };

        pass.set_bind_group(0, view_bind, &[view_offset.offset]);
        pass.set_index_buffer(index_buf.slice(..), IndexFormat::Uint32);

        let mut cur_mod: Option<bool> = None;
        let mut cur_overlay: Option<bool> = None;
        let mut cur_tex: Option<(AssetId<Image>, AssetId<Image>)> = None;

        for draw in &gpu.draws {
            let Some(tex_bind) = draw.bind_group.as_ref() else {
                continue;
            };
            let pipe = if draw.modulate {
                let Some(p) = mod_pipe else {
                    continue;
                };
                p
            } else {
                std_pipe
            };
            if cur_overlay != Some(draw.is_overlay) {
                let vbuf = if draw.is_overlay {
                    gpu.overlay_buf.as_ref()
                } else {
                    gpu.base_buf.as_ref()
                };
                let Some(vbuf) = vbuf else {
                    continue;
                };
                pass.set_vertex_buffer(0, vbuf.slice(..));
                cur_overlay = Some(draw.is_overlay);
            }
            if cur_mod != Some(draw.modulate) {
                pass.set_render_pipeline(pipe);
                cur_mod = Some(draw.modulate);
            }
            if cur_tex != Some(draw.tex_key) {
                pass.set_bind_group(1, tex_bind, &[]);
                cur_tex = Some(draw.tex_key);
            }
            pass.set_bind_group(2, params_bind, &[draw.params_offset]);
            pass.draw_indexed(draw.first_index..draw.end_index, 0, 0..1);
        }

        RenderCommandResult::Success
    }
}

pub(crate) struct UiStreamPlugin;

impl Plugin for UiStreamPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<UiQuadStream>()
            .add_plugins(ExtractComponentPlugin::<UiStreamView>::default());
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<ExtractedUiStream>()
            .init_resource::<UiStreamGpu>()
            .init_resource::<SpecializedRenderPipelines<UiStreamPipeline>>()
            .add_render_command::<Transparent2d, DrawUiQuadStream>()
            .add_systems(bevy::render::RenderStartup, init_ui_stream_pipeline)
            .add_systems(ExtractSchedule, extract_ui_stream)
            .add_systems(
                Render,
                (
                    prepare_ui_stream.in_set(RenderSystems::PrepareResources),
                    prepare_ui_stream_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                    queue_ui_stream.in_set(RenderSystems::Queue),
                ),
            );
    }
}
