//! The player-UI quad pass: a sorted-quad renderer for the WoW UI, not `bevy_ui`. Producers
//! flatten a frame's `(stratum, level, layer, sublayer, decl)` order into [`UiQuad::z_key`].
//!
//! [`PlayerUiCamera`] (order 1) sits over the offscreen world camera (0) and under the egui dev
//! overlay (2). Its main pass draws the world first ([`crate::world_backdrop`]), then the quads,
//! and [`crate::ui_gamma`]'s decode writes the swapchain with no blit.
//!
//! The reference draws its UI through the fixed-function device into an 8-bit backbuffer, so every
//! UI multiply and blend is gamma-byte arithmetic, clamped at each write. So is this pass, decoded
//! to linear once at the end; composited in linear, an `ADD` quad lands at about a quarter of the
//! reference's lift.
//!
//! Quads are stable-sorted by `z_key`, CPU-clipped and split into contiguous runs of one texture
//! and material state, one `Mesh2d` draw each. A run never spans a quad of another state, so the
//! total order holds and interleaved textures pay one draw per switch.

use benilla_ui::script::BlendMode;
use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::RenderLayers;
use bevy::camera::CameraOutputMode;
use bevy::image::Image;
use bevy::math::Rect;
use bevy::mesh::{Indices, Mesh, MeshTag, MeshVertexAttribute, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::render_resource::{
    AsBindGroup, BlendComponent, BlendFactor, BlendOperation, BlendState, Extent3d,
    TextureDimension, TextureFormat, VertexFormat,
};
use bevy::shader::ShaderRef;
use bevy::sprite_render::{Material2d, Material2dKey, Material2dPlugin};
use bevy::window::PrimaryWindow;

/// One `(u, v)` per screen corner, in [`Run::push_quad`]'s winding (top-left, top-right,
/// bottom-right, bottom-left), not a `(min, max)` rect: a `<TexCoords>` with `left > right` (the
/// PlayerFrame ring) must stay mirrored, and a backdrop top or bottom edge maps atlas u to screen
/// Y, which only per-corner UVs express.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct UvRect {
    pub corners: [[f32; 2]; 4],
}

impl UvRect {
    /// The full texture, no crop.
    pub const FULL: Self = Self {
        corners: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    };

    /// From a `<TexCoords>` `[left, right, top, bottom]` tuple, unnormalized, so a mirror survives.
    pub fn from_tex_coords([left, right, top, bottom]: [f32; 4]) -> Self {
        Self {
            corners: [[left, top], [right, top], [right, bottom], [left, bottom]],
        }
    }

    /// From explicit corners in the `push_quad` winding: the backdrop's rotated edge slices.
    pub fn from_corners(corners: [[f32; 2]; 4]) -> Self {
        Self { corners }
    }

    /// From an already-normalized [`Rect`], such as a glyph atlas cell: `min` to TL, `max` to BR.
    pub fn from_rect(r: Rect) -> Self {
        Self::from_tex_coords([r.min.x, r.max.x, r.min.y, r.max.y])
    }
}

/// One resolved screen-space quad, the pass's whole input. `texture`, the fields from `blend` to
/// `uv_clamp`, and `mask` are material state: a quad differing in any of them starts a new run.
#[derive(Clone, PartialEq)]
pub(crate) struct UiQuad {
    /// Screen pixels, y-down, anchor-resolved.
    pub rect: Rect,
    /// Paint order, stable-sorted ascending: higher draws on top.
    pub z_key: u128,
    /// `None` samples the shared 1×1 white.
    pub texture: Option<Handle<Image>>,
    pub uv: UvRect,
    /// Straight-alpha tint in client-space sRGB, the raw FrameXML/Lua value, never converted.
    pub color: [f32; 4],
    /// Per-vertex tints in [`UvRect`]'s winding (TL, TR, BR, BL), replacing `color` at each
    /// corner and interpolated across the quad: a texture's `<Gradient>`, whose four colours the
    /// reference submits with a vertex stride of 4 (`0x77304d`).
    pub corner_colors: Option<[[f32; 4]; 4]>,
    /// The EGxBlend the quad draws with, `SetBlendMode`'s five (`systems/gx/renderstate.md`):
    /// `DISABLE` and `ALPHAKEY` blend nothing, the second with the alpha test at 224/255
    /// (`0x85ad20[1]`); `BLEND` is `SrcAlpha/InvSrcAlpha`, `ADD` `SrcAlpha/One` and `MOD`
    /// `DestColor/Zero` (`0x80a1fc`, `0x80a228`). A producer passes the mode the submit draws with.
    pub blend: BlendMode,
    /// Mask to the inscribed circle: the live unit portrait.
    pub circular: bool,
    /// Draw the texel's luminance (`Texture:SetDesaturated(1)`), folded in gamma bytes before the
    /// tint, so `SetItemButtonDesaturated(button, 1, 0.65, 0.65, 0.65)`
    /// (`Blizzard_TalentUI.lua:215`) lands grey and dim.
    pub desaturated: bool,
    /// The texture is already premultiplied: a booth render target ([`crate::portrait`]), where
    /// an additive particle adds colour with no coverage and a second alpha weight would erase it.
    pub premultiplied: bool,
    /// The texture holds undecoded gamma bytes (`BlpVariant::MapTile`: the reference's tile
    /// sampler sets `GL_TEXTURE_SRGB_DECODE_EXT = GL_SKIP_DECODE_EXT`), so the tint multiplies the
    /// authored byte and the ordinary arm's `linear_to_srgb` must not encode it again.
    pub gamma_texel: bool,
    /// Alpha test against this value on `texel.a × tint.a` instead of blending: a pass writes
    /// opaque, a fail discards. `Some(224.0 / 255.0)` is the WMO-interior minimap tile, drawn by
    /// the reference with EGxBlend 1 (blending off) and `glAlphaFunc(GL_GEQUAL, 0.87843144)`
    /// (`0x85ad20[1] = 224`); blended, two tiles' seam keeps `(1−a)(1−b)` of the black clear.
    pub alpha_test: Option<f32>,
    /// The half-texel-inset window `[u_min, v_min, u_max, v_max]` sampled, so an atlas cell clamps
    /// at its own edge instead of filtering in its neighbour (`ClampToEdge` stops at the image's).
    /// Per axis: UVs past `[0, 1]` are the reference's tiling idiom and never clamp.
    pub uv_clamp: Option<[f32; 4]>,
    /// CPU clip standing in for a scissor rect.
    pub clip: Option<Rect>,
    /// Radians clockwise on screen about the rect centre (the minimap player arrow), the UVs
    /// riding their corners; `clip` applies first, unrotated.
    pub rotation: f32,
    /// A screen-anchored alpha mask (the minimap's `MinimapMask.blp` circle), so a tile panning
    /// under the fixed circle masks correctly; outside [`UiQuadMask::rect`] the fragment drops.
    pub mask: Option<UiQuadMask>,
    /// Explicit screen corners (y-down px) drawn as the fan `(0,1,2)(0,2,3)` (the cooldown pie's
    /// wedge), bypassing `rotation`, `clip` and `rect`, which should still bound them.
    pub corners: Option<[Vec2; 4]>,
}

/// A screen-anchored alpha mask over a [`UiQuad`].
#[derive(Clone, PartialEq)]
pub(crate) struct UiQuadMask {
    /// The mask art, whose alpha is the coverage (`MinimapMask.blp`: DXT3, the circle in alpha).
    pub texture: Handle<Image>,
    /// The span it covers, in [`UiQuad::rect`]'s y-down logical px; it samples 0..1 across it.
    pub rect: Rect,
    /// The mask's stage modulates colour too, so the quad's colour is times the mask texel's RGB
    /// (combine preset 1 on stage 1); off, only its alpha is coverage.
    pub modulate_rgb: bool,
}

impl Default for UiQuad {
    fn default() -> Self {
        Self {
            rect: Rect::new(0.0, 0.0, 0.0, 0.0),
            z_key: 0,
            texture: None,
            uv: UvRect::FULL,
            color: [1.0, 1.0, 1.0, 1.0],
            corner_colors: None,
            blend: BlendMode::Blend,
            circular: false,
            desaturated: false,
            premultiplied: false,
            gamma_texel: false,
            alpha_test: None,
            uv_clamp: None,
            clip: None,
            rotation: 0.0,
            mask: None,
            corners: None,
        }
    }
}

/// The pass's input in two lanes. [`Self::quads`], the base lane, is replaced whole by the script
/// extract, which sets [`Self::dirty`] only when it changed. [`Self::overlays`], the append lane
/// ([`UiQuadAppend`]), is cleared and re-emitted every frame and diffed by [`rebuild_ui_mesh`]
/// against the last frame's; its appenders never touch `dirty`.
#[derive(Resource, Default)]
pub(crate) struct UiQuads {
    pub quads: Vec<UiQuad>,
    pub overlays: Vec<UiQuad>,
    /// The append lane as of the last rebuild.
    last_overlays: Vec<UiQuad>,
    pub dirty: bool,
}

/// The append lane's z bands, far below the scripted UI's keys (a [`benilla_ui::order::ZKey`]
/// region sets bit 20 of the key's high word), so the whole lane paints under the player UI.
pub(crate) mod overlay_z {
    /// Floating combat, XP and honor numbers, drawn by the client in the world scene under all UI.
    pub(crate) const WORLD_TEXT: u128 = 0;
}

/// Clear the append lane at the top of the [`UiQuadAppend`] window, before every appender.
fn clear_ui_overlays(mut quads: ResMut<UiQuads>) {
    quads.overlays.clear();
}

/// The render layer this pass's camera and batches share, disjoint from the world camera's 0.
const UI_RENDER_LAYER: usize = 1;

pub(crate) fn ui_render_layers() -> RenderLayers {
    RenderLayers::layer(UI_RENDER_LAYER)
}

/// Above the world camera (0), below the egui dev overlay (2, `debug_panel::spawn_egui_camera`).
const UI_CAMERA_ORDER: isize = 1;

/// Marker on the player-UI camera, whose backdrop [`crate::world_backdrop`] points at the world
/// camera drawing this frame.
#[derive(Component)]
pub(crate) struct PlayerUiCamera;

/// Marker on each pooled batch entity, one `Mesh2d` draw per run; the FPS probe's `ui_batches=`
/// counts them.
#[derive(Component)]
pub(crate) struct UiQuadBatch;

/// The shared 1×1 opaque white that texture-less quads sample.
#[derive(Resource)]
struct UiWhiteTexture(Handle<Image>);

/// The quad material: a texture and the [`UiQuad`] flags as uniforms, drawn through the
/// premultiplied-alpha pipeline (`ui_quad.wgsl`), or the multiply one for `MOD` ([`UiQuadKey`]). It
/// holds no colour, so it is its identity key alone and a steady frame re-prepares none.
#[derive(Asset, TypePath, AsBindGroup, Clone)]
#[bind_group_data(UiQuadKey)]
pub(crate) struct UiQuadMaterial {
    /// The EGxBlend, 0 to 4 ([`UiQuad::blend`]).
    #[uniform(0)]
    blend: u32,
    #[texture(1)]
    #[sampler(2)]
    texture: Option<Handle<Image>>,
    #[uniform(3)]
    circular: u32,
    #[uniform(7)]
    desaturate: u32,
    #[uniform(8)]
    premultiplied: u32,
    /// `<= 0` disables the alpha test.
    #[uniform(9)]
    alpha_ref: f32,
    #[uniform(10)]
    gamma_texel: u32,
    /// The mask span in physical px (the shader compares `@builtin(position)`); `z <= x` disables.
    #[uniform(4)]
    mask_rect: Vec4,
    #[texture(5)]
    #[sampler(6)]
    mask: Option<Handle<Image>>,
    /// The mask texel's RGB multiplies the colour ([`UiQuadMask::modulate_rgb`]).
    #[uniform(12)]
    mask_rgb: u32,
    /// `(u_min, v_min, u_max, v_max)`; `min > max` on an axis disables that axis.
    #[uniform(11)]
    uv_clamp: Vec4,
}

/// The pipeline axis of [`UiQuadMaterial`]: `MOD` alone needs a blend state of its own, since the
/// shader folds the other four modes into the one premultiplied state.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct UiQuadKey {
    modulate: bool,
}

impl From<&UiQuadMaterial> for UiQuadKey {
    fn from(m: &UiQuadMaterial) -> Self {
        Self {
            modulate: m.blend == BlendMode::Mod as u32,
        }
    }
}

/// A run's one colour for the batch entity's [`MeshTag`], unpacked by `ui_quad.wgsl`'s vertex
/// stage, so a colour pulse is a component write, never a mesh or material write. One byte per
/// channel, `×255 + 0.5`, as the reference packs a vertex colour (`CImVector`; `SetVertexColor`
/// at `0x79abd0`, the frame-alpha fold at `0x77fac0`). Complemented, so an entity with no tag
/// (the minimap's interior tiles) unpacks to opaque white.
fn tint_tag(color: [f32; 4]) -> u32 {
    let byte = |v: f32| {
        // `0x40a2b0`: `×255.0 + 0.5`, truncated, after the binding's `[0, 1]` clamp; no overflow.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let b = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
        b
    };
    !(byte(color[0]) | byte(color[1]) << 8 | byte(color[2]) << 16 | byte(color[3]) << 24)
}

impl UiQuadMaterial {
    /// The WMO-interior minimap tile material: the texture and an alpha test, nothing else, for the
    /// minimap's own composite target ([`crate::minimap`]). A passing fragment emits `a = 1`, so
    /// the forced blend of [`Self::specialize`] is a plain replace: the reference's blending off.
    pub(crate) fn interior_tile(texture: Handle<Image>, alpha_ref: f32) -> Self {
        Self {
            // The alpha-test arm returns before the blend modes.
            blend: BlendMode::Blend as u32,
            texture: Some(texture),
            circular: 0,
            desaturate: 0,
            premultiplied: 0,
            alpha_ref,
            // The alpha-test arm decodes explicitly, so the tile's SKIP_DECODE holds without this.
            gamma_texel: 0,
            mask_rect: Vec4::new(0.0, 0.0, -1.0, -1.0),
            mask_rgb: 0,
            mask: None,
            uv_clamp: UV_CLAMP_OFF,
        }
    }
}

/// The mesh every `UiQuadMaterial` quad outside the batches draws with: a 1×1 rectangle placed by
/// its Transform. Its layout (POSITION + NORMAL + UV_0) keys a second pipeline beside the batch
/// mesh's (POSITION + UV_0 + COLOR), which `pipe_warm` warms by drawing this same mesh.
pub(crate) fn tile_quad_mesh() -> Mesh {
    Rectangle::new(1.0, 1.0).into()
}

/// Per-vertex `(u_min, v_min, u_max, v_max)` UV clamp window on batched UI meshes (`min > max`
/// disables an axis).
const ATTRIBUTE_UI_UV_CLAMP: MeshVertexAttribute =
    MeshVertexAttribute::new("Ui_UvClamp", 988_201, VertexFormat::Float32x4);

/// Per-vertex packed quad flags on batched UI meshes:
/// - bits `0..3`: `blend` (`BlendMode as u32`, 0..=4)
/// - bit `3`: `desaturated`
/// - bit `4`: `circular`
/// - bit `5`: `premultiplied`
/// - bit `6`: `gamma_texel`
/// - bit `7`: `solid` (`texture.is_none()` — bypasses `quad_texture`, evaluates as opaque white)
/// - bit `8`: `has_alpha_test`
/// - bits `16..32`: 16-bit normalized `alpha_ref`
const ATTRIBUTE_UI_QUAD_FLAGS: MeshVertexAttribute =
    MeshVertexAttribute::new("Ui_QuadFlags", 988_202, VertexFormat::Uint32);

const FLAG_DESATURATED: u32 = 1 << 3;
const FLAG_CIRCULAR: u32 = 1 << 4;
const FLAG_PREMULTIPLIED: u32 = 1 << 5;
const FLAG_GAMMA_TEXEL: u32 = 1 << 6;
const FLAG_SOLID: u32 = 1 << 7;
const FLAG_ALPHA_TEST: u32 = 1 << 8;

/// Pack a [`UiQuad`]'s per-quad shader flags into [`ATTRIBUTE_UI_QUAD_FLAGS`].
fn pack_quad_flags(q: &UiQuad) -> u32 {
    let mut flags = (q.blend as u32) & 0x7;
    if q.desaturated {
        flags |= FLAG_DESATURATED;
    }
    if q.circular {
        flags |= FLAG_CIRCULAR;
    }
    if q.premultiplied {
        flags |= FLAG_PREMULTIPLIED;
    }
    if q.gamma_texel {
        flags |= FLAG_GAMMA_TEXEL;
    }
    if q.texture.is_none() {
        flags |= FLAG_SOLID;
    }
    if let Some(alpha_ref) = q.alpha_test.filter(|&v| v > 0.0) {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q16 = (alpha_ref.clamp(0.0, 1.0) * 65535.0 + 0.5) as u32;
        flags |= FLAG_ALPHA_TEST | (q16 << 16);
    }
    flags
}

/// Conservative 16×16 screen-grid occupancy bitmask (`[u64; 4]`, 4 rows of 16 bits per word) used to
/// merge non-overlapping UI quads across interleaved textures without breaking painter's order.
fn tile_mask_for_rect(bbox: Rect, inv_cell_x: f32, inv_cell_y: f32) -> [u64; 4] {
    #[allow(clippy::cast_possible_truncation)]
    let x0 = ((bbox.min.x * inv_cell_x).floor() as i32).clamp(0, 15) as u32;
    #[allow(clippy::cast_possible_truncation)]
    let x1 = ((bbox.max.x * inv_cell_x).floor() as i32).clamp(x0 as i32, 15) as u32;
    #[allow(clippy::cast_possible_truncation)]
    let y0 = ((bbox.min.y * inv_cell_y).floor() as i32).clamp(0, 15) as u32;
    #[allow(clippy::cast_possible_truncation)]
    let y1 = ((bbox.max.y * inv_cell_y).floor() as i32).clamp(y0 as i32, 15) as u32;
    let row_bits = ((1u64 << (x1 - x0 + 1)) - 1) << x0;
    let mut mask = [0u64; 4];
    for y in y0..=y1 {
        mask[(y >> 2) as usize] |= row_bits << ((y & 3) * 16);
    }
    mask
}

#[inline]
fn tiles_overlap(a: [u64; 4], b: [u64; 4]) -> bool {
    ((a[0] & b[0]) | (a[1] & b[1]) | (a[2] & b[2]) | (a[3] & b[3])) != 0
}

#[inline]
fn tiles_union(a: &mut [u64; 4], b: [u64; 4]) {
    a[0] |= b[0];
    a[1] |= b[1];
    a[2] |= b[2];
    a[3] |= b[3];
}

impl Material2d for UiQuadMaterial {
    /// Our own vertex stage, which unpacks the run's tint from the instance tag ([`tint_tag`]).
    fn vertex_shader() -> ShaderRef {
        "embedded://benilla_app/shaders/ui_quad.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://benilla_app/shaders/ui_quad.wgsl".into()
    }

    fn alpha_mode(&self) -> bevy::sprite_render::AlphaMode2d {
        // The transparent phase, sorted by mesh z (the run order); `specialize` sets the blend.
        bevy::sprite_render::AlphaMode2d::Blend
    }

    fn specialize(
        descriptor: &mut bevy::render::render_resource::RenderPipelineDescriptor,
        layout: &bevy::mesh::MeshVertexBufferLayoutRef,
        key: Material2dKey<Self>,
    ) -> Result<(), bevy::render::render_resource::SpecializedMeshPipelineError> {
        if layout.0.contains(ATTRIBUTE_UI_UV_CLAMP) && layout.0.contains(ATTRIBUTE_UI_QUAD_FLAGS) {
            descriptor.vertex.shader_defs.push("VERTEX_UI_PACKED".into());
            if let Some(fragment) = descriptor.fragment.as_mut() {
                fragment.shader_defs.push("VERTEX_UI_PACKED".into());
            }
            let mut attrs = Vec::with_capacity(7);
            for (attr, loc) in [
                (Mesh::ATTRIBUTE_POSITION, 0),
                (Mesh::ATTRIBUTE_NORMAL, 1),
                (Mesh::ATTRIBUTE_UV_0, 2),
                (Mesh::ATTRIBUTE_TANGENT, 3),
                (Mesh::ATTRIBUTE_COLOR, 4),
            ] {
                if layout.0.contains(attr) {
                    attrs.push(attr.at_shader_location(loc));
                }
            }
            attrs.push(ATTRIBUTE_UI_UV_CLAMP.at_shader_location(5));
            attrs.push(ATTRIBUTE_UI_QUAD_FLAGS.at_shader_location(6));
            descriptor.vertex.buffers = vec![layout.0.get_layout(&attrs)?];
        }
        if let Some(fragment) = descriptor.fragment.as_mut() {
            if let Some(target) = fragment.targets.first_mut().and_then(|t| t.as_mut()) {
                let component = |src_factor, dst_factor| BlendComponent {
                    src_factor,
                    dst_factor,
                    operation: BlendOperation::Add,
                };
                target.blend = Some(if key.bind_group_data.modulate {
                    // EGxBlend 4, `DestColor/Zero`: the shader emits the tinted texel, so the
                    // target is multiplied by it; its alpha stays.
                    BlendState {
                        color: component(BlendFactor::Dst, BlendFactor::Zero),
                        alpha: component(BlendFactor::Zero, BlendFactor::One),
                    }
                } else {
                    // `(One, OneMinusSrcAlpha)` over gamma values: the shader emits `(rgb·a, a)`
                    // for BLEND, `(rgb·a, 0)` for ADD and `(rgb, 1)` for DISABLE and a passing
                    // ALPHAKEY texel, so this one state is EGxBlend 0 to 3, clamped at each write
                    // like the reference's 8-bit backbuffer.
                    let premultiplied = component(BlendFactor::One, BlendFactor::OneMinusSrcAlpha);
                    BlendState {
                        color: premultiplied,
                        alpha: premultiplied,
                    }
                });
            }
        }
        Ok(())
    }
}

/// Producers that append to [`UiQuads`] after the script extract. In Update after
/// [`benilla_world::schedule::WorldStage::Input`], the world-anchored ones (combat numbers,
/// nameplates) project through this frame's camera `Transform` (`GlobalTransform::from`; the
/// camera is a root entity), not the propagated one a frame behind. Never PostUpdate:
/// [`rebuild_ui_mesh`] spawns `Mesh2d` batches, and bevy_sprite_render cannot specialize one
/// spawned there (the whole UI vanishes).
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct UiQuadAppend;

/// Project a world point for a world-anchored overlay, with the reference projector's verdict:
/// `None` does not draw. `0x483ee0` rejects a point behind the near plane (`0x483f7a`) or outside
/// the WorldFrame's region (`[0xb4b2bc]`; `0x484075`, `0x484086`, `0x484096`, `0x4840a6`), which
/// `0x483970` mirrors ÷G44/÷G48 so the aspect cancels: exactly the viewport, inclusive. A viewport
/// rejection has already written a plausible out-param (`0x484065`, `0x484067`), so the verdict
/// must be honoured; plate and world-text callers destroy what they were placing. The chat bubble
/// does not call this: its seat ignores the verdict, and a bubble slides off with its speaker.
pub(crate) fn project_overlay(
    cam: &Camera,
    cam_tf: &GlobalTransform,
    world: Vec3,
    viewport: Vec2,
) -> Option<Vec2> {
    // Bevy's `Err` is the near-plane half (`0x483f7a`); `accepts` is the viewport half.
    let p = cam.world_to_viewport(cam_tf, world).ok()?;
    accepts(p, viewport).then_some(p)
}

/// `WOW_PROBE_UI_ONE_TEX=1`, for pricing only (it draws wrong): runs split on state flags alone,
/// each drawn with its first quad's texture, the draw count a UI texture atlas would reach.
fn one_texture_probe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("WOW_PROBE_UI_ONE_TEX").is_some())
}

fn accepts(p: Vec2, viewport: Vec2) -> bool {
    (0.0..=viewport.x).contains(&p.x) && (0.0..=viewport.y).contains(&p.y)
}

/// Owns the player-UI camera and the per-frame quad-to-mesh rebuild.
pub(crate) struct PlayerUiPlugin;

impl Plugin for PlayerUiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<UiQuads>()
            .init_resource::<UiMeshCost>()
            .init_resource::<crate::ui_script::UiCostWanted>()
            .add_plugins((
                Material2dPlugin::<UiQuadMaterial>::default(),
                // The lane's decode is not optional, so this plugin owns it.
                crate::ui_gamma::UiGammaPlugin,
                // Skips the 2D opaque pass when empty, which on this camera is always.
                crate::opaque2d::SkipEmptyOpaque2dPlugin,
            ))
            .add_systems(Startup, (spawn_ui_camera, init_white_texture))
            .configure_sets(
                Update,
                UiQuadAppend.after(benilla_world::schedule::WorldStage::Input),
            )
            .add_systems(Update, clear_ui_overlays.before(UiQuadAppend))
            .add_systems(Update, rebuild_ui_mesh.after(UiQuadAppend))
            .add_systems(Last, count_material_events);
    }
}

/// The full-window player-UI camera: the world, then the quads, then the gamma decode.
fn spawn_ui_camera(mut commands: Commands) {
    commands.spawn((
        PlayerUiCamera,
        Name::new("player-UI camera"),
        Camera2d,
        // No MSAA, named because silence means 4×: `Camera` requires `Msaa`, whose default is
        // `Sample4`. The world arrives resolved, and the quads are axis-aligned.
        bevy::render::view::Msaa::Off,
        // The lane's mandatory decode: the quad pass leaves gamma bytes in the target.
        crate::ui_gamma::UiGammaLane::default(),
        // The world as this pass's first draw; `source` is `None` until a world camera draws.
        benilla_world::ffx_glow::FfxBackdrop::default(),
        // Bevy UI (the glue and loading screens) renders here, in the gamma lane; unmarked, it
        // would take the highest-order camera, the egui overlay.
        bevy::ui::IsDefaultUiCamera,
        ui_render_layers(),
        Camera {
            order: UI_CAMERA_ORDER,
            // No output blit ([`benilla_world::final_pass`]): the decode writes the swapchain.
            output_mode: CameraOutputMode::Skip,
            // Clear to transparent, writeback off: `MsaaWriteback::Auto` would re-emit an earlier
            // camera's output through this one, a re-encode round trip that tints the world.
            clear_color: ClearColorConfig::Custom(Color::NONE),
            msaa_writeback: bevy::camera::MsaaWriteback::Off,
            ..default()
        },
    ));
}

/// Build the shared 1×1 white texture that texture-less quads sample.
fn init_white_texture(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    let image = Image::new_fill(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[255, 255, 255, 255],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    commands.insert_resource(UiWhiteTexture(images.add(image)));
}

impl UiQuad {
    /// The tint at each corner, TL, TR, BR, BL: [`Self::corner_colors`], or `color` at all four.
    pub(crate) fn vertex_colors(&self) -> [[f32; 4]; 4] {
        self.corner_colors.unwrap_or([self.color; 4])
    }
}

/// Clip `rect` to `clip`, reprojecting the UVs and the corner colours to the clipped edges;
/// `None` when nothing is left.
fn clip_quad(
    rect: Rect,
    uv: UvRect,
    colors: [[f32; 4]; 4],
    clip: Rect,
) -> Option<(Rect, UvRect, [[f32; 4]; 4])> {
    let clipped = rect.intersect(clip);
    if clipped.is_empty() {
        return None;
    }
    let (w, h) = (rect.width(), rect.height());
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    // A bilinear sample of the four corner UVs at the clipped edges' fractions: an axis-aligned
    // crop stays a separable lerp (a mirror survives), and a rotated backdrop edge keeps its turn.
    let t_min_x = (clipped.min.x - rect.min.x) / w;
    let t_max_x = (clipped.max.x - rect.min.x) / w;
    let t_min_y = (clipped.min.y - rect.min.y) / h;
    let t_max_y = (clipped.max.y - rect.min.y) / h;
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let [tl, tr, br, bl] = uv.corners;
    let bilerp = |fx: f32, fy: f32| -> [f32; 2] {
        let top = [lerp(tl[0], tr[0], fx), lerp(tl[1], tr[1], fx)];
        let bot = [lerp(bl[0], br[0], fx), lerp(bl[1], br[1], fx)];
        [lerp(top[0], bot[0], fy), lerp(top[1], bot[1], fy)]
    };
    let new_uv = UvRect::from_corners([
        bilerp(t_min_x, t_min_y),
        bilerp(t_max_x, t_min_y),
        bilerp(t_max_x, t_max_y),
        bilerp(t_min_x, t_max_y),
    ]);
    // The colours the same way, so a gradient keeps its ramp across a scissor edge.
    let [ctl, ctr, cbr, cbl] = colors;
    let color_at = |fx: f32, fy: f32| -> [f32; 4] {
        std::array::from_fn(|i| {
            let top = lerp(ctl[i], ctr[i], fx);
            let bot = lerp(cbl[i], cbr[i], fx);
            lerp(top, bot, fy)
        })
    };
    let new_colors = [
        color_at(t_min_x, t_min_y),
        color_at(t_max_x, t_min_y),
        color_at(t_max_x, t_max_y),
        color_at(t_min_x, t_max_y),
    ];
    Some((clipped, new_uv, new_colors))
}

/// Incremental colour tracking on [`Run`]: uniform-colour runs (almost all UI batches) never
/// populate or scan `Run::colors` unless a second distinct colour appears or a mesh is rewritten.
#[derive(Clone, Copy, PartialEq)]
enum RunColors {
    Empty,
    Uniform([f32; 4]),
    Mixed,
}

/// One run: quads sharing a bound texture (or solid-only until adopting one), hardware blend
/// pipeline (`MOD` vs premultiplied), and optional screen mask. Per-quad blend mode (0..=3),
/// UV clamp, desaturation, circular, premultiplied, gamma, solid, and alpha-test flags travel in
/// vertex attributes (`ATTRIBUTE_UI_UV_CLAMP`, `ATTRIBUTE_UI_QUAD_FLAGS`).
struct Run {
    texture: Handle<Image>,
    /// True while every quad pushed so far had `texture.is_none()` (solid); a later textured quad
    /// with matching `(modulate, mask)` adopts its texture into this run without breaking it.
    texture_is_solid: bool,
    /// `true` iff `BlendMode::Mod` (separate hardware blend pipeline).
    modulate: bool,
    mask: Option<UiQuadMask>,
    /// Conservative 16×16 screen-grid occupancy of all quads currently in this run.
    tile_mask: [u64; 4],
    positions: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    uv_clamps: Vec<[f32; 4]>,
    quad_flags: Vec<u32>,
    color_mode: RunColors,
    indices: Vec<u32>,
}

impl Run {
    /// A fresh run with `q`'s pipeline/mask state under the resolved `texture` (its own, or white).
    fn new(texture: Handle<Image>, q: &UiQuad, tile_mask: [u64; 4]) -> Self {
        Self {
            texture,
            texture_is_solid: q.texture.is_none(),
            modulate: q.blend == BlendMode::Mod,
            mask: q.mask.clone(),
            tile_mask,
            positions: Vec::new(),
            uvs: Vec::new(),
            colors: Vec::new(),
            uv_clamps: Vec::new(),
            quad_flags: Vec::new(),
            color_mode: RunColors::Empty,
            indices: Vec::new(),
        }
    }

    /// Re-initialize a pooled run for `q` without releasing its vertex/index buffer allocations
    /// and without re-cloning unchanged texture or mask handles.
    fn reset_for(
        &mut self,
        q: &UiQuad,
        white: &Handle<Image>,
        tex_id: AssetId<Image>,
        tile_mask: [u64; 4],
    ) {
        if self.texture.id() != tex_id {
            self.texture = q.texture.clone().unwrap_or_else(|| white.clone());
        }
        self.texture_is_solid = q.texture.is_none();
        self.modulate = q.blend == BlendMode::Mod;
        if self.mask != q.mask {
            self.mask = q.mask.clone();
        }
        self.tile_mask = tile_mask;
        self.positions.clear();
        self.uvs.clear();
        self.colors.clear();
        self.uv_clamps.clear();
        self.quad_flags.clear();
        self.color_mode = RunColors::Empty;
        self.indices.clear();
    }

    /// Append one clipped quad as two triangles in the TL, TR, BR, BL winding; append order is
    /// paint order within the run. `rotation` spins the corners clockwise about the rect centre,
    /// UVs riding along; `to_world` maps y-down screen px into the camera's y-up, centred space.
    #[allow(clippy::too_many_arguments)]
    fn push_quad(
        &mut self,
        rect: Rect,
        uv: UvRect,
        colors: [[f32; 4]; 4],
        rotation: f32,
        uv_clamp: [f32; 4],
        flags: u32,
        to_world: impl Fn(Vec2) -> Vec2,
    ) {
        let [tl, tr, br, bl] = uv.corners;
        let mut corners = [
            (Vec2::new(rect.min.x, rect.min.y), Vec2::from(tl)),
            (Vec2::new(rect.max.x, rect.min.y), Vec2::from(tr)),
            (Vec2::new(rect.max.x, rect.max.y), Vec2::from(br)),
            (Vec2::new(rect.min.x, rect.max.y), Vec2::from(bl)),
        ];
        if rotation != 0.0 {
            // Clockwise on a y-down screen is the standard CCW matrix in y-down coordinates.
            let (sin, cos) = rotation.sin_cos();
            let center = (rect.min + rect.max) * 0.5;
            for (p, _) in &mut corners {
                let d = *p - center;
                *p = center + Vec2::new(d.x * cos - d.y * sin, d.x * sin + d.y * cos);
            }
        }
        self.push_corners(corners, colors, uv_clamp, flags, to_world);
    }

    /// Append four screen corners with their UVs, colours, and packed per-quad attributes as the
    /// fan `(0,1,2)(0,2,3)`.
    fn push_corners(
        &mut self,
        corners: [(Vec2, Vec2); 4],
        colors: [[f32; 4]; 4],
        uv_clamp: [f32; 4],
        flags: u32,
        to_world: impl Fn(Vec2) -> Vec2,
    ) {
        let base = self.positions.len() as u32;
        for (p, t) in corners {
            let w = to_world(p);
            self.positions.push([w.x, w.y, 0.0]);
            self.uvs.push([t.x, t.y]);
        }
        self.uv_clamps.extend_from_slice(&[uv_clamp; 4]);
        self.quad_flags.extend_from_slice(&[flags; 4]);
        let quad_uniform =
            colors[0] == colors[1] && colors[0] == colors[2] && colors[0] == colors[3];
        match self.color_mode {
            RunColors::Empty if quad_uniform => {
                self.color_mode = RunColors::Uniform(colors[0]);
            }
            RunColors::Uniform(c) if quad_uniform && c == colors[0] => {}
            RunColors::Uniform(c) => {
                self.colors.resize(base as usize, c);
                self.colors.extend_from_slice(&colors);
                self.color_mode = RunColors::Mixed;
            }
            RunColors::Empty => {
                self.colors.extend_from_slice(&colors);
                self.color_mode = RunColors::Mixed;
            }
            RunColors::Mixed => {
                self.colors.extend_from_slice(&colors);
            }
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// `WOW_UI_COST=1` also logs the frame's [`UiQuadMaterial`] asset events: bevy re-prepares a
/// material (a bind group and a uniform buffer, on the render thread) for exactly each `Added` or
/// `Modified`. It reads zero on a settled frame, pulsing glow or not; a line there is a material
/// rebuilt for something other than a new texture, a regression.
fn count_material_events(
    mut events: MessageReader<AssetEvent<UiQuadMaterial>>,
    materials: Res<Assets<UiQuadMaterial>>,
    server: Res<AssetServer>,
    mut named: Local<u32>,
) {
    if !crate::ui_script::extract::ui_cost_enabled() {
        events.clear();
        return;
    }
    let (mut added, mut modified, mut unused) = (0usize, 0usize, 0usize);
    for event in events.read() {
        match event {
            AssetEvent::Added { .. } => added += 1,
            AssetEvent::Modified { id } => {
                modified += 1;
                // The first hundred name themselves: the texture the rewritten material binds.
                if *named < 100 {
                    *named += 1;
                    if let Some(m) = materials.get(*id) {
                        let path = m
                            .texture
                            .as_ref()
                            .and_then(|t| server.get_path(t.id()))
                            .map(|p| p.to_string());
                        info!("[ui-mat] modified {id:?} texture={path:?}");
                    }
                }
            }
            AssetEvent::Removed { .. } | AssetEvent::Unused { .. } => unused += 1,
            AssetEvent::LoadedWithDependencies { .. } => {}
        }
    }
    if added + modified + unused > 0 {
        info!("[ui-mat] added={added} modified={modified} unused={unused}");
    }
}

/// One lane's pooled batch state (`base` or `overlay`), so an overlay-only update leaves the
/// ~4,000-quad base lane completely untouched when no overlay straddles a base run's z-interval.
#[derive(Default)]
struct BatchPool {
    entities: Vec<Entity>,
    meshes: Vec<Handle<Mesh>>,
    /// Each slot's last-written mesh (base positions): an unchanged run is not rewritten.
    stored: Vec<StoredRun>,
    /// Each slot's pan from its base, on the entity's `Transform`: a run that only moved (the
    /// minimap tiles) costs no `Assets<Mesh>` write, whose `AssetChanged` probe sweeps every
    /// `Mesh3d` in the scene.
    offsets: Vec<Vec2>,
    /// Each slot's last-written `Transform.translation.z` bits, decoupled from mesh identity so a
    /// depth shift moves `Transform` without rewriting vertex buffers.
    z_bits: Vec<u32>,
    /// Per slot: the material the batch entity carries.
    bound: Vec<Option<AssetId<UiQuadMaterial>>>,
    /// Per slot: the batch entity's [`MeshTag`], the run's one colour ([`tint_tag`]).
    tags: Vec<Option<u32>>,
    /// Reusable run buffers across rebuilds so steady-state dirty frames avoid thousands of Vec
    /// allocations for runs that hit the pan/skip gate.
    run_scratch: Vec<Run>,
}

impl BatchPool {
    fn retire(&mut self, commands: &mut Commands) {
        for entity in self.entities.drain(..) {
            commands.entity(entity).despawn();
        }
        // The skip and pan gates forget with them: a retired slot's entity is gone, so unchanged
        // content must not skip the respawn when the UI returns.
        self.stored.clear();
        self.offsets.clear();
        self.z_bits.clear();
        self.bound.clear();
        self.tags.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_runs(
        &mut self,
        run_len: usize,
        z_of: impl Fn(usize) -> f32,
        scale: f32,
        stretch: f32,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<UiQuadMaterial>,
        pool_materials: &mut bevy::platform::collections::HashMap<MatKey, Handle<UiQuadMaterial>>,
    ) -> (usize, usize) {
        let mut used = 0usize;
        let mut n_rewrites = 0usize;
        for (i, run) in self.run_scratch[..run_len].iter_mut().enumerate() {
            if run.indices.is_empty() {
                continue;
            }
            let z = z_of(i);
            let z_bits = z.to_bits();
            let (mask_rect, mask_id) = match &run.mask {
                // The mask is tested in the target's device px, where the stretch has landed.
                Some(m) => (
                    Vec4::new(
                        m.rect.min.x * scale * stretch,
                        m.rect.min.y * scale,
                        m.rect.max.x * scale * stretch,
                        m.rect.max.y * scale,
                    ),
                    Some(m.texture.id()),
                ),
                None => (Vec4::new(0.0, 0.0, -1.0, -1.0), None),
            };
            let mask_rgb = run.mask.as_ref().is_some_and(|m| m.modulate_rgb);
            if *UI_PROBE && run.mask.is_some() {
                info!(
                    "ui probe: masked run {i}: mask_rect={mask_rect:?} scale={scale} tex={:?}",
                    mask_id
                );
            }
            let key: MatKey = (
                run.texture.id(),
                run.modulate,
                mask_id,
                mask_rect.to_array().map(f32::to_bits),
                mask_rgb,
            );
            // The per-slot skip gate: a rebuild covers the whole stream, but a slot whose run
            // matches its pooled mesh in full is not rewritten. A one-colour run stores white
            // vertices and puts the colour on the batch's tag ([`tint_tag`]), so a pulse or a fade
            // skips too.
            let one_colour = match run.color_mode {
                RunColors::Uniform(c) => Some(c),
                RunColors::Empty | RunColors::Mixed => None,
            };
            let is_one_colour = one_colour.is_some();
            let tag = tint_tag(one_colour.unwrap_or([1.0; 4]));
            while self.bound.len() <= used {
                self.bound.push(None);
                self.tags.push(None);
            }
            let mat_id = if let Some(handle) = pool_materials.get(&key) {
                handle.id()
            } else {
                let handle = materials.add(UiQuadMaterial {
                    blend: if run.modulate {
                        BlendMode::Mod as u32
                    } else {
                        BlendMode::Blend as u32
                    },
                    texture: Some(run.texture.clone()),
                    circular: 0,
                    desaturate: 0,
                    premultiplied: 0,
                    alpha_ref: 0.0,
                    gamma_texel: 0,
                    mask_rect,
                    mask: run.mask.as_ref().map(|m| m.texture.clone()),
                    mask_rgb: u32::from(mask_rgb),
                    uv_clamp: UV_CLAMP_OFF,
                });
                let id = handle.id();
                pool_materials.insert(key, handle);
                id
            };
            // The pan gate: a run matching its slot's base geometry up to one XY delta moves on
            // the entity's `Transform`, with no mesh write; the unchanged case, `Some(ZERO)`,
            // writes it only to undo an earlier pan or update `z`. A changed material or tag is
            // one component write.
            let pan = self
                .stored
                .get(used)
                .and_then(|prev| prev.translation_from(run, is_one_colour));
            if let Some(d) = pan {
                if let Some(&entity) = self.entities.get(used) {
                    if self.bound[used] != Some(mat_id) {
                        self.bound[used] = Some(mat_id);
                        commands
                            .entity(entity)
                            .insert(MeshMaterial2d(pool_materials[&key].clone()));
                    }
                    if self.tags[used] != Some(tag) {
                        self.tags[used] = Some(tag);
                        commands.entity(entity).insert(MeshTag(tag));
                    }
                    if self.offsets[used] != d || self.z_bits[used] != z_bits {
                        self.offsets[used] = d;
                        self.z_bits[used] = z_bits;
                        commands
                            .entity(entity)
                            .insert(Transform::from_xyz(d.x, d.y, z));
                    }
                }
                used += 1;
                continue;
            }
            if is_one_colour {
                run.colors.clear();
                run.colors.resize(run.positions.len(), [1.0; 4]);
            }
            n_rewrites += 1;
            // `WOW_UI_DIFF=1`, at most 3 lines a second: the check that sent this slot to a rewrite.
            if *UI_DIFF {
                use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
                static SHOWN: AtomicU32 = AtomicU32::new(0);
                static LAST_SEC: AtomicU64 = AtomicU64::new(0);
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let sec = START
                    .get_or_init(std::time::Instant::now)
                    .elapsed()
                    .as_secs();
                if LAST_SEC.swap(sec, Ordering::Relaxed) != sec {
                    SHOWN.store(0, Ordering::Relaxed);
                }
                if SHOWN.fetch_add(1, Ordering::Relaxed) < 3 {
                    let why = self
                        .stored
                        .get(used)
                        .map_or("no-prev", |p| p.translation_miss_reason(run, is_one_colour));
                    eprintln!(
                        "[ui-pan] slot {used} rewrite: {why} (quads={}, key.tex={:?})",
                        run.positions.len() / 4,
                        key.0
                    );
                }
            }
            // Main world too, not render world only: the pool rewrites this asset in place.
            let mut mesh = Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::default(),
            );
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, run.positions.clone());
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, run.uvs.clone());
            mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, run.colors.clone());
            mesh.insert_attribute(ATTRIBUTE_UI_UV_CLAMP, run.uv_clamps.clone());
            mesh.insert_attribute(ATTRIBUTE_UI_QUAD_FLAGS, run.quad_flags.clone());
            mesh.insert_indices(Indices::U32(run.indices.clone()));
            if self.stored.len() > used {
                self.stored[used].copy_from_run(run, is_one_colour);
            } else {
                self.stored.push(StoredRun {
                    positions: run.positions.clone(),
                    uvs: run.uvs.clone(),
                    colors: if is_one_colour {
                        Vec::new()
                    } else {
                        run.colors.clone()
                    },
                    uv_clamps: run.uv_clamps.clone(),
                    quad_flags: run.quad_flags.clone(),
                    one_colour: is_one_colour,
                });
            }
            // A rebaked mesh holds absolute positions, so its pan resets (the entity gets `(0, 0, z)`).
            let transform_changed = if self.offsets.len() > used {
                let changed = self.offsets[used] != Vec2::ZERO || self.z_bits[used] != z_bits;
                self.offsets[used] = Vec2::ZERO;
                self.z_bits[used] = z_bits;
                changed
            } else {
                self.offsets.push(Vec2::ZERO);
                self.z_bits.push(z_bits);
                true
            };
            let mesh_handle = match self.meshes.get(used) {
                Some(handle) => {
                    // `WOW_FREEZE_UI_MESH=1` freezes the UI at its first build, pricing the hash
                    // probe one modified mesh arms over every `Mesh3d` row (bevy 0.18's `AssetChanged`).
                    if !ui_mesh_frozen() {
                        let _ = meshes.insert(handle.id(), mesh);
                    }
                    handle.clone()
                }
                None => {
                    let handle = meshes.add(mesh);
                    self.meshes.push(handle.clone());
                    handle
                }
            };
            match self.entities.get(used) {
                Some(&entity) => {
                    if self.bound[used] != Some(mat_id) {
                        self.bound[used] = Some(mat_id);
                        commands
                            .entity(entity)
                            .insert(MeshMaterial2d(pool_materials[&key].clone()));
                    }
                    if self.tags[used] != Some(tag) {
                        self.tags[used] = Some(tag);
                        commands.entity(entity).insert(MeshTag(tag));
                    }
                    if transform_changed {
                        commands
                            .entity(entity)
                            .insert(Transform::from_xyz(0.0, 0.0, z));
                    }
                }
                None => {
                    self.bound[used] = Some(mat_id);
                    self.tags[used] = Some(tag);
                    let entity = commands
                        .spawn((
                            UiQuadBatch,
                            Mesh2d(mesh_handle),
                            MeshMaterial2d(pool_materials[&key].clone()),
                            MeshTag(tag),
                            Transform::from_xyz(0.0, 0.0, z),
                            ui_render_layers(),
                        ))
                        .id();
                    self.entities.push(entity);
                }
            }
            used += 1;
        }
        // Release texture/mask strong handles held by unused scratch runs past this frame's count.
        for run in &mut self.run_scratch[run_len..] {
            run.texture = Handle::default();
            run.mask = None;
        }
        // Entities past this frame's run count despawn; their meshes drop with the truncation.
        for entity in self.entities.drain(used..) {
            commands.entity(entity).despawn();
        }
        self.meshes.truncate(used);
        self.stored.truncate(used);
        self.offsets.truncate(used);
        self.z_bits.truncate(used);
        self.bound.truncate(used);
        self.tags.truncate(used);
        (used, n_rewrites)
    }
}

/// The rebuild's state across frames, so a rebuild pays only for what changed: batch entities and
/// meshes pooled by run index and rewritten in place, materials cached by their identity key, and
/// base/overlay lanes decoupled so overlay-only updates skip the base lane entirely.
#[derive(Default)]
struct BatchPools {
    base: BatchPool,
    overlay: BatchPool,
    materials: bevy::platform::collections::HashMap<MatKey, Handle<UiQuadMaterial>>,
    /// Per base run in split mode: inclusive `(z_min, z_max)` of the base quads in that run.
    base_z_ranges: Vec<(u128, u128)>,
    /// Whether `q.quads` was non-decreasing by `z_key` on the last base rebuild.
    base_sorted: bool,
    /// True when `base` currently holds split-mode batches matching `q.quads` and `last_window`.
    base_valid: bool,
    /// Fixed z step between adjacent base runs in split mode.
    base_z_step: f32,
    /// Last window/projection bits `(w, h, scale, stretch)` baked into `base`.
    last_window: Option<[u32; 4]>,
    /// Reusable sort scratch for the small `overlays` slice.
    overlay_order: Vec<usize>,
    /// Per overlay run in split mode: which inter-base slot `0..=base_z_ranges.len()` it sits in.
    overlay_run_slots: Vec<usize>,
    /// Per overlay run in split mode: assigned mesh `z` strictly between adjacent base runs.
    overlay_run_z: Vec<f32>,
    /// Reusable sort scratch `(z_key, tagged_index)` when `quads` itself is unsorted or straddled.
    merge_order: Vec<(u128, u32)>,
}

/// One pooled slot's vertex/index mesh bytes. Compared in full, never hashed: a collision would
/// draw a stale batch. Material identity and `z` live on `MeshMaterial2d` and `Transform` rather
/// than inside the mesh asset, so they are tracked separately on [`BatchPools`].
#[derive(PartialEq)]
struct StoredRun {
    positions: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    uv_clamps: Vec<[f32; 4]>,
    quad_flags: Vec<u32>,
    /// True when the stored mesh holds uniform `[1.0; 4]` vertex colours (the tint lives on
    /// `MeshTag`), letting steady one-colour runs skip colour-buffer fill and slice comparison.
    one_colour: bool,
}

impl StoredRun {
    /// Why [`Self::translation_from`] missed, for `WOW_UI_DIFF=1`. That gate is `Some(d)` when
    /// every vertex moved by one XY delta and all else is bit-equal (`Some(ZERO)`: unchanged); its
    /// exact float compare can only cost a rewrite, never correctness.
    fn translation_miss_reason(&self, run: &Run, run_one_colour: bool) -> &'static str {
        if self.positions.len() != run.positions.len() {
            "len"
        } else if self.uvs != run.uvs {
            "uvs"
        } else if self.uv_clamps != run.uv_clamps {
            "uv_clamps"
        } else if self.quad_flags != run.quad_flags {
            "quad_flags"
        } else if self.one_colour != run_one_colour
            || (!run_one_colour && self.colors != run.colors)
        {
            "colors"
        } else {
            "delta-nonuniform"
        }
    }

    fn translation_from(&self, run: &Run, run_one_colour: bool) -> Option<Vec2> {
        if self.positions.len() != run.positions.len()
            || self.positions.is_empty()
            || self.one_colour != run_one_colour
            || self.quad_flags != run.quad_flags
            || self.uvs != run.uvs
            || self.uv_clamps != run.uv_clamps
            || (!run_one_colour && self.colors != run.colors)
        {
            return None;
        }
        let d = Vec2::new(
            run.positions[0][0] - self.positions[0][0],
            run.positions[0][1] - self.positions[0][1],
        );
        if d == Vec2::ZERO {
            return (self.positions == run.positions).then_some(Vec2::ZERO);
        }
        self.positions
            .iter()
            .zip(&run.positions)
            .all(|(b, n)| n[0] == b[0] + d.x && n[1] == b[1] + d.y && n[2] == b[2])
            .then_some(d)
    }

    fn copy_from_run(&mut self, run: &Run, one_colour: bool) {
        self.positions.clone_from(&run.positions);
        self.uvs.clone_from(&run.uvs);
        self.uv_clamps.clone_from(&run.uv_clamps);
        self.quad_flags.clone_from(&run.quad_flags);
        self.one_colour = one_colour;
        if one_colour {
            self.colors.clear();
        } else {
            self.colors.clone_from(&run.colors);
        }
    }
}

/// A material's full identity: bound texture, `MOD` pipeline axis, and optional screen mask
/// (floats by their bits so byte-equal materials share one entry).
type MatKey = (
    AssetId<Image>,
    bool,
    Option<AssetId<Image>>,
    [u32; 4],
    bool,
);

/// The [`UiQuadMaterial::uv_clamp`] that clamps neither axis: `min > max` turns an axis off.
const UV_CLAMP_OFF: Vec4 = Vec4::new(1.0, 1.0, 0.0, 0.0);
const UV_CLAMP_OFF_ARR: [f32; 4] = [1.0, 1.0, 0.0, 0.0];

/// Despawn every pooled batch entity; mesh handles and the material cache stay, free to keep.
fn retire_batches(pools: &mut BatchPools, commands: &mut Commands) {
    pools.base.retire(commands);
    pools.overlay.retire(commands);
    pools.base_z_ranges.clear();
    pools.base_valid = false;
    pools.last_window = None;
}

/// The two asset stores [`rebuild_ui_mesh`] writes and the image-removal stream its material
/// cache hears, bundled under clippy's argument ceiling.
type RebuildStores<'w, 's> = (
    ResMut<'w, Assets<Mesh>>,
    ResMut<'w, Assets<UiQuadMaterial>>,
    MessageReader<'w, 's, AssetEvent<Image>>,
);

fn ui_mesh_frozen() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("WOW_FREEZE_UI_MESH").is_some())
}

static UI_DIFF: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var_os("WOW_UI_DIFF").is_some());

static UI_PROBE: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("WOW_UI_PROBE").as_deref() == Ok("1"));

/// A rebuild's render-side cost, phases in µs: the sort, clip, split and mesh writes that the
/// script-side `[ui-cost]` phases do not see. Its own resource, not a `UiFrameCost` field: the two
/// systems are unordered in `Update`, and whichever ran second would wipe a shared field.
#[derive(Resource, Default, Clone)]
pub(crate) struct UiMeshCost {
    pub(crate) rebuilt: bool,
    pub(crate) total: u128,
    pub(crate) sort: u128,
    pub(crate) split: u128,
    pub(crate) write: u128,
    pub(crate) quads: usize,
    pub(crate) runs: usize,
    /// Pooled meshes rewritten rather than left or panned, each re-extracted in
    /// `RenderExtractApp`; `rewrites == runs` every frame means the skip gate is defeated.
    pub(crate) rewrites: usize,
}

fn rebuild_ui_mesh(
    mut quads: ResMut<UiQuads>,
    mut commands: Commands,
    mut stores: RebuildStores,
    mut pools: Local<BatchPools>,
    white: Option<Res<UiWhiteTexture>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut mesh_cost: ResMut<UiMeshCost>,
    cost_wanted: Res<crate::ui_script::UiCostWanted>,
    widescreen: Option<Res<crate::video::Widescreen>>,
) {
    // Forget the materials of removed images first, before any early return, since a missed read
    // leaks: a cached material holds a strong image handle and, prepared, its GPU texture.
    // `Removed`, not `Unused`: this cache is itself a strong handle, so `Unused` never fires for a
    // cached image, and a producer retiring an image removes the asset explicitly.
    let mut retired: Vec<AssetId<Image>> = Vec::new();
    let mut replaced: Vec<AssetId<Image>> = Vec::new();
    for e in stores.2.read() {
        match e {
            AssetEvent::Removed { id } => retired.push(*id),
            AssetEvent::Modified { id } => replaced.push(*id),
            _ => {}
        }
    }
    if !retired.is_empty() {
        pools
            .materials
            .retain(|key, _| !retired.contains(&key.0) && !key.2.is_some_and(|m| retired.contains(&m)));
    }
    // A modified image is re-prepared into a new GPU texture, and a prepared material's bind group
    // keeps sampling the old one: mark each material over it modified, so it is re-prepared too.
    // The image's event reaches this read a frame after its own re-preparation was extracted, so
    // the new texture is in place when the material's turn comes.
    if !replaced.is_empty() {
        let over: Vec<AssetId<UiQuadMaterial>> = pools
            .materials
            .iter()
            .filter(|(key, _)| {
                replaced.contains(&key.0) || key.2.is_some_and(|m| replaced.contains(&m))
            })
            .map(|(_, handle)| handle.id())
            .collect();
        for id in over {
            stores.1.get_mut(id);
        }
    }
    // The meter is off unless asked (the hover recorder, `WOW_UI_COST=1`): one bool test.
    let cost_on = cost_wanted.0 || crate::ui_script::extract::ui_cost_enabled();
    *mesh_cost = UiMeshCost::default();
    let t_rebuild = cost_on.then(std::time::Instant::now);
    let mut t_mark = t_rebuild;
    let mut lap = move || -> u128 {
        if !cost_on {
            return 0;
        }
        t_mark
            .replace(std::time::Instant::now())
            .map_or(0, |t| t.elapsed().as_micros())
    };
    let (meshes, materials) = (&mut stores.0, &mut stores.1);
    let pools = &mut *pools;
    let q = quads.as_mut();
    if !q.dirty && q.overlays == q.last_overlays {
        return;
    }
    // `WOW_UI_DIFF=1`: names what re-triggered the rebuild, the base lane's dirty flag or the
    // first differing overlay quad.
    if *UI_DIFF {
        if q.dirty {
            eprintln!("[ui-diff] BASE lane dirty");
        } else {
            let i = q
                .overlays
                .iter()
                .zip(&q.last_overlays)
                .position(|(a, b)| a != b);
            match i {
                Some(i) => {
                    let (a, b) = (&q.overlays[i], &q.last_overlays[i]);
                    eprintln!(
                        "[ui-diff] overlay {i}/{} differs: tex={:?} rect {:?} -> {:?} uv_changed={} color_changed={}",
                        q.overlays.len(),
                        a.texture.as_ref().and_then(|t| t.path()),
                        b.rect,
                        a.rect,
                        a.uv != b.uv,
                        a.color != b.color,
                    );
                }
                None => eprintln!(
                    "[ui-diff] overlay COUNT changed: {} -> {}",
                    q.last_overlays.len(),
                    q.overlays.len()
                ),
            }
        }
    }
    let base_dirty = q.dirty;
    q.dirty = false;
    q.last_overlays.clone_from(&q.overlays);

    let (Ok(window), Some(white)) = (windows.single(), white) else {
        // No window, or the white texture not built yet: nothing to draw, and the flag stays
        // cleared rather than spinning.
        retire_batches(pools, &mut commands);
        return;
    };
    let lanes_empty = q.quads.is_empty() && q.overlays.is_empty();
    if lanes_empty {
        retire_batches(pools, &mut commands);
        q.dirty = false;
        q.last_overlays.clone_from(&q.overlays);
        return;
    }

    // Interface px (y-down, top-left origin) to the camera's world space (y-up, centred): the
    // default `OrthographicProjection`, one unit per logical px, after the stretch across the
    // window a 4:3 interface takes with `widescreen` 0 ([`crate::ui_script::UiScreen`]).
    let stretch = crate::ui_script::UiScreen::of_window(window, widescreen.as_deref()).stretch;
    let scale = window.scale_factor();
    let window_key = [
        window.width().to_bits(),
        window.height().to_bits(),
        scale.to_bits(),
        stretch.to_bits(),
    ];
    let (half_w, half_h) = (window.width() * 0.5, window.height() * 0.5);
    let inv_cell_x = 16.0 * stretch / window.width().max(1.0);
    let inv_cell_y = 16.0 / window.height().max(1.0);
    let to_world = move |p: Vec2| Vec2::new(p.x * stretch - half_w, half_h - p.y);
    let white_id = white.0.id();
    let one_tex = one_texture_probe();

    // The material key set is unbounded (a resize moves every mask rect), so reset past a
    // high-water mark well above a full addon UI's unique texture/flag count; live batches keep
    // their materials through their own handles, which re-enter on the next miss.
    if pools.materials.len() > 4096 {
        pools.materials.clear();
    }

    let need_base = base_dirty || !pools.base_valid || pools.last_window != Some(window_key);
    let base_sorted = if need_base {
        let s = q.quads.windows(2).all(|w| w[0].z_key <= w[1].z_key);
        pools.base_sorted = s;
        s
    } else {
        pools.base_sorted
    };
    let n_sorted = q.quads.len() + q.overlays.len();

    // Sort only the small overlay slice when base is already sorted.
    pools.overlay_order.clear();
    if base_sorted && !q.overlays.is_empty() {
        pools.overlay_order.extend(0..q.overlays.len());
        if !q.overlays.windows(2).all(|w| w[0].z_key <= w[1].z_key) {
            pools
                .overlay_order
                .sort_by_key(|&i| q.overlays[i].z_key);
        }
    }

    // Helper to append one clipped quad into a run buffer. Per-quad shader flags and UV clamp live
    // on vertices, solid quads merge into any compatible open run (and solid-only runs adopt the
    // first textured quad), and non-overlapping quads can merge into an earlier compatible run up
    // to `barrier_run` (last 32 runs) without violating painter's order.
    // Returns `Some(run_idx)` when the quad was not clipped away.
    let push_into_runs = |run_scratch: &mut Vec<Run>,
                          run_len: &mut usize,
                          barrier_run: &mut usize,
                          q: &UiQuad,
                          force_new_run: bool|
     -> Option<usize> {
        let plain = if q.corners.is_none() {
            match q.clip {
                Some(clip) => match clip_quad(q.rect, q.uv, q.vertex_colors(), clip) {
                    Some(clipped) => Some(clipped),
                    None => return None,
                },
                None => Some((q.rect, q.uv, q.vertex_colors())),
            }
        } else {
            None
        };
        let bbox = match (q.corners, &plain) {
            (Some(c), _) => {
                let min_x = c[0].x.min(c[1].x).min(c[2].x).min(c[3].x);
                let min_y = c[0].y.min(c[1].y).min(c[2].y).min(c[3].y);
                let max_x = c[0].x.max(c[1].x).max(c[2].x).max(c[3].x);
                let max_y = c[0].y.max(c[1].y).max(c[2].y).max(c[3].y);
                Rect::new(min_x, min_y, max_x, max_y)
            }
            (None, Some((rect, _, _))) if q.rotation == 0.0 => *rect,
            (None, Some((rect, _, _))) => {
                let center = (rect.min + rect.max) * 0.5;
                let half_diag = ((rect.max - rect.min) * 0.5).length();
                Rect::from_center_half_size(center, Vec2::splat(half_diag))
            }
            (None, None) => unreachable!("plain is Some when corners is None"),
        };
        let q_tiles = tile_mask_for_rect(bbox, inv_cell_x, inv_cell_y);
        if force_new_run {
            *barrier_run = *run_len;
        }
        let q_solid = q.texture.is_none();
        let tex_id = q.texture.as_ref().map_or(white_id, Handle::id);
        let q_modulate = q.blend == BlendMode::Mod;
        let search_lo = (*barrier_run).max(run_len.saturating_sub(32));
        let mut chosen: Option<usize> = None;
        for k in (search_lo..*run_len).rev() {
            let r = &run_scratch[k];
            let compatible = r.modulate == q_modulate
                && r.mask == q.mask
                && (one_tex || q_solid || r.texture_is_solid || r.texture.id() == tex_id);
            if compatible {
                chosen = Some(k);
                break;
            }
            if tiles_overlap(q_tiles, r.tile_mask) {
                break;
            }
        }
        let run_idx = if let Some(k) = chosen {
            let r = &mut run_scratch[k];
            if !q_solid && r.texture_is_solid && !one_tex {
                r.texture = q.texture.clone().unwrap();
                r.texture_is_solid = false;
            }
            tiles_union(&mut r.tile_mask, q_tiles);
            k
        } else {
            let k = *run_len;
            if k < run_scratch.len() {
                run_scratch[k].reset_for(q, &white.0, tex_id, q_tiles);
            } else {
                let texture = q.texture.clone().unwrap_or_else(|| white.0.clone());
                run_scratch.push(Run::new(texture, q, q_tiles));
            }
            *run_len += 1;
            k
        };
        let run = &mut run_scratch[run_idx];
        let uv_clamp = q.uv_clamp.unwrap_or(UV_CLAMP_OFF_ARR);
        let flags = pack_quad_flags(q);
        match (q.corners, plain) {
            (Some(c), _) => {
                let [tl, tr, br, bl] = q.uv.corners;
                run.push_corners(
                    [
                        (c[0], Vec2::from(tl)),
                        (c[1], Vec2::from(tr)),
                        (c[2], Vec2::from(br)),
                        (c[3], Vec2::from(bl)),
                    ],
                    q.vertex_colors(),
                    uv_clamp,
                    flags,
                    to_world,
                );
            }
            (None, Some((rect, uv, colors))) => {
                run.push_quad(rect, uv, colors, q.rotation, uv_clamp, flags, to_world);
            }
            (None, None) => unreachable!("plain is Some when corners is None"),
        }
        Some(run_idx)
    };

    // Split-pool fast path: when `q.quads` is sorted, base and overlay lanes commit into disjoint
    // pools. Base runs break at any overlay `z_key` boundary so no overlay ever straddles a base
    // run's `[z_min, z_max]`, letting overlay-only frames (minimap pan, combat text, portrait
    // update) skip the ~4,000-quad base lane completely.
    if base_sorted && !one_tex && !*UI_PROBE {
        let us_sort = lap();
        let mut need_base = need_base;
        // If base is cached and a new overlay falls inside an existing base run's `[z_min, z_max]`,
        // re-split base once with the updated overlay boundaries instead of abandoning split mode.
        if !need_base && !q.overlays.is_empty() {
            let b_len = pools.base_z_ranges.len();
            let straddles = pools.overlay_order.iter().any(|&idx| {
                let oz = q.overlays[idx].z_key;
                let s = pools.base_z_ranges.partition_point(|&(_, z_max)| z_max <= oz);
                s < b_len && oz >= pools.base_z_ranges[s].0
            });
            if straddles {
                need_base = true;
            }
        }
        let mut base_run_len = pools.base_z_ranges.len();
        if need_base {
            base_run_len = 0;
            let mut base_barrier = 0usize;
            pools.base_z_ranges.clear();
            let mut oi = 0usize;
            let o_len = pools.overlay_order.len();
            for quad in &q.quads {
                // Break the base run whenever a sorted overlay lies in `[prev_z_max, quad.z_key)`,
                // matching the merged tie-break `bq.z_key <= oq.z_key`. Advance `oi` past
                // `quad.z_key` only if `quad` is not clipped away.
                let mut force_new = false;
                if let Some(&(_, prev_z_max)) = pools.base_z_ranges.last() {
                    while oi < o_len && q.overlays[pools.overlay_order[oi]].z_key < prev_z_max {
                        oi += 1;
                    }
                    if oi < o_len && q.overlays[pools.overlay_order[oi]].z_key < quad.z_key {
                        force_new = true;
                    }
                }
                let before = base_run_len;
                if let Some(chosen) = push_into_runs(
                    &mut pools.base.run_scratch,
                    &mut base_run_len,
                    &mut base_barrier,
                    quad,
                    force_new,
                ) {
                    if force_new {
                        while oi < o_len && q.overlays[pools.overlay_order[oi]].z_key < quad.z_key {
                            oi += 1;
                        }
                    }
                    if base_run_len > before {
                        pools.base_z_ranges.push((quad.z_key, quad.z_key));
                    } else {
                        for range in &mut pools.base_z_ranges[chosen..base_run_len] {
                            range.1 = range.1.max(quad.z_key);
                        }
                    }
                }
            }
        }
        let b_len = pools.base_z_ranges.len();
        debug_assert!(
            q.overlays.is_empty()
                || !pools.overlay_order.iter().any(|&idx| {
                    let oz = q.overlays[idx].z_key;
                    let s = pools.base_z_ranges.partition_point(|&(_, z_max)| z_max <= oz);
                    s < b_len && oz >= pools.base_z_ranges[s].0
                }),
            "base runs must not be straddled by any overlay after overlay-boundary splitting"
        );
        let mut overlay_run_len = 0usize;
        let mut overlay_barrier = 0usize;
        pools.overlay_run_slots.clear();
        let mut prev_slot = usize::MAX;
        for &idx in &pools.overlay_order {
            let quad = &q.overlays[idx];
            let slot = pools
                .base_z_ranges
                .partition_point(|&(_, z_max)| z_max <= quad.z_key);
            let force_new = slot != prev_slot;
            let before = overlay_run_len;
            if push_into_runs(
                &mut pools.overlay.run_scratch,
                &mut overlay_run_len,
                &mut overlay_barrier,
                quad,
                force_new,
            )
            .is_some()
                && overlay_run_len > before
            {
                pools.overlay_run_slots.push(slot);
                prev_slot = slot;
            }
        }
        let us_split = lap();
        let base_step = if need_base {
            let step = if b_len <= 3000 {
                0.25
            } else {
                880.0 / ((b_len + 1) as f32)
            };
            pools.base_z_step = step;
            step
        } else {
            pools.base_z_step
        };
        let (base_used, base_rewrites) = if need_base {
            let res = pools.base.commit_runs(
                base_run_len,
                |i| -440.0 + (i as f32) * base_step,
                scale,
                stretch,
                &mut commands,
                meshes,
                materials,
                &mut pools.materials,
            );
            pools.base_valid = true;
            pools.last_window = Some(window_key);
            res
        } else {
            (pools.base.entities.len(), 0)
        };
        // Assign strictly monotonic z values to overlay runs inside each inter-base gap.
        pools.overlay_run_z.clear();
        pools.overlay_run_z.resize(overlay_run_len, 0.0);
        let mut gi = 0usize;
        while gi < overlay_run_len {
            let slot = pools.overlay_run_slots[gi];
            let mut gj = gi + 1;
            while gj < overlay_run_len && pools.overlay_run_slots[gj] == slot {
                gj += 1;
            }
            let count = (gj - gi) as f32;
            let z_lo = if slot == 0 {
                -450.0
            } else {
                -440.0 + ((slot - 1) as f32) * base_step
            };
            let z_hi = if slot == b_len {
                450.0
            } else {
                -440.0 + (slot as f32) * base_step
            };
            let span = z_hi - z_lo;
            for k in 0..(gj - gi) {
                pools.overlay_run_z[gi + k] = z_lo + span * ((k as f32 + 1.0) / (count + 1.0));
            }
            gi = gj;
        }
        let (overlay_used, overlay_rewrites) = pools.overlay.commit_runs(
            overlay_run_len,
            |i| pools.overlay_run_z[i],
            scale,
            stretch,
            &mut commands,
            meshes,
            materials,
            &mut pools.materials,
        );
        if cost_on {
            let us_write = lap();
            *mesh_cost = UiMeshCost {
                rebuilt: true,
                total: t_rebuild.map_or(0, |t| t.elapsed().as_micros()),
                sort: us_sort,
                split: us_split,
                write: us_write,
                quads: if need_base { n_sorted } else { q.overlays.len() },
                runs: base_used + overlay_used,
                rewrites: base_rewrites + overlay_rewrites,
            };
        }
        return;
    }

    // Merged fallback (`!base_sorted`, an overlay straddles a base run's z-interval, or probe on):
    // retire the separate overlay pool and build both lanes together into `pools.base`.
    pools.overlay.retire(&mut commands);
    pools.base_valid = false;
    pools.base_z_ranges.clear();
    const OVERLAY_TAG: u32 = 1 << 31;
    if !base_sorted {
        pools.merge_order.clear();
        let cap = pools.merge_order.capacity();
        pools.merge_order.reserve(n_sorted.saturating_sub(cap));
        for (i, quad) in q.quads.iter().enumerate() {
            pools.merge_order.push((quad.z_key, i as u32));
        }
        for (i, quad) in q.overlays.iter().enumerate() {
            pools.merge_order.push((quad.z_key, (i as u32) | OVERLAY_TAG));
        }
        pools.merge_order.sort_by_key(|&(z, _)| z);
    }
    let us_sort = lap();

    // `WOW_UI_PROBE=1`: every quad's screen rect on each rebuild; the last block is current.
    if *UI_PROBE {
        info!(
            "ui probe: window {}x{} logical",
            window.width(),
            window.height()
        );
        let probe_quad = |q: &UiQuad| {
            info!(
                "ui probe: [{:.0},{:.0} {:.0}x{:.0}] tex={} z={:x}",
                q.rect.min.x,
                q.rect.min.y,
                q.rect.width(),
                q.rect.height(),
                q.texture.as_ref().map_or_else(
                    || "-".into(),
                    |h| {
                        h.path()
                            .map_or_else(|| format!("{:?}", h.id()), |p| p.to_string())
                    }
                ),
                q.z_key
            );
        };
        if base_sorted && q.overlays.is_empty() {
            for quad in &q.quads {
                probe_quad(quad);
            }
        } else if base_sorted {
            let (mut bi, mut oi) = (0usize, 0usize);
            while bi < q.quads.len() && oi < pools.overlay_order.len() {
                let bq = &q.quads[bi];
                let oq = &q.overlays[pools.overlay_order[oi]];
                if bq.z_key <= oq.z_key {
                    probe_quad(bq);
                    bi += 1;
                } else {
                    probe_quad(oq);
                    oi += 1;
                }
            }
            for quad in &q.quads[bi..] {
                probe_quad(quad);
            }
            for &idx in &pools.overlay_order[oi..] {
                probe_quad(&q.overlays[idx]);
            }
        } else {
            for &(_, tag) in &pools.merge_order {
                let quad = if tag & OVERLAY_TAG != 0 {
                    &q.overlays[(tag & !OVERLAY_TAG) as usize]
                } else {
                    &q.quads[tag as usize]
                };
                probe_quad(quad);
            }
        }
    }

    // Split into runs, clipping each quad on the way in; a quad clipped to nothing is never pushed
    // and does not break a run.
    let mut run_len = 0usize;
    let mut barrier_run = 0usize;
    if base_sorted && q.overlays.is_empty() {
        for quad in &q.quads {
            push_into_runs(
                &mut pools.base.run_scratch,
                &mut run_len,
                &mut barrier_run,
                quad,
                false,
            );
        }
    } else if base_sorted {
        let (mut bi, mut oi) = (0usize, 0usize);
        while bi < q.quads.len() && oi < pools.overlay_order.len() {
            let bq = &q.quads[bi];
            let oq = &q.overlays[pools.overlay_order[oi]];
            if bq.z_key <= oq.z_key {
                push_into_runs(
                    &mut pools.base.run_scratch,
                    &mut run_len,
                    &mut barrier_run,
                    bq,
                    false,
                );
                bi += 1;
            } else {
                push_into_runs(
                    &mut pools.base.run_scratch,
                    &mut run_len,
                    &mut barrier_run,
                    oq,
                    false,
                );
                oi += 1;
            }
        }
        for quad in &q.quads[bi..] {
            push_into_runs(
                &mut pools.base.run_scratch,
                &mut run_len,
                &mut barrier_run,
                quad,
                false,
            );
        }
        for &idx in &pools.overlay_order[oi..] {
            push_into_runs(
                &mut pools.base.run_scratch,
                &mut run_len,
                &mut barrier_run,
                &q.overlays[idx],
                false,
            );
        }
    } else {
        for &(_, tag) in pools.merge_order.iter() {
            let quad = if tag & OVERLAY_TAG != 0 {
                &q.overlays[(tag & !OVERLAY_TAG) as usize]
            } else {
                &q.quads[tag as usize]
            };
            push_into_runs(
                &mut pools.base.run_scratch,
                &mut run_len,
                &mut barrier_run,
                quad,
                false,
            );
        }
    }

    let us_split = lap();
    let z_step = if run_len <= 9000 {
        0.1
    } else {
        900.0 / (run_len as f32)
    };
    let (used, n_rewrites) = pools.base.commit_runs(
        run_len,
        |i| -450.0 + (i as f32) * z_step,
        scale,
        stretch,
        &mut commands,
        meshes,
        materials,
        &mut pools.materials,
    );
    if cost_on {
        let us_write = lap();
        *mesh_cost = UiMeshCost {
            rebuilt: true,
            total: t_rebuild.map_or(0, |t| t.elapsed().as_micros()),
            sort: us_sort,
            split: us_split,
            write: us_write,
            quads: n_sorted,
            runs: used,
            rewrites: n_rewrites,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rebuild in isolation: real resources, no renderer.
    fn rebuild_app() -> App {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, bevy::asset::AssetPlugin::default()))
            .init_asset::<Mesh>()
            .init_asset::<UiQuadMaterial>()
            // The pass binds images and hears their removal, so the harness needs the Image asset.
            .init_asset::<Image>()
            .init_resource::<UiQuads>()
            .init_resource::<UiMeshCost>()
            .init_resource::<crate::ui_script::UiCostWanted>()
            .insert_resource(UiWhiteTexture(Handle::default()))
            .add_systems(Update, rebuild_ui_mesh);
        app.world_mut().spawn((Window::default(), PrimaryWindow));
        let mut quads = app.world_mut().resource_mut::<UiQuads>();
        quads.quads.push(UiQuad {
            rect: Rect::new(0.0, 0.0, 64.0, 64.0),
            ..default()
        });
        quads.dirty = true;
        app
    }

    /// The WorldFrame's region mirrored ÷G44/÷G48 (`0x483970`) is the viewport, inclusive. The
    /// last row is a measured unit two thirds of a screen below the bottom edge.
    #[test]
    fn the_accept_region_is_the_viewport_inclusive() {
        let vp = Vec2::new(1440.0, 810.0);
        assert!(accepts(Vec2::new(720.0, 405.0), vp));
        assert!(accepts(Vec2::ZERO, vp), "the corner is in view");
        assert!(accepts(vp, vp), "so is the far corner");
        for out in [
            Vec2::new(-0.5, 405.0),
            Vec2::new(1440.5, 405.0),
            Vec2::new(720.0, -0.5),
            Vec2::new(720.0, 810.5),
            Vec2::new(1409.0, 1332.0),
        ] {
            assert!(!accepts(out, vp), "{out:?} is not on screen");
        }
    }

    fn batches(app: &mut App) -> usize {
        app.world_mut()
            .query_filtered::<(), With<UiQuadBatch>>()
            .iter(app.world())
            .count()
    }

    /// The cache's strong handle would otherwise pin the image and its GPU texture for good.
    #[test]
    fn a_removed_image_does_not_keep_its_material_alive() {
        let mut app = rebuild_app();
        let art = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::new_fill(
                Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                TextureDimension::D2,
                &[255; 4],
                TextureFormat::Rgba8Unorm,
                RenderAssetUsages::default(),
            ));
        let art_id = art.id();
        {
            let mut q = app.world_mut().resource_mut::<UiQuads>();
            q.quads.push(UiQuad {
                rect: Rect::new(0.0, 0.0, 32.0, 32.0),
                texture: Some(art.clone()),
                ..default()
            });
            q.dirty = true;
        }
        app.update();
        assert!(
            names_image(&app, art_id),
            "the textured quad must have produced a material naming that image"
        );

        // Drop every quad that names it, then remove the asset: only the cache still holds it.
        drop(art);
        {
            let mut q = app.world_mut().resource_mut::<UiQuads>();
            q.quads.retain(|quad| quad.texture.is_none());
            q.dirty = true;
        }
        app.world_mut()
            .resource_mut::<Assets<Image>>()
            .remove(art_id);
        // Three one-frame lags: `Removed` is written in `PostUpdate` and read in `Update`, the
        // retired batch's handle drops at that frame's command flush, and `track_assets` reclaims
        // it the next `PreUpdate`.
        for _ in 0..4 {
            app.update();
        }

        assert!(
            !names_image(&app, art_id),
            "a material for a removed image is dead weight: it pins the image AND the GPU \
             texture behind its prepared bind group for as long as the cache holds the key"
        );
    }

    /// A resized render target (the glue scene's, on a world round trip or a window resize) is a
    /// new GPU texture: a material bound to the old one would show its last frame, frozen, for as
    /// long as the cache keeps it. The material over the image is marked modified, and only it.
    #[test]
    fn a_modified_image_re_prepares_the_materials_over_it() {
        let mut app = rebuild_app();
        let new_image = |px: u8| {
            Image::new_fill(
                Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                TextureDimension::D2,
                &[px; 4],
                TextureFormat::Rgba8Unorm,
                RenderAssetUsages::default(),
            )
        };
        let (target, other) = {
            let mut images = app.world_mut().resource_mut::<Assets<Image>>();
            (images.add(new_image(0)), images.add(new_image(255)))
        };
        {
            let mut q = app.world_mut().resource_mut::<UiQuads>();
            for (texture, x) in [(&target, 0.0), (&other, 40.0)] {
                q.quads.push(UiQuad {
                    rect: Rect::new(x, 0.0, x + 32.0, 32.0),
                    texture: Some(texture.clone()),
                    ..default()
                });
            }
            q.dirty = true;
        }
        app.update();
        let material_of = |app: &App, image: AssetId<Image>| {
            app.world()
                .resource::<Assets<UiQuadMaterial>>()
                .iter()
                .find(|(_, m)| m.texture.as_ref().is_some_and(|t| t.id() == image))
                .map(|(id, _)| id)
                .expect("the quad's material")
        };
        let (on_target, on_other) = (
            material_of(&app, target.id()),
            material_of(&app, other.id()),
        );
        let mut cursor = bevy::ecs::message::MessageCursor::<AssetEvent<UiQuadMaterial>>::default();
        let mut modified = |app: &App| {
            cursor
                .read(
                    app.world()
                        .resource::<Messages<AssetEvent<UiQuadMaterial>>>(),
                )
                .filter_map(|e| match e {
                    AssetEvent::Modified { id } => Some(*id),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        app.update();
        assert!(modified(&app).is_empty(), "nothing changed yet");

        // The resize, as `resize_target` makes it; the quads stay as they were.
        app.world_mut()
            .resource_mut::<Assets<Image>>()
            .get_mut(&target)
            .expect("the target")
            .resize(Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            });
        for _ in 0..3 {
            app.update();
        }
        let got = modified(&app);
        assert!(
            got.contains(&on_target),
            "the material over the resized image must be re-prepared: {got:?}"
        );
        assert!(
            !got.contains(&on_other),
            "a material over another image is left alone"
        );
    }

    /// Does any live `UiQuadMaterial` still name this image?
    fn names_image(app: &App, id: AssetId<Image>) -> bool {
        app.world()
            .resource::<Assets<UiQuadMaterial>>()
            .iter()
            .any(|(_, m)| m.texture.as_ref().is_some_and(|t| t.id() == id))
    }

    /// Desaturation is packed per vertex in [`ATTRIBUTE_UI_QUAD_FLAGS`]: adjacent desaturated and
    /// full-colour quads share one run and material while carrying distinct vertex flags.
    #[test]
    fn desaturation_packs_per_vertex_in_one_run() {
        let mut app = rebuild_app();
        let mut quads = app.world_mut().resource_mut::<UiQuads>();
        quads.quads.push(UiQuad {
            rect: Rect::new(64.0, 0.0, 128.0, 64.0),
            z_key: 1,
            desaturated: true,
            ..default()
        });
        quads.dirty = true;
        app.update();
        assert_eq!(
            batches(&mut app),
            1,
            "desaturated and full-colour quads share one premultiplied run"
        );
        let mesh_handle = app
            .world_mut()
            .query_filtered::<&Mesh2d, With<UiQuadBatch>>()
            .single(app.world())
            .expect("one batch")
            .0
            .clone();
        let mesh = app
            .world()
            .resource::<Assets<Mesh>>()
            .get(&mesh_handle)
            .expect("the pooled mesh");
        let Some(bevy::mesh::VertexAttributeValues::Uint32(flags)) =
            mesh.attribute(ATTRIBUTE_UI_QUAD_FLAGS)
        else {
            panic!("the run carries packed Uint32 quad flags");
        };
        assert_eq!(flags.len(), 8);
        assert!(flags[..4].iter().all(|f| f & FLAG_DESATURATED == 0));
        assert!(flags[4..].iter().all(|f| f & FLAG_DESATURATED != 0));
    }

    /// A minimap tile's mask modulates colour as well as alpha (stage 1 at combine preset 1,
    /// `0x4eae83`), so the mask's RGB reaches the material as its own uniform: a tile and the
    /// interior blit under one mask cannot share a run.
    #[test]
    fn a_colour_modulating_mask_splits_the_run_and_lands_on_the_material() {
        let mut app = rebuild_app();
        let texture: Handle<Image> =
            bevy::asset::uuid_handle!("d0000000-0000-4000-8000-0000000000c1");
        let mask = |modulate_rgb| UiQuadMask {
            texture: texture.clone(),
            rect: Rect::new(0.0, 0.0, 128.0, 64.0),
            modulate_rgb,
        };
        let mut quads = app.world_mut().resource_mut::<UiQuads>();
        quads.quads.push(UiQuad {
            rect: Rect::new(0.0, 0.0, 64.0, 64.0),
            z_key: 1,
            mask: Some(mask(true)),
            ..default()
        });
        quads.quads.push(UiQuad {
            rect: Rect::new(64.0, 0.0, 128.0, 64.0),
            z_key: 2,
            mask: Some(mask(false)),
            ..default()
        });
        quads.dirty = true;
        app.update();
        let mut flags: Vec<u32> = app
            .world_mut()
            .resource::<Assets<UiQuadMaterial>>()
            .iter()
            .filter(|(_, m)| m.mask.is_some())
            .map(|(_, m)| m.mask_rgb)
            .collect();
        flags.sort_unstable();
        assert_eq!(
            flags,
            vec![0, 1],
            "one masked run modulates colour, one does not"
        );
    }

    /// `DISABLE`, `ALPHAKEY`, `BLEND` and `ADD` share the premultiplied pipeline and pack their
    /// EGxBlend mode per vertex in [`ATTRIBUTE_UI_QUAD_FLAGS`]; `MOD` splits into its own run and
    /// keys the `DestColor/Zero` multiply pipeline (`0x80a1fc[4] = 9`, `0x80a228[4] = 1`).
    #[test]
    fn premul_blends_pack_per_vertex_and_mod_keys_the_multiply_pipeline() {
        use bevy::render::render_resource::{
            ColorTargetState, ColorWrites, FragmentState, RenderPipelineDescriptor,
        };
        let mut app = rebuild_app();
        let mut quads = app.world_mut().resource_mut::<UiQuads>();
        for (i, blend) in [
            BlendMode::Disable,
            BlendMode::AlphaKey,
            BlendMode::Add,
            BlendMode::Mod,
        ]
        .into_iter()
        .enumerate()
        {
            let x = 64.0 * (i as f32 + 1.0);
            quads.quads.push(UiQuad {
                rect: Rect::new(x, 0.0, x + 64.0, 64.0),
                z_key: i as u128 + 1,
                blend,
                ..default()
            });
        }
        quads.dirty = true;
        app.update();
        assert_eq!(
            batches(&mut app),
            2,
            "one premultiplied run for DISABLE/ALPHAKEY/BLEND/ADD, one multiply run for MOD"
        );
        let mut mod_keys: Vec<bool> = app
            .world_mut()
            .resource::<Assets<UiQuadMaterial>>()
            .iter()
            .map(|(_, m)| UiQuadKey::from(m).modulate)
            .collect();
        mod_keys.sort_unstable();
        assert_eq!(
            mod_keys,
            vec![false, true],
            "premultiplied and MOD alone key the two pipelines"
        );
        let mut seen_blends = Vec::new();
        for mesh_handle in app
            .world_mut()
            .query_filtered::<&Mesh2d, With<UiQuadBatch>>()
            .iter(app.world())
            .map(|m| m.0.clone())
            .collect::<Vec<_>>()
        {
            let mesh = app
                .world()
                .resource::<Assets<Mesh>>()
                .get(&mesh_handle)
                .unwrap();
            let Some(bevy::mesh::VertexAttributeValues::Uint32(flags)) =
                mesh.attribute(ATTRIBUTE_UI_QUAD_FLAGS)
            else {
                panic!("missing quad flags");
            };
            for chunk in flags.chunks_exact(4) {
                seen_blends.push(chunk[0] & 0x7);
            }
        }
        seen_blends.sort_unstable();
        assert_eq!(seen_blends, vec![0, 1, 2, 3, 4]);

        let blend_of = |modulate: bool| {
            let mut descriptor = RenderPipelineDescriptor {
                fragment: Some(FragmentState {
                    targets: vec![Some(ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: ColorWrites::ALL,
                    })],
                    ..default()
                }),
                ..default()
            };
            let layout = tile_quad_mesh()
                .get_mesh_vertex_buffer_layout(&mut bevy::mesh::MeshVertexBufferLayouts::default());
            UiQuadMaterial::specialize(
                &mut descriptor,
                &layout,
                Material2dKey {
                    mesh_key: bevy::sprite_render::Mesh2dPipelineKey::empty(),
                    bind_group_data: UiQuadKey { modulate },
                },
            )
            .unwrap();
            descriptor.fragment.unwrap().targets[0]
                .clone()
                .unwrap()
                .blend
                .unwrap()
        };
        let component = |src_factor, dst_factor| BlendComponent {
            src_factor,
            dst_factor,
            operation: BlendOperation::Add,
        };
        assert_eq!(
            blend_of(true),
            BlendState {
                color: component(BlendFactor::Dst, BlendFactor::Zero),
                alpha: component(BlendFactor::Zero, BlendFactor::One),
            },
            "MOD multiplies the target"
        );
        let premultiplied = component(BlendFactor::One, BlendFactor::OneMinusSrcAlpha);
        assert_eq!(
            blend_of(false),
            BlendState {
                color: premultiplied,
                alpha: premultiplied,
            }
        );
    }

    /// `SetVertexColor` quantises `×255 + 0.5` into one byte per channel (`0x79abd0`).
    #[test]
    fn tint_tag_is_the_reference_byte_colour_complemented() {
        assert_eq!(tint_tag([1.0; 4]), 0, "white is the untagged default");
        assert_eq!(
            tint_tag([0.0; 4]),
            u32::MAX,
            "transparent black is a real colour, not a missing tag"
        );
        // Gold at half alpha: 255, 224 (224.9 truncated), 64 (64.25), 128 (128.0), r in the low
        // byte as `unpack4x8unorm` reads it.
        assert_eq!(
            tint_tag([1.0, 0.88, 0.25, 0.5]),
            !(255 | 224 << 8 | 64 << 16 | 128 << 24)
        );
        assert_eq!(
            tint_tag([2.0, -1.0, 0.5, 1.0]),
            !(255 | 128 << 16 | 255 << 24),
            "clamped to [0, 1] first, as the Lua binding clamps"
        );
    }

    /// A colour pulse (the stock PlayerFrame status glow, every frame at rest) must leave the
    /// `WOW_UI_COST=1` material-event count at zero: no mesh write, no material write.
    #[test]
    fn a_colour_pulse_writes_the_tag_and_neither_asset() {
        let mut app = rebuild_app();
        // The meter is off unless asked, and this test reads `rewrites`.
        app.world_mut()
            .resource_mut::<crate::ui_script::UiCostWanted>()
            .0 = true;
        app.update();
        assert_eq!(batches(&mut app), 1);
        // A cursor, not the current buffer: `TimePlugin` swaps message buffers only after a fixed
        // step (`signal_message_update_system`), and this harness ticks faster, so frame 1's
        // events are still current on frame 2.
        let mut cursor = bevy::ecs::message::MessageCursor::<AssetEvent<UiQuadMaterial>>::default();
        let mut material_events = |app: &App| {
            let (mut added, mut modified) = (0, 0);
            for e in cursor.read(
                app.world()
                    .resource::<Messages<AssetEvent<UiQuadMaterial>>>(),
            ) {
                match e {
                    AssetEvent::Added { .. } => added += 1,
                    AssetEvent::Modified { .. } => modified += 1,
                    _ => {}
                }
            }
            (added, modified)
        };
        assert_eq!(
            material_events(&app),
            (1, 0),
            "the first frame builds the run's one material (and this harness hears it)"
        );
        let (batch, tag0) = app
            .world_mut()
            .query_filtered::<(Entity, &MeshTag), With<UiQuadBatch>>()
            .single(app.world())
            .expect("one batch");
        assert_eq!(
            **tag0,
            tint_tag([1.0; 4]),
            "a white quad carries the white tag"
        );

        let gold = [1.0, 0.88, 0.25, 0.5];
        {
            let mut q = app.world_mut().resource_mut::<UiQuads>();
            q.quads[0].color = gold;
            q.dirty = true;
        }
        app.update();

        let cost = app.world().resource::<UiMeshCost>();
        assert!(cost.rebuilt, "the dirty flag ran the rebuild");
        assert_eq!(
            cost.rewrites, 0,
            "no pooled mesh was rewritten for a colour"
        );
        assert_eq!(
            material_events(&app),
            (0, 0),
            "no material was built or rebuilt for a colour — a colour is a tag, not a material"
        );
        assert_eq!(
            app.world().resource::<Assets<UiQuadMaterial>>().len(),
            1,
            "still the one material: colour is not part of its identity"
        );
        let tag = app
            .world()
            .get::<MeshTag>(batch)
            .expect("the batch keeps its tag");
        assert_eq!(**tag, tint_tag(gold), "the colour went to the instance tag");
        let mesh_handle = app.world().get::<Mesh2d>(batch).expect("the batch's mesh");
        let mesh = app
            .world()
            .resource::<Assets<Mesh>>()
            .get(&mesh_handle.0)
            .expect("the pooled mesh");
        let Some(bevy::mesh::VertexAttributeValues::Float32x4(colors)) =
            mesh.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("the run's vertex colours are Float32x4");
        };
        assert!(
            colors.iter().all(|c| *c == [1.0; 4]),
            "the vertices stay white: the colour is the tag's, not the mesh's"
        );
    }

    // PlayerFrameTexture's `<TexCoords left="1.0" right="0.09375">` (`PlayerFrame.xml:56`) must
    // reach the vertex buffer mirrored; a normalizing `Rect` would un-mirror the ring.
    #[test]
    fn mirrored_tex_coords_emit_unnormalized_corners() {
        // `[left, right, top, bottom]` as the extract hands them over.
        let uv = UvRect::from_tex_coords([1.0, 0.09375, 0.0, 0.78125]);
        let [tl, tr, br, bl] = uv.corners;
        assert!(
            tl[0] > tr[0],
            "mirror preserved: TL.u {} > TR.u {}",
            tl[0],
            tr[0]
        );
        assert_eq!(tl, [1.0, 0.0]);
        assert_eq!(tr, [0.09375, 0.0]);
        assert_eq!(br, [0.09375, 0.78125]);
        assert_eq!(bl, [1.0, 0.78125]);
    }

    #[test]
    fn clip_preserves_mirrored_uv() {
        let uv = UvRect::from_tex_coords([1.0, 0.09375, 0.0, 0.78125]);
        let rect = Rect::new(0.0, 0.0, 100.0, 100.0);
        let clip = Rect::new(0.0, 0.0, 50.0, 100.0);
        let (crect, cuv, _) = clip_quad(rect, uv, [[1.0; 4]; 4], clip)
            .expect("left half is a non-empty intersection");
        assert_eq!(crect, Rect::new(0.0, 0.0, 50.0, 100.0));
        let [tl, tr, ..] = cuv.corners;
        assert!(
            tl[0] > tr[0],
            "mirror survives clip: TL.u {} > TR.u {}",
            tl[0],
            tr[0]
        );
        assert_eq!(tl[0], 1.0);
        assert!((tr[0] - 0.546_875).abs() < 1e-6); // lerp(1.0, 0.09375, 0.5)
        assert_eq!(tl[1], 0.0);
        assert_eq!(cuv.corners[3][1], 0.78125); // BL.v
    }

    // A backdrop top edge maps atlas u to screen Y and v to screen X reversed (`0x77f0c0`), so
    // clipping the left half reprojects v and leaves u.
    #[test]
    fn clip_reprojects_rotated_uv() {
        // Top edge with widthRun = 4.
        let uv = UvRect::from_corners([[0.25, 4.0], [0.25, 0.0], [0.375, 0.0], [0.375, 4.0]]);
        let rect = Rect::new(0.0, 0.0, 100.0, 16.0);
        let clip = Rect::new(0.0, 0.0, 50.0, 16.0);
        let (crect, cuv, _) =
            clip_quad(rect, uv, [[1.0; 4]; 4], clip).expect("left half intersects");
        assert_eq!(crect, Rect::new(0.0, 0.0, 50.0, 16.0));
        let [tl, tr, br, bl] = cuv.corners;
        assert!((tl[0] - 0.25).abs() < 1e-6 && (tr[0] - 0.25).abs() < 1e-6);
        assert!((bl[0] - 0.375).abs() < 1e-6 && (br[0] - 0.375).abs() < 1e-6);
        assert!((tl[1] - 4.0).abs() < 1e-6, "left v kept: {}", tl[1]);
        assert!((tr[1] - 2.0).abs() < 1e-6, "right v halved: {}", tr[1]);
    }

    /// A gradient's four colours reach the mesh one per vertex, in the TL, TR, BR, BL winding,
    /// so the GPU interpolates the ramp across the quad as the reference's per-vertex submit does.
    #[test]
    fn corner_colours_reach_the_mesh_per_vertex() {
        let mut app = rebuild_app();
        let (top, bottom) = ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]);
        {
            let mut q = app.world_mut().resource_mut::<UiQuads>();
            q.quads[0].corner_colors = Some([top, top, bottom, bottom]);
            q.dirty = true;
        }
        app.update();
        let batch = app
            .world_mut()
            .query_filtered::<&Mesh2d, With<UiQuadBatch>>()
            .single(app.world())
            .expect("one batch")
            .0
            .clone();
        let mesh = app
            .world()
            .resource::<Assets<Mesh>>()
            .get(&batch)
            .expect("the pooled mesh");
        let Some(bevy::mesh::VertexAttributeValues::Float32x4(colors)) =
            mesh.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("the run's vertex colours are Float32x4");
        };
        assert_eq!(colors, &vec![top, top, bottom, bottom]);
    }

    /// With `widescreen` 0 the interface is laid out 4:3 and drawn across the whole window: on the
    /// default 1280×720 window the interface is 960 px across, so a quad 64 px from the left
    /// edge spans 64·(1280/960) window px.
    #[test]
    fn widescreen_off_stretches_the_interface_across_the_window() {
        let mut app = rebuild_app();
        app.insert_resource(crate::video::Widescreen(false));
        app.update();
        let batch = app
            .world_mut()
            .query_filtered::<&Mesh2d, With<UiQuadBatch>>()
            .single(app.world())
            .expect("one batch")
            .0
            .clone();
        let mesh = app
            .world()
            .resource::<Assets<Mesh>>()
            .get(&batch)
            .expect("the pooled mesh");
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(pos)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("the run's positions are Float32x3");
        };
        let xs: Vec<f32> = pos.iter().map(|p| p[0]).collect();
        let (lo, hi) = xs
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        assert!((lo + 640.0).abs() < 1e-3, "left edge at {lo}");
        assert!(
            (hi - (-640.0 + 64.0 * 1280.0 / 960.0)).abs() < 1e-3,
            "right edge at {hi}"
        );
    }

    /// A scissor cut through a gradient keeps its ramp: the clipped corners take the colour at
    /// their place on the quad.
    #[test]
    fn clip_reprojects_corner_colours() {
        let (top, bottom) = ([1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]);
        let rect = Rect::new(0.0, 0.0, 100.0, 100.0);
        // The lower quarter (y-down): from y = 75 to the bottom edge.
        let clip = Rect::new(0.0, 75.0, 100.0, 100.0);
        let (crect, _, colors) =
            clip_quad(rect, UvRect::FULL, [top, top, bottom, bottom], clip).expect("intersects");
        assert_eq!(crect, clip);
        let quarter = [1.0, 0.0, 0.0, 0.75];
        assert_eq!(colors, [quarter, quarter, bottom, bottom]);
    }

    #[test]
    fn appending_a_late_run_does_not_rewrite_earlier_meshes() {
        let mut app = rebuild_app();
        app.world_mut()
            .resource_mut::<crate::ui_script::UiCostWanted>()
            .0 = true;
        app.update();
        assert_eq!(app.world().resource::<UiMeshCost>().rewrites, 1);

        // Append a second run with MOD blend mode at higher z_key.
        {
            let mut q = app.world_mut().resource_mut::<UiQuads>();
            q.quads.push(UiQuad {
                rect: Rect::new(64.0, 0.0, 128.0, 64.0),
                z_key: 10,
                blend: BlendMode::Mod,
                ..default()
            });
            q.dirty = true;
        }
        app.update();
        let cost = app.world().resource::<UiMeshCost>();
        assert_eq!(cost.runs, 2);
        assert_eq!(
            cost.rewrites, 1,
            "only the newly appended run should write a mesh; earlier run keeps its mesh and z"
        );
    }

    #[test]
    fn material_only_change_skips_mesh_rewrite() {
        let mut app = rebuild_app();
        let tex_a: Handle<Image> =
            bevy::asset::uuid_handle!("d0000000-0000-4000-8000-0000000000a1");
        let tex_b: Handle<Image> =
            bevy::asset::uuid_handle!("d0000000-0000-4000-8000-0000000000b2");
        app.world_mut()
            .resource_mut::<crate::ui_script::UiCostWanted>()
            .0 = true;
        {
            let mut q = app.world_mut().resource_mut::<UiQuads>();
            q.quads[0].texture = Some(tex_a);
            q.dirty = true;
        }
        app.update();
        assert_eq!(app.world().resource::<UiMeshCost>().rewrites, 1);

        // Same geometry and flags, different bound texture.
        {
            let mut q = app.world_mut().resource_mut::<UiQuads>();
            q.quads[0].texture = Some(tex_b);
            q.dirty = true;
        }
        app.update();
        let cost = app.world().resource::<UiMeshCost>();
        assert_eq!(
            cost.rewrites, 0,
            "material-only texture swap on matching geometry must reuse the pooled mesh"
        );
    }

    #[test]
    fn solid_quads_merge_into_textured_runs_and_adopt_texture() {
        let mut app = rebuild_app();
        let tex: Handle<Image> =
            bevy::asset::uuid_handle!("d0000000-0000-4000-8000-0000000000d1");
        {
            let mut q = app.world_mut().resource_mut::<UiQuads>();
            // Start with solid (z=0 from rebuild_app), then textured (z=1), then solid (z=2)
            // all overlapping at (0..64): solid-only run adopts `tex`, and trailing solid merges.
            q.quads.push(UiQuad {
                rect: Rect::new(0.0, 0.0, 64.0, 64.0),
                z_key: 1,
                texture: Some(tex.clone()),
                uv_clamp: Some([0.1, 0.1, 0.9, 0.9]),
                ..default()
            });
            q.quads.push(UiQuad {
                rect: Rect::new(0.0, 0.0, 64.0, 64.0),
                z_key: 2,
                texture: None,
                ..default()
            });
            q.dirty = true;
        }
        app.update();
        assert_eq!(batches(&mut app), 1, "all three quads collapse to one run");
        assert!(names_image(&app, tex.id()), "the run adopted the texture");
        let mesh_handle = app
            .world_mut()
            .query_filtered::<&Mesh2d, With<UiQuadBatch>>()
            .single(app.world())
            .unwrap()
            .0
            .clone();
        let mesh = app.world().resource::<Assets<Mesh>>().get(&mesh_handle).unwrap();
        let Some(bevy::mesh::VertexAttributeValues::Uint32(flags)) =
            mesh.attribute(ATTRIBUTE_UI_QUAD_FLAGS)
        else {
            panic!("missing flags");
        };
        assert!(flags[0..4].iter().all(|f| f & FLAG_SOLID != 0));
        assert!(flags[4..8].iter().all(|f| f & FLAG_SOLID == 0));
        assert!(flags[8..12].iter().all(|f| f & FLAG_SOLID != 0));
    }

    #[test]
    fn non_overlapping_interleaved_textures_merge_while_overlapping_ones_preserve_order() {
        let mut app = rebuild_app();
        let tex_a: Handle<Image> =
            bevy::asset::uuid_handle!("d0000000-0000-4000-8000-0000000000e1");
        let tex_b: Handle<Image> =
            bevy::asset::uuid_handle!("d0000000-0000-4000-8000-0000000000e2");
        {
            let mut q = app.world_mut().resource_mut::<UiQuads>();
            // Four quads alternating A, B, A, B in disjoint screen regions: collapse to 2 runs!
            q.quads = vec![
                UiQuad {
                    rect: Rect::new(0.0, 0.0, 40.0, 40.0),
                    z_key: 1,
                    texture: Some(tex_a.clone()),
                    ..default()
                },
                UiQuad {
                    rect: Rect::new(200.0, 0.0, 240.0, 40.0),
                    z_key: 2,
                    texture: Some(tex_b.clone()),
                    ..default()
                },
                UiQuad {
                    rect: Rect::new(400.0, 0.0, 440.0, 40.0),
                    z_key: 3,
                    texture: Some(tex_a.clone()),
                    ..default()
                },
                UiQuad {
                    rect: Rect::new(600.0, 0.0, 640.0, 40.0),
                    z_key: 4,
                    texture: Some(tex_b.clone()),
                    ..default()
                },
            ];
            q.dirty = true;
        }
        app.update();
        assert_eq!(
            batches(&mut app),
            2,
            "disjoint interleaved A/B/A/B quads collapse into 2 runs"
        );

        // Now place all three A/B/A quads at the same overlapping rect: painter's order MUST keep 3 runs!
        {
            let mut q = app.world_mut().resource_mut::<UiQuads>();
            q.quads = vec![
                UiQuad {
                    rect: Rect::new(10.0, 10.0, 50.0, 50.0),
                    z_key: 1,
                    texture: Some(tex_a.clone()),
                    ..default()
                },
                UiQuad {
                    rect: Rect::new(10.0, 10.0, 50.0, 50.0),
                    z_key: 2,
                    texture: Some(tex_b.clone()),
                    ..default()
                },
                UiQuad {
                    rect: Rect::new(10.0, 10.0, 50.0, 50.0),
                    z_key: 3,
                    texture: Some(tex_a.clone()),
                    ..default()
                },
            ];
            q.dirty = true;
        }
        app.update();
        assert_eq!(
            batches(&mut app),
            3,
            "overlapping A/B/A quads must not reorder behind B"
        );
    }

    #[test]
    fn straddling_overlay_splits_base_once_and_skips_base_on_next_overlay_frame() {
        let mut app = rebuild_app();
        app.world_mut()
            .resource_mut::<crate::ui_script::UiCostWanted>()
            .0 = true;
        {
            let mut q = app.world_mut().resource_mut::<UiQuads>();
            q.quads = vec![
                UiQuad {
                    rect: Rect::new(0.0, 0.0, 32.0, 32.0),
                    z_key: 10,
                    ..default()
                },
                // Clipped away between z=10 and z=30: must not defeat the overlay cut at z=15.
                UiQuad {
                    rect: Rect::new(200.0, 200.0, 232.0, 232.0),
                    clip: Some(Rect::new(0.0, 0.0, 50.0, 50.0)),
                    z_key: 20,
                    ..default()
                },
                UiQuad {
                    rect: Rect::new(40.0, 0.0, 72.0, 32.0),
                    z_key: 30,
                    ..default()
                },
            ];
            q.overlays = vec![UiQuad {
                rect: Rect::new(10.0, 10.0, 20.0, 20.0),
                z_key: 15,
                ..default()
            }];
            q.dirty = true;
        }
        app.update();
        {
            let cost = app.world().resource::<UiMeshCost>();
            assert_eq!(cost.runs, 3, "two split base runs + one overlay run");
            assert_eq!(cost.quads, 4);
        }
        // Verify strictly increasing z: base[0] < overlay < base[1].
        let mut zs: Vec<f32> = app
            .world_mut()
            .query_filtered::<&Transform, With<UiQuadBatch>>()
            .iter(app.world())
            .map(|t| t.translation.z)
            .collect();
        zs.sort_by(f32::total_cmp);
        assert_eq!(zs.len(), 3);
        assert!(zs[0] < zs[1] && zs[1] < zs[2], "strict z ordering: {zs:?}");

        // Next frame: move only the overlay (non-uniform resize so it rewrites). Base must be
        // skipped completely (`cost.quads == 1`, `cost.rewrites == 1`).
        {
            let mut q = app.world_mut().resource_mut::<UiQuads>();
            q.overlays[0].rect = Rect::new(10.0, 10.0, 28.0, 24.0);
        }
        app.update();
        let cost = app.world().resource::<UiMeshCost>();
        assert!(cost.rebuilt);
        assert_eq!(cost.runs, 3);
        assert_eq!(
            cost.quads, 1,
            "overlay-only frame must skip the base lane completely"
        );
        assert_eq!(cost.rewrites, 1, "only the resized overlay run rewrites");
    }
}
