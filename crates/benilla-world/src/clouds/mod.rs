//! The procedural sky clouds: as in the reference, one coverage field feeds both the glare's cloud
//! occlusion and the visible dome, so the cloud over the sun is the cloud that dims it.
//!
//! Capture mode freezes the field's clock and rebuilds only when the density changes, so captures
//! stay byte-identical whatever the frame timing.

use bevy::pbr::MaterialPlugin;
use bevy::prelude::*;
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::{
    Extent3d, Origin3d, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect,
};
use bevy::render::renderer::RenderQueue;
use bevy::render::texture::GpuImage;
use bevy::render::{ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems};

use crate::lighting::WowLighting;
use benilla_assets::AssetSet;

mod kernel;
mod layer;

pub use layer::CloudMaterial;
mod tables;

pub use kernel::{occ1_moon, occ1_sun};

/// The live cloud coverage field.
#[derive(Resource)]
pub struct CloudCoverage {
    kernel: kernel::CloudKernel,
    /// Whether the init rebuild ran (`0x6cff90`); the bands scroll after it (`0x6cffc0`).
    primed: bool,
    frozen: bool,
    last_density: f32,
    last_frame: Option<kernel::CloudFrame>,
}

impl Default for CloudCoverage {
    fn default() -> Self {
        CloudCoverage {
            kernel: kernel::CloudKernel::default(),
            primed: false,
            frozen: std::env::var_os("WOW_CAPTURE").is_some(),
            last_density: 0.0,
            last_frame: None,
        }
    }
}

impl CloudCoverage {
    /// Coverage in [0, 1] toward camera-relative `d` (Bevy frame, +Y up).
    pub fn coverage(&self, d: Vec3) -> f32 {
        self.kernel.coverage(d)
    }
}

/// Pending in-place cloud texel upload written directly via `RenderQueue::write_texture`, avoiding
/// `Assets<Image>::get_mut` / `Assets<CloudMaterial>::get_mut` (which would recreate the `GpuImage`
/// and bind group at 10 Hz and broadcast `AssetEvent<Image>::Modified` across the world).
#[derive(Resource, Default)]
struct CloudTexelUpload {
    pending: Option<(AssetId<Image>, Vec<u8>)>,
}

#[derive(Resource, Default)]
struct RenderCloudTexelUpload {
    pending: Option<(AssetId<Image>, Vec<u8>)>,
}

pub struct CloudsPlugin;

impl Plugin for CloudsPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MaterialPlugin::<layer::CloudMaterial>::default())
            .init_resource::<CloudCoverage>()
            .init_resource::<CloudTexelUpload>()
            .add_systems(Startup, layer::setup_cloud_layer.after(AssetSet::Open))
            .add_systems(
                Update,
                (
                    // After the submersion verdict, so surfacing rebuilds the tile the frame the
                    // dome reappears, and after the lighting resolve, so that rebuild takes the
                    // air's density and palette rather than the water's.
                    tick_clouds
                        .after(crate::liquid::SubmersionVerdict)
                        .in_set(crate::lighting::LightingConsumeSet),
                    // After the skybox resolve and the submersion verdict, so the dome hides in
                    // the same frame as the rest of the sky.
                    layer::apply_cloud_visibility
                        .after(crate::skybox::SkyboxResolve)
                        .after(crate::liquid::SubmersionVerdict),
                ),
            )
            // Camera-anchored after transform propagation, like the sky dome.
            .add_systems(
                PostUpdate,
                layer::follow_cloud_dome.in_set(crate::billboard::BillboardPlace),
            );
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .init_resource::<RenderCloudTexelUpload>()
                .add_systems(ExtractSchedule, extract_cloud_texels)
                .add_systems(
                    Render,
                    upload_cloud_texels.in_set(RenderSystems::PrepareResources),
                );
        }
    }
}

fn extract_cloud_texels(
    mut main_world: ResMut<MainWorld>,
    mut out: ResMut<RenderCloudTexelUpload>,
) {
    if let Some(mut src) = main_world.get_resource_mut::<CloudTexelUpload>() {
        if let Some(next) = src.pending.take() {
            out.pending = Some(next);
        }
    }
}

fn upload_cloud_texels(
    mut pending: ResMut<RenderCloudTexelUpload>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    render_queue: Res<RenderQueue>,
) {
    let Some((id, rgba)) = pending.pending.as_ref() else {
        return;
    };
    let Some(gpu) = gpu_images.get(*id) else {
        return; // texture not prepared yet; keep queued for next frame
    };
    let cols = kernel::COLS as u32;
    render_queue.write_texture(
        TexelCopyTextureInfo {
            texture: &gpu.texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        rgba,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(cols * 4),
            rows_per_image: Some(cols),
        },
        Extent3d {
            width: cols,
            height: cols,
            depth_or_array_layers: 1,
        },
    );
    pending.pending = None;
}

/// Advances the coverage field (a full rebuild first, then the 10 Hz band scroll) and queues
/// an in-place GPU texture upload when texels change, as the reference does per regen (`0x58ac70`).
fn tick_clouds(
    mut cov: ResMut<CloudCoverage>,
    light: Res<WowLighting>,
    time: Res<Time>,
    clock: Option<Res<layer::CloudLayer>>,
    mut upload: ResMut<CloudTexelUpload>,
    underwater: Res<crate::liquid::Underwater>,
    mut was_submerged: Local<bool>,
) {
    // Surfacing forces a full rebuild: the reference's wet→dry edge (`0x680ac3`) calls
    // `0x6d2210(1)`, which selects `0x6cff90`; a band scroll would bring the clouds back over
    // 0.4 s. Going under needs nothing, since the sky pass is skipped while submerged.
    let submerged = underwater.0.any();
    let surfaced = *was_submerged && !submerged;
    *was_submerged = submerged;
    let density = light.cloud_density;
    let frame = kernel::CloudFrame {
        sun: light.cloud_colors[0],
        slope: light.cloud_colors[1],
        gbase: light.cloud_colors[2],
        bcc: light.storm_bcc,
        glow_dir: light.cloud_glow_dir,
        glow_track: light.cloud_glow_track,
    };
    static CLOUD_DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let cloud_dump = *CLOUD_DUMP.get_or_init(|| std::env::var_os("WOW_CLOUD_DUMP").is_some());
    if surfaced && cloud_dump {
        eprintln!("[cloud] surfaced -> full rebuild (C {density:.3})");
    }
    if cloud_dump && cov.last_frame != Some(frame) {
        eprintln!(
            "[cloud] C {density:.3} sun {:?} slope {:?} gbase {:?} bcc {:.2} glow_dir {:?} track {:.2}",
            frame.sun, frame.slope, frame.gbase, frame.bcc, frame.glow_dir, frame.glow_track
        );
    }
    let changed = if !cov.primed || surfaced || (cov.frozen && density != cov.last_density) {
        cov.primed = true;
        cov.last_density = density;
        cov.last_frame = Some(frame);
        cov.kernel.rebuild(density, &frame);
        true
    } else if cov.frozen {
        // Frozen clock: coverage stays put; recolor only when the color inputs move.
        if cov.last_frame != Some(frame) {
            cov.last_frame = Some(frame);
            cov.kernel.recolor(&frame);
            true
        } else {
            false
        }
    } else {
        cov.kernel.tick(time.delta_secs(), density, &frame)
    };
    if changed {
        if let Some(layer) = clock.as_ref() {
            let bytes = cov.kernel.rgba().as_flattened();
            match &mut upload.pending {
                Some((id, buf)) => {
                    *id = layer.image.id();
                    buf.clear();
                    buf.extend_from_slice(bytes);
                }
                None => {
                    upload.pending = Some((layer.image.id(), bytes.to_vec()));
                }
            }
        }
    }
}
