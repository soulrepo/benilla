//! The mat-anim table: per-frame samples of every UV-scroll and tint-animated batch material,
//! delivered through the `wow_light` buffer rather than by mutating the material asset.
//!
//! Rows are deltas from the material's build-time seed (`sun_scale.zw = sample(0.0)`, the `tint`
//! first key), and row 0 is pinned to zero, so a static material (`anim_slots = 0`), a zeroed
//! studio buffer, a skipped tick and an exhausted table all read the seed. The region sits between
//! the rig-origin table and the straddle clip table, the palette last; `wow_model.wgsl`'s struct
//! mirrors this order.

use bevy::prelude::*;
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::renderer::RenderQueue;
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderSystems};

/// Slots in the table, row 0 included. A batch whose loop differs by sequence takes a row per
/// placement (about 145 within half a second of entering Upper Blackrock Spire), and exhaustion
/// is silent: the batch freezes at its seed. 2048 costs 32 KB per `wow_light`-layout buffer.
pub(crate) const MAX_MAT_ANIM_SLOTS: usize = 2048;

/// Byte offset of the region in a `wow_light`-layout buffer, in `wow_model.wgsl`'s struct order.
pub(crate) fn region_offset() -> u64 {
    crate::rig_palette::rig_origin_region_offset() + crate::rig_palette::rig_origin_region_bytes()
}

/// Bytes this region adds to every `wow_light`-layout buffer (32 KB at 2048 slots).
pub(crate) fn region_bytes() -> u64 {
    (MAX_MAT_ANIM_SLOTS * 16) as u64
}

/// Off-world `wow_light`-layout buffers that also carry the region, by key. A lane whose materials
/// bind their own light buffer (the UI model tiles) reads `matanim[slot]` from it, so the table is
/// uploaded there too. The portrait booths are not on it: their zeroed region is the seed pose.
#[derive(Resource, Clone, Default, ExtractResource)]
pub struct MatAnimMirrors(
    pub std::collections::HashMap<&'static str, bevy::render::render_resource::Buffer>,
);

/// The live delta table, mutated in place on the main world and incrementally copied into
/// [`RenderMatAnimTable`] during `ExtractSchedule` so animated frames never clone the 32 KB table.
#[derive(Resource)]
pub struct MatAnimTable {
    rows: Vec<[f32; 4]>,
    generation: u64,
    /// The next never-used slot and the freed ones; slot 0 is never handed out.
    next: u16,
    free: Vec<u16>,
    /// Dirty slot span `[lo, hi)` since the last publish.
    dirty: Option<(usize, usize)>,
    prev_staged_gen: u64,
    staged_gen: u64,
    staged_dirty: Option<(usize, usize)>,
}

impl Default for MatAnimTable {
    fn default() -> Self {
        Self {
            rows: vec![[0.0; 4]; MAX_MAT_ANIM_SLOTS],
            generation: 0,
            next: 1,
            free: Vec::new(),
            dirty: None,
            prev_staged_gen: 0,
            staged_gen: 0,
            staged_dirty: None,
        }
    }
}

impl MatAnimTable {
    /// Allocate a slot, never 0; on `None` the caller does not register and the batch stays at its
    /// seed.
    pub fn alloc(&mut self) -> Option<u16> {
        if let Some(slot) = self.free.pop() {
            return Some(slot);
        }
        if (self.next as usize) < MAX_MAT_ANIM_SLOTS {
            let slot = self.next;
            self.next += 1;
            Some(slot)
        } else {
            None
        }
    }

    /// Slot `slot`'s row as last written, identity when out of range.
    pub fn row(&self, slot: u16) -> [f32; 4] {
        self.rows.get(slot as usize).copied().unwrap_or([0.0; 4])
    }

    /// Free a slot, zeroing its row so the next owner never inherits a dead batch's delta.
    pub fn free(&mut self, slot: u16) {
        self.set(slot, [0.0; 4]);
        self.free.push(slot);
    }

    /// Write slot `slot`'s delta row; a same-value write costs nothing, and slot 0, which every
    /// static batch reads, is refused.
    pub fn set(&mut self, slot: u16, row: [f32; 4]) {
        let i = slot as usize;
        if i == 0 || i >= MAX_MAT_ANIM_SLOTS || self.rows[i] == row {
            return;
        }
        self.rows[i] = row;
        self.dirty = Some(match self.dirty {
            Some((lo, hi)) => (lo.min(i), hi.max(i + 1)),
            None => (i, i + 1),
        });
        self.generation += 1;
    }

    /// This slot's current row, for tests.
    #[cfg(test)]
    pub(crate) fn get(&self, slot: u16) -> [f32; 4] {
        self.rows.get(slot as usize).copied().unwrap_or([0.0; 4])
    }
}

/// A texture transform's rotation and scale as deltas from identity, `[cos − 1, sin, sx − 1,
/// sy − 1]`, with `cos` and `sin` the quaternion's `1 − 2z²` and `2zw`; identity is the zero row.
pub fn affine_row(q: [f32; 4], scale: [f32; 2]) -> [f32; 4] {
    let (c, s) = benilla_formats::rotation_2x2(q);
    [c - 1.0, s, scale[0] - 1.0, scale[1] - 1.0]
}

/// Main world (`PostUpdate`): snapshot this frame's dirty span for extraction.
pub(crate) fn publish_mat_anim(mut table: ResMut<MatAnimTable>) {
    if table.generation != table.staged_gen {
        table.prev_staged_gen = table.staged_gen;
        table.staged_gen = table.generation;
        table.staged_dirty = table.dirty.take();
    }
}

/// Render-world mirror of [`MatAnimTable`]: retains the full backing array so a newly-registered
/// mirror buffer can be filled whole while steady-state frames copy and upload only the dirty span.
#[derive(Resource)]
struct RenderMatAnimTable {
    rows: Vec<[f32; 4]>,
    generation: u64,
    /// Span `[lo, hi)` dirty for the next upload (`None` means no pending upload).
    pending_span: Option<(usize, usize)>,
    uploaded_gen: Option<u64>,
    uploaded_mirrors: usize,
    uploaded_shared: bool,
}

impl Default for RenderMatAnimTable {
    fn default() -> Self {
        Self {
            rows: vec![[0.0; 4]; MAX_MAT_ANIM_SLOTS],
            generation: 0,
            pending_span: None,
            uploaded_gen: None,
            uploaded_mirrors: 0,
            uploaded_shared: false,
        }
    }
}

/// Render world (`ExtractSchedule`): copies only the dirty rows from the main-world table.
fn extract_mat_anim(
    src: Extract<Option<Res<MatAnimTable>>>,
    mut dst: ResMut<RenderMatAnimTable>,
) {
    let Some(src) = src.as_deref() else {
        return;
    };
    if dst.uploaded_gen == Some(src.generation) {
        return;
    }
    let high = (src.next as usize).min(MAX_MAT_ANIM_SLOTS);
    let (lo, hi) = match src.staged_dirty {
        Some((lo, hi))
            if src.staged_gen == src.generation
                && src.dirty.is_none()
                && dst.uploaded_gen == Some(src.prev_staged_gen) =>
        {
            (lo.min(high), hi.min(high))
        }
        _ => (0, high),
    };
    if lo < hi {
        dst.rows[lo..hi].copy_from_slice(&src.rows[lo..hi]);
        dst.pending_span = Some(match dst.pending_span {
            Some((plo, phi)) => (plo.min(lo), phi.max(hi)),
            None => (lo, hi),
        });
    }
    dst.generation = src.generation;
}

/// Render world (`PrepareResources`): write the dirty span (or full region when a new mirror
/// buffer appears) to every carrying buffer.
fn upload_mat_anim(
    queue: Res<RenderQueue>,
    shared: Option<Res<crate::lighting::SharedLightBuffer>>,
    mirrors: Option<Res<MatAnimMirrors>>,
    mut table: ResMut<RenderMatAnimTable>,
) {
    let mirror_count = mirrors.as_ref().map_or(0, |m| m.0.len());
    let has_shared = shared.is_some();
    if !has_shared && mirror_count == 0 {
        return;
    }
    let targets_changed =
        table.uploaded_mirrors != mirror_count || table.uploaded_shared != has_shared;
    if table.uploaded_gen == Some(table.generation) && !targets_changed {
        return;
    }
    let span = if targets_changed || table.uploaded_gen.is_none() {
        Some((0, MAX_MAT_ANIM_SLOTS))
    } else {
        table.pending_span
    };
    table.uploaded_gen = Some(table.generation);
    table.uploaded_mirrors = mirror_count;
    table.uploaded_shared = has_shared;
    table.pending_span = None;
    let Some((lo, hi)) = span.filter(|&(lo, hi)| lo < hi) else {
        return;
    };
    let offset = region_offset() + (lo * std::mem::size_of::<[f32; 4]>()) as u64;
    let bytes = bytemuck::cast_slice(&table.rows[lo..hi]);
    if let Some(shared) = shared.as_deref() {
        queue.write_buffer(&shared.0, offset, bytes);
    }
    if let Some(mirrors) = mirrors.as_deref() {
        for buffer in mirrors.0.values() {
            queue.write_buffer(buffer, offset, bytes);
        }
    }
}

pub fn plugin(app: &mut App) {
    app.init_resource::<MatAnimTable>()
        .init_resource::<MatAnimMirrors>()
        .add_plugins(ExtractResourcePlugin::<MatAnimMirrors>::default())
        .add_systems(PostUpdate, publish_mat_anim);
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render
            .init_resource::<RenderMatAnimTable>()
            .add_systems(ExtractSchedule, extract_mat_anim)
            .add_systems(
                Render,
                upload_mat_anim.in_set(RenderSystems::PrepareResources),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_affine_identity_is_the_zero_row() {
        assert_eq!(affine_row([0.0, 0.0, 0.0, 1.0], [1.0, 1.0]), [0.0; 4]);
        let r = std::f32::consts::FRAC_1_SQRT_2;
        let row = affine_row([0.0, 0.0, r, r], [2.0, 0.5]);
        assert!(
            (row[0] + 1.0).abs() < 1e-6 && (row[1] - 1.0).abs() < 1e-6,
            "{row:?}"
        );
        assert!(
            (row[2] - 1.0).abs() < 1e-6 && (row[3] + 0.5).abs() < 1e-6,
            "{row:?}"
        );
    }

    #[test]
    fn slot_zero_is_never_written() {
        let mut t = MatAnimTable::default();
        t.set(0, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(t.get(0), [0.0; 4]);
        assert_eq!(t.generation, 0, "and it costs no upload");
    }

    #[test]
    fn alloc_free_recycles_and_zeroes() {
        let mut t = MatAnimTable::default();
        let a = t.alloc().unwrap();
        assert_eq!(a, 1);
        t.set(a, [0.25, -0.5, 0.0, 0.0]);
        assert_eq!(t.get(a), [0.25, -0.5, 0.0, 0.0]);
        t.free(a);
        assert_eq!(t.get(a), [0.0; 4], "freed row is identity");
        assert_eq!(t.alloc().unwrap(), a, "freed slot recycles first");
    }

    #[test]
    fn the_generation_tracks_real_changes_only() {
        let mut t = MatAnimTable::default();
        let s = t.alloc().unwrap();
        assert_eq!(t.generation, 0, "allocation alone uploads nothing");
        t.set(s, [0.1, 0.2, 0.0, 0.0]);
        assert_eq!(t.generation, 1);
        t.set(s, [0.1, 0.2, 0.0, 0.0]);
        assert_eq!(t.generation, 1, "same row, no upload");
    }

    #[test]
    fn exhaustion_is_none_and_recoverable() {
        let mut t = MatAnimTable::default();
        let slots: Vec<u16> = std::iter::from_fn(|| t.alloc()).collect();
        assert_eq!(slots.len(), MAX_MAT_ANIM_SLOTS - 1, "slot 0 is reserved");
        assert!(t.alloc().is_none());
        t.free(slots[7]);
        assert_eq!(t.alloc(), Some(slots[7]));
    }
}
