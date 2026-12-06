//! The interior-prop light-probe table: one 7-row SH probe per lit interior MODD prop, folded at
//! spawn ([`super::sh::prop_probe_coeffs`] over the MODD colour, the fixed-axis lobe and the
//! group's MOLR lights) and uploaded behind the shared light blob. The prop's `MeshTag` payload
//! carries its slot, which the [`PropProbeSlot`] hook frees on despawn.

use std::collections::HashMap;

use bevy::ecs::lifecycle::HookContext;
use bevy::ecs::world::DeferredWorld;
use bevy::math::Vec4;
use bevy::prelude::*;
use bevy::render::Extract;

/// Capacity of the probe table, mirrored by `wow_model.wgsl`'s `prop_probes` array (keep in sync):
/// a city WMO streams in thousands of lit interior props at once.
pub const MAX_PROP_PROBES: usize = 8192;

/// A probe's rows, bit for bit: identical props fold to identical bits and share a slot.
#[derive(Clone, PartialEq, Eq, Hash)]
struct ProbeKey([[u32; 4]; 7]);

impl ProbeKey {
    fn of(coeffs: &[Vec4; 7]) -> Self {
        Self(coeffs.map(|v| v.to_array().map(f32::to_bits)))
    }
}

/// The main-world slot table: a slab whose freed slots recycle first, with identical probes sharing
/// a refcounted slot (without it a login scene's prop WMOs overflow the table). Writes mutate the
/// backing `Vec` directly in place; `extract_prop_probes` copies only the frame's dirty span into
/// the render-world staging buffer.
#[derive(Resource)]
pub struct PropProbes {
    rows: Vec<[[f32; 4]; 7]>,
    free: Vec<u16>,
    high: usize,
    /// Probe bits to live slot, for as long as the slot's refcount lasts.
    by_key: HashMap<ProbeKey, u16>,
    /// Per slot `(refcount, key)`, `None` when free; a `None` key marks an owned, unshared slot.
    slots: Vec<Option<(u32, Option<ProbeKey>)>>,
    /// Bumped on every write; the render-world upload watches it.
    generation: u64,
    /// Peak distinct occupancy, logged by the spawner on overflow.
    peak: usize,
    /// Slots written since the last publish, `[lo, hi)`: the upload writes only this span.
    dirty: Option<(usize, usize)>,
    /// Previous `staged_gen` before the last publish, so extract knows whether `staged_dirty`
    /// covers everything since the last GPU upload.
    prev_staged_gen: u64,
    /// Generation snapped by the last [`publish_prop_probes`].
    staged_gen: u64,
    /// Dirty span `[lo, hi)` snapped by the last [`publish_prop_probes`].
    staged_dirty: Option<(usize, usize)>,
}

impl Default for PropProbes {
    fn default() -> Self {
        Self {
            rows: vec![[[0.0; 4]; 7]; MAX_PROP_PROBES],
            free: Vec::new(),
            high: 0,
            by_key: HashMap::new(),
            slots: vec![None; MAX_PROP_PROBES],
            generation: 0,
            peak: 0,
            dirty: None,
            prev_staged_gen: 0,
            staged_gen: 0,
            staged_dirty: None,
        }
    }
}

impl PropProbes {
    /// Claims a slot, sharing a live identical probe's; `None` when the table is full of distinct
    /// probes, and the caller then lights the prop as exterior.
    pub fn alloc(&mut self, coeffs: [Vec4; 7]) -> Option<u16> {
        let key = ProbeKey::of(&coeffs);
        if let Some(&slot) = self.by_key.get(&key) {
            if let Some(Some((refs, _))) = self.slots.get_mut(slot as usize) {
                *refs += 1;
                return Some(slot);
            }
        }
        let slot = self.take_free_slot()?;
        self.rows[slot as usize] = coeffs.map(|v| v.to_array());
        self.by_key.insert(key.clone(), slot);
        self.slots[slot as usize] = Some((1, Some(key)));
        self.touch(slot);
        self.peak = self.peak.max(self.high - self.free.len());
        Some(slot)
    }

    /// Claims an owned slot for a moving entity's probe, never shared, since two units in one room
    /// ramp independently; the holder rewrites it with [`Self::update_owned`].
    pub(crate) fn alloc_owned(&mut self, coeffs: [Vec4; 7]) -> Option<u16> {
        let slot = self.take_free_slot()?;
        self.rows[slot as usize] = coeffs.map(|v| v.to_array());
        self.slots[slot as usize] = Some((1, None));
        self.touch(slot);
        self.peak = self.peak.max(self.high - self.free.len());
        Some(slot)
    }

    /// Rewrites an owned slot in place. A shared or free slot is refused with a warning: a holder
    /// pointing at one is stale, and a silent no-op would leave it black.
    pub(crate) fn update_owned(&mut self, slot: u16, coeffs: [Vec4; 7]) {
        if !matches!(self.slots.get(slot as usize), Some(Some((_, None)))) {
            warn_once!("update_owned({slot}) on a non-owned slot — the holder's slot is stale");
            return;
        }
        let next = coeffs.map(|v| v.to_array());
        let cur = &self.rows[slot as usize];
        if cur
            .iter()
            .zip(&next)
            .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()))
        {
            return;
        }
        self.rows[slot as usize] = next;
        self.touch(slot);
    }

    fn touch(&mut self, slot: u16) {
        let s = slot as usize;
        self.dirty = Some(match self.dirty {
            Some((lo, hi)) => (lo.min(s), hi.max(s + 1)),
            None => (s, s + 1),
        });
        self.generation += 1;
    }

    fn take_free_slot(&mut self) -> Option<u16> {
        match self.free.pop() {
            Some(s) => Some(s),
            None if self.high < MAX_PROP_PROBES => {
                self.high += 1;
                Some((self.high - 1) as u16)
            }
            None => None,
        }
    }

    /// Live and peak distinct occupancy.
    pub fn occupancy(&self) -> (usize, usize) {
        (self.high - self.free.len(), self.peak)
    }

    /// Drops one reference, freeing at zero; besides the [`PropProbeSlot`] hook, the interior
    /// classifier calls it for a slot whose anchor was despawned before its component landed.
    pub(crate) fn release(&mut self, slot: u16) {
        let Some(entry) = self.slots.get_mut(slot as usize) else {
            return;
        };
        let Some((refs, _)) = entry else {
            return;
        };
        *refs -= 1;
        if *refs > 0 {
            return;
        }
        let Some((_, key)) = entry.take() else {
            return;
        };
        if let Some(key) = key {
            self.by_key.remove(&key);
        }
        // Zeroed, so a stale `MeshTag` in a frame of despawn skew reads black.
        self.rows[slot as usize] = [[0.0; 4]; 7];
        self.touch(slot);
        self.free.push(slot);
    }
}

/// Render-world staging buffer for the probe table: copies only the changed span during
/// `ExtractSchedule` (reusing its allocation), avoiding a 917 KB copy-on-write clone on the main
/// thread whenever a moving unit updates its probe.
#[derive(Resource)]
pub(crate) struct PropProbeExtract {
    rows: Vec<[[f32; 4]; 7]>,
    lo: usize,
    generation: u64,
    /// Last generation actually written to the GPU buffer.
    uploaded_gen: Option<u64>,
}

impl Default for PropProbeExtract {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            lo: 0,
            // Not `PropProbes`' initial 0, so the first extract runs even on an empty table.
            generation: u64::MAX,
            uploaded_gen: None,
        }
    }
}

/// Main world, after the spawners: snapshots the frame's dirty span for extraction.
pub(super) fn publish_prop_probes(mut probes: ResMut<PropProbes>) {
    if probes.generation != probes.staged_gen {
        probes.prev_staged_gen = probes.staged_gen;
        probes.staged_gen = probes.generation;
        probes.staged_dirty = probes.dirty.take();
    }
}

/// Render world, in `ExtractSchedule`: copies only the dirty probe span (or the whole allocated
/// span on first upload / after a skipped frame) into the reused staging buffer.
pub(super) fn extract_prop_probes(
    src: Extract<Option<Res<PropProbes>>>,
    mut dst: ResMut<PropProbeExtract>,
) {
    let Some(src) = src.as_deref() else {
        return;
    };
    if dst.uploaded_gen == Some(src.generation) {
        return;
    }
    let high = src.high.min(src.rows.len());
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
    dst.rows.clear();
    dst.rows.extend_from_slice(&src.rows[lo..hi]);
    dst.lo = lo;
    dst.generation = src.generation;
}

/// Byte offset of the probe region in the shared light buffer, right after the per-frame blob.
pub fn prop_probe_region_offset() -> u64 {
    super::global_light::per_frame_blob_bytes()
}

/// Render world, in `PrepareResources`: writes the staged probe span when the table changed; the
/// per-frame upload writes only the prefix, so the region persists between changes.
pub(super) fn upload_prop_probes(
    queue: Res<bevy::render::renderer::RenderQueue>,
    buffer: Option<Res<super::SharedLightBuffer>>,
    mut data: Option<ResMut<PropProbeExtract>>,
) {
    let (Some(buffer), Some(data)) = (buffer, data.as_deref_mut()) else {
        return;
    };
    if data.uploaded_gen == Some(data.generation) {
        return;
    }
    data.uploaded_gen = Some(data.generation);
    if !data.rows.is_empty() {
        queue.write_buffer(
            &buffer.0,
            prop_probe_region_offset() + (data.lo * std::mem::size_of::<[[f32; 4]; 7]>()) as u64,
            bytemuck::cast_slice(&data.rows),
        );
    }
}

/// On one entity per lit interior prop; its hook returns the slot to the table. `on_replace`, not
/// `on_remove`: an insert over a live slot must free the old one, and `on_remove` never fires on
/// an overwrite.
#[derive(Component)]
#[component(on_replace = free_prop_probe_slot)]
pub struct PropProbeSlot(pub u16);

fn free_prop_probe_slot(mut world: DeferredWorld, ctx: HookContext) {
    let slot = world
        .get::<PropProbeSlot>(ctx.entity)
        .map(|s| s.0)
        .expect("on_replace runs with the outgoing component still present");
    world.resource_mut::<PropProbes>().release(slot);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_probes_share_one_slot_and_refcount() {
        let mut t = PropProbes::default();
        let c = [Vec4::splat(0.5); 7];
        let a = t.alloc(c).unwrap();
        let b = t.alloc(c).unwrap();
        assert_eq!(a, b); // identical content shares one slot
        let other = t.alloc([Vec4::splat(0.25); 7]).unwrap();
        assert_ne!(a, other);
        // The first release keeps the shared slot alive; the second frees it.
        t.release(a);
        assert_ne!(t.rows[a as usize], [[0.0; 4]; 7]);
        t.release(b);
        assert_eq!(t.rows[a as usize], [[0.0; 4]; 7]); // freed reads black, not stale light
        let c2 = t.alloc(c).unwrap(); // the freed slot recycles
        assert_eq!(c2, a);
        assert_eq!(t.high, 2);
    }

    #[test]
    fn overwriting_a_probe_slot_frees_the_old_one() {
        let mut w = World::new();
        let mut t = PropProbes::default();
        let a = t.alloc([Vec4::splat(0.5); 7]).unwrap();
        let b = t.alloc([Vec4::splat(0.25); 7]).unwrap();
        w.insert_resource(t);
        let e = w.spawn(PropProbeSlot(a)).id();
        w.entity_mut(e).insert(PropProbeSlot(b));
        let t = w.resource::<PropProbes>();
        assert_eq!(
            t.rows[a as usize], [[0.0; 4]; 7],
            "the overwritten slot is freed"
        );
        assert_ne!(t.rows[b as usize], [[0.0; 4]; 7], "the new slot is live");
        w.entity_mut(e).despawn();
        let t = w.resource::<PropProbes>();
        assert_eq!(t.rows[b as usize], [[0.0; 4]; 7], "despawn still frees");
    }

    #[test]
    fn owned_slots_never_dedup_and_update_in_place() {
        let mut t = PropProbes::default();
        let c = [Vec4::splat(0.5); 7];
        let a = t.alloc_owned(c).unwrap();
        let b = t.alloc_owned(c).unwrap();
        assert_ne!(a, b); // identical content still gets its own slot
        let g0 = t.generation;
        t.update_owned(a, [Vec4::splat(0.7); 7]);
        assert_eq!(t.rows[a as usize], [[0.7; 4]; 7]);
        assert!(t.generation > g0, "in-place update must republish");
        // A shared slot ignores `update_owned`.
        let d = t.alloc(c).unwrap();
        let before = t.rows[d as usize];
        t.update_owned(d, [Vec4::splat(0.9); 7]);
        assert_eq!(t.rows[d as usize], before);
        // An owned slot frees through the same release, zeroes, and recycles.
        t.release(a);
        assert_eq!(t.rows[a as usize], [[0.0; 4]; 7]);
        assert_eq!(t.alloc_owned(c).unwrap(), a);
    }

    #[test]
    fn alloc_fails_gracefully_at_capacity() {
        let mut t = PropProbes::default();
        for i in 0..MAX_PROP_PROBES {
            let unique = [Vec4::splat(i as f32 + 1.0); 7];
            assert!(t.alloc(unique).is_some());
        }
        assert!(t.alloc([Vec4::splat(-1.0); 7]).is_none());
        // A duplicate of a live probe still succeeds at capacity, costing no slot.
        assert!(t.alloc([Vec4::splat(1.0); 7]).is_some());
    }

    #[test]
    fn incremental_dirty_span_stages_without_cloning_whole_table() {
        let mut t = PropProbes::default();
        let a = t.alloc([Vec4::splat(0.5); 7]).unwrap();
        let b = t.alloc_owned([Vec4::splat(0.25); 7]).unwrap();
        assert_eq!(t.dirty, Some((a as usize, b as usize + 1)));
        // Simulate publish + upload of the initial span.
        t.prev_staged_gen = t.staged_gen;
        t.staged_gen = t.generation;
        t.staged_dirty = t.dirty.take();
        let uploaded = t.generation;
        // Updating a single owned slot marks only that 1-row span dirty.
        t.update_owned(b, [Vec4::splat(0.75); 7]);
        t.prev_staged_gen = t.staged_gen;
        t.staged_gen = t.generation;
        t.staged_dirty = t.dirty.take();
        assert_eq!(t.prev_staged_gen, uploaded);
        assert_eq!(t.staged_dirty, Some((b as usize, b as usize + 1)));
        t.release(a);
        assert_eq!(t.rows[a as usize], [[0.0; 4]; 7]);
    }
}
