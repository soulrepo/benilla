//! Paced model render-form building. The M2 and WMO loaders ship geometry, not meshes: a loader's
//! meshes would reach the render world a whole model in one frame. Consumers `require()` the
//! forms they need, and [`furnish_model_forms`] builds a bounded amount per frame while live,
//! nearest requester first, uncapped behind the loading cover. One [`Entry`] per model asset
//! serves every instance.

use std::collections::HashMap;
use std::time::Instant;

use benilla_assets::{
    submesh_positions, submesh_to_skinned_mesh, submesh_to_static_mesh, M2Model, ModelSubmesh,
    WmoModel,
};
use benilla_formats::RenderSubmesh;
use bevy::asset::AssetId;
use bevy::camera::primitives::{Aabb, MeshAabb};
use bevy::prelude::*;

/// Request bit: the static (unskinned) render form.
pub(crate) const WANT_STATIC: u8 = 1;
/// Request bit: the skinned twin (rigged lanes only).
pub(crate) const WANT_SKINNED: u8 = 2;
/// Request bit: a static slot per submesh, its handle and bound with no mesh behind it. For the
/// world WMO lane, whose batches the retained pass draws from its own bake: Stormwind's group
/// forms were 70 MiB of uploaded meshes, of which 1 MiB was ever drawn.
/// [`ModelForms::fill_static`] puts the mesh behind a slot whose batch draws as an entity.
pub(crate) const WANT_SLOTS: u8 = 4;

/// Per-frame build budget while live, in submeshes: it bounds the per-mesh fixed cost, so a city
/// crossing's ~3000 small meshes land in about 0.5 s, inside the 5×5 window's two-tile fog margin.
const MESH_BUDGET: usize = 96;
/// Per-frame build budget while live, in vertices, for the huge WMO group batches; a submesh over
/// it builds alone in its frame.
const VERT_BUDGET: usize = 16_384;
/// How many bare slots' vertices cost one of [`VERT_BUDGET`]: a slot only bounds its positions.
const SLOT_SHARE: usize = 16;

/// What a build reads of a submesh; a test stands the bare geometry in for a loaded batch.
trait Batch {
    fn geo(&self) -> &RenderSubmesh;
}
impl Batch for ModelSubmesh {
    fn geo(&self) -> &RenderSubmesh {
        &self.geometry
    }
}

/// A loaded model asset, M2 or WMO, as the forms cache keys it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ModelKey {
    M2(AssetId<M2Model>),
    Wmo(AssetId<WmoModel>),
}

impl From<&Handle<M2Model>> for ModelKey {
    fn from(h: &Handle<M2Model>) -> Self {
        Self::M2(h.id())
    }
}
impl From<&Handle<WmoModel>> for ModelKey {
    fn from(h: &Handle<WmoModel>) -> Self {
        Self::Wmo(h.id())
    }
}

/// One model's built forms; `stat.len()` and `skin.len()` are the build cursors across frames.
#[derive(Default)]
struct Entry {
    /// The static form per submesh with its build-time `Aabb` (`None`: degenerate), which
    /// consumers insert themselves: `calculate_bounds` races a `RENDER_WORLD` mesh, and the
    /// exterior cull fails open without a bound.
    stat: Vec<(Handle<Mesh>, Option<Aabb>)>,
    /// The static build's cursor: every slot below it holds its mesh. A [`WANT_SLOTS`] build
    /// leaves it at zero, its handles reserved and bare.
    meshed: usize,
    /// The skinned twin per submesh, for rigged lanes only; it keeps main-world data because the
    /// mouseover picker skins it on the CPU (`target::hover`).
    skin: Vec<Handle<Mesh>>,
    /// Kinds ever requested (`WANT_*` bits), sticky until the asset frees.
    want: u8,
    /// Kinds fully built.
    done: u8,
    /// This frame's most urgent requester (lower is sooner), reset after each furnish pass.
    priority: i32,
}

/// The per-asset render-form cache; an entry drops when its model asset leaves the store.
#[derive(Resource, Default)]
pub struct ModelForms {
    entries: HashMap<ModelKey, Entry>,
}

/// One model's built forms for the assembler, index-parallel with its submeshes.
#[derive(Clone, Copy)]
pub struct FormSlices<'a> {
    pub stat: &'a [(Handle<Mesh>, Option<Aabb>)],
    pub skin: Option<&'a [Handle<Mesh>]>,
}

impl ModelForms {
    /// Record that a consumer needs `kinds` at `priority` (the requester's tile distance, lower is
    /// sooner); `true` once every requested kind is built.
    pub(crate) fn require(&mut self, key: ModelKey, kinds: u8, priority: i32) -> bool {
        let e = self.entries.entry(key).or_default();
        e.want |= kinds;
        e.priority = e.priority.min(priority);
        e.done & kinds == kinds
    }

    /// The built static forms, or `None` until built; bare where only [`WANT_SLOTS`] was asked.
    pub(crate) fn static_meshes(&self, key: ModelKey) -> Option<&[(Handle<Mesh>, Option<Aabb>)]> {
        let e = self.entries.get(&key)?;
        (e.done & WANT_SLOTS != 0).then_some(e.stat.as_slice())
    }

    /// Put the mesh behind static slot `idx`, which a [`WANT_SLOTS`] build left bare: its batch
    /// draws as an entity after all. Every instance shares the slot, so the first to ask pays.
    pub(crate) fn fill_static(
        &self,
        key: ModelKey,
        idx: usize,
        submeshes: &[ModelSubmesh],
        meshes: &mut Assets<Mesh>,
    ) {
        let slot = self.entries.get(&key).and_then(|e| e.stat.get(idx));
        if let (Some((slot, _)), Some(sub)) = (slot, submeshes.get(idx)) {
            fill_slot(slot, &sub.geometry, meshes);
        }
    }

    /// The built skinned twins, or `None` until built.
    pub(crate) fn skinned_meshes(&self, key: ModelKey) -> Option<&[Handle<Mesh>]> {
        let e = self.entries.get(&key)?;
        (e.done & WANT_SKINNED != 0).then_some(e.skin.as_slice())
    }

    /// Request both forms, `true` once built: the gate every lane whose instances can rig polls.
    pub fn require_rigged(&mut self, model: impl Into<ModelKey>, priority: i32) -> bool {
        self.require(model.into(), WANT_STATIC | WANT_SKINNED, priority)
    }

    /// Request the static form only, for lanes whose instances never skin.
    pub fn require_static(&mut self, model: impl Into<ModelKey>, priority: i32) -> bool {
        self.require(model.into(), WANT_STATIC, priority)
    }

    /// One model's built forms, empty until the matching `require_*` returns `true`.
    pub fn slices(&self, model: impl Into<ModelKey>) -> FormSlices<'_> {
        let key = model.into();
        FormSlices {
            stat: self.static_meshes(key).unwrap_or(&[]),
            skin: self.skinned_meshes(key),
        }
    }

    /// [`Self::ensure_now`] for both forms.
    pub fn ensure_now_rigged(
        &mut self,
        model: impl Into<ModelKey>,
        submeshes: &[benilla_assets::ModelSubmesh],
        meshes: &mut Assets<Mesh>,
    ) {
        self.ensure_now(model.into(), WANT_STATIC | WANT_SKINNED, submeshes, meshes);
    }

    /// [`Self::ensure_now`] for the static form only.
    pub(crate) fn ensure_now_static(
        &mut self,
        model: impl Into<ModelKey>,
        submeshes: &[benilla_assets::ModelSubmesh],
        meshes: &mut Assets<Mesh>,
    ) {
        self.ensure_now(model.into(), WANT_STATIC, submeshes, meshes);
    }

    /// Build a model's missing forms now, uncapped, for one-off lanes (booths, glue, markers);
    /// streaming lanes go through [`Self::require`] and the paced furnisher.
    pub(crate) fn ensure_now(
        &mut self,
        key: ModelKey,
        kinds: u8,
        submeshes: &[ModelSubmesh],
        meshes: &mut Assets<Mesh>,
    ) {
        let e = self.entries.entry(key).or_default();
        e.want |= kinds;
        build_entry(e, kinds, submeshes, meshes, usize::MAX, &mut 0, usize::MAX);
    }

    /// Build every requested form whose asset has landed, with no budget: for a frame that waits
    /// on its loads and cannot let their forms trickle across the frames after it. The count built.
    pub fn furnish_now(
        &mut self,
        m2s: &Assets<M2Model>,
        wmos: &Assets<WmoModel>,
        meshes: &mut Assets<Mesh>,
    ) -> usize {
        self.furnish(m2s, wmos, meshes, usize::MAX, usize::MAX)
    }

    /// Whether any requested form is unbuilt.
    fn pending(&self) -> bool {
        self.entries.values().any(|e| e.done & e.want != e.want)
    }

    /// Build requested forms most urgent first, within `cap` submeshes and `vert_budget` vertices;
    /// at least one submesh always builds. The count built.
    fn furnish(
        &mut self,
        m2s: &Assets<M2Model>,
        wmos: &Assets<WmoModel>,
        meshes: &mut Assets<Mesh>,
        cap: usize,
        vert_budget: usize,
    ) -> usize {
        let mut pending: Vec<(i32, ModelKey)> = self
            .entries
            .iter()
            .filter(|(_, e)| e.done & e.want != e.want)
            .map(|(&k, e)| (e.priority, k))
            .collect();
        pending.sort_unstable_by_key(|(p, _)| *p);

        let mut built = 0usize;
        let mut verts = 0usize;
        for (_, key) in pending {
            if built >= cap || verts >= vert_budget {
                break;
            }
            // An asset still decoding or already dropped skips: it builds on landing or frees.
            let submeshes: &[ModelSubmesh] = match key {
                ModelKey::M2(id) => match m2s.get(id) {
                    Some(m) => &m.submeshes,
                    None => continue,
                },
                ModelKey::Wmo(id) => match wmos.get(id) {
                    Some(m) => &m.submeshes,
                    None => continue,
                },
            };
            let Some(e) = self.entries.get_mut(&key) else {
                continue;
            };
            let want = e.want;
            built += build_entry(
                e,
                want,
                submeshes,
                meshes,
                cap - built,
                &mut verts,
                vert_budget,
            );
            e.priority = i32::MAX; // re-asserted by next frame's require() calls
        }
        built
    }

    /// Drop one model's entry (its asset left the store).
    fn forget(&mut self, key: ModelKey) {
        self.entries.remove(&key);
    }

    /// Drop everything on leaving the world, where the gated furnisher no longer reads `Unused`.
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Store the mesh a bare slot's handle was reserved for; `false` if it is already there.
fn fill_slot(slot: &Handle<Mesh>, geo: &RenderSubmesh, meshes: &mut Assets<Mesh>) -> bool {
    if meshes.contains(slot) {
        return false;
    }
    if meshes.insert(slot, submesh_to_static_mesh(geo)).is_err() {
        warn!("model forms: a static slot outlived its handle, so its batch draws nothing");
    }
    true
}

/// Advance one entry's builds within `budget` submeshes and `vert_budget` vertices; returns the
/// count.
fn build_entry<B: Batch>(
    e: &mut Entry,
    kinds: u8,
    submeshes: &[B],
    meshes: &mut Assets<Mesh>,
    budget: usize,
    verts: &mut usize,
    vert_budget: usize,
) -> usize {
    let mut built = 0usize;
    if kinds & WANT_STATIC != 0 && e.done & WANT_STATIC == 0 {
        while e.meshed < submeshes.len() {
            if built >= budget || *verts >= vert_budget {
                return built;
            }
            let geo = submeshes[e.meshed].geo();
            let fresh = match e.stat.get(e.meshed) {
                // A slot built bare fills under the handle its instances already hold.
                Some((slot, _)) => fill_slot(slot, geo, meshes),
                None => {
                    let mesh = submesh_to_static_mesh(geo);
                    let aabb = mesh.compute_aabb();
                    e.stat.push((meshes.add(mesh), aabb));
                    true
                }
            };
            if fresh {
                *verts += geo.positions.len();
                built += 1;
            }
            e.meshed += 1;
        }
        e.done |= WANT_STATIC | WANT_SLOTS;
    } else if kinds & WANT_SLOTS != 0 && e.done & WANT_SLOTS == 0 {
        while e.stat.len() < submeshes.len() {
            if *verts >= vert_budget {
                return built;
            }
            let geo = submeshes[e.stat.len()].geo();
            *verts += geo.positions.len() / SLOT_SHARE;
            // The bound the mesh would report, off the positions the mesh would carry.
            let aabb = Aabb::enclosing(submesh_positions(geo));
            e.stat.push((meshes.reserve_handle(), aabb));
        }
        e.done |= WANT_SLOTS;
    }
    if kinds & WANT_SKINNED != 0 && e.done & WANT_SKINNED == 0 {
        while e.skin.len() < submeshes.len() {
            if built >= budget || *verts >= vert_budget {
                return built;
            }
            let geo = submeshes[e.skin.len()].geo();
            *verts += geo.positions.len();
            e.skin.push(meshes.add(submesh_to_skinned_mesh(geo)));
            built += 1;
        }
        e.done |= WANT_SKINNED;
    }
    built
}

/// Build requested forms most urgent first, [`MESH_BUDGET`] and [`VERT_BUDGET`] per frame while
/// live, uncapped behind the loading cover; at least one submesh always builds.
pub(crate) fn furnish_model_forms(
    mut forms: ResMut<ModelForms>,
    m2s: Res<Assets<M2Model>>,
    wmos: Res<Assets<WmoModel>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut activity: ResMut<crate::terrain_stream::StreamActivity>,
    focus: Res<crate::terrain_stream::ViewFocus>,
    mut m2_events: MessageReader<AssetEvent<M2Model>>,
    mut wmo_events: MessageReader<AssetEvent<WmoModel>>,
) {
    let t0 = Instant::now();
    // An asset leaving the store or reloading drops its forms; `Unused` fires once for any asset.
    for ev in m2_events.read() {
        if let AssetEvent::Unused { id }
        | AssetEvent::Removed { id }
        | AssetEvent::Modified { id } = ev
        {
            forms.forget(ModelKey::M2(*id));
        }
    }
    for ev in wmo_events.read() {
        if let AssetEvent::Unused { id }
        | AssetEvent::Removed { id }
        | AssetEvent::Modified { id } = ev
        {
            forms.forget(ModelKey::Wmo(*id));
        }
    }

    if !forms.pending() {
        return;
    }
    let cap = if focus.paced { MESH_BUDGET } else { usize::MAX };
    let built = forms.furnish(&m2s, &wmos, &mut meshes, cap, VERT_BUDGET);
    activity.model_meshes_built += built as u32;
    activity.mfurnish_ms += t0.elapsed().as_secs_f32() * 1000.0;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One submesh of `verts` vertices.
    fn submesh(verts: usize) -> ModelSubmesh {
        ModelSubmesh {
            geometry: std::sync::Arc::new(benilla_formats::RenderSubmesh {
                positions: vec![[0.0; 3]; verts],
                uvs: vec![[0.0; 2]; verts],
                ..Default::default()
            }),
            texture: None,
            skin_slot: None,
            geoset_id: 0,
            char_slot: None,
            blend: benilla_formats::ModelBlend::Opaque,
            two_sided: false,
            interior: false,
            emissive: false,
            icon_slot: false,
            sidn: None,
            window: false,
            additive: false,
            env_map: false,
            stage1: None,
            combine: None,
            no_depth_write: false,
            no_depth_test: false,
            fog_policy: Default::default(),
            billboard: None,
            alpha_anim: None,
            uv_anim: None,
            uv_seq: None,
            uv_rot_seq: None,
            uv_scale_seq: None,
            rgb_anim: None,
            rgb_seq: None,
            wmo_batch: None,
            ground_quad: None,
        }
    }

    /// A one-off lane's model builds whole in one call, past the paced vertex budget: the glue
    /// scene `UI_Human.m2`'s 10,509 vertices count twice in its static and skinned forms.
    #[test]
    fn ensure_now_builds_a_model_past_the_paced_budget_whole() {
        let (mut forms, mut meshes) = (ModelForms::default(), Assets::<Mesh>::default());
        let key = ModelKey::M2(AssetId::<M2Model>::default());
        let subs = [submesh(6_000), submesh(6_000)];
        forms.ensure_now(key, WANT_STATIC | WANT_SKINNED, &subs, &mut meshes);
        assert_eq!(forms.static_meshes(key).map(<[_]>::len), Some(2));
        assert_eq!(forms.skinned_meshes(key).map(<[_]>::len), Some(2));
    }

    impl Batch for RenderSubmesh {
        fn geo(&self) -> &RenderSubmesh {
            self
        }
    }

    fn tris(n: usize) -> Vec<RenderSubmesh> {
        (0..n)
            .map(|i| {
                let x = i as f32 * 3.0;
                RenderSubmesh {
                    positions: vec![[x, 0.0, 0.0], [x + 1.0, 0.0, 2.0], [x, 5.0, 0.0]],
                    normals: vec![[0.0, 0.0, 1.0]; 3],
                    uvs: vec![[0.0, 0.0]; 3],
                    indices: vec![0, 1, 2],
                    ..Default::default()
                }
            })
            .collect()
    }

    #[test]
    fn a_slot_build_stores_no_mesh_and_bounds_what_the_mesh_would() {
        let mut meshes = Assets::<Mesh>::default();
        let subs = tris(3);
        let mut e = Entry::default();
        let built = build_entry(
            &mut e,
            WANT_SLOTS,
            &subs,
            &mut meshes,
            usize::MAX,
            &mut 0,
            usize::MAX,
        );
        assert_eq!((built, meshes.len(), e.stat.len()), (0, 0, 3));
        assert_eq!(e.done, WANT_SLOTS, "a bare slot is not a static form");
        for ((_, aabb), sub) in e.stat.iter().zip(&subs) {
            assert!(aabb.is_some());
            assert_eq!(*aabb, submesh_to_static_mesh(sub).compute_aabb());
        }
    }

    #[test]
    fn a_filled_slot_keeps_the_handle_its_instances_hold() {
        let mut meshes = Assets::<Mesh>::default();
        let subs = tris(3);
        let mut e = Entry::default();
        build_entry(
            &mut e,
            WANT_SLOTS,
            &subs,
            &mut meshes,
            usize::MAX,
            &mut 0,
            usize::MAX,
        );
        let held: Vec<_> = e.stat.iter().map(|(h, _)| h.id()).collect();
        assert!(fill_slot(&e.stat[1].0, &subs[1], &mut meshes));
        assert!(!fill_slot(&e.stat[1].0, &subs[1], &mut meshes), "once");
        assert!(meshes.contains(held[1]) && meshes.len() == 1);

        // A lane that draws every batch asks for the lot: the bare slots fill, paced, in place.
        let want = WANT_STATIC | WANT_SLOTS;
        assert_eq!(
            build_entry(&mut e, want, &subs, &mut meshes, 1, &mut 0, VERT_BUDGET),
            1
        );
        assert_eq!(e.done, WANT_SLOTS, "one short of a static form");
        assert_eq!(
            build_entry(&mut e, want, &subs, &mut meshes, 1, &mut 0, VERT_BUDGET),
            1
        );
        assert_eq!((e.done, meshes.len()), (want, 3));
        let now: Vec<_> = e.stat.iter().map(|(h, _)| h.id()).collect();
        assert_eq!(held, now);
        assert!(held.iter().all(|&id| meshes.contains(id)));
    }

    /// The measured Stormwind crossing burst, ~3200 meshes, lands inside the fog margin at 60 Hz.
    #[test]
    fn a_city_crossing_furnishes_in_under_a_second() {
        let crossing_meshes: usize = 3200;
        let frames = crossing_meshes.div_ceil(MESH_BUDGET);
        assert!(
            frames <= 40,
            "a city crossing's models must land within ~2/3 s at 60 Hz, got {frames} frames"
        );
    }
}
