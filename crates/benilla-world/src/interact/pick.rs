//! The shared ray caster: the pick-geometry declarations and the triangle-accurate cast. It casts
//! against resident geometry ([`PickMesh`]) because the render meshes are `RENDER_WORLD`-only, and
//! pick geometry is declared, never inferred from a bound.

use std::sync::Arc;

use benilla_assets::coords::wow_to_bevy;
use benilla_formats::RenderSubmesh;
use bevy::camera::primitives::Aabb;
use bevy::mesh::{Indices, VertexAttributeValues};
use bevy::platform::collections::HashSet;
use bevy::prelude::*;

use super::WorldObject;

/// The resident pick geometry of one drawn batch, shared with the model asset; the render mesh is
/// `RENDER_WORLD`-only. A keyed entity with neither this nor [`PickBox`] is not pickable.
#[derive(Component, Clone)]
pub struct PickMesh(pub Arc<RenderSubmesh>);

/// Declares that the entity's `Aabb` is its pick geometry: the model-less fallback cube, whose
/// cuboid is its bound. Declared, not inferred from a missing [`PickMesh`], because a WMO's MLIQ
/// pool is a drawn, identified mesh with no resident geometry whose bound spans its whole grid.
#[derive(Component, Clone, Copy)]
pub struct PickBox;

/// One placement's batch inside a consolidated draw: its identity, resident geometry and world
/// pose, so the pick names the placement under the cursor rather than the draw.
#[derive(Clone)]
pub struct PickMember {
    /// One allocation per placement, shared by its batches.
    pub object: Arc<WorldObject>,
    pub geometry: Arc<RenderSubmesh>,
    /// The member's world pose (its placement transform), not relative to the draw's entity.
    pub transform: Transform,
}

/// The members of a blob, a consolidated draw that is still one entity (the static merge). The
/// entity keeps the broad phase (its union `Aabb`, its `ViewVisibility`); the members are the
/// narrow phase and the identity. A blob carries no [`PickMesh`], whose hit would name the blob.
#[derive(Component, Clone)]
pub struct PickBlob(pub Arc<[PickMember]>);

/// One hit from the identified cast, its identity resolved here since most of the static world has
/// no entity; `entity` is `Some` only when an entity owns the geometry.
pub struct ObjectHit {
    /// `None` only for an entity picked without a world identity (an equipped item's part).
    pub object: Option<WorldObject>,
    pub entity: Option<Entity>,
    pub hit: RayHit,
}

/// Geometry drawn with no entity to hang a [`PickMesh`] on ([`crate::static_gx`]). The lane answers
/// the ray itself, since only it knows what it drew, and reports only content it selected.
pub trait PickSource {
    /// Append the nearest hit per member along `ray`; `all_hits` asks for the whole ray.
    fn cast_objects(&self, ray: Ray3d, all_hits: bool, out: &mut Vec<(Arc<WorldObject>, RayHit)>);

    /// The distance to the nearest drawn batch along `ray` that occludes the mouse pick
    /// ([`occludes_pick`]); run every frame, so a lane keeps what it needs inline.
    fn nearest_occluder(&self, ray: Ray3d) -> Option<f32>;
}

/// Whether a drawn batch is the static-doodad geometry the reference's world trace tests
/// (`0x69c0f0`, the mouse pick's mask `0x1000114`): `0x69cdb0` queues a doodad def whose owner pair
/// `+0x180` is zero, a map doodad rather than a GameObject's, in mode 2 under bits 4 and
/// `0x1000000`, and mode 2 of `0x7089c0` tests the render submeshes, skipping any blend but 0
/// (`0x70903b`). The def is queued once flag `0x80` of `+0xc` is set, which the pending-doodad
/// drain sets once its model is loaded (`0x698c50`, `or byte [ebx+0xc],0x81` at `0x698cc1`). The
/// collision triangles, mode 3, need bit 1 or `0x100000`, which the pick's mask lacks.
pub fn occludes_pick(object: &WorldObject, geometry: &RenderSubmesh) -> bool {
    object.kind == crate::model_render::ModelKind::Doodad
        && geometry.blend == benilla_formats::ModelBlend::Opaque
        && !geometry.no_hit_test
}

/// One triangle-accurate hit; the normal follows the authored winding, not the ray.
pub struct RayHit {
    pub point: Vec3,
    pub normal: Vec3,
    pub distance: f32,
}

/// The query every mesh picker casts against.
pub type PickParts<'w, 's> = Query<
    'w,
    's,
    (
        Option<&'static PickMesh>,
        &'static GlobalTransform,
        &'static ViewVisibility,
        Option<&'static Aabb>,
        Has<PickBox>,
        Option<&'static PickBlob>,
    ),
>;

/// The nearest hit among `pickable` under the logical `cursor`: `(entity, world point, distance)`.
/// Only `pickable` can be hit, so a caller that passes only unit meshes clicks through a doodad.
pub fn pick_at_cursor(
    cursor: Vec2,
    camera: &Camera,
    cam_tf: &GlobalTransform,
    pickable: &HashSet<Entity>,
    parts: &PickParts,
) -> Option<(Entity, Vec3, f32)> {
    let ray = camera.viewport_to_world(cam_tf, cursor).ok()?;
    cast_pick_ray_impl(ray, pickable, parts, false, false)
        .into_iter()
        .next()
        .map(|(e, _, hit)| (e, hit.point, hit.distance))
}

/// The identified cast: the entity pick set (parts, boxes, blob members) and every entity-less
/// [`PickSource`], each culled by its own machinery, cast apart and merged nearest-first.
pub fn cast_object_ray(
    ray: Ray3d,
    pickable: &HashSet<Entity>,
    parts: &PickParts,
    objects: &Query<&WorldObject>,
    sources: &[&dyn PickSource],
    all_hits: bool,
) -> Vec<ObjectHit> {
    let mut out: Vec<ObjectHit> = cast_pick_ray_impl(ray, pickable, parts, all_hits, false)
        .into_iter()
        .map(|(entity, member, hit)| match member {
            // A blob member: its identity travels with the hit, and the blob entity is dropped.
            Some(object) => ObjectHit {
                object: Some((*object).clone()),
                entity: None,
                hit,
            },
            None => ObjectHit {
                object: objects.get(entity).ok().cloned(),
                entity: Some(entity),
                hit,
            },
        })
        .collect();
    let mut lane: Vec<(Arc<WorldObject>, RayHit)> = Vec::new();
    for source in sources {
        source.cast_objects(ray, all_hits, &mut lane);
    }
    out.extend(lane.into_iter().map(|(object, hit)| ObjectHit {
        object: Some((*object).clone()),
        entity: None,
        hit,
    }));
    out.sort_unstable_by(|a, b| a.hit.distance.total_cmp(&b.hit.distance));
    if !all_hits {
        out.truncate(1);
    }
    out
}

/// [`cast_object_ray`] through a screen pixel.
pub fn pick_object_at_cursor(
    cursor: Vec2,
    camera: &Camera,
    cam_tf: &GlobalTransform,
    pickable: &HashSet<Entity>,
    parts: &PickParts,
    objects: &Query<&WorldObject>,
    sources: &[&dyn PickSource],
) -> Option<ObjectHit> {
    let ray = camera.viewport_to_world(cam_tf, cursor).ok()?;
    cast_object_ray(ray, pickable, parts, objects, sources, false)
        .into_iter()
        .next()
}

/// Two-pass mouse pick against `pickable`'s resident geometry (the reference's resolve
/// `0x7089c0`): runs a single broad-phase scan over `pickable`, checks exact pass-1 geometry
/// nearest-first, and only when pass 1 hits nothing and `allow_inflated` is true tests the
/// inflated 1-model-unit halo on the already-filtered candidates (returning all pass-2 hits for
/// priority ranking). Triangles test two-sided, and an entity with neither [`PickMesh`] nor
/// [`PickBox`] is never hit.
pub fn cast_pick_ray(
    ray: Ray3d,
    pickable: &HashSet<Entity>,
    parts: &PickParts,
    allow_inflated: bool,
) -> (Option<(f32, Entity)>, Vec<(Entity, RayHit)>) {
    thread_local! {
        static TWO_PASS_CANDS: std::cell::RefCell<Vec<(f32, Option<f32>, Entity)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    let (origin, dir) = (ray.origin, *ray.direction);
    TWO_PASS_CANDS.with(|cell| {
        let mut cands = cell.borrow_mut();
        cands.clear();
        for &entity in pickable {
            let Ok((mesh, gt, vis, aabb, is_box, blob)) = parts.get(entity) else {
                continue;
            };
            if !vis.get() {
                continue;
            }
            let (inflated_t, exact_t) = match (aabb, mesh, is_box, blob) {
                (Some(aabb), _, _, Some(_))
                | (Some(aabb), Some(_), _, None)
                | (Some(aabb), None, true, None) => {
                    if allow_inflated {
                        let bound = Aabb {
                            center: aabb.center,
                            half_extents: aabb.half_extents + bevy::math::Vec3A::ONE,
                        };
                        let (imin, imax) = world_aabb(&bound, gt);
                        let Some(it) = ray_aabb(origin, dir, imin, imax) else {
                            continue;
                        };
                        let (emin, emax) = world_aabb(aabb, gt);
                        let et = ray_aabb(origin, dir, emin, emax);
                        (it, et)
                    } else {
                        let (emin, emax) = world_aabb(aabb, gt);
                        let Some(et) = ray_aabb(origin, dir, emin, emax) else {
                            continue;
                        };
                        (et, Some(et))
                    }
                }
                (None, _, _, Some(_)) | (None, Some(_), _, None) => (0.0, Some(0.0)),
                (_, None, _, None) => continue,
            };
            cands.push((inflated_t, exact_t, entity));
        }

        // Pass 1: exact geometry, nearest wins.
        if cands.len() > 1 {
            cands.sort_unstable_by(|a, b| {
                a.1.unwrap_or(f32::INFINITY)
                    .total_cmp(&b.1.unwrap_or(f32::INFINITY))
            });
        }
        let mut best: Option<(f32, Entity)> = None;
        for &(_, exact_t, entity) in cands.iter() {
            let Some(entry) = exact_t else { break };
            if best.is_some_and(|(bt, _)| bt < entry) {
                break;
            }
            let Ok((mesh, gt, _, _, _, blob)) = parts.get(entity) else {
                continue;
            };
            if let Some(blob) = blob {
                for m in blob.0.iter() {
                    let mgt = GlobalTransform::from(m.transform);
                    if let Some(h) = ray_submesh(&m.geometry, &mgt, origin, dir, false) {
                        if best.is_none_or(|(bt, _)| h.distance < bt) {
                            best = Some((h.distance, entity));
                        }
                    }
                }
                continue;
            }
            let hit_dist = match mesh {
                Some(m) => ray_submesh(&m.0, gt, origin, dir, false).map(|h| h.distance),
                None => Some(entry),
            };
            if let Some(d) = hit_dist {
                if best.is_none_or(|(bt, _)| d < bt) {
                    best = Some((d, entity));
                }
            }
        }
        if best.is_some() || !allow_inflated {
            return (best, Vec::new());
        }

        // Pass 2: inflated halo on the already-filtered broad-phase candidates.
        let mut hits: Vec<(Entity, RayHit)> = Vec::new();
        for &(entry, _, entity) in cands.iter() {
            let Ok((mesh, gt, _, _, _, blob)) = parts.get(entity) else {
                continue;
            };
            if let Some(blob) = blob {
                for m in blob.0.iter() {
                    let mgt = GlobalTransform::from(m.transform);
                    if let Some(h) = ray_submesh(&m.geometry, &mgt, origin, dir, true) {
                        hits.push((entity, h));
                    }
                }
                continue;
            }
            let hit = match mesh {
                Some(m) => ray_submesh(&m.0, gt, origin, dir, true),
                None => Some(RayHit {
                    point: origin + dir * entry,
                    normal: -dir,
                    distance: entry,
                }),
            };
            if let Some(h) = hit {
                hits.push((entity, h));
            }
        }
        if hits.len() > 1 {
            hits.sort_unstable_by(|a, b| a.1.distance.total_cmp(&b.1.distance));
        }
        (None, hits)
    })
}

/// The entity walk; a blob hit carries its member's identity ([`PickBlob`]).
fn cast_pick_ray_impl(
    ray: Ray3d,
    pickable: &HashSet<Entity>,
    parts: &PickParts,
    all_hits: bool,
    inflate: bool,
) -> Vec<(Entity, Option<Arc<WorldObject>>, RayHit)> {
    thread_local! {
        static PICK_CANDS: std::cell::RefCell<Vec<(f32, Entity)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    let (origin, dir) = (ray.origin, *ray.direction);
    PICK_CANDS.with(|cell| {
        let mut candidates = cell.borrow_mut();
        candidates.clear();
        for &entity in pickable {
            let Ok((mesh, gt, vis, aabb, is_box, blob)) = parts.get(entity) else {
                continue;
            };
            if !vis.get() {
                continue; // not drawn in any view this frame
            }
            // A blob's authored bound (`NoAutoAabb`) is its members' union; a blob with no bound is
            // narrow-tested unconditionally, like a bound-less part.
            let entry = match (aabb, mesh, is_box, blob) {
                (Some(aabb), _, _, Some(_)) => {
                    let bound = if inflate {
                        Aabb {
                            center: aabb.center,
                            half_extents: aabb.half_extents + bevy::math::Vec3A::ONE,
                        }
                    } else {
                        *aabb
                    };
                    let (min, max) = world_aabb(&bound, gt);
                    match ray_aabb(origin, dir, min, max) {
                        Some(t) => t,
                        None => continue,
                    }
                }
                (None, _, _, Some(_)) => 0.0,
                (Some(aabb), Some(_), _, None) | (Some(aabb), None, true, None) => {
                    // The halo moves a vertex at most 1 model-unit in local space, so the bound grown
                    // by that never clips it.
                    let bound = if inflate {
                        Aabb {
                            center: aabb.center,
                            half_extents: aabb.half_extents + bevy::math::Vec3A::ONE,
                        }
                    } else {
                        *aabb
                    };
                    let (min, max) = world_aabb(&bound, gt);
                    match ray_aabb(origin, dir, min, max) {
                        Some(t) => t,
                        None => continue,
                    }
                }
                (None, Some(_), _, None) => 0.0,
                // No pick geometry (a liquid surface), or a `PickBox` with no bound: not pickable.
                (_, None, _, None) => continue,
            };
            candidates.push((entry, entity));
        }
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut hits: Vec<(Entity, Option<Arc<WorldObject>>, RayHit)> = Vec::new();
        let mut best = f32::INFINITY;
        for &(entry, entity) in candidates.iter() {
            if !all_hits && best < entry {
                break; // every remaining box starts beyond the confirmed nearest hit
            }
            let Ok((mesh, gt, _, _, _, blob)) = parts.get(entity) else {
                continue;
            };
            if let Some(blob) = blob {
                // The hit is the member under the cursor, cast at the member's own world pose.
                for m in blob.0.iter() {
                    let gt = GlobalTransform::from(m.transform);
                    if let Some(h) = ray_submesh(&m.geometry, &gt, origin, dir, inflate) {
                        best = best.min(h.distance);
                        hits.push((entity, Some(m.object.clone()), h));
                    }
                }
                continue;
            }
            let hit = match mesh {
                Some(m) => ray_submesh(&m.0, gt, origin, dir, inflate),
                // A `PickBox`: its box entry is its surface (grown by the halo when inflated).
                None => Some(RayHit {
                    point: origin + dir * entry,
                    normal: -dir,
                    distance: entry,
                }),
            };
            if let Some(h) = hit {
                best = best.min(h.distance);
                hits.push((entity, None, h));
            }
        }
        hits.sort_unstable_by(|a, b| a.2.distance.total_cmp(&b.2.distance));
        if !all_hits {
            // A blob contributes one hit per member, so truncate after the sort, not per entity.
            hits.truncate(1);
        }
        hits
    })
}

/// The narrow phase for one part, in model-local space: the ray mapped through the inverse affine
/// keeps its parameter, so a local `t` is the world distance. Vertices take the render form's own
/// bake (`wow_to_bevy`, a billboard card centred at its pivot). With `inflate`, each vertex also
/// moves by its authored normal, raw (the reference's `skinned_pos + rot·normal`); a submesh
/// without normals then reports a miss. A unit out of the hit test ([`RenderSubmesh::no_hit_test`])
/// is never hit, as the reference skips it before its triangles (`0x70902f`).
fn ray_submesh(
    geo: &RenderSubmesh,
    gt: &GlobalTransform,
    origin: Vec3,
    dir: Vec3,
    inflate: bool,
) -> Option<RayHit> {
    if geo.no_hit_test {
        return None;
    }
    if inflate && geo.normals.len() != geo.positions.len() {
        return None; // no authored normals, no halo
    }
    let inv = gt.affine().inverse();
    let local_origin = inv.transform_point3(origin);
    let local_dir = inv.transform_vector3(dir);
    let center = geo
        .billboard
        .as_ref()
        .map_or(Vec3::ZERO, |b| wow_to_bevy(b.pivot));
    let pos = |i: u32| {
        let p = wow_to_bevy(*geo.positions.get(i as usize)?) - center;
        Some(if inflate {
            p + wow_to_bevy(geo.normals[i as usize])
        } else {
            p
        })
    };
    let mut nearest: Option<(f32, [Vec3; 3])> = None;
    for t in geo.indices.as_chunks::<3>().0 {
        let (Some(a), Some(b), Some(c)) = (pos(t[0]), pos(t[1]), pos(t[2])) else {
            continue; // an out-of-range index: skip the triangle, not the model
        };
        let tri = [a, b, c];
        if let Some(d) = ray_triangle(local_origin, local_dir, &tri) {
            if nearest.is_none_or(|(nd, _)| d < nd) {
                nearest = Some((d, tri));
            }
        }
    }
    let (t, tri) = nearest?;
    let world = tri.map(|v| gt.transform_point(v));
    let normal = (world[1] - world[0])
        .cross(world[2] - world[0])
        .normalize_or_zero();
    Some(RayHit {
        point: origin + dir * t,
        normal,
        distance: t,
    })
}

/// The narrow phase for one skinned part: skin its vertices directly through `palettes`' 3×4
/// rig-relative joint rows (as GPU skinning applies them) into `scratch`, reject via the skinned
/// AABB before testing triangles, and return the nearest triangle hit closer than `max_t`.
/// With `inflate`, each vertex also moves by its skinned normal, un-normalized: a halo of 1
/// model-unit times the palette's scale (the reference's `skinned_pos + rot(palette)·normal`).
#[allow(clippy::too_many_arguments)]
pub fn ray_posed_mesh(
    mesh_assets: &Assets<Mesh>,
    mesh_id: AssetId<Mesh>,
    palettes: &crate::rig_palette::RigPalettes,
    slot: u16,
    bones: usize,
    origin: Vec3,
    dir: Vec3,
    inflate: bool,
    max_t: f32,
    scratch: &mut Vec<Vec3>,
    halo_possible: Option<&mut bool>,
) -> Option<f32> {
    if let Some(flag) = halo_possible {
        let Some((rig_origin, rows)) = palettes.slot_rows(slot, bones) else {
            *flag = false;
            return None;
        };
        return ray_posed_mesh_rows(
            mesh_assets,
            mesh_id,
            rig_origin,
            rows,
            origin,
            dir,
            inflate,
            max_t,
            scratch,
            Some(flag),
        );
    }
    let (rig_origin, rows) = palettes.slot_rows(slot, bones)?;
    ray_posed_mesh_rows(
        mesh_assets,
        mesh_id,
        rig_origin,
        rows,
        origin,
        dir,
        inflate,
        max_t,
        scratch,
        None,
    )
}

/// Per-bone local-space position AABB for one skinned mesh: the convex hull of every vertex
/// influenced by `bone` with positive weight.
#[derive(Clone, Copy)]
struct BoneBound {
    bone: u16,
    min: Vec3,
    max: Vec3,
}

/// Cached pre-skinning bounds for one skinned `Mesh` asset, enabling O(bones) AABB rejection
/// before touching any vertices in [`ray_posed_mesh_rows`].
struct SkinnedMeshBounds {
    bones: Box<[BoneBound]>,
    /// False if any vertex has negative weights, weights summing > 1.005, or non-finite inputs.
    can_bound: bool,
    /// True if any vertex's active weights sum < 0.9999 (so the zero origin enters its convex hull).
    has_sub_unit_weight: bool,
    has_normals: bool,
    max_normal_len: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MeshBoundKey {
    mesh_id: AssetId<Mesh>,
    pos_ptr: usize,
    pos_len: usize,
    jnt_ptr: usize,
    wgt_ptr: usize,
    nrm_ptr: usize,
    nrm_len: usize,
    sample_pos: [[u32; 3]; 3],
    sample_jnt: [[u16; 4]; 3],
}

fn mesh_bound_key(
    mesh_id: AssetId<Mesh>,
    positions: &[[f32; 3]],
    joints: &[[u16; 4]],
    weights: &[[f32; 4]],
    normals: Option<&[[f32; 3]]>,
) -> MeshBoundKey {
    let last = positions.len() - 1;
    let mid = positions.len() / 2;
    let idxs = [0, mid, last];
    let sample_pos = idxs.map(|i| {
        let p = positions[i];
        [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]
    });
    let sample_jnt = idxs.map(|i| joints.get(i).copied().unwrap_or([0; 4]));
    let (nrm_ptr, nrm_len) = normals.map_or((0, 0), |n| (n.as_ptr() as usize, n.len()));
    MeshBoundKey {
        mesh_id,
        pos_ptr: positions.as_ptr() as usize,
        pos_len: positions.len(),
        jnt_ptr: joints.as_ptr() as usize,
        wgt_ptr: weights.as_ptr() as usize,
        nrm_ptr,
        nrm_len,
        sample_pos,
        sample_jnt,
    }
}

fn build_skinned_mesh_bounds(
    positions: &[[f32; 3]],
    joints: &[[u16; 4]],
    weights: &[[f32; 4]],
    normals: Option<&[[f32; 3]]>,
) -> SkinnedMeshBounds {
    let mut bones: Vec<BoneBound> = Vec::new();
    let mut can_bound = true;
    let mut has_sub_unit_weight = false;

    for ((p, j), w) in positions.iter().zip(joints.iter()).zip(weights.iter()) {
        let pos = Vec3::new(p[0], p[1], p[2]);
        if !pos.is_finite() {
            can_bound = false;
            break;
        }
        let mut wsum = 0.0f32;
        for k in 0..4 {
            let s = w[k];
            if !s.is_finite() || s < 0.0 {
                can_bound = false;
                break;
            }
            if s > 0.0 {
                wsum += s;
                let bone = j[k];
                if let Some(bb) = bones.iter_mut().find(|bb| bb.bone == bone) {
                    bb.min = bb.min.min(pos);
                    bb.max = bb.max.max(pos);
                } else {
                    bones.push(BoneBound {
                        bone,
                        min: pos,
                        max: pos,
                    });
                }
            }
        }
        if !can_bound {
            break;
        }
        if wsum > 1.005 {
            can_bound = false;
            break;
        }
        if wsum < 0.9999 {
            has_sub_unit_weight = true;
        }
    }

    let (has_normals, max_normal_len) = match normals {
        Some(ns) if ns.len() == positions.len() => {
            let mut max_sq = 0.0f32;
            let mut ok = true;
            for n in ns {
                let sq = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
                if !sq.is_finite() {
                    ok = false;
                    break;
                }
                max_sq = max_sq.max(sq);
            }
            if !ok {
                can_bound = false;
                (true, 1.0)
            } else {
                (true, max_sq.sqrt())
            }
        }
        _ => (false, 0.0),
    };

    if bones.is_empty() {
        can_bound = false;
    }

    SkinnedMeshBounds {
        bones: bones.into_boxed_slice(),
        can_bound,
        has_sub_unit_weight,
        has_normals,
        max_normal_len,
    }
}

fn with_skinned_mesh_bounds<R>(
    mesh_id: AssetId<Mesh>,
    positions: &[[f32; 3]],
    joints: &[[u16; 4]],
    weights: &[[f32; 4]],
    normals: Option<&[[f32; 3]]>,
    f: impl FnOnce(&SkinnedMeshBounds) -> R,
) -> R {
    thread_local! {
        static CACHE: std::cell::RefCell<bevy::platform::collections::HashMap<MeshBoundKey, SkinnedMeshBounds>> =
            std::cell::RefCell::new(bevy::platform::collections::HashMap::default());
    }
    let key = mesh_bound_key(mesh_id, positions, joints, weights, normals);
    CACHE.with(|cell| {
        let mut map = cell.borrow_mut();
        if !map.contains_key(&key) {
            if map.len() >= 4096 {
                map.clear();
            }
            let built = build_skinned_mesh_bounds(positions, joints, weights, normals);
            map.insert(key, built);
        }
        f(map.get(&key).expect("just inserted"))
    })
}

/// Transform a bone's local AABB through its 3×4 rig-relative matrix rows (Arvo's method).
#[inline]
fn transform_bone_aabb(r0: [f32; 4], r1: [f32; 4], r2: [f32; 4], min: Vec3, max: Vec3) -> (Vec3, Vec3) {
    let c = (min + max) * 0.5;
    let e = (max - min) * 0.5;
    let cx = r0[0] * c.x + r0[1] * c.y + r0[2] * c.z + r0[3];
    let cy = r1[0] * c.x + r1[1] * c.y + r1[2] * c.z + r1[3];
    let cz = r2[0] * c.x + r2[1] * c.y + r2[2] * c.z + r2[3];
    let ex = r0[0].abs() * e.x + r0[1].abs() * e.y + r0[2].abs() * e.z;
    let ey = r1[0].abs() * e.x + r1[1].abs() * e.y + r1[2].abs() * e.z;
    let ez = r2[0].abs() * e.x + r2[1].abs() * e.y + r2[2].abs() * e.z;
    (
        Vec3::new(cx - ex, cy - ey, cz - ez),
        Vec3::new(cx + ex, cy + ey, cz + ez),
    )
}

#[allow(clippy::too_many_arguments)]
fn ray_posed_mesh_rows(
    mesh_assets: &Assets<Mesh>,
    mesh_id: AssetId<Mesh>,
    rig_origin: Vec3,
    rows: &[[f32; 4]],
    origin: Vec3,
    dir: Vec3,
    inflate: bool,
    max_t: f32,
    scratch: &mut Vec<Vec3>,
    mut halo_possible: Option<&mut bool>,
) -> Option<f32> {
    if let Some(flag) = halo_possible.as_deref_mut() {
        *flag = false;
    }
    let mesh = mesh_assets.get(mesh_id)?;
    let VertexAttributeValues::Float32x3(positions) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)?
    else {
        return None;
    };
    if positions.is_empty() {
        return None;
    }
    // The joints ride the WOW attributes, not Bevy's skin attributes. Every mesh here is a skinned
    // twin (`RigPart` parts only), so a missing attribute is a broken authoring contract that
    // un-picks the whole unit: warn once.
    let (
        Some(VertexAttributeValues::Uint16x4(joints)),
        Some(VertexAttributeValues::Float32x4(weights)),
    ) = (
        mesh.attribute(benilla_assets::ATTRIBUTE_WOW_JOINT_INDEX),
        mesh.attribute(benilla_assets::ATTRIBUTE_WOW_JOINT_WEIGHT),
    )
    else {
        warn_once!(
            "a skinned part's mesh lacks the WOW joint attributes — the posed pick cannot hit it"
        );
        return None;
    };
    let all_normals = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
        Some(VertexAttributeValues::Float32x3(n)) if n.len() == positions.len() => Some(n.as_slice()),
        _ => None,
    };
    let normals = if inflate {
        Some(all_normals?) // can't build the halo without normals
    } else {
        None
    };
    let bone_count = rows.len() / 3;
    let local_origin = origin - rig_origin;

    // Pre-skinning O(bones) AABB reject: transform each referenced bone's cached local AABB by
    // its 3×4 row. Because each vertex's skinned position is a convex combination of its bone
    // transforms (plus origin if weights sum < 1 or a bone index is out of range), any ray that
    // misses the union box (or enters past `max_t`) cannot hit any triangle and skips skinning.
    let (pre_rejected, halo_pad, has_normals) = with_skinned_mesh_bounds(
        mesh_id,
        positions,
        joints,
        weights,
        all_normals,
        |bounds| {
            if !bounds.can_bound {
                return (false, None, bounds.has_normals);
            }
            let mut pre_min = Vec3::splat(f32::INFINITY);
            let mut pre_max = Vec3::splat(f32::NEG_INFINITY);
            let mut max_rx_sq = 0.0f32;
            let mut max_ry_sq = 0.0f32;
            let mut max_rz_sq = 0.0f32;
            let mut include_origin = bounds.has_sub_unit_weight;
            for b in bounds.bones.iter() {
                let idx = b.bone as usize;
                if idx < bone_count {
                    let base = 3 * idx;
                    let r0 = rows[base];
                    let r1 = rows[base + 1];
                    let r2 = rows[base + 2];
                    let (bmin_b, bmax_b) = transform_bone_aabb(r0, r1, r2, b.min, b.max);
                    pre_min = pre_min.min(bmin_b);
                    pre_max = pre_max.max(bmax_b);
                    max_rx_sq = max_rx_sq.max(r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]);
                    max_ry_sq = max_ry_sq.max(r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]);
                    max_rz_sq = max_rz_sq.max(r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]);
                } else {
                    include_origin = true;
                }
            }
            if include_origin {
                pre_min = pre_min.min(Vec3::ZERO);
                pre_max = pre_max.max(Vec3::ZERO);
            }
            if !pre_min.is_finite() || !pre_max.is_finite() {
                return (false, None, bounds.has_normals);
            }
            let eps = (pre_max - pre_min) * 1e-4 + Vec3::splat(1e-3);
            pre_min -= eps;
            pre_max += eps;
            let pad = Vec3::new(max_rx_sq.sqrt(), max_ry_sq.sqrt(), max_rz_sq.sqrt())
                * (bounds.max_normal_len * 1.02)
                + Vec3::splat(0.01);
            if inflate {
                let hit = ray_aabb(local_origin, dir, pre_min - pad, pre_max + pad)
                    .is_some_and(|t| t < max_t);
                (!hit, Some(pad), bounds.has_normals)
            } else {
                if let Some(flag) = halo_possible.as_deref_mut() {
                    *flag = bounds.has_normals
                        && ray_aabb(local_origin, dir, pre_min - pad, pre_max + pad).is_some();
                }
                let hit = ray_aabb(local_origin, dir, pre_min, pre_max).is_some_and(|t| t < max_t);
                (!hit, Some(pad), bounds.has_normals)
            }
        },
    );
    if pre_rejected {
        return None;
    }

    // Skin each vertex directly in rig-relative space using the 3×4 rows while accumulating the
    // skinned AABB for a fast pre-triangle reject.
    scratch.clear();
    scratch.reserve(positions.len());
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for (i, ((p, j), w)) in positions
        .iter()
        .zip(joints.iter())
        .zip(weights.iter())
        .enumerate()
    {
        let (r0, r1, r2) = if w[1] == 0.0 && w[2] == 0.0 && w[3] == 0.0 {
            let b = j[0] as usize;
            let s = w[0];
            if s > 0.0 && b < bone_count {
                let base = 3 * b;
                let m0 = rows[base];
                let m1 = rows[base + 1];
                let m2 = rows[base + 2];
                if s == 1.0 {
                    (m0, m1, m2)
                } else {
                    (
                        [m0[0] * s, m0[1] * s, m0[2] * s, m0[3] * s],
                        [m1[0] * s, m1[1] * s, m1[2] * s, m1[3] * s],
                        [m2[0] * s, m2[1] * s, m2[2] * s, m2[3] * s],
                    )
                }
            } else {
                ([0.0; 4], [0.0; 4], [0.0; 4])
            }
        } else {
            let mut r0 = [0.0f32; 4];
            let mut r1 = [0.0f32; 4];
            let mut r2 = [0.0f32; 4];
            for k in 0..4 {
                let s = w[k];
                if s > 0.0 {
                    let b = j[k] as usize;
                    if b < bone_count {
                        let base = 3 * b;
                        let m0 = rows[base];
                        let m1 = rows[base + 1];
                        let m2 = rows[base + 2];
                        for c in 0..4 {
                            r0[c] += m0[c] * s;
                            r1[c] += m1[c] * s;
                            r2[c] += m2[c] * s;
                        }
                    }
                }
            }
            (r0, r1, r2)
        };
        let mut x = r0[0] * p[0] + r0[1] * p[1] + r0[2] * p[2] + r0[3];
        let mut y = r1[0] * p[0] + r1[1] * p[1] + r1[2] * p[2] + r1[3];
        let mut z = r2[0] * p[0] + r2[1] * p[1] + r2[2] * p[2] + r2[3];
        if let Some(ns) = normals {
            let n = ns[i];
            x += r0[0] * n[0] + r0[1] * n[1] + r0[2] * n[2];
            y += r1[0] * n[0] + r1[1] * n[1] + r1[2] * n[2];
            z += r2[0] * n[0] + r2[1] * n[1] + r2[2] * n[2];
        }
        let v = Vec3::new(x, y, z);
        bmin = bmin.min(v);
        bmax = bmax.max(v);
        scratch.push(v);
    }
    if let Some(flag) = halo_possible.as_deref_mut() {
        if !has_normals {
            *flag = false;
        } else {
            let pad = halo_pad.unwrap_or_else(|| {
                let mut max_row_sq = 0.0f32;
                for r in rows {
                    max_row_sq = max_row_sq.max(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
                }
                Vec3::splat(max_row_sq.sqrt() * 1.05 + 0.01)
            });
            *flag = ray_aabb(local_origin, dir, bmin - pad, bmax + pad).is_some();
        }
    }
    let entry = ray_aabb(local_origin, dir, bmin, bmax)?;
    if entry >= max_t {
        return None;
    }
    let mut best = max_t;
    let mut hit = false;
    match mesh.indices()? {
        Indices::U16(ix) => {
            for c in ix.as_chunks::<3>().0 {
                if let Some(t) = ray_triangle(
                    local_origin,
                    dir,
                    &[
                        scratch[c[0] as usize],
                        scratch[c[1] as usize],
                        scratch[c[2] as usize],
                    ],
                ) {
                    if t < best {
                        best = t;
                        hit = true;
                    }
                }
            }
        }
        Indices::U32(ix) => {
            for c in ix.as_chunks::<3>().0 {
                if let Some(t) = ray_triangle(
                    local_origin,
                    dir,
                    &[
                        scratch[c[0] as usize],
                        scratch[c[1] as usize],
                        scratch[c[2] as usize],
                    ],
                ) {
                    if t < best {
                        best = t;
                        hit = true;
                    }
                }
            }
        }
    }
    hit.then_some(best)
}

/// Ray-triangle intersection (Möller-Trumbore): `t ≥ 0` in `dir` lengths, `dir` need not be unit.
/// Two-sided, since a posed mesh shows back faces at its silhouette edges.
pub(crate) fn ray_triangle(origin: Vec3, dir: Vec3, tri: &[Vec3; 3]) -> Option<f32> {
    let (e1, e2) = (tri[1] - tri[0], tri[2] - tri[0]);
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / det;
    let s = origin - tri[0];
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    (t >= 0.0).then_some(t)
}

/// A model-local [`Aabb`] as the world-space box `(min, max)` of its 8 transformed corners.
pub(crate) fn world_aabb(aabb: &Aabb, gt: &GlobalTransform) -> (Vec3, Vec3) {
    let center = Vec3::from(aabb.center);
    let he = Vec3::from(aabb.half_extents);
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                let world = gt.transform_point(center + he * Vec3::new(sx, sy, sz));
                min = min.min(world);
                max = max.max(world);
            }
        }
    }
    (min, max)
}

/// The slab test's entry distance along `dir`; a zero component works through `recip`'s infinities.
pub(crate) fn ray_aabb(origin: Vec3, dir: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    let inv = dir.recip();
    let t1 = (min - origin) * inv;
    let t2 = (max - origin) * inv;
    let tmin = t1.min(t2).max_element();
    let tmax = t1.max(t2).min_element();
    (tmax >= tmin.max(0.0)).then_some(tmin.max(0.0))
}

/// A [`PickSource`] member's narrow phase: a resident submesh at a world pose, cast through the
/// same bake as a drawn part ([`ray_submesh`]) so no lane re-derives it.
pub fn ray_member(geometry: &RenderSubmesh, transform: Transform, ray: Ray3d) -> Option<RayHit> {
    ray_submesh(
        geometry,
        &GlobalTransform::from(transform),
        ray.origin,
        *ray.direction,
        false,
    )
}

/// [`ray_member`] for a part posed by its entity's `GlobalTransform`.
pub(crate) fn ray_member_at(
    geometry: &RenderSubmesh,
    gt: &GlobalTransform,
    ray: Ray3d,
) -> Option<RayHit> {
    ray_submesh(geometry, gt, ray.origin, *ray.direction, false)
}

/// Ray against an entity's `Aabb` taken to world space corner by corner: the broad phase, and the
/// whole test for a part with no resident geometry.
pub fn ray_mesh_bounds(origin: Vec3, dir: Vec3, aabb: &Aabb, gt: &GlobalTransform) -> Option<f32> {
    let (min, max) = world_aabb(aabb, gt);
    ray_aabb(origin, dir, min, max)
}

#[cfg(test)]
mod tests {
    use super::*;

    const POSED_TRI: [Vec3; 3] = [
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];

    /// The skinned twin carries its joints in the WOW attributes
    /// ([`benilla_assets::ATTRIBUTE_WOW_JOINT_INDEX`]), not Bevy's.
    #[test]
    fn posed_pick_reads_the_wow_skin_attributes() {
        use bevy::asset::RenderAssetUsages;
        use bevy::mesh::PrimitiveTopology;

        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::all());
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_POSITION,
            POSED_TRI.iter().map(|v| v.to_array()).collect::<Vec<_>>(),
        );
        mesh.insert_attribute(
            benilla_assets::ATTRIBUTE_WOW_JOINT_INDEX,
            VertexAttributeValues::Uint16x4(vec![[1, 0, 0, 0]; 3]),
        );
        mesh.insert_attribute(
            benilla_assets::ATTRIBUTE_WOW_JOINT_WEIGHT,
            VertexAttributeValues::Float32x4(vec![[1.0, 0.0, 0.0, 0.0]; 3]),
        );
        mesh.insert_indices(Indices::U16(vec![0, 1, 2]));
        let mut assets = Assets::<Mesh>::default();
        let handle = assets.add(mesh);

        // Bone 1 lifts the triangle 2 on Y and bone 0 is a zero row, so a hit at 3.0 proves the
        // WOW joint index picked row 1.
        let rows: [[f32; 4]; 6] = [
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 2.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let mut scratch = Vec::new();
        let t = ray_posed_mesh_rows(
            &assets,
            handle.id(),
            Vec3::ZERO,
            &rows,
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::NEG_Y,
            false,
            f32::INFINITY,
            &mut scratch,
            None,
        )
        .expect("the posed pick must hit the WOW-attributed mesh");
        assert!((t - 3.0).abs() < 1e-5);
    }
    use benilla_formats::RenderSubmesh;

    const TRI: [Vec3; 3] = [
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];

    #[test]
    fn ray_triangle_hits_at_the_right_distance() {
        let t = ray_triangle(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y, &TRI).expect("hit");
        assert!((t - 5.0).abs() < 1e-5);
    }

    #[test]
    fn ray_triangle_is_two_sided() {
        assert!(ray_triangle(Vec3::new(0.0, -5.0, 0.0), Vec3::Y, &TRI).is_some());
    }

    #[test]
    fn ray_triangle_misses_outside_and_behind() {
        assert!(ray_triangle(Vec3::new(3.0, 5.0, 0.0), Vec3::NEG_Y, &TRI).is_none());
        assert!(ray_triangle(Vec3::new(0.0, 5.0, 0.0), Vec3::Y, &TRI).is_none());
        assert!(ray_triangle(Vec3::new(0.0, 5.0, 0.0), Vec3::X, &TRI).is_none());
    }

    /// [`TRI`]'s pre-image under `wow_to_bevy` (`bevy = (−y, z, −x)`), so it draws at [`TRI`] in
    /// model-local Bevy space.
    fn wow_tri() -> RenderSubmesh {
        RenderSubmesh {
            positions: vec![[1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 0.0, 0.0]],
            indices: vec![0, 1, 2],
            ..Default::default()
        }
    }

    #[test]
    fn resident_geometry_picks_where_the_render_form_draws() {
        let mesh = PickMesh(std::sync::Arc::new(wow_tri()));
        // A translated + uniformly scaled part: the triangle spans x∈[8,12], z∈[-2,2] at y=1.
        let gt =
            GlobalTransform::from(Transform::from_xyz(10.0, 1.0, 0.0).with_scale(Vec3::splat(2.0)));
        let hit = ray_submesh(&mesh.0, &gt, Vec3::new(10.0, 6.0, 0.0), Vec3::NEG_Y, false)
            .expect("the baked triangle must be hit under its world transform");
        assert!((hit.distance - 5.0).abs() < 1e-4);
        assert!(hit.point.abs_diff_eq(Vec3::new(10.0, 1.0, 0.0), 1e-4));
        assert!(hit.normal.abs_diff_eq(Vec3::Y, 1e-4) || hit.normal.abs_diff_eq(-Vec3::Y, 1e-4));
        assert!(ray_submesh(&mesh.0, &gt, Vec3::new(20.0, 6.0, 0.0), Vec3::NEG_Y, false).is_none());
    }

    /// [`wow_tri`] with every normal model-local Bevy `+X` (WoW `(0, −1, 0)`): the inflated pass
    /// moves the whole triangle 1 model-unit in x.
    fn wow_tri_with_x_normals() -> RenderSubmesh {
        RenderSubmesh {
            normals: vec![[0.0, -1.0, 0.0]; 3],
            ..wow_tri()
        }
    }

    #[test]
    fn inflated_pick_hits_the_one_model_unit_halo() {
        let mesh = PickMesh(std::sync::Arc::new(wow_tri_with_x_normals()));
        // Scale 2: the exact triangle spans x∈[8,12] at y=1; the halo shifts it to x∈[10,14].
        let gt =
            GlobalTransform::from(Transform::from_xyz(10.0, 1.0, 0.0).with_scale(Vec3::splat(2.0)));
        // x=13: 1 world-unit past the exact edge (12), inside the ×2-scaled halo (14).
        assert!(ray_submesh(&mesh.0, &gt, Vec3::new(13.0, 6.0, 0.0), Vec3::NEG_Y, false).is_none());
        let hit = ray_submesh(&mesh.0, &gt, Vec3::new(13.0, 6.0, 0.0), Vec3::NEG_Y, true)
            .expect("the halo must catch a ray 1 world-unit past the silhouette");
        assert!((hit.distance - 5.0).abs() < 1e-4);
        // The halo has its own edge: x=16 is 2 world-units past it.
        assert!(ray_submesh(&mesh.0, &gt, Vec3::new(16.0, 6.0, 0.0), Vec3::NEG_Y, true).is_none());
    }

    #[test]
    fn no_authored_normals_means_no_halo() {
        let mesh = PickMesh(std::sync::Arc::new(wow_tri()));
        let gt = GlobalTransform::from(Transform::from_xyz(10.0, 1.0, 0.0));
        assert!(ray_submesh(&mesh.0, &gt, Vec3::new(10.0, 6.0, 0.0), Vec3::NEG_Y, true).is_none());
    }

    /// Every hit along the ray at a hand-built world, nearest first, as `(entity, distance)`: the
    /// whole ray, so a dropped candidate differs from one that lost.
    fn cast_in(world: &mut World, origin: Vec3, dir: Vec3, inflate: bool) -> Vec<(Entity, f32)> {
        use bevy::ecs::system::RunSystemOnce;
        fn cast(
            In((origin, dir, inflate)): In<(Vec3, Vec3, bool)>,
            ids: Query<Entity, With<ViewVisibility>>,
            parts: PickParts,
        ) -> Vec<(Entity, f32)> {
            let all: HashSet<Entity> = ids.iter().collect();
            let ray = Ray3d::new(origin, Dir3::new(dir).expect("a non-zero ray"));
            cast_pick_ray_impl(ray, &all, &parts, true, inflate)
                .into_iter()
                .map(|(e, _, h)| (e, h.distance))
                .collect()
        }
        world
            .run_system_once_with(cast, (origin, dir, inflate))
            .expect("cast")
    }

    /// A drawn, bounded, visible part with no pick geometry; each test supplies its own.
    fn drawn(world: &mut World, at: Vec3, half: Vec3) -> EntityWorldMut<'_> {
        use bevy::camera::visibility::SetViewVisibility;
        let mut e = world.spawn((
            GlobalTransform::from(Transform::from_translation(at)),
            Aabb::from_min_max(-half, half),
            ViewVisibility::HIDDEN,
        ));
        e.get_mut::<ViewVisibility>()
            .expect("just spawned")
            .set_visible();
        e
    }

    /// A WMO group's MLIQ pool: drawn, identified and bounded, with no pick geometry.
    #[test]
    fn a_bounded_mesh_less_entity_is_not_a_pick_occluder() {
        let mut world = World::new();
        // The pool's box straddles the camera: entry 0.0 wins any distance sort it enters.
        let pool = drawn(&mut world, Vec3::ZERO, Vec3::new(60.0, 60.0, 60.0)).id();
        // The NPC behind it: real geometry at 10 yd (`wow_tri` spans x,z ∈ [-1,1] at y = 0).
        let npc = drawn(&mut world, Vec3::new(0.0, -10.0, 0.0), Vec3::splat(1.0))
            .insert(PickMesh(std::sync::Arc::new(wow_tri())))
            .id();
        let hits = cast_in(&mut world, Vec3::ZERO, Vec3::NEG_Y, false);
        assert!(
            !hits.iter().any(|(e, _)| *e == pool),
            "the mesh-less pool must not be pickable at all, yet it hit: {hits:?}",
        );
        assert_eq!(hits.first().map(|(e, _)| *e), Some(npc));
    }

    /// A battleground banner inside its aura glow: the glow's units carry texture unit flag `0x08`,
    /// which the reference's scene ray skips (`0x70902f`), so the pick (both passes) reaches the
    /// banner behind.
    #[test]
    fn a_unit_out_of_the_hit_test_lets_the_pick_through() {
        let mut world = World::new();
        let glow = RenderSubmesh {
            no_hit_test: true,
            ..wow_tri_with_x_normals()
        };
        let aura = drawn(&mut world, Vec3::new(0.0, -5.0, 0.0), Vec3::splat(1.0))
            .insert(PickMesh(std::sync::Arc::new(glow)))
            .id();
        let banner = drawn(&mut world, Vec3::new(0.0, -10.0, 0.0), Vec3::splat(1.0))
            .insert(PickMesh(std::sync::Arc::new(wow_tri_with_x_normals())))
            .id();
        // x = 0.5 lies inside both the exact triangle and its +X halo.
        for inflate in [false, true] {
            let hits = cast_in(&mut world, Vec3::new(0.5, 0.0, 0.0), Vec3::NEG_Y, inflate);
            assert!(
                !hits.iter().any(|(e, _)| *e == aura),
                "inflate {inflate}: the glow must not be hit: {hits:?}"
            );
            assert_eq!(
                hits.first().map(|(e, _)| *e),
                Some(banner),
                "inflate {inflate}"
            );
        }
    }

    #[test]
    fn a_declared_pick_box_is_picked_at_its_box_entry() {
        let mut world = World::new();
        let cube = drawn(&mut world, Vec3::new(0.0, -10.0, 0.0), Vec3::splat(2.0))
            .insert(PickBox)
            .id();
        let hits = cast_in(&mut world, Vec3::ZERO, Vec3::NEG_Y, false);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, cube);
        assert!((hits[0].1 - 8.0).abs() < 1e-4, "{hits:?}"); // the box's near face
    }

    #[test]
    fn inflated_cast_grows_the_broad_bound_with_the_halo() {
        let mut world = World::new();
        // The mesh part: exact triangle spans x∈[-1,1] (bound half 1); +X normals → halo to x=2.
        let herb = drawn(&mut world, Vec3::new(0.0, -10.0, 0.0), Vec3::splat(1.0))
            .insert(PickMesh(std::sync::Arc::new(wow_tri_with_x_normals())))
            .id();
        // x=1.5: outside the exact bound, so the uninflated cast drops the candidate,
        assert!(cast_in(&mut world, Vec3::new(1.5, 0.0, 0.0), Vec3::NEG_Y, false).is_empty());
        // and inside the halo and the inflated bound.
        let hits = cast_in(&mut world, Vec3::new(1.5, 0.0, 0.0), Vec3::NEG_Y, true);
        assert_eq!(hits.first().map(|(e, _)| *e), Some(herb));

        // The cube fallback: box spans x∈[-2,2] at y∈[-12,-8]; a ray at x=2.5 misses the exact
        // cuboid and hits the inflated one at its grown near face (y=-7, entry 7).
        let mut world = World::new();
        let cube = drawn(&mut world, Vec3::new(0.0, -10.0, 0.0), Vec3::splat(2.0))
            .insert(PickBox)
            .id();
        assert!(cast_in(&mut world, Vec3::new(2.5, 0.0, 0.0), Vec3::NEG_Y, false).is_empty());
        let hits = cast_in(&mut world, Vec3::new(2.5, 0.0, 0.0), Vec3::NEG_Y, true);
        assert_eq!(hits.first().map(|(e, _)| *e), Some(cube));
        assert!((hits[0].1 - 7.0).abs() < 1e-4, "{hits:?}");
    }

    /// A test placement identity.
    fn object(uid: u32, label: &str) -> Arc<WorldObject> {
        Arc::new(WorldObject {
            kind: crate::model_render::ModelKind::Doodad,
            label: label.into(),
            id: uid,
            detail: String::new(),
        })
    }

    /// The identified cast at a hand-built world, nearest-first: `(label, uid, distance)` per hit.
    fn names_in(world: &mut World, origin: Vec3, dir: Vec3) -> Vec<(String, u32, f32)> {
        use bevy::ecs::system::RunSystemOnce;
        fn cast(
            In((origin, dir)): In<(Vec3, Vec3)>,
            ids: Query<Entity, With<ViewVisibility>>,
            objects: Query<&WorldObject>,
            parts: PickParts,
        ) -> Vec<(String, u32, f32)> {
            let all: HashSet<Entity> = ids.iter().collect();
            let ray = Ray3d::new(origin, Dir3::new(dir).expect("a non-zero ray"));
            cast_object_ray(ray, &all, &parts, &objects, &[], true)
                .into_iter()
                .map(|h| {
                    let o = h.object.expect("every fixture part is identified");
                    (o.label, o.id, h.hit.distance)
                })
                .collect()
        }
        world
            .run_system_once_with(cast, (origin, dir))
            .expect("cast")
    }

    #[test]
    fn a_blob_names_the_member_under_the_cursor() {
        let mut world = World::new();
        // Two members of one blob, 10 yd apart down the ray; the blob's own bound covers both.
        let near = object(11, "elwynntreecanopy02.m2");
        let far = object(22, "elwynnbush09.m2");
        drawn(&mut world, Vec3::ZERO, Vec3::new(4.0, 20.0, 4.0))
            .insert(WorldObject {
                kind: crate::model_render::ModelKind::Doodad,
                label: "static-merge".into(),
                id: 0,
                detail: "2 batches merged".into(),
            })
            .insert(PickBlob(Arc::from(
                [
                    PickMember {
                        object: near.clone(),
                        geometry: Arc::new(wow_tri()),
                        transform: Transform::from_xyz(0.0, -5.0, 0.0),
                    },
                    PickMember {
                        object: far.clone(),
                        geometry: Arc::new(wow_tri()),
                        transform: Transform::from_xyz(0.0, -15.0, 0.0),
                    },
                ]
                .as_slice(),
            )));
        let hits = names_in(&mut world, Vec3::new(0.0, 10.0, 0.0), Vec3::NEG_Y);
        assert_eq!(
            hits.iter()
                .map(|(l, id, d)| (l.as_str(), *id, *d))
                .collect::<Vec<_>>(),
            vec![
                ("elwynntreecanopy02.m2", 11, 15.0),
                ("elwynnbush09.m2", 22, 25.0),
            ],
            "the members answer, in depth order — never the blob",
        );
    }

    #[test]
    fn an_undrawn_blob_is_transparent() {
        let mut world = World::new();
        let mut e = drawn(&mut world, Vec3::ZERO, Vec3::new(4.0, 20.0, 4.0));
        e.insert(PickBlob(Arc::from(
            [PickMember {
                object: object(11, "tree.m2"),
                geometry: Arc::new(wow_tri()),
                transform: Transform::from_xyz(0.0, -5.0, 0.0),
            }]
            .as_slice(),
        )));
        *e.get_mut::<ViewVisibility>().expect("spawned visible") = ViewVisibility::HIDDEN;
        assert!(names_in(&mut world, Vec3::new(0.0, 10.0, 0.0), Vec3::NEG_Y).is_empty());
    }

    /// The render form centres a billboard card at its pivot, so the pick subtracts the same pivot.
    #[test]
    fn billboard_card_picks_pivot_centred() {
        let mut sub = wow_tri();
        // Pivot at WoW (0, 0, 3) → Bevy (0, 3, 0): the baked card shifts down 3 in model-local y.
        sub.billboard = Some(benilla_formats::Billboard {
            pivot: [0.0, 0.0, 3.0],
            bone: 0,
            kind: benilla_formats::BillboardKind::Spherical,
            scale_anim: None,
            seq_translations: Vec::new(),
        });
        let mesh = PickMesh(std::sync::Arc::new(sub));
        // The card entity sits at the pivot's world spot, so the triangle 3 below it draws at world
        // y = 0 and a ray down from y = 8 hits at 8; without the pivot subtraction, at y = 3.
        let gt = GlobalTransform::from(Transform::from_xyz(0.0, 3.0, 0.0));
        let hit = ray_submesh(&mesh.0, &gt, Vec3::new(0.0, 8.0, 0.0), Vec3::NEG_Y, false)
            .expect("the pivot-centred card must be hit where it draws");
        assert!((hit.distance - 8.0).abs() < 1e-4);
        assert!(hit.point.abs_diff_eq(Vec3::ZERO, 1e-4));
    }

    fn skinned_tri_mesh(
        positions: Vec<[f32; 3]>,
        joints: Vec<[u16; 4]>,
        weights: Vec<[f32; 4]>,
        normals: Option<Vec<[f32; 3]>>,
    ) -> Mesh {
        let mut m = Mesh::new(
            bevy::mesh::PrimitiveTopology::TriangleList,
            bevy::asset::RenderAssetUsages::MAIN_WORLD,
        );
        m.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        m.insert_attribute(
            benilla_assets::ATTRIBUTE_WOW_JOINT_INDEX,
            VertexAttributeValues::Uint16x4(joints),
        );
        m.insert_attribute(benilla_assets::ATTRIBUTE_WOW_JOINT_WEIGHT, weights);
        if let Some(n) = normals {
            m.insert_attribute(Mesh::ATTRIBUTE_NORMAL, n);
        }
        m.insert_indices(Indices::U16(vec![0, 1, 2]));
        m
    }

    #[test]
    fn ray_posed_mesh_pre_skin_reject_skips_skinning_and_tracks_halo() {
        let mut meshes = Assets::<Mesh>::default();
        let mesh = skinned_tri_mesh(
            vec![[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
            vec![[0, 0, 0, 0]; 3],
            vec![[1.0, 0.0, 0.0, 0.0]; 3],
            Some(vec![[1.0, 0.0, 0.0]; 3]),
        );
        let id = meshes.add(mesh).id();
        // Bone 0 identity at y = -10.
        let rows = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, -10.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let mut scratch = Vec::new();
        let mut halo = false;
        // Far miss: rejected before skinning (scratch stays empty), halo_possible = false.
        let hit = ray_posed_mesh_rows(
            &meshes,
            id,
            Vec3::ZERO,
            &rows,
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::NEG_Y,
            false,
            f32::INFINITY,
            &mut scratch,
            Some(&mut halo),
        );
        assert!(hit.is_none());
        assert!(scratch.is_empty(), "pre-skinning reject must skip skinning");
        assert!(!halo);

        // Near miss inside +X halo (x = 1.5): Pass 1 skips skinning but sets halo_possible = true.
        let hit = ray_posed_mesh_rows(
            &meshes,
            id,
            Vec3::ZERO,
            &rows,
            Vec3::new(1.5, 0.0, 0.0),
            Vec3::NEG_Y,
            false,
            f32::INFINITY,
            &mut scratch,
            Some(&mut halo),
        );
        assert!(hit.is_none());
        assert!(scratch.is_empty());
        assert!(halo);

        // Pass 2 (inflate = true) hits the +X halo at t = 10.
        let hit = ray_posed_mesh_rows(
            &meshes,
            id,
            Vec3::ZERO,
            &rows,
            Vec3::new(1.5, 0.0, 0.0),
            Vec3::NEG_Y,
            true,
            f32::INFINITY,
            &mut scratch,
            None,
        );
        assert!((hit.expect("halo hit") - 10.0).abs() < 1e-4);
    }

    #[test]
    fn ray_posed_mesh_multi_bone_and_sub_unit_weight_hits() {
        let mut meshes = Assets::<Mesh>::default();
        // Blended 50/50 between bone 0 (x=-4) and bone 1 (x=+4) -> triangle lands at x=0, y=-8.
        let mesh = skinned_tri_mesh(
            vec![[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
            vec![[0, 1, 0, 0]; 3],
            vec![[0.5, 0.5, 0.0, 0.0]; 3],
            None,
        );
        let id = meshes.add(mesh).id();
        let rows = [
            [1.0, 0.0, 0.0, -4.0],
            [0.0, 1.0, 0.0, -8.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 4.0],
            [0.0, 1.0, 0.0, -8.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let mut scratch = Vec::new();
        let hit = ray_posed_mesh_rows(
            &meshes,
            id,
            Vec3::ZERO,
            &rows,
            Vec3::ZERO,
            Vec3::NEG_Y,
            false,
            f32::INFINITY,
            &mut scratch,
            None,
        );
        assert!((hit.expect("blended hit") - 8.0).abs() < 1e-4);

        // Sub-unit weight (0.5 on bone 0 at y=-10) pulls vertices halfway to origin (y=-5).
        let sub_mesh = skinned_tri_mesh(
            vec![[-2.0, 0.0, -2.0], [2.0, 0.0, -2.0], [0.0, 0.0, 2.0]],
            vec![[0, 0, 0, 0]; 3],
            vec![[0.5, 0.0, 0.0, 0.0]; 3],
            None,
        );
        let sub_id = meshes.add(sub_mesh).id();
        let sub_rows = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, -10.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let hit = ray_posed_mesh_rows(
            &meshes,
            sub_id,
            Vec3::ZERO,
            &sub_rows,
            Vec3::ZERO,
            Vec3::NEG_Y,
            false,
            f32::INFINITY,
            &mut scratch,
            None,
        );
        assert!((hit.expect("sub-unit weight hit") - 5.0).abs() < 1e-4);
    }
}
