//! Quad expansion: one pool of live particles into camera-facing (or XY-plane) quads, the
//! reference's quad writer (`0x7b2a50` head, `0x7b3041` tail), shared by child emitters
//! (`0x7b5dd0`).

use benilla_assets::coords::wow_to_bevy;
use benilla_formats::ParticleEmitterDef;
use bevy::prelude::*;

use super::buffer::EffectVertex;
use super::{rand01, Particle};

/// The 128-entry twinkle noise table, uniform in [0, 1) like the reference's `0xcf58f0` (filled at
/// startup by `0x706790`); a fixed seed, so the distribution matches but not the stream.
static TWINKLE_LUT: std::sync::LazyLock<[f32; 128]> = std::sync::LazyLock::new(|| {
    let mut s = 0xC0FF_EE11u32;
    let mut t = [0.0f32; 128];
    for v in &mut t {
        *v = rand01(&mut s);
    }
    t
});

/// Index `(floor(clamp(twinkleSpeed · age, 0, 255)) + phase) & 0x7f` (`0x7b2a86`); the reference's
/// phase is a pointer hash, ours a spawn-time random ([`Particle::phase`]).
fn twinkle_noise(twinkle_speed: f32, age: f32, phase: u32) -> f32 {
    let idx = ((twinkle_speed * age).clamp(0.0, 255.0) as u32).wrapping_add(phase) as usize & 0x7f;
    TWINKLE_LUT[idx]
}

/// `spin·age`, negated when negative on a particle whose 0x20-byte pool slot has address bit 5 set
/// (`0x7b2dda`), so a negative-spin emitter counter-rotates half its cloud. Our bit 5 is
/// [`Particle::phase`]'s, stable per particle where a pool index would not be.
pub(super) fn spin_angle(spin: f32, age: f32, phase: u32) -> f32 {
    let angle = spin * age;
    if angle < 0.0 && phase & 0x20 != 0 {
        -angle
    } else {
        angle
    }
}

/// The camera basis one frame of expansion billboards against.
pub(super) struct CamBasis {
    pub(crate) right: Vec3,
    pub(crate) up: Vec3,
    /// The eye, the translation the particle matrix subtracts (`-+0x23c`, `0x7b3e41`).
    pub(crate) pos: Vec3,
}

/// How a cloud's stored coordinates reach the world (the two modes on [`super::Particle`]).
pub(super) struct DrawFrame {
    pub(crate) anchored: bool,
    /// World mode's ride frame `A`, the reference's `[ebp+8]` at `0x7b3d20`, folded on the
    /// `0x7b3f4f` leg; the identity off a transport. Model mode never reads it (`0x7b3efb`).
    pub(crate) ride: crate::ride_frame::StoredFrame,
    /// The owning model's render alpha, folded into every particle's alpha (`emitter+0x1a8`).
    pub(crate) alpha: f32,
    /// One model unit of half-extent in the stored frame: 1.0 in the world, a UI tile's pixels per
    /// unit (the reference's `768·√(a²+1)` FrameXML units, instance scale excluded, `0x7b2ba6`).
    pub(crate) size_scale: f32,
}

/// One particle's world-space quad centre, shared by [`expand_quads`] and the depth dump.
pub(super) fn particle_center(frame: &DrawFrame, placement: &Transform, p: &Particle) -> Vec3 {
    stored_to_world(frame, placement, p.pos)
}

/// A point in a cloud's stored coordinates, in the world.
fn stored_to_world(frame: &DrawFrame, placement: &Transform, v: Vec3) -> Vec3 {
    if frame.anchored {
        // World mode (`0x10` clear): no `rt+0x1fc` fold (`0x7b3f48`), only the ride frame,
        // `A · T · S` (`0x7b3f4f`); off a transport `A` is null, the store world (`0x7b3f95`).
        frame.ride.to_world(v)
    } else {
        // Model mode (`0x10` set): the live emitter matrix, re-applied every frame (`0x7b3efb`).
        placement.transform_point(wow_to_bevy([v.x, v.y, v.z]))
    }
}

/// The view-depth column of the particle matrix (`0xcf5b68`, the stored frame then minus the eye
/// then the view, `0x7b3e41`-`0x7b3fc7`): `m02`, `m12`, `m22` and `m32`, a stored point's depth
/// along the view's forward axis, computed directly from the already-built `model_to_world` affine
/// without decomposing a quaternion or evaluating `stored_to_world` four times.
fn depth_column(
    frame: &DrawFrame,
    model_to_world: Option<&bevy::math::Affine3A>,
    cam: &CamBasis,
    cam_relative: bool,
) -> [f32; 4] {
    let forward = cam.up.cross(cam.right);
    if let Some(m) = model_to_world {
        let origin = Vec3::from(m.translation);
        let rel = if cam_relative {
            origin
        } else {
            origin - cam.pos
        };
        [
            Vec3::from(m.matrix3.x_axis).dot(forward),
            Vec3::from(m.matrix3.y_axis).dot(forward),
            Vec3::from(m.matrix3.z_axis).dot(forward),
            rel.dot(forward),
        ]
    } else if let Some(m) = frame.ride.matrix() {
        let origin = Vec3::from(m.translation);
        [
            Vec3::from(m.matrix3.x_axis).dot(forward),
            Vec3::from(m.matrix3.y_axis).dot(forward),
            Vec3::from(m.matrix3.z_axis).dot(forward),
            (origin - cam.pos).dot(forward),
        ]
    } else {
        [forward.x, forward.y, forward.z, (-cam.pos).dot(forward)]
    }
}

/// The twinklePercent draw gate; must match [`expand_quads`]'s `0x7b2adc` skip.
pub(super) fn draw_gated(def: &ParticleEmitterDef, p: &Particle) -> bool {
    let noise = twinkle_noise(def.twinkle_speed, p.age, p.phase);
    def.twinkle_percent < 1.0 && noise > def.twinkle_percent
}

/// One particle's rendered half-extent; must match the `half` term in [`expand_quads`].
pub(super) fn particle_half(
    def: &ParticleEmitterDef,
    placement: &Transform,
    p: &Particle,
    size_scale: f32,
) -> f32 {
    let noise = twinkle_noise(def.twinkle_speed, p.age, p.phase);
    let u_age = (p.age * p.inv_life).clamp(0.0, 1.0);
    let scale = if def.scale_size_by_instance() {
        placement.scale.x.max(1e-4)
    } else {
        size_scale
    };
    def.over_life.sample(u_age).size * def.twinkle(noise) * scale
}

/// Reusable heap + output order buffers for sorted particle emitters (`expand_quads`).
#[derive(Default)]
pub(super) struct DepthScratch {
    heap: Vec<(f32, usize)>,
    order: Vec<usize>,
}

/// The order `0x7b3a10` writes a sorted cloud in, given each particle's view depth in live-list
/// order: pushed onto a 1-based binary heap, sifted up while not below its parent (`0x7b3ac2`),
/// then popped root first, the last entry sifted down toward the larger child, the right one on a
/// tie (`0x7b3b87`), while it is below that child (`0x7b3b9c`). So the farthest comes first. The
/// x87 compares count an unordered pair as below (`test ah,1`).
fn depth_order_into(
    depths: impl ExactSizeIterator<Item = f32>,
    heap: &mut Vec<(f32, usize)>,
    order: &mut Vec<usize>,
) {
    // IEEE-754 identical to `a.partial_cmp(&b).is_none_or(Ordering::is_lt)`: true iff `a < b` or
    // either operand is NaN.
    #[inline(always)]
    fn below(a: f32, b: f32) -> bool {
        !(a >= b)
    }
    // Slot 0 is the heap's unused root parent.
    heap.clear();
    heap.reserve(depths.len() + 1);
    heap.push((0.0, usize::MAX));
    for (i, depth) in depths.enumerate() {
        heap.push((depth, i));
        let mut at = heap.len() - 1;
        while at > 1 && !below(depth, heap[at >> 1].0) {
            heap[at] = heap[at >> 1];
            at >>= 1;
        }
        heap[at] = (depth, i);
    }
    order.clear();
    order.reserve(heap.len() - 1);
    while heap.len() > 1 {
        order.push(heap[1].1);
        let last = heap.pop().expect("a heap entry");
        let n = heap.len() - 1;
        if n == 0 {
            break;
        }
        let mut at = 1;
        while at <= n >> 1 {
            let mut child = at * 2;
            if child < n && !below(heap[child + 1].0, heap[child].0) {
                child += 1;
            }
            if !below(last.0, heap[child].0) {
                break;
            }
            heap[at] = heap[child];
            at = child;
        }
        heap[at] = last;
    }
}

#[cfg(test)]
fn depth_order(depths: impl ExactSizeIterator<Item = f32>) -> Vec<usize> {
    let mut heap = Vec::new();
    let mut order = Vec::new();
    depth_order_into(depths, &mut heap, &mut order);
    order
}

/// Expand one pool into the shared stream: world-space (or camera-relative when `cam_relative` is
/// set) quads, corners in perimeter order for the lane's `[0,1,2, 0,2,3]` indices.
#[allow(clippy::too_many_arguments)]
pub(super) fn expand_quads(
    def: &ParticleEmitterDef,
    particles: &[Particle],
    frame: &DrawFrame,
    placement_affine: &bevy::math::Affine3A,
    placement: &Transform,
    cam: &CamBasis,
    cam_relative: bool,
    depth_scratch: &mut DepthScratch,
    out: &mut Vec<EffectVertex>,
) {
    let anchored = frame.anchored;
    let (cam_right, cam_up) = (cam.right, cam.up);
    let cam_origin = if cam_relative { cam.pos } else { Vec3::ZERO };
    // Pre-reserve vertices for this cloud to avoid growth reallocations inside the inner loop.
    let quads_per_particle = if def.head_tail == 2 { 2 } else { 1 };
    out.reserve(particles.len() * quads_per_particle * 4);
    // Size takes the instance scale only when flagged (`0x7b2a50`), else the lane's size unit.
    let scale = if def.scale_size_by_instance() {
        placement_affine.matrix3.x_axis.length().max(1e-4)
    } else {
        frame.size_scale
    };
    // Model-mode transform with `wow_to_bevy([x, y, z]) = (-y, z, -x)` folded into the basis
    // columns once per emitter, avoiding per-particle quaternion multiplies and `compute_affine`.
    // When emitting camera-relative vertices, subtract `cam_origin` once in the translation column.
    let model_to_world = (!anchored).then(|| {
        bevy::math::Affine3A::from_mat3_translation(
            Mat3::from_cols(
                (-placement_affine.matrix3.z_axis).into(),
                (-placement_affine.matrix3.x_axis).into(),
                placement_affine.matrix3.y_axis.into(),
            ),
            Vec3::from(placement_affine.translation) - cam_origin,
        )
    });
    // XY quads (file flag 0x1000, `0x7b41a3`) lie flat in the emitter's XY plane under the live
    // model matrix, its scale included, in both modes. The basis carries the emitter frame's
    // R(+Z, 90°) (`0x719114`) itself, since births take it at emission: X̂ to Ŷ, Ŷ to −X̂.
    let (head_base_r, head_base_u) = if def.xy_quad() {
        let s = placement.scale.x.max(1e-4);
        (
            placement.rotation * (wow_to_bevy([0.0, 1.0, 0.0]) * s),
            placement.rotation * (wow_to_bevy([-1.0, 0.0, 0.0]) * s),
        )
    } else {
        (cam_right, cam_up)
    };
    // Atlas cell (`0x7b2bd5` head, `0x7b304e` tail): `col = idx & (cols − 1)`, `row = idx >>
    // log2(cols)`, cols a power of two. The row is never clamped: past the last cell V ≥ 1 and
    // the repeat sampler wraps to row 0, which 553 emitters reach at a flipbook's tail.
    let (cols, rows) = (def.tile_cols, def.tile_rows);
    let single_cell = cols == 1 && rows == 1;
    let (inv_cols, inv_rows) = (1.0 / cols as f32, 1.0 / rows as f32);
    let col_mask = cols - 1;
    let col_shift = cols.trailing_zeros();
    let cell_uv = |idx: u16| {
        if single_cell {
            return ((0.0, 1.0), (0.0, 1.0));
        }
        let cx = f32::from(idx & col_mask);
        let cy = f32::from(idx >> col_shift);
        (
            (cx * inv_cols, (cx + 1.0) * inv_cols),
            (cy * inv_rows, (cy + 1.0) * inv_rows),
        )
    };
    let needs_twinkle_gate = def.twinkle_percent < 1.0;
    let needs_twinkle_scale = (def.twinkle_max - def.twinkle_min).abs() >= 1e-6;
    let twinkle_lut = (needs_twinkle_gate || needs_twinkle_scale).then(|| &*TWINKLE_LUT);
    let over_life = def
        .over_life
        .stepper(!single_cell && def.head_tail != 1, !single_cell && def.head_tail != 0);
    // Fast path for the common case: unsorted, head-only, non-twinkling cloud with no ride-frame
    // transform (campfires, torches, ambient smoke/fire/spell glows), with or without spin.
    if def.head_tail == 0
        && twinkle_lut.is_none()
        && !def.sorted()
        && (model_to_world.is_some() || frame.ride.matrix().is_none())
    {
        let r_scaled = head_base_r * scale;
        let u_scaled = head_base_u * scale;
        let frame_alpha = frame.alpha;
        let spin = def.spin;
        if spin == 0.0 {
            for p in particles {
                let u_age = (p.age * p.inv_life).clamp(0.0, 1.0);
                let ol = over_life.sample(u_age);
                let mut rgba = ol.color;
                rgba[3] *= frame_alpha;
                let center = match model_to_world {
                    Some(m) => m.transform_point3(p.pos),
                    None => p.pos - cam_origin,
                };
                let r = r_scaled * ol.size;
                let u = u_scaled * ol.size;
                let ((u0, u1), (v0, v1)) = cell_uv(ol.head_cell);
                let c0 = center - r - u;
                let c1 = center + r - u;
                let c2 = center + r + u;
                let c3 = center - r + u;
                out.extend_from_slice(&[
                    EffectVertex {
                        pos: c0.to_array(),
                        uv: [u0, v1],
                        color: rgba,
                    },
                    EffectVertex {
                        pos: c1.to_array(),
                        uv: [u1, v1],
                        color: rgba,
                    },
                    EffectVertex {
                        pos: c2.to_array(),
                        uv: [u1, v0],
                        color: rgba,
                    },
                    EffectVertex {
                        pos: c3.to_array(),
                        uv: [u0, v0],
                        color: rgba,
                    },
                ]);
            }
        } else {
            for p in particles {
                let u_age = (p.age * p.inv_life).clamp(0.0, 1.0);
                let ol = over_life.sample(u_age);
                let mut rgba = ol.color;
                rgba[3] *= frame_alpha;
                let center = match model_to_world {
                    Some(m) => m.transform_point3(p.pos),
                    None => p.pos - cam_origin,
                };
                let (sa, ca) = spin_angle(spin, p.age, p.phase).sin_cos();
                let rs = r_scaled * ol.size;
                let us = u_scaled * ol.size;
                let r = rs * ca + us * sa;
                let u = us * ca - rs * sa;
                let ((u0, u1), (v0, v1)) = cell_uv(ol.head_cell);
                let c0 = center - r - u;
                let c1 = center + r - u;
                let c2 = center + r + u;
                let c3 = center - r + u;
                out.extend_from_slice(&[
                    EffectVertex {
                        pos: c0.to_array(),
                        uv: [u0, v1],
                        color: rgba,
                    },
                    EffectVertex {
                        pos: c1.to_array(),
                        uv: [u1, v1],
                        color: rgba,
                    },
                    EffectVertex {
                        pos: c2.to_array(),
                        uv: [u1, v0],
                        color: rgba,
                    },
                    EffectVertex {
                        pos: c3.to_array(),
                        uv: [u0, v0],
                        color: rgba,
                    },
                ]);
            }
        }
        return;
    }
    // A sorted emitter writes its particles back to front (`0x7b3a1b`), every other one in its
    // live-list order (`0x7b3bf2`); between clouds, each draw record's anchor sorts it.
    let mut emit_particle = |p: &Particle| {
        let twinkle_mul = if let Some(lut) = twinkle_lut {
            let idx = ((def.twinkle_speed * p.age).clamp(0.0, 255.0) as u32)
                .wrapping_add(p.phase) as usize
                & 0x7f;
            let noise = lut[idx];
            // The twinklePercent gate (`0x7b2adc`): below 1, a sample above it draws no quad.
            if needs_twinkle_gate && noise > def.twinkle_percent {
                return;
            }
            if needs_twinkle_scale {
                def.twinkle(noise)
            } else {
                1.0
            }
        } else {
            1.0
        };
        let u_age = (p.age * p.inv_life).clamp(0.0, 1.0);
        let ol = over_life.sample(u_age);
        let (mut rgba, size) = (ol.color, ol.size);
        // The model's render alpha scales alpha alone, never RGB (`0x7b9b10`, the `0x7b9b42` fmul).
        rgba[3] *= frame.alpha;
        // Raw authored gamma RGB: additive stacks sum in gamma like the reference's bytes, and
        // the FFX chain's scene reads apply their 255 saturation (`ffx_glow.wgsl`), not this.
        let center = match model_to_world {
            Some(m) => m.transform_point3(p.pos),
            None => frame.ride.to_world(p.pos) - cam_origin,
        };
        // `size` is the half-extent (corners ±1.0, `0x7b2d0c`), times the gated twinkle and the
        // flagged instance scale; a twinkle range with min == max burns steady.
        let half = size * twinkle_mul * scale;
        let mut push_quad = |corners: [Vec3; 4], quv: [[f32; 2]; 4]| {
            out.extend_from_slice(&[
                EffectVertex {
                    pos: corners[0].to_array(),
                    uv: quv[0],
                    color: rgba,
                },
                EffectVertex {
                    pos: corners[1].to_array(),
                    uv: quv[1],
                    color: rgba,
                },
                EffectVertex {
                    pos: corners[2].to_array(),
                    uv: quv[2],
                    color: rgba,
                },
                EffectVertex {
                    pos: corners[3].to_array(),
                    uv: quv[3],
                    color: rgba,
                },
            ]);
        };
        // Head quad (particleType 0 or 2), drawn first (`0x7b2bc9`): a billboard, or the XY plane.
        if def.head_tail != 1 {
            let ((u0, u1), (v0, v1)) = cell_uv(ol.head_cell);
            // Spin (file +0x198): in-plane by [`spin_angle`] (`0x7b2ddc`); on an XY quad this
            // is the reference's Rodrigues about the plane normal, as `normal × base_r = base_u`.
            let (r, u) = if def.spin != 0.0 {
                let (sa, ca) = spin_angle(def.spin, p.age, p.phase).sin_cos();
                (
                    (head_base_r * ca + head_base_u * sa) * half,
                    (head_base_u * ca - head_base_r * sa) * half,
                )
            } else {
                (head_base_r * half, head_base_u * half)
            };
            push_quad(
                [
                    center - r - u,
                    center + r - u,
                    center + r + u,
                    center - r + u,
                ],
                [[u0, v1], [u1, v1], [u1, v0], [u0, v0]],
            );
        }
        // Tail quad (particleType 1 or 2, `0x7b3041`): |velocity|·tailTime back along the motion,
        // 2·half wide in screen space, U from 0 at the particle to 1 at the tip, a billboard when
        // the velocity is view-parallel; its own flipbook cell (file +0x174..+0x17b, `0x7b3054`).
        if def.head_tail >= 1 {
            let ((u0, u1), (v0, v1)) = cell_uv(ol.tail_cell);
            let vel_world = match model_to_world {
                Some(m) => m.transform_vector3(p.vel),
                None => frame.ride.dir_to_world(p.vel),
            };
            let t_eff = if def.tail_clamps_to_age() {
                def.tail_time.min(p.age)
            } else {
                def.tail_time
            };
            let tail = -vel_world * t_eff;
            let (tr, tu) = (tail.dot(cam_right), tail.dot(cam_up));
            let l2 = tr * tr + tu * tu;
            if l2 < 7.7e-4 {
                // Degenerate: the reference's plain-billboard fallback (`0x7b33fa`).
                let (r, u) = (cam_right * half, cam_up * half);
                push_quad(
                    [
                        center - r - u,
                        center + r - u,
                        center + r + u,
                        center - r + u,
                    ],
                    [[u0, v1], [u1, v1], [u1, v0], [u0, v0]],
                );
            } else {
                let inv_l = half / l2.sqrt();
                let perp = (cam_up * tr - cam_right * tu) * inv_l;
                push_quad(
                    [
                        center - perp,
                        center + perp,
                        center + tail + perp,
                        center + tail - perp,
                    ],
                    [[u0, v1], [u0, v0], [u1, v0], [u1, v1]],
                );
            }
        }
    };
    if def.sorted() {
        // `0x7b3a5b`: `((m22·z + m12·y) + m02·x) + m32` over the stored position, in that order.
        let [m02, m12, m22, m32] =
            depth_column(frame, model_to_world.as_ref(), cam, cam_relative);
        depth_order_into(
            particles
                .iter()
                .map(|p| m22 * p.pos.z + m12 * p.pos.y + m02 * p.pos.x + m32),
            &mut depth_scratch.heap,
            &mut depth_scratch.order,
        );
        for &i in &depth_scratch.order {
            emit_particle(&particles[i]);
        }
    } else {
        for p in particles {
            emit_particle(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{depth_order, expand_quads, spin_angle, CamBasis, DrawFrame, Particle};
    use bevy::prelude::{Transform, Vec3};

    /// The `0x7b2dda` negate: only a negative angle on a bit-5 particle flips.
    #[test]
    fn negative_spin_counter_rotates_the_bit5_half() {
        assert_eq!(spin_angle(-3.0, 0.5, 0x20), 1.5, "bit 5 set: negated");
        assert_eq!(spin_angle(-3.0, 0.5, 0x1f), -1.5, "bit 5 clear: kept");
        assert_eq!(
            spin_angle(3.0, 0.5, 0x20),
            1.5,
            "positive spin: never negated"
        );
        assert_eq!(spin_angle(3.0, 0.5, 0x1f), 1.5);
        assert_eq!(spin_angle(0.0, 0.5, 0xff), 0.0);
    }

    /// The heap of `0x7b3a10`: the deepest first, and equal depths in its own order, which is
    /// neither the live list's nor its reverse once a sift moves them.
    #[test]
    fn the_depth_order_is_the_references_heap() {
        assert_eq!(depth_order([1.0, 5.0, 3.0].into_iter()), [1, 2, 0]);
        assert_eq!(depth_order([1.0; 3].into_iter()), [2, 1, 0]);
        assert_eq!(depth_order([2.0, 1.0, 2.0, 2.0].into_iter()), [3, 0, 2, 1]);
        assert!(depth_order(std::iter::empty()).is_empty());
    }

    /// File flag 0x2 (runtime 0x10, `0x7b3a1b`) writes the cloud back to front; without it the
    /// quads keep the pool's order.
    #[test]
    fn a_sorted_emitter_writes_its_farthest_particle_first() {
        let at = |z: f32| Particle {
            pos: Vec3::new(0.0, 0.0, z),
            vel: Vec3::ZERO,
            age: 0.0,
            life: 1.0,
            inv_life: 1.0,
            phase: 0,
            fresh: false,
        };
        // The camera looks down -Z: -5 is the farthest.
        let pool = [at(-1.0), at(-5.0), at(-3.0)];
        let cam = CamBasis {
            right: Vec3::X,
            up: Vec3::Y,
            pos: Vec3::ZERO,
        };
        let frame = DrawFrame {
            anchored: true,
            ride: crate::ride_frame::StoredFrame::default(),
            alpha: 1.0,
            size_scale: 1.0,
        };
        let depths = |flags: u32| {
            let mut def = crate::particles::tests::plain_def();
            def.flags = flags;
            let mut out = Vec::new();
            let mut scratch = super::DepthScratch::default();
            expand_quads(
                &def,
                &pool,
                &frame,
                &bevy::math::Affine3A::IDENTITY,
                &Transform::IDENTITY,
                &cam,
                false,
                &mut scratch,
                &mut out,
            );
            out.chunks(4).map(|q| q[0].pos[2]).collect::<Vec<_>>()
        };
        assert_eq!(depths(0x2), [-5.0, -3.0, -1.0], "back to front");
        assert_eq!(depths(0), [-1.0, -5.0, -3.0], "pool order");
    }

    /// The key is the view depth with the eye's translation in it (`m32`, `0x7b3a9a`), rounded
    /// as a single: 10 000 yd from the eye two particles a ulp apart tie, and the heap pops a tie
    /// in its own order, the later push first.
    #[test]
    fn the_depth_key_folds_the_eye_in_before_it_rounds() {
        let at = |z: f32| Particle {
            pos: Vec3::new(0.0, 0.0, z),
            vel: Vec3::ZERO,
            age: 0.0,
            life: 1.0,
            inv_life: 1.0,
            phase: 0,
            fresh: false,
        };
        let pool = [at(0.5), at(0.500_000_06)];
        let cam = CamBasis {
            right: Vec3::X,
            up: Vec3::Y,
            pos: Vec3::new(0.0, 0.0, 10_000.0),
        };
        let frame = DrawFrame {
            anchored: true,
            ride: crate::ride_frame::StoredFrame::default(),
            alpha: 1.0,
            size_scale: 1.0,
        };
        let mut def = crate::particles::tests::plain_def();
        def.flags = 0x2;
        let mut out = Vec::new();
        let mut scratch = super::DepthScratch::default();
        expand_quads(
            &def,
            &pool,
            &frame,
            &bevy::math::Affine3A::IDENTITY,
            &Transform::IDENTITY,
            &cam,
            false,
            &mut scratch,
            &mut out,
        );
        let z: Vec<f32> = out.chunks(4).map(|q| q[0].pos[2]).collect();
        assert_eq!(z, [0.500_000_06, 0.5]);
    }

    /// The reference folds `emitter+0x1a8`, the model's `CM2Model+0x19c`, into the alpha byte alone
    /// (`0x7b9b10`, the `0x7b9b42` fmul).
    #[test]
    fn the_models_render_alpha_scales_particle_alpha_and_nothing_else() {
        let mut def = crate::particles::tests::plain_def();
        def.over_life.color = [[0.8, 0.4, 0.2, 0.5]; 3];
        let pool = [Particle {
            pos: Vec3::ZERO,
            vel: Vec3::ZERO,
            age: 0.0,
            life: 1.0,
            inv_life: 1.0,
            phase: 0,
            fresh: false,
        }];
        let cam = CamBasis {
            right: Vec3::X,
            up: Vec3::Y,
            pos: Vec3::ZERO,
        };
        let shoot = |alpha| {
            let frame = DrawFrame {
                anchored: true,
                ride: crate::ride_frame::StoredFrame::default(),
                alpha,
                size_scale: 1.0,
            };
            let mut out = Vec::new();
            let mut scratch = super::DepthScratch::default();
            expand_quads(
                &def,
                &pool,
                &frame,
                &bevy::math::Affine3A::IDENTITY,
                &Transform::IDENTITY,
                &cam,
                false,
                &mut scratch,
                &mut out,
            );
            out[0].color
        };

        let opaque = shoot(1.0);
        assert_eq!(opaque, [0.8, 0.4, 0.2, 0.5], "no fade: the authored ramp");
        let half = shoot(0.5);
        assert_eq!(
            [half[0], half[1], half[2]],
            [0.8, 0.4, 0.2],
            "RGB is untouched by the model alpha"
        );
        assert!((half[3] - 0.25).abs() < 1e-6, "alpha halves: {half:?}");
        assert_eq!(shoot(0.0)[3], 0.0, "an invisible model draws nothing");
    }
}
