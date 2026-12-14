// Direct-stream player-UI quad shader (`ui_stream.rs`). Shares the exact gamma-space blending,
// tinting, circular portrait stencil, screen-anchored mask, and UV-clamp semantics of
// `ui_quad.wgsl`, while drawing all player-UI runs from shared vertex/index buffers without
// touching `Assets<Mesh>` or `Mesh2d`.

struct ViewUniform {
    clip_from_world: mat4x4<f32>,
}

struct UiRunUniform {
    // xy: world-space translation offset; z: run z depth; w: complemented RGBA8 tint tag.
    offset_z_tint: vec4<f32>,
    // Screen-anchored mask rect in physical px (min.xy, max.xy; z <= x disables).
    mask_rect: vec4<f32>,
    // x: mask_rgb (0 or 1); y: tint_tag u32 (complemented RGBA8); zw: pad.
    flags: vec4<u32>,
}

@group(0) @binding(0) var<uniform> view: ViewUniform;

@group(1) @binding(0) var quad_texture: texture_2d<f32>;
@group(1) @binding(1) var quad_sampler: sampler;
@group(1) @binding(2) var mask_texture: texture_2d<f32>;
@group(1) @binding(3) var mask_sampler: sampler;

@group(2) @binding(0) var<uniform> run_params: UiRunUniform;

struct Vertex {
    @location(0) position: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv_clamp: vec4<f32>,
    @location(4) quad_flags: u32,
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) tint: vec4<f32>,
    @location(3) @interpolate(flat) uv_clamp: vec4<f32>,
    @location(4) @interpolate(flat) quad_flags: u32,
}

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let world_pos = vec4<f32>(
        v.position.x + run_params.offset_z_tint.x,
        v.position.y + run_params.offset_z_tint.y,
        run_params.offset_z_tint.z,
        1.0,
    );
    out.position = view.clip_from_world * world_pos;
    out.uv = v.uv;
    out.color = v.color;
    out.tint = unpack4x8unorm(~run_params.flags.y);
    out.uv_clamp = v.uv_clamp;
    out.quad_flags = v.quad_flags;
    return out;
}

// BT.601 luma, `Desaturate.bls`'s `c[0]` as f32 words `0x3E991687`, `0x3F1645A2`, `0x3DE978D5`.
const LUMA: vec3<f32> = vec3<f32>(0.299, 0.587, 0.114);
const ALPHAKEY_REF: f32 = 223.5 / 255.0;
const MOD_REF: f32 = 0.5 / 255.0;

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let higher = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    let lower = c * 12.92;
    return select(higher, lower, c <= vec3<f32>(0.0031308));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let higher = pow((max(c, vec3<f32>(0.0)) + 0.055) / 1.055, vec3<f32>(2.4));
    let lower = c / 12.92;
    return select(higher, lower, c <= vec3<f32>(0.04045));
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let q_uv_clamp = in.uv_clamp;
    let q_flags = in.quad_flags;
    let q_blend_mode = q_flags & 7u;
    let q_desaturate = (q_flags >> 3u) & 1u;
    let q_circular = (q_flags >> 4u) & 1u;
    let q_premultiplied = (q_flags >> 5u) & 1u;
    let q_gamma_texel = (q_flags >> 6u) & 1u;
    let q_solid = (q_flags & 128u) != 0u;
    let q_alpha_ref = select(
        0.0,
        f32((q_flags >> 16u) & 65535u) / 65535.0,
        (q_flags & 256u) != 0u,
    );

    let lo = min(q_uv_clamp.xy, q_uv_clamp.zw);
    let hi = max(q_uv_clamp.xy, q_uv_clamp.zw);
    let uv = select(in.uv, clamp(in.uv, lo, hi), q_uv_clamp.xy <= q_uv_clamp.zw);
    let sampled = textureSample(quad_texture, quad_sampler, uv);
    let t = select(sampled, vec4<f32>(1.0), q_solid);
    let c = in.color * in.tint;

    let texel = select(linear_to_srgb(t.rgb), t.rgb, q_gamma_texel != 0u);
    var rgb = texel * c.rgb;
    if q_desaturate != 0u {
        rgb = vec3<f32>(dot(texel, LUMA));
    }

    var m = 1.0;
    if q_circular != 0u {
        m *= 1.0 - smoothstep(0.48, 0.5, distance(in.uv, vec2<f32>(0.5)));
    }
    let mask_rect = run_params.mask_rect;
    if mask_rect.z > mask_rect.x {
        let muv = (in.position.xy - mask_rect.xy) / (mask_rect.zw - mask_rect.xy);
        let inside = f32(all(muv >= vec2<f32>(0.0)) && all(muv <= vec2<f32>(1.0)));
        let ms = textureSampleLevel(
            mask_texture,
            mask_sampler,
            clamp(muv, vec2<f32>(0.0), vec2<f32>(1.0)),
            0.0,
        );
        m *= ms.a * inside;
        if run_params.flags.x != 0u {
            rgb *= ms.rgb;
        }
    }
    let k = c.a * m;

    if q_alpha_ref > 0.0 {
        if t.a * c.a < q_alpha_ref {
            discard;
        }
        return vec4<f32>(srgb_to_linear(t.rgb) * c.rgb, 1.0);
    }
    switch q_blend_mode {
        case 0u: {
            return vec4<f32>(rgb * m, m);
        }
        case 1u: {
            if t.a < ALPHAKEY_REF {
                discard;
            }
            return vec4<f32>(rgb * m, m);
        }
        case 4u: {
            if t.a * c.a < MOD_REF {
                discard;
            }
            return vec4<f32>(mix(vec3<f32>(1.0), rgb, m), 1.0);
        }
        default: {}
    }
    let a = t.a * k;
    let weight = select(a, k, q_premultiplied != 0u);
    if q_blend_mode == 3u {
        return vec4<f32>(rgb * weight, 0.0);
    }
    return vec4<f32>(rgb * weight, a);
}
