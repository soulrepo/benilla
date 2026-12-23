//! [`UiScript::extract`], the render list: the visible-tree [`crate::order::traversal`] zipped
//! with the resolved rects and region visuals, in the client's painter order.

use crate::fast_map::{FastHashMap, FastHashSet};
use crate::layout::Rect;
use crate::order::{self, ZTarget};
use crate::widget::{FrameHandle, RegionHandle};

use super::clip::DrawClips;
use super::{
    colorselect, layer_batch, slider, ExtractedQuad, Model, QuadContent, RegionData, TexCoords,
    UiScript,
};

/// `WOW_EXTRACT_VERIFY=1`: verify every incremental [`PaintCache`] update against a fresh full
/// `extract_paint_into` pass and panic on any divergence.
fn extract_verify_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("WOW_EXTRACT_VERIFY").is_some())
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PaintStructuralKey {
    paint_order_mutations: u64,
    minimap_zoom: u32,
    minimap_inside_zoom: u32,
    has_movies: bool,
    simple_html_empty: bool,
    european_numbers: bool,
    screen_bits: [u32; 4],
}

impl PaintStructuralKey {
    fn of(model: &Model) -> Self {
        Self {
            paint_order_mutations: model.arena.paint_order_mutations(),
            minimap_zoom: model.minimap.zoom,
            minimap_inside_zoom: model.minimap.inside_zoom,
            has_movies: model.has_movies(),
            simple_html_empty: model.simple_html.is_empty(),
            european_numbers: model.european_numbers,
            screen_bits: [
                model.screen.bottom.to_bits(),
                model.screen.left.to_bits(),
                model.screen.top.to_bits(),
                model.screen.right.to_bits(),
            ],
        }
    }
}

#[derive(Clone, Copy)]
struct CachedTarget {
    idx: usize,
    zkey: order::ZKey,
    clip: Option<Rect>,
    batch_rank: Option<u64>,
}

/// Range of `PaintCache::entries` emitted by a `MessageFrame` or `ScrollingMessageFrame`,
/// allowing fading lines to update in place while their emitted line count stays constant.
#[derive(Clone)]
struct CachedMessageRange {
    range: std::ops::Range<usize>,
    zkey: order::ZKey,
    clip: Option<Rect>,
}

/// What [`UiScript::with_paint_cache`] did to the list since the call before it.
#[derive(Clone, Copy, Debug)]
pub enum PaintChange<'a> {
    /// Every entry kept its place; these, ascending, were written.
    InPlace(&'a [usize]),
    /// Entries came, went or moved: where each one stood.
    Moved(&'a [Origin]),
    /// The list was extracted whole.
    Whole,
}

/// Where an entry of the paint list stood in the list before it. The places a list's entries name
/// ascend, so what a place left out stood between its neighbours'.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Origin(u32);

impl Origin {
    /// In no place of the old list.
    pub const NEW: Origin = Origin(u32::MAX);
    const WRITTEN: u32 = 1 << 31;

    fn at(place: usize) -> Origin {
        Origin(place as u32)
    }

    fn written(self) -> Origin {
        Origin(self.0 | Self::WRITTEN)
    }

    /// The old place, `None` for a [`Self::NEW`] entry.
    pub fn place(self) -> Option<usize> {
        (self != Self::NEW).then_some((self.0 & !Self::WRITTEN) as usize)
    }

    /// Whether the entry may differ from the one that stood there.
    pub fn is_written(self) -> bool {
        self.0 & Self::WRITTEN != 0
    }
}

/// Incremental paint-only extract cache kept on [`Model`] so steady or lightly-dirty frames avoid
/// walking all ~4,000 visible UI entries and copying their strings every frame.
#[derive(Clone, Default)]
pub(crate) struct PaintCache {
    valid: bool,
    key: Option<PaintStructuralKey>,
    last_mouseover: Option<FrameHandle>,
    pub(crate) entries: Vec<ExtractedQuad>,
    target_meta: FastHashMap<ZTarget, CachedTarget>,
    message_ranges: FastHashMap<FrameHandle, CachedMessageRange>,
    pub(crate) dirty_indices: Vec<usize>,
    moves: Moves,
    dirty_frames_scratch: Vec<FrameHandle>,
    rect_dirty_frames_scratch: Vec<FrameHandle>,
    dirty_regions_scratch: Vec<RegionHandle>,
    dirty_targets_scratch: FastHashSet<ZTarget>,
    dirty_msg_frames_scratch: Vec<FrameHandle>,
    msg_lines_scratch: Vec<ExtractedQuad>,
    /// The [`order::quad_run`] of each batch to sort again.
    dirty_batches_scratch: Vec<u128>,
    relinked_scratch: Vec<FrameHandle>,
    gone_regions_scratch: Vec<RegionHandle>,
    part: PaintPart,
    /// How many times the list was extracted whole.
    #[cfg(test)]
    whole_lists: usize,
}

/// What [`UiScript::relink_paint_entries`] extracts for the relinked frames alone, and its
/// buffers.
#[derive(Clone, Default)]
struct PaintPart {
    entries: Vec<ExtractedQuad>,
    target_meta: FastHashMap<ZTarget, CachedTarget>,
    message_ranges: FastHashMap<FrameHandle, CachedMessageRange>,
    /// The list the merge drains.
    old: Vec<ExtractedQuad>,
    old_origins: Vec<Origin>,
    /// Each old and each new entry's index in the merged list, [`DROPPED`] for none.
    old_at: Vec<usize>,
    new_at: Vec<usize>,
}

const DROPPED: usize = usize::MAX;

/// Where the entries stood before an update that changed their places.
#[derive(Clone, Default)]
struct Moves {
    /// Whether this update changed any place.
    any: bool,
    /// One for each entry, while `any`.
    origins: Vec<Origin>,
}

impl Moves {
    /// The `len` entries are about to change places: `origins` stands for the list as it is now,
    /// the entries `dirty` names written.
    fn begin(&mut self, len: usize, dirty: &mut Vec<usize>) {
        if !self.any {
            self.any = true;
            self.origins.clear();
            self.origins.extend((0..len).map(Origin::at));
        }
        for i in dirty.drain(..) {
            self.origins[i] = self.origins[i].written();
        }
    }
}

/// What [`UiScript::relink_paint_entries`] did to the list.
#[derive(PartialEq, Eq)]
enum Relink {
    Unchanged,
    Merged,
    NeedsFull,
}

/// The run of the batch `meta`'s entry sits in, if another entry shares it, to sort again.
fn shared_run(entries: &[ExtractedQuad], meta: CachedTarget) -> Option<u128> {
    let run = order::quad_run(meta.zkey.raw())?;
    let shares = |i: usize| entries.get(i).is_some_and(|e| order::run_key(e.z) == run);
    (meta.idx.checked_sub(1).is_some_and(shares) || shares(meta.idx + 1)).then_some(run)
}

enum SingleTarget {
    Omitted,
    NeedsFull,
    One {
        quad: ExtractedQuad,
        batch_rank: Option<u64>,
    },
}

/// Evaluate a single target for `paint_only` mode (used by incremental [`PaintCache`] updates).
/// When `zkey` is `None`, only checks whether the target is omitted (for dirty targets absent from
/// `target_meta`).
#[allow(clippy::too_many_arguments)]
fn eval_paint_target(
    model: &Model,
    target: ZTarget,
    zkey: Option<order::ZKey>,
    clip: Option<Rect>,
    has_movies: bool,
    no_simple_html: bool,
    default_data: &RegionData,
) -> SingleTarget {
    match target {
        ZTarget::Frame(fh) => {
            let frame = model.arena.frame(fh);
            if !frame.is_some_and(|f| f.effective_visible) {
                return SingleTarget::Omitted;
            }
            let has_message_lines = match frame.map(|f| &f.kind_state) {
                Some(crate::widget::KindState::ScrollingMessage(smf)) => !smf.lines.is_empty(),
                Some(crate::widget::KindState::Message(mf)) => !mf.lines.is_empty(),
                _ => false,
            };
            let content = match frame.map(|f| &f.kind_state) {
                Some(crate::widget::KindState::Minimap(_)) => QuadContent::Minimap {
                    zoom: model.minimap.zoom,
                    inside_zoom: model.minimap.inside_zoom,
                },
                Some(crate::widget::KindState::Model(m)) => QuadContent::ModelPane {
                    handle: fh,
                    name: frame.and_then(|f| f.name.clone()),
                    character: m.character.is_some(),
                    model: m.path.clone(),
                    depth_fill: m.depth_fill,
                    facing: m.facing,
                    model_scale: m.scale,
                    position: m.position,
                    own_alpha: frame.map_or(1.0, |f| crate::color::alpha_f32(f.alpha)),
                    icon: m.icon.clone(),
                    camera: m.camera.clone(),
                    light: m.light,
                    fog: m.scene_fog(),
                    ffx: m.ffx,
                },
                _ if has_movies && model.movie_drawn(fh) => QuadContent::Movie { handle: fh },
                _ => QuadContent::Frame,
            };
            if has_message_lines {
                return SingleTarget::NeedsFull;
            }
            if matches!(content, QuadContent::Frame) {
                return SingleTarget::Omitted;
            }
            let Some(zkey) = zkey else {
                return SingleTarget::NeedsFull;
            };
            let alpha = frame.map_or(1.0, |f| crate::color::alpha_f32(f.alpha));
            let scale = frame.map(|f| f.effective_scale).unwrap_or(1.0);
            let rect = model.frame_rect(fh);
            // `paint_traversal_with_scopes` already placed ModelPane/Movie callbacks at ARTWORK.
            let z = zkey.raw();
            SingleTarget::One {
                quad: ExtractedQuad {
                    target,
                    z,
                    rect,
                    alpha,
                    content,
                    clip,
                    scale,
                },
                batch_rank: None,
            }
        }
        ZTarget::Region(rh) => {
            let data_ref = model.region_data.get(&rh);
            if data_ref.is_some_and(|d| d.hidden) {
                return SingleTarget::Omitted;
            }
            let region = model.arena.region(rh);
            if region.map(|r| r.kind) == Some(crate::widget::RegionKind::Title) {
                return SingleTarget::Omitted;
            }
            let is_text = matches!(
                region.map(|r| r.kind),
                Some(crate::widget::RegionKind::FontString)
            );
            if is_text && data_ref.is_none_or(|d| d.text.is_none()) {
                return SingleTarget::Omitted;
            }
            if !is_text && data_ref.is_some_and(super::nameplate::is_unpainted_glow) {
                return SingleTarget::Omitted;
            }
            let owner = region.map(|r| r.owner);
            let owner_frame = owner.and_then(|o| model.arena.frame(o));
            if !owner_frame.is_some_and(|f| f.effective_visible) {
                return SingleTarget::Omitted;
            }
            if let (Some(r), Some(f)) = (region, owner_frame) {
                if f.disabled_layers & (1 << r.draw_layer.index()) != 0 {
                    return SingleTarget::Omitted;
                }
            }
            let data = data_ref.unwrap_or(default_data);
            if is_text
                && data.font_path.is_none()
                && !super::font_block::has_font(model, rh)
            {
                return SingleTarget::Omitted;
            }
            let mut rect: Option<Rect> = None;
            let mut custom_rect = false;
            let mut color_art: Option<QuadContent> = None;
            let mut label_offset = [0.0f32; 2];
            let mut edit_box_flags = (false, false);
            if let Some(f) = owner_frame {
                match &f.kind_state {
                    crate::widget::KindState::StatusBar(sb) => {
                        if sb.bar == Some(rh) {
                            rect = owner.and_then(|o| model.frame_rect(o));
                            custom_rect = true;
                        }
                    }
                    crate::widget::KindState::Slider(sl) => {
                        if sl.thumb == Some(rh) {
                            let tsize = super::region::screen_span(model, rh);
                            rect = owner.and_then(|o| model.frame_rect(o)).map(|r| {
                                slider::thumb_rect(r, tsize, sl.vertical, sl.fraction())
                            });
                            custom_rect = true;
                        }
                    }
                    crate::widget::KindState::ColorSelect(cs) => {
                        if cs.wheel_thumb == Some(rh) {
                            let scale = f.effective_scale;
                            let tsize = data_ref
                                .and_then(|d| d.size_script(model.layout_units()))
                                .map(|(w, h)| (w * scale, h * scale));
                            rect = cs
                                .wheel
                                .and_then(|w| model.region_rect(w))
                                .map(|w| colorselect::wheel_thumb_rect(w, tsize, cs.hsv));
                            custom_rect = true;
                        } else if cs.value_thumb == Some(rh) {
                            let scale = f.effective_scale;
                            let tsize = data_ref
                                .and_then(|d| d.size_script(model.layout_units()))
                                .map(|(w, h)| (w * scale, h * scale));
                            let wheel = cs.wheel.and_then(|w| model.region_rect(w));
                            rect = cs.value_strip.and_then(|v| model.region_rect(v)).map(|v| {
                                colorselect::value_thumb_rect(v, wheel, tsize, cs.hsv)
                            });
                            custom_rect = true;
                        } else if cs.wheel == Some(rh) {
                            color_art = Some(QuadContent::ColorWheel);
                        } else if cs.value_strip == Some(rh) {
                            color_art = Some(QuadContent::ColorValue {
                                hue: cs.hsv[0],
                                sat: cs.hsv[1],
                            });
                        }
                    }
                    crate::widget::KindState::Button(bs) => {
                        let hovered = owner.is_some() && model.mouseover == owner;
                        if !bs.highlight_draws(rh, hovered) {
                            return SingleTarget::Omitted;
                        }
                        if bs.text == Some(rh) {
                            label_offset = bs.label_offset(model.layout_units());
                        }
                    }
                    crate::widget::KindState::EditBox(eb)
                        if is_text && eb.text_region == Some(rh) =>
                    {
                        edit_box_flags = (!eb.multi_line, eb.multi_line);
                    }
                    _ => {}
                }
            }
            if !is_text
                && color_art.is_none()
                && data.tex.path().is_none()
                && data.tex.fill().is_none()
                && data.portrait_unit.is_none()
                && data.tex.id().is_none()
            {
                return SingleTarget::Omitted;
            }
            if !custom_rect {
                rect = model
                    .region_rect(rh)
                    .or_else(|| (!is_text).then(|| model.region_kept_rect(rh)).flatten());
            }
            if is_text && rect.is_none() {
                return SingleTarget::Omitted;
            }
            let Some(zkey) = zkey else {
                return SingleTarget::NeedsFull;
            };
            let region_tex = data.tex.id();
            let alpha = owner_frame.map_or(1.0, |f| crate::color::alpha_f32(f.alpha))
                * data.alpha.map_or(1.0, crate::color::alpha_f32);
            if !is_text && data.tex_coord_modifies_rect {
                rect = rect.map(|r| modified_rect(r, data.tex_coords));
            }
            if label_offset != [0.0, 0.0] {
                let k = model.layout_unit() * owner_frame.map_or(1.0, |f| f.effective_scale);
                let (dx, dy) = (label_offset[0] * k, label_offset[1] * k);
                rect = rect.map(|r| {
                    crate::layout::Rect::new(
                        r.bottom + dy,
                        r.left + dx,
                        r.top + dy,
                        r.right + dx,
                    )
                });
            }
            let scale = owner_frame.map(|f| f.effective_scale).unwrap_or(1.0);
            let z = zkey.raw();
            if let Some(art) = color_art
                .filter(|_| data.tex.path().is_none() && data.tex.fill().is_none())
            {
                let batch_rank = order::quad_batch(z).map(|_| 0u64);
                SingleTarget::One {
                    quad: ExtractedQuad {
                        target,
                        z,
                        rect,
                        alpha,
                        content: art,
                        clip,
                        scale,
                    },
                    batch_rank,
                }
            } else if is_text {
                let spacing = data.line_gap();
                let text_height = data.text_height(model.layout_units());
                let font_height = data.font_height_script(model.layout_units());
                let text_color = data.vertex_color_or_white();
                let (edit_line, edit_multi_wrap) = edit_box_flags;
                SingleTarget::One {
                    quad: ExtractedQuad {
                        target,
                        z,
                        rect,
                        alpha,
                        clip,
                        scale,
                        content: QuadContent::Text {
                            text: data.text.clone(),
                            color: Some(text_color.to_f32()),
                            justify_h: data.justify.paint_h(),
                            justify_v: data.justify.paint_v(),
                            font: data.font_path.clone(),
                            font_height,
                            text_height,
                            shadow: data.font_shadow.map(|s| s.drawn(model.layout_units())),
                            outline: data.outline,
                            monochrome: data.monochrome,
                            spacing,
                            alpha_gradient: data.alpha_gradient,
                            world_seat: owner
                                .is_some_and(|o| super::nameplate::is_world_seated(model, o)),
                            edit_line,
                            non_space_wrap: data.non_space_wrap || edit_multi_wrap,
                            max_lines: data.max_lines,
                            link_owner: if no_simple_html {
                                None
                            } else {
                                owner.filter(|o| {
                                    model
                                        .simple_html
                                        .get(o)
                                        .is_some_and(|st| st.blocks.contains(&rh))
                                })
                            },
                        },
                    },
                    batch_rank: None,
                }
            } else {
                let fill = data.tex.fill();
                let has_path = data.tex.path().is_some();
                let has_texture = has_path || fill.is_some();
                let wrap = data.tex.wrap();
                let batch_rank = order::quad_batch(z)
                    .and_then(|_| region_tex.map(|id| model.texels.stamp(id)));
                SingleTarget::One {
                    quad: ExtractedQuad {
                        target,
                        z,
                        rect,
                        alpha,
                        clip,
                        scale,
                        content: QuadContent::Texture {
                            path: data.tex.path().clone(),
                            color: has_texture
                                .then(|| {
                                    let mut tint =
                                        data.vertex_color.map(crate::color::Rgba8::to_f32);
                                    if let (Some(t), Some(k)) = (
                                        tint.as_mut(),
                                        super::nameplate::lit_fill_boost(model, rh),
                                    ) {
                                        t[..3].iter_mut().for_each(|c| *c *= k);
                                    }
                                    texture_color(fill.map(crate::color::Rgba8::to_f32), tint)
                                })
                                .flatten(),
                            gradient: data
                                .gradient
                                .filter(|_| has_texture)
                                .map(|g| g.vertex_colors()),
                            blend: drawn_blend(
                                data.blend,
                                owner_frame.map_or(1.0, |f| crate::color::alpha_f32(f.alpha)),
                                data.alpha.map_or(1.0, crate::color::alpha_f32),
                                data.vertex_color.map(crate::color::Rgba8::to_f32),
                                data.gradient.map(|g| g.vertex_colors()),
                            ),
                            tex_coords: data.tex_coords,
                            wrap,
                            circular: data.circular,
                            portrait_unit: data.portrait_unit.clone(),
                            rotation: data.rotation,
                            desaturated: data.desaturated && has_path,
                        },
                    },
                    batch_rank,
                }
            }
        }
    }
}

/// Copy `src` into `dst`, reusing `dst`'s heap allocation (and skipping the copy when equal).
#[inline]
fn reuse_opt_string(dst: &mut Option<String>, src: Option<&str>) {
    match (dst.as_mut(), src) {
        (Some(d), Some(s)) => {
            if d.as_str() != s {
                d.clear();
                d.push_str(s);
            }
        }
        (None, Some(s)) => *dst = Some(s.to_owned()),
        (Some(_), None) => *dst = None,
        (None, None) => {}
    }
}

/// In-place writer over a caller-owned `Vec<ExtractedQuad>` that reuses existing slots and their
/// heap-allocated `String` buffers inside `QuadContent::Texture` / `QuadContent::Text` across
/// frames instead of dropping and re-allocating thousands of strings every frame.
pub(super) struct QuadSink<'a> {
    out: &'a mut Vec<ExtractedQuad>,
    len: usize,
}

impl<'a> QuadSink<'a> {
    fn new(out: &'a mut Vec<ExtractedQuad>) -> Self {
        Self { out, len: 0 }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(super) fn reverse_from(&mut self, first: usize) {
        self.out[first..self.len].reverse();
    }

    fn finish(self) -> &'a mut Vec<ExtractedQuad> {
        self.out.truncate(self.len);
        self.out
    }

    fn push_other(&mut self, quad: ExtractedQuad) {
        if self.len < self.out.len() {
            self.out[self.len] = quad;
        } else {
            self.out.push(quad);
        }
        self.len += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn push_texture(
        &mut self,
        target: ZTarget,
        z: u128,
        rect: Option<Rect>,
        alpha: f32,
        clip: Option<Rect>,
        scale: f32,
        path: Option<&str>,
        color: Option<[f32; 4]>,
        gradient: Option<[[f32; 4]; 4]>,
        blend: crate::script::BlendMode,
        tex_coords: Option<TexCoords>,
        wrap: bool,
        circular: bool,
        portrait_unit: Option<&str>,
        rotation: f32,
        desaturated: bool,
    ) {
        if self.len < self.out.len() {
            let slot = &mut self.out[self.len];
            slot.target = target;
            slot.z = z;
            slot.rect = rect;
            slot.alpha = alpha;
            slot.clip = clip;
            slot.scale = scale;
            if let QuadContent::Texture {
                path: dst_path,
                color: dst_color,
                gradient: dst_grad,
                blend: dst_blend,
                tex_coords: dst_tc,
                wrap: dst_wrap,
                circular: dst_circ,
                portrait_unit: dst_pu,
                rotation: dst_rot,
                desaturated: dst_desat,
            } = &mut slot.content
            {
                reuse_opt_string(dst_path, path);
                *dst_color = color;
                *dst_grad = gradient;
                *dst_blend = blend;
                *dst_tc = tex_coords;
                *dst_wrap = wrap;
                *dst_circ = circular;
                reuse_opt_string(dst_pu, portrait_unit);
                *dst_rot = rotation;
                *dst_desat = desaturated;
                self.len += 1;
                return;
            }
            slot.content = QuadContent::Texture {
                path: path.map(str::to_owned),
                color,
                gradient,
                blend,
                tex_coords,
                wrap,
                circular,
                portrait_unit: portrait_unit.map(str::to_owned),
                rotation,
                desaturated,
            };
        } else {
            self.out.push(ExtractedQuad {
                target,
                z,
                rect,
                alpha,
                clip,
                scale,
                content: QuadContent::Texture {
                    path: path.map(str::to_owned),
                    color,
                    gradient,
                    blend,
                    tex_coords,
                    wrap,
                    circular,
                    portrait_unit: portrait_unit.map(str::to_owned),
                    rotation,
                    desaturated,
                },
            });
        }
        self.len += 1;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_text(
        &mut self,
        target: ZTarget,
        z: u128,
        rect: Option<Rect>,
        alpha: f32,
        clip: Option<Rect>,
        scale: f32,
        text: Option<&str>,
        color: Option<[f32; 4]>,
        justify_h: crate::script::JustifyH,
        justify_v: crate::script::JustifyV,
        font: Option<&str>,
        font_height: Option<f32>,
        text_height: Option<f32>,
        shadow: Option<crate::script::TextShadow>,
        outline: crate::script::Outline,
        monochrome: bool,
        spacing: f32,
        alpha_gradient: Option<(f32, f32)>,
        world_seat: bool,
        edit_line: bool,
        non_space_wrap: bool,
        max_lines: u32,
        link_owner: Option<FrameHandle>,
    ) {
        if self.len < self.out.len() {
            let slot = &mut self.out[self.len];
            slot.target = target;
            slot.z = z;
            slot.rect = rect;
            slot.alpha = alpha;
            slot.clip = clip;
            slot.scale = scale;
            if let QuadContent::Text {
                text: dst_text,
                color: dst_color,
                justify_h: dst_jh,
                justify_v: dst_jv,
                font: dst_font,
                font_height: dst_fh,
                text_height: dst_th,
                shadow: dst_shadow,
                outline: dst_outline,
                monochrome: dst_mono,
                spacing: dst_spacing,
                alpha_gradient: dst_ag,
                world_seat: dst_ws,
                edit_line: dst_el,
                non_space_wrap: dst_nsw,
                max_lines: dst_ml,
                link_owner: dst_lo,
            } = &mut slot.content
            {
                reuse_opt_string(dst_text, text);
                *dst_color = color;
                *dst_jh = justify_h;
                *dst_jv = justify_v;
                reuse_opt_string(dst_font, font);
                *dst_fh = font_height;
                *dst_th = text_height;
                *dst_shadow = shadow;
                *dst_outline = outline;
                *dst_mono = monochrome;
                *dst_spacing = spacing;
                *dst_ag = alpha_gradient;
                *dst_ws = world_seat;
                *dst_el = edit_line;
                *dst_nsw = non_space_wrap;
                *dst_ml = max_lines;
                *dst_lo = link_owner;
                self.len += 1;
                return;
            }
            slot.content = QuadContent::Text {
                text: text.map(str::to_owned),
                color,
                justify_h,
                justify_v,
                font: font.map(str::to_owned),
                font_height,
                text_height,
                shadow,
                outline,
                monochrome,
                spacing,
                alpha_gradient,
                world_seat,
                edit_line,
                non_space_wrap,
                max_lines,
                link_owner,
            };
        } else {
            self.out.push(ExtractedQuad {
                target,
                z,
                rect,
                alpha,
                clip,
                scale,
                content: QuadContent::Text {
                    text: text.map(str::to_owned),
                    color,
                    justify_h,
                    justify_v,
                    font: font.map(str::to_owned),
                    font_height,
                    text_height,
                    shadow,
                    outline,
                    monochrome,
                    spacing,
                    alpha_gradient,
                    world_seat,
                    edit_line,
                    non_space_wrap,
                    max_lines,
                    link_owner,
                },
            });
        }
        self.len += 1;
    }
}

/// Reusable scratch buffers for [`UiScript::extract_into`] so steady-state frames allocate none.
#[derive(Default)]
struct ExtractScratch {
    batch_quads: Vec<layer_batch::BatchQuad>,
    sort: layer_batch::Scratch,
    clip_memo: crate::fast_map::FastHashMap<FrameHandle, Option<Rect>>,
}

thread_local! {
    static EXTRACT_SCRATCH: std::cell::RefCell<ExtractScratch> =
        std::cell::RefCell::new(ExtractScratch::default());
}

impl UiScript {
    /// Every live draw target, visible or not: each frame's slot then its regions, in arena order.
    /// Handles are generational, so a diff across a load names exactly what the load created.
    pub fn live_targets(&self) -> Vec<ZTarget> {
        let model = self.model_ref();
        let mut out = Vec::new();
        for (fh, frame) in model.arena.iter_frames() {
            out.push(ZTarget::Frame(fh));
            out.extend(frame.regions.iter().copied().map(ZTarget::Region));
        }
        out
    }

    /// The frame a draw target belongs to: itself for a frame slot, the owner for a region.
    pub fn target_frame(&self, target: ZTarget) -> Option<FrameHandle> {
        match target {
            ZTarget::Frame(fh) => self.model_ref().arena.frame(fh).map(|_| fh),
            ZTarget::Region(rh) => self.model_ref().arena.region(rh).map(|r| r.owner),
        }
    }

    /// A frame's parent, or `None` for a top-level frame or a stale handle.
    pub fn frame_parent(&self, frame: FrameHandle) -> Option<FrameHandle> {
        self.model_ref().arena.frame(frame)?.parent
    }

    /// A frame's name, or `None` for an anonymous frame or a stale handle.
    pub fn frame_name(&self, frame: FrameHandle) -> Option<String> {
        self.model_ref().arena.frame(frame)?.name.clone()
    }

    /// The name of the nearest named frame at or above `target`.
    pub fn target_owner_name(&self, target: ZTarget) -> Option<String> {
        let model = self.model_ref();
        let mut frame = match target {
            ZTarget::Frame(fh) => Some(fh),
            ZTarget::Region(rh) => Some(model.arena.region(rh)?.owner),
        };
        while let Some(fh) = frame {
            let f = model.arena.frame(fh)?;
            if let Some(name) = &f.name {
                return Some(name.clone());
            }
            frame = f.parent;
        }
        None
    }

    /// The render list in painter order, ascending by `ZKey`; call [`UiScript::resolve`] first.
    pub fn extract(&self) -> Vec<ExtractedQuad> {
        let mut out = Vec::new();
        self.extract_into(&mut out);
        out
    }

    /// Populate `out` with the render list in painter order, reusing its allocation across frames.
    pub fn extract_into(&self, out: &mut Vec<ExtractedQuad>) {
        self.extract_inner(out, false);
    }

    /// Populate `out` with only the entries that draw in the renderer, omitting no-op
    /// [`QuadContent::Frame`] shells, empty unset `Texture`s, and unset/unresolved `FontString`s.
    /// Preserves `ScrollingMessageFrame` / `MessageFrame` lines and layer-batch texture sorting.
    pub fn extract_paint_into(&self, out: &mut Vec<ExtractedQuad>) {
        self.extract_inner(out, true);
    }

    /// Update the incremental paint-only cache in place and borrow its entries alongside what
    /// changed since the previous call. Avoids walking or copying all ~4,000 UI entries on steady
    /// or lightly-dirty frames.
    pub fn with_paint_cache<R>(&self, f: impl FnOnce(&[ExtractedQuad], PaintChange<'_>) -> R) -> R {
        let in_place = self.update_paint_cache();
        if !in_place {
            let cache = &mut self.model_mut().paint_cache;
            if cache.moves.any {
                cache
                    .moves
                    .begin(cache.entries.len(), &mut cache.dirty_indices);
            }
        }
        let model = self.model_ref();
        let cache = &model.paint_cache;
        let change = match (in_place, cache.moves.any) {
            (true, _) => PaintChange::InPlace(&cache.dirty_indices),
            (false, true) => PaintChange::Moved(&cache.moves.origins),
            (false, false) => PaintChange::Whole,
        };
        f(&cache.entries, change)
    }

    /// Refresh [`Model::paint_cache`] incrementally when possible; returns `true` if updated in
    /// place without shifting entry indices (`paint_cache.dirty_indices` lists every modified
    /// slot), or `false` if rebuilt in full or if a relinked frame or a message-frame splice shifted entry indices
    /// (signaling downstream consumers to re-align from the updated `paint_cache.entries`).
    fn update_paint_cache(&self) -> bool {
        let mut model = self.model_mut();
        model.texels.flush();
        let key = PaintStructuralKey::of(&model);
        let mut cache = std::mem::take(&mut model.paint_cache);
        cache.dirty_indices.clear();
        cache.moves.any = false;
        cache.dirty_frames_scratch.clear();
        cache.rect_dirty_frames_scratch.clear();
        cache.dirty_regions_scratch.clear();
        cache.dirty_batches_scratch.clear();
        // Arena dirty frames (visibility, alpha, scale, disabled layers) cascade to all regions.
        let arena_full = model.arena.take_paint_dirty(&mut cache.dirty_frames_scratch);
        // Layout/messageframe dirty frames only affect the frame itself (or StatusBar::bar /
        // Slider::thumb / MessageFrame lines) — never cascade to unrelated sibling regions.
        cache
            .rect_dirty_frames_scratch
            .append(&mut model.paint_dirty_frames);
        let region_full = model
            .region_data
            .take_dirty(&mut cache.dirty_regions_scratch);
        cache
            .dirty_regions_scratch
            .append(&mut model.paint_dirty_regions);
        let model_full = std::mem::take(&mut model.paint_full_dirty);
        cache.relinked_scratch.clear();
        cache.gone_regions_scratch.clear();
        model
            .arena
            .take_paint_relinked(&mut cache.relinked_scratch, &mut cache.gone_regions_scratch);
        // A plate whose batch wait began or ended leaves or joins the list, with all under it.
        let mut next = cache.relinked_scratch.len();
        model.nameplates.take_repaint(&mut cache.relinked_scratch);
        while let Some(&fh) = cache.relinked_scratch.get(next) {
            if let Some(f) = model.arena.frame(fh) {
                cache.relinked_scratch.extend_from_slice(&f.children);
            }
            next += 1;
        }
        if cache.last_mouseover != model.mouseover {
            // Only `Button` highlight regions read `model.mouseover`; dirty just the old and new
            // buttons' highlight regions instead of every region on the button.
            for fh in [cache.last_mouseover, model.mouseover].into_iter().flatten() {
                if let Some(crate::widget::KindState::Button(bs)) =
                    model.arena.frame(fh).map(|f| &f.kind_state)
                {
                    if let Some(hl) = bs.highlight {
                        cache.dirty_regions_scratch.push(hl);
                    }
                }
            }
            cache.last_mouseover = model.mouseover;
        }

        if cache.dirty_frames_scratch.len() > 1 {
            cache
                .dirty_frames_scratch
                .sort_unstable_by_key(|h| h.fingerprint_bits());
            cache.dirty_frames_scratch.dedup();
        }
        if cache.rect_dirty_frames_scratch.len() > 1 {
            cache
                .rect_dirty_frames_scratch
                .sort_unstable_by_key(|h| h.fingerprint_bits());
            cache.rect_dirty_frames_scratch.dedup();
        }
        if cache.dirty_regions_scratch.len() > 1 {
            cache
                .dirty_regions_scratch
                .sort_unstable_by_key(|h| h.fingerprint_bits());
            cache.dirty_regions_scratch.dedup();
        }

        let mut layout_shifted = false;
        let mut can_incremental = cache.valid
            && cache.key == Some(key)
            && !arena_full
            && !region_full
            && !model_full
            && !key.has_movies
            && cache.dirty_frames_scratch.len()
                + cache.rect_dirty_frames_scratch.len()
                + cache.dirty_regions_scratch.len()
                <= 1024;

        // The relinked frames take their new places first, so what follows finds every entry.
        if can_incremental
            && !(cache.relinked_scratch.is_empty() && cache.gone_regions_scratch.is_empty())
        {
            drop(model);
            match self.relink_paint_entries(&mut cache) {
                Relink::Unchanged => {}
                Relink::Merged => layout_shifted = true,
                Relink::NeedsFull => can_incremental = false,
            }
            model = self.model_mut();
        }

        if can_incremental {
            if cache.dirty_frames_scratch.is_empty()
                && cache.rect_dirty_frames_scratch.is_empty()
                && cache.dirty_regions_scratch.is_empty()
            {
                model.paint_cache = cache;
                drop(model);
                if extract_verify_enabled() {
                    self.verify_paint_cache();
                }
                return !layout_shifted;
            }
            cache.dirty_targets_scratch.clear();
            cache.dirty_msg_frames_scratch.clear();
            let mut need_full = false;
            // Cascading arena-dirty frames (visibility, alpha, scale, disabled layers).
            for &fh in &cache.dirty_frames_scratch {
                if let Some(f) = model.arena.frame(fh) {
                    if !f.effective_visible
                        && !cache.target_meta.contains_key(&ZTarget::Frame(fh))
                        && !cache.message_ranges.contains_key(&fh)
                        && f.regions
                            .iter()
                            .all(|&rh| !cache.target_meta.contains_key(&ZTarget::Region(rh)))
                    {
                        continue;
                    }
                    match f.kind_state {
                        crate::widget::KindState::Scroll(_) => {
                            need_full = true;
                            break;
                        }
                        crate::widget::KindState::Message(_)
                        | crate::widget::KindState::ScrollingMessage(_) => {
                            if cache.message_ranges.contains_key(&fh) {
                                cache.dirty_msg_frames_scratch.push(fh);
                                for &rh in &f.regions {
                                    cache.dirty_targets_scratch.insert(ZTarget::Region(rh));
                                }
                            } else {
                                let has_lines = match &f.kind_state {
                                    crate::widget::KindState::Message(mf) => !mf.lines.is_empty(),
                                    crate::widget::KindState::ScrollingMessage(smf) => {
                                        !smf.lines.is_empty()
                                    }
                                    _ => false,
                                };
                                if has_lines {
                                    need_full = true;
                                    break;
                                }
                                for &rh in &f.regions {
                                    cache.dirty_targets_scratch.insert(ZTarget::Region(rh));
                                }
                            }
                        }
                        _ => {
                            cache.dirty_targets_scratch.insert(ZTarget::Frame(fh));
                            for &rh in &f.regions {
                                cache.dirty_targets_scratch.insert(ZTarget::Region(rh));
                            }
                        }
                    }
                } else if cache.target_meta.contains_key(&ZTarget::Frame(fh))
                    || cache.message_ranges.contains_key(&fh)
                {
                    need_full = true;
                    break;
                }
            }
            // Non-cascading rect/messageframe-dirty frames.
            if !need_full {
                for &fh in &cache.rect_dirty_frames_scratch {
                    if let Some(f) = model.arena.frame(fh) {
                        match &f.kind_state {
                            crate::widget::KindState::Scroll(_) => {
                                need_full = true;
                                break;
                            }
                            crate::widget::KindState::Message(_)
                            | crate::widget::KindState::ScrollingMessage(_) => {
                                if cache.message_ranges.contains_key(&fh) {
                                    cache.dirty_msg_frames_scratch.push(fh);
                                } else {
                                    let has_lines = match &f.kind_state {
                                        crate::widget::KindState::Message(mf) => {
                                            !mf.lines.is_empty()
                                        }
                                        crate::widget::KindState::ScrollingMessage(smf) => {
                                            !smf.lines.is_empty()
                                        }
                                        _ => false,
                                    };
                                    if has_lines && f.effective_visible {
                                        need_full = true;
                                        break;
                                    }
                                }
                            }
                            crate::widget::KindState::StatusBar(sb) => {
                                if let Some(bar) = sb.bar {
                                    cache.dirty_targets_scratch.insert(ZTarget::Region(bar));
                                }
                            }
                            crate::widget::KindState::Slider(sl) => {
                                if let Some(thumb) = sl.thumb {
                                    cache.dirty_targets_scratch.insert(ZTarget::Region(thumb));
                                }
                            }
                            _ => {
                                if cache.target_meta.contains_key(&ZTarget::Frame(fh))
                                    || matches!(
                                        f.kind_state,
                                        crate::widget::KindState::Minimap(_)
                                            | crate::widget::KindState::Model(_)
                                    )
                                {
                                    cache.dirty_targets_scratch.insert(ZTarget::Frame(fh));
                                }
                            }
                        }
                    } else if cache.target_meta.contains_key(&ZTarget::Frame(fh))
                        || cache.message_ranges.contains_key(&fh)
                    {
                        need_full = true;
                        break;
                    }
                }
            }
            if !need_full {
                for &rh in &cache.dirty_regions_scratch {
                    cache.dirty_targets_scratch.insert(ZTarget::Region(rh));
                    // ColorSelect thumbs derive their rect from sibling `wheel`/`value_strip`.
                    if let Some(owner) = model.arena.region(rh).map(|r| r.owner) {
                        if let Some(f) = model.arena.frame(owner) {
                            if matches!(f.kind_state, crate::widget::KindState::ColorSelect(_)) {
                                for &sib in &f.regions {
                                    cache.dirty_targets_scratch.insert(ZTarget::Region(sib));
                                }
                            }
                        }
                    }
                }
            }
            if cache.dirty_msg_frames_scratch.len() > 1 {
                cache
                    .dirty_msg_frames_scratch
                    .sort_unstable_by_key(|h| h.fingerprint_bits());
                cache.dirty_msg_frames_scratch.dedup();
            }
            if !need_full && cache.dirty_targets_scratch.len() <= 1024 {
                // Incremental `MessageFrame` / `ScrollingMessageFrame` updates: shrink/same-length
                // updates reuse slots in place (padding shrunk slots with tombstones); growth
                // splices `cache.entries` and shifts `target_meta` + sibling `message_ranges`.
                for &fh in &cache.dirty_msg_frames_scratch {
                    let Some(mr) = cache.message_ranges.get(&fh).cloned() else {
                        need_full = true;
                        break;
                    };
                    let Some(f) = model.arena.frame(fh) else {
                        need_full = true;
                        break;
                    };
                    cache.msg_lines_scratch.clear();
                    if f.effective_visible {
                        if let Some(fr) = model.frame_rect(fh) {
                            let paint = super::layout::FramePaint {
                                alpha: crate::color::alpha_f32(f.alpha),
                                scale: f.effective_scale,
                            };
                            let mut sink = QuadSink::new(&mut cache.msg_lines_scratch);
                            Self::emit_message_lines(
                                &model,
                                fh,
                                fr,
                                mr.zkey.raw(),
                                paint,
                                mr.clip,
                                &mut sink,
                            );
                            let _ = sink.finish();
                        }
                    }
                    let old_len = mr.range.len();
                    let new_len = cache.msg_lines_scratch.len();
                    if new_len <= old_len {
                        for (offset, line) in cache.msg_lines_scratch.drain(..).enumerate() {
                            let idx = mr.range.start + offset;
                            if cache.entries[idx] != line {
                                cache.entries[idx] = line;
                                cache.dirty_indices.push(idx);
                            }
                        }
                        for idx in (mr.range.start + new_len)..mr.range.end {
                            if !matches!(cache.entries[idx].content, QuadContent::Frame) {
                                cache.entries[idx] = ExtractedQuad {
                                    target: ZTarget::Frame(fh),
                                    z: mr.zkey.raw(),
                                    rect: None,
                                    alpha: 0.0,
                                    scale: 1.0,
                                    content: QuadContent::Frame,
                                    clip: None,
                                };
                                cache.dirty_indices.push(idx);
                            }
                        }
                    } else {
                        let delta = new_len - old_len;
                        let insert_at = mr.range.end;
                        let mr_zkey = mr.zkey;
                        cache
                            .moves
                            .begin(cache.entries.len(), &mut cache.dirty_indices);
                        // The lines there were pair with the first there are.
                        for o in &mut cache.moves.origins[mr.range.clone()] {
                            *o = o.written();
                        }
                        cache.moves.origins.splice(
                            insert_at..insert_at,
                            std::iter::repeat_n(Origin::NEW, delta),
                        );
                        cache
                            .entries
                            .splice(mr.range.clone(), cache.msg_lines_scratch.drain(..));
                        if let Some(cur) = cache.message_ranges.get_mut(&fh) {
                            cur.range.end = cur.range.start + new_len;
                        }
                        for meta in cache.target_meta.values_mut() {
                            if meta.idx >= insert_at {
                                meta.idx += delta;
                            }
                        }
                        for (&other_fh, other_mr) in &mut cache.message_ranges {
                            if other_fh != fh
                                && (other_mr.range.start > insert_at
                                    || (other_mr.range.start == insert_at
                                        && other_mr.zkey > mr_zkey))
                            {
                                other_mr.range.start += delta;
                                other_mr.range.end += delta;
                            }
                        }
                        layout_shifted = true;
                    }
                }
            }
            if !need_full && cache.dirty_targets_scratch.len() <= 1024 {
                let default_data = RegionData::default();
                let no_simple_html = model.simple_html.is_empty();
                let has_movies = key.has_movies;
                let mut late = std::mem::take(&mut cache.relinked_scratch);
                late.clear();
                for &target in &cache.dirty_targets_scratch {
                    if let Some(&meta) = cache.target_meta.get(&target) {
                        let was_tombstone =
                            matches!(cache.entries[meta.idx].content, QuadContent::Frame);
                        match eval_paint_target(
                            &model,
                            target,
                            Some(meta.zkey),
                            meta.clip,
                            has_movies,
                            no_simple_html,
                            &default_data,
                        ) {
                            SingleTarget::One {
                                mut quad,
                                batch_rank,
                            } if batch_rank == meta.batch_rank && !was_tombstone => {
                                // Preserve post-`sort_batches` z key.
                                quad.z = cache.entries[meta.idx].z;
                                if cache.entries[meta.idx] != quad {
                                    cache.entries[meta.idx] = quad;
                                    cache.dirty_indices.push(meta.idx);
                                }
                            }
                            SingleTarget::One {
                                mut quad,
                                batch_rank,
                            } => {
                                // Update `batch_rank` and entry; if this entry sits in a
                                // multi-entry `quad_batch`, schedule a local batch re-sort so
                                // texture order and post-sort `z` keys match a full extract.
                                if let Some(m) = cache.target_meta.get_mut(&target) {
                                    m.batch_rank = batch_rank;
                                }
                                quad.z = cache.entries[meta.idx].z;
                                if cache.entries[meta.idx] != quad {
                                    cache.entries[meta.idx] = quad;
                                    cache.dirty_indices.push(meta.idx);
                                }
                                cache
                                    .dirty_batches_scratch
                                    .extend(shared_run(&cache.entries, meta));
                            }
                            SingleTarget::Omitted => {
                                // Keep a zero-quad `QuadContent::Frame` tombstone in place so
                                // toggling visibility / highlight / flash / empty text back on
                                // stays O(1) instead of forcing a full 4,000-entry rebuild.
                                if !was_tombstone {
                                    cache.entries[meta.idx] = ExtractedQuad {
                                        target,
                                        z: meta.zkey.raw(),
                                        rect: None,
                                        alpha: 0.0,
                                        scale: 1.0,
                                        content: QuadContent::Frame,
                                        clip: None,
                                    };
                                    cache.dirty_indices.push(meta.idx);
                                    cache
                                        .dirty_batches_scratch
                                        .extend(shared_run(&cache.entries, meta));
                                }
                            }
                            _ => {
                                need_full = true;
                                break;
                            }
                        }
                    } else {
                        let owner = match target {
                            ZTarget::Frame(fh) => Some(fh),
                            ZTarget::Region(rh) => model.arena.region(rh).map(|r| r.owner),
                        };
                        let Some(owner) = owner
                            .filter(|&o| model.arena.frame(o).is_some_and(|f| f.effective_visible))
                        else {
                            continue;
                        };
                        if !matches!(
                            eval_paint_target(
                                &model,
                                target,
                                None,
                                None,
                                has_movies,
                                no_simple_html,
                                &default_data,
                            ),
                            SingleTarget::Omitted
                        ) {
                            // It drew nothing when its frame was last listed: list it again.
                            late.push(owner);
                        }
                    }
                }
                cache.relinked_scratch = late;
                if !need_full {
                    resort_dirty_quad_batches(&mut cache);
                    if !cache.relinked_scratch.is_empty() {
                        cache.gone_regions_scratch.clear();
                        drop(model);
                        match self.relink_paint_entries(&mut cache) {
                            Relink::Unchanged => {}
                            Relink::Merged => layout_shifted = true,
                            Relink::NeedsFull => need_full = true,
                        }
                        model = self.model_mut();
                    }
                }
                if !need_full {
                    cache.dirty_indices.sort_unstable();
                    cache.dirty_indices.dedup();
                    model.paint_cache = cache;
                    drop(model);
                    if extract_verify_enabled() {
                        self.verify_paint_cache();
                    }
                    return !layout_shifted;
                }
            }
        }

        // Full rebuild into `cache.entries`, `cache.target_meta`, and `cache.message_ranges`.
        drop(model);
        let mut entries = std::mem::take(&mut cache.entries);
        let mut target_meta = std::mem::take(&mut cache.target_meta);
        let mut message_ranges = std::mem::take(&mut cache.message_ranges);
        self.extract_inner_with_meta(
            &mut entries,
            true,
            None,
            Some(&mut target_meta),
            Some(&mut message_ranges),
        );
        cache.entries = entries;
        cache.target_meta = target_meta;
        cache.message_ranges = message_ranges;
        cache.valid = true;
        cache.moves.any = false;
        #[cfg(test)]
        {
            cache.whole_lists += 1;
        }
        cache.key = Some(key);
        self.model_mut().paint_cache = cache;
        false
    }

    /// List `cache.relinked_scratch`'s frames again at their present keys and drop the entries of
    /// `cache.gone_regions_scratch`, every other entry keeping its place among the rest.
    fn relink_paint_entries(&self, cache: &mut PaintCache) -> Relink {
        let model = self.model_ref();
        let frames = &mut cache.relinked_scratch;
        frames.sort_unstable_by_key(|h| h.fingerprint_bits());
        frames.dedup();
        let mut full = false;
        let mut regions = 0;
        frames.retain(|&fh| {
            let Some(f) = model.arena.frame(fh) else {
                return false;
            };
            // A scroll subtree draws in tree order at its ScrollFrame's place, so one frame's keys
            // read the whole tree.
            full |= f.scroll_member || matches!(f.kind_state, crate::widget::KindState::Scroll(_));
            regions += f.regions.len();
            f.effective_visible
        });
        // Past half the list, listing it whole costs no more.
        if full || regions > 256.max(cache.entries.len() / 2) {
            return Relink::NeedsFull;
        }

        let part = &mut cache.part;
        part.old_at.clear();
        part.old_at.resize(cache.entries.len(), 0);
        let mut dropped = false;
        {
            let mut drop_target = |target: ZTarget| {
                if let Some(meta) = cache.target_meta.remove(&target) {
                    part.old_at[meta.idx] = DROPPED;
                    dropped = true;
                    cache
                        .dirty_batches_scratch
                        .extend(order::quad_run(meta.zkey.raw()));
                }
            };
            for &rh in &cache.gone_regions_scratch {
                drop_target(ZTarget::Region(rh));
            }
            for &fh in frames.iter() {
                drop_target(ZTarget::Frame(fh));
                for &rh in model.arena.frame(fh).into_iter().flat_map(|f| &f.regions) {
                    drop_target(ZTarget::Region(rh));
                }
            }
        }
        for fh in frames.iter() {
            if let Some(mr) = cache.message_ranges.remove(fh) {
                dropped |= !mr.range.is_empty();
                part.old_at[mr.range].fill(DROPPED);
            }
        }
        let list = order::paint_entries_of(&model.arena, frames);
        drop(model);
        self.extract_inner_with_meta(
            &mut part.entries,
            true,
            Some(&list),
            Some(&mut part.target_meta),
            Some(&mut part.message_ranges),
        );
        if !dropped && part.entries.is_empty() && part.message_ranges.is_empty() {
            return Relink::Unchanged;
        }

        // A tombstone holds a hidden region's place; under a hidden frame the show lists it anew.
        // One of a message frame's lines is its range's, and stays.
        let model = self.model_ref();
        for (at, q) in part.old_at.iter_mut().zip(&cache.entries) {
            if *at == DROPPED || !matches!(q.content, QuadContent::Frame) {
                continue;
            }
            let owner = match q.target {
                ZTarget::Frame(fh) => Some(fh),
                ZTarget::Region(rh) => model.arena.region(rh).map(|r| r.owner),
            };
            let shown = owner
                .and_then(|o| model.arena.frame(o))
                .is_some_and(|f| f.effective_visible);
            if !shown && cache.target_meta.remove(&q.target).is_some() {
                *at = DROPPED;
            }
        }
        drop(model);

        cache
            .moves
            .begin(cache.entries.len(), &mut cache.dirty_indices);
        let part = &mut cache.part;
        std::mem::swap(&mut part.old, &mut cache.entries);
        std::mem::swap(&mut part.old_origins, &mut cache.moves.origins);
        let entries = &mut cache.entries;
        entries.clear();
        entries.reserve(part.old.len() + part.entries.len());
        let origins = &mut cache.moves.origins;
        origins.clear();
        part.new_at.clear();
        let mut fresh = part.entries.drain(..).peekable();
        let old = part.old_origins.iter().zip(part.old.drain(..));
        for (at, (&origin, q)) in part.old_at.iter_mut().zip(old) {
            if *at == DROPPED {
                continue;
            }
            let run = order::run_key(q.z);
            while let Some(f) = fresh.next_if(|f| order::run_key(f.z) < run) {
                part.new_at.push(entries.len());
                entries.push(f);
                origins.push(Origin::NEW);
            }
            *at = entries.len();
            entries.push(q);
            origins.push(origin);
        }
        for f in fresh {
            part.new_at.push(entries.len());
            entries.push(f);
            origins.push(Origin::NEW);
        }

        for meta in cache.target_meta.values_mut() {
            meta.idx = part.old_at[meta.idx];
        }
        for (target, mut meta) in part.target_meta.drain() {
            meta.idx = part.new_at[meta.idx];
            cache
                .dirty_batches_scratch
                .extend(order::quad_run(meta.zkey.raw()));
            cache.target_meta.insert(target, meta);
        }
        let place = |mr: &mut CachedMessageRange, at: &[usize]| {
            // One frame's lines share its key, so they stay side by side.
            mr.range = if mr.range.is_empty() {
                let i = entries.partition_point(|e| order::run_key(e.z) < mr.zkey.raw());
                i..i
            } else {
                at[mr.range.start]..at[mr.range.end - 1] + 1
            };
        };
        for mr in cache.message_ranges.values_mut() {
            place(mr, &part.old_at);
        }
        for (fh, mut mr) in part.message_ranges.drain() {
            place(&mut mr, &part.new_at);
            cache.message_ranges.insert(fh, mr);
        }
        resort_dirty_quad_batches(cache);
        Relink::Merged
    }

    fn verify_paint_cache(&self) {
        let mut check = Vec::new();
        self.extract_inner(&mut check, true);
        let model = self.model_ref();
        // Incremental `Omitted` tombstones (`QuadContent::Frame`) emit zero screen quads and are
        // skipped when comparing against a fresh full paint-only extract.
        let cached_live: Vec<&ExtractedQuad> = model
            .paint_cache
            .entries
            .iter()
            .filter(|q| !matches!(q.content, QuadContent::Frame))
            .collect();
        let check_refs: Vec<&ExtractedQuad> = check.iter().collect();
        if cached_live != check_refs {
            let diff = cached_live
                .iter()
                .zip(&check_refs)
                .position(|(a, b)| a != b)
                .unwrap_or(cached_live.len().min(check_refs.len()));
            panic!(
                "WOW_EXTRACT_VERIFY: incremental PaintCache diverged from full extract at live \
                 entry {diff} (cached live {}, full {}):\n  cached={:?}\n  full  ={:?}",
                cached_live.len(),
                check_refs.len(),
                cached_live.get(diff),
                check_refs.get(diff),
            );
        }
    }

    fn extract_inner(&self, out: &mut Vec<ExtractedQuad>, paint_only: bool) {
        self.extract_inner_with_meta(out, paint_only, None, None, None);
    }

    /// `part` limits the walk to these entries, all of the flat pass and in key order.
    fn extract_inner_with_meta(
        &self,
        out: &mut Vec<ExtractedQuad>,
        paint_only: bool,
        part: Option<&[order::DrawEntry]>,
        mut target_meta: Option<&mut FastHashMap<ZTarget, CachedTarget>>,
        mut message_ranges: Option<&mut FastHashMap<FrameHandle, CachedMessageRange>>,
    ) {
        // The files set since the last draw take their stamps: this draw forces them.
        self.model_mut().texels.flush();
        let model = self.model_ref();
        if let Some(meta) = target_meta.as_deref_mut() {
            meta.clear();
        }
        if let Some(mr) = message_ranges.as_deref_mut() {
            mr.clear();
        }
        let (whole, scopes) = if part.is_some() {
            (None, order::ScopeMap::default())
        } else if paint_only {
            let (list, scopes) = order::paint_traversal_with_scopes(&model.arena);
            (Some(list), scopes)
        } else {
            let (list, scopes) = order::traversal_with_scopes(&model.arena);
            (Some(list), scopes)
        };
        let list = part.or(whole.as_deref()).unwrap_or_default();
        if out.capacity() == 0 {
            out.reserve(list.len() / 2);
        }
        let mut sink = QuadSink::new(out);
        let default_data = super::RegionData::default();
        let no_simple_html = model.simple_html.is_empty();
        let has_movies = model.has_movies();
        EXTRACT_SCRATCH.with(|cell| {
            let mut fallback = None;
            let mut guard = cell.try_borrow_mut().ok();
            let sc = match guard.as_deref_mut() {
                Some(sc) => sc,
                None => fallback.get_or_insert_with(ExtractScratch::default),
            };
            sc.batch_quads.clear();
            // A scroll child's subtree clips to its ScrollFrames' rects, nested ones intersecting.
            let mut clips = DrawClips::new(&model, &scopes, &mut sc.clip_memo);
            for &order::DrawEntry {
                target,
                key: zkey,
                scope,
            } in list.iter()
            {
                if zkey.parts().strata == order::Strata::World.index()
                    && super::nameplate::awaits_batch(&model, target)
                {
                    continue;
                }
                // Under a ScrollFrame with no rect the callback draws nothing (`0x787253`).
                let Some(clip) = clips.clip(scope) else {
                    continue;
                };
                match target {
                    ZTarget::Frame(fh) => {
                        let frame = model.arena.frame(fh);
                        let has_message_lines = match frame.map(|f| &f.kind_state) {
                            Some(crate::widget::KindState::ScrollingMessage(smf)) => {
                                !smf.lines.is_empty()
                            }
                            Some(crate::widget::KindState::Message(mf)) => !mf.lines.is_empty(),
                            _ => false,
                        };
                        let content = match frame.map(|f| &f.kind_state) {
                            // The zoom cells are the minimap's statics, one pair for every Minimap.
                            Some(crate::widget::KindState::Minimap(_)) => QuadContent::Minimap {
                                zoom: model.minimap.zoom,
                                inside_zoom: model.minimap.inside_zoom,
                            },
                            // A `<Model>`/`<PlayerModel>` pane's content hole. Both kinds share
                            // `KindState::Model`, as the client's `CGCharacterModelBase` extends
                            // `CSimpleModel`.
                            Some(crate::widget::KindState::Model(m)) => QuadContent::ModelPane {
                                handle: fh,
                                name: frame.and_then(|f| f.name.clone()),
                                character: m.character.is_some(),
                                model: m.path.clone(),
                                depth_fill: m.depth_fill,
                                facing: m.facing,
                                model_scale: m.scale,
                                position: m.position,
                                own_alpha: frame.map_or(1.0, |f| crate::color::alpha_f32(f.alpha)),
                                icon: m.icon.clone(),
                                camera: m.camera.clone(),
                                light: m.light,
                                fog: m.scene_fog(),
                                ffx: m.ffx,
                            },
                            // A playing movie's picture, once it has shown one (`0x78d68b`).
                            _ if has_movies && model.movie_drawn(fh) => {
                                QuadContent::Movie { handle: fh }
                            }
                            _ => QuadContent::Frame,
                        };
                        let is_msg_frame = matches!(
                            frame.map(|f| &f.kind_state),
                            Some(
                                crate::widget::KindState::ScrollingMessage(_)
                                    | crate::widget::KindState::Message(_)
                            )
                        );
                        if paint_only && matches!(content, QuadContent::Frame) {
                            if is_msg_frame {
                                let start = sink.len();
                                if has_message_lines {
                                    if let Some(fr) = model.frame_rect(fh) {
                                        let alpha =
                                            frame.map_or(1.0, |f| crate::color::alpha_f32(f.alpha));
                                        let scale =
                                            frame.map(|f| f.effective_scale).unwrap_or(1.0);
                                        let paint = super::layout::FramePaint { alpha, scale };
                                        Self::emit_message_lines(
                                            &model,
                                            fh,
                                            fr,
                                            zkey.raw(),
                                            paint,
                                            clip,
                                            &mut sink,
                                        );
                                    }
                                }
                                let end = sink.len();
                                // Always record the anchor range (even empty `start..start`) so
                                // subsequent lines splice in place instead of triggering a full
                                // 4,000-entry rebuild.
                                if let Some(mr) = message_ranges.as_deref_mut() {
                                    mr.insert(
                                        fh,
                                        CachedMessageRange {
                                            range: start..end,
                                            zkey,
                                            clip,
                                        },
                                    );
                                }
                            }
                            continue;
                        }
                        let alpha = frame.map_or(1.0, |f| crate::color::alpha_f32(f.alpha));
                        let scale = frame.map(|f| f.effective_scale).unwrap_or(1.0);
                        let rect = model.frame_rect(fh);
                        // A `Model` frame's scene draws in its bucket's ARTWORK batch, last:
                        // `0x76fb00` drains quads, text, then render callbacks, and `0x76d160`
                        // registers the model's callback for layer 2 only (`0x76d17f cmp ebx,2`).
                        // A movie's picture likewise: `0x78d650` registers its callback for layer
                        // 2 alone. `paint_traversal_with_scopes` already shifted `zkey` in
                        // `paint_only` mode so the traversal is monotonically sorted.
                        let z = if paint_only {
                            zkey.raw()
                        } else {
                            match &content {
                                QuadContent::ModelPane { .. } | QuadContent::Movie { .. } => {
                                    zkey.callback(order::DrawLayer::Artwork).raw()
                                }
                                _ => zkey.raw(),
                            }
                        };
                        if !has_message_lines {
                            if let Some(meta) = target_meta.as_deref_mut() {
                                meta.insert(
                                    target,
                                    CachedTarget {
                                        idx: sink.len(),
                                        zkey,
                                        clip,
                                        batch_rank: None,
                                    },
                                );
                            }
                        }
                        sink.push_other(ExtractedQuad {
                            target,
                            z,
                            rect,
                            alpha,
                            content,
                            clip,
                            scale,
                        });
                        // A ScrollingMessageFrame adds one Text quad per visible ring line,
                        // stacked bottom-up with each line's fade alpha; the ring lives in its
                        // kind state, not in FontStrings.
                        if has_message_lines {
                            if let Some(fr) = rect {
                                let paint = super::layout::FramePaint { alpha, scale };
                                Self::emit_message_lines(
                                    &model,
                                    fh,
                                    fr,
                                    zkey.content(order::DrawLayer::Artwork).raw(),
                                    paint,
                                    clip,
                                    &mut sink,
                                );
                            }
                        }
                    }
                    ZTarget::Region(rh) => {
                        // Hidden (the VisibleRegion bit): no quad; tested before frame/kind/rect
                        // lookups so invisible regions skip arena frame reads.
                        let data_ref = model.region_data.get(&rh);
                        if data_ref.is_some_and(|d| d.hidden) {
                            continue;
                        }
                        let region = model.arena.region(rh);
                        // A title region never draws: `CreateTitleRegion 0x773910` builds a plain
                        // Region with no textures, a hit rectangle only.
                        if region.map(|r| r.kind) == Some(crate::widget::RegionKind::Title) {
                            continue;
                        }
                        let is_text = matches!(
                            region.map(|r| r.kind),
                            Some(crate::widget::RegionKind::FontString)
                        );
                        // In paint-only mode, an unset FontString draws nothing and never
                        // participates in `batch_quads`; skip before frame/layer/font lookups.
                        if is_text && paint_only && data_ref.is_none_or(|d| d.text.is_none()) {
                            continue;
                        }
                        // Deviation: the nameplate glow is shown but never drawn, because its
                        // additive rim reads as hard edge lines in our linear-blending pipeline;
                        // the lit plate brightens its bar instead. It stays a real shown ADD
                        // region, as `glow:IsShown()` is the mouseover signal 1.12 nameplate
                        // addons read.
                        if !is_text && data_ref.is_some_and(super::nameplate::is_unpainted_glow) {
                            continue;
                        }
                        let owner = region.map(|r| r.owner);
                        let owner_frame = owner.and_then(|o| model.arena.frame(o));
                        // A layer switched off by `Frame:DisableDrawLayer` hides its regions;
                        // skipped here so each region keeps its own shown state for when the layer
                        // returns.
                        if let (Some(r), Some(f)) = (region, owner_frame) {
                            if f.disabled_layers & (1 << r.draw_layer.index()) != 0 {
                                continue;
                            }
                        }
                        let data = data_ref.unwrap_or(&default_data);
                        // A FontString with no font builds no string (`0x7724f8`) and emits nothing
                        // (`0x772e5b`), whatever its text.
                        if is_text
                            && data.font_path.is_none()
                            && !super::font_block::has_font(&model, rh)
                        {
                            continue;
                        }
                        let mut rect: Option<Rect> = None;
                        let mut custom_rect = false;
                        let mut color_art: Option<QuadContent> = None;
                        let mut label_offset = [0.0f32; 2];
                        let mut edit_box_flags = (false, false);
                        if let Some(f) = owner_frame {
                            match &f.kind_state {
                                // A StatusBar's bar texture fills the bar (`0x7831bf` pins it to
                                // every point); its coordinates cut it to the fill (`0x7833c0`,
                                // `modified_rect` below).
                                crate::widget::KindState::StatusBar(sb) => {
                                    if sb.bar == Some(rh) {
                                        rect = owner.and_then(|o| model.frame_rect(o));
                                        custom_rect = true;
                                    }
                                }
                                // A Slider's thumb likewise: at the value fraction along the track.
                                crate::widget::KindState::Slider(sl) => {
                                    if sl.thumb == Some(rh) {
                                        // The thumb's own `CSimpleTexture::GetWidth`/`GetHeight`
                                        // at the slider's scale, as the drag reads them
                                        // (`slider::thumb_extent`), not its authored `<Size>`.
                                        let tsize = super::region::screen_span(&model, rh);
                                        rect = owner.and_then(|o| model.frame_rect(o)).map(|r| {
                                            slider::thumb_rect(r, tsize, sl.vertical, sl.fraction())
                                        });
                                        custom_rect = true;
                                    }
                                }
                                // The colour picker: the wheel and strip resolve like any region
                                // and the app paints them; the markers' rects derive from the HSV,
                                // inverting the pick.
                                crate::widget::KindState::ColorSelect(cs) => {
                                    if cs.wheel_thumb == Some(rh) {
                                        let scale = f.effective_scale;
                                        let tsize = data_ref
                                            .and_then(|d| d.size_script(model.layout_units()))
                                            .map(|(w, h)| (w * scale, h * scale));
                                        rect = cs
                                            .wheel
                                            .and_then(|w| model.region_rect(w))
                                            .map(|w| colorselect::wheel_thumb_rect(w, tsize, cs.hsv));
                                        custom_rect = true;
                                    } else if cs.value_thumb == Some(rh) {
                                        // The strip anchors it and the wheel scales it: the
                                        // client's unguarded `[this+0x318]` read.
                                        let scale = f.effective_scale;
                                        let tsize = data_ref
                                            .and_then(|d| d.size_script(model.layout_units()))
                                            .map(|(w, h)| (w * scale, h * scale));
                                        let wheel = cs.wheel.and_then(|w| model.region_rect(w));
                                        rect = cs
                                            .value_strip
                                            .and_then(|v| model.region_rect(v))
                                            .map(|v| {
                                                colorselect::value_thumb_rect(
                                                    v, wheel, tsize, cs.hsv,
                                                )
                                            });
                                        custom_rect = true;
                                    } else if cs.wheel == Some(rh) {
                                        color_art = Some(QuadContent::ColorWheel);
                                    } else if cs.value_strip == Some(rh) {
                                        color_art = Some(QuadContent::ColorValue {
                                            hue: cs.hsv[0],
                                            sat: cs.hsv[1],
                                        });
                                    }
                                }
                                // A Button's state textures draw by their shown bit like any
                                // region. Its label paints from its own fields, which the state's
                                // embedded font pushed (`script::button`), so the draw and the
                                // measure read one font; only the pushed text offset is the
                                // button's.
                                crate::widget::KindState::Button(bs) => {
                                    let hovered = owner.is_some() && model.mouseover == owner;
                                    // The press is not read here: the state texture latches on the
                                    // transition (`ButtonState::set_state`). Only the Highlight,
                                    // unlatched, reads hover.
                                    if !bs.highlight_draws(rh, hovered) {
                                        continue;
                                    }
                                    if bs.text == Some(rh) {
                                        label_offset = bs.label_offset(model.layout_units());
                                    }
                                }
                                crate::widget::KindState::EditBox(eb)
                                    if is_text && eb.text_region == Some(rh) =>
                                {
                                    edit_box_flags = (!eb.multi_line, eb.multi_line);
                                }
                                _ => {}
                            }
                        }
                        // In paint-only mode, an empty Texture region (no file, no fill, no
                        // portrait, no ColorSelect art, and no texel stamp) draws nothing and
                        // cannot affect layer-batch sorting.
                        if paint_only
                            && !is_text
                            && color_art.is_none()
                            && data.tex.path().is_none()
                            && data.tex.fill().is_none()
                            && data.portrait_unit.is_none()
                            && data.tex.id().is_none()
                        {
                            continue;
                        }
                        let region_tex = data.tex.id();
                        // A region draws at its resolved rect: drawable regions carry anchors
                        // (authored, or `region::implicit_creation_anchor`), so a region that
                        // never resolved draws nowhere, as in the reference. After a failed
                        // resolve (`0x768d55`) a FontString stops (`0x7730b7` needs the valid bit)
                        // and a Texture keeps the quad its last good resolve wrote (`0x7706e0`).
                        // The bar fill and thumbs keep their fraction geometry.
                        if !custom_rect {
                            rect = model.region_rect(rh).or_else(|| {
                                (!is_text).then(|| model.region_kept_rect(rh)).flatten()
                            });
                        }
                        // Unresolved FontStrings draw nothing and never participate in
                        // `batch_quads`; skip before touching strings.
                        if paint_only && is_text && rect.is_none() {
                            continue;
                        }
                        // One hop (region combine `0x772180`): the region's alpha times its
                        // owner's byte, which `SetAlpha 0x76a690` already carries down the tree.
                        let alpha = owner_frame.map_or(1.0, |f| crate::color::alpha_f32(f.alpha))
                            * data.alpha.map_or(1.0, crate::color::alpha_f32);
                        if !is_text && data.tex_coord_modifies_rect {
                            rect = rect.map(|r| modified_rect(r, data.tex_coords));
                        }
                        // A pushed label's text moves by its offset, `x · scale + left`,
                        // `y · scale + bottom` (`0x772100`); its rect, anchors and edges stay.
                        if label_offset != [0.0, 0.0] {
                            let k = model.layout_unit()
                                * owner_frame.map_or(1.0, |f| f.effective_scale);
                            let (dx, dy) = (label_offset[0] * k, label_offset[1] * k);
                            rect = rect.map(|r| {
                                crate::layout::Rect::new(
                                    r.bottom + dy,
                                    r.left + dx,
                                    r.top + dy,
                                    r.right + dx,
                                )
                            });
                        }
                        // A region draws at its owner's scale: only frames carry one (`0x76ac90`).
                        let scale = owner_frame.map(|f| f.effective_scale).unwrap_or(1.0);
                        let z = zkey.raw();
                        // Generated art fills only an empty slot (`ColorPickerFrame.xml` sets
                        // none).
                        if let Some(art) = color_art
                            .filter(|_| data.tex.path().is_none() && data.tex.fill().is_none())
                        {
                            let batch_rank = order::quad_batch(z).map(|batch| {
                                sc.batch_quads.push(layer_batch::BatchQuad {
                                    index: sink.len(),
                                    batch,
                                    rank: 0,
                                });
                                0u64
                            });
                            if let Some(meta) = target_meta.as_deref_mut() {
                                meta.insert(
                                    target,
                                    CachedTarget {
                                        idx: sink.len(),
                                        zkey,
                                        clip,
                                        batch_rank,
                                    },
                                );
                            }
                            sink.push_other(ExtractedQuad {
                                target,
                                z,
                                rect,
                                alpha,
                                content: art,
                                clip,
                                scale,
                            });
                        } else if is_text {
                            let spacing = data.line_gap();
                            let text_height = data.text_height(model.layout_units());
                            let font_height = data.font_height_script(model.layout_units());
                            let text_color = data.vertex_color_or_white();
                            let (edit_line, edit_multi_wrap) = edit_box_flags;
                            if let Some(meta) = target_meta.as_deref_mut() {
                                meta.insert(
                                    target,
                                    CachedTarget {
                                        idx: sink.len(),
                                        zkey,
                                        clip,
                                        batch_rank: None,
                                    },
                                );
                            }
                            sink.push_text(
                                target,
                                z,
                                rect,
                                alpha,
                                clip,
                                scale,
                                data.text.as_deref(),
                                // The slot's colour as `0x77f8c0` answers it: an empty one, or one
                                // set to white that stored nothing (`0x77f766`), draws white.
                                Some(text_color.to_f32()),
                                // The gx translator's answer, not the getter's: a cleared axis
                                // draws CENTER/MIDDLE (`0x44d420`), where `GetJustifyH` says
                                // "UNKNOWN".
                                data.justify.paint_h(),
                                data.justify.paint_v(),
                                data.font_path.as_deref(),
                                font_height,
                                text_height,
                                data.font_shadow.map(|s| s.drawn(model.layout_units())),
                                data.outline,
                                data.monochrome,
                                spacing,
                                data.alpha_gradient,
                                // The owner's property: an addon's strings on a plate slide with
                                // it.
                                owner.is_some_and(|o| super::nameplate::is_world_seated(&model, o)),
                                edit_line,
                                data.non_space_wrap || edit_multi_wrap,
                                data.max_lines,
                                // A block of the SimpleHTML's last `SetText` (`0x78b011`).
                                if no_simple_html {
                                    None
                                } else {
                                    owner.filter(|o| {
                                        model
                                            .simple_html
                                            .get(o)
                                            .is_some_and(|st| st.blocks.contains(&rh))
                                    })
                                },
                            );
                        } else {
                            // The draw gate is the texture slot, never the colour (`0x7706e0`:
                            // empty `+0xcc` emits nothing): a vertex colour or a gradient alone is
                            // a tint.
                            let fill = data.tex.fill();
                            let has_path = data.tex.path().is_some();
                            let has_texture = has_path || fill.is_some();
                            let wrap = data.tex.wrap();
                            let batch_rank = if let (Some(rank), Some(batch)) = (
                                region_tex.map(|id| model.texels.stamp(id)),
                                order::quad_batch(z),
                            ) {
                                sc.batch_quads.push(layer_batch::BatchQuad {
                                    index: sink.len(),
                                    batch,
                                    rank,
                                });
                                Some(rank)
                            } else {
                                None
                            };
                            if let Some(meta) = target_meta.as_deref_mut() {
                                meta.insert(
                                    target,
                                    CachedTarget {
                                        idx: sink.len(),
                                        zkey,
                                        clip,
                                        batch_rank,
                                    },
                                );
                            }
                            sink.push_texture(
                                target,
                                z,
                                rect,
                                alpha,
                                clip,
                                scale,
                                data.tex.path().as_deref(),
                                has_texture
                                    .then(|| {
                                        let mut tint =
                                            data.vertex_color.map(crate::color::Rgba8::to_f32);
                                        if let (Some(t), Some(k)) = (
                                            tint.as_mut(),
                                            super::nameplate::lit_fill_boost(&model, rh),
                                        ) {
                                            t[..3].iter_mut().for_each(|c| *c *= k);
                                        }
                                        texture_color(fill.map(crate::color::Rgba8::to_f32), tint)
                                    })
                                    .flatten(),
                                // The quad record carries the four colours with stride 4
                                // (`0x77304d`), one per vertex, each times the texel.
                                data.gradient
                                    .filter(|_| has_texture)
                                    .map(|g| g.vertex_colors()),
                                drawn_blend(
                                    data.blend,
                                    owner_frame.map_or(1.0, |f| crate::color::alpha_f32(f.alpha)),
                                    data.alpha.map_or(1.0, crate::color::alpha_f32),
                                    data.vertex_color.map(crate::color::Rgba8::to_f32),
                                    data.gradient.map(|g| g.vertex_colors()),
                                ),
                                data.tex_coords,
                                wrap,
                                data.circular,
                                data.portrait_unit.as_deref(),
                                data.rotation,
                                // Real art only: a solid here is a tint on a white texel, where
                                // the reference's is a texel block it would grey. No stock caller
                                // desaturates a solid.
                                data.desaturated && has_path,
                            );
                        }
                    }
                }
            }
            let out = sink.finish();
            // Each layer batch's End sorts its quads by texture (`0x7731a0`).
            layer_batch::sort_batches(out, &sc.batch_quads, &mut sc.sort);
            // Update post-sort indices in `target_meta` for any entry that participated in a batch.
            if let Some(meta) = target_meta.as_deref_mut() {
                for bq in &sc.batch_quads {
                    if let Some(entry_meta) = meta.get_mut(&out[bq.index].target) {
                        entry_meta.idx = bq.index;
                    }
                }
            }
        });
    }
}

/// The blend a texture's record draws with (`0x76fb00`): a record with a colour array and a mode
/// below `BLEND` draws as `BLEND` (`0x76fb85`-`0x76fba2`). The array is there exactly when it holds
/// an entry (`0x773035`), and the frame-alpha fold (`0x77fac0`) leaves one exactly when the frame's
/// alpha byte is below `0xfe` (`0x77fb6a` builds a white one) or an entry is not opaque white
/// (`0x77faf5`-`0x77fb23`). The entries are the vertex colour, whose alpha byte the region's
/// `SetAlpha` writes (`0x79b580`), or a gradient's four; a solid fill is the texel (`0x770360`).
fn drawn_blend(
    mode: crate::script::BlendMode,
    frame_alpha: f32,
    region_alpha: f32,
    vertex: Option<[f32; 4]>,
    gradient: Option<[[f32; 4]; 4]>,
) -> crate::script::BlendMode {
    use crate::script::BlendMode;
    if !matches!(mode, BlendMode::Disable | BlendMode::AlphaKey) {
        return mode;
    }
    // A channel's byte as the colour setters pack it (`×255 + 0.5`, truncated, `0x40a2b0`).
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let opaque_white =
        |c: [f32; 4]| c[..3].iter().all(|&v| byte(v) == 0xff) && byte(c[3] * region_alpha) >= 0xfe;
    let all_white = match (gradient, vertex) {
        (Some(g), _) => g.into_iter().all(opaque_white),
        (None, Some(c)) => opaque_white(c),
        (None, None) => opaque_white([1.0; 4]),
    };
    if byte(frame_alpha) < 0xfe || !all_white {
        BlendMode::Blend
    } else {
        mode
    }
}

/// The colour a Texture region draws with: texel × vertex colour per channel, alpha included (the
/// stage-0 combine preset at submit, `.data 0x85c250` index 1: `MODULATE(TEXTURE, DIFFUSE)`). A
/// desaturated region's pixel shader (`+0x128`) reads only the vertex alpha. `fill`, the region's
/// solid colour, is a real 8×8 texel block in the client, so where set the product is the drawn
/// colour; otherwise this is the tint the renderer modulates the art by, `None` for untinted.
fn texture_color(fill: Option<[f32; 4]>, vertex: Option<[f32; 4]>) -> Option<[f32; 4]> {
    match (fill, vertex) {
        (Some(f), Some(v)) => Some([f[0] * v[0], f[1] * v[1], f[2] * v[2], f[3] * v[3]]),
        (Some(c), None) | (None, Some(c)) => Some(c),
        (None, None) => None,
    }
}

/// A texture's rect under `SetTexCoordModifiesRect` (`+0x124`), as `0x770570` derives it at every
/// layout (`0x7706ad`) and coordinate change (`0x770498`): from the bottom-left, the width times
/// `|URx − ULx|` and the height times `|LLy − ULy|`. A StatusBar's bar texture carries the flag
/// (`0x783220`), so its fill coordinates also cut its rect.
fn modified_rect(r: Rect, tex_coords: Option<TexCoords>) -> Rect {
    let (across, down) = match tex_coords {
        None => (1.0, 1.0),
        Some(TexCoords::Rect([l, rt, t, b])) => ((rt - l).abs(), (b - t).abs()),
        // Stored `[TL, TR, BR, BL]`: UL is TL, UR is TR, LL is BL.
        Some(TexCoords::Corners(c)) => ((c[1][0] - c[0][0]).abs(), (c[3][1] - c[0][1]).abs()),
    };
    Rect::new(
        r.bottom,
        r.left,
        r.bottom + r.height() * down,
        r.left + r.width() * across,
    )
}

/// Re-sort each batch of `dirty_batches_scratch` in `cache.entries` as a full extract would: its
/// live entries go back to their own keys' order, the batch's End sorts them
/// (`layer_batch::sort_batches`), and tombstones park behind them.
fn resort_dirty_quad_batches(cache: &mut PaintCache) {
    let mut batches = std::mem::take(&mut cache.dirty_batches_scratch);
    batches.sort_unstable();
    batches.dedup();

    // (tombstone, own key, offset in the run, batch rank)
    let mut order: Vec<(bool, u128, usize, u64)> = Vec::new();
    let mut batch_quads: Vec<layer_batch::BatchQuad> = Vec::new();
    let mut sort_scratch = layer_batch::Scratch::default();
    let mut placed: Vec<bool> = Vec::new();

    for &run in &batches {
        let lo = cache
            .entries
            .partition_point(|e| order::run_key(e.z) < run);
        let len = cache.entries[lo..]
            .iter()
            .take_while(|e| order::run_key(e.z) == run)
            .count();
        order.clear();
        for (at, q) in cache.entries[lo..lo + len].iter().enumerate() {
            let meta = cache.target_meta.get(&q.target);
            order.push((
                matches!(q.content, QuadContent::Frame),
                meta.map_or(q.z, |m| m.zkey.raw()),
                at,
                meta.and_then(|m| m.batch_rank).unwrap_or(0),
            ));
        }
        order.sort_unstable();
        let entries = &mut cache.entries[lo..lo + len];
        // `new[k] = old[order[k].2]`, cycle by cycle.
        placed.clear();
        placed.resize(len, false);
        for start in 0..len {
            let mut k = start;
            while !placed[k] {
                placed[k] = true;
                let next = order[k].2;
                if next == start {
                    break;
                }
                entries.swap(k, next);
                k = next;
            }
        }
        batch_quads.clear();
        for (k, &(dead, z, _, rank)) in order.iter().enumerate() {
            entries[k].z = z;
            if let (false, Some(batch)) = (dead, order::quad_batch(z)) {
                batch_quads.push(layer_batch::BatchQuad {
                    index: k,
                    batch,
                    rank,
                });
            }
        }
        layer_batch::sort_batches(entries, &batch_quads, &mut sort_scratch);
        if cache.moves.any {
            // Paired by key again: an entry that came or went shifts the places of the rest.
            cache.moves.origins[lo..lo + len].fill(Origin::NEW);
        }
        for (k, q) in entries.iter().enumerate() {
            if let Some(m) = cache.target_meta.get_mut(&q.target) {
                m.idx = lo + k;
            }
            cache.dirty_indices.push(lo + k);
        }
    }
    batches.clear();
    cache.dirty_batches_scratch = batches;
}

#[cfg(test)]
mod paint_cache_wave26_tests {
    use super::*;

    #[test]
    fn hide_in_multi_entry_quad_batch_matches_full_extract() {
        let mut ui = UiScript::new().unwrap();
        ui.run(
            r#"
            local f = CreateFrame("Frame", "W26BatchFrame")
            f:SetWidth(100); f:SetHeight(100); f:SetPoint("CENTER", 0, 0)
            local t1 = f:CreateTexture("W26T1", "ARTWORK")
            t1:SetAllPoints(); t1:SetTexture("Interface\\Icons\\INV_Misc_QuestionMark")
            local t2 = f:CreateTexture("W26T2", "ARTWORK")
            t2:SetAllPoints(); t2:SetTexture("Interface\\Icons\\Ability_BackStab")
            local t3 = f:CreateTexture("W26T3", "ARTWORK")
            t3:SetAllPoints(); t3:SetTexture("Interface\\Icons\\INV_Misc_QuestionMark")
            "#,
        )
        .unwrap();
        ui.resolve();
        // Prime PaintCache.
        ui.with_paint_cache(|_, _| {});
        let initial_order = ui.model_ref().arena.paint_order_mutations();

        // Hide the entire frame (hide_step must NOT bump paint_order_mutations for non-ScrollFrame).
        ui.run("W26BatchFrame:Hide()").unwrap();
        assert_eq!(
            ui.model_ref().arena.paint_order_mutations(),
            initial_order,
            "non-ScrollFrame hide_step must not bump paint_order_mutations"
        );
        let incremental = ui.update_paint_cache();
        assert!(
            incremental,
            "hiding a non-ScrollFrame must update PaintCache incrementally"
        );
        ui.verify_paint_cache();

        // Also test hiding a non-tail texture inside a 3-texture batch, swapping texture rank,
        // and hiding/showing the tail texture (tail restamp keeps paint_order unchanged).
        ui.run("W26BatchFrame:Show()").unwrap();
        ui.resolve();
        ui.with_paint_cache(|_, _| {});
        ui.run("W26T2:Hide()").unwrap();
        assert!(ui.update_paint_cache());
        ui.verify_paint_cache();
        ui.run(r#"W26T1:SetTexture("Interface\\Icons\\Spell_Fire_Fireball02")"#)
            .unwrap();
        assert!(ui.update_paint_cache());
        ui.verify_paint_cache();
        ui.run("W26T3:Hide()").unwrap();
        assert!(ui.update_paint_cache());
        ui.verify_paint_cache();
        ui.run("W26T3:Show()").unwrap();
        assert!(ui.update_paint_cache());
        ui.verify_paint_cache();
    }

    /// One batch of three textures on `RlA`, and its neighbours `RlB`, `RlC` at the same level.
    fn relink_ui() -> UiScript {
        let mut ui = UiScript::new().unwrap();
        ui.run(
            r#"
            local function box(name, n)
                local f = CreateFrame("Frame", name)
                f:SetWidth(50); f:SetHeight(50); f:SetPoint("CENTER", 0, 0)
                for i = 1, n do
                    local t = f:CreateTexture(name .. "T" .. i, "ARTWORK")
                    t:SetAllPoints()
                    t:SetTexture("Interface\\Icons\\Icon" .. math.mod(i, 2))
                end
                local s = f:CreateFontString(name .. "S", "OVERLAY")
                s:SetFont("Fonts\\FRIZQT__.TTF", 12); s:SetPoint("CENTER", 0, 0); s:SetText(name)
            end
            box("RlA", 3); box("RlB", 3); box("RlC", 1)
            "#,
        )
        .unwrap();
        ui.resolve();
        ui.with_paint_cache(|_, _| {});
        ui
    }

    /// Runs `lua` and checks the list was patched, not listed whole, and matches a full extract.
    fn patched(ui: &mut UiScript, lua: &str) {
        let order = ui.model_ref().arena.paint_order_mutations();
        ui.run(lua).unwrap();
        ui.resolve();
        assert_eq!(ui.model_ref().arena.paint_order_mutations(), order, "{lua}");
        let mut cache = std::mem::take(&mut ui.model_mut().paint_cache);
        cache.whole_lists = 0;
        ui.model_mut().paint_cache = cache;
        ui.update_paint_cache();
        assert_eq!(ui.model_ref().paint_cache.whole_lists, 0, "{lua}");
        ui.verify_paint_cache();
        // Every index the list keeps names its own entry.
        let model = ui.model_ref();
        for (target, meta) in &model.paint_cache.target_meta {
            assert_eq!(model.paint_cache.entries[meta.idx].target, *target, "{lua}");
        }
    }

    #[test]
    fn a_relinked_frame_moves_alone() {
        let mut ui = relink_ui();
        for lua in [
            "RlA:Hide()",
            "RlB:SetAlpha(0.5)",
            "RlA:Show()",
            "RlA:SetFrameLevel(7)",
            "RlB:SetFrameStrata(\"HIGH\")",
            "RlB:SetFrameStrata(\"MEDIUM\") RlA:SetFrameLevel(RlB:GetFrameLevel())",
            "RlBT1:Hide()",
            "RlBT1:Show()",
            "RlAT2:SetDrawLayer(\"BACKGROUND\")",
            "RlAT2:SetDrawLayer(\"ARTWORK\")",
            "RlAT1:SetParent(RlC)",
            "RlAT1:SetParent(nil)",
            "RlAT1:SetParent(RlB)",
            "local t = RlC:CreateTexture(\"RlNew\") t:SetAllPoints() t:SetTexture(1, 0, 0)",
            "RlC:SetParent(RlA)",
            "RlA:Hide()",
            "RlC:SetFrameLevel(12)",
            "RlA:Show()",
            "RlBS:SetText(nil)",
            "RlBS:SetText(\"back\") RlA:SetFrameLevel(3)",
        ] {
            patched(&mut ui, lua);
        }
    }

    /// `change` tells how the list came from `was`: what it names unwritten is equal, and the
    /// places ascend.
    fn assert_change(was: &[ExtractedQuad], now: &[ExtractedQuad], change: PaintChange<'_>) {
        match change {
            PaintChange::InPlace(dirty) => {
                assert_eq!(was.len(), now.len());
                for (i, (a, b)) in was.iter().zip(now).enumerate() {
                    assert!(a == b || dirty.contains(&i), "entry {i} changed unnamed");
                }
            }
            PaintChange::Moved(origins) => {
                assert_eq!(origins.len(), now.len());
                let mut next = 0;
                for (i, (o, q)) in origins.iter().zip(now).enumerate() {
                    let Some(place) = o.place() else { continue };
                    assert!(place >= next, "entry {i} stood at {place}, before {next}");
                    next = place + 1;
                    assert!(
                        o.is_written() || was[place] == *q,
                        "entry {i} from {place} changed unnamed"
                    );
                }
            }
            PaintChange::Whole => {}
        }
    }

    /// Random writes over a small tree with a scroll subtree, message frames and a minimap, each
    /// step's list compared with a full extract.
    #[test]
    fn random_writes_match_a_full_extract() {
        let mut moves = 0;
        for seed in 1..=12u64 {
            let mut ui = UiScript::new().unwrap();
            ui.run(
                r#"
                F, R = {}, {}
                local kinds = { "Frame", "Button", "StatusBar", "MessageFrame",
                                "ScrollingMessageFrame", "Minimap", "ScrollFrame", "Frame" }
                for i = 1, 24 do
                    local kind = kinds[math.mod(i, 8) + 1]
                    local f = CreateFrame(kind, "Rnd" .. i, F[math.floor(i / 3)])
                    f:SetWidth(20 + i); f:SetHeight(20 + i); f:SetPoint("CENTER", i, i)
                    if f.AddMessage then f:SetFont("Fonts\\FRIZQT__.TTF", 12) end
                    F[i] = f
                    for j = 1, 3 do
                        local t = f:CreateTexture()
                        t:SetAllPoints()
                        t:SetTexture("Interface\\Icons\\Icon" .. math.mod(i + j, 4))
                        table.insert(R, t)
                    end
                    local s = f:CreateFontString()
                    s:SetFont("Fonts\\FRIZQT__.TTF", 12); s:SetPoint("CENTER", 0, 0); s:SetText("x")
                    table.insert(R, s)
                end
                F[14]:SetParent(nil); F[7 * 2]:SetPoint("CENTER", 0, 0)
                LAYERS = { "BACKGROUND", "BORDER", "ARTWORK", "OVERLAY", "HIGHLIGHT" }
                STRATA = { "BACKGROUND", "LOW", "MEDIUM", "HIGH", "TOOLTIP" }
                for i = 1, 24 do
                    if F[i].SetScrollChild and F[i + 1] then pcall(F[i].SetScrollChild, F[i], F[i + 1]) end
                end
                function step(op, a, b)
                    local f, r = F[math.mod(a, table.getn(F)) + 1], R[math.mod(a, table.getn(R)) + 1]
                    local g = F[math.mod(b, table.getn(F)) + 1]
                    if op == 0 then f:Show()
                    elseif op == 1 then f:Hide()
                    elseif op == 2 then f:SetFrameLevel(math.mod(b, 4))
                    elseif op == 3 then f:SetFrameStrata(STRATA[math.mod(b, 5) + 1])
                    elseif op == 4 then r:Show()
                    elseif op == 5 then r:Hide()
                    elseif op == 6 then r:SetDrawLayer(LAYERS[math.mod(b, 5) + 1])
                    elseif op == 7 then r:SetParent(g)
                    elseif op == 8 then
                        if r.SetTexture then r:SetTexture("Interface\\Icons\\Icon" .. math.mod(b, 6))
                        else r:SetText(math.mod(b, 3) > 0 and "y" .. b or nil) end
                    elseif op == 9 then if f.AddMessage then f:AddMessage("m" .. b) else f:SetAlpha(b / 1000) end
                    elseif op == 10 then if f.Clear then f:Clear() end
                    elseif op == 11 then pcall(f.SetParent, f, g)
                    elseif op == 12 then f:SetScale(1 + math.mod(b, 3) / 2)
                    elseif op == 13 then
                        local t = f:CreateTexture(); t:SetAllPoints(); t:SetTexture(1, 0, 0)
                        table.insert(R, t)
                    elseif op == 14 then r:SetParent(nil)
                    elseif op == 15 then f:Raise()
                    end
                end
                "#,
            )
            .unwrap();
            ui.resolve();
            let mut was = ui.with_paint_cache(|now, _| now.to_vec());
            let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut next = |n: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 20) % n
            };
            for at in 0..400 {
                for _ in 0..=next(3) {
                    let (op, a, b) = (next(16), next(997), next(997));
                    ui.run(&format!("step({op}, {a}, {b})")).unwrap();
                }
                ui.resolve();
                was = ui.with_paint_cache(|now, change| {
                    assert_change(&was, now, change);
                    moves += usize::from(matches!(change, PaintChange::Moved(_)));
                    now.to_vec()
                });
                let model = ui.model_ref();
                for (target, meta) in &model.paint_cache.target_meta {
                    assert_eq!(
                        model.paint_cache.entries[meta.idx].target, *target,
                        "seed {seed} step {at}"
                    );
                }
                drop(model);
                ui.verify_paint_cache();
            }
            let model = ui.model_ref();
            let whole = model.paint_cache.whole_lists;
            assert!(
                whole < 380,
                "seed {seed}: {whole} of 400 steps listed whole"
            );
        }
        assert!(moves > 200, "{moves} steps moved entries");
    }

    #[test]
    fn scrolling_message_frame_grow_and_shrink_incremental() {
        let mut ui = UiScript::new().unwrap();
        ui.run(
            r#"
            local smf = CreateFrame("ScrollingMessageFrame", "W26Smf")
            smf:SetWidth(200); smf:SetHeight(100); smf:SetPoint("CENTER", 0, 0)
            smf:SetFont("Fonts\\FRIZQT__.TTF", 12)
            local after = CreateFrame("Frame", "W26After")
            after:SetWidth(50); after:SetHeight(50); after:SetPoint("TOPLEFT", 0, 0)
            local tex = after:CreateTexture("W26AfterTex", "ARTWORK")
            tex:SetAllPoints(); tex:SetTexture(1, 0, 0, 1)
            "#,
        )
        .unwrap();
        ui.resolve();
        // Prime cache while SMF is empty (0 lines).
        ui.with_paint_cache(|_, _| {});
        assert!(!ui.model_ref().paint_cache.message_ranges.is_empty());

        // Grow from 0 -> 2 lines (splice path, shifts `W26AfterTex` in `target_meta`).
        ui.run(r#"W26Smf:AddMessage("hello"); W26Smf:AddMessage("world")"#)
            .unwrap();
        ui.resolve();
        let in_place = ui.update_paint_cache();
        assert!(!in_place, "growing message range must signal layout shift");
        ui.verify_paint_cache();

        // Now dirty `W26AfterTex` to verify its shifted `target_meta.idx` is exact.
        ui.run("W26AfterTex:SetTexture(0, 1, 0, 1)").unwrap();
        assert!(ui.update_paint_cache());
        ui.verify_paint_cache();

        // Clear (shrink 2 -> 0) stays in-place with tombstones.
        ui.run("W26Smf:Clear()").unwrap();
        assert!(ui.update_paint_cache());
        ui.verify_paint_cache();

        // Grow back 0 -> 1 inside existing tombstone range stays in-place!
        let mr_before = ui
            .model_ref()
            .paint_cache
            .message_ranges
            .values()
            .next()
            .map(|m| m.range.clone());
        ui.run(r#"W26Smf:AddMessage("again")"#).unwrap();
        ui.resolve();
        assert!(
            ui.update_paint_cache(),
            "mr_before={mr_before:?}, mr_after={:?}, entries={}",
            ui.model_ref()
                .paint_cache
                .message_ranges
                .values()
                .next()
                .map(|m| m.range.clone()),
            ui.model_ref().paint_cache.entries.len(),
        );
        ui.verify_paint_cache();
    }

    #[test]
    fn fast_move_anchored_frame_matches_scratch_solve_and_keeps_epoch_clean() {
        let mut ui = UiScript::new().unwrap();
        ui.run(
            r#"
            local world = CreateFrame("WorldFrame", "W26World")
            world:SetAllPoints()
            local plate = CreateFrame("Frame", "W26Plate", world)
            plate:SetWidth(120); plate:SetHeight(30); plate:EnableMouse(true)
            plate:SetPoint("TOP", world, "BOTTOMLEFT", 400, 400)
            local bar = CreateFrame("StatusBar", "W26PlateBar", plate)
            bar:SetWidth(100); bar:SetHeight(10)
            bar:SetPoint("BOTTOM", plate, "BOTTOM", 0, 2)
            local tex = plate:CreateTexture("W26PlateTex", "ARTWORK")
            tex:SetAllPoints(plate); tex:SetTexture(1, 0, 0, 1)
            "#,
        )
        .unwrap();
        ui.resolve();
        // First move sets `mouseover = Some(W26World)`; second steady move populates `hover_cache`.
        ui.mouse_move(10.0, 10.0);
        ui.mouse_move(10.0, 10.0);
        let plate_h = ui.model_ref().arena.lookup("W26Plate").unwrap();
        let world_h = ui.model_ref().arena.lookup("W26World").unwrap();
        let world_id = ui.model_mut().frame_id(world_h);
        let gen0 = ui.model_ref().mouse_rect_gen;
        let solves0 = ui.model_ref().layout_solves;

        {
            let mut model = ui.model_mut();
            let input = model.layout_inputs.entry(plate_h).or_default();
            input.anchors = crate::layout::Anchors::from([crate::layout::Anchor::new(
                crate::layout::Point::Top,
                world_id,
                crate::layout::Point::BottomLeft,
                425.5,
                412.25,
            )]);
            assert!(
                super::super::layout::try_fast_move_anchored_frame(&mut model, plate_h),
                "converged plate move must take the fast path"
            );
            assert_eq!(model.layout_epoch_resolved, Some(model.layout_epoch));
            assert_eq!(model.mouse_rect_gen, gen0, "distant plate move keeps hover cache");
            assert_eq!(model.layout_solves, solves0);
            assert!(
                super::super::UiScript::scratch_divergence(&mut model).is_none(),
                "fast move must match a fresh scratch layout derivation bit-for-bit"
            );
        }
    }

    #[test]
    fn cursor_localized_mouse_rect_gen_skips_distant_moves() {
        let mut ui = UiScript::new().unwrap();
        ui.run(
            r#"
            local a = CreateFrame("Frame", "W26MouseFar")
            a:SetWidth(40); a:SetHeight(20); a:EnableMouse(true)
            a:SetPoint("BOTTOMLEFT", nil, "BOTTOMLEFT", 500, 500)
            "#,
        )
        .unwrap();
        ui.resolve();
        // Park hover_cache at (10, 10), far away from W26MouseFar at (500, 500).
        ui.mouse_move(10.0, 10.0);
        let gen0 = ui.model_ref().mouse_rect_gen;

        // Move W26MouseFar from (500, 500) to (520, 510): neither touches (10, 10).
        ui.run(r#"W26MouseFar:SetPoint("BOTTOMLEFT", nil, "BOTTOMLEFT", 520, 510)"#)
            .unwrap();
        ui.resolve();
        assert_eq!(
            ui.model_ref().mouse_rect_gen,
            gen0,
            "distant frame move must not bump mouse_rect_gen"
        );

        // Move W26MouseFar onto (10, 10): MUST bump mouse_rect_gen.
        ui.run(r#"W26MouseFar:SetPoint("BOTTOMLEFT", nil, "BOTTOMLEFT", 0, 0)"#)
            .unwrap();
        ui.resolve();
        assert_ne!(
            ui.model_ref().mouse_rect_gen,
            gen0,
            "moving a mouse-enabled frame under the cursor must bump mouse_rect_gen"
        );
    }
}
