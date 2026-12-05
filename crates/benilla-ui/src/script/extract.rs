//! [`UiScript::extract`], the render list: the visible-tree [`crate::order::traversal`] zipped
//! with the resolved rects and region visuals, in the client's painter order.

use crate::layout::Rect;
use crate::order::{self, ZTarget};
use crate::widget::FrameHandle;

use super::clip::DrawClips;
use super::{colorselect, layer_batch, slider, ExtractedQuad, QuadContent, TexCoords, UiScript};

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

    fn extract_inner(&self, out: &mut Vec<ExtractedQuad>, paint_only: bool) {
        // The files set since the last draw take their stamps: this draw forces them.
        self.model_mut().texels.flush();
        let model = self.model_ref();
        let (list, scopes) = if paint_only {
            order::paint_traversal_with_scopes(&model.arena)
        } else {
            order::traversal_with_scopes(&model.arena)
        };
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
                        if paint_only && matches!(content, QuadContent::Frame) {
                            if has_message_lines {
                                if let Some(fr) = model.frame_rect(fh) {
                                    let alpha =
                                        frame.map_or(1.0, |f| crate::color::alpha_f32(f.alpha));
                                    let scale = frame.map(|f| f.effective_scale).unwrap_or(1.0);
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
                            continue;
                        }
                        let alpha = frame.map_or(1.0, |f| crate::color::alpha_f32(f.alpha));
                        let scale = frame.map(|f| f.effective_scale).unwrap_or(1.0);
                        let rect = model.frame_rect(fh);
                        // A `Model` frame's scene draws in its bucket's ARTWORK batch, last:
                        // `0x76fb00` drains quads, text, then render callbacks, and `0x76d160`
                        // registers the model's callback for layer 2 only (`0x76d17f cmp ebx,2`).
                        // A movie's picture likewise: `0x78d650` registers its callback for layer
                        // 2 alone.
                        let z = match &content {
                            QuadContent::ModelPane { .. } | QuadContent::Movie { .. } => {
                                zkey.callback(order::DrawLayer::Artwork).raw()
                            }
                            _ => zkey.raw(),
                        };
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
                            if let Some(batch) = order::quad_batch(z) {
                                sc.batch_quads.push(layer_batch::BatchQuad {
                                    index: sink.len(),
                                    batch,
                                    rank: 0,
                                });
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
                            if let (Some(rank), Some(batch)) = (
                                region_tex.map(|id| model.texels.stamp(id)),
                                order::quad_batch(z),
                            ) {
                                sc.batch_quads.push(layer_batch::BatchQuad {
                                    index: sink.len(),
                                    batch,
                                    rank,
                                });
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
