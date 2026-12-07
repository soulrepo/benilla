//! End-to-end: build a two-frame anchored tree with textures, extract in ZKey order.

use super::common::script;
use crate::layout::Rect;
use crate::script::*;

#[test]
fn end_to_end_two_frame_tree_extracts_in_zkey_order() {
    let mut s = script();
    s.set_screen_size(800.0, 600.0);
    s.run(
        r#"
        -- A parent frame with a background texture, and a child frame (lower in insertion order,
        -- same strata/level) with a texture and a fontstring. ~30 lines of ordinary FrameXML Lua.
        local parent = CreateFrame("Frame", "Root")
        parent:SetPoint("TOPLEFT", 0, 0)          -- anchored to the screen root
        parent:SetWidth(400); parent:SetHeight(300)
        -- SetAllPoints on each region: a templateless Lua region gets NO implicit anchor
        -- (it is rect-less, never drawn), so real addon code anchors it, and so do we.
        local pbg = parent:CreateTexture(nil, "BACKGROUND")
        pbg:SetTexture("Interface\\Parent.blp")
        pbg:SetAllPoints()

        local child = CreateFrame("Frame", "Leaf", parent)
        child:SetPoint("TOPLEFT", parent, "TOPLEFT", 10, -10)
        child:SetWidth(100); child:SetHeight(50)
        local cbg = child:CreateTexture(nil, "ARTWORK")
        cbg:SetTexture("Interface\\Child.blp")
        cbg:SetAllPoints()
        local ctext = child:CreateFontString(nil, "OVERLAY"); ctext:SetFont("Fonts\\FRIZQT__.TTF", 12)
        ctext:SetText("Hello")
        ctext:SetVertexColor(1, 0, 0, 1)
        ctext:SetAllPoints()
    "#,
    )
    .unwrap();
    s.resolve();
    let quads = s.extract();

    // Painter order: the parent draws before the child (earlier insertion, same strata and level),
    // each frame's regions with it.
    let content: Vec<String> = quads
        .iter()
        .filter_map(|q| match &q.content {
            QuadContent::Texture { path: Some(p), .. } => Some(format!("tex:{p}")),
            QuadContent::Text { text: Some(t), .. } => Some(format!("txt:{t}")),
            _ => None,
        })
        .collect();
    assert_eq!(
        content,
        vec![
            "tex:Interface\\Parent.blp",
            "tex:Interface\\Child.blp",
            "txt:Hello",
        ]
    );

    // `SetAllPoints` gives each region its frame's rect: the parent Rect(300, 0, 600, 400), the
    // child (TOPLEFT +10, -10 of the parent, 100×50) Rect(540, 10, 590, 110).
    let child_text = quads
        .iter()
        .find(|q| matches!(&q.content, QuadContent::Text { text: Some(t), .. } if t == "Hello"))
        .unwrap();
    assert_eq!(child_text.rect, Some(Rect::new(540.0, 10.0, 590.0, 110.0)));
    assert!(
        matches!(&child_text.content, QuadContent::Text { color: Some(c), .. } if *c == [1.0, 0.0, 0.0, 1.0])
    );

    let parent_bg = quads
        .iter()
        .find(|q| matches!(&q.content, QuadContent::Texture { path: Some(p), .. } if p.ends_with("Parent.blp")))
        .unwrap();
    crate::assert_near!(parent_bg.rect, Some(Rect::new(300.0, 0.0, 600.0, 400.0)));

    let zs: Vec<u128> = quads.iter().map(|q| q.z).collect();
    let mut sorted = zs.clone();
    sorted.sort_unstable();
    assert_eq!(zs, sorted, "extract must already be in ZKey order");
}

#[test]
fn extract_paint_into_omits_noop_entries_and_keeps_drawn_ones() {
    let mut s = script();
    s.set_screen_size(800.0, 600.0);
    s.run(
        r#"
        local f = CreateFrame("Frame", "Shell")
        f:SetPoint("TOPLEFT", 0, 0)
        f:SetWidth(200); f:SetHeight(100)

        -- Drawn texture and empty texture.
        local tex = f:CreateTexture(nil, "BACKGROUND")
        tex:SetTexture("Interface\\Icon.blp")
        tex:SetAllPoints()
        local empty_tex = f:CreateTexture(nil, "ARTWORK")
        empty_tex:SetAllPoints()

        -- Drawn text and unset text.
        local fs = f:CreateFontString(nil, "OVERLAY")
        fs:SetFont("Fonts\\FRIZQT__.TTF", 12)
        fs:SetText("Visible")
        fs:SetAllPoints()
        local empty_fs = f:CreateFontString(nil, "OVERLAY")
        empty_fs:SetFont("Fonts\\FRIZQT__.TTF", 12)
        empty_fs:SetAllPoints()

        -- ScrollingMessageFrame with one message line.
        local smf = CreateFrame("ScrollingMessageFrame", "Log")
        smf:SetPoint("BOTTOMLEFT", 0, 0)
        smf:SetWidth(300); smf:SetHeight(100)
        smf:SetFont("Fonts\\FRIZQT__.TTF", 12)
        smf:AddMessage("Line 1")

        -- ScrollFrame clipping a textured child.
        local sf = CreateFrame("ScrollFrame", "Scroll")
        sf:SetPoint("TOPRIGHT", 0, 0)
        sf:SetWidth(120); sf:SetHeight(80)
        local sc = CreateFrame("Frame", "ScrollChild")
        sc:SetWidth(120); sc:SetHeight(200)
        local sct = sc:CreateTexture(nil, "ARTWORK")
        sct:SetTexture(1, 0, 0, 1)
        sct:SetAllPoints()
        sf:SetScrollChild(sc)
    "#,
    )
    .unwrap();
    s.resolve();

    let mut full = Vec::new();
    s.extract_into(&mut full);
    let mut paint = Vec::new();
    s.extract_paint_into(&mut paint);

    // Full extract includes the 4 Frame shells, empty Texture, and unset FontString;
    // paint extract drops all of them.
    assert!(full.iter().any(|q| matches!(q.content, QuadContent::Frame)));
    assert!(
        !paint
            .iter()
            .any(|q| matches!(q.content, QuadContent::Frame))
    );
    assert!(paint.len() < full.len());

    // Drawn entries match exactly between full (filtered) and paint, including clips and Z order.
    let expected: Vec<_> = full
        .into_iter()
        .filter(|q| match &q.content {
            QuadContent::Frame => false,
            QuadContent::Texture {
                path: None,
                color: None,
                portrait_unit: None,
                ..
            } => false,
            QuadContent::Text { text: None, .. } => false,
            QuadContent::Text { .. } => q.rect.is_some(),
            _ => true,
        })
        .collect();
    assert_eq!(paint, expected);
    assert!(
        paint
            .iter()
            .any(|q| matches!(&q.content, QuadContent::Text { text: Some(t), .. } if t == "Line 1")),
        "ScrollingMessageFrame lines must still be emitted"
    );
    assert!(
        paint
            .iter()
            .any(|q| matches!(&q.content, QuadContent::Texture { color: Some(_), .. }) && q.clip.is_some()),
        "ScrollFrame child clip must still be applied"
    );
}
