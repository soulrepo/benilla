//! The `StatusBar` methods (`CSimpleStatusBar`, factory `0x6eef20`, `LoadXML` `0x782ef0`,
//! orientations `0x811b00`). The fill is a left-anchored crop, the art sliced and never squeezed:
//! `SetValue` sets the UV's `u1` to the fill fraction and the right edge with it (`0x770410`),
//! applied at extract.
//! Only StatusBar frames answer these, so a duck-typing addon sees nil on every other kind.

use mlua::{Lua, Table, Value};

use super::binding_abi;
use super::object::{draw_layer_from_str, frame_handle_of};
use super::region::{install_into_slot, load_path_leg, slot_arg, SlotArg};
use super::{event, Model};
use crate::order::DrawLayer;
use crate::widget::{KindState, RegionHandle, StatusBarState};

/// Registry key of the StatusBar method table.
pub(super) const REG_STATUSBAR_METHODS: &str = "__benilla_statusbar_methods";

/// Run `f` over a frame's StatusBar state under a read borrow, leaving paint dirty tracking
/// untouched.
fn with_bar_ref<T>(
    lua: &Lua,
    this: &Table,
    f: impl FnOnce(&StatusBarState) -> T,
) -> mlua::Result<T> {
    let h = frame_handle_of(lua, this)?;
    let model = lua.app_data_ref::<Model>().expect("model app_data");
    let frame = model
        .arena
        .frame(h)
        .ok_or_else(|| mlua::Error::runtime("stale frame handle"))?;
    match &frame.kind_state {
        KindState::StatusBar(sb) => Ok(f(sb)),
        _ => Err(mlua::Error::runtime(crate::script::object::ERR_WRONG_TYPE)),
    }
}

/// Run `f` over a frame's StatusBar state without marking the frame itself paint-dirty: range,
/// value and orientation changes reach paint exclusively through [`update`] writing the bar
/// texture's `tex_coords`.
fn with_bar_untracked<T>(
    lua: &Lua,
    this: &Table,
    f: impl FnOnce(&mut StatusBarState) -> T,
) -> mlua::Result<T> {
    let h = frame_handle_of(lua, this)?;
    let mut model = lua.app_data_mut::<Model>().expect("model app_data");
    let frame = model
        .arena
        .frame_mut_untracked(h)
        .ok_or_else(|| mlua::Error::runtime("stale frame handle"))?;
    match &mut frame.kind_state {
        KindState::StatusBar(sb) => Ok(f(sb)),
        _ => Err(mlua::Error::runtime(crate::script::object::ERR_WRONG_TYPE)),
    }
}

/// Install `incoming` as the bar texture, or clear it, through `0x7831f0`: the same texture is a
/// no-op, the displaced one is deleted, the incoming one is linked in on `layer` shown (`0x78321b`)
/// and its texcoord-modifies-rect flag is set (`0x783220`).
fn install_bar_model(
    model: &mut Model,
    h: crate::widget::FrameHandle,
    incoming: Option<RegionHandle>,
    layer: DrawLayer,
) -> mlua::Result<()> {
    if !matches!(
        model.arena.frame(h).map(|f| &f.kind_state),
        Some(KindState::StatusBar(_))
    ) {
        return Err(mlua::Error::runtime(crate::script::object::ERR_WRONG_TYPE));
    }
    let changed = install_into_slot(
        model,
        h,
        incoming,
        layer,
        true,
        false,
        |ks| match ks {
            KindState::StatusBar(sb) => sb.bar,
            _ => None,
        },
        |ks, rh| {
            if let KindState::StatusBar(sb) = ks {
                sb.install_bar(rh);
            }
        },
    )?;
    if let (true, Some(rh)) = (changed, incoming) {
        model
            .region_data
            .entry(rh)
            .or_default()
            .tex_coord_modifies_rect = true;
    }
    Ok(())
}

fn install_bar(
    lua: &Lua,
    this: &Table,
    incoming: Option<RegionHandle>,
    layer: DrawLayer,
) -> mlua::Result<()> {
    let h = frame_handle_of(lua, this)?;
    let mut model = lua.app_data_mut::<Model>().expect("model app_data");
    install_bar_model(&mut model, h, incoming, layer)
}

/// `<BarTexture>` (`0x782f63`): the texture the texture adder built, installed as an object on the
/// element's `drawLayer`, ARTWORK without one.
pub(super) fn install_loaded(
    model: &mut Model,
    h: crate::widget::FrameHandle,
    rh: RegionHandle,
    layer: Option<DrawLayer>,
) -> mlua::Result<()> {
    install_bar_model(model, h, Some(rh), layer.unwrap_or(DrawLayer::Artwork))
}

/// `SetStatusBarTexture`'s path leg (`0x783140`, [`load_path_leg`]): a bar that exists has its file
/// swapped and nothing else, its layer included; with none, a texture that loads is installed on
/// `layer` (`0x7831cb`).
fn set_bar_path(lua: &Lua, this: &Table, path: &str, layer: DrawLayer) -> mlua::Result<()> {
    let h = frame_handle_of(lua, this)?;
    let mut model = lua.app_data_mut::<Model>().expect("model app_data");
    set_bar_path_model(&mut model, h, path, layer)
}

/// [`set_bar_path`] on the model, as the engine's own bars call `0x783140` (the nameplate's,
/// `0x7cb329`).
pub(super) fn set_bar_path_model(
    model: &mut Model,
    h: crate::widget::FrameHandle,
    path: &str,
    layer: DrawLayer,
) -> mlua::Result<()> {
    let existing = match &model
        .arena
        .frame(h)
        .ok_or_else(|| mlua::Error::runtime("stale frame handle"))?
        .kind_state
    {
        KindState::StatusBar(sb) => sb.bar,
        _ => return Err(mlua::Error::runtime(crate::script::object::ERR_WRONG_TYPE)),
    };
    if let Some(rh) = load_path_leg(model, h, existing, layer, path)? {
        // `SetAllPoints` onto the bar (`0x7831bf`).
        super::region::implicit_creation_anchor(model, rh);
        install_bar_model(model, h, Some(rh), layer)?;
    }
    Ok(())
}

/// The kind's update after the frame's `OnUpdate` (`0x7833c0`): a marked fill writes the bar
/// texture's coordinates ([`StatusBarState::take_fill`]), replacing any the texture held, so an
/// addon's `SetTexCoord` on the bar lasts until the next range, value, orientation or texture.
pub(super) fn update(model: &mut Model, h: crate::widget::FrameHandle) {
    if !matches!(
        model.arena.frame(h).map(|f| &f.kind_state),
        Some(KindState::StatusBar(sb)) if sb.has_pending_fill()
    ) {
        return;
    }
    let Some(KindState::StatusBar(sb)) = model
        .arena
        .frame_mut_untracked(h)
        .map(|f| &mut f.kind_state)
    else {
        return;
    };
    let (Some(bar), Some(edges)) = (sb.bar, sb.take_fill()) else {
        return;
    };
    let next = Some(super::TexCoords::Rect(edges));
    if model.region_data.get(&bar).and_then(|d| d.tex_coords) != next {
        model.region_data.entry(bar).or_default().tex_coords = next;
    }
}

pub(super) fn install(lua: &Lua) -> mlua::Result<()> {
    let m = lua.create_table()?;

    m.set(
        "SetMinMaxValues",
        lua.create_fast_fallback::<Model, _, _>(
            "SetMinMaxValues",
            |model, vm, nargs| {
                // Both `lua_isnumber` (`0x78f542`, `0x78f553`) else
                // `Usage: %s:SetMinMaxValues(min, max)` (`0x87b160`).
                let h = super::object::raw_frame_handle(model, vm, nargs)?;
                let args = vm.args(nargs);
                let min = args.get(1).and_then(|&v| vm.tonumber(v));
                let max = args.get(2).and_then(|&v| vm.tonumber(v));
                let frame = model
                    .arena
                    .frame_mut_untracked(h)
                    .ok_or_else(|| mlua::Error::runtime("stale frame handle"))?;
                let KindState::StatusBar(sb) = &mut frame.kind_state else {
                    return Err(mlua::Error::runtime(crate::script::object::ERR_WRONG_TYPE));
                };
                let (Some(min), Some(max)) = (min, max) else {
                    let who = frame.name.as_deref().unwrap_or("<unnamed>");
                    return Err(mlua::Error::runtime(format!(
                        "Usage: {who}:SetMinMaxValues(min, max)"
                    )));
                };
                // Straight to `0x783270` (`0x78f584`).
                if sb.set_min_max(min as f32, max as f32).is_none() {
                    return Ok(Some(0));
                }
                let id = model.frame_id(h);
                let sk = vm.str(super::REG_SCRIPTS.as_bytes());
                let ovc = vm.str(b"OnValueChanged");
                let has_handler = vm
                    .heap
                    .table(vm.registry)
                    .get_str(sk)
                    .as_table()
                    .and_then(|st| vm.heap.table(st).get_int(id as i32).as_table())
                    .is_some_and(|per| {
                        matches!(
                            vm.heap.table(per).get_str(ovc).unpack(),
                            mlua::benilla_lua::value::V::Func(_)
                        )
                    });
                if !has_handler {
                    return Ok(Some(0));
                }
                // Has `OnValueChanged`: fall back to slow path (`sb.set_min_max` already clamped
                // and stored the new value, so fire the handler directly in `slow`).
                Ok(None)
            },
            |lua, args| {
                let Some(Value::Table(this)) = args.front() else {
                    return Err(mlua::Error::runtime(crate::script::object::ERR_NON_TABLE));
                };
                let v = with_bar_ref(lua, this, |sb| sb.value())?;
                fire_value_changed(lua, this, Some(v))?;
                Ok(mlua::MultiValue::new())
            },
        )?,
    )?;
    m.set(
        "GetMinMaxValues",
        lua.create_app_function::<Model, _>("GetMinMaxValues", |model, vm, nargs| {
            let h = super::object::raw_frame_handle(model, vm, nargs)?;
            let frame = model
                .arena
                .frame(h)
                .ok_or_else(|| mlua::Error::runtime("stale frame handle"))?;
            let KindState::StatusBar(sb) = &frame.kind_state else {
                return Err(mlua::Error::runtime(crate::script::object::ERR_WRONG_TYPE));
            };
            let (min, max) = sb.min_max();
            vm.push(mlua::benilla_lua::Value::Num(f64::from(min)));
            vm.push(mlua::benilla_lua::Value::Num(f64::from(max)));
            Ok(2)
        })?,
    )?;
    m.set(
        "SetValue",
        lua.create_fast_fallback::<Model, _, _>(
            "SetValue",
            |model, vm, nargs| {
                let h = super::object::raw_frame_handle(model, vm, nargs)?;
                let Some(val) = vm.args(nargs).get(1).and_then(|&v| vm.tonumber(v)) else {
                    let who = model
                        .arena
                        .frame(h)
                        .and_then(|f| f.name.as_deref())
                        .unwrap_or("<unnamed>");
                    if !matches!(
                        model.arena.frame(h).map(|f| &f.kind_state),
                        Some(KindState::StatusBar(_))
                    ) {
                        return Err(mlua::Error::runtime(crate::script::object::ERR_WRONG_TYPE));
                    }
                    return Err(mlua::Error::runtime(format!("Usage: {who}:SetValue(value)")));
                };
                let frame = model
                    .arena
                    .frame_mut_untracked(h)
                    .ok_or_else(|| mlua::Error::runtime("stale frame handle"))?;
                let KindState::StatusBar(sb) = &mut frame.kind_state else {
                    return Err(mlua::Error::runtime(crate::script::object::ERR_WRONG_TYPE));
                };
                if sb.set_value(val as f32).is_none() {
                    return Ok(Some(0));
                }
                // Value changed: check if an `OnValueChanged` script exists on this frame.
                let id = model.frame_id(h);
                let sk = vm.str(super::REG_SCRIPTS.as_bytes());
                let ovc = vm.str(b"OnValueChanged");
                let has_handler = vm
                    .heap
                    .table(vm.registry)
                    .get_str(sk)
                    .as_table()
                    .and_then(|st| vm.heap.table(st).get_int(id as i32).as_table())
                    .is_some_and(|per| {
                        matches!(
                            vm.heap.table(per).get_str(ovc).unpack(),
                            mlua::benilla_lua::value::V::Func(_)
                        )
                    });
                if !has_handler {
                    return Ok(Some(0));
                }
                // Has `OnValueChanged`: fall back to slow path (note: `sb.set_value` already set
                // the new value, so fire the handler directly in `slow`!).
                Ok(None)
            },
            |lua, args| {
                let Some(Value::Table(this)) = args.front() else {
                    return Err(mlua::Error::runtime(crate::script::object::ERR_NON_TABLE));
                };
                let v = with_bar_ref(lua, this, |sb| sb.value())?;
                fire_value_changed(lua, this, Some(v))?;
                Ok(mlua::MultiValue::new())
            },
        )?,
    )?;
    m.set(
        "GetValue",
        lua.create_app_function::<Model, _>("GetValue", |model, vm, nargs| {
            let h = super::object::raw_frame_handle(model, vm, nargs)?;
            let frame = model
                .arena
                .frame(h)
                .ok_or_else(|| mlua::Error::runtime("stale frame handle"))?;
            let KindState::StatusBar(sb) = &frame.kind_state else {
                return Err(mlua::Error::runtime(crate::script::object::ERR_WRONG_TYPE));
            };
            vm.push(mlua::benilla_lua::Value::Num(f64::from(sb.value())));
            Ok(1)
        })?,
    )?;
    m.set(
        "SetOrientation",
        lua.create_function(|lua, (this, o): (Table, Value)| {
            with_bar_ref(lua, &this, |_| ())?;
            let vertical = binding_abi::orientation_arg(lua, &this, &o)?;
            with_bar_untracked(lua, &this, |sb| sb.set_orientation(vertical))
        })?,
    )?;
    m.set(
        "GetOrientation",
        lua.create_app_function::<Model, _>("GetOrientation", |model, vm, nargs| {
            let h = super::object::raw_frame_handle(model, vm, nargs)?;
            let frame = model
                .arena
                .frame(h)
                .ok_or_else(|| mlua::Error::runtime("stale frame handle"))?;
            let KindState::StatusBar(sb) = &frame.kind_state else {
                return Err(mlua::Error::runtime(crate::script::object::ERR_WRONG_TYPE));
            };
            let s = if sb.vertical() {
                "VERTICAL"
            } else {
                "HORIZONTAL"
            };
            let v = vm.str(s.as_bytes());
            if vm.heap.take_oom() {
                return Err(mlua::Error::MemoryError("not enough memory".into()));
            }
            vm.push(v);
            Ok(1)
        })?,
    )?;

    // `SetStatusBarTexture(texture or "texture" or nil [, "layer"])` (`0x78f870`): a Texture object
    // is installed as the bar, linked on `layer` (ARTWORK without one, `0x78f902`) and displacing
    // the old bar (`0x7831f0`); a string or a number is the path of the bar (`0x783140`), and nil
    // clears it (`0x78fa6d`). There is no colour form. The object leg's raises print
    // `SetCheckedTexture`, the client's copy-pasted format strings (`0x87b1e8`, `0x87b224`).
    m.set(
        "SetStatusBarTexture",
        lua.create_function(|lua, (this, args): (Table, mlua::MultiValue)| {
            // `lua_isstring` on the layer (`0x78f909`): a number takes the name parse too, and
            // finds no layer.
            let layer = match args.get(1) {
                Some(v @ (Value::String(_) | Value::Number(_) | Value::Integer(_))) => lua
                    .coerce_string(v.clone())?
                    .and_then(|l| draw_layer_from_str(&l.to_string_lossy())),
                _ => None,
            }
            .unwrap_or(DrawLayer::Artwork);
            match slot_arg(
                lua,
                &this,
                &args,
                r#"SetStatusBarTexture(texture or "texture" or nil [, "layer"])"#,
                "SetCheckedTexture",
                true,
            )? {
                SlotArg::Object(rh) => install_bar(lua, &this, Some(rh), layer),
                SlotArg::Clear => install_bar(lua, &this, None, DrawLayer::Artwork),
                SlotArg::Path(path) => set_bar_path(lua, &this, &path, layer),
            }
        })?,
    )?;
    m.set(
        "GetStatusBarTexture",
        lua.create_app_function_mut::<Model, _>("GetStatusBarTexture", |model, vm, nargs| {
            let h = super::object::raw_frame_handle(model, vm, nargs)?;
            let bar = {
                let frame = model
                    .arena
                    .frame(h)
                    .ok_or_else(|| mlua::Error::runtime("stale frame handle"))?;
                let KindState::StatusBar(sb) = &frame.kind_state else {
                    return Err(mlua::Error::runtime(crate::script::object::ERR_WRONG_TYPE));
                };
                sb.bar
            };
            match bar {
                Some(rh) => {
                    let id = model.region_id(rh);
                    let wk = vm.str(super::REG_WRAPPERS.as_bytes());
                    let Some(wt) = vm.heap.table(vm.registry).get_str(wk).as_table() else {
                        return Err(mlua::Error::runtime("wrappers registry missing"));
                    };
                    let v = super::region::raw_region_wrapper(model, vm, wt, id)?;
                    vm.push(v);
                }
                None => vm.push(mlua::benilla_lua::Value::Nil),
            }
            Ok(1)
        })?,
    )?;
    // `0x78fc20` reads r, g, b by a bare `lua_tonumber` (`0x6f3620`), so nil, a table or a
    // non-numeric string is 0.0, a numeric string converts, and the call never raises. Stock hands
    // colour setters nils: `QuestLogFrame.lua:337` passes three to `SetVertexColor`.
    m.set(
        "SetStatusBarColor",
        lua.create_app_function_mut::<Model, _>("SetStatusBarColor", |model, vm, nargs| {
            let h = super::object::raw_frame_handle(model, vm, nargs)?;
            let bar = {
                let frame = model
                    .arena
                    .frame(h)
                    .ok_or_else(|| mlua::Error::runtime("stale frame handle"))?;
                let KindState::StatusBar(sb) = &frame.kind_state else {
                    return Err(mlua::Error::runtime(crate::script::object::ERR_WRONG_TYPE));
                };
                sb.bar
            };
            let (c, _) = crate::script::object::raw_colour_args(vm, nargs);
            let Some(rh) = bar else {
                return Ok(0);
            };
            if model
                .region_data
                .get(&rh)
                .is_some_and(|d| d.gradient.is_none() && d.vertex_color == Some(c))
            {
                return Ok(0);
            }
            model
                .region_data
                .entry(rh)
                .or_default()
                .set_vertex_color(Some(c));
            Ok(0)
        })?,
    )?;
    m.set(
        "GetStatusBarColor",
        lua.create_app_function::<Model, _>("GetStatusBarColor", |model, vm, nargs| {
            let h = super::object::raw_frame_handle(model, vm, nargs)?;
            let frame = model
                .arena
                .frame(h)
                .ok_or_else(|| mlua::Error::runtime("stale frame handle"))?;
            let KindState::StatusBar(sb) = &frame.kind_state else {
                return Err(mlua::Error::runtime(crate::script::object::ERR_WRONG_TYPE));
            };
            let c = sb
                .bar
                .and_then(|rh| model.region_data.get(&rh))
                .map_or(crate::color::Rgba8::WHITE, |d| d.vertex_color_or_white());
            let (r, g, b, a) = crate::script::object::colour_values_f32_gba(c);
            vm.push(mlua::benilla_lua::Value::Num(r));
            vm.push(mlua::benilla_lua::Value::Num(g));
            vm.push(mlua::benilla_lua::Value::Num(b));
            vm.push(mlua::benilla_lua::Value::Num(a));
            Ok(4)
        })?,
    )?;

    lua.set_named_registry_value(REG_STATUSBAR_METHODS, m)?;
    Ok(())
}

/// Fire `OnValueChanged` (the StatusBar's script slot, `+0x32c`) for a changed value, outside any
/// model borrow.
fn fire_value_changed(lua: &Lua, this: &Table, changed: Option<f32>) -> mlua::Result<()> {
    if let Some(value) = changed {
        fire_engine_value_changed(lua, frame_handle_of(lua, this)?, value);
    }
    Ok(())
}

/// The engine's write of a health bar: the tooltip's builder (`0x52a0eb`, `0x52a12e`) and health
/// watcher (`0x52959b`, `0x5295b1`) and the nameplate's (`0x7cc5a8`, `0x7cc5be`) each call
/// `SetMinMaxValues(0, max)` then `SetValue(health)` on every run, so a bar with a value fires
/// `OnValueChanged` for the range as well as for a moved value. Answers those fires in order,
/// none for a frame that is not a StatusBar.
pub(super) fn set_health(
    model: &mut Model,
    bar: crate::widget::FrameHandle,
    max: f32,
    health: f32,
) -> [Option<f32>; 2] {
    match model
        .arena
        .frame_mut_untracked(bar)
        .map(|f| &mut f.kind_state)
    {
        Some(KindState::StatusBar(sb)) => [sb.set_min_max(0.0, max), sb.set_value(health)],
        _ => [None, None],
    }
}

/// `OnValueChanged` (`+0x32c`, with `"%f"`, `0x783371`) for a bar the engine moved, outside any
/// model borrow.
pub(super) fn fire_engine_value_changed(lua: &Lua, bar: crate::widget::FrameHandle, value: f32) {
    let id = {
        let mut model = lua.app_data_mut::<Model>().expect("model app_data");
        model.frame_id(bar)
    };
    if let Err(e) = event::fire_widget_handler(
        lua,
        id,
        "OnValueChanged",
        vec![Value::Number(f64::from(value))],
    ) {
        lua.app_data_mut::<Model>()
            .expect("model app_data")
            .record_lua_error(&e);
    }
}
