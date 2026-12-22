//! The Region method map: the 19 names of the reference's `0x87c9b8` table, each one callable
//! that works on a Frame, a Texture or a FontString.
//!
//! Each widget class owns a flat method table whose lookup, on a miss, tail-calls its base's:
//!
//! ```text
//! Region      0x87c9b8 (19)  lookup 0x7a2ea0, the root
//! Frame       0x878ec0 (68)  lookup 0x778590 → 0x7a2ea0
//! Texture     0x87c128 (22)  lookup 0x79c620 → 0x7a2ea0
//! FontString  0x87c1d8 (32)  lookup 0x79ee20 → 0x7a2ea0
//! ```
//!
//! Frame re-registers none of the 19, so `WorldFrame.GetHeight` is the function
//! `someTexture:GetHeight()` resolves to (`0x7a2030`), and addons pull a method off one widget to
//! apply to another. Each name is one function that resolves the receiver and hands the call to
//! that kind's arm, as `0x7a2030` calls a vtable slot `CSimpleFontString` overrides; it goes into
//! every table the chain reaches, so `WorldFrame.GetHeight == someTexture.GetHeight` holds.
//!
//! Exactly the 19: `Show`, `Hide`, `SetAlpha` and the like are per class (`SetAlpha` is `0x774e90`
//! on Frame, `0x79b580` on Texture), so `WorldFrame.Show(someTexture)` fails, as in the reference.

use std::collections::HashMap;
use std::rc::Rc;

use mlua::{FromLuaMulti, IntoLuaMulti, Lua, MultiValue, Table, Value};

use super::object::decode_id;
use super::{
    Model, REGION_MAP_METHODS, REG_FONTSTRING_METHODS, REG_FRAME_METHODS, REG_REGION_METHODS,
    REG_TEXTURE_METHODS, REG_TITLE_METHODS,
};

/// Which side of the object model a wrapper's `T[0]` id names; ids share one counter
/// ([`Model::next_id`]), so a region id is never a frame's.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Side {
    Frame,
    Region,
}

/// `Err` for a table that holds no object; `Ok(None)` for an object that is no widget.
fn side_of(lua: &Lua, this: &Table) -> mlua::Result<Option<Side>> {
    let id = decode_id(this)?;
    let model = lua.app_data_ref::<Model>().expect("model app_data");
    Ok(if model.id_to_frame.contains_key(&id) {
        Some(Side::Frame)
    } else if model.id_to_region.contains_key(&id) {
        Some(Side::Region)
    } else {
        None
    })
}

/// One side's implementation of one of the 19, erased to the variadic ABI so dispatch is a plain
/// Rust call: a `Function::call` would re-enter Lua through a `lua_pcall` on the hottest verbs.
/// Built only by [`set_shared`], it converts arguments exactly as `create_function` does.
pub(super) type Arm = Rc<dyn Fn(&Lua, MultiValue) -> mlua::Result<MultiValue>>;

/// The arms the method-table installers register, held in `app_data` from [`open_arms`] until
/// [`install`] consumes them.
#[derive(Default)]
pub(super) struct Arms(HashMap<(Side, &'static str), Arm>);

/// Register one of the [`REGION_MAP_METHODS`] into its side's table and record its arm; [`install`]
/// fails if a name lacks either arm. The entry written here keeps the tables complete until
/// [`install`] replaces it, since the leaf tables are copied from the region table meanwhile.
pub(super) fn set_shared<A, R, F>(
    lua: &Lua,
    m: &Table,
    side: Side,
    name: &'static str,
    f: F,
) -> mlua::Result<()>
where
    A: FromLuaMulti + 'static,
    R: IntoLuaMulti + 'static,
    F: Fn(&Lua, A) -> mlua::Result<R> + 'static,
{
    let arm: Arm =
        Rc::new(move |lua, args| f(lua, A::from_lua_multi(args, lua)?)?.into_lua_multi(lua));
    let entry = arm.clone();
    m.set(
        name,
        lua.create_function(move |lua, args: MultiValue| entry(lua, args))?,
    )?;
    lua.app_data_mut::<Arms>()
        .expect("Region-map arms — installed by `super::object::install`")
        .0
        .insert((side, name), arm);
    Ok(())
}

/// Open the arm collection, before either method table is built.
pub(super) fn open_arms(lua: &Lua) {
    lua.set_app_data(Arms::default());
}

/// Replace each of the 19 in every table the chain reaches with one function that dispatches on
/// the receiver. Runs after `region::install` and `install_frame_methods` have built the tables.
pub(super) fn install(lua: &Lua) -> mlua::Result<()> {
    let frame: Table = lua.named_registry_value(REG_FRAME_METHODS)?;
    let region: Table = lua.named_registry_value(REG_REGION_METHODS)?;
    let leaves: Vec<Table> = [
        REG_TEXTURE_METHODS,
        REG_FONTSTRING_METHODS,
        REG_TITLE_METHODS,
    ]
    .into_iter()
    .map(|k| lua.named_registry_value::<Table>(k))
    .collect::<mlua::Result<_>>()?;

    let arms = lua
        .remove_app_data::<Arms>()
        .expect("Region-map arms — opened by `open_arms`");

    for name in REGION_MAP_METHODS {
        // The reference gives every widget all 19, so a missing arm fails here, not at an addon.
        let arm = |side: Side, which: &str| -> mlua::Result<Arm> {
            arms.0.get(&(side, name)).cloned().ok_or_else(|| {
                mlua::Error::runtime(format!(
                    "Region map: the {which} side never registered {name} through `set_shared`"
                ))
            })
        };
        let on_frame = arm(Side::Frame, "FRAME")?;
        let on_region = arm(Side::Region, "REGION")?;
        let shared = match name {
            "GetName" => lua.create_app_function::<Model, _>("GetName", |model, vm, nargs| {
                let id = match Lua::receiver_of(vm, nargs) {
                    mlua::Receiver::NotTable => {
                        return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                    }
                    mlua::Receiver::NoObject => {
                        return Err(mlua::Error::runtime(super::object::ERR_NO_OBJECT));
                    }
                    mlua::Receiver::Object(p) => p as u32,
                };
                let name_opt = if let Some(&h) = model.id_to_frame.get(&id) {
                    model.arena.frame(h).and_then(|f| f.name.as_deref())
                } else if let Some(&rh) = model.id_to_region.get(&id) {
                    model.arena.region(rh).and_then(|r| r.name.as_deref())
                } else {
                    return Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE));
                };
                match name_opt {
                    Some(n) => {
                        let v = vm.str(n.as_bytes());
                        if vm.heap.take_oom() {
                            return Err(mlua::Error::MemoryError("not enough memory".into()));
                        }
                        vm.push(v);
                    }
                    None => vm.push(mlua::benilla_lua::Value::Nil),
                }
                Ok(1)
            })?,
            "GetObjectType" => {
                lua.create_app_function::<Model, _>("GetObjectType", |model, vm, nargs| {
                    let id = match Lua::receiver_of(vm, nargs) {
                        mlua::Receiver::NotTable => {
                            return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                        }
                        mlua::Receiver::NoObject => {
                            return Err(mlua::Error::runtime(super::object::ERR_NO_OBJECT));
                        }
                        mlua::Receiver::Object(p) => p as u32,
                    };
                    let ty = if let Some(&h) = model.id_to_frame.get(&id) {
                        model
                            .arena
                            .frame(h)
                            .map_or("Frame", |f| super::object::type_chain(f.kind)[0])
                    } else if let Some(&rh) = model.id_to_region.get(&id) {
                        super::region::region_type_name(model, rh)
                    } else {
                        return Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE));
                    };
                    let v = vm.str(ty.as_bytes());
                    if vm.heap.take_oom() {
                        return Err(mlua::Error::MemoryError("not enough memory".into()));
                    }
                    vm.push(v);
                    Ok(1)
                })?
            }
            "GetParent" => {
                lua.create_app_function_mut::<Model, _>("GetParent", |model, vm, nargs| {
                    let id = match Lua::receiver_of(vm, nargs) {
                        mlua::Receiver::NotTable => {
                            return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                        }
                        mlua::Receiver::NoObject => {
                            return Err(mlua::Error::runtime(super::object::ERR_NO_OBJECT));
                        }
                        mlua::Receiver::Object(p) => p as u32,
                    };
                    let parent_id = if let Some(&h) = model.id_to_frame.get(&id) {
                        model
                            .arena
                            .frame(h)
                            .and_then(|f| f.parent)
                            .map(|p| model.frame_id(p))
                    } else if let Some(&rh) = model.id_to_region.get(&id) {
                        let owner = model
                            .arena
                            .region(rh)
                            .map(|r| r.owner)
                            .ok_or_else(|| mlua::Error::runtime(super::object::ERR_WRONG_TYPE))?;
                        Some(model.frame_id(owner))
                    } else {
                        return Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE));
                    };
                    match parent_id {
                        Some(pid) => {
                            let wk = vm.str(super::REG_WRAPPERS.as_bytes());
                            let Some(wt) = vm.heap.table(vm.registry).get_str(wk).as_table() else {
                                return Err(mlua::Error::runtime("wrappers registry missing"));
                            };
                            let v = super::object::raw_frame_wrapper(model, vm, wt, pid)?;
                            vm.push(v);
                        }
                        None => vm.push(mlua::benilla_lua::Value::Nil),
                    }
                    Ok(1)
                })?
            }
            "GetNumPoints" => {
                lua.create_app_function::<Model, _>("GetNumPoints", |model, vm, nargs| {
                    let id = match Lua::receiver_of(vm, nargs) {
                        mlua::Receiver::NotTable => {
                            return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                        }
                        mlua::Receiver::NoObject => {
                            return Err(mlua::Error::runtime(super::object::ERR_NO_OBJECT));
                        }
                        mlua::Receiver::Object(p) => p as u32,
                    };
                    let count = if let Some(&h) = model.id_to_frame.get(&id) {
                        model
                            .layout_inputs
                            .get(&h)
                            .map_or(0, |i| i.anchors.len())
                    } else if let Some(&rh) = model.id_to_region.get(&id) {
                        model
                            .region_data
                            .get(&rh)
                            .map_or(0, |d| d.anchors.len())
                    } else {
                        return Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE));
                    };
                    vm.push(mlua::benilla_lua::Value::Num(count as f64));
                    Ok(1)
                })?
            }
            "IsObjectType" => {
                lua.create_app_function::<Model, _>("IsObjectType", |model, vm, nargs| {
                    let id = match Lua::receiver_of(vm, nargs) {
                        mlua::Receiver::NotTable => {
                            return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                        }
                        mlua::Receiver::NoObject => {
                            return Err(mlua::Error::runtime(super::object::ERR_NO_OBJECT));
                        }
                        mlua::Receiver::Object(p) => p as u32,
                    };
                    let (chain, who_name): (&'static [&'static str], Option<&str>) =
                        if let Some(&h) = model.id_to_frame.get(&id) {
                            let f = model.arena.frame(h);
                            (
                                f.map_or(&["Frame", "Region"], |f| {
                                    super::object::type_chain(f.kind)
                                }),
                                f.and_then(|f| f.name.as_deref()),
                            )
                        } else if let Some(&rh) = model.id_to_region.get(&id) {
                            let name = model.arena.region(rh).and_then(|r| r.name.as_deref());
                            let chain: &'static [&'static str] =
                                match super::region::region_type_name(model, rh) {
                                    "FontString" => &["FontString", "Region"],
                                    "Texture" => &["Texture", "Region"],
                                    _ => &["Region"],
                                };
                            (chain, name)
                        } else {
                            return Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE));
                        };
                    let arg = if nargs >= 2 {
                        vm.args(nargs)[1]
                    } else {
                        mlua::benilla_lua::Value::Nil
                    };
                    let matched = match arg.unpack() {
                        mlua::benilla_lua::value::V::Str(s) => {
                            let bytes = vm.heap.str(s);
                            std::str::from_utf8(bytes).ok().map(|want| {
                                chain.iter().any(|t| want.eq_ignore_ascii_case(t))
                            })
                        }
                        mlua::benilla_lua::value::V::Num(_) => {
                            // Numbers coerce to a string (`lua_isstring`), which matches no type.
                            Some(false)
                        }
                        _ => None,
                    };
                    match matched {
                        Some(true) => vm.push(mlua::benilla_lua::Value::Num(1.0)),
                        Some(false) => vm.push(mlua::benilla_lua::Value::Nil),
                        None => {
                            let who = who_name.unwrap_or("<unnamed>");
                            return Err(mlua::Error::runtime(format!(
                                "Usage: {who}:IsObjectType(\"TYPE\")"
                            )));
                        }
                    }
                    Ok(1)
                })?
            }
            "ClearAllPoints" => {
                lua.create_app_function_mut::<Model, _>("ClearAllPoints", |model, vm, nargs| {
                    let id = match Lua::receiver_of(vm, nargs) {
                        mlua::Receiver::NotTable => {
                            return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                        }
                        mlua::Receiver::NoObject => {
                            return Err(mlua::Error::runtime(super::object::ERR_NO_OBJECT));
                        }
                        mlua::Receiver::Object(p) => p as u32,
                    };
                    if let Some(&h) = model.id_to_frame.get(&id) {
                        let cleared = model
                            .layout_inputs
                            .get_mut(&h)
                            .is_some_and(|input| input.anchors.clear());
                        if let Some(rec) = model.drag_authored.get_mut(&h) {
                            rec.0.clear();
                        }
                        if cleared {
                            model.touch_layout_frame(h);
                        }
                        Ok(0)
                    } else if let Some(&rh) = model.id_to_region.get(&id) {
                        super::region::layout::clear_points(model, rh);
                        Ok(0)
                    } else {
                        Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE))
                    }
                })?
            }
            "SetWidth" | "SetHeight" => {
                let is_width = name == "SetWidth";
                let usage_sig = if is_width {
                    "SetWidth(width)"
                } else {
                    "SetHeight(height)"
                };
                lua.create_app_function_mut::<Model, _>(name, move |model, vm, nargs| {
                    let id = match Lua::receiver_of(vm, nargs) {
                        mlua::Receiver::NotTable => {
                            return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                        }
                        mlua::Receiver::NoObject => {
                            return Err(mlua::Error::runtime(super::object::ERR_NO_OBJECT));
                        }
                        mlua::Receiver::Object(p) => p as u32,
                    };
                    let val_opt = vm.args(nargs).get(1).and_then(|&v| vm.tonumber(v));
                    if let Some(&h) = model.id_to_frame.get(&id) {
                        let Some(val) = val_opt else {
                            let who = model
                                .arena
                                .frame(h)
                                .and_then(|f| f.name.as_deref())
                                .unwrap_or("<unnamed>");
                            return Err(mlua::Error::runtime(format!("Usage: {who}:{usage_sig}")));
                        };
                        let len = crate::layout::Len::Script(val as f32);
                        let input = model.layout_inputs.entry(h).or_default();
                        let changed = if is_width {
                            let c = input.width.bits() != len.bits();
                            input.width = len;
                            c
                        } else {
                            let c = input.height.bits() != len.bits();
                            input.height = len;
                            c
                        };
                        if let Some(rec) = model.drag_authored.get_mut(&h) {
                            if is_width {
                                rec.1 = len;
                            } else {
                                rec.2 = len;
                            }
                        }
                        model.invalidate_frame(h, changed);
                        model.note_authored_size(h);
                        Ok(0)
                    } else if let Some(&rh) = model.id_to_region.get(&id) {
                        let Some(val) = val_opt else {
                            let who = model
                                .arena
                                .region(rh)
                                .and_then(|r| r.name.as_deref())
                                .unwrap_or("<unnamed>");
                            return Err(mlua::Error::runtime(format!("Usage: {who}:{usage_sig}")));
                        };
                        let len = crate::layout::Len::Script(val as f32);
                        let d = model.region_data.entry(rh).or_default();
                        let new = if is_width {
                            Some((len, d.size.map_or(crate::layout::Len::Script(0.0), |s| s.1)))
                        } else {
                            Some((d.size.map_or(crate::layout::Len::Script(0.0), |s| s.0), len))
                        };
                        let changed = !super::region::size_bits_eq(d.size, new);
                        d.size = new;
                        if changed {
                            model.touch_measure(rh);
                        }
                        model.invalidate_region(rh, changed);
                        Ok(0)
                    } else {
                        Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE))
                    }
                })?
            }
            "GetWidth" | "GetHeight" => {
                let is_width = name == "GetWidth";
                let on_frame_fb = on_frame.clone();
                let on_region_fb = on_region.clone();
                lua.create_fast_fallback::<Model, _, _>(
                    name,
                    move |model, vm, nargs| {
                        let id = match Lua::receiver_of(vm, nargs) {
                            mlua::Receiver::NotTable => {
                                return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                            }
                            mlua::Receiver::NoObject => {
                                return Err(mlua::Error::runtime(super::object::ERR_NO_OBJECT));
                            }
                            mlua::Receiver::Object(p) => p as u32,
                        };
                        if let Some(&h) = model.id_to_frame.get(&id) {
                            let units = model.layout_units();
                            let set = model
                                .layout_inputs
                                .get(&h)
                                .map_or(crate::layout::Len::Script(0.0), |i| {
                                    if is_width {
                                        i.width
                                    } else {
                                        i.height
                                    }
                                });
                            let stored = set.layout(units);
                            if stored != 0.0 {
                                vm.push(mlua::benilla_lua::Value::Num(units.load(stored)));
                                return Ok(Some(1));
                            }
                            if model.node_pending(id) {
                                return Ok(None);
                            }
                            super::UiScript::resolve_for_read(model, id);
                            let val = model.frame_rects.get(&h).map_or(0.0, |r| {
                                if is_width {
                                    units.span(r.left, r.right)
                                } else {
                                    units.span(r.bottom, r.top)
                                }
                            });
                            vm.push(mlua::benilla_lua::Value::Num(val));
                            Ok(Some(1))
                        } else if let Some(&rh) = model.id_to_region.get(&id) {
                            super::measure::ensure_measured_in(model, rh);
                            let units = model.layout_units();
                            let text = model
                                .arena
                                .region(rh)
                                .is_some_and(|r| matches!(r.kind, crate::widget::RegionKind::FontString));
                            let slot = super::region::virtual_slot(model, rh);
                            let stored = (if is_width { slot.0 } else { slot.1 }) as f32;
                            if stored != 0.0 || text {
                                vm.push(mlua::benilla_lua::Value::Num(units.load(stored)));
                                return Ok(Some(1));
                            }
                            if model.node_pending(id) {
                                return Ok(None);
                            }
                            super::UiScript::resolve_for_read(model, id);
                            let val = model.region_rects.get(&rh).map_or(0.0, |r| {
                                if is_width {
                                    units.span(r.left, r.right)
                                } else {
                                    units.span(r.bottom, r.top)
                                }
                            });
                            vm.push(mlua::benilla_lua::Value::Num(val));
                            Ok(Some(1))
                        } else {
                            Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE))
                        }
                    },
                    move |lua, args| {
                        let side = {
                            let Some(Value::Table(this)) = args.iter().next() else {
                                return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                            };
                            side_of(lua, this)?
                        };
                        match side {
                            Some(Side::Frame) => on_frame_fb(lua, args),
                            Some(Side::Region) => on_region_fb(lua, args),
                            None => Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE)),
                        }
                    },
                )?
            }
            "GetLeft" | "GetRight" | "GetTop" | "GetBottom" => {
                let pick: u8 = match name {
                    "GetLeft" => 0,
                    "GetRight" => 1,
                    "GetTop" => 2,
                    _ => 3,
                };
                let on_frame_fb = on_frame.clone();
                let on_region_fb = on_region.clone();
                lua.create_fast_fallback::<Model, _, _>(
                    name,
                    move |model, vm, nargs| {
                        let id = match Lua::receiver_of(vm, nargs) {
                            mlua::Receiver::NotTable => {
                                return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                            }
                            mlua::Receiver::NoObject => {
                                return Err(mlua::Error::runtime(super::object::ERR_NO_OBJECT));
                            }
                            mlua::Receiver::Object(p) => p as u32,
                        };
                        if let Some(&h) = model.id_to_frame.get(&id) {
                            if model.node_pending(id) {
                                return Ok(None);
                            }
                            super::UiScript::resolve_for_read(model, id);
                            let (units, s) =
                                (model.layout_units(), super::object::layout_scale(model, h));
                            match model.frame_rects.get(&h) {
                                Some(r) => {
                                    let e = match pick {
                                        0 => r.left,
                                        1 => r.right,
                                        2 => r.top,
                                        _ => r.bottom,
                                    };
                                    vm.push(mlua::benilla_lua::Value::Num(units.edge(e, s)));
                                }
                                None => vm.push(mlua::benilla_lua::Value::Nil),
                            }
                            Ok(Some(1))
                        } else if let Some(&rh) = model.id_to_region.get(&id) {
                            if model.node_pending(id) {
                                return Ok(None);
                            }
                            super::UiScript::resolve_for_read(model, id);
                            let (units, s) =
                                (model.layout_units(), super::region::layout::owner_scale(model, rh));
                            match model.region_rects.get(&rh) {
                                Some(r) => {
                                    let e = match pick {
                                        0 => r.left,
                                        1 => r.right,
                                        2 => r.top,
                                        _ => r.bottom,
                                    };
                                    vm.push(mlua::benilla_lua::Value::Num(units.edge(e, s)));
                                }
                                None => vm.push(mlua::benilla_lua::Value::Nil),
                            }
                            Ok(Some(1))
                        } else {
                            Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE))
                        }
                    },
                    move |lua, args| {
                        let side = {
                            let Some(Value::Table(this)) = args.iter().next() else {
                                return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                            };
                            side_of(lua, this)?
                        };
                        match side {
                            Some(Side::Frame) => on_frame_fb(lua, args),
                            Some(Side::Region) => on_region_fb(lua, args),
                            None => Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE)),
                        }
                    },
                )?
            }
            "GetCenter" => {
                let on_frame_fb = on_frame.clone();
                let on_region_fb = on_region.clone();
                lua.create_fast_fallback::<Model, _, _>(
                    "GetCenter",
                    move |model, vm, nargs| {
                        let id = match Lua::receiver_of(vm, nargs) {
                            mlua::Receiver::NotTable => {
                                return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                            }
                            mlua::Receiver::NoObject => {
                                return Err(mlua::Error::runtime(super::object::ERR_NO_OBJECT));
                            }
                            mlua::Receiver::Object(p) => p as u32,
                        };
                        if let Some(&h) = model.id_to_frame.get(&id) {
                            if model.node_pending(id) {
                                return Ok(None);
                            }
                            super::UiScript::resolve_for_read(model, id);
                            let (units, s) =
                                (model.layout_units(), super::object::layout_scale(model, h));
                            match model.frame_rects.get(&h) {
                                Some(r) => {
                                    vm.push(mlua::benilla_lua::Value::Num(
                                        units.center(r.left, r.right, s),
                                    ));
                                    vm.push(mlua::benilla_lua::Value::Num(
                                        units.center(r.bottom, r.top, s),
                                    ));
                                }
                                None => {
                                    vm.push(mlua::benilla_lua::Value::Nil);
                                    vm.push(mlua::benilla_lua::Value::Nil);
                                }
                            }
                            Ok(Some(2))
                        } else if let Some(&rh) = model.id_to_region.get(&id) {
                            if model.node_pending(id) {
                                return Ok(None);
                            }
                            super::UiScript::resolve_for_read(model, id);
                            let (units, s) =
                                (model.layout_units(), super::region::layout::owner_scale(model, rh));
                            match model.region_rects.get(&rh) {
                                Some(r) => {
                                    vm.push(mlua::benilla_lua::Value::Num(
                                        units.center(r.left, r.right, s),
                                    ));
                                    vm.push(mlua::benilla_lua::Value::Num(
                                        units.center(r.bottom, r.top, s),
                                    ));
                                }
                                None => {
                                    vm.push(mlua::benilla_lua::Value::Nil);
                                    vm.push(mlua::benilla_lua::Value::Nil);
                                }
                            }
                            Ok(Some(2))
                        } else {
                            Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE))
                        }
                    },
                    move |lua, args| {
                        let side = {
                            let Some(Value::Table(this)) = args.iter().next() else {
                                return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                            };
                            side_of(lua, this)?
                        };
                        match side {
                            Some(Side::Frame) => on_frame_fb(lua, args),
                            Some(Side::Region) => on_region_fb(lua, args),
                            None => Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE)),
                        }
                    },
                )?
            }
            _ => lua.create_function(move |lua, args: MultiValue| {
                // The receiver is argument 1, borrowed: a `Value::Table` clone would register a
                // second ref-thread reference on the hottest verbs.
                // The member prologue (`0x7a2030`'s, as every method's): no table, no object at
                // `[0]`, an object that is no widget, each its own line.
                let side = {
                    let Some(Value::Table(this)) = args.iter().next() else {
                        return Err(mlua::Error::runtime(super::object::ERR_NON_TABLE));
                    };
                    side_of(lua, this)?
                };
                match side {
                    Some(Side::Frame) => on_frame(lua, args),
                    Some(Side::Region) => on_region(lua, args),
                    None => Err(mlua::Error::runtime(super::object::ERR_WRONG_TYPE)),
                }
            })?,
        };
        frame.set(name, shared.clone())?;
        region.set(name, shared.clone())?;
        for leaf in &leaves {
            leaf.set(name, shared.clone())?;
        }
    }
    Ok(())
}
