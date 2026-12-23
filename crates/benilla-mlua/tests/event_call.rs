//! [`mlua::Lua::event_call`]: what it resolved once follows the registry when it changes.

use benilla_mlua as mlua;
use mlua::{Function, Lua, Table, UpdateCall, Value};

fn tables(lua: &Lua, body: &str) -> Table {
    let per = lua.create_table().unwrap();
    per.set("OnEvent", lua.load(body).eval::<Function>().unwrap())
        .unwrap();
    let scripts = lua.create_table().unwrap();
    scripts.set(7, per).unwrap();
    scripts
}

#[test]
fn an_event_call_follows_a_replaced_scripts_table() {
    let lua = Lua::new();
    let wrappers = lua.create_table().unwrap();
    wrappers.set(7, lua.create_table().unwrap()).unwrap();
    lua.set_named_registry_value("w", wrappers).unwrap();
    lua.set_named_registry_value("s", tables(&lua, "return function() out = 'a' .. arg1 end"))
        .unwrap();
    let args = [Value::String(lua.create_string("x").unwrap())];
    let mut call = lua.event_call("s", "w", "e", &args);
    assert_eq!(call.call(7).unwrap(), UpdateCall::Called);
    assert_eq!(lua.globals().get::<String>("out").unwrap(), "ax");
    assert_eq!(call.call(8).unwrap(), UpdateCall::NoHandler);
    assert_eq!(
        lua.globals().get::<Value>("arg1").unwrap().type_name(),
        "nil"
    );

    lua.set_named_registry_value("s", tables(&lua, "return function() out = 'b' .. arg1 end"))
        .unwrap();
    assert_eq!(call.call(7).unwrap(), UpdateCall::Called);
    assert_eq!(lua.globals().get::<String>("out").unwrap(), "bx");

    lua.set_named_registry_value("w", lua.create_table().unwrap())
        .unwrap();
    assert_eq!(call.call(7).unwrap(), UpdateCall::NoWrapper);
}
