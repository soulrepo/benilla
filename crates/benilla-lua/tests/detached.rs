//! A chunk compiled on another thread and attached is the chunk compiled in place.

use benilla_lua::value::V;
use benilla_lua::{Detached, Value, Vm};

const SOURCES: &[(&str, &str)] = &[
    ("@a.lua", "local a, b = 'one', \"two\" A = { one = a, [b] = 2, 'three', nil, 1e3 } function A.f(x, ...) local n = 0 for i = 1, x do n = n + i end return function() a = a .. 'one' return a, n, arg.n end end"),
    ("@b.lua", "function A:g() return self.one, 'not enough memory' end function A:g() return 'three' end local function h() return h, 'one' end B = h"),
    ("@a.lua", "C = A.f(3, 'x') D, E, F = C() G = A:g()"),
    ("@bad.lua", "local fresh = 'never seen' x = = 1"),
    ("@c.lua", ""),
    ("=named\0tail", "H = 'a\\0b' .. '\\255'"),
];

fn proto(vm: &Vm, f: Value) -> String {
    match f.unpack() {
        V::Func(r) => match vm.heap.func(r) {
            benilla_lua::heap::FuncObj::Lua(l) => format!("{:?}", l.proto()),
            _ => panic!("a native"),
        },
        v => panic!("{v:?}"),
    }
}

#[test]
fn attached_from_another_thread_is_compiled_in_place() {
    let ahead: Vec<Option<Detached>> = std::thread::spawn(|| {
        SOURCES
            .iter()
            .map(|(n, s)| Detached::compile(s.as_bytes(), n.as_bytes()))
            .collect()
    })
    .join()
    .unwrap();
    let (mut a, mut b) = (benilla_lua::new_state(), benilla_lua::new_state());
    for ((name, src), ahead) in SOURCES.iter().zip(ahead) {
        let here = a.load(src.as_bytes(), name.as_bytes());
        let there = match ahead {
            Some(d) => b.load_detached(d),
            None => b.load(src.as_bytes(), name.as_bytes()),
        };
        match (here, there) {
            (Ok(x), Ok(y)) => {
                assert_eq!(proto(&a, x), proto(&b, y), "{name}");
                let x = a
                    .pcall_value(x, &[], -1)
                    .map(|_| ())
                    .map_err(|e| a.display(e));
                let y = b
                    .pcall_value(y, &[], -1)
                    .map(|_| ())
                    .map_err(|e| b.display(e));
                assert_eq!(x, y);
                assert_eq!(x, Ok(()));
            }
            (Err(x), Err(y)) => assert_eq!(x.0, y.0),
            _ => panic!("{name}: one compiled, one did not"),
        }
        assert_eq!(a.heap.bytes(), b.heap.bytes(), "{name}");
        assert_eq!(a.heap.counts(), b.heap.counts(), "{name}");
    }
    for vm in [&mut a, &mut b] {
        let v = vm
            .exec(b"return D .. E .. F .. G", b"=t")
            .map_err(|_| ())
            .unwrap();
        assert_eq!(vm.display(v[0]), "oneone61three");
        vm.full_gc();
    }
    assert_eq!(a.heap.bytes(), b.heap.bytes());
    assert_eq!(a.heap.threshold(), b.heap.threshold());
}
