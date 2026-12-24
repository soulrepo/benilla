//! A chunk compiled away from the VM that runs it: on any thread, against a heap of its own, then
//! attached to the VM. What attaching leaves is what compiling in place leaves: the same strings
//! interned in the same order, the same prototypes, the same bytes counted.

use std::rc::Rc;

use crate::heap::Heap;
use crate::proto::Proto;
use crate::value::Value;

/// A compiled chunk no VM holds yet: its string constants are indices into its own list.
pub struct Detached {
    proto: Rc<Proto>,
    /// The bytes of every string the compiler interned, in the order it first met them.
    bytes: Vec<u8>,
    /// Where each string ends in `bytes`.
    ends: Vec<usize>,
}

// SAFETY: the only fields that are not `Send` on their own are the `Rc`s inside `proto`: nested
// prototypes, names, keys. `Detached::compile` makes them all and drops the compiler and the heap
// it ran against, the only others that held one, so every count belongs to this value and moves
// with it. The `Cell`s in the keys are reached through those `Rc`s alone.
unsafe impl Send for Detached {}

impl Detached {
    /// Compile `src` as [`crate::vm::Vm::load`] would, touching no VM. `None` for a chunk that
    /// does not compile, whose error is the VM's to make.
    pub fn compile(src: &[u8], chunkname: &[u8]) -> Option<Detached> {
        let mut heap = Heap::default();
        let proto = crate::compile::compile(src, chunkname, &mut heap).ok()?;
        if heap.oom {
            return None;
        }
        let (mut bytes, mut ends) = (Vec::new(), Vec::new());
        for s in heap.strings_ever() {
            bytes.extend_from_slice(s);
            ends.push(bytes.len());
        }
        Some(Detached { proto, bytes, ends })
    }

    /// The chunk's prototype over `heap`, as a compile against it makes it.
    pub(crate) fn attach(mut self, heap: &mut Heap) -> Rc<Proto> {
        let mut start = 0;
        let strings: Vec<Value> = self
            .ends
            .iter()
            .map(|&end| {
                let s = heap.str_value(&self.bytes[start..end]);
                start = end;
                s
            })
            .collect();
        rebase(&mut self.proto, &strings, heap);
        self.proto
    }
}

/// Point `p` and every prototype nested in it at `heap`'s strings and source.
fn rebase(p: &mut Rc<Proto>, strings: &[Value], heap: &mut Heap) {
    let p = Rc::get_mut(p).expect("a detached prototype has one owner");
    for q in &mut p.protos {
        rebase(q, strings, heap);
    }
    for v in p.consts.iter_mut().chain(p.names.iter_mut()) {
        if let Some(s) = v.as_str() {
            *v = strings[s.id as usize];
        }
    }
    p.source_id = heap.source_id(&p.source);
}
