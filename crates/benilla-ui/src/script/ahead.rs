//! Script files compiled ahead of the load that runs them, on threads of their own. The load
//! still reads each file where it always did and takes a compiled chunk only when it is of those
//! very bytes under that name; one not ready, not planned or not compiling it compiles itself.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use mlua::Detached;

/// The compiler recurses with the source's nesting, as deep as on the main thread.
const STACK: usize = 8 << 20;

/// The most threads that compile at once: more than this outrun the load either way.
const WORKERS: usize = 6;

/// The files one UI load is about to run. Dropped, it stops the threads.
pub struct Ahead(Arc<Shared>);

/// What the planning thread hands files to, in the order the load will run them.
pub struct Plan(Arc<Shared>);

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    /// A file was queued, or none will be any more.
    queued: Condvar,
    /// A chunk was compiled.
    compiled: Condvar,
}

/// A file's chunk name and its length: an addon's two saved variables files share a name.
type Key = (Vec<u8>, usize);

#[derive(Default)]
struct State {
    queue: VecDeque<Key>,
    slots: HashMap<Key, Slot>,
    /// What the load has asked for: it needs none of it again.
    asked: HashSet<Key>,
    /// No file will be queued any more.
    closed: bool,
}

enum Slot {
    /// The source, in the queue.
    Queued(Vec<u8>),
    Compiling,
    /// The source and what it compiled to, `None` for one that does not compile.
    Done(Vec<u8>, Option<Detached>),
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn close(&self) {
        self.lock().closed = true;
        self.queued.notify_all();
    }

    fn work(&self) {
        let mut state = self.lock();
        loop {
            let Some(key) = state.queue.pop_front() else {
                if state.closed {
                    return;
                }
                state = self
                    .queued
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
                continue;
            };
            let Some(slot) = state.slots.get_mut(&key) else {
                continue; // the load took it
            };
            let Slot::Queued(src) = std::mem::replace(slot, Slot::Compiling) else {
                unreachable!("a file is queued once");
            };
            drop(state);
            // A compiler bug panics where the chunk is needed, on the load's own thread.
            let made =
                std::panic::catch_unwind(|| mlua::compile_ahead(&src, &key.0)).unwrap_or_default();
            state = self.lock();
            state.slots.insert(key, Slot::Done(src, made));
            self.compiled.notify_all();
        }
    }
}

impl Plan {
    /// A file the load will run, its bytes as the compiler takes them ([`crate::source::chunk`]).
    pub fn file(&self, name: &str, chunk: &[u8]) {
        let mut state = self.0.lock();
        let key = (name.as_bytes().to_vec(), chunk.len());
        if state.closed || state.asked.contains(&key) || state.slots.contains_key(&key) {
            return;
        }
        state
            .slots
            .insert(key.clone(), Slot::Queued(chunk.to_vec()));
        state.queue.push_back(key);
        self.0.queued.notify_one();
    }

    /// Whether the load has ended and nothing more is wanted.
    pub fn is_over(&self) -> bool {
        self.0.lock().closed
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        self.0.close();
    }
}

impl Ahead {
    /// Run `plan` on a thread of its own, compiling what it lists as it lists it.
    pub fn start(plan: impl FnOnce(&Plan) + Send + 'static) -> Ahead {
        let shared = Arc::new(Shared::default());
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let workers = (cores / 2).min(WORKERS);
        if workers == 0 {
            return Ahead(shared);
        }
        let spawn = |name: &str, run: Box<dyn FnOnce() + Send>| {
            // A thread the system refuses leaves its work to the load.
            let _ = std::thread::Builder::new()
                .name(name.to_owned())
                .stack_size(STACK)
                .spawn(run);
        };
        let planning = Plan(shared.clone());
        spawn("lua-ahead-plan", Box::new(move || plan(&planning)));
        for _ in 0..workers {
            let shared = shared.clone();
            spawn("lua-ahead", Box::new(move || shared.work()));
        }
        Ahead(shared)
    }

    /// The chunk `name` compiled from exactly `src`, or `None` for the caller to compile. Waits
    /// only for a compile already running.
    pub(crate) fn take(&self, name: &[u8], src: &[u8]) -> Option<Detached> {
        let mut state = self.0.lock();
        let key = (name.to_vec(), src.len());
        if !state.asked.insert(key.clone()) {
            return None;
        }
        while matches!(state.slots.get(&key), Some(Slot::Compiling)) {
            state = self
                .0
                .compiled
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        match state.slots.remove(&key) {
            Some(Slot::Done(of, made)) if of == src => made,
            _ => None,
        }
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        let left = {
            let mut state = self.0.lock();
            state.queue.clear();
            std::mem::take(&mut state.slots)
        };
        self.0.close();
        if !left.is_empty() {
            let _ = std::thread::Builder::new().spawn(move || drop(left));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::script::UiScript;

    /// Wait until every planned file is compiled.
    fn settle(ahead: &Ahead) {
        let mut state = ahead.0.lock();
        while !state.closed || state.slots.values().any(|s| !matches!(s, Slot::Done(..))) {
            state = ahead
                .0
                .compiled
                .wait_timeout(state, std::time::Duration::from_millis(5))
                .unwrap()
                .0;
        }
    }

    #[test]
    fn a_chunk_is_taken_once_and_only_for_its_own_bytes() {
        let ahead = Ahead::start(|plan| {
            plan.file("@a", b"A = 1");
            plan.file("@b", b"B = 1");
            plan.file("@b", b"BB = 2");
            plan.file("@bad", b"= =");
        });
        settle(&ahead);
        assert!(ahead.take(b"@a", b"A = 1").is_some());
        assert!(ahead.take(b"@a", b"A = 1").is_none(), "taken");
        assert!(ahead.take(b"@b", b"B = 2").is_none(), "the file changed");
        assert!(ahead.take(b"@b", b"BB = 2").is_some(), "its namesake");
        assert!(
            ahead.take(b"@bad", b"= =").is_none(),
            "its error is the VM's"
        );
        assert!(ahead.take(b"@other", b"").is_none(), "never planned");
    }

    #[test]
    fn a_load_runs_the_same_with_and_without() {
        let files: Vec<(String, String)> = (0..60)
            .map(|i| match i {
                7 => ("@seven".into(), "error('at seven')".into()),
                9 => ("@nine".into(), "x = = 1".into()),
                _ => (
                    format!("@f{i}"),
                    format!("LOG = (LOG or '') .. '{i},' function f{i}() return LOG, 'k{i}' end"),
                ),
            })
            .collect();
        let run = |ahead: bool| {
            let s = UiScript::new().unwrap();
            if ahead {
                let files = files.clone();
                s.set_ahead(Some(Ahead::start(move |plan| {
                    for (name, src) in &files {
                        plan.file(name, src.as_bytes());
                    }
                })));
            }
            let said: Vec<String> = files
                .iter()
                .map(
                    |(name, src)| match s.run_chunk_named(src.as_bytes(), name) {
                        Ok(()) => String::new(),
                        Err(e) => e.to_string(),
                    },
                )
                .collect();
            s.set_ahead(None);
            let log = s.eval::<String>("return LOG").unwrap();
            (said, log, s.eval::<f64>("return gcinfo()").unwrap())
        };
        assert_eq!(run(true), run(false));
    }

    /// Every way the load can meet a file: before it is planned, queued, compiling, compiled.
    #[test]
    fn racing_the_threads_neither_hangs_nor_loses_a_file() {
        for round in 0..40u64 {
            let ahead = Ahead::start(move |plan| {
                for i in 0..200 {
                    plan.file(&format!("@{i}"), format!("return {i}, 'x{i}'").as_bytes());
                }
            });
            std::thread::sleep(std::time::Duration::from_micros(round * 20));
            for i in 0..200 {
                ahead.take(
                    format!("@{i}").as_bytes(),
                    format!("return {i}, 'x{i}'").as_bytes(),
                );
            }
            assert!(ahead.0.lock().slots.is_empty());
        }
    }
}
