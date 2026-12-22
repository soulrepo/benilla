//! The mark: every object the roots reach, found by one thread or by several. Which objects are
//! reached, and so the count, the weak entries dropped and the next threshold, is the same
//! however many threads look: 5.0's `mark` (`0x6f7690`) has no order anything can see.
//!
//! An addon heap is hundreds of megabytes of small tables, so the mark waits on memory more than
//! it computes: a table's record and its body are prefetched some tables ahead of their turn, and
//! a large heap is shared out between threads.

use std::sync::atomic::{AtomicU32, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::Mutex;

use super::*;

/// Hands out collection numbers for `Proto::gc_mark`: one no other collection, in any VM, has
/// used, as prototypes are shared by forks.
static EPOCH: AtomicU32 = AtomicU32::new(0);

/// The threads that mark a heap whose count is `bytes`. Starting them costs what marking a few
/// megabytes does, and past six they wait on the same memory.
pub(super) fn threads_for(bytes: usize) -> usize {
    const WORTH_SHARING: usize = 16 << 20;
    if bytes < WORTH_SHARING {
        return 1;
    }
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, 6)
    })
}

/// What the mark found, for the rest of the collection.
#[derive(Default)]
pub(super) struct Found {
    /// The marked tables, functions and prototypes in the collector's count.
    pub(super) bytes: usize,
    /// Their blocks.
    pub(super) tally: Tally,
    /// Marked tables with a weak mode, and the mode ([`weak_mode`]).
    pub(super) weak: Vec<(u32, u8)>,
    /// Empty entries whose collectable key was unmarked when passed, `(table, node)`: the key
    /// dies with its object.
    pub(super) empty_keys: Vec<(u32, u32)>,
}

impl Found {
    fn add(&mut self, o: Found) {
        self.bytes += o.bytes;
        self.tally.add(&o.tally);
        self.weak.extend(o.weak);
        self.empty_keys.extend(o.empty_keys);
    }
}

/// Where a mark starts.
pub(super) struct Roots<'a> {
    pub(super) values: &'a [Value],
    pub(super) upvals: &'a [u32],
    /// Prototypes and upvalue lists no closure holds but a running frame does.
    pub(super) code: &'a [(Rc<Proto>, Upvals)],
    pub(super) mode_key: StrRef,
}

/// An arena as the marking threads see it: objects none of them writes, states all of them do.
struct Space<'a, T> {
    items: &'a [T],
    state: &'a [AtomicU8],
}

impl<'a, T> Space<'a, T> {
    fn of(a: &'a mut Arena<T>) -> Space<'a, T> {
        let state: *mut [u8] = a.state.as_mut_slice();
        Space {
            items: &a.items,
            // SAFETY: an `AtomicU8` has a `u8`'s layout, and the exclusive borrow of the arena
            // makes these its only accesses for `'a`.
            state: unsafe { &*(state as *const [AtomicU8]) },
        }
    }

    /// Mark live object `i`: whether this call is the one that did. A handle to no live object,
    /// which an unwritten register may hold, marks nothing.
    #[inline(always)]
    fn claim<const SHARED: bool>(&self, i: u32) -> bool {
        match self.state.get(i as usize) {
            Some(s) if s.load(Relaxed) == LIVE => {
                if SHARED {
                    s.swap(MARKED, Relaxed) == LIVE
                } else {
                    s.store(MARKED, Relaxed);
                    true
                }
            }
            _ => false,
        }
    }

    fn is_marked(&self, i: u32) -> bool {
        self.state
            .get(i as usize)
            .is_some_and(|s| s.load(Relaxed) == MARKED)
    }
}

/// The heap under marking, and the work its threads share.
struct Graph<'a> {
    strs: Space<'a, StrObj>,
    tables: Space<'a, Table>,
    funcs: Space<'a, FuncObj>,
    upvals: Space<'a, UpvalObj>,
    users: Space<'a, UserObj>,
    mode_key: StrRef,
    epoch: u32,
    /// Marked tables and functions no thread has traversed, given up by a thread with plenty.
    spare: Mutex<Vec<(Vec<u32>, Vec<u32>)>>,
    /// `spare`'s length, read without its lock.
    spares: AtomicUsize,
    /// Threads with work of their own. Only these add to `spare`.
    busy: AtomicUsize,
    threads: usize,
}

// SAFETY: the threads read objects and write only atomics (the states, `Proto::gc_mark`) and
// what the mutex guards. They clone and drop no `Rc` and touch no `Cell` of a table, the two
// things here that are not for sharing.
unsafe impl Sync for Graph<'_> {}

/// One thread's share of a mark.
struct Marker<'g, 'a, const SHARED: bool> {
    g: &'g Graph<'a>,
    /// Marked and not yet traversed. A string is only marked and a userdata reaches only its
    /// metatable: neither waits here.
    tables: Vec<u32>,
    funcs: Vec<u32>,
    upvals: Vec<u32>,
    /// The weak modes of metatables lately seen, by handle: a widget heap has few.
    modes: [(u32, u8); 128],
    found: Found,
}

/// Tables between a table leaving the worklist, its record prefetched, and its traversal; half
/// way, its body is.
const AHEAD: usize = 16;
const NONE: u32 = u32::MAX;

/// Ask for the cache line at `p`, which need not be a valid address.
#[inline(always)]
fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a prefetch is a hint and never faults.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p as *const i8);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

/// Ask for the first lines of `v`; the hardware follows a longer one by itself.
#[inline(always)]
fn prefetch_slice<T>(v: &[T]) {
    let p = v.as_ptr() as *const u8;
    for at in (0..std::mem::size_of_val(v).min(256)).step_by(64) {
        prefetch(p.wrapping_add(at));
    }
}

impl Heap {
    /// Mark what `roots` reach, on `threads` threads.
    pub(super) fn mark(&mut self, roots: &Roots, threads: usize) -> Found {
        let g = Graph {
            strs: Space::of(&mut self.strs),
            tables: Space::of(&mut self.tables.arena),
            funcs: Space::of(&mut self.funcs),
            upvals: Space::of(&mut self.upvals),
            users: Space::of(&mut self.users),
            mode_key: roots.mode_key,
            epoch: EPOCH.fetch_add(1, Relaxed) + 1,
            spare: Mutex::new(Vec::new()),
            spares: AtomicUsize::new(0),
            busy: AtomicUsize::new(threads),
            threads,
        };
        if threads <= 1 {
            let mut m = Marker::<false>::new(&g);
            m.start(roots);
            m.run();
            return m.found;
        }
        let g = &g;
        std::thread::scope(|s| {
            let help: Vec<_> = (1..threads)
                .filter_map(|_| {
                    let help = std::thread::Builder::new()
                        .name("lua-mark".into())
                        .spawn_scoped(s, move || {
                            let mut m = Marker::<true>::new(g);
                            m.run();
                            m.found
                        });
                    if help.is_err() {
                        g.busy.fetch_sub(1, SeqCst);
                    }
                    help.ok()
                })
                .collect();
            let mut m = Marker::<true>::new(g);
            m.start(roots);
            m.run();
            let mut found = m.found;
            for h in help {
                match h.join() {
                    Ok(f) => found.add(f),
                    Err(p) => std::panic::resume_unwind(p),
                }
            }
            found
        })
    }
}

impl<'g, 'a, const SHARED: bool> Marker<'g, 'a, SHARED> {
    fn new(g: &'g Graph<'a>) -> Self {
        Marker {
            g,
            tables: Vec::with_capacity(1024),
            funcs: Vec::with_capacity(256),
            upvals: Vec::with_capacity(256),
            modes: [(NONE, 0); 128],
            found: Found::default(),
        }
    }

    fn start(&mut self, roots: &Roots) {
        for &v in roots.values {
            self.reach(v, false);
        }
        for &u in roots.upvals {
            self.reach_upval(u);
        }
        for (p, ups) in roots.code {
            self.proto(p);
            for &u in ups.iter() {
                self.reach_upval(u);
            }
        }
    }

    /// 5.0's `reallymarkobject`: mark `v`'s object. A `weak` value's is left alone unless it is a
    /// string, which 5.0 never takes for a weak one (`valismarked`, `0x6f79f0`).
    #[inline(always)]
    fn reach(&mut self, v: Value, weak: bool) {
        if !v.is_collectable() {
            return;
        }
        match v.unpack() {
            V::Str(s) => {
                if let Some(s) = self.g.strs.state.get(s.id as usize) {
                    if s.load(Relaxed) == LIVE {
                        s.store(MARKED, Relaxed);
                    }
                }
            }
            _ if weak => {}
            V::Table(t) => self.reach_table(t),
            V::Func(f) => self.reach_func(f),
            V::User(u) => self.reach_user(u),
            _ => {}
        }
    }

    #[inline(always)]
    fn reach_table(&mut self, t: TableRef) {
        if self.g.tables.claim::<SHARED>(t.0) {
            self.tables.push(t.0);
        }
    }

    #[inline(always)]
    fn reach_user(&mut self, u: UserRef) {
        if !self.g.users.claim::<SHARED>(u.0) {
            return;
        }
        if let Some(m) = self.g.users.items[u.0 as usize].meta {
            self.reach_table(m);
        }
    }

    #[inline(always)]
    fn reach_func(&mut self, f: FuncRef) {
        if self.g.funcs.claim::<SHARED>(f.0) {
            prefetch(&self.g.funcs.items[f.0 as usize]);
            self.funcs.push(f.0);
        }
    }

    #[inline(always)]
    fn reach_upval(&mut self, u: u32) {
        if self.g.upvals.claim::<SHARED>(u) {
            prefetch(&self.g.upvals.items[u as usize]);
            self.upvals.push(u);
        }
    }

    /// Traverse until no thread has anything left.
    fn run(&mut self) {
        // The tables on their way from the worklist to their traversal, the oldest at `at`.
        let mut ahead = [NONE; AHEAD];
        let mut at = 0;
        let mut waiting = 0;
        loop {
            while let Some(u) = self.upvals.pop() {
                if let UpvalObj::Closed(v) = self.g.upvals.items[u as usize] {
                    self.reach(v, false);
                }
            }
            if !self.funcs.is_empty() {
                self.some_funcs();
                if SHARED {
                    self.give_spare();
                }
                continue;
            }
            let next = self.tables.pop().unwrap_or(NONE);
            if next != NONE {
                waiting += 1;
                let t: *const Table = &self.g.tables.items[next as usize];
                prefetch(t);
                prefetch((t as *const u8).wrapping_add(64));
            } else if waiting == 0 {
                if SHARED && self.take_spare() {
                    continue;
                }
                return;
            }
            let ready = std::mem::replace(&mut ahead[at], next);
            let half = ahead[(at + AHEAD / 2) % AHEAD];
            at = (at + 1) % AHEAD;
            if half != NONE {
                let t = &self.g.tables.items[half as usize];
                prefetch_slice(&t.array);
                prefetch_slice(&t.node);
            }
            if ready != NONE {
                waiting -= 1;
                self.table(ready);
                if SHARED {
                    self.give_spare();
                }
            }
        }
    }

    /// Give threads with nothing to do the older half of long worklists: what was reached first,
    /// which leads to the most.
    #[inline(always)]
    fn give_spare(&mut self) {
        const PLENTY: usize = 64;
        let g = self.g;
        if self.tables.len() + self.funcs.len() < PLENTY {
            return;
        }
        let idle = g.threads.saturating_sub(g.busy.load(Relaxed));
        if idle == 0 || g.spares.load(Relaxed) >= idle {
            return;
        }
        let mut spare = g.spare.lock().unwrap_or_else(|e| e.into_inner());
        for i in (1..=idle).rev() {
            // The same share of what is left to each, and half to this thread.
            let part = |v: &mut Vec<u32>| v.drain(..v.len() / (idle + i)).collect();
            spare.push((part(&mut self.tables), part(&mut self.funcs)));
        }
        g.spares.store(spare.len(), SeqCst);
    }

    /// Wait for spare work and take some: false when every thread waits, which ends the mark.
    #[cold]
    fn take_spare(&mut self) -> bool {
        let g = self.g;
        g.busy.fetch_sub(1, SeqCst);
        let mut spins = 0u32;
        loop {
            if g.spares.load(SeqCst) != 0 {
                // Busy before the work leaves `spare`: a thread that finds none busy and none
                // spare may go home.
                g.busy.fetch_add(1, SeqCst);
                let mut spare = g.spare.lock().unwrap_or_else(|e| e.into_inner());
                let got = spare.pop();
                g.spares.store(spare.len(), SeqCst);
                drop(spare);
                if let Some((tables, funcs)) = got {
                    self.tables.extend(tables);
                    self.funcs.extend(funcs);
                    return true;
                }
                g.busy.fetch_sub(1, SeqCst);
            } else if g.busy.load(SeqCst) == 0 && g.spares.load(SeqCst) == 0 {
                return false;
            }
            spins += 1;
            if spins < 1000 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// 5.0's `traversetable` (`0x6f7590`).
    #[inline]
    fn table(&mut self, id: u32) {
        let g = self.g;
        let t = &g.tables.items[id as usize];
        self.found.bytes += t.bytes();
        // Every table's record is 0x20 bytes (`luaH_new`, `0x6fa500`).
        self.found.tally.count_size(0x20);
        self.found.tally.count(t.array_block);
        if t.lsizenode != 0 {
            self.found.tally.count_size(40 * t.node_count());
        }
        let weak = match t.meta {
            Some(m) => {
                self.reach_table(m);
                self.weak_mode(m)
            }
            None => 0,
        };
        let (wk, wv) = (weak & 1 != 0, weak & 2 != 0);
        if weak != 0 {
            self.found.weak.push((id, weak));
        }
        for &v in &t.array {
            self.reach(v, wv);
        }
        if t.lsizenode == 0 {
            return;
        }
        for (i, n) in t.node.iter().enumerate() {
            if !n.val.is_nil() {
                self.reach(n.key, wk);
                self.reach(n.val, wv);
                continue;
            }
            let V::Str(s) = n.key.unpack() else {
                if !n.dead && n.key.is_collectable() {
                    self.found.empty_keys.push((id, i as u32));
                }
                continue;
            };
            if wk {
                // `cleartablekeys`' `valismarked` marks every string key (`0x6f79f0`).
                self.reach(n.key, true);
            } else if !n.dead && !g.strs.is_marked(s.id) {
                // `traversetable` passes an empty entry by (`0x6f76be`) and leaves its key as it
                // is: found again while its object lives, which only the end of the marking
                // settles.
                self.found.empty_keys.push((id, i as u32));
            }
        }
    }

    /// `__mode` of a metatable: bit 0 weak keys, bit 1 weak values.
    #[inline]
    fn weak_mode(&mut self, m: TableRef) -> u8 {
        let g = self.g;
        let slot = m.0 as usize % self.modes.len();
        if self.modes[slot].0 != m.0 {
            let mode = match g.tables.items[m.0 as usize]
                .get(Value::Str(g.mode_key))
                .unpack()
            {
                V::Str(s) => {
                    let s = g.strs.items[s.id as usize].bytes();
                    (s.contains(&b'k') as u8) | ((s.contains(&b'v') as u8) << 1)
                }
                _ => 0,
            };
            self.modes[slot] = (m.0, mode);
        }
        self.modes[slot].1
    }

    /// Traverse a few of the functions waiting, once their upvalue lists and prototypes are asked
    /// for.
    fn some_funcs(&mut self) {
        let mut few = [0; 8];
        let n = self.funcs.len().min(few.len());
        few[..n].copy_from_slice(&self.funcs[self.funcs.len() - n..]);
        self.funcs.truncate(self.funcs.len() - n);
        for &f in &few[..n] {
            if let FuncObj::Lua(l) = &self.g.funcs.items[f as usize] {
                prefetch(l.upvals.as_ptr());
                prefetch(&l.proto.gc_mark);
            }
        }
        for &f in &few[..n] {
            self.func(f);
        }
    }

    /// 5.0's `traverseclosure`.
    fn func(&mut self, id: u32) {
        let g = self.g;
        let f = &g.funcs.items[id as usize];
        let size = func_bytes(f);
        self.found.bytes += size;
        self.found.tally.count_size(size);
        match f {
            FuncObj::Lua(LuaFunc {
                proto, upvals, env, ..
            }) => {
                self.reach_table(*env);
                for &u in upvals.iter() {
                    self.reach_upval(u);
                }
                self.proto(proto);
            }
            FuncObj::Native { upvals, env, .. } => {
                self.reach_table(*env);
                for &v in upvals {
                    self.reach(v, false);
                }
            }
        }
    }

    /// 5.0's `traverseproto`, once a collection: the constants and names of `p` and of every
    /// prototype nested in it.
    fn proto(&mut self, p: &Proto) {
        let epoch = self.g.epoch;
        if p.gc_mark.0.load(Relaxed) == epoch || p.gc_mark.0.swap(epoch, Relaxed) == epoch {
            return;
        }
        self.found.bytes += p.bytes();
        self.found.tally.count_size(crate::proto::PROTO_BYTES);
        for (elem, count) in p.vectors() {
            self.found
                .tally
                .count(crate::pools::vector_block(elem, count));
        }
        for &v in p.consts.iter().chain(p.names.iter()) {
            self.reach(v, false);
        }
        for q in &p.protos {
            self.proto(q);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Everything a collection leaves that later code can tell apart: the count and the pools,
    /// each arena's slots and the order it hands them out, and every live table's entries.
    fn state_of(h: &mut Heap) -> String {
        fn slots<T>(a: &Arena<T>) -> (u32, &[u32], &[u8]) {
            (a.used, &a.free, &a.state)
        }
        let count = h.bytes();
        // Every live string is found where it is, and no dead one is.
        for i in 0..h.strs.used {
            let s = h.strs.items[i as usize].clone();
            let mask = h.strt.len() - 1;
            let mut b = strt_home(s.hash, mask);
            while h.strt[b] != STRT_EMPTY && h.strt[b] != strt_entry(s.hash, i) {
                b = (b + 1) & mask;
            }
            assert_eq!(h.strt[b] != STRT_EMPTY, h.strs.is_live(i), "string {i}");
        }
        let taken = h.strt.iter().filter(|&&e| e != STRT_EMPTY).count();
        assert_eq!(taken, h.strs.live());
        let tables: Vec<_> = h
            .tables
            .iter_live()
            .map(|(i, t)| (i, &t.array, &t.node, t.meta))
            .collect();
        format!(
            "{count} {:?} {:?} {:?} {:?} {:?} {:?} {tables:?}",
            h.pools(),
            slots(&h.strs),
            slots(&h.tables),
            slots(&h.funcs),
            slots(&h.upvals),
            slots(&h.users),
        )
    }

    /// A collection leaves the same heap however many threads mark it. Each round makes chains,
    /// wide tables, closures and weak tables, links them at random and drops some, so slots are
    /// freed, taken and freed again.
    #[test]
    fn a_collection_leaves_the_same_heap_on_any_number_of_threads() {
        let mut vm = crate::new_state();
        vm.exec(
            br#"
            local seed = 7
            local function rnd(n) seed = math.mod(seed * 16807, 2147483647) return math.mod(seed, n) + 1 end
            local modes = {{__mode = "k"}, {__mode = "v"}, {__mode = "kv"}, {}}
            kept = {}
            function round()
              local made = {}
              for i = 1, 20000 do
                local t = {i, "string number " .. rnd(1e6)}
                if rnd(8) == 1 then setmetatable(t, modes[rnd(4)]) end
                local o = made[rnd(math.min(i, 40000))] or t
                local k = rnd(6)
                if k == 1 then t.next = made[i - 1]
                elseif k == 2 then t.f = function() return o end
                elseif k == 3 then t[o] = "by table"
                elseif k == 4 then o[t] = {t}
                elseif k == 5 then t["gone " .. i] = i t["gone " .. i] = nil t[o] = 1 t[o] = nil
                else o["at " .. i] = t end
                made[i] = t
                if rnd(100) == 1 then kept[rnd(200)] = t end
              end
            end"#,
            b"=t",
        )
        .unwrap();
        let mode_key = vm.heap.intern(b"__mode");
        for round in 0..4 {
            vm.set_gc_threshold(0x3f_ffff);
            vm.exec(b"round()", b"=r").unwrap();
            let values = [Value::Table(vm.globals), Value::Table(vm.registry)];
            let roots = Roots {
                values: &values,
                upvals: &[],
                code: &[],
                mode_key,
            };
            let after = |threads| {
                let mut h = vm.heap.clone();
                h.collect_on(threads, &roots, &[]);
                state_of(&mut h)
            };
            let one = after(1);
            for threads in [2, 3, 6, 16] {
                assert!(after(threads) == one, "round {round}, {threads} threads");
            }
            vm.full_gc();
        }
    }
}
