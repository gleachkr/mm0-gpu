//! Reference CPU checker: a port of mm0-c's `verifier.c` in which each
//! statement is checked independently of the others. A statement reads only
//! the (immutable) tables plus the counts of sorts/terms/theorems declared
//! before it, so statements can be checked in any order, on any thread.
//!
//! Not checked here: agreement with the `.mm0` specification file.

use crate::ensure;
use crate::mmb::*;

const T_EXPR: u32 = 0;
const T_PROOF: u32 = 1;
const T_CONV: u32 = 2;
const T_COCONV: u32 = 3;

const VAR: u32 = u32::MAX;
const SAVED: u32 = 1 << 31;

/// The four encodings of each command: no operand, or one of 1, 2 or 4 bytes.
macro_rules! sized {
    ($($op:ident: $a:ident $b:ident $c:ident $d:ident;)*) => {
        $(const $a: u8 = $op; const $b: u8 = $op | 0x40; const $c: u8 = $op | 0x80; const $d: u8 = $op | 0xC0;)*
    };
}
sized! {
    P_END: END_0 END_1 END_2 END_4;
    U_REF: U_REF_0 U_REF_1 U_REF_2 U_REF_4;
    U_TERM: U_TERM_0 U_TERM_1 U_TERM_2 U_TERM_4;
    U_TERM_SAVE: U_TERM_SAVE_0 U_TERM_SAVE_1 U_TERM_SAVE_2 U_TERM_SAVE_4;
    U_DUMMY: U_DUMMY_0 U_DUMMY_1 U_DUMMY_2 U_DUMMY_4;
    U_HYP: U_HYP_0 U_HYP_1 U_HYP_2 U_HYP_4;
}
const CMD_SIZE: [usize; 4] = [1, 2, 3, 5];
const CMD_MASK: [u32; 4] = [0, 0xFF, 0xFFFF, !0];

/// The operand of the command at `c`, of 1, 2 or 4 bytes.
/// SAFETY: that many bytes after `c` must be readable.
#[inline(always)]
unsafe fn rd1(c: *const u8) -> u32 {
    unsafe { *c.add(1) as u32 }
}
#[inline(always)]
unsafe fn rd2(c: *const u8) -> u32 {
    unsafe { u16::from_le((c.add(1) as *const u16).read_unaligned()) as u32 }
}
#[inline(always)]
unsafe fn rd4(c: *const u8) -> u32 {
    unsafe { u32::from_le((c.add(1) as *const u32).read_unaligned()) }
}

/// Words in a node before its arguments.
const HDR: usize = 2;

#[derive(Clone, Copy, PartialEq)]
enum UMode {
    Def,
    Thm,
    ThmEnd,
}

#[derive(Default)]
pub struct Checker {
    /// The expression store, laid out as in mm0-c: a node is the run of words
    /// `[type, head | nargs << 32, arg 0, .., arg n-1]`, where `head` is the
    /// term id or `VAR`, and is named by the index of its first word. Keeping
    /// the arguments beside the header means the unifier reads one place per
    /// node. The nodes are `store[..slen]`; the rest is spare room.
    store: Vec<u64>,
    slen: usize,
    convs: Vec<(u32, u32)>,
    stack: Vec<u32>,
    heap: Vec<u32>,
    hstack: Vec<u32>,
    /// Buffer for the unify stack; `run_unify` keeps the depth itself.
    ustack: Vec<u32>,
    uheap: Vec<u32>,
    deps: Vec<u64>,
    next_bv: u64,
    pub uses_sorry: bool,
}

#[inline(always)]
fn sorts_compatible(from: u64, to: u64) -> bool {
    let diff = from ^ to;
    (diff & TYPE_UPPER_MASK) == 0
        || ((diff & !TYPE_BOUND_MASK & TYPE_UPPER_MASK) == 0 && (from & TYPE_BOUND_MASK) != 0)
}

#[inline(always)]
fn as_type(v: u32, ty: u32) -> Res<u32> {
    ensure!("bad stack slot", v & 3 == ty);
    Ok(v >> 2)
}

/// The head and arguments of the term node at `e`.
#[inline(always)]
fn term_at(store: &[u64], e: u32) -> Res<(u32, &[u64])> {
    let s = &store[e as usize..];
    let (head, na) = (s[1] as u32, (s[1] >> 32) as usize);
    ensure!("store type error", head != VAR);
    Ok((head, &s[HDR..HDR + na]))
}

impl Checker {
    #[inline(always)]
    fn pop(&mut self) -> Res<u32> {
        self.stack.pop().ok_or("stack underflow")
    }

    /// The type of the node at `e`.
    #[inline(always)]
    fn ty(&self, e: u32) -> u64 {
        self.store[e as usize]
    }

    /// Room for a node with `na` arguments at the end of the store.
    #[inline(always)]
    fn alloc(&mut self, na: usize) -> Res<usize> {
        let e = self.slen;
        // (node names carry a two-bit tag on the stack)
        ensure!("store overflow", e < (1 << 30) - HDR - na);
        if e + HDR + na > self.store.len() {
            self.store.resize(2 * (e + HDR + na), 0);
        }
        self.slen = e + HDR + na;
        Ok(e)
    }

    #[inline(always)]
    fn alloc_var(&mut self, ty: u64) -> Res<u32> {
        let e = self.alloc(0)?;
        self.store[e] = ty;
        self.store[e + 1] = VAR as u64;
        Ok(e as u32)
    }

    fn load_args(&mut self, m: &Mmb, st: &Stmt, p_args: usize, n: usize) -> Res<()> {
        self.heap.clear();
        self.next_bv = 1;
        for i in 0..n {
            let ty = rd64(m.d, p_args + 8 * i);
            let vars = ty & TYPE_DEPS_MASK;
            let sort = ((ty >> 56) & 0x7F) as u8;
            ensure!("bad binder sort", sort < st.n_sorts);
            if ty & TYPE_BOUND_MASK != 0 {
                ensure!("bound variable in strict sort", m.sorts[sort as usize] & SORT_STRICT == 0);
                ensure!("bad binder deps", vars == self.next_bv);
                self.next_bv *= 2;
            } else {
                ensure!("bad binder deps", vars & !(self.next_bv - 1) == 0);
            }
            let e = self.alloc_var(ty)?;
            self.heap.push(e << 2 | T_EXPR);
        }
        Ok(())
    }

    // SAFETY, for the unchecked reads and writes in `run_unify`:
    // - Every node name that reaches the unify stack comes from the main
    //   stack, the hypothesis stack, the unify heap or the arguments of a
    //   stored node. All of those were returned by `alloc` while checking the
    //   current statement, so each is the index of a complete node (header
    //   and arguments) inside `self.store[..self.slen]`.
    // - `us` points at `cap` initialised words; `top <= cap` holds throughout,
    //   and room is made before every push.
    // - A command is read only after `p <= last`, which leaves the
    //   `CMD_MAX_SIZE` bytes at `p` inside the file.
    fn run_unify(&mut self, m: &Mmb, mode: UMode, mut p: usize, tgt: u32) -> Res<()> {
        // (the last place a command may start: mm0-c wants room for the
        // longest command at every step)
        let Some(last) = m.d.len().checked_sub(CMD_MAX_SIZE) else { return Err("command out of range") };
        let d = m.d.as_ptr();
        let (store, slen) = (self.store.as_ptr(), self.slen);
        // The unify stack is the first `top` words at `us`.
        if self.ustack.is_empty() {
            self.ustack.resize(256, 0);
        }
        let (mut us, mut cap) = (self.ustack.as_mut_ptr(), self.ustack.len());
        unsafe { *us = tgt };
        let mut top = 1;
        macro_rules! upop {
            () => {{
                ensure!("unify stack underflow", top > 0);
                top -= 1;
                debug_assert!(top < cap);
                unsafe { *us.add(top) }
            }};
        }
        macro_rules! room {
            ($n:expr) => {{
                if top + $n > cap {
                    self.ustack.resize(2 * (top + $n), 0);
                    (us, cap) = (self.ustack.as_mut_ptr(), self.ustack.len());
                }
            }};
        }
        macro_rules! uref {
            ($data:expr) => {{
                let Some(&h) = self.uheap.get($data as usize) else { return Err("bad ref step") };
                let e = upop!();
                ensure!("unify failure at ref", h & !SAVED == e);
            }};
        }
        macro_rules! uterm {
            ($data:expr, $save:expr) => {{
                let e = upop!();
                debug_assert!(e as usize + HDR <= slen);
                let h = unsafe { *store.add(e as usize + 1) };
                let (head, na) = (h as u32, (h >> 32) as usize);
                debug_assert!(e as usize + HDR + na <= slen);
                ensure!("store type error", head != VAR);
                ensure!("unify failure at term", head == $data);
                room!(na);
                debug_assert!(top + na <= cap);
                // The arguments go on in reverse. (The short cases are spelt
                // out because the general loop is slow to get going.)
                unsafe {
                    let args = store.add(e as usize + HDR);
                    let slots = us.add(top);
                    if na == 2 {
                        *slots = *args.add(1) as u32;
                        *slots.add(1) = *args as u32;
                    } else if na == 1 {
                        *slots = *args as u32;
                    } else if na == 3 {
                        *slots = *args.add(2) as u32;
                        *slots.add(1) = *args.add(1) as u32;
                        *slots.add(2) = *args as u32;
                    } else {
                        for i in 0..na {
                            *slots.add(i) = *args.add(na - 1 - i) as u32;
                        }
                    }
                }
                top += na;
                if $save {
                    self.uheap.push(SAVED | e);
                }
            }};
        }
        macro_rules! udummy {
            ($data:expr) => {{
                ensure!("Dummy command not allowed in theorem statements", mode == UMode::Def);
                let e = upop!();
                debug_assert!(e as usize + HDR <= slen);
                let (ty, h) = unsafe { (*store.add(e as usize), *store.add(e as usize + 1)) };
                ensure!("store type error", h as u32 == VAR);
                ensure!("unify failure at dummy", (ty >> 56) == (0x80 | $data as u64));
                let ty = ty & TYPE_DEPS_MASK;
                for &h in &self.uheap {
                    if h & SAVED == 0 {
                        debug_assert!((h as usize) < slen);
                        ensure!("dummy disjoint variable violation", unsafe { *store.add(h as usize) } & ty == 0);
                    }
                }
                self.uheap.push(e);
            }};
        }
        loop {
            // The command byte is the opcode plus, in its top two bits, the
            // size of the operand: one case per pair, so that each knows its
            // operand's place and the length of the command.
            ensure!("command out of range", p <= last);
            let c = unsafe { d.add(p) };
            // (the commonest command gets its own, better predicted, test:
            // see `run_proof`)
            let b = unsafe { c.read_volatile() };
            if b == U_REF_1 {
                uref!(unsafe { rd1(c) });
                p += 2;
                continue;
            } else if b == U_TERM_1 {
                uterm!(unsafe { rd1(c) }, false);
                p += 2;
                continue;
            }
            match unsafe { c.read_volatile() } {
                END_0 | END_1 | END_2 | END_4 => {
                    if mode == UMode::ThmEnd {
                        ensure!("unfinished hypothesis stack", self.hstack.is_empty());
                    }
                    ensure!("unfinished unify stack", top == 0);
                    return Ok(());
                }
                U_REF_0 => {
                    uref!(0u32);
                    p += 1;
                }
                U_REF_1 => {
                    uref!(unsafe { rd1(c) });
                    p += 2;
                }
                U_REF_2 => {
                    uref!(unsafe { rd2(c) });
                    p += 3;
                }
                U_REF_4 => {
                    uref!(unsafe { rd4(c) });
                    p += 5;
                }
                U_TERM_0 => {
                    uterm!(0u32, false);
                    p += 1;
                }
                U_TERM_1 => {
                    uterm!(unsafe { rd1(c) }, false);
                    p += 2;
                }
                U_TERM_2 => {
                    uterm!(unsafe { rd2(c) }, false);
                    p += 3;
                }
                U_TERM_4 => {
                    uterm!(unsafe { rd4(c) }, false);
                    p += 5;
                }
                U_TERM_SAVE_0 => {
                    uterm!(0u32, true);
                    p += 1;
                }
                U_TERM_SAVE_1 => {
                    uterm!(unsafe { rd1(c) }, true);
                    p += 2;
                }
                U_TERM_SAVE_2 => {
                    uterm!(unsafe { rd2(c) }, true);
                    p += 3;
                }
                U_TERM_SAVE_4 => {
                    uterm!(unsafe { rd4(c) }, true);
                    p += 5;
                }
                U_DUMMY_0 => {
                    udummy!(0u32);
                    p += 1;
                }
                U_DUMMY_1 => {
                    udummy!(unsafe { rd1(c) });
                    p += 2;
                }
                U_DUMMY_2 => {
                    udummy!(unsafe { rd2(c) });
                    p += 3;
                }
                U_DUMMY_4 => {
                    udummy!(unsafe { rd4(c) });
                    p += 5;
                }
                b @ (U_HYP_0 | U_HYP_1 | U_HYP_2 | U_HYP_4) => {
                    match mode {
                        UMode::Thm => {
                            let e = as_type(self.stack.pop().ok_or("stack underflow")?, T_PROOF)?;
                            room!(1);
                            debug_assert!(top < cap);
                            unsafe { *us.add(top) = e };
                            top += 1;
                        }
                        UMode::ThmEnd => {
                            ensure!("unfinished unify stack", top == 0);
                            let e = self.hstack.pop().ok_or("hypothesis stack underflow")?;
                            unsafe { *us = e };
                            top = 1;
                        }
                        UMode::Def => return Err("Hyp command not allowed in definition statements"),
                    }
                    p += CMD_SIZE[(b >> 6) as usize];
                }
                _ => return Err("unknown opcode in unify stream"),
            }
        }
    }

    /// Returns the offset just past the END command.
    fn run_proof(&mut self, m: &Mmb, st: &Stmt, is_def: bool, mut p: usize) -> Res<usize> {
        let Some(last) = m.d.len().checked_sub(CMD_MAX_SIZE) else { return Err("command out of range") };
        let d = m.d.as_ptr();
        loop {
            ensure!("command out of range", p <= last);
            // Half of all proof commands are references with a one-byte
            // operand, mostly in runs: they get their own test, which the
            // processor predicts far better than the jump through the table
            // below. (The volatile read keeps the compiler from folding the
            // test back into that jump.)
            // SAFETY: `p <= last` leaves `CMD_MAX_SIZE` bytes at `p`.
            let b = unsafe { d.add(p).read_volatile() };
            if b == P_REF | 0x40 {
                let data = unsafe { rd1(d.add(p)) };
                ensure!("bad ref step", (data as usize) < self.heap.len());
                let s = self.heap[data as usize];
                if s & 3 != T_CONV {
                    self.stack.push(s);
                    p += 2;
                    continue;
                }
            } else if b == P_REF | 0x80 {
                let data = unsafe { rd2(d.add(p)) };
                ensure!("bad ref step", (data as usize) < self.heap.len());
                let s = self.heap[data as usize];
                if s & 3 != T_CONV {
                    self.stack.push(s);
                    p += 3;
                    continue;
                }
            }
            let (b, w) = unsafe { (*d.add(p), rd4(d.add(p))) };
            let k = (b >> 6) as usize;
            let (op, data, sz) = (b & 0x3F, w & CMD_MASK[k], CMD_SIZE[k]);
            match op {
                P_END => return Ok(p + sz),
                P_REF => {
                    ensure!("bad ref step", (data as usize) < self.heap.len());
                    let s = self.heap[data as usize];
                    if s & 3 == T_CONV {
                        let (c1, c2) = self.convs[(s >> 2) as usize];
                        let e1 = as_type(self.pop()?, T_COCONV)?;
                        let e2 = as_type(self.pop()?, T_EXPR)?;
                        ensure!("ConvRef unify error", c1 == e1 && c2 == e2);
                    } else {
                        self.stack.push(s);
                    }
                }
                P_DUMMY => {
                    ensure!("bad dummy sort", data < st.n_sorts as u32);
                    ensure!(
                        "dummy variable in strict or free sort",
                        m.sorts[data as usize] & (SORT_STRICT | SORT_FREE) == 0
                    );
                    ensure!("too many bound variables", self.next_bv >> 55 == 0);
                    let ty = TYPE_BOUND_MASK | (data as u64) << 56 | self.next_bv;
                    self.next_bv *= 2;
                    let e = self.alloc_var(ty)? << 2 | T_EXPR;
                    self.stack.push(e);
                    self.heap.push(e);
                }
                P_TERM | P_TERM_SAVE => {
                    ensure!("term out of range", data < st.n_terms);
                    let t = m.terms[data as usize];
                    let na = t.nargs as usize;
                    ensure!("stack underflow", self.stack.len() >= na);
                    let base = self.stack.len() - na;
                    let pa = t.p_args as usize;
                    let mut accum = ((t.sort & 0x7F) as u64) << 56;
                    self.deps.clear();
                    // The new node: the arguments are filled in below, the
                    // type once it is known.
                    let e = self.alloc(na)?;
                    let binders = m.d.get(pa..pa + 8 * (na + 1)).ok_or("binders out of range")?.as_ptr() as *const u64;
                    // SAFETY: `alloc` made room for the `HDR + na` words at
                    // `new`; the `na` arguments are the top of the stack (checked
                    // above); each is the name of a complete node below `e` (see
                    // `run_unify`); and `binders` has `na + 1` entries.
                    debug_assert!(e + HDR + na == self.slen && self.slen <= self.store.len());
                    debug_assert!(base + na == self.stack.len());
                    let new = unsafe { self.store.as_mut_ptr().add(e) };
                    let (old, args) = unsafe { (self.store.as_ptr(), self.stack.as_ptr().add(base)) };
                    unsafe { *new.add(1) = data as u64 | (na as u64) << 32 };
                    for i in 0..na {
                        let arg = as_type(unsafe { *args.add(i) }, T_EXPR)?;
                        debug_assert!(arg as usize + HDR <= e);
                        let (ety, target) = unsafe {
                            *new.add(HDR + i) = arg as u64;
                            (*old.add(arg as usize), u64::from_le(binders.add(i).read_unaligned()))
                        };
                        ensure!("type mismatch", sorts_compatible(ety, target));
                        let mut deps = ety & TYPE_DEPS_MASK;
                        if target & TYPE_BOUND_MASK != 0 {
                            // (only definitions track which bound variables a term binds)
                            if is_def {
                                self.deps.push(deps);
                            }
                        } else {
                            if is_def {
                                for (j, &dj) in self.deps.iter().enumerate() {
                                    if target & (1 << j) != 0 {
                                        deps &= !dj;
                                    }
                                }
                            }
                            accum |= deps;
                        }
                    }
                    if is_def {
                        let target = u64::from_le(unsafe { binders.add(na).read_unaligned() }) & TYPE_DEPS_MASK;
                        if target != 0 {
                            for (j, &dj) in self.deps.iter().enumerate() {
                                if target & (1 << j) != 0 {
                                    accum |= dj;
                                }
                            }
                        }
                    }
                    let e = (e as u32) << 2 | T_EXPR;
                    unsafe { *new = accum };
                    if na != 0 {
                        // SAFETY: the result takes the place of the first argument.
                        unsafe {
                            *self.stack.as_mut_ptr().add(base) = e;
                            self.stack.set_len(base + 1);
                        }
                    } else {
                        self.stack.push(e);
                    }
                    if op & 1 != 0 {
                        self.heap.push(e);
                    }
                }
                P_THM | P_THM_SAVE => {
                    ensure!("invalid opcode in def", !is_def);
                    ensure!("theorem out of range", data < st.n_thms);
                    let t = m.thms[data as usize];
                    let na = t.nargs as usize;
                    let pa = t.p_args as usize;
                    let e = as_type(self.pop()?, T_EXPR)?;
                    ensure!("stack underflow", self.stack.len() >= na);
                    let base = self.stack.len() - na;
                    self.uheap.clear();
                    self.uheap.reserve(na);
                    self.deps.clear();
                    let binders = m.d.get(pa..pa + 8 * na).ok_or("binders out of range")?.as_ptr() as *const u64;
                    // SAFETY: as for a term; and the unify heap has room for
                    // `na` entries.
                    debug_assert!(base + na == self.stack.len() && self.uheap.capacity() >= na);
                    let (store, args, uheap) =
                        unsafe { (self.store.as_ptr(), self.stack.as_ptr().add(base), self.uheap.as_mut_ptr()) };
                    // The variables in the arguments so far, and those in the
                    // arguments for bound variables.
                    let (mut seen, mut bound) = (0, 0);
                    for i in 0..na {
                        let arg = as_type(unsafe { *args.add(i) }, T_EXPR)?;
                        debug_assert!(arg as usize + HDR <= self.slen);
                        let (ety, target) = unsafe {
                            *uheap.add(i) = arg;
                            (*store.add(arg as usize), u64::from_le(binders.add(i).read_unaligned()))
                        };
                        ensure!("type mismatch", sorts_compatible(ety, target));
                        let deps = ety & TYPE_DEPS_MASK;
                        if target & TYPE_BOUND_MASK != 0 {
                            // A bound variable must not occur in any earlier argument.
                            ensure!("disjoint variable violation", seen & deps == 0);
                            self.deps.push(deps);
                            bound |= deps;
                        } else if bound & deps != 0 {
                            // It may mention only the bound variables it is
                            // declared to depend on.
                            for (j, &dj) in self.deps.iter().enumerate() {
                                ensure!(
                                    "disjoint variable violation",
                                    target & (1 << j) != 0 || dj & deps == 0
                                );
                            }
                        }
                        seen |= deps;
                    }
                    // SAFETY: the first `na` entries were written above; the
                    // stack only shrinks, and at least the conclusion was
                    // popped, so there is room to push the result.
                    unsafe {
                        self.uheap.set_len(na);
                        self.stack.set_len(base);
                    }
                    self.run_unify(m, UMode::Thm, pa + 8 * na, e)?;
                    let s = e << 2 | T_PROOF;
                    unsafe {
                        let n = self.stack.len();
                        debug_assert!(n < self.stack.capacity());
                        *self.stack.as_mut_ptr().add(n) = s;
                        self.stack.set_len(n + 1);
                    }
                    if op & 1 != 0 {
                        self.heap.push(s);
                    }
                }
                P_HYP => {
                    ensure!("invalid opcode in def", !is_def);
                    let e = as_type(self.pop()?, T_EXPR)?;
                    let sort = (self.ty(e) >> 56) & 0x7F;
                    ensure!(
                        "hypothesis should have provable sort",
                        m.sorts.get(sort as usize).is_some_and(|s| s & SORT_PROVABLE != 0)
                    );
                    self.hstack.push(e);
                    self.heap.push(e << 2 | T_PROOF);
                }
                P_CONV => {
                    let e2 = as_type(self.pop()?, T_PROOF)?;
                    let e1 = as_type(self.pop()?, T_EXPR)?;
                    self.stack.push(e1 << 2 | T_PROOF);
                    self.stack.push(e2 << 2 | T_EXPR);
                    self.stack.push(e1 << 2 | T_COCONV);
                }
                P_REFL => {
                    let e1 = as_type(self.pop()?, T_COCONV)?;
                    let e2 = as_type(self.pop()?, T_EXPR)?;
                    ensure!("Refl unify failure", e1 == e2);
                }
                P_SYMM => {
                    let e1 = as_type(self.pop()?, T_COCONV)?;
                    let e2 = as_type(self.pop()?, T_EXPR)?;
                    self.stack.push(e1 << 2 | T_EXPR);
                    self.stack.push(e2 << 2 | T_COCONV);
                }
                P_CONG => {
                    let e1 = as_type(self.pop()?, T_COCONV)?;
                    let e2 = as_type(self.pop()?, T_EXPR)?;
                    let (h1, a1) = term_at(&self.store, e1)?;
                    let (h2, a2) = term_at(&self.store, e2)?;
                    ensure!("Cong unify error", h1 == h2);
                    // (nodes with the same head have the same number of arguments)
                    for (&x1, &x2) in a1.iter().zip(a2).rev() {
                        self.stack.push((x2 as u32) << 2 | T_EXPR);
                        self.stack.push((x1 as u32) << 2 | T_COCONV);
                    }
                }
                P_UNFOLD => {
                    let e = as_type(self.pop()?, T_EXPR)?;
                    let e1 = as_type(self.pop()?, T_COCONV)?;
                    let (head, args) = term_at(&self.store, e1)?;
                    let t = m.terms[head as usize];
                    ensure!("Unfold: not a definition", t.sort & 0x80 != 0);
                    let na = t.nargs as usize;
                    self.uheap.clear();
                    self.uheap.extend(args.iter().map(|&a| a as u32));
                    self.run_unify(m, UMode::Def, t.p_args as usize + 8 * (na + 1), e)?;
                    self.stack.push(e << 2 | T_COCONV);
                }
                P_CONV_CUT => {
                    let e1 = as_type(self.pop()?, T_COCONV)?;
                    let e2 = as_type(self.pop()?, T_EXPR)?;
                    self.stack.push(e2 << 2 | T_EXPR);
                    self.stack.push(e1 << 2 | T_CONV);
                    self.stack.push(e2 << 2 | T_EXPR);
                    self.stack.push(e1 << 2 | T_COCONV);
                }
                P_CONV_SAVE => {
                    let e1 = as_type(self.pop()?, T_CONV)?;
                    let e2 = as_type(self.pop()?, T_EXPR)?;
                    self.heap.push((self.convs.len() as u32) << 2 | T_CONV);
                    self.convs.push((e1, e2));
                }
                P_SAVE => {
                    let s = *self.stack.last().ok_or("stack underflow")?;
                    match s & 3 {
                        T_COCONV => return Err("Can't save proof obligation"),
                        T_CONV => {
                            ensure!("stack underflow", self.stack.len() >= 2);
                            let e2 = self.stack[self.stack.len() - 2] >> 2;
                            self.heap.push((self.convs.len() as u32) << 2 | T_CONV);
                            self.convs.push((s >> 2, e2));
                        }
                        _ => self.heap.push(s),
                    }
                }
                P_SORRY => {
                    ensure!("invalid opcode in def", !is_def);
                    self.uses_sorry = true;
                    let e = self.pop()?;
                    if e & 3 == T_EXPR {
                        self.stack.push(e & !3 | T_PROOF);
                    } else {
                        as_type(e, T_COCONV)?;
                        as_type(self.pop()?, T_EXPR)?;
                    }
                }
                _ => return Err("unknown opcode in proof stream"),
            }
            p += sz;
        }
    }

    pub fn check_stmt(&mut self, m: &Mmb, st: &Stmt) -> Res<()> {
        self.slen = 0;
        self.convs.clear();
        self.stack.clear();
        self.hstack.clear();
        match st.kind {
            STMT_SORT => Ok(()),
            STMT_DEF | STMT_LOCAL_DEF => {
                let t = m.terms[st.n_terms as usize];
                let sort = t.sort & 0x7F;
                ensure!("bad sort", sort < st.n_sorts);
                ensure!("term in pure sort", m.sorts[sort as usize] & SORT_PURE == 0);
                let pa = t.p_args as usize;
                let na = t.nargs as usize;
                self.load_args(m, st, pa, na + 1)?;
                let ret = rd64(m.d, pa + 8 * na);
                ensure!("bad return type", (ret >> 56) == sort as u64);
                self.heap.pop();
                if t.sort & 0x80 != 0 {
                    let end = self.run_proof(m, st, true, st.body)?;
                    ensure!("Next statement incorrect", end == st.next);
                    ensure!("stack has != one element", self.stack.len() == 1);
                    let val = as_type(self.stack[0], T_EXPR)?;
                    let ty = self.ty(val);
                    ensure!("type mismatch", sorts_compatible(ty, ret));
                    ensure!("type has unaccounted dependencies", ty & TYPE_DEPS_MASK & !ret == 0);
                    self.uheap.clear();
                    self.uheap.extend(self.heap[..na].iter().map(|&h| h >> 2));
                    self.run_unify(m, UMode::Def, pa + 8 * (na + 1), val)
                } else {
                    ensure!("Next statement incorrect", st.body == st.next);
                    Ok(())
                }
            }
            STMT_AXIOM | STMT_THM | STMT_LOCAL_THM => {
                let t = m.thms[st.n_thms as usize];
                let pa = t.p_args as usize;
                let na = t.nargs as usize;
                self.load_args(m, st, pa, na)?;
                let end = self.run_proof(m, st, false, st.body)?;
                ensure!("Next statement incorrect", end == st.next);
                ensure!("stack has != one element", self.stack.len() == 1);
                let want = if st.kind == STMT_AXIOM { T_EXPR } else { T_PROOF };
                let val = as_type(self.stack[0], want)?;
                let sort = (self.ty(val) >> 56) & 0x7F;
                ensure!(
                    "conclusion should have provable sort",
                    m.sorts.get(sort as usize).is_some_and(|s| s & SORT_PROVABLE != 0)
                );
                self.uheap.clear();
                self.uheap.extend(self.heap[..na].iter().map(|&h| h >> 2));
                self.run_unify(m, UMode::ThmEnd, pa + 8 * na, val)
            }
            _ => Err("bad statement command"),
        }
    }
}
