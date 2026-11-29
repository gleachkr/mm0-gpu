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

#[derive(Clone, Copy)]
struct Node {
    ty: u64,
    /// Term id, or `VAR`.
    head: u32,
    /// Index of the first argument in `Checker::args`.
    astart: u32,
}

#[derive(Clone, Copy, PartialEq)]
enum UMode {
    Def,
    Thm,
    ThmEnd,
}

#[derive(Default)]
pub struct Checker {
    nodes: Vec<Node>,
    args: Vec<u32>,
    convs: Vec<(u32, u32)>,
    stack: Vec<u32>,
    heap: Vec<u32>,
    hstack: Vec<u32>,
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

impl Checker {
    #[inline(always)]
    fn pop(&mut self) -> Res<u32> {
        self.stack.pop().ok_or("stack underflow")
    }

    #[inline(always)]
    fn alloc(&mut self, n: Node) -> Res<u32> {
        let i = self.nodes.len() as u32;
        ensure!("store overflow", i < (1 << 30));
        self.nodes.push(n);
        Ok(i)
    }

    #[inline(always)]
    fn term_node(&self, e: u32) -> Res<Node> {
        let n = self.nodes[e as usize];
        ensure!("store type error", n.head != VAR);
        Ok(n)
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
            let e = self.alloc(Node { ty, head: VAR, astart: 0 })?;
            self.heap.push(e << 2 | T_EXPR);
        }
        Ok(())
    }

    fn run_unify(&mut self, m: &Mmb, mode: UMode, mut p: usize, tgt: u32) -> Res<()> {
        self.ustack.clear();
        self.ustack.push(tgt);
        loop {
            let (op, data, sz) = unpack(m.d, p)?;
            match op {
                P_END => {
                    if mode == UMode::ThmEnd {
                        ensure!("unfinished hypothesis stack", self.hstack.is_empty());
                    }
                    ensure!("unfinished unify stack", self.ustack.is_empty());
                    return Ok(());
                }
                U_REF => {
                    ensure!("bad ref step", (data as usize) < self.uheap.len());
                    let e = self.ustack.pop().ok_or("unify stack underflow")?;
                    ensure!("unify failure at ref", self.uheap[data as usize] & !SAVED == e);
                }
                U_TERM | U_TERM_SAVE => {
                    let e = self.ustack.pop().ok_or("unify stack underflow")?;
                    let n = self.term_node(e)?;
                    ensure!("unify failure at term", n.head == data);
                    let na = m.terms[data as usize].nargs as usize;
                    let a = n.astart as usize;
                    self.ustack.extend(self.args[a..a + na].iter().rev());
                    if op & 1 != 0 {
                        self.uheap.push(SAVED | e);
                    }
                }
                U_DUMMY => {
                    ensure!("Dummy command not allowed in theorem statements", mode == UMode::Def);
                    let e = self.ustack.pop().ok_or("unify stack underflow")?;
                    let n = self.nodes[e as usize];
                    ensure!("store type error", n.head == VAR);
                    ensure!("unify failure at dummy", (n.ty >> 56) == (0x80 | data as u64));
                    let ty = n.ty & TYPE_DEPS_MASK;
                    for &h in &self.uheap {
                        if h & SAVED == 0 {
                            ensure!(
                                "dummy disjoint variable violation",
                                self.nodes[h as usize].ty & ty == 0
                            );
                        }
                    }
                    self.uheap.push(e);
                }
                U_HYP => match mode {
                    UMode::Thm => {
                        let e = as_type(self.pop()?, T_PROOF)?;
                        self.ustack.push(e);
                    }
                    UMode::ThmEnd => {
                        ensure!("unfinished unify stack", self.ustack.is_empty());
                        let e = self.hstack.pop().ok_or("hypothesis stack underflow")?;
                        self.ustack.push(e);
                    }
                    UMode::Def => return Err("Hyp command not allowed in definition statements"),
                },
                _ => return Err("unknown opcode in unify stream"),
            }
            p += sz;
        }
    }

    /// Returns the offset just past the END command.
    fn run_proof(&mut self, m: &Mmb, st: &Stmt, is_def: bool, mut p: usize) -> Res<usize> {
        loop {
            let (op, data, sz) = unpack(m.d, p)?;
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
                    let e = self.alloc(Node { ty, head: VAR, astart: 0 })? << 2 | T_EXPR;
                    self.stack.push(e);
                    self.heap.push(e);
                }
                P_TERM | P_TERM_SAVE => {
                    ensure!("term out of range", data < st.n_terms);
                    let t = m.terms[data as usize];
                    let na = t.nargs as usize;
                    ensure!("stack underflow", self.stack.len() >= na);
                    let base = self.stack.len() - na;
                    let astart = self.args.len() as u32;
                    let pa = t.p_args as usize;
                    let mut accum = ((t.sort & 0x7F) as u64) << 56;
                    self.deps.clear();
                    for i in 0..na {
                        let arg = as_type(self.stack[base + i], T_EXPR)?;
                        self.args.push(arg);
                        let ety = self.nodes[arg as usize].ty;
                        let target = rd64(m.d, pa + 8 * i);
                        ensure!("type mismatch", sorts_compatible(ety, target));
                        let mut deps = ety & TYPE_DEPS_MASK;
                        if target & TYPE_BOUND_MASK != 0 {
                            self.deps.push(deps);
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
                        let target = rd64(m.d, pa + 8 * na) & TYPE_DEPS_MASK;
                        if target != 0 {
                            for (j, &dj) in self.deps.iter().enumerate() {
                                if target & (1 << j) != 0 {
                                    accum |= dj;
                                }
                            }
                        }
                    }
                    self.stack.truncate(base);
                    let e = self.alloc(Node { ty: accum, head: data, astart })? << 2 | T_EXPR;
                    self.stack.push(e);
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
                    self.deps.clear();
                    for i in 0..na {
                        let arg = as_type(self.stack[base + i], T_EXPR)?;
                        let ety = self.nodes[arg as usize].ty;
                        let target = rd64(m.d, pa + 8 * i);
                        ensure!("type mismatch", sorts_compatible(ety, target));
                        let deps = ety & TYPE_DEPS_MASK;
                        if target & TYPE_BOUND_MASK != 0 {
                            self.deps.push(deps);
                            for &u in &self.uheap {
                                ensure!(
                                    "disjoint variable violation",
                                    self.nodes[u as usize].ty & deps == 0
                                );
                            }
                        } else {
                            for (j, &dj) in self.deps.iter().enumerate() {
                                ensure!(
                                    "disjoint variable violation",
                                    target & (1 << j) != 0 || dj & deps == 0
                                );
                            }
                        }
                        self.uheap.push(arg);
                    }
                    self.stack.truncate(base);
                    self.run_unify(m, UMode::Thm, pa + 8 * na, e)?;
                    let s = e << 2 | T_PROOF;
                    self.stack.push(s);
                    if op & 1 != 0 {
                        self.heap.push(s);
                    }
                }
                P_HYP => {
                    ensure!("invalid opcode in def", !is_def);
                    let e = as_type(self.pop()?, T_EXPR)?;
                    let sort = (self.nodes[e as usize].ty >> 56) & 0x7F;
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
                    let n1 = self.term_node(e1)?;
                    let n2 = self.term_node(e2)?;
                    ensure!("Cong unify error", n1.head == n2.head);
                    let na = m.terms[n1.head as usize].nargs as usize;
                    for i in (0..na).rev() {
                        self.stack.push(self.args[n2.astart as usize + i] << 2 | T_EXPR);
                        self.stack.push(self.args[n1.astart as usize + i] << 2 | T_COCONV);
                    }
                }
                P_UNFOLD => {
                    let e = as_type(self.pop()?, T_EXPR)?;
                    let e1 = as_type(self.pop()?, T_COCONV)?;
                    let n = self.term_node(e1)?;
                    let t = m.terms[n.head as usize];
                    ensure!("Unfold: not a definition", t.sort & 0x80 != 0);
                    let na = t.nargs as usize;
                    self.uheap.clear();
                    let a = n.astart as usize;
                    self.uheap.extend_from_slice(&self.args[a..a + na]);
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
        self.nodes.clear();
        self.args.clear();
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
                    let ty = self.nodes[val as usize].ty;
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
                let sort = (self.nodes[val as usize].ty >> 56) & 0x7F;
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
