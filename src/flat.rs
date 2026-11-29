//! Flat (data-parallel) proof checking, CPU reference implementation.
//!
//! This is the algorithm the GPU runs, written as a sequence of array passes.
//! Each pass computes one or more arrays indexed by token / slot / statement
//! from arrays produced by earlier passes; no pass has a loop-carried
//! dependency other than prefix sums and compactions.
//!
//! Contract: `check` returns, per statement, `true` only if the reference
//! checker (`cpu.rs`, i.e. mm0-c) would accept it. `false` means "not
//! established here": the caller must run the reference checker on it.
//! Definitions, and theorems using ConvCut/ConvSave/Sorry, always return
//! false.
//!
//! Model. Outside conversion proofs every command has a static stack effect
//! (`nslots` elements read off the top, `delta` net change), so stack depth is
//! a prefix sum and the producer of each slot is "the previous pushing
//! command at depth <= d". Values are named by the token index of the
//! command that allocated them, so mm0-c's pointer equality is index
//! equality. Conversion obligations are kept off this stack: all obligations
//! of a `Conv` live at one stack height `F` (the *floor*), every conversion
//! command must run exactly at the floor, and no other command may reach
//! below it while obligations are outstanding. A conversion region (a `Conv`
//! and the conversion commands up to the next `Conv`) is the only
//! sequentially interpreted unit, and regions are tiny.

use crate::mmb::*;
use crate::tables::*;

pub const V_PROOF: u32 = 1 << 31;
pub const V_VAR: u32 = 1 << 30;
pub const V_ID: u32 = (1 << 31) - 1; // var flag + index
pub const BAD: u32 = u32::MAX;

const FL_PUSH: u8 = 1;
const FL_HEAP: u8 = 2;
const FL_CONV: u8 = 4;

const MAX_CHAIN: usize = 64;
const MAX_OBLIG: usize = 64;

/// Per-statement row.
#[derive(Clone, Copy, Default)]
pub struct SRow {
    pub off: usize,
    pub eligible: bool,
    pub is_axiom: bool,
    pub n_sorts: u32,
    pub n_terms: u32,
    pub n_thms: u32,
    pub nargs: u32,
    pub bind: u32,
    pub p_args: u32,
    pub nbound: u32,
    pub nhyps: u32,
}

/// Validate a theorem's binders exactly as mm0-c's `load_args` does.
/// Returns the number of bound variables.
fn check_binders(m: &Mmb, row: &Row, n_sorts: u32) -> Option<u32> {
    let mut next_bv = 1u64;
    let mut nb = 0;
    for i in 0..row.nargs {
        let ty = rd64(m.d, row.p_args as usize + 8 * i as usize);
        let vars = ty & TYPE_DEPS_MASK;
        let sort = ((ty >> 56) & 0x7F) as u32;
        if sort >= n_sorts {
            return None;
        }
        if ty & TYPE_BOUND_MASK != 0 {
            if m.sorts[sort as usize] & SORT_STRICT != 0 || vars != next_bv {
                return None;
            }
            next_bv *= 2;
            nb += 1;
        } else if vars & !(next_bv - 1) != 0 {
            return None;
        }
    }
    Some(nb)
}

pub fn stmt_rows(m: &Mmb, t: &Tables, stmts: &[Stmt]) -> Vec<SRow> {
    use rayon::prelude::*;
    stmts
        .par_iter()
        .map(|st| {
            let mut r = SRow {
                off: st.off,
                n_sorts: st.n_sorts as u32,
                n_terms: st.n_terms,
                n_thms: st.n_thms,
                ..Default::default()
            };
            if matches!(st.kind, STMT_AXIOM | STMT_THM | STMT_LOCAL_THM) {
                let row = &t.thms[st.n_thms as usize];
                r.is_axiom = st.kind == STMT_AXIOM;
                r.nargs = row.nargs;
                r.bind = row.bind;
                r.p_args = row.p_args;
                r.nhyps = row.aux;
                if row.flags & F_WEIRD == 0 {
                    if let Some(nb) = check_binders(m, row, r.n_sorts) {
                        r.nbound = nb;
                        r.eligible = true;
                    }
                }
            }
            r
        })
        .collect()
}

#[inline(always)]
fn sorts_compatible(from: u64, to: u64) -> bool {
    let diff = from ^ to;
    (diff & TYPE_UPPER_MASK) == 0
        || ((diff & !TYPE_BOUND_MASK & TYPE_UPPER_MASK) == 0 && (from & TYPE_BOUND_MASK) != 0)
}

#[inline(always)]
fn is_term(op: u8) -> bool {
    op == P_TERM || op == P_TERM_SAVE
}

#[allow(dead_code)]
pub struct Flat<'a> {
    m: &'a Mmb<'a>,
    t: &'a Tables,
    rows: &'a [SRow],
    // per token
    op: Vec<u8>,
    data: Vec<u32>,
    sid: Vec<u32>,
    nslots: Vec<u32>,
    delta: Vec<i32>,
    flags: Vec<u8>,
    dbef: Vec<i32>,
    slotbase: Vec<u32>,
    hpos: Vec<u32>,
    cpos: Vec<u32>,
    hyppos: Vec<u32>,
    dumpos: Vec<u32>,
    // per statement: token index of the statement command
    stok: Vec<u32>,
    // compactions
    heaplist: Vec<u32>,
    convlist: Vec<u32>,
    hyplist: Vec<u32>,
    // per slot
    prod: Vec<u32>,
    sval: Vec<u32>,
    // per token (terms in statements that need them): V(e)
    deps: Vec<u64>,
    // per convlist entry
    cown: Vec<u32>,
    cinfo: Vec<u32>,
    pub fail: Vec<bool>,
    /// Debug: the pass in which each statement first failed.
    pub why: Vec<&'static str>,
    phase: &'static str,
}

impl<'a> Flat<'a> {
    #[inline(always)]
    fn row(&self, j: usize) -> &SRow {
        &self.rows[self.sid[j] as usize]
    }
    #[inline(always)]
    fn bad(&mut self, j: usize) {
        let s = self.sid[j] as usize;
        self.fails(s);
    }
    #[inline(always)]
    fn fails(&mut self, s: usize) {
        if !self.fail[s] {
            self.why[s] = self.phase;
        }
        self.fail[s] = true;
    }
    #[inline(always)]
    fn key(&self, i: usize) -> i32 {
        if self.flags[i] & FL_PUSH != 0 { self.dbef[i] + self.delta[i] } else { i32::MAX }
    }

    /// The stack position `d` at time `j`: the last pushing token before `j`
    /// whose depth-after is <= d. Bounded by the statement start.
    fn prev_le(&self, j: usize, d: i32) -> u32 {
        let lo = self.stok[self.sid[j] as usize] as usize;
        let mut i = j;
        while i > lo + 1 {
            i -= 1;
            if self.key(i) <= d {
                return i as u32;
            }
        }
        BAD
    }

    /// Resolve the value produced by token `c`: follow alias links (Ref ->
    /// heap entry, Save -> stack top, Thm/Hyp/Conv -> proof of an expr).
    fn follow(&self, mut c: u32) -> u32 {
        let mut proof = 0;
        for _ in 0..MAX_CHAIN {
            if c == BAD {
                return BAD;
            }
            let ci = c as usize;
            match self.op[ci] {
                P_TERM | P_TERM_SAVE | P_DUMMY => return c | proof,
                P_REF => {
                    let r = self.row(ci);
                    let h = self.data[ci];
                    if h < r.nargs {
                        return V_VAR | h | proof;
                    }
                    let k = h - r.nargs;
                    let hbase = self.hpos[self.stok[self.sid[ci] as usize] as usize];
                    if k >= self.hpos[ci] - hbase {
                        return BAD;
                    }
                    c = self.heaplist[(hbase + k) as usize];
                }
                P_THM | P_THM_SAVE | P_HYP | P_CONV => {
                    if proof != 0 {
                        return BAD;
                    }
                    proof = V_PROOF;
                    let top = if self.op[ci] == P_THM || self.op[ci] == P_THM_SAVE {
                        self.nslots[ci] - 1
                    } else {
                        0
                    };
                    c = self.prod[(self.slotbase[ci] + top) as usize];
                }
                P_SAVE => c = self.prod[self.slotbase[ci] as usize],
                _ => return BAD,
            }
        }
        BAD
    }

    /// Sort and boundness of a value (the upper byte of an mm0-c type).
    #[inline(always)]
    fn ty_upper(&self, v: u32, r: &SRow) -> u64 {
        if v & V_VAR != 0 {
            self.t.binders[(r.bind + (v & (V_VAR - 1))) as usize] & TYPE_UPPER_MASK
        } else {
            let c = (v & (V_VAR - 1)) as usize;
            if self.op[c] == P_DUMMY {
                TYPE_BOUND_MASK | (self.data[c] as u64) << 56
            } else {
                ((self.t.terms[self.data[c] as usize].aux & 0x7F) as u64) << 56
            }
        }
    }

    /// V(e): the variable set of a value (theorem mode).
    #[inline(always)]
    fn vdeps(&self, v: u32, r: &SRow, j: usize) -> u64 {
        if v & V_VAR != 0 {
            self.t.binders[(r.bind + (v & (V_VAR - 1))) as usize] & TYPE_DEPS_MASK
        } else {
            let c = (v & (V_VAR - 1)) as usize;
            if self.op[c] == P_DUMMY {
                let dbase = self.dumpos[self.stok[self.sid[j] as usize] as usize];
                1u64 << (r.nbound + self.dumpos[c] - dbase)
            } else {
                self.deps[c]
            }
        }
    }

    #[inline(always)]
    fn arg(&self, c: u32, k: u32) -> u32 {
        self.sval[(self.slotbase[c as usize] + k) as usize] & V_ID
    }

    /// Does this statement have any bound variable or dummy? If not, every
    /// V(e) is empty and all disjointness checks hold vacuously.
    fn needs_deps(&self, s: usize) -> bool {
        let tk = self.stok[s] as usize;
        let end = if s + 1 < self.rows.len() { self.stok[s + 1] as usize } else { self.op.len() };
        self.rows[s].nbound > 0 || self.dumpos[end - 1] + (self.op[end - 1] == P_DUMMY) as u32 > self.dumpos[tk]
    }

    /// Check the statements `rows` (contiguous in the file).
    pub fn check(m: &'a Mmb<'a>, t: &'a Tables, rows: &'a [SRow], hi: usize) -> Vec<bool> {
        let d = m.d;
        let ns = rows.len();
        let mut f = Flat {
            m, t, rows,
            op: vec![], data: vec![], sid: vec![], nslots: vec![], delta: vec![], flags: vec![],
            dbef: vec![], slotbase: vec![], hpos: vec![], cpos: vec![], hyppos: vec![], dumpos: vec![],
            stok: vec![BAD; ns], heaplist: vec![], convlist: vec![], hyplist: vec![],
            prod: vec![], sval: vec![], deps: vec![], cown: vec![], cinfo: vec![],
            fail: vec![false; ns],
            why: vec![""; ns],
            phase: "",
        };

        // ---- T: tokenize. The proof stream is one continuous command chain.
        let mut toff = vec![];
        let mut p = rows[0].off;
        while p < hi {
            let (op, data, sz) = unpack(d, p).unwrap();
            f.op.push(op);
            f.data.push(data);
            toff.push(p);
            p += sz;
        }
        let n = f.op.len();

        // ---- S0: statement ids. A token with a statement opcode must sit
        // exactly at the next statement's offset.
        let mut cur = usize::MAX;
        let mut framing_ok = p == hi;
        for j in 0..n {
            if f.op[j] != 0 && f.op[j] < 0x10 {
                cur = cur.wrapping_add(1);
                if cur < ns && toff[j] == rows[cur].off {
                    f.stok[cur] = j as u32;
                } else {
                    framing_ok = false;
                    cur = cur.min(ns - 1);
                }
            }
            f.sid.push(cur.min(ns - 1) as u32);
        }
        if !framing_ok || f.stok.contains(&BAD) {
            // Desynchronised stream: nothing here can be trusted.
            return vec![false; ns];
        }

        // Every statement body must end in END (and N1 checks that an END
        // is always the last token), so each has exactly one, at its end.
        for s in 0..ns {
            let last = f.stok.get(s + 1).map_or(n, |&x| x as usize) - 1;
            if rows[s].eligible && (last == f.stok[s] as usize || f.op[last] != P_END) {
                f.phase = "noend";
                f.fails(s);
            }
        }

        f.phase = "S1";
        // ---- S1: static stack effect of every token.
        for j in 0..n {
            let r = *f.row(j);
            let (op, data) = (f.op[j], f.data[j]);
            let (mut nsl, mut delta, mut fl) = (0u32, 0i32, 0u8);
            if !r.eligible {
                f.phase = "ineligible";
                f.bad(j);
                f.phase = "S1";
            } else if op != 0 && op < 0x10 {
                // statement command
            } else {
                match op {
                    P_END => nsl = 1,
                    P_TERM | P_TERM_SAVE => {
                        if data < r.n_terms {
                            nsl = t.terms[data as usize].nargs;
                            delta = 1 - nsl as i32;
                            fl = FL_PUSH | if op == P_TERM_SAVE { FL_HEAP } else { 0 };
                        } else {
                            f.bad(j);
                        }
                    }
                    P_REF => (delta, fl) = (1, FL_PUSH),
                    P_DUMMY => (delta, fl) = (1, FL_PUSH | FL_HEAP),
                    P_THM | P_THM_SAVE => {
                        if data < r.n_thms && t.thms[data as usize].flags & F_WEIRD == 0 {
                            let th = &t.thms[data as usize];
                            nsl = th.nargs + th.aux + 1;
                            delta = 1 - nsl as i32;
                            fl = FL_PUSH | if op == P_THM_SAVE { FL_HEAP } else { 0 };
                        } else {
                            f.bad(j);
                        }
                    }
                    P_HYP => (nsl, delta, fl) = (1, -1, FL_HEAP),
                    P_SAVE => (nsl, fl) = (1, FL_HEAP),
                    P_CONV => (nsl, delta, fl) = (2, -1, FL_PUSH | FL_CONV),
                    P_REFL | P_SYMM | P_CONG => fl = FL_CONV,
                    P_UNFOLD => (nsl, delta, fl) = (1, -1, FL_CONV),
                    _ => f.bad(j),
                }
            }
            f.nslots.push(nsl);
            f.delta.push(delta);
            f.flags.push(fl);
        }

        f.phase = "S2";
        // ---- S2: prefix sums (all exclusive) and compactions.
        let (mut dd, mut sb, mut hp, mut cp, mut yp, mut up) = (0i32, 0u32, 0u32, 0u32, 0u32, 0u32);
        for j in 0..n {
            f.dbef.push(dd);
            f.slotbase.push(sb);
            f.hpos.push(hp);
            f.cpos.push(cp);
            f.hyppos.push(yp);
            f.dumpos.push(up);
            dd = dd.wrapping_add(f.delta[j]);
            sb += f.nslots[j];
            if f.flags[j] & FL_HEAP != 0 {
                hp += 1;
                f.heaplist.push(j as u32);
            }
            if f.flags[j] & FL_CONV != 0 {
                cp += 1;
                f.convlist.push(j as u32);
            }
            if f.op[j] == P_HYP {
                yp += 1;
                f.hyplist.push(j as u32);
            }
            if f.op[j] == P_DUMMY {
                up += 1;
            }
        }
        let nslot = sb as usize;

        f.phase = "M1";
        // ---- M1: producers. Underflow check first: nothing may read below
        // the statement's own stack base.
        f.prod = vec![BAD; nslot];
        for j in 0..n {
            let k = f.nslots[j];
            if k == 0 {
                continue;
            }
            let base = f.dbef[f.stok[f.sid[j] as usize] as usize];
            let low = f.dbef[j].wrapping_sub(k as i32);
            if low.wrapping_sub(base) < 0 {
                f.bad(j);
                continue;
            }
            // Top slot first; each lower slot continues from the producer above.
            let mut at = j;
            for m_ in (0..k).rev() {
                let pr = f.prev_le(at, low + 1 + m_ as i32);
                if pr == BAD {
                    f.bad(j);
                    break;
                }
                f.prod[(f.slotbase[j] + m_) as usize] = pr;
                at = pr as usize;
            }
        }

        f.phase = "M2";
        // ---- M2: slot values.
        f.sval = (0..nslot).map(|s| f.follow(f.prod[s])).collect();

        f.phase = "N1";
        // ---- N1: local checks.
        for j in 0..n {
            let r = *f.row(j);
            if !r.eligible {
                continue;
            }
            let s0 = f.slotbase[j] as usize;
            let (op, data) = (f.op[j], f.data[j]);
            let expr = |v: u32| v != BAD && v & V_PROOF == 0;
            let provable = |f: &Flat, v: u32| {
                // (a term's sort is only validated where the term is declared)
                m.sorts.get(((f.ty_upper(v, &r) >> 56) & 0x7F) as usize).is_some_and(|s| s & SORT_PROVABLE != 0)
            };
            let ok = match op {
                P_TERM | P_TERM_SAVE if f.flags[j] != 0 => {
                    let tr = &t.terms[data as usize];
                    (0..tr.nargs as usize).all(|i| {
                        let v = f.sval[s0 + i];
                        expr(v) && sorts_compatible(f.ty_upper(v, &r), t.binders[tr.bind as usize + i])
                    })
                }
                P_REF => {
                    let hbase = f.hpos[f.stok[f.sid[j] as usize] as usize];
                    data < r.nargs || data - r.nargs < f.hpos[j] - hbase
                }
                P_DUMMY => {
                    let dbase = f.dumpos[f.stok[f.sid[j] as usize] as usize];
                    data < r.n_sorts
                        && m.sorts[data as usize] & (SORT_STRICT | SORT_FREE) == 0
                        && r.nbound + (f.dumpos[j] - dbase) < 55
                }
                P_HYP => expr(f.sval[s0]) && provable(&f, f.sval[s0]),
                P_SAVE => f.sval[s0] != BAD,
                P_CONV => expr(f.sval[s0]) && f.sval[s0 + 1] != BAD && f.sval[s0 + 1] & V_PROOF != 0,
                P_UNFOLD => expr(f.sval[s0]),
                P_END => {
                    let tk = f.stok[f.sid[j] as usize] as usize;
                    let v = f.sval[s0];
                    // END must be the statement's last token.
                    f.stok.get(f.sid[j] as usize + 1).map_or(n, |&x| x as usize) == j + 1
                        && f.dbef[j].wrapping_sub(f.dbef[tk]) == 1
                        && v != BAD
                        && (v & V_PROOF != 0) != r.is_axiom
                        && provable(&f, v)
                        && f.hyppos[j] - f.hyppos[tk] == r.nhyps
                }
                _ => true,
            };
            if !ok {
                f.bad(j);
            }
        }

        f.phase = "D";
        // ---- D: V(e) for terms, only in statements that have bound
        // variables or dummies. (Sequential here; fixpoint iteration on GPU.)
        f.deps = vec![0; n];
        for s in 0..ns {
            if !rows[s].eligible || f.fail[s] || !f.needs_deps(s) {
                continue;
            }
            let end = if s + 1 < ns { f.stok[s + 1] as usize } else { n };
            for j in f.stok[s] as usize..end {
                if is_term(f.op[j]) {
                    let mut acc = 0;
                    for i in 0..f.nslots[j] {
                        acc |= f.vdeps(f.sval[(f.slotbase[j] + i) as usize], &rows[s], j);
                    }
                    f.deps[j] = acc;
                }
            }
        }

        f.phase = "C1";
        // ---- C1: conversion regions, one sequential walk per Conv.
        let nc = f.convlist.len();
        f.cown = vec![BAD; nc];
        f.cinfo = vec![BAD; nc];
        for p0 in 0..nc {
            let k = f.convlist[p0] as usize;
            if f.op[k] != P_CONV || f.fail[f.sid[k] as usize] {
                continue;
            }
            let s0 = f.slotbase[k] as usize;
            let floor = f.dbef[k] + f.delta[k];
            let mut st: Vec<(u32, u32)> = vec![(f.sval[s0] & V_ID, f.sval[s0 + 1] & V_ID)];
            f.cown[p0] = p0 as u32;
            let mut ok = true;
            let mut p = p0 + 1;
            while p < nc {
                let j = f.convlist[p] as usize;
                if f.sid[j] != f.sid[k] || f.op[j] == P_CONV {
                    break;
                }
                f.cown[p] = p0 as u32;
                let is_unfold = f.op[j] == P_UNFOLD;
                let Some((a, b)) = st.pop() else { ok = false; break };
                if f.dbef[j] != floor + is_unfold as i32 {
                    ok = false;
                    break;
                }
                let term_node = |f: &Flat, v: u32| v & V_VAR == 0 && is_term(f.op[v as usize]);
                match f.op[j] {
                    P_REFL => ok = a == b,
                    P_SYMM => st.push((b, a)),
                    P_CONG => {
                        if term_node(&f, a) && term_node(&f, b) && f.data[a as usize] == f.data[b as usize] {
                            let na = t.terms[f.data[a as usize] as usize].nargs;
                            if st.len() + na as usize > MAX_OBLIG {
                                ok = false;
                            } else {
                                for i in (0..na).rev() {
                                    st.push((f.arg(a, i), f.arg(b, i)));
                                }
                            }
                        } else {
                            ok = false;
                        }
                    }
                    _ => {
                        // Unfold: the unify job (U) checks the definition body.
                        if term_node(&f, a) {
                            f.cinfo[p] = a;
                            st.push((f.sval[f.slotbase[j] as usize] & V_ID, b));
                        } else {
                            ok = false;
                        }
                    }
                }
                if !ok {
                    break;
                }
                p += 1;
            }
            if !ok || !st.is_empty() {
                f.bad(k);
            }
        }

        f.phase = "C2";
        // ---- C2: every conversion command belongs to a region, and nothing
        // reaches below a region's floor while it is open.
        for j in 0..n {
            if !f.row(j).eligible || f.fail[f.sid[j] as usize] {
                continue;
            }
            let cbase = f.cpos[f.stok[f.sid[j] as usize] as usize];
            if f.flags[j] & FL_CONV != 0 {
                if f.cown[f.cpos[j] as usize] == BAD {
                    f.bad(j);
                }
            } else if f.cpos[j] > cbase && (f.cpos[j] as usize) < nc {
                // Between two conversion commands of the same region?
                let nx = f.convlist[f.cpos[j] as usize] as usize;
                if f.sid[nx] == f.sid[j] && f.op[nx] != P_CONV {
                    let own = f.cown[f.cpos[j] as usize - 1];
                    if own == BAD {
                        f.bad(j);
                    } else {
                        let k = f.convlist[own as usize] as usize;
                        let floor = f.dbef[k] + f.delta[k];
                        if f.dbef[j] - (f.nslots[j] as i32) < floor {
                            f.bad(j);
                        }
                    }
                }
            }
        }

        f.phase = "U";
        // ---- U: unification jobs (theorem applications, statement ends,
        // unfoldings). Each is independent and read-only.
        let mut scratch: Vec<u32> = Vec::new();
        for j in 0..n {
            let s = f.sid[j] as usize;
            if !rows[s].eligible || f.fail[s] {
                continue;
            }
            let r = rows[s];
            let s0 = f.slotbase[j];
            let ok = match f.op[j] {
                P_THM | P_THM_SAVE => {
                    let th = &t.thms[f.data[j] as usize];
                    let (na, nh) = (th.nargs, th.aux);
                    let sv = |i: u32| f.sval[(s0 + i) as usize];
                    let hyps_ok = (0..nh).all(|i| sv(i) != BAD && sv(i) & V_PROOF != 0);
                    let args_ok = (nh..=nh + na).all(|i| sv(i) != BAD && sv(i) & V_PROOF == 0);
                    hyps_ok
                        && args_ok
                        && f.thm_args_ok(th, &r, j, |i| sv(nh + i), f.needs_deps(s))
                        && f.unify(th, &mut scratch, sv(nh + na) & V_ID, |i| sv(nh + i) & V_ID, |k| sv(nh - 1 - k) & V_ID, &r, j)
                }
                P_END => {
                    let th = &t.thms[r.n_thms as usize];
                    let hb = f.hyppos[f.stok[s] as usize];
                    let target = f.sval[s0 as usize] & V_ID;
                    f.unify(th, &mut scratch, target, |i| V_VAR | i, |k| {
                        let h = f.hyplist[(hb + r.nhyps - 1 - k) as usize];
                        f.sval[f.slotbase[h as usize] as usize] & V_ID
                    }, &r, j)
                }
                P_UNFOLD => {
                    let a = f.cinfo[f.cpos[j] as usize];
                    a != BAD && {
                        let tr = &t.terms[f.data[a as usize] as usize];
                        tr.flags & (F_DEF | F_WEIRD) == F_DEF
                            && f.unify(tr, &mut scratch, f.sval[s0 as usize] & V_ID, |i| f.arg(a, i), |_| BAD, &r, j)
                    }
                }
                _ => true,
            };
            if !ok {
                f.phase = match f.op[j] { P_END => "U-end", P_UNFOLD => "U-unfold", _ => "U-thm" };
                f.fails(s);
            }
        }
        if std::env::var("MM0_WHY").is_ok() {
            let mut h = std::collections::BTreeMap::new();
            for s in 0..ns {
                if f.fail[s] {
                    *h.entry(f.why[s]).or_insert(0) += 1;
                    if f.why[s] != "ineligible" && h[f.why[s]] <= 2 {
                        eprintln!("  first {}: stmt at {:#X}", f.why[s], rows[s].off);
                    }
                }
            }
            eprintln!("flat failures: {h:?}");
        }

        (0..ns).map(|s| rows[s].eligible && !f.fail[s]).collect()
    }

    /// Sort, boundness and disjoint-variable checks of a theorem application.
    fn thm_args_ok(&self, th: &Row, r: &SRow, j: usize, arg: impl Fn(u32) -> u32, deps: bool) -> bool {
        for i in 0..th.nargs {
            let target = self.t.binders[(th.bind + i) as usize];
            if !sorts_compatible(self.ty_upper(arg(i), r), target) {
                return false;
            }
        }
        if !deps {
            return true;
        }
        let mut bound: Vec<u64> = Vec::new();
        for i in 0..th.nargs {
            let target = self.t.binders[(th.bind + i) as usize];
            let di = self.vdeps(arg(i), r, j);
            if target & TYPE_BOUND_MASK != 0 {
                if (0..i).any(|k| self.vdeps(arg(k), r, j) & di != 0) {
                    return false;
                }
                bound.push(di);
            } else if bound.iter().enumerate().any(|(k, dk)| target & (1 << k) == 0 && dk & di != 0) {
                return false;
            }
        }
        true
    }

    /// Match a decoded unify stream against `target`.
    #[allow(clippy::too_many_arguments)]
    fn unify(
        &self,
        row: &Row,
        scratch: &mut Vec<u32>,
        target: u32,
        uarg: impl Fn(u32) -> u32,
        hyp: impl Fn(u32) -> u32,
        r: &SRow,
        j: usize,
    ) -> bool {
        scratch.clear();
        scratch.resize(row.ulen as usize, BAD);
        let us = &self.t.ucmds[row.ustart as usize..(row.ustart + row.ulen) as usize];
        for (u, c) in us.iter().enumerate() {
            let argpos = c.w0 >> 8;
            let n = if c.parent != ROOT {
                self.arg(scratch[c.parent as usize], argpos)
            } else if argpos == 0 {
                target
            } else {
                hyp(argpos - 1)
            };
            match (c.w0 & 0xFF) as u8 {
                U_TERM | U_TERM_SAVE => {
                    if n & V_VAR != 0 || !is_term(self.op[n as usize]) || self.data[n as usize] != c.data {
                        return false;
                    }
                    scratch[u] = n;
                }
                U_REF => {
                    let want = if c.aux == NONE { uarg(c.data) } else { scratch[c.aux as usize] };
                    if n != want {
                        return false;
                    }
                }
                _ => {
                    // UDummy: a bound variable of the right sort, disjoint
                    // from the arguments and the earlier dummies.
                    if n & V_VAR == 0 && self.op[n as usize] != P_DUMMY {
                        return false;
                    }
                    if self.ty_upper(n, r) >> 56 != (0x80 | c.data as u64) {
                        return false;
                    }
                    let dn = self.vdeps(n, r, j);
                    if (0..row.nargs).any(|i| self.vdeps(uarg(i), r, j) & dn != 0) {
                        return false;
                    }
                    let mut pd = c.aux;
                    while pd != NONE {
                        if self.vdeps(scratch[pd as usize], r, j) & dn != 0 {
                            return false;
                        }
                        pd = us[pd as usize].aux;
                    }
                    scratch[u] = n;
                }
            }
        }
        true
    }
}
