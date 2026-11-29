//! `.mm0` specification matching: checks that the public statements of an
//! MMB file are exactly the statements of a `.mm0` text, in order.
//!
//! This is a port of mm0-c's `parser.c`. The contract is the same as for the
//! proof checker: accept only if mm0-c (with its capacity limits raised)
//! would accept. Where mm0-c reads uninitialised or stale memory (unify
//! commands it does not know, references past the unify heap, notation
//! arguments that no literal fills, variables without a name) this port
//! rejects instead.
//!
//! mm0-c interleaves parsing with proof checking, one statement at a time.
//! Here the work is split in two:
//!
//! 1. A sequential *skeleton* pass walks the text. It executes the commands
//!    that change parser state (sorts, delimiters, notations, coercions),
//!    records the name of every term/def/axiom/theorem, and only *guesses*
//!    where each of those statements ends.
//! 2. A *statement* pass parses each term/def/axiom/theorem with the real
//!    parser, against the environment in force where it starts, and matches
//!    it with the MMB tables. Statements are independent, so this pass runs
//!    in parallel.
//!
//! The guess in step 1 carries no trust: the real parser starts at the
//! statement's first byte, sees the whole text, and must stop exactly at the
//! guessed end. By induction the statement boundaries are then the ones a
//! sequential parse would find.

use crate::mmb::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
pub struct Fx(u64);
impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, b: &[u8]) {
        const K: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut h = self.0;
        let mut it = b.chunks_exact(8);
        for c in &mut it {
            h = (h.rotate_left(5) ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(K);
        }
        let r = it.remainder();
        if !r.is_empty() {
            let mut w = [0u8; 8];
            w[..r.len()].copy_from_slice(r);
            h = (h.rotate_left(5) ^ u64::from_le_bytes(w) ^ ((r.len() as u64) << 59)).wrapping_mul(K);
        }
        self.0 = h;
    }
}
type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

type Res<T> = Result<T, (usize, &'static str)>;

macro_rules! ens {
    ($s:expr, $msg:expr, $c:expr) => {
        if !$c {
            return Err(($s.p, $msg));
        }
    };
}

const KW_AXIOM: u8 = 1;
const KW_COERCION: u8 = 2;
const KW_DEF: u8 = 3;
const KW_DELIMITER: u8 = 4;
const KW_FREE: u8 = 5;
const KW_INFIXL: u8 = 6;
const KW_INFIXR: u8 = 7;
const KW_MAX: u8 = 9;
const KW_NOTATION: u8 = 10;
const KW_OUTPUT: u8 = 11;
const KW_PREC: u8 = 12;
const KW_PREFIX: u8 = 13;
const KW_PROVABLE: u8 = 14;
const KW_PURE: u8 = 15;
const KW_SORT: u8 = 16;
const KW_STRICT: u8 = 17;
const KW_TERM: u8 = 18;
const KW_THEOREM: u8 = 19;

const KEYWORDS: [(&[u8], u8); 18] = [
    (b"axiom", KW_AXIOM),
    (b"coercion", KW_COERCION),
    (b"def", KW_DEF),
    (b"delimiter", KW_DELIMITER),
    (b"free", KW_FREE),
    (b"infixl", KW_INFIXL),
    (b"infixr", KW_INFIXR),
    (b"max", KW_MAX),
    (b"notation", KW_NOTATION),
    (b"output", KW_OUTPUT),
    (b"prec", KW_PREC),
    (b"prefix", KW_PREFIX),
    (b"provable", KW_PROVABLE),
    (b"pure", KW_PURE),
    (b"sort", KW_SORT),
    (b"strict", KW_STRICT),
    (b"term", KW_TERM),
    (b"theorem", KW_THEOREM),
];

fn ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}
fn ident_rest(c: u8) -> bool {
    ident_start(c) || c.is_ascii_digit()
}
fn is_ws(c: u8) -> bool {
    c == b'\n' || c == b' '
}

/// The text and a cursor. The text contains no NUL byte, so `cur() == 0`
/// means end of input, as in mm0-c's NUL-terminated buffer.
#[derive(Clone, Copy)]
struct Lx<'a> {
    s: &'a [u8],
    p: usize,
}

impl<'a> Lx<'a> {
    #[inline(always)]
    fn at(&self, i: usize) -> u8 {
        *self.s.get(self.p + i).unwrap_or(&0)
    }
    #[inline(always)]
    fn cur(&self) -> u8 {
        self.at(0)
    }
    /// Whitespace and `--` comments (outside math strings).
    fn ws(&mut self) {
        loop {
            let c = self.cur();
            if c == b'-' && self.at(1) == b'-' {
                self.p += 2;
                loop {
                    let c = self.cur();
                    if c == 0 {
                        return;
                    }
                    self.p += 1;
                    if c == b'\n' {
                        break;
                    }
                }
            } else if is_ws(c) {
                self.p += 1;
            } else {
                return;
            }
        }
    }
    /// Whitespace inside a math string: no comments.
    fn mws(&mut self) {
        while is_ws(self.cur()) {
            self.p += 1;
        }
    }
    fn ch(&mut self, c: u8) -> bool {
        if self.cur() == c {
            self.p += 1;
            self.ws();
            true
        } else {
            false
        }
    }
    fn kw(&mut self) -> u8 {
        let rest = &self.s[self.p.min(self.s.len())..];
        for (k, v) in KEYWORDS {
            if rest.starts_with(k) && !ident_rest(self.at(k.len())) {
                self.p += k.len();
                self.ws();
                return v;
            }
        }
        0
    }
    /// An identifier (None if the cursor is not at one) and whether it is `_`.
    fn ident(&mut self) -> Option<(&'a [u8], bool)> {
        if !ident_start(self.cur()) {
            return None;
        }
        let a = self.p;
        while ident_rest(self.cur()) {
            self.p += 1;
        }
        let id = &self.s[a..self.p];
        self.ws();
        Some((id, id == b"_"))
    }
    /// mm0-c `lookup_ident` / `parse_new_ident`: an identifier other than `_`.
    fn name(&mut self) -> Res<&'a [u8]> {
        match self.ident() {
            Some((id, false)) => Ok(id),
            _ => Err((self.p, "expecting an identifier")),
        }
    }
    fn prec(&mut self) -> Res<u16> {
        let c = self.cur();
        if !c.is_ascii_digit() {
            ens!(self, "expected a number or 'max'", self.kw() == KW_MAX);
            return Ok(u16::MAX);
        }
        let mut val = (c - b'0') as u16;
        loop {
            self.p += 1;
            let c = self.cur();
            if !c.is_ascii_digit() {
                ens!(self, "invalid number", !ident_rest(c));
                self.ws();
                return Ok(val);
            }
            ens!(self, "number out of range", val < 0xFFFF / 10);
            val = val * 10 + (c - b'0') as u16;
        }
    }
}

const NONE: u32 = u32::MAX;
const DELIM_LEFT: u8 = 1;
const DELIM_RIGHT: u8 = 2;
/// The pseudo-sort that every provable sort coerces to.
const PROV: u8 = 128;

#[derive(Clone)]
struct Tok {
    prefix: u32,
    infix: Option<(u32, bool)>,
    prec: u16,
    prec_set: bool,
}

#[derive(Clone, Copy)]
enum Lit {
    Const(u32),
    Var(u32, u16),
}

#[derive(Clone)]
struct Prefix {
    term: u32,
    nargs: u32,
    lits: Vec<Lit>,
}

#[derive(Clone, Copy)]
enum Coe {
    One(u32),
    Trans(u8),
    Prov,
}

/// Everything a notation-like command can change.
#[derive(Clone)]
struct Env {
    delims: [u8; 256],
    toks: Map<Box<[u8]>, u32>,
    info: Vec<Tok>,
    prefixes: Vec<Prefix>,
    coes: Map<(u8, u8), Coe>,
    assoc: Map<u16, bool>,
}

impl Env {
    fn new() -> Env {
        let mut delims = [0u8; 256];
        delims[b' ' as usize] = DELIM_RIGHT;
        delims[b'\n' as usize] = DELIM_RIGHT;
        delims[b'$' as usize] = DELIM_RIGHT;
        Env { delims, toks: Map::default(), info: vec![], prefixes: vec![], coes: Map::default(), assoc: Map::default() }
    }

    /// mm0-c `parse_new_token`: `$ tok $` in a notation command.
    fn new_token(&mut self, lx: &mut Lx) -> Res<u32> {
        ens!(lx, "expecting '$'", lx.cur() == b'$');
        lx.p += 1;
        lx.mws();
        let a = lx.p;
        let c = lx.cur();
        ens!(lx, "expecting token character", c != b'$' && c != 0);
        loop {
            lx.p += 1;
            let c = lx.cur();
            ens!(lx, "unexpected end of file", c != 0);
            if is_ws(c) || c == b'$' {
                break;
            }
        }
        let tok = &lx.s[a..lx.p];
        lx.mws();
        ens!(lx, "expecting '$'", lx.ch(b'$'));
        ens!(lx, "parentheses are not valid tokens", tok != b"(" && tok != b")");
        if let Some(&i) = self.toks.get(tok) {
            return Ok(i);
        }
        let i = self.info.len() as u32;
        self.info.push(Tok { prefix: NONE, infix: None, prec: 0, prec_set: false });
        self.toks.insert(tok.into(), i);
        Ok(i)
    }

    fn set_prec(&mut self, lx: &Lx, tk: u32, pr: u16) -> Res<()> {
        let t = &mut self.info[tk as usize];
        if t.prec_set {
            ens!(lx, "precedence mismatch", t.prec == pr);
        } else {
            t.prec_set = true;
            t.prec = pr;
        }
        Ok(())
    }

    fn insert_assoc(&mut self, lx: &Lx, pr: u16, rassoc: bool) -> Res<()> {
        let r = *self.assoc.entry(pr).or_insert(rassoc);
        ens!(lx, "precedence level is both left and right assoc", r == rassoc);
        Ok(())
    }

    fn coe(&self, a: u8, b: u8) -> Option<Coe> {
        self.coes.get(&(a, b)).copied()
    }

    fn delimiter(&mut self, lx: &mut Lx) -> Res<()> {
        ens!(lx, "expecting '$'", lx.cur() == b'$');
        lx.p += 1;
        lx.mws();
        let start = lx.p;
        let side = |lx: &mut Lx, delims: &mut [u8; 256], bit: u8| -> Res<()> {
            while !lx.ch(b'$') {
                let c = lx.cur();
                ens!(lx, "unexpected end of file", c != 0);
                delims[c as usize] |= bit;
                lx.p += 1;
                let w = lx.cur();
                ens!(lx, "multi-character delimiters not supported", is_ws(w) || w == b'$');
                lx.mws();
            }
            Ok(())
        };
        side(lx, &mut self.delims, DELIM_LEFT)?;
        if lx.cur() == b';' {
            lx.p = start;
        } else {
            ens!(lx, "expecting '$' or ';'", lx.cur() == b'$');
            lx.p += 1;
            lx.mws();
        }
        side(lx, &mut self.delims, DELIM_RIGHT)?;
        ens!(lx, "expecting ';'", lx.ch(b';'));
        Ok(())
    }

    fn coercion(&mut self, lx: &Lx, term: u32, s1: u8, s2: u8, nsorts: u8) -> Res<()> {
        for sl in 0..nsorts {
            if self.coe(sl, s1).is_some() {
                ens!(lx, "coercion cycle detected", sl != s2);
                ens!(lx, "coercion diamond detected", self.coe(sl, s2).is_none());
                self.coes.insert((sl, s2), Coe::Trans(s1));
            }
        }
        ens!(lx, "coercion cycle detected", s1 != s2);
        ens!(lx, "coercion diamond detected", self.coe(s1, s2).is_none());
        self.coes.insert((s1, s2), Coe::One(term));
        for sr in 0..nsorts {
            if self.coe(s2, sr).is_some() {
                ens!(lx, "coercion cycle detected", s1 != sr);
                ens!(lx, "coercion diamond detected", self.coe(s1, sr).is_none());
                self.coes.insert((s1, sr), Coe::Trans(s2));
            }
        }
        if self.coe(s2, PROV).is_some() {
            ens!(lx, "coercion diamond to provable detected", self.coe(s1, PROV).is_none());
            self.coes.insert((s1, PROV), Coe::Trans(s2));
        }
        Ok(())
    }
}

/// Names declared by the specification, with the MMB index they stand for.
/// A name is visible to a statement iff its index is below the statement's
/// limit, i.e. iff it was declared earlier.
#[derive(Default)]
struct Names<'a> {
    sorts: Map<&'a [u8], u8>,
    terms: Map<&'a [u8], u32>,
}

/// An expression is a variable (`VAR | index`), a term node (an offset into
/// the store: term id, then the arguments), or `HOLE`.
const VAR: u32 = 1 << 31;
const HOLE: u32 = u32::MAX;

/// Per-thread scratch for parsing one statement.
#[derive(Default)]
pub struct St<'a> {
    vars: Map<&'a [u8], u32>,
    var_sorts: Vec<u8>,
    num_vars: u32,
    store: Vec<u32>,
    ustack: Vec<u32>,
    uheap: Vec<u32>,
    eq: Vec<(u32, u32)>,
    dummy_used: Vec<bool>,
}

struct Ps<'a, 'e> {
    lx: Lx<'a>,
    m: &'e Mmb<'e>,
    names: &'e Names<'a>,
    env: &'e Env,
    lim_sort: u32,
    lim_term: u32,
    st: &'e mut St<'a>,
}

impl<'a, 'e> Ps<'a, 'e> {
    fn sort(&mut self) -> Res<u8> {
        let id = self.lx.name()?;
        match self.names.sorts.get(id) {
            Some(&s) if (s as u32) < self.lim_sort => Ok(s),
            _ => Err((self.lx.p, "expecting sort")),
        }
    }

    fn var(&mut self) -> Res<u32> {
        let id = self.lx.name()?;
        match self.st.vars.get(id) {
            Some(&v) => Ok(v),
            None => Err((self.lx.p, "expecting variable")),
        }
    }

    fn arg_type(&self, p_args: u32, i: u32) -> u64 {
        rd64(self.m.d, p_args as usize + 8 * i as usize)
    }

    fn arg_sort(&self, term: u32, i: u32) -> u8 {
        ((self.arg_type(self.m.terms[term as usize].p_args, i) >> 56) & 0x7F) as u8
    }

    /// A math token: up to a delimiter, then trailing whitespace.
    fn token(&mut self) -> Res<&'a [u8]> {
        let lx = &mut self.lx;
        let mut c = lx.cur();
        ens!(lx, "expecting token", c != b'$' && c != 0);
        let a = lx.p;
        loop {
            lx.p += 1;
            if self.env.delims[c as usize] & DELIM_LEFT != 0 {
                break;
            }
            c = lx.cur();
            ens!(lx, "unexpected end of file", c != 0);
            if self.env.delims[c as usize] & DELIM_RIGHT != 0 {
                break;
            }
        }
        let t = &lx.s[a..lx.p];
        lx.mws();
        Ok(t)
    }

    fn alloc(&mut self, term: u32, nargs: u32) -> Res<u32> {
        let e = self.st.store.len();
        ens!(self.lx, "parser store overflow", e + 1 + nargs as usize <= (VAR - 1) as usize);
        self.st.store.push(term);
        self.st.store.resize(e + 1 + nargs as usize, HOLE);
        Ok(e as u32)
    }

    fn coerce(&mut self, e: u32, sort: u8, tgt: u8) -> Res<u32> {
        if sort == tgt {
            return Ok(e);
        }
        match self.env.coe(sort, tgt) {
            Some(Coe::One(term)) => {
                let n = self.alloc(term, 1)?;
                self.st.store[n as usize + 1] = e;
                Ok(n)
            }
            Some(Coe::Trans(mid)) => {
                let e = self.coerce(e, sort, mid)?;
                self.coerce(e, mid, tgt)
            }
            Some(Coe::Prov) => Ok(e),
            None => Err((self.lx.p, "type mismatch")),
        }
    }

    fn expr_to(&mut self, prec: u16, tgt: u8) -> Res<u32> {
        let (e, s) = self.expr(prec)?;
        self.coerce(e, s, tgt)
    }

    fn prefix_expr(&mut self, prec: u16) -> Res<(u32, u8)> {
        const APP_PREC: u16 = 1024;
        let t = self.token()?;
        if t == b"(" {
            let e = self.expr(0)?;
            ens!(self.lx, "expecting ')'", self.token()? == b")");
            return Ok(e);
        }
        let env = self.env;
        if let Some(&tk) = env.toks.get(t) {
            let info = &env.info[tk as usize];
            if info.prefix != NONE {
                ens!(self.lx, "expecting prefix expression, precedence mismatch", info.prec >= prec);
                let pfx = &env.prefixes[info.prefix as usize];
                let e = self.alloc(pfx.term, pfx.nargs)?;
                for lit in &pfx.lits {
                    match *lit {
                        Lit::Const(c) => {
                            let t = self.token()?;
                            ens!(self.lx, "expecting notation token", env.toks.get(t) == Some(&c));
                        }
                        Lit::Var(v, p) => {
                            let s = self.arg_sort(pfx.term, v);
                            let a = self.expr_to(p, s)?;
                            self.st.store[(e + 1 + v) as usize] = a;
                        }
                    }
                }
                return Ok((e, self.m.terms[pfx.term as usize].sort & 0x7F));
            }
        }
        if let Some(&v) = self.st.vars.get(t) {
            return Ok((VAR | v, self.st.var_sorts[v as usize]));
        }
        let term = match self.names.terms.get(t) {
            Some(&id) if id < self.lim_term => id,
            _ => return Err((self.lx.p, "expecting prefix expression, unrecognized token")),
        };
        let tm = self.m.terms[term as usize];
        let nargs = tm.nargs as u32;
        let e = self.alloc(term, nargs)?;
        if nargs > 0 {
            ens!(self.lx, "unexpected application at this precedence", prec <= APP_PREC);
            for i in 0..nargs {
                let s = self.arg_sort(term, i);
                let a = self.expr_to(u16::MAX, s)?;
                self.st.store[(e + 1 + i) as usize] = a;
            }
        }
        Ok((e, tm.sort & 0x7F))
    }

    /// The infix operator at the cursor, if the next token is one. Does not
    /// move the cursor.
    fn peek_infix(&mut self) -> Res<Option<(u16, u32, bool)>> {
        let c = self.lx.cur();
        if c == b'$' || c == 0 {
            return Ok(None);
        }
        let save = self.lx.p;
        let t = self.token()?;
        self.lx.p = save;
        Ok(self.env.toks.get(t).and_then(|&tk| {
            let info = &self.env.info[tk as usize];
            info.infix.map(|(term, r)| (info.prec, term, r))
        }))
    }

    fn lhs_expr(&mut self, prec: u16, mut lhs: (u32, u8)) -> Res<(u32, u8)> {
        while let Some((p1, term, rassoc)) = self.peek_infix()? {
            if p1 < prec {
                break;
            }
            self.token()?;
            let p2 = if rassoc { p1 } else { p1 + 1 };
            let mut rhs = self.prefix_expr(p2)?;
            while let Some((q, _, _)) = self.peek_infix()? {
                if q < p2 {
                    break;
                }
                rhs = self.lhs_expr(q, rhs)?;
            }
            let e = self.alloc(term, 2)?;
            let (s0, s1) = (self.arg_sort(term, 0), self.arg_sort(term, 1));
            let a = self.coerce(lhs.0, lhs.1, s0)?;
            let b = self.coerce(rhs.0, rhs.1, s1)?;
            self.st.store[e as usize + 1] = a;
            self.st.store[e as usize + 2] = b;
            lhs = (e, self.m.terms[term as usize].sort & 0x7F);
        }
        Ok(lhs)
    }

    fn expr(&mut self, prec: u16) -> Res<(u32, u8)> {
        let e = self.prefix_expr(prec)?;
        self.lhs_expr(prec, e)
    }

    /// mm0-c `binders`. `ret` is the declared return type for a term or def.
    /// Returns the hypotheses and conclusion of a theorem, in text order.
    fn binders(&mut self, kind: u8, num_args: u32, pa: u32, ret: u64) -> Res<Vec<u32>> {
        self.st.store.clear();
        self.st.vars.clear();
        self.st.var_sorts.clear();
        self.st.var_sorts.resize(num_args as usize, 0xFF);
        self.st.num_vars = num_args;
        let mut hyps: Vec<u32> = Vec::new();
        let mut arg_idx = 0u32;
        while !self.lx.ch(b':') {
            let curly = self.lx.ch(b'{');
            ens!(self.lx, "expecting an argument binder", curly || self.lx.ch(b'('));
            let close = if curly { b'}' } else { b')' };
            let mut group_start = arg_idx;
            let dummy_start = self.st.num_vars;

            // look ahead: is this a hypothesis binder?
            let save = self.lx.p;
            while !self.lx.ch(b':') {
                self.lx.ch(b'.');
                ens!(self.lx, "expecting identifier", self.lx.ident().is_some());
            }
            let is_hyp = self.lx.cur() == b'$';
            self.lx.p = save;

            let mut names = 0u32;
            while !self.lx.ch(b':') {
                let dummy = self.lx.ch(b'.');
                let i = if dummy {
                    ens!(self.lx, "dummies are only allowed in defs", kind == KW_DEF);
                    ens!(self.lx, "variable number overflow", self.st.num_vars < VAR - 2);
                    self.st.num_vars += 1;
                    self.st.var_sorts.push(0xFF);
                    self.st.num_vars - 1
                } else {
                    names += 1;
                    arg_idx + names - 1
                };
                let (id, blank) = match self.lx.ident() {
                    Some(x) => x,
                    None => return Err((self.lx.p, "expecting identifier")),
                };
                if !blank && !is_hyp {
                    ens!(self.lx, "hypotheses must follow variables", hyps.is_empty());
                    ens!(self.lx, "too many arguments", dummy || i < num_args);
                    ens!(self.lx, "variable shadowing is not allowed", self.st.vars.insert(id, i).is_none());
                }
            }
            if self.lx.cur() == b'$' {
                self.lx.p += 1;
                self.lx.mws();
                ens!(self.lx, "hypotheses are only allowed in axioms/theorems", kind == KW_THEOREM);
                ens!(self.lx, "hypotheses are only allowed in regular binders", !curly);
                let e = self.expr_to(0, PROV)?;
                ens!(self.lx, "expecting '$)'", self.lx.ch(b'$') && self.lx.ch(b')'));
                for _ in 0..names {
                    hyps.push(e);
                }
            } else {
                arg_idx += names;
                ens!(self.lx, "too many arguments", arg_idx <= num_args);
                let sort = self.sort()?;
                let mut ty = (sort as u64) << 56 | (curly as u64) << 63;
                if !self.lx.ch(close) {
                    ens!(self.lx, "bound variables should not have dependencies", !curly);
                    ens!(self.lx, "dummies should not have dependencies", dummy_start == self.st.num_vars);
                    loop {
                        let v = self.var()?;
                        ens!(self.lx, "expecting variable", v < group_start);
                        let t = self.arg_type(pa, v);
                        ens!(self.lx, "expecting bound variable", t & TYPE_BOUND_MASK != 0);
                        ty |= t & TYPE_DEPS_MASK;
                        if self.lx.ch(close) {
                            break;
                        }
                    }
                }
                while group_start < arg_idx {
                    let t = self.arg_type(pa, group_start);
                    ens!(self.lx, "variable type does not match theorem", ty == if curly { t & TYPE_UPPER_MASK } else { t });
                    self.st.var_sorts[group_start as usize] = sort;
                    group_start += 1;
                }
                for d in dummy_start..self.st.num_vars {
                    self.st.var_sorts[d as usize] = sort;
                }
            }
        }

        loop {
            if self.lx.cur() == b'$' {
                self.lx.p += 1;
                self.lx.mws();
                ens!(self.lx, "hypotheses are only allowed in axioms/theorems", kind == KW_THEOREM);
                let e = self.expr_to(0, PROV)?;
                ens!(self.lx, "expecting '$'", self.lx.ch(b'$'));
                hyps.push(e);
                if !self.lx.ch(b'>') {
                    break;
                }
            } else {
                ens!(self.lx, "hypotheses must follow variables", hyps.is_empty());
                let sort = self.sort()?;
                let mut ty = (sort as u64) << 56;
                while ident_start(self.lx.cur()) {
                    let v = self.var()?;
                    ens!(self.lx, "expecting variable", v < arg_idx);
                    let t = self.arg_type(pa, v);
                    ens!(self.lx, "expecting bound variable", t & TYPE_BOUND_MASK != 0);
                    ty |= t & TYPE_DEPS_MASK;
                }
                if self.lx.ch(b'>') {
                    ens!(self.lx, "incorrect number of arguments", arg_idx < num_args);
                    ens!(self.lx, "variable type does not match theorem", ty == self.arg_type(pa, arg_idx));
                    arg_idx += 1;
                } else {
                    ens!(self.lx, "the return type of a theorem should be a statement", kind != KW_THEOREM);
                    ens!(self.lx, "return type does not match theorem", ty == ret);
                    break;
                }
            }
        }
        ens!(self.lx, "incorrect number of arguments", arg_idx == num_args);
        Ok(hyps)
    }

    fn deep_eq(&mut self, e1: u32, e2: u32) -> Res<()> {
        let st = &mut *self.st;
        st.eq.clear();
        st.eq.push((e1, e2));
        while let Some((a, b)) = st.eq.pop() {
            ens!(self.lx, "expression mismatch", a != HOLE && b != HOLE);
            if a == b {
                continue;
            }
            // distinct variables, or a variable against a term
            ens!(self.lx, "expression mismatch", (a | b) & VAR == 0);
            let term = st.store[a as usize];
            ens!(self.lx, "expression mismatch", term == st.store[b as usize]);
            for i in 1..=self.m.terms[term as usize].nargs as u32 {
                st.eq.push((st.store[(a + i) as usize], st.store[(b + i) as usize]));
            }
        }
        Ok(())
    }

    /// mm0-c `check_expr`: run the unify stream at `p` against the parsed
    /// target and hypotheses (which are consumed from the back).
    fn check_expr(&mut self, num_args: u32, mut p: usize, tgt: u32, mut hyps: Vec<u32>) -> Res<()> {
        let bad = |lx: &Lx, msg| -> Res<()> { Err((lx.p, msg)) };
        self.st.ustack.clear();
        self.st.ustack.push(tgt);
        self.st.uheap.clear();
        self.st.uheap.extend((0..num_args).map(|i| VAR | i));
        self.st.dummy_used.clear();
        self.st.dummy_used.resize(self.st.num_vars as usize, false);
        loop {
            let Ok((op, data, sz)) = unpack(self.m.d, p) else { return bad(&self.lx, "unify command out of range") };
            p += sz;
            if op == P_END {
                ens!(self.lx, "unfinished hypothesis stack", hyps.is_empty());
                ens!(self.lx, "unfinished unify stack", self.st.ustack.is_empty());
                return Ok(());
            }
            if op == U_HYP {
                ens!(self.lx, "unfinished unify stack", self.st.ustack.is_empty());
                let Some(h) = hyps.pop() else { return bad(&self.lx, "hypothesis number mismatch") };
                self.st.ustack.push(h);
                continue;
            }
            let Some(e) = self.st.ustack.pop() else { return bad(&self.lx, "unify stack underflow") };
            match op {
                U_REF => {
                    let Some(&h) = self.st.uheap.get(data as usize) else { return bad(&self.lx, "unify heap reference out of range") };
                    self.deep_eq(h, e)?;
                }
                U_TERM | U_TERM_SAVE => {
                    ens!(self.lx, "store type error", e & VAR == 0);
                    ens!(self.lx, "unify failure at term", self.st.store[e as usize] == data);
                    let n = self.m.terms[data as usize].nargs as u32;
                    for i in (1..=n).rev() {
                        let a = self.st.store[(e + i) as usize];
                        self.st.ustack.push(a);
                    }
                    if op == U_TERM_SAVE {
                        self.st.uheap.push(e);
                    }
                }
                U_DUMMY => {
                    ens!(self.lx, "store type error", e != HOLE && e & VAR != 0);
                    let v = e & !VAR;
                    ens!(self.lx, "expected a dummy", v >= num_args);
                    ens!(self.lx, "unify failure at dummy", data == self.st.var_sorts[v as usize] as u32);
                    ens!(self.lx, "dummy variable matched twice", !self.st.dummy_used[v as usize]);
                    self.st.dummy_used[v as usize] = true;
                    self.st.uheap.push(e);
                }
                _ => return bad(&self.lx, "bad unify command"),
            }
        }
    }

    /// A term, def, axiom or theorem, from just after its name to just after
    /// its `;`. `id` is its index in the MMB term or theorem table.
    fn statement(&mut self, kw: u8, id: u32) -> Res<()> {
        if kw == KW_TERM || kw == KW_DEF {
            let t = self.m.terms[id as usize];
            let n = t.nargs as u32;
            self.binders(kw, n, t.p_args, self.arg_type(t.p_args, n))?;
            if kw == KW_DEF && self.lx.ch(b'=') {
                ens!(self.lx, "expecting '$'", self.lx.ch(b'$'));
                let e = self.expr_to(0, t.sort & 0x7F)?;
                self.check_expr(n, t.p_args as usize + 8 * (n as usize + 1), e, vec![])?;
                ens!(self.lx, "expecting '$'", self.lx.ch(b'$'));
            }
        } else {
            let t = self.m.thms[id as usize];
            let n = t.nargs as u32;
            let mut hyps = self.binders(KW_THEOREM, n, t.p_args, 0)?;
            let Some(concl) = hyps.pop() else { return Err((self.lx.p, "expecting a statement")) };
            self.check_expr(n, t.p_args as usize + 8 * n as usize, concl, hyps)?;
        }
        ens!(self.lx, "expecting ';'", self.lx.ch(b';'));
        Ok(())
    }
}

/// A term/def/axiom/theorem found by the skeleton pass.
struct Item {
    kw: u8,
    /// Just after the name.
    start: usize,
    /// Guessed end: just after the `;` and the whitespace that follows it.
    end: usize,
    id: u32,
    lim_sort: u32,
    lim_term: u32,
    env: u32,
}

/// Guess where the statement at the cursor ends, without parsing it.
fn skip_statement(lx: &mut Lx) -> Res<()> {
    let mut last = 0u8;
    loop {
        let c = lx.cur();
        match c {
            0 => return Err((lx.p, "unexpected end of file")),
            b'-' if lx.at(1) == b'-' => lx.ws(),
            b'$' => {
                lx.p += 1;
                if last == b'=' {
                    // a definition body is opened with `ch('$')`, which
                    // skips comments
                    lx.ws();
                }
                match lx.s[lx.p..].iter().position(|&c| c == b'$') {
                    Some(n) => lx.p += n + 1,
                    None => return Err((lx.s.len(), "unexpected end of file")),
                }
                last = b'$';
            }
            b';' => {
                lx.p += 1;
                lx.ws();
                return Ok(());
            }
            _ => {
                lx.p += 1;
                if !is_ws(c) {
                    last = c;
                }
            }
        }
    }
}

struct Skel<'a> {
    lx: Lx<'a>,
    envs: Vec<Env>,
    /// Some item already refers to the last environment.
    env_used: bool,
    names: Names<'a>,
    thms: Map<&'a [u8], ()>,
    items: Vec<Item>,
    nsorts: u32,
    st: St<'a>,
}

impl<'a> Skel<'a> {
    /// The environment to modify: a fresh copy if the current one is in use.
    fn env_mut(&mut self) -> usize {
        if self.env_used {
            let e = self.envs.last().unwrap().clone();
            self.envs.push(e);
            self.env_used = false;
        }
        self.envs.len() - 1
    }

    fn term_name(&mut self) -> Res<u32> {
        let id = self.lx.name()?;
        match self.names.terms.get(id) {
            Some(&t) => Ok(t),
            None => Err((self.lx.p, "unknown term")),
        }
    }

    fn sort_name(&mut self) -> Res<u8> {
        let id = self.lx.name()?;
        match self.names.sorts.get(id) {
            Some(&s) => Ok(s),
            None => Err((self.lx.p, "expecting sort")),
        }
    }

    fn simple_notation(&mut self, m: &Mmb, k: u8) -> Res<()> {
        let term = self.term_name()?;
        ens!(self.lx, "expecting ':'", self.lx.ch(b':'));
        let ei = self.env_mut();
        let env = &mut self.envs[ei];
        let tk = env.new_token(&mut self.lx)?;
        ens!(self.lx, "expecting 'prec'", self.lx.kw() == KW_PREC);
        let pr = self.lx.prec()?;
        env.set_prec(&self.lx, tk, pr)?;
        let nargs = m.terms[term as usize].nargs as u32;
        if k == KW_PREFIX {
            let lits = (0..nargs).map(|i| Lit::Var(i, if i + 1 < nargs { u16::MAX } else { pr })).collect();
            env.info[tk as usize].prefix = env.prefixes.len() as u32;
            env.prefixes.push(Prefix { term, nargs, lits });
            if nargs > 0 {
                env.insert_assoc(&self.lx, pr, true)?;
            }
        } else {
            ens!(self.lx, "expected a binary operator", nargs == 2);
            ens!(self.lx, "precedence out of range", pr < u16::MAX - 1);
            let rassoc = k == KW_INFIXR;
            env.info[tk as usize].infix = Some((term, rassoc));
            env.insert_assoc(&self.lx, pr, rassoc)?;
        }
        ens!(self.lx, "expecting ';'", self.lx.ch(b';'));
        Ok(())
    }

    fn notation(&mut self, m: &Mmb) -> Res<()> {
        let term = self.term_name()?;
        let t = m.terms[term as usize];
        let nargs = t.nargs as u32;
        let ei = self.env_mut();
        let mut ps = Ps { lx: self.lx, m, names: &self.names, env: &self.envs[ei], lim_sort: u32::MAX, lim_term: u32::MAX, st: &mut self.st };
        let ret = ps.arg_type(t.p_args, nargs);
        ps.binders(KW_TERM, nargs, t.p_args, ret)?;
        self.lx = ps.lx;
        let lx = &mut self.lx;
        let env = &mut self.envs[ei];
        ens!(lx, "expecting '='", lx.ch(b'='));
        ens!(lx, "expecting '('", lx.ch(b'('));
        let tk = env.new_token(lx)?;
        ens!(lx, "expecting ':'", lx.ch(b':'));
        let pr = lx.prec()?;
        ens!(lx, "expecting ')'", lx.ch(b')'));
        env.set_prec(lx, tk, pr)?;
        let mut lits: Vec<Lit> = Vec::new();
        // the variable literal whose precedence is not yet known
        let mut last: Option<usize> = None;
        while lx.cur() != b';' {
            if lx.ch(b'(') {
                let c = env.new_token(lx)?;
                ens!(lx, "expecting ':'", lx.ch(b':'));
                let q = lx.prec()?;
                ens!(lx, "expecting ')'", lx.ch(b')'));
                env.set_prec(lx, c, q)?;
                if let Some(l) = last.take() {
                    ens!(lx, "precedence out of range", q < u16::MAX - 1);
                    if let Lit::Var(_, p) = &mut lits[l] {
                        *p = q + 1;
                    }
                }
                lits.push(Lit::Const(c));
            } else {
                let id = lx.name()?;
                let v = match self.st.vars.get(id) {
                    Some(&v) if v < nargs => v,
                    _ => return Err((lx.p, "expecting variable")),
                };
                last = Some(lits.len());
                lits.push(Lit::Var(v, u16::MAX));
            }
            ens!(lx, "literal number overflow", lits.len() < 0xFFFF);
        }
        if let Some(l) = last {
            if let Lit::Var(_, p) = &mut lits[l] {
                *p = pr;
            }
            env.insert_assoc(lx, pr, true)?;
        }
        env.info[tk as usize].prefix = env.prefixes.len() as u32;
        env.prefixes.push(Prefix { term, nargs, lits });
        ens!(lx, "expecting ';'", lx.ch(b';'));
        Ok(())
    }

    /// The whole text, mirroring mm0-c's `parse_until` once per public MMB
    /// statement and once more for the end of the proof stream.
    fn run(&mut self, m: &Mmb, stmts: &[Stmt]) -> Res<()> {
        self.lx.ws();
        let mut pubs = stmts.iter().filter(|s| matches!(s.kind, STMT_SORT | STMT_DEF | STMT_AXIOM | STMT_THM));
        loop {
            let exp = pubs.next();
            let kind = exp.map_or(P_END, |s| s.kind);
            let mut mods = 0u8;
            loop {
                let k = self.lx.kw();
                match k {
                    KW_PURE => mods |= SORT_PURE,
                    KW_STRICT => mods |= SORT_STRICT,
                    KW_PROVABLE => mods |= SORT_PROVABLE,
                    KW_FREE => mods |= SORT_FREE,
                    _ => {}
                }
                if matches!(k, KW_PURE | KW_STRICT | KW_PROVABLE | KW_FREE) {
                    continue;
                }
                if k == KW_SORT {
                    ens!(self.lx, "expecting a sort", kind == STMT_SORT);
                    let id = self.lx.name()?;
                    let s = self.nsorts as u8;
                    ens!(self.lx, "sort modifiers do not match", mods == m.sorts[s as usize]);
                    ens!(self.lx, "duplicate sort name", self.names.sorts.insert(id, s).is_none());
                    if mods & SORT_PROVABLE != 0 {
                        let ei = self.env_mut();
                        self.envs[ei].coes.insert((s, PROV), Coe::Prov);
                    }
                    self.nsorts += 1;
                    ens!(self.lx, "expecting ';'", self.lx.ch(b';'));
                    break;
                }
                ens!(self.lx, "modifiers not expected at this position", mods == 0);
                match k {
                    KW_TERM | KW_DEF | KW_AXIOM | KW_THEOREM => {
                        let st = match exp {
                            Some(st) => st,
                            None => return Err((self.lx.p, "the proof file has no more statements")),
                        };
                        let is_term = k == KW_TERM || k == KW_DEF;
                        let id = if is_term {
                            ens!(self.lx, "expecting a term/def", kind == STMT_DEF);
                            let def = m.terms[st.n_terms as usize].sort & 0x80 != 0;
                            ens!(self.lx, "term/def mismatch", def == (k == KW_DEF));
                            st.n_terms
                        } else {
                            ens!(self.lx, "axiom/theorem mismatch", kind == if k == KW_AXIOM { STMT_AXIOM } else { STMT_THM });
                            st.n_thms
                        };
                        let name = self.lx.name()?;
                        let start = self.lx.p;
                        skip_statement(&mut self.lx)?;
                        if is_term {
                            ens!(self.lx, "duplicate term/def name", self.names.terms.insert(name, id).is_none());
                        } else {
                            ens!(self.lx, "duplicate axiom/theorem name", self.thms.insert(name, ()).is_none());
                        }
                        self.items.push(Item {
                            kw: k,
                            start,
                            end: self.lx.p,
                            id,
                            lim_sort: self.nsorts,
                            lim_term: st.n_terms,
                            env: (self.envs.len() - 1) as u32,
                        });
                        self.env_used = true;
                        break;
                    }
                    KW_DELIMITER => {
                        let ei = self.env_mut();
                        self.envs[ei].delimiter(&mut self.lx)?;
                    }
                    KW_PREFIX | KW_INFIXL | KW_INFIXR => self.simple_notation(m, k)?,
                    KW_NOTATION => self.notation(m)?,
                    KW_COERCION => {
                        let term = self.term_name()?;
                        ens!(self.lx, "expected a unary operator", m.terms[term as usize].nargs == 1);
                        ens!(self.lx, "expecting ':'", self.lx.ch(b':'));
                        let s1 = self.sort_name()?;
                        ens!(self.lx, "expecting '>'", self.lx.ch(b'>'));
                        let s2 = self.sort_name()?;
                        ens!(self.lx, "expecting ';'", self.lx.ch(b';'));
                        let ei = self.env_mut();
                        self.envs[ei].coercion(&self.lx, term, s1, s2, self.nsorts as u8)?;
                    }
                    _ => {
                        ens!(self.lx, "invalid command keyword", self.lx.cur() == 0);
                        ens!(self.lx, "the specification ends before the proof file's public statements", exp.is_none());
                        return Ok(());
                    }
                }
            }
        }
    }
}

pub struct Report {
    pub statements: usize,
    pub envs: usize,
    pub skeleton_s: f64,
    pub match_s: f64,
}

/// Check the specification text `src` against the MMB file. `stmts` is the
/// statement list from `Mmb::statements`. `threads == 0` means one per core.
pub fn check(m: &Mmb, stmts: &[Stmt], src: &[u8], threads: usize) -> Result<Report, String> {
    use rayon::prelude::*;
    let t0 = std::time::Instant::now();
    let describe = |(pos, msg): (usize, &'static str)| {
        let pos = pos.min(src.len());
        let line = src[..pos].iter().filter(|&&c| c == b'\n').count() + 1;
        let col = pos - src[..pos].iter().rposition(|&c| c == b'\n').map_or(0, |i| i + 1) + 1;
        format!("{line}:{col}: {msg}")
    };
    if let Some(p) = src.iter().position(|&c| c == 0) {
        return Err(describe((p, "null character in input")));
    }
    let mut sk = Skel {
        lx: Lx { s: src, p: 0 },
        envs: vec![Env::new()],
        env_used: false,
        names: Names::default(),
        thms: Map::default(),
        items: vec![],
        nsorts: 0,
        st: St::default(),
    };
    let skel = sk.run(m, stmts);
    let t1 = std::time::Instant::now();
    let Skel { envs, names, items, .. } = sk;

    // Expressions nest as deeply as the text likes and the parser is
    // recursive, so the workers get large (lazily committed) stacks.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(1 << 30)
        .build()
        .map_err(|e| e.to_string())?;
    let first = pool.install(|| {
        items
            .par_iter()
            .enumerate()
            .map_init(St::default, |st, (i, it)| {
                let mut ps = Ps {
                    lx: Lx { s: src, p: it.start },
                    m,
                    names: &names,
                    env: &envs[it.env as usize],
                    lim_sort: it.lim_sort,
                    lim_term: it.lim_term,
                    st,
                };
                let r = ps.statement(it.kw, it.id).and_then(|()| {
                    if ps.lx.p == it.end { Ok(()) } else { Err((ps.lx.p, "statement does not end where expected")) }
                });
                r.err().map(|e| (i, e))
            })
            .flatten()
            .min_by_key(|&(i, _)| i)
    });
    // An error in a statement comes before any error the skeleton pass met
    // later in the text.
    if let Some((_, e)) = first {
        return Err(describe(e));
    }
    skel.map_err(describe)?;
    Ok(Report {
        statements: items.len(),
        envs: envs.len(),
        skeleton_s: (t1 - t0).as_secs_f64(),
        match_s: t1.elapsed().as_secs_f64(),
    })
}
