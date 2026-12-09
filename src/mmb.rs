//! MMB container parsing: header, sort/term/theorem tables, statement list.
//! Format reference: mm0-c/mmb.md.

pub type Res<T> = Result<T, &'static str>;

#[macro_export]
macro_rules! ensure {
    ($msg:expr, $cond:expr) => {
        if !($cond) {
            return Err($msg);
        }
    };
}

pub const CMD_MAX_SIZE: usize = 5;

pub const SORT_PURE: u8 = 1;
pub const SORT_STRICT: u8 = 2;
pub const SORT_PROVABLE: u8 = 4;
pub const SORT_FREE: u8 = 8;

pub const TYPE_DEPS_MASK: u64 = (1 << 55) - 1;
pub const TYPE_UPPER_MASK: u64 = !((1 << 56) - 1);
pub const TYPE_BOUND_MASK: u64 = 1 << 63;

pub const STMT_AXIOM: u8 = 0x02;
pub const STMT_SORT: u8 = 0x04;
pub const STMT_DEF: u8 = 0x05;
pub const STMT_THM: u8 = 0x06;
pub const STMT_LOCAL_DEF: u8 = 0x0D;
pub const STMT_LOCAL_THM: u8 = 0x0E;

pub const P_END: u8 = 0x00;
pub const P_TERM: u8 = 0x10;
pub const P_TERM_SAVE: u8 = 0x11;
pub const P_REF: u8 = 0x12;
pub const P_DUMMY: u8 = 0x13;
pub const P_THM: u8 = 0x14;
pub const P_THM_SAVE: u8 = 0x15;
pub const P_HYP: u8 = 0x16;
pub const P_CONV: u8 = 0x17;
pub const P_REFL: u8 = 0x18;
pub const P_SYMM: u8 = 0x19;
pub const P_CONG: u8 = 0x1A;
pub const P_UNFOLD: u8 = 0x1B;
pub const P_CONV_CUT: u8 = 0x1C;
pub const P_CONV_SAVE: u8 = 0x1E;
pub const P_SAVE: u8 = 0x1F;
pub const P_SORRY: u8 = 0x20;

pub const U_TERM: u8 = 0x30;
pub const U_TERM_SAVE: u8 = 0x31;
pub const U_REF: u8 = 0x32;
pub const U_DUMMY: u8 = 0x33;
pub const U_HYP: u8 = 0x36;

/// A term or theorem table entry. `sort` is the raw byte (high bit = is_def)
/// for terms and 0 for theorems.
#[derive(Clone, Copy)]
pub struct Entry {
    pub p_args: u32,
    pub nargs: u16,
    pub sort: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct Stmt {
    /// Offset of the statement command.
    pub off: usize,
    /// Offset of the first proof command (off + size of the statement cmd).
    pub body: usize,
    /// Offset of the next statement.
    pub next: usize,
    pub kind: u8,
    /// Number of sorts / terms / theorems declared before this statement.
    /// For a term or theorem statement this is also its own table index.
    pub n_sorts: u8,
    pub n_terms: u32,
    pub n_thms: u32,
}

pub struct Mmb<'a> {
    pub d: &'a [u8],
    pub sorts: &'a [u8],
    pub terms: Vec<Entry>,
    pub thms: Vec<Entry>,
    pub p_proof: usize,
}

#[inline(always)]
pub fn rd32(d: &[u8], p: usize) -> u32 {
    u32::from_le_bytes(d[p..p + 4].try_into().unwrap())
}

#[inline(always)]
pub fn rd64(d: &[u8], p: usize) -> u64 {
    u64::from_le_bytes(d[p..p + 8].try_into().unwrap())
}

/// Decode a `(cmd, data)` pair at `p`. Returns (opcode, data, size).
/// Requires `p + CMD_MAX_SIZE <= d.len()`, as mm0-c does.
#[inline(always)]
pub fn unpack(d: &[u8], p: usize) -> Res<(u8, u32, usize)> {
    const SIZE: [usize; 4] = [1, 2, 3, 5];
    const MASK: [u32; 4] = [0, 0xFF, 0xFFFF, !0];
    let Some(c) = d.get(p..p + CMD_MAX_SIZE) else { return Err("command out of range") };
    let k = (c[0] >> 6) as usize;
    let w = u32::from_le_bytes([c[1], c[2], c[3], c[4]]);
    Ok((c[0] & 0x3F, w & MASK[k], SIZE[k]))
}

impl<'a> Mmb<'a> {
    pub fn parse(d: &'a [u8]) -> Res<Mmb<'a>> {
        ensure!("header not long enough", d.len() >= 40);
        ensure!("Not a MM0B file", rd32(d, 0) == 0x42304D4D);
        ensure!("Wrong version", d[4] == 1);
        let num_sorts = d[5] as usize;
        ensure!("Too many sorts", num_sorts <= 128);
        ensure!("header not long enough", d.len() >= 40 + num_sorts);
        let num_terms = rd32(d, 8) as usize;
        let num_thms = rd32(d, 12) as usize;
        let p_terms = rd32(d, 16) as usize;
        let p_thms = rd32(d, 20) as usize;
        let p_proof = rd32(d, 24) as usize;
        ensure!("Term table out of range", d.len() >= p_terms + num_terms * 8);
        ensure!("Theorem table out of range", d.len() >= p_thms + num_thms * 8);
        ensure!("Proof section out of range", d.len() > p_proof);
        let read = |p: usize, n: usize, extra: usize| -> Res<Vec<Entry>> {
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let q = p + 8 * i;
                let nargs = u16::from_le_bytes([d[q], d[q + 1]]);
                let sort = if extra == 1 { d[q + 2] } else { 0 };
                let p_args = rd32(d, q + 4);
                // args (+ ret for terms) must be in range; the unify stream
                // after them is bounds-checked command by command.
                ensure!(
                    "bad args pointer",
                    p_args as usize + 8 * (nargs as usize + extra) <= d.len()
                );
                v.push(Entry { p_args, nargs, sort });
            }
            Ok(v)
        };
        Ok(Mmb {
            d,
            sorts: &d[40..40 + num_sorts],
            terms: read(p_terms, num_terms, 1)?,
            thms: read(p_thms, num_thms, 0)?,
            p_proof,
        })
    }

    /// Number of statements in a well-formed proof stream: each declares
    /// exactly one sort, term or theorem.
    pub fn n_statements(&self) -> usize {
        self.sorts.len() + self.terms.len() + self.thms.len()
    }

    /// Walk the statement chain. Checks the statement framing and that the
    /// stream declares exactly the sorts, terms and theorems of the tables.
    pub fn statements(&self) -> Res<Vec<Stmt>> {
        let mut w = Walk::new(self);
        let mut out = Vec::new();
        while let Some(st) = w.next()? {
            out.push(st);
        }
        Ok(out)
    }
}

/// The statement chain, one statement at a time (see `Mmb::statements`).
pub struct Walk<'m, 'a> {
    m: &'m Mmb<'a>,
    p: usize,
    ns: usize,
    nt: usize,
    nth: usize,
}

impl<'m, 'a> Walk<'m, 'a> {
    pub fn new(m: &'m Mmb<'a>) -> Self {
        Walk { m, p: m.p_proof, ns: 0, nt: 0, nth: 0 }
    }

    /// Offset of the next statement command. `next` reads `CMD_MAX_SIZE`
    /// bytes there (fewer at the end of the file) and nothing else.
    pub fn pos(&self) -> usize {
        self.p
    }

    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Res<Option<Stmt>> {
        let (d, p) = (self.m.d, self.p);
        ensure!("proof command out of range", p < d.len());
        if d[p] == P_END {
            ensure!("not all sorts proved", self.ns == self.m.sorts.len());
            ensure!("not all terms proved", self.nt == self.m.terms.len());
            ensure!("not all theorems proved", self.nth == self.m.thms.len());
            return Ok(None);
        }
        let (kind, data, sz) = unpack(d, p)?;
        let next = p + data as usize;
        ensure!("proof command out of range", next + CMD_MAX_SIZE <= d.len());
        ensure!("Next statement incorrect", data as usize >= sz);
        let st = Stmt {
            off: p,
            body: p + sz,
            next,
            kind,
            n_sorts: self.ns as u8,
            n_terms: self.nt as u32,
            n_thms: self.nth as u32,
        };
        match kind {
            STMT_SORT => {
                ensure!("Next statement incorrect", data as usize == sz);
                ensure!("Step sort overflow", self.ns < self.m.sorts.len());
                self.ns += 1;
            }
            STMT_DEF | STMT_LOCAL_DEF => {
                ensure!("Step term overflow", self.nt < self.m.terms.len());
                self.nt += 1;
            }
            STMT_AXIOM | STMT_THM | STMT_LOCAL_THM => {
                ensure!("Step theorem overflow", self.nth < self.m.thms.len());
                self.nth += 1;
            }
            _ => return Err("bad statement command"),
        }
        self.p = next;
        Ok(Some(st))
    }
}
