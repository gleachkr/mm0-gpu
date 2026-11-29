//! CPU-side preparation of the lookup tables the flat (data-parallel)
//! checker uses: term/theorem rows, binders, and unify streams decoded into
//! *pattern trees*.
//!
//! A unify stream is a preorder walk of a pattern. mm0-c interprets it with a
//! stack; here every node command is annotated with its parent node and
//! argument position, so that a checker can locate the matched subterm of
//! node `u` as `arg(match[parent(u)], argpos(u))` with no stack at all.
//! Streams that do not parse as "one tree, then (UHyp, one tree)*, END" are
//! flagged WEIRD, and anything that touches them is left to the reference
//! checker.

use crate::mmb::*;

pub const F_WEIRD: u32 = 1;
/// Theorem has a bound binder.
pub const F_BOUND: u32 = 2;
pub const F_DEF: u32 = 4;

pub const ROOT: u32 = u32::MAX;
pub const NONE: u32 = u32::MAX;

/// One row per term and per theorem.
#[derive(Clone, Copy, Default)]
pub struct Row {
    pub nargs: u32,
    /// Terms: the sort byte (bit 7 = is_def). Theorems: number of hypotheses.
    pub aux: u32,
    /// Index of the first binder in `Tables::binders` (full tables only).
    pub bind: u32,
    /// First decoded unify command in `Tables::ucmds` (full tables only).
    pub ustart: u32,
    pub ulen: u32,
    pub flags: u32,
    /// File offset of the binder list.
    pub p_args: u32,
    /// File offset of the raw unify stream.
    pub upos: u32,
    /// Scratch words needed to interpret the stream: maximum unify stack
    /// depth plus the number of saved heap entries.
    pub need: u32,
}

/// A decoded unify node command.
/// `w0` = opcode | argpos << 8. For a root (`parent == ROOT`), argpos is 0
/// for the conclusion and `k + 1` for the k-th UHyp in stream order.
/// `aux`: URef to a saved entry: stream-relative index of the saving command.
///        UDummy: index of the previous UDummy, or NONE.
#[derive(Clone, Copy, Default)]
pub struct UCmd {
    pub w0: u32,
    pub data: u32,
    pub parent: u32,
    pub aux: u32,
}

pub struct Tables {
    pub terms: Vec<Row>,
    pub thms: Vec<Row>,
    pub binders: Vec<u64>,
    pub ucmds: Vec<UCmd>,
}

#[allow(dead_code)]
struct Stream {
    cmds: Vec<UCmd>,
    count: u32,
    nhyps: u32,
    need: u32,
}

/// Scratch words the GPU's unify interpreter needs for a stream, or None if
/// the stream is weird. The interpreter keeps one 2-word entry per suspended
/// open term (a term some of whose arguments are still to be matched while a
/// nested term is being matched), plus one word per saved heap entry.
fn stream_need(m: &Mmb, mut p: usize, nargs: u32, is_def: bool) -> Option<(u32, u32, u32)> {
    let mut stack: Vec<u32> = Vec::new();
    let (mut cur, mut root) = (0u32, true);
    let (mut nsaves, mut nhyps, mut count, mut maxd) = (0u32, 0u32, 0u32, 0usize);
    loop {
        let (op, data, sz) = unpack(m.d, p).ok()?;
        p += sz;
        let empty = !root && cur == 0 && stack.is_empty();
        match op {
            P_END => {
                let need = u32::try_from(2 * maxd as u64 + nsaves as u64 + 1).ok()?;
                return empty.then_some((need, nhyps, count));
            }
            U_HYP => {
                if is_def || !empty || nhyps >= 0xFFFF {
                    return None;
                }
                nhyps += 1;
                root = true;
                continue;
            }
            U_REF | U_TERM | U_TERM_SAVE | U_DUMMY => {
                if root {
                    root = false;
                } else {
                    if cur == 0 {
                        cur = stack.pop()?;
                    }
                    cur -= 1;
                }
                count += 1;
            }
            _ => return None,
        }
        match op {
            U_REF => {
                if data >= nargs && data - nargs >= nsaves {
                    return None;
                }
            }
            U_DUMMY => {
                if !is_def {
                    return None;
                }
                nsaves += 1;
            }
            _ => {
                let na = m.terms.get(data as usize)?.nargs as u32;
                if na != 0 {
                    if cur != 0 {
                        stack.push(cur);
                        maxd = maxd.max(stack.len());
                    }
                    cur = na;
                }
                if op == U_TERM_SAVE {
                    nsaves += 1;
                }
            }
        }
    }
}

/// Parse a unify stream; None if weird. `keep`: also return the decoded commands.
fn decode_stream(m: &Mmb, mut p: usize, nargs: u32, is_def: bool, keep: bool) -> Option<Stream> {
    let mut out: Vec<UCmd> = Vec::new();
    let mut count = 0u32;
    let mut pending: Vec<(u32, u32)> = vec![(ROOT, 0)];
    let mut saves: Vec<u32> = Vec::new();
    let mut nhyps = 0u32;
    let mut last_dummy = NONE;
    let mut maxdepth = 1usize;
    loop {
        let (op, data, sz) = unpack(m.d, p).ok()?;
        p += sz;
        let mut emit = |c: UCmd| {
            if keep {
                out.push(c);
            }
            count += 1;
            count - 1
        };
        match op {
            P_END => {
                let need = u32::try_from(maxdepth + saves.len()).ok()?;
                return pending.is_empty().then_some(Stream { cmds: out, count, nhyps, need });
            }
            U_HYP => {
                if is_def || !pending.is_empty() || nhyps >= 0xFFFF {
                    return None;
                }
                nhyps += 1;
                pending.push((ROOT, nhyps));
            }
            U_REF => {
                let (parent, k) = pending.pop()?;
                let aux = if data < nargs { NONE } else { *saves.get((data - nargs) as usize)? };
                emit(UCmd { w0: op as u32 | k << 8, data, parent, aux });
            }
            U_TERM | U_TERM_SAVE => {
                let (parent, k) = pending.pop()?;
                let na = m.terms.get(data as usize)?.nargs as u32;
                let idx = emit(UCmd { w0: op as u32 | k << 8, data, parent, aux: NONE });
                if op == U_TERM_SAVE {
                    saves.push(idx);
                }
                for k in (0..na).rev() {
                    pending.push((idx, k));
                }
                maxdepth = maxdepth.max(pending.len());
            }
            U_DUMMY => {
                if !is_def {
                    return None;
                }
                let (parent, k) = pending.pop()?;
                let idx = emit(UCmd { w0: op as u32 | k << 8, data, parent, aux: last_dummy });
                last_dummy = idx;
                saves.push(idx);
            }
            _ => return None,
        }
    }
}

impl Tables {
    /// `full`: also build the decoded unify commands and the binder array
    /// that the CPU flat reference uses. The GPU needs only the rows.
    pub fn build(m: &Mmb, full: bool) -> Tables {
        use rayon::prelude::*;
        let one = |e: &Entry, is_term: bool| -> (Row, Vec<u64>, Vec<UCmd>) {
            let na = e.nargs as usize;
            let pa = e.p_args as usize;
            let nb = na + is_term as usize;
            let mut row = Row { nargs: na as u32, p_args: e.p_args, ..Default::default() };
            if is_term {
                row.aux = e.sort as u32;
            }
            let mut bs = Vec::new();
            for i in 0..nb {
                let b = rd64(m.d, pa + 8 * i);
                if !is_term && b & TYPE_BOUND_MASK != 0 {
                    row.flags |= F_BOUND;
                }
                if full {
                    bs.push(b);
                }
            }
            let is_def = is_term && e.sort & 0x80 != 0;
            if is_def {
                row.flags |= F_DEF;
            }
            let mut cmds = Vec::new();
            if pa % 4 != 0 || pa + 8 * nb > m.p_proof {
                row.flags |= F_WEIRD;
            }
            if is_def || !is_term {
                let upos = pa + 8 * nb;
                let dec = if full { decode_stream(m, upos, na as u32, is_def, true).map(|st| st.cmds) } else { Some(vec![]) };
                // The GPU parses the streams itself (shader `streams`); the
                // CPU does it only for the flat reference.
                let need = if full { stream_need(m, upos, na as u32, is_def) } else { Some((0, 0, 0)) };
                match (need, dec) {
                    // (the GPU sees only the file up to the proof stream)
                    (Some((need, nhyps, count)), Some(c)) if pa % 4 == 0 && upos < m.p_proof => {
                        if !is_term {
                            row.aux = nhyps;
                        }
                        row.upos = upos as u32;
                        row.need = need;
                        row.ulen = c.len() as u32;
                        // length class in flag bits 8..12: two per octave
                        let cls = if count < 2 { count } else { let l = count.ilog2(); (2 * l + ((count >> (l - 1)) & 1)).min(31) };
                        row.flags |= cls << 8;
                        cmds = c;
                    }
                    _ => row.flags |= F_WEIRD,
                }
            }
            (row, bs, cmds)
        };
        let mut t = Tables { terms: vec![], thms: vec![], binders: vec![], ucmds: vec![] };
        let parts: Vec<_> = m.terms.par_iter().map(|e| one(e, true)).collect();
        let parts2: Vec<_> = m.thms.par_iter().map(|e| one(e, false)).collect();
        for (is_term, parts) in [(true, parts), (false, parts2)] {
            for (mut row, bs, cmds) in parts {
                row.bind = t.binders.len() as u32;
                row.ustart = t.ucmds.len() as u32;
                t.binders.extend(bs);
                t.ucmds.extend(cmds);
                if is_term { t.terms.push(row) } else { t.thms.push(row) }
            }
        }
        t
    }
}
