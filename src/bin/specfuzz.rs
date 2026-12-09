//! Differential fuzzing of specification matching against mm0-c itself.
//! Soundness property: whenever this tool accepts a (proof file, spec) pair,
//! mm0-c accepts it.
//!
//! usage: specfuzz MM0-C FILE.mmb FILE.mm0 [ITERS] [ONLY_ITER]
//!
//! Iterations cycle through three kinds of mutant: of the specification text
//! (tokens, lines, bytes); of the proof file's table data for a public
//! statement (binder types, unify streams, table entries); and of the proof
//! stream, which tests the proof checker itself. MM0-C should be a build
//! with raised limits (tools/build-mm0c.sh). `SPECFUZZ_TMP` names the
//! directory for mutant files (default: the system temp directory).
use mm0_gpu::{cpu, mmb, spec};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// Split into identifier/number runs, whitespace runs and single bytes.
fn tokens(s: &[u8]) -> Vec<(usize, usize)> {
    let class = |c: u8| if c.is_ascii_alphanumeric() || c == b'_' { 1 } else if c == b' ' || c == b'\n' { 2 } else { 0 };
    let mut out = vec![];
    let mut i = 0;
    while i < s.len() {
        let k = class(s[i]);
        let mut j = i + 1;
        while k != 0 && j < s.len() && class(s[j]) == k {
            j += 1;
        }
        if k == 0 && s[i] == b'-' && s.get(i + 1) == Some(&b'-') {
            // a comment: mutating it tells nothing
            while j < s.len() && s[j] != b'\n' {
                j += 1;
            }
        } else if k != 2 {
            out.push((i, j));
        }
        i = j;
    }
    out
}

fn mutate_text(orig: &[u8], toks: &[(usize, usize)], lines: &[(usize, usize)], s: &mut u64) -> Vec<u8> {
    let mut d = orig.to_vec();
    let pick = |s: &mut u64| toks[rng(s) as usize % toks.len()];
    // a token near the given one, so that it is likely of the same kind
    let near = |s: &mut u64, i: usize| toks[(i + 1 + rng(s) as usize % 12).min(toks.len() - 1)];
    let i = rng(s) as usize % toks.len();
    let (a, b) = toks[i];
    const PUNCT: &[u8] = b"$(){}:;.>=-_ \n,0159";
    match rng(s) % 12 {
        0 => drop(d.drain(a..b)),
        1 => {
            let t = d[a..b].to_vec();
            d.splice(a..a, t.into_iter().chain([b' ']));
        }
        2 | 3 => {
            let (c, e) = near(s, i);
            let t = orig[c..e].to_vec();
            d.splice(a..b, t);
        }
        4 => {
            let (c, e) = pick(s);
            let t = orig[c..e].to_vec();
            d.splice(a..b, t);
        }
        5 | 6 => {
            // swap with a nearby token
            let (c, e) = near(s, i);
            if c >= b {
                let (x, y) = (orig[a..b].to_vec(), orig[c..e].to_vec());
                d.splice(c..e, x);
                d.splice(a..b, y);
            }
        }
        7 => {
            let (c, e) = lines[rng(s) as usize % lines.len()];
            d.drain(c..e);
        }
        8 => {
            // swap two adjacent lines
            let l = rng(s) as usize % (lines.len() - 1);
            let ((c, e), (f, g)) = (lines[l], lines[l + 1]);
            let (x, y) = (orig[c..e].to_vec(), orig[f..g].to_vec());
            d.splice(f..g, x);
            d.splice(c..e, y);
        }
        9 => {
            let (c, e) = lines[rng(s) as usize % lines.len()];
            let t = orig[c..e].to_vec();
            d.splice(c..c, t);
        }
        10 => d[a] = PUNCT[rng(s) as usize % PUNCT.len()],
        _ => d.insert(a, PUNCT[rng(s) as usize % PUNCT.len()]),
    }
    d
}

fn mutate_mmb(orig: &[u8], m: &mmb::Mmb, pubs: &[mmb::Stmt], s: &mut u64) -> Vec<u8> {
    let mut d = orig.to_vec();
    let st = pubs[rng(s) as usize % pubs.len()];
    let pos = match st.kind {
        mmb::STMT_SORT => 40 + st.n_sorts as usize,
        k => {
            let is_term = k == mmb::STMT_DEF;
            let (e, idx, tab) = if is_term {
                (m.terms[st.n_terms as usize], st.n_terms, mmb::rd32(orig, 16))
            } else {
                (m.thms[st.n_thms as usize], st.n_thms, mmb::rd32(orig, 20))
            };
            if rng(s) % 8 == 0 {
                tab as usize + 8 * idx as usize + rng(s) as usize % 8
            } else {
                // binders, then the start of the unify stream
                e.p_args as usize + rng(s) as usize % (8 * (e.nargs as usize + is_term as usize) + 48)
            }
        }
    };
    let pos = pos.min(d.len() - 1);
    match rng(s) % 4 {
        0 => d[pos] = d[pos].wrapping_add(1),
        1 => d[pos] = d[pos].wrapping_sub(1),
        2 => d[pos] ^= 1 << (rng(s) % 8),
        _ => d[pos] = rng(s) as u8,
    }
    d
}

/// A few changed bytes in the proof stream (`lo..hi`), some copied from
/// elsewhere in it so that they are plausible commands.
fn mutate_proof(orig: &[u8], lo: usize, hi: usize, s: &mut u64) -> Vec<u8> {
    let mut d = orig.to_vec();
    for _ in 0..1 + rng(s) % 3 {
        let pos = lo + rng(s) as usize % (hi - lo);
        match rng(s) % 5 {
            0 => d[pos] = d[pos].wrapping_add(1),
            1 => d[pos] = d[pos].wrapping_sub(1),
            2 => d[pos] ^= 1 << (rng(s) % 8),
            3 => d[pos] = orig[lo + rng(s) as usize % (hi - lo)],
            _ => d[pos] = rng(s) as u8,
        }
    }
    d
}

/// Proofs (reference checker) and specification, as the tool decides them.
fn ours(d: &[u8], spec_text: &[u8]) -> Result<(), String> {
    let m = mmb::Mmb::parse(d)?;
    let stmts = m.statements()?;
    let mut c = cpu::Checker::default();
    for st in &stmts {
        c.check_stmt(&m, st)?;
    }
    if c.uses_sorry {
        return Err("sorry".into());
    }
    spec::check(&m, &stmts, spec_text, 1).map(|_| ())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: specfuzz MM0-C FILE.mmb FILE.mm0 [ITERS] [ONLY_ITER]");
        std::process::exit(1);
    }
    let mm0c = &a[1];
    let mmb_path = &a[2];
    let orig = std::fs::read(mmb_path).unwrap();
    let text = std::fs::read(&a[3]).unwrap();
    let iters: u64 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let only: Option<u64> = a.get(5).and_then(|s| s.parse().ok());
    let tmp = std::env::var_os("SPECFUZZ_TMP").map_or_else(std::env::temp_dir, Into::into);
    let tmp = tmp.join(format!("specfuzz-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    let m0 = mmb::Mmb::parse(&orig).unwrap();
    let st0 = m0.statements().unwrap();
    let pubs: Vec<mmb::Stmt> = st0.iter().copied().filter(|s| s.kind & 0x08 == 0).collect();
    ours(&orig, &text).expect("the unmodified pair must be accepted");
    let toks = tokens(&text);
    let mut lines = vec![];
    let mut p = 0;
    for l in text.split_inclusive(|&c| c == b'\n') {
        if !l.starts_with(b"--") && l.len() > 1 {
            lines.push((p, p + l.len()));
        }
        p += l.len();
    }

    // [both accept, both reject, only mm0-c accepts, UNSOUND, mm0-c crashed or hung]
    let n: [[AtomicU64; 5]; 3] = Default::default();
    let (p_lo, p_hi) = (m0.p_proof, st0.last().unwrap().next);
    (0..iters).into_par_iter().filter(|it| only.is_none_or(|o| o == *it)).for_each(|it| {
        let mut s = 0x9E3779B97F4A7C15u64 ^ (it + 1).wrapping_mul(0xD1B54A32D192ED03);
        let kind = (it % 3) as usize;
        let (d, t);
        if kind == 0 {
            d = orig.clone();
            let mut x = mutate_text(&text, &toks, &lines, &mut s);
            if rng(&mut s) % 4 == 0 {
                let (tk, ln) = (tokens(&x), lines.clone());
                if !tk.is_empty() && x.len() == text.len() {
                    x = mutate_text(&x.clone(), &tk, &ln, &mut s);
                }
            }
            t = x;
        } else {
            d = if kind == 1 { mutate_mmb(&orig, &m0, &pubs, &mut s) } else { mutate_proof(&orig, p_lo, p_hi, &mut s) };
            t = text.clone();
        }
        let mine = ours(&d, &t);
        let (fb, ft) = (tmp.join(format!("{it}.mmb")), tmp.join(format!("{it}.mm0")));
        std::fs::write(&ft, &t).unwrap();
        let bin: &std::path::Path = if kind == 0 { mmb_path.as_ref() } else { std::fs::write(&fb, &d).unwrap(); &fb };
        let out = std::process::Command::new("timeout")
            .arg("20")
            .arg(mm0c)
            .arg(bin)
            .stdin(std::fs::File::open(&ft).unwrap())
            .output()
            .unwrap();
        let code = out.status.code();
        let theirs = code == Some(0);
        // mm0-c reports its own errors with small exit codes
        let crashed = !matches!(code, Some(0..=4) | Some(255) | Some(231));
        let slot = match (mine.is_ok(), theirs) {
            (true, true) => 0,
            (false, false) => 1,
            (false, true) => 2,
            (true, false) => 3,
        };
        n[kind][slot].fetch_add(1, Relaxed);
        if crashed {
            n[kind][4].fetch_add(1, Relaxed);
        }
        if slot == 3 || only.is_some() {
            eprintln!(
                "{} iter {it}: ours {:?}; mm0-c exit {:?}: {}",
                if slot == 3 { "UNSOUND" } else { "info" },
                mine,
                code,
                String::from_utf8_lossy(&out.stderr).lines().take(6).collect::<Vec<_>>().join(" | ")
            );
            if kind == 0 {
                std::fs::write(&fb, &d).unwrap();
            }
            eprintln!("  kept {} and {}", fb.display(), ft.display());
        } else {
            let _ = std::fs::remove_file(&fb);
            let _ = std::fs::remove_file(&ft);
        }
    });
    for (k, name) in ["spec mutants", "table mutants", "proof mutants"].iter().enumerate() {
        let v: Vec<u64> = n[k].iter().map(|x| x.load(Relaxed)).collect();
        println!(
            "{name}: both accept {}, both reject {}, only mm0-c accepts {}, UNSOUND {}; mm0-c crashed or timed out {}",
            v[0], v[1], v[2], v[3], v[4]
        );
    }
    let _ = std::fs::remove_dir(&tmp);
}
