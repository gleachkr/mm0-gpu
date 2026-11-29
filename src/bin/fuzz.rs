//! Differential fuzzing of the flat checker against the reference checker.
//! Soundness property: whenever `flat` accepts a statement, `cpu` accepts it.
use mm0_gpu::{cpu, flat, mmb, tables};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; *s
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let orig = std::fs::read(&a[1]).unwrap();
    let iters: u64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let p_proof = mmb::rd32(&orig, 24) as usize;
    let (unsound, checked, flat_ok_mut, cpu_ok_mut, skipped) =
        (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    // Statement extents of the pristine file, to aim mutations.
    let m0 = mmb::Mmb::parse(&orig).unwrap();
    let st0 = m0.statements().unwrap();
    let end = st0.last().unwrap().next;
    let only: Option<u64> = a.get(3).and_then(|s| s.parse().ok());
    (0..iters).into_par_iter().filter(|it| only.is_none_or(|o| o == *it)).for_each(|it| {
        let mut s = 0x9E3779B97F4A7C15u64 ^ (it + 1).wrapping_mul(0xD1B54A32D192ED03);
        let mut d = orig.clone();
        let nmut = 1 + rng(&mut s) % 3;
        let mut lo = usize::MAX;
        for _ in 0..nmut {
            // 85% proof stream, 15% tables
            let pos = if rng(&mut s) % 100 < 85 {
                p_proof + (rng(&mut s) as usize) % (end - p_proof)
            } else {
                40 + (rng(&mut s) as usize) % (p_proof - 40)
            };
            lo = lo.min(pos);
            if only.is_some() { eprintln!("mutate {pos:#X} (was {:#04X})", d[pos]); }
            match rng(&mut s) % 4 {
                0 => d[pos] = d[pos].wrapping_add(1),
                1 => d[pos] = d[pos].wrapping_sub(1),
                2 => d[pos] ^= 1 << (rng(&mut s) % 8),
                _ => d[pos] = rng(&mut s) as u8,
            }
        }
        if only.is_some() { std::fs::write("/tmp/claude-1000/-home-graham-Projects-mm0-gpu/5212f43e-4bef-4371-84e5-42b43ca1ef8d/scratchpad/mutant.mmb", &d).unwrap(); }
        let Ok(m) = mmb::Mmb::parse(&d) else { skipped.fetch_add(1, Relaxed); return };
        let Ok(stmts) = m.statements() else { skipped.fetch_add(1, Relaxed); return };
        let tb = tables::Tables::build(&m, true);
        let rows = flat::stmt_rows(&m, &tb, &stmts);
        let ok = flat::Flat::check(&m, &tb, &rows, stmts.last().unwrap().next);
        let mut c = cpu::Checker::default();
        for (i, st) in stmts.iter().enumerate() {
            // Only statements at or after the first mutation can differ,
            // unless the tables were hit.
            if lo >= p_proof && st.next <= lo { continue }
            let r = c.check_stmt(&m, st);
            checked.fetch_add(1, Relaxed);
            let changed = lo < p_proof || (st.off <= lo && lo < st.next) ;
            if changed && ok[i] { flat_ok_mut.fetch_add(1, Relaxed); }
            if changed && r.is_ok() { cpu_ok_mut.fetch_add(1, Relaxed); }
            if ok[i] && r.is_err() {
                unsound.fetch_add(1, Relaxed);
                eprintln!("UNSOUND iter {it}: stmt {i} at {:#X}: flat accepts, cpu says {:?}", st.off, r);
            }
        }
    });
    println!(
        "{iters} mutants ({} unparseable): {} statement checks, UNSOUND {}; touched statements accepted by cpu {}, by flat {}",
        skipped.load(Relaxed), checked.load(Relaxed), unsound.load(Relaxed), cpu_ok_mut.load(Relaxed), flat_ok_mut.load(Relaxed)
    );
}
