//! Differential fuzzing of the GPU checker: proof-stream mutations only (the
//! tables stay fixed so one engine serves every mutant).
//! Soundness: GPU accepts => reference accepts. Also reports disagreements
//! with the CPU flat reference, which should be none.
use mm0_gpu::{cpu, flat, gpu, mmb, tables};

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; *s
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let orig = std::fs::read(&a[1]).unwrap();
    let iters: u64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let p_proof = mmb::rd32(&orig, 24) as usize;
    let m0 = mmb::Mmb::parse(&orig).unwrap();
    let st0 = m0.statements().unwrap();
    let end = st0.last().unwrap().next;
    let tb = tables::Tables::build(&m0, true);
    let mut opts = gpu::Opts::default();
    // MM0_LAYOUT: comma-separated layout variants.
    for n in std::env::var("MM0_LAYOUT").unwrap_or_default().split(',').filter(|n| !n.is_empty()) {
        assert!(opts.enable(n), "unknown layout {n}");
    }
    let mut g = gpu::Gpu::new(&m0, st0.len() + 64, 4 << 20, opts);
    g.load_file(&m0);
    g.load_tables(&m0, &tb);
    let (mut unsound, mut skipped, mut bail, mut vs_flat_rej, mut vs_flat_acc, mut touched_ok, mut touched_gpu_ok) = (0, 0, 0, 0, 0, 0, 0);
    for it in 0..iters {
        let mut s = 0x9E3779B97F4A7C15u64 ^ (it + 1).wrapping_mul(0xD1B54A32D192ED03);
        let mut d = orig.clone();
        let mut lo = usize::MAX;
        for _ in 0..1 + rng(&mut s) % 3 {
            let pos = p_proof + (rng(&mut s) as usize) % (end - p_proof);
            lo = lo.min(pos);
            match rng(&mut s) % 4 {
                0 => d[pos] = d[pos].wrapping_add(1),
                1 => d[pos] = d[pos].wrapping_sub(1),
                2 => d[pos] ^= 1 << (rng(&mut s) % 8),
                _ => d[pos] = rng(&mut s) as u8,
            }
        }
        let Ok(m) = mmb::Mmb::parse(&d) else { skipped += 1; continue };
        let Ok(stmts) = m.statements() else { skipped += 1; continue };
        if stmts.len() > st0.len() + 60 { skipped += 1; continue }
        let rows = flat::stmt_rows(&m, &tb, &stmts);
        let hi = stmts.last().unwrap().next;
        let fl = flat::Flat::check(&m, &tb, &rows, hi);
        gpu::fill(g.stages()[0], &m, &rows, hi);
        let gp = match g.check(&rows, hi, 0) {
            Ok(v) => v,
            Err(_) => { bail += 1; vec![false; rows.len()] }
        };
        let mut c = cpu::Checker::default();
        for (i, st) in stmts.iter().enumerate() {
            if gp[i] != fl[i] {
                if gp[i] { vs_flat_acc += 1 } else { vs_flat_rej += 1 }
                if vs_flat_acc + vs_flat_rej <= 10 {
                    eprintln!("iter {it}: stmt {i} at {:#X}: gpu {} flat {}", st.off, gp[i], fl[i]);
                }
            }
            if st.next <= lo { continue }
            let r = c.check_stmt(&m, st);
            if st.off <= lo && lo < st.next {
                touched_ok += r.is_ok() as u32;
                touched_gpu_ok += gp[i] as u32;
            }
            if gp[i] && r.is_err() {
                unsound += 1;
                eprintln!("UNSOUND iter {it}: stmt {i} at {:#X}: gpu accepts, cpu says {:?}", st.off, r);
            }
        }
    }
    println!("{iters} mutants ({skipped} unparseable, {bail} bailed): UNSOUND {unsound}; gpu!=flat: {vs_flat_acc} extra accepts, {vs_flat_rej} extra rejects; mutated statement still valid per cpu {touched_ok}, per gpu {touched_gpu_ok}");
}
