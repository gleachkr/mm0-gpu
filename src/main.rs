use mm0_gpu::{cpu, flat, gpu, mmb, spec, tables};

use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

fn main() {
    let mut threads = 0usize;
    let mut mode = 0;
    let mut cap = 32u64;
    let mut opts = gpu::Opts::default();
    let mut hybrid = false;
    let mut no_spec = false;
    let mut path = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--flat" => mode = 1,
            "--gpu" => mode = 2,
            "--layout" => {
                for n in args.next().expect("--layout NAME[,NAME...]").split(',') {
                    assert!(opts.enable(n), "unknown layout {n}; known: {:?}", gpu::Opts::NAMES);
                }
            }
            "--no-spec" => no_spec = true,
            "--hybrid" => {
                mode = 2;
                hybrid = true;
            }
            "--cap" => cap = args.next().and_then(|s| s.parse().ok()).expect("--cap MILLION_TOKENS"),
            "-j" => threads = args.next().and_then(|s| s.parse().ok()).expect("-j N"),
            _ => path = Some(a),
        }
    }
    let path = path.unwrap_or_else(|| {
        eprintln!("usage: mm0-gpu [-j THREADS] [--gpu | --hybrid | --flat] FILE.mmb < FILE.mm0\n       mm0-gpu --no-spec ... FILE.mmb   (check the proofs only)");
        std::process::exit(1)
    });
    if threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    }

    // The specification arrives on stdin, as for mm0-c.
    let spec_text = (!no_spec).then(|| {
        use std::io::{IsTerminal, Read};
        if std::io::stdin().is_terminal() {
            eprintln!("error: expecting the .mm0 specification on stdin (or pass --no-spec)");
            std::process::exit(1);
        }
        std::thread::spawn(|| {
            let mut v = Vec::new();
            std::io::stdin().lock().read_to_end(&mut v).expect("reading the specification");
            v
        })
    });

    let t0 = Instant::now();
    let file = std::fs::File::open(&path).expect("open");
    let map = unsafe { memmap2::Mmap::map(&file).expect("mmap") };
    let fail = |msg: &str| -> ! {
        eprintln!("error: {msg}");
        std::process::exit(2)
    };
    let m = mmb::Mmb::parse(&map).unwrap_or_else(|e| fail(e));
    // GPU mode: build the engine (pipelines, table upload, stream parsing)
    // while another thread walks the statement chain.
    let cap = cap << 20;
    let mut engine = None;
    let stmts = if mode == 2 {
        let tb = tables::Tables::build(&m, false);
        let (st, g) = std::thread::scope(|sc| {
            let h = sc.spawn(|| m.statements());
            let g = gpu::Gpu::new(&m, &tb, 1 << 19, cap, opts);
            (h.join().unwrap(), g)
        });
        engine = Some((tb, g));
        st
    } else {
        m.statements()
    }
    .unwrap_or_else(|e| fail(e));
    let t1 = Instant::now();

    // The specification is matched on its own threads while the proofs are
    // checked. A mismatch ends the run at once.
    let spec_text = spec_text.map(|h| h.join().unwrap());
    std::thread::scope(|sc| {
        let (m, stmts) = (&m, &stmts);
        let spec_job = spec_text.as_ref().map(|src| {
            sc.spawn(move || {
                spec::check(m, stmts, src, threads).unwrap_or_else(|e| {
                    eprintln!("error: specification: {e}");
                    std::process::exit(2)
                })
            })
        });
        // Which statements still need the reference checker?
        let mut need_cpu = vec![true; stmts.len()];
        if mode == 1 {
            let tb = tables::Tables::build(&m, true);
            let rows = flat::stmt_rows(&m, &tb, &stmts);
            let nlim: usize = std::env::var("MM0_LIMIT").ok().and_then(|s| s.parse().ok()).unwrap_or(stmts.len());
            let stmts = &stmts[..nlim.min(stmts.len())];
            let ta = Instant::now();
            // Batches of ~4 MB of consecutive statements.
            let mut batches = vec![];
            let mut b0 = 0;
            for i in 0..stmts.len() {
                if stmts[i].next - stmts[b0].off > 4 << 20 || i + 1 == stmts.len() {
                    batches.push(b0..i + 1);
                    b0 = i + 1;
                }
            }
            let res: Vec<Vec<bool>> = batches
                .par_iter()
                .map(|r| flat::Flat::check(&m, &tb, &rows[r.clone()], stmts[r.end - 1].next))
                .collect();
            let (mut nb, mut bytes) = (0, 0);
            for (r, v) in batches.iter().zip(&res) {
                for (i, ok) in r.clone().zip(v) {
                    need_cpu[i] = !ok;
                    if !ok {
                        nb += 1;
                        bytes += stmts[i].next - stmts[i].off;
                    }
                }
            }
            eprintln!(
                "flat: tables {:.3}s, check {:.3}s; {} statements ({:.1} MB) left to the reference checker",
                (ta - t1).as_secs_f64(), ta.elapsed().as_secs_f64(), nb, bytes as f64 / 1e6
            );
        }
        if let Some((tb, mut g)) = engine {
            let rows = flat::stmt_rows(&m, &tb, &stmts);
            let ta = Instant::now();
            eprintln!("setup (tables, engine, statement walk) {:.3}s, statement rows {:.3}s", (t1 - t0).as_secs_f64(), (ta - t1).as_secs_f64());
            let maxb = (cap * 2) as usize;
            let mut batches = vec![];
            let mut b0 = 0;
            for i in 0..stmts.len() {
                if i > b0 && (stmts[i].next - stmts[b0].off > maxb || i - b0 >= (1 << 19) - 1) {
                    batches.push(b0..i);
                    b0 = i;
                }
            }
            batches.push(b0..stmts.len());
            let tb_ = Instant::now();
            let (mut nb, mut bytes, mut bailed) = (0, 0, 0);
            let stages = g.stages();
            // An uploader thread copies batch i into staging buffer i % 2 while
            // the GPU works on batch i - 1. It may refill a buffer only once the
            // GPU has copied the batch it held (i - 2) into VRAM.
            let copied = std::sync::atomic::AtomicUsize::new(0);
            let done = AtomicBool::new(false);
            // Hybrid mode: the GPU takes batches from the front of the file while
            // CPU workers run the reference checker on statements taken from the
            // back. `frontier` = (statements below this are the GPU's, statements
            // from this on are the CPU's); they stop when the two meet.
            let frontier = std::sync::Mutex::new((0usize, stmts.len()));
            let cpu_err = std::sync::Mutex::new(None::<(usize, &'static str)>);
            let cpu_sorry = AtomicBool::new(false);
            let (tx, rx) = std::sync::mpsc::sync_channel::<usize>(0);
            std::thread::scope(|sc| {
                let (batches, rows, stmts, m, copied, stages) = (&batches, &rows, &stmts, &m, &copied, &stages);
                let (done, frontier, cpu_err, cpu_sorry) = (&done, &frontier, &cpu_err, &cpu_sorry);
                let workers = if hybrid { rayon::current_num_threads().saturating_sub(1).max(1) } else { 0 };
                for _ in 0..workers {
                    sc.spawn(move || {
                        let mut c = cpu::Checker::default();
                        loop {
                            // claim about 1 MB of statements from the back
                            let (lo, hi) = {
                                let mut f = frontier.lock().unwrap();
                                let hi = f.1;
                                let mut lo = hi;
                                while lo > f.0 && stmts[hi - 1].next - stmts[lo - 1].off < 1 << 20 {
                                    lo -= 1;
                                }
                                if lo > f.0 && lo == hi {
                                    lo -= 1;
                                }
                                f.1 = lo;
                                (lo, hi)
                            };
                            if lo == hi {
                                break;
                            }
                            for st in &stmts[lo..hi] {
                                if let Err(e) = c.check_stmt(m, st) {
                                    cpu_err.lock().unwrap().get_or_insert((st.off, e));
                                }
                            }
                            if c.uses_sorry {
                                cpu_sorry.store(true, Ordering::Relaxed);
                            }
                        }
                    });
                }
                sc.spawn(move || {
                    for (i, r) in batches.iter().enumerate() {
                        while copied.load(Ordering::Acquire) + 2 <= i && !done.load(Ordering::Acquire) {
                            std::thread::yield_now();
                        }
                        if done.load(Ordering::Acquire) {
                            break;
                        }
                        gpu::fill(stages[i % 2], m, &rows[r.clone()], stmts[r.end - 1].next);
                        if tx.send(i).is_err() {
                            break;
                        }
                    }
                });
                for (i, r0) in batches.iter().enumerate() {
                    assert_eq!(rx.recv().unwrap(), i);
                    // Claim the batch, or what the CPU workers have left of it.
                    let end = {
                        let mut f = frontier.lock().unwrap();
                        let end = r0.end.min(f.1);
                        f.0 = end.max(f.0);
                        end
                    };
                    if end <= r0.start {
                        break;
                    }
                    // The stack only grows when a batch has to be split; the
                    // halves go through the third staging buffer (as does a
                    // batch the CPU workers have eaten into).
                    let mut work = vec![if end == r0.end { (r0.clone(), i % 2) } else { (r0.start..end, 2) }];
                    let mut first = true;
                    while let Some((r, st)) = work.pop() {
                        let hi = stmts[r.end - 1].next;
                        let res = if st == 2 && !gpu::fill(stages[2], m, &rows[r.clone()], hi) {
                            Err(gpu::Bail::TooBig("staging"))
                        } else {
                            g.check(&rows[r.clone()], hi, st)
                        };
                        if first {
                            // (a failed check may not have copied, but then nothing reads the buffer again)
                            copied.store(i + 1, Ordering::Release);
                            first = false;
                        }
                        match res {
                            Ok(v) => {
                                if std::env::var("MM0_WHY").is_ok() {
                                    let bad = r.clone().zip(&v).filter(|(i, ok)| !**ok && rows[*i].eligible).count();
                                    eprintln!("batch {r:?}: {bad} eligible statements rejected");
                                }
                                for (i, ok) in r.clone().zip(v) {
                                    need_cpu[i] = !ok;
                                    if !ok {
                                        nb += 1;
                                        bytes += stmts[i].next - stmts[i].off;
                                    }
                                }
                            }
                            Err(gpu::Bail::TooBig(_)) if r.len() > 1 => {
                                let mid = r.start + r.len() / 2;
                                work.push((mid..r.end, 2));
                                work.push((r.start..mid, 2));
                            }
                            Err(e) => {
                                eprintln!("gpu: batch of {} statements left to the CPU: {e:?}", r.len());
                                bailed += r.len();
                            }
                        }
                    }
                }
                done.store(true, Ordering::Release);
                drop(rx);
            });
            let cpu_from = frontier.lock().unwrap().1;
            if hybrid {
                let b: usize = stmts[cpu_from..].iter().map(|s| s.next - s.off).sum();
                eprintln!("hybrid: CPU workers checked {} statements ({:.1} MB) from the back", stmts.len() - cpu_from, b as f64 / 1e6);
            }
            for n in &mut need_cpu[cpu_from..] {
                *n = false;
            }
            if let Some((off, e)) = *cpu_err.lock().unwrap() {
                fail(&format!("statement at {off:#X}: {e}"));
            }
            if cpu_sorry.load(Ordering::Relaxed) {
                eprintln!("error: some theorems used sorry");
                std::process::exit(3);
            }
            eprintln!(
                "gpu: check {:.3}s; {} statements ({:.1} MB) + {} bailed left to the reference checker",
                tb_.elapsed().as_secs_f64(), nb, bytes as f64 / 1e6, bailed
            );
            if std::env::var("MM0_TIMES").is_ok() {
                eprintln!("  totals: tokens {} slots {} jobs {} scratch {} heap {} conv {}", g.counts[0], g.counts[1], g.counts[2], g.counts[3], g.counts[4], g.counts[5]);
                if g.ndef != 0 {
                    eprintln!("  resolve: {} tokens ({:.1}%) deferred to the slow pass", g.ndef, 100.0 * g.ndef as f64 / g.counts[0] as f64);
                }
                let mut agg: Vec<(String, f64)> = vec![];
                for (n, t) in &g.times {
                    match agg.iter_mut().find(|(k, _)| k == n) {
                        Some(e) => e.1 += t,
                        None => agg.push((n.clone(), *t)),
                    }
                }
                for (n, t) in agg {
                    eprintln!("  {n:14} {:.1} ms", t * 1e3);
                }
            }
        }
        let t1 = Instant::now();

        let sorry = AtomicBool::new(false);
        // Big statements first, so the work-stealing pool balances well.
        let mut order: Vec<u32> = (0..stmts.len() as u32).filter(|&i| need_cpu[i as usize]).collect();
        order.sort_unstable_by_key(|&i| std::cmp::Reverse(stmts[i as usize].next - stmts[i as usize].off));
        let res = order
            .par_iter()
            .with_max_len(1)
            .map_init(cpu::Checker::default, |c, &i| {
                let st = &stmts[i as usize];
                let r = c.check_stmt(&m, st);
                if c.uses_sorry {
                    sorry.store(true, Ordering::Relaxed);
                }
                r.map_err(|e| (st.off, e))
            })
            .try_reduce(|| (), |_, _| Ok(()));
        let t2 = Instant::now();

        if let Err((off, e)) = res {
            fail(&format!("statement at {off:#X}: {e}"));
        }
        eprintln!(
            "{} statements, {:.1} MB: scan {:.3}s, check {:.3}s ({:.0} MB/s)",
            stmts.len(),
            map.len() as f64 / 1e6,
            (t1 - t0).as_secs_f64(),
            (t2 - t1).as_secs_f64(),
            map.len() as f64 / 1e6 / (t2 - t0).as_secs_f64(),
        );
        if sorry.load(Ordering::Relaxed) {
            eprintln!("error: some theorems used sorry");
            std::process::exit(3);
        }
        match spec_job.map(|h| h.join().unwrap()) {
            Some(r) => eprintln!(
                "proofs OK, specification OK ({} statements; skeleton {:.3}s, match {:.3}s)",
                r.statements, r.skeleton_s, r.match_s
            ),
            None => eprintln!("proofs OK (the .mm0 specification was NOT checked)"),
        }
    });
}
