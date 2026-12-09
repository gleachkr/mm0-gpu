use mm0_gpu::{cpu, feed, flat, gpu, mmb, spec, tables};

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
    let m = &m;
    let cap = cap << 20;
    // The file is read, walked and checked as a stream (see `feed`), so a
    // file that is not in memory yet is checked while it arrives.
    let feed = feed::Feed::new(m);
    let feed = &feed;
    let nthreads = rayon::current_num_threads();
    std::thread::scope(|sc| {
        let (map, file) = (&map, &file);
        sc.spawn(move || feed.read(map, file, std::env::var("MM0_NOPREFETCH").is_err()));
        sc.spawn(move || {
            feed.walk();
            if std::env::var("MM0_TIMES").is_ok() {
                eprintln!("  statement walk done at {:.3}s", t0.elapsed().as_secs_f64());
            }
        });
        // The specification is matched on its own threads once the statement
        // list is complete. A mismatch ends the run at once.
        let spec_job = spec_text.map(|h| {
            sc.spawn(move || {
                let src = h.join().unwrap();
                if !feed.wait_done() {
                    return None;
                }
                Some(spec::check(m, feed.stmts.get(), &src, threads).unwrap_or_else(|e| {
                    eprintln!("error: specification: {e}");
                    std::process::exit(2)
                }))
            })
        });

        // Statements the first pass leaves to the reference checker.
        let mut need_cpu = vec![mode == 1; m.n_statements()];
        let mut t1 = Instant::now();
        if mode == 1 {
            if !feed.wait_done() {
                fail(feed.error.lock().unwrap().unwrap());
            }
            let stmts = feed.stmts.get();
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
            t1 = Instant::now();
        }
        if mode != 1 {
            // CPU workers and (in the GPU modes) the GPU claim runs of
            // statements from the front of the stream as they are published.
            let workers = match (mode, hybrid) {
                (0, _) => nthreads,
                (_, true) => nthreads.saturating_sub(1).max(1),
                _ => 0,
            };
            let unit: usize = std::env::var("MM0_UNIT").ok().and_then(|s| s.parse().ok()).unwrap_or(1 << 20);
            let cpu_err = std::sync::Mutex::new(None::<(usize, &'static str)>);
            let cpu_sorry = AtomicBool::new(false);
            let (cpu_n, cpu_bytes) = (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(0));
            let (mut nb, mut bytes, mut bailed) = (0, 0, 0);
            let mut gpu_report = None;
            std::thread::scope(|sc| {
                let (cpu_err, cpu_sorry, cpu_n, cpu_bytes) = (&cpu_err, &cpu_sorry, &cpu_n, &cpu_bytes);
                for _ in 0..workers {
                    sc.spawn(move || {
                        let mut c = cpu::Checker::default();
                        while let Some(r) = feed.claim(unit / 16, unit, usize::MAX) {
                            let stmts = &feed.stmts.get()[r];
                            for st in stmts {
                                if let Err(e) = c.check_stmt(m, st) {
                                    cpu_err.lock().unwrap().get_or_insert((st.off, e));
                                }
                            }
                            cpu_n.fetch_add(stmts.len(), Ordering::Relaxed);
                            cpu_bytes.fetch_add(stmts.last().unwrap().next - stmts[0].off, Ordering::Relaxed);
                            if c.uses_sorry {
                                cpu_sorry.store(true, Ordering::Relaxed);
                            }
                        }
                    });
                }
                if mode != 2 {
                    return;
                }
                // The engine needs only the header to start; the tables it
                // loads come first in the file.
                let mut g = gpu::Gpu::new(m, 1 << 19, cap, opts);
                let tb = std::sync::OnceLock::new();
                let tb = &tb;
                let (tb_tx, tb_rx) = std::sync::mpsc::channel::<()>();
                let mut tb_ = Instant::now();
                let maxb = (cap * 2) as usize;
                let stages = g.stages();
                let stages = &stages;
                // An uploader thread copies batch i into staging buffer i % 2 while
                // the GPU works on batch i - 1. It may refill a buffer only once the
                // GPU has copied the batch it held (i - 2) into VRAM. Before
                // that it builds the tables, while this thread uploads the file's.
                let copied = std::sync::atomic::AtomicUsize::new(0);
                let copied = &copied;
                let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, std::ops::Range<usize>, Vec<flat::SRow>)>(0);
                let (need_cpu, nb, bytes, bailed, gr, tb_r) = (&mut need_cpu, &mut nb, &mut bytes, &mut bailed, &mut g, &mut tb_);
                std::thread::scope(move |sc| {
                sc.spawn(move || {
                    feed.wait_read(m.p_proof);
                    let tb = tb.get_or_init(|| tables::Tables::build(m, false));
                    if std::env::var_os("MM0_TIMES").is_some() {
                        eprintln!("  tables built at {:.3}s", t0.elapsed().as_secs_f64());
                    }
                    let _ = tb_tx.send(());
                    let mut i = 0;
                    while let Some(r) = feed.claim(maxb, maxb, (1 << 19) - 1) {
                        let stmts = &feed.stmts.get()[r.clone()];
                        let rows = flat::stmt_rows(m, tb, stmts);
                        while copied.load(Ordering::Acquire) + 2 <= i {
                            std::thread::yield_now();
                        }
                        gpu::fill(stages[i % 2], m, &rows, stmts.last().unwrap().next);
                        if tx.send((i, r, rows)).is_err() {
                            break;
                        }
                        i += 1;
                    }
                });
                feed.wait_read(m.p_proof);
                gr.load_file(m);
                tb_rx.recv().expect("table builder");
                gr.load_tables(m, tb.get().unwrap());
                eprintln!("setup (tables, engine) {:.3}s", t0.elapsed().as_secs_f64());
                *tb_r = Instant::now();
                for (i, r0, rows) in rx {
                    let stmts = feed.stmts.get();
                    // The stack only grows when a batch has to be split; the
                    // halves go through the third staging buffer.
                    let mut work = vec![(r0.clone(), i % 2)];
                    let mut first = true;
                    while let Some((r, st)) = work.pop() {
                        let hi = stmts[r.end - 1].next;
                        let rows = &rows[r.start - r0.start..r.end - r0.start];
                        let res = if st == 2 && !gpu::fill(stages[2], m, rows, hi) {
                            Err(gpu::Bail::TooBig("staging"))
                        } else {
                            gr.check(rows, hi, st)
                        };
                        if first {
                            // (a failed check may not have copied, but then nothing reads the buffer again)
                            copied.store(i + 1, Ordering::Release);
                            first = false;
                        }
                        match res {
                            Ok(v) => {
                                if std::env::var("MM0_WHY").is_ok() {
                                    let bad = rows.iter().zip(&v).filter(|(row, ok)| !**ok && row.eligible).count();
                                    eprintln!("batch {r:?}: {bad} eligible statements rejected");
                                }
                                for (i, ok) in r.clone().zip(v) {
                                    need_cpu[i] = !ok;
                                    if !ok {
                                        *nb += 1;
                                        *bytes += stmts[i].next - stmts[i].off;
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
                                *bailed += r.len();
                                need_cpu[r].fill(true);
                            }
                        }
                    }
                }
                });
                gpu_report = Some((tb_.elapsed().as_secs_f64(), g));
            });
            if let Some(e) = *feed.error.lock().unwrap() {
                fail(e);
            }
            if let Some((off, e)) = *cpu_err.lock().unwrap() {
                fail(&format!("statement at {off:#X}: {e}"));
            }
            if cpu_sorry.load(Ordering::Relaxed) {
                eprintln!("error: some theorems used sorry");
                std::process::exit(3);
            }
            if workers > 0 {
                eprintln!(
                    "cpu: {workers} workers checked {} statements ({:.1} MB)",
                    cpu_n.load(Ordering::Relaxed),
                    cpu_bytes.load(Ordering::Relaxed) as f64 / 1e6
                );
            }
            if let Some((secs, g)) = gpu_report {
                eprintln!(
                    "gpu: check {secs:.3}s; {nb} statements ({:.1} MB) + {bailed} bailed left to the reference checker",
                    bytes as f64 / 1e6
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
            t1 = Instant::now();
        }
        let stmts = feed.stmts.get();

        let sorry = AtomicBool::new(false);
        // Work units are runs of statements in file order, of about 64 KB of
        // proof each: neighbouring statements share cache lines and table
        // entries, and a task per statement costs more than a small proof.
        // The biggest units go first so the work-stealing pool balances.
        let order: Vec<u32> = (0..stmts.len() as u32).filter(|&i| need_cpu[i as usize]).collect();
        let unit: usize = std::env::var("MM0_UNIT").ok().and_then(|s| s.parse().ok()).unwrap_or(64 << 10);
        let mut units: Vec<(usize, std::ops::Range<usize>)> = vec![];
        let (mut u0, mut bytes) = (0, 0);
        for (k, &i) in order.iter().enumerate() {
            bytes += stmts[i as usize].next - stmts[i as usize].off;
            if bytes >= unit || k + 1 == order.len() {
                units.push((bytes, u0..k + 1));
                (u0, bytes) = (k + 1, 0);
            }
        }
        units.sort_by_key(|u| std::cmp::Reverse(u.0));
        let res = units
            .par_iter()
            .with_max_len(1)
            .map_init(cpu::Checker::default, |c, (_, r)| {
                for &i in &order[r.clone()] {
                    let st = &stmts[i as usize];
                    c.check_stmt(m, st).map_err(|e| (st.off, e))?;
                }
                if c.uses_sorry {
                    sorry.store(true, Ordering::Relaxed);
                }
                Ok(())
            })
            .try_reduce(|| (), |_, _| Ok(()));
        let t2 = Instant::now();

        if let Err((off, e)) = res {
            fail(&format!("statement at {off:#X}: {e}"));
        }
        eprintln!(
            "{} statements, {:.1} MB: first pass {:.3}s, fallback {:.3}s ({:.0} MB/s)",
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
            Some(Some(r)) => eprintln!(
                "proofs OK, specification OK ({} statements; skeleton {:.3}s, match {:.3}s)",
                r.statements, r.skeleton_s, r.match_s
            ),
            Some(None) => unreachable!("the statement walk failed"),
            None => eprintln!("proofs OK (the .mm0 specification was NOT checked)"),
        }
        // The verdict is out: leave without unwinding. Freeing the engine's
        // buffers and the tables one by one takes far longer than letting
        // the kernel drop them with the process.
        std::process::exit(0);
    });
}
