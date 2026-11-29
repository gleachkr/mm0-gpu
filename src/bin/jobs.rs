//! Statistics: unify job lengths (stream commands per theorem application),
//! and how much work a wave of 64 consecutive jobs does if it runs as long
//! as its longest job.
use mm0_gpu::{mmb::*, tables};

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let f = std::fs::File::open(&path).unwrap();
    let map = unsafe { memmap2::Mmap::map(&f).unwrap() };
    let m = Mmb::parse(&map).unwrap();
    let stmts = m.statements().unwrap();
    let tb = tables::Tables::build(&m, true);
    let mut lens: Vec<u32> = vec![];
    for st in &stmts {
        let mut p = st.body;
        while p < st.next {
            let Ok((op, data, sz)) = unpack(m.d, p) else { break };
            p += sz;
            match op {
                0x14 | 0x15 => lens.push(tb.thms.get(data as usize).map_or(0, |r| r.ulen)),
                0x00 if matches!(st.kind, STMT_THM | STMT_LOCAL_THM | STMT_AXIOM) => lens.push(tb.thms[st.n_thms as usize].ulen),
                _ => {}
            }
        }
    }
    let total: u64 = lens.iter().map(|&l| l as u64).sum();
    let wave: u64 = lens.chunks(64).map(|c| 64 * *c.iter().max().unwrap() as u64).sum();
    println!("jobs {}, steps {total} (mean {:.1}); wave-steps if a wave runs to its longest job: {wave} ({:.1}x)",
        lens.len(), total as f64 / lens.len() as f64, wave as f64 / total as f64);
    for k in [8u32, 16, 32, 64, 128, 256, 1024] {
        let t: u64 = lens.iter().map(|&l| l.min(k) as u64).sum();
        let w: u64 = lens.chunks(64).map(|c| 64 * (*c.iter().max().unwrap()).min(k) as u64).sum();
        let over = lens.iter().filter(|&&l| l > k).count();
        println!("  cap {k:>5}: steps {:>5.1}%  wave-steps {:>5.1}%  jobs longer {:>5.2}%", 100.0 * t as f64 / total as f64, 100.0 * w as f64 / wave as f64, 100.0 * over as f64 / lens.len() as f64);
    }
}
