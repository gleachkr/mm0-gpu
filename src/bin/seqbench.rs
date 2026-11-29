//! Single-thread timing of the reference checker, in file order.
use mm0_gpu::{cpu, mmb};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let file = std::fs::File::open(&a[1]).unwrap();
    let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
    let t0 = std::time::Instant::now();
    let m = mmb::Mmb::parse(&map).unwrap();
    let stmts = m.statements().unwrap();
    let t1 = std::time::Instant::now();
    let mut c = cpu::Checker::default();
    for st in &stmts {
        c.check_stmt(&m, st).unwrap();
    }
    eprintln!("parse+walk {:.3}s, check {:.3}s", (t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64());
}
