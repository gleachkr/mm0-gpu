//! Histogram of statement sizes (proof stream bytes) in a proof file.
use mm0_gpu::mmb;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let file = std::fs::File::open(&a[1]).unwrap();
    let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
    let m = mmb::Mmb::parse(&map).unwrap();
    let stmts = m.statements().unwrap();
    let mut sizes: Vec<usize> = stmts.iter().map(|s| s.next - s.off).collect();
    let total: usize = sizes.iter().sum();
    let mut n = [0usize; 40];
    let mut b = [0usize; 40];
    for &s in &sizes {
        let k = (usize::BITS - s.leading_zeros()) as usize;
        n[k] += 1;
        b[k] += s;
    }
    println!("{} statements, {:.1} MB of proof stream", sizes.len(), total as f64 / 1e6);
    println!("{:>12} {:>9} {:>10} {:>7} {:>7}", "size below", "count", "MB", "share", "cumul");
    let mut cum = 0;
    for k in 0..40 {
        if n[k] > 0 {
            cum += b[k];
            println!(
                "{:>12} {:>9} {:>10.1} {:>6.1}% {:>6.1}%",
                1u64 << k,
                n[k],
                b[k] as f64 / 1e6,
                100.0 * b[k] as f64 / total as f64,
                100.0 * cum as f64 / total as f64
            );
        }
    }
    sizes.sort_unstable_by(|x, y| y.cmp(x));
    let top: Vec<String> = sizes.iter().take(8).map(|s| format!("{:.1}", *s as f64 / 1e6)).collect();
    println!("largest (MB): {}", top.join(", "));
    for k in [1usize, 10, 100, 1000, 10000] {
        let s: usize = sizes.iter().take(k).sum();
        println!("top {k:>5}: {:.1}% of bytes", 100.0 * s as f64 / total as f64);
    }
}
