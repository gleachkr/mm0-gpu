//! Statistics: for every stack slot a command reads, how many tokens back
//! its producer is from where the GPU's search starts, and whether that
//! search leaves the 16-token block (and so needs the min tree).
use mm0_gpu::{mmb::*, tables};

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let f = std::fs::File::open(&path).unwrap();
    let map = unsafe { memmap2::Mmap::map(&f).unwrap() };
    let m = Mmb::parse(&map).unwrap();
    let stmts = m.statements().unwrap();
    let tb = tables::Tables::build(&m, true);
    let mut hist = [0u64; 40];
    let (mut slots, mut steps, mut tree, mut toks, mut first_far) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut tok = 0usize; // global token index
    for st in &stmts {
        let mut stack: Vec<usize> = vec![];
        let mut p = st.body;
        tok += 1;
        while p < st.next {
            let Ok((op, data, sz)) = unpack(m.d, p) else { break };
            p += sz;
            let j = tok;
            tok += 1;
            toks += 1;
            let d = data as usize;
            // (slots read, pops, pushes)
            let (ns, pops, push) = match op {
                0x10 | 0x11 => { let k = tb.terms.get(d).map_or(0, |r| r.nargs as usize); (k, k, true) }
                0x12 | 0x13 => (0, 0, true),
                0x14 | 0x15 => { let k = tb.thms.get(d).map_or(0, |r| (r.nargs + r.aux) as usize + 1); (k, k, true) }
                0x16 | 0x1B => (1, 1, false),
                0x17 => (2, 2, true),
                0x1F | 0x00 => (1, 0, false),
                _ => (0, 0, false),
            };
            let mut at = j;
            for q in 0..ns.min(stack.len()) {
                let pr = stack[stack.len() - 1 - q];
                let dist = at - pr;
                slots += 1;
                steps += dist.min(16) as u64;
                hist[(64 - (dist as u64).leading_zeros()) as usize] += 1;
                if (pr >> 4) != ((at - 1) >> 4) { tree += 1; if q == 0 { first_far += 1; } }
                at = pr;
            }
            let l = stack.len();
            stack.truncate(l.saturating_sub(pops));
            if push { stack.push(j); }
        }
    }
    println!("tokens {toks}, slots {slots}; mean linear steps/slot {:.2}; slots leaving the 16-block {:.1}% (first slot of a token: {:.1}%)",
        steps as f64 / slots as f64, 100.0 * tree as f64 / slots as f64, 100.0 * first_far as f64 / slots as f64);
    let mut cum = 0u64;
    for (i, h) in hist.iter().enumerate() {
        if *h == 0 { continue }
        cum += h;
        println!("  distance < {:>8}: {:>5.1}%  (cumulative {:>5.1}%)", 1u64 << i, 100.0 * *h as f64 / slots as f64, 100.0 * cum as f64 / slots as f64);
    }
}
