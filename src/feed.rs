//! Streaming access to a proof file that may not be in memory yet.
//!
//! Three things happen in file order, each behind the previous one:
//! a reader brings the file into the page cache with large sequential
//! reads; a walker follows the statement chain and publishes each statement
//! once all of its bytes are in memory; checkers claim runs of published
//! statements from a shared cursor. With the file already cached the first
//! two finish almost at once and the checkers see the whole file; with a
//! slow disk the checkers keep up with the disk instead of waiting for it.

use crate::mmb::*;
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

const POLL: Duration = Duration::from_micros(100);

/// An append-only array with one writer: readers see a prefix that only
/// grows, so slices of it stay valid while the writer appends.
pub struct Published<T> {
    buf: Box<[UnsafeCell<MaybeUninit<T>>]>,
    len: AtomicUsize,
}

// Readers only touch elements below `len`, which the writer never touches
// again.
unsafe impl<T: Send + Sync> Sync for Published<T> {}

impl<T: Copy> Published<T> {
    pub fn new(cap: usize) -> Self {
        Published { buf: (0..cap).map(|_| UnsafeCell::new(MaybeUninit::uninit())).collect(), len: AtomicUsize::new(0) }
    }

    /// Append one element.
    ///
    /// # Safety
    /// Only one thread may ever call this.
    pub unsafe fn push(&self, v: T) {
        let n = self.len.load(Ordering::Relaxed);
        assert!(n < self.buf.len());
        unsafe { (*self.buf[n].get()).write(v) };
        self.len.store(n + 1, Ordering::Release);
    }

    pub fn get(&self) -> &[T] {
        let n = self.len.load(Ordering::Acquire);
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr() as *const T, n) }
    }
}

pub struct Feed<'m, 'a> {
    pub m: &'m Mmb<'a>,
    pub stmts: Published<Stmt>,
    /// First statement nobody has claimed.
    cursor: Mutex<usize>,
    /// The walk is over (completed or failed).
    done: AtomicBool,
    pub error: Mutex<Option<&'static str>>,
    /// The file is in memory up to this offset.
    read_upto: AtomicUsize,
}

impl<'m, 'a> Feed<'m, 'a> {
    pub fn new(m: &'m Mmb<'a>) -> Self {
        Feed {
            m,
            stmts: Published::new(m.n_statements()),
            cursor: Mutex::new(0),
            done: AtomicBool::new(false),
            error: Mutex::new(None),
            read_upto: AtomicUsize::new(0),
        }
    }

    /// The reader: go through the file in windows. A window that is not
    /// resident is read with a plain sequential read, which the kernel turns
    /// into large requests (page faults from many threads are several times
    /// slower than the disk, and `MADV_WILLNEED` on large ranges is capped
    /// by the kernel). A resident window costs one `mincore` call.
    /// `enabled == false` declares the whole file readable at once.
    pub fn read(&self, map: &memmap2::Mmap, file: &std::fs::File, enabled: bool) {
        use std::os::unix::fs::FileExt;
        const WIN: usize = 8 << 20;
        let (mut buf, mut vec) = (vec![], vec![0u8; WIN / 4096 + 1]);
        let mut off = 0;
        while enabled && off < map.len() {
            let len = WIN.min(map.len() - off);
            let r = unsafe { libc::mincore(map.as_ptr().add(off) as *mut _, len, vec.as_mut_ptr()) };
            let resident = r == 0 && vec[..len.div_ceil(4096)].iter().all(|&b| b & 1 != 0);
            if !resident {
                buf.resize(WIN, 0u8);
                if file.read_exact_at(&mut buf[..len], off as u64).is_err() {
                    break; // page faults will do
                }
            }
            off += len;
            self.read_upto.store(off, Ordering::Release);
        }
        self.read_upto.store(usize::MAX, Ordering::Release);
    }

    /// Wait until the file is in memory up to `pos`.
    pub fn wait_read(&self, pos: usize) {
        while self.read_upto.load(Ordering::Acquire) < pos.min(self.m.d.len()) {
            std::thread::sleep(POLL);
        }
    }

    /// The walker. Must run on exactly one thread, once.
    pub fn walk(&self) {
        let mut w = Walk::new(self.m);
        loop {
            self.wait_read(w.pos() + CMD_MAX_SIZE);
            match w.next() {
                Ok(Some(st)) => {
                    self.wait_read(st.next);
                    // the only caller of `push`
                    unsafe { self.stmts.push(st) };
                }
                Ok(None) => break,
                Err(e) => {
                    *self.error.lock().unwrap() = Some(e);
                    break;
                }
            }
        }
        self.done.store(true, Ordering::Release);
    }

    /// Wait for the walk to end; false if it failed.
    pub fn wait_done(&self) -> bool {
        while !self.done.load(Ordering::Acquire) {
            std::thread::sleep(POLL);
        }
        self.error.lock().unwrap().is_none()
    }

    /// Claim the next run of published statements: at most `max_bytes` of
    /// proof (but at least one statement) and at most `max_stmts`. Waits
    /// until `min_bytes` are available or the walk is over; None when
    /// nothing is left.
    pub fn claim(&self, min_bytes: usize, max_bytes: usize, max_stmts: usize) -> Option<Range<usize>> {
        loop {
            {
                let mut cur = self.cursor.lock().unwrap();
                // `done` first: once it is set the published prefix is final
                let done = self.done.load(Ordering::Acquire);
                let s = &self.stmts.get()[*cur..];
                if let Some(first) = s.first() {
                    let lo = first.off;
                    if done || s.last().unwrap().next - lo >= min_bytes {
                        let k = s.partition_point(|st| st.next - lo <= max_bytes).clamp(1, max_stmts.max(1));
                        let r = *cur..*cur + k;
                        *cur += k;
                        return Some(r);
                    }
                } else if done {
                    return None;
                }
            }
            std::thread::sleep(POLL);
        }
    }
}
