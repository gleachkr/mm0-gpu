//! Vulkan compute engine that runs the flat checker (src/shader.wgsl).
//!
//! One descriptor set with every buffer is shared by all pipelines. Each pass
//! is one dispatch; parameters are passed through a small host-visible buffer
//! and the queue is drained after every pass (simple, and the per-pass cost is
//! negligible next to batches of tens of megabytes).

use crate::flat::SRow;
use crate::mmb::Mmb;
use crate::tables::Tables;
use ash::vk;
use std::collections::HashMap;
use std::time::Instant;

macro_rules! params {
    ($($name:ident),* $(,)?) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[derive(Clone, Copy)]
        #[repr(u32)]
        pub enum Pm { $($name),* }
        const PNAMES: &[&str] = &[$(stringify!($name)),*];
    };
}
params!(
    N, B, NS, NCH, ROW, NBLK, NTERMS, NTHMS, NCONV, NJOB, A, SOFF, SLEN, STMP, GSLOT, OCMAP, OC, ORPRE,
    OSTOK, OFAIL, OSFLG, OHB, OHEAPL, OCONVL, OCINFO, OHYPL, OJOBL, OJBASE, MLV, ODTM, ODTP, ODTL, NDT,
    ACLR, ACLRZ, TBLEN, OC2, OHV, NHEAP, ODEF, ODFM, ODFP, ODFL, NDEF, OJCLS, OCLA, OCLB, OJL2, CB0, CB1, CB2, CB3, CB4, CB5, CB6, CB7,
);
const P_MOFF: usize = 64;
const P_MSZ: usize = 80;
/// Words per parameter block; one block per recorded dispatch.
const PBLOCK: usize = 128;
const PBLOCKS: usize = 512;
const G_TOTAL: usize = 0;
const G_FRAME: usize = 1;
const G_ANYDEPS: usize = 2;
const G_CHANGED: usize = 3; // (unused)

const ENTRIES: &[&str] = &[
    "streams", "streams_fix", "tok_map", "tok_count", "chunk_hb", "aclear", "emit", "rank_pre", "stmt_tok", "stmt_init", "mintree", "resolve",
    "dt_build", "dt_list", "deps_stmt", "regions", "job_len", "unify", "heap_res", "def_build", "def_list", "resolve_slow", "cls_count", "cls_list",
];
const SCANS: &[(&str, &str, &str)] =
    &[("add", "op_add", "0u"), ("sat", "op_sat", "0u"), ("comp", "op_comp", "18056u"), ("last", "op_last", "0xFFFFFFFFu")];

// Buffer bindings.
const B_P: usize = 0;
const B_G: usize = 1;
const B_BY: usize = 2;
const B_SR: usize = 3;
const B_TM: usize = 4;
const B_TH: usize = 5;
const B_TB: usize = 6;
const B_SO: usize = 7;
const B_S: usize = 8;
const B_A: usize = 10;
const B_SV: usize = 11;
const B_SC: usize = 13;
const NBUF: usize = 14;
/// Bindings: the buffers, plus SV (14), TB (15) and S (16) a second time as
/// arrays of vec4.
const NBIND: usize = 18;
fn bind_buf(i: usize) -> usize {
    match i {
        14 => B_SV,
        15 => B_TB,
        16 => B_S,
        17 => B_A,
        _ => i,
    }
}

/// Variants of the algorithm, for comparing them on different hardware.
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    /// Term nodes (head, sort, arity, arguments) contiguous in one arena,
    /// values named by node address. On by default.
    pub arena: bool,
    /// Unify reads its stream 16 bytes per load instead of 4.
    pub wide: bool,
    /// The eight per-chunk count scans run as two four-channel scans.
    pub scan4: bool,
    /// Heap list holds resolved values, so a Ref is one read.
    pub heapres: bool,
    /// Unify jobs run grouped by stream length (file order within a group).
    pub jobcls: bool,
    /// Min-tree nodes are searched with four vector loads instead of up to
    /// sixteen scalar ones.
    pub vtree: bool,
    /// Threads per 64-byte chunk in the pass that writes the tokens (1, 2,
    /// 4, 8 or 16; layout names `emit64` .. `emit4` give the bytes per thread).
    pub emit_q: u32,
    /// Two-pass resolve: the first pass gives up on a producer search after
    /// this many steps and a second pass redoes those tokens (0: one pass;
    /// layout names `fast0`, `fast4`, ...).
    pub fastk: u32,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts { arena: true, wide: false, scan4: false, heapres: false, jobcls: false, vtree: true, emit_q: 8, fastk: 0 }
    }
}

impl Opts {
    pub const NAMES: &'static [&'static str] = &["arena", "wide", "scan4", "heapres", "jobcls", "vtree"];
    fn flags(&mut self) -> [&mut bool; 6] {
        [&mut self.arena, &mut self.wide, &mut self.scan4, &mut self.heapres, &mut self.jobcls, &mut self.vtree]
    }
    /// Turn the variant `name` on, or off if written `-name`.
    pub fn enable(&mut self, name: &str) -> bool {
        if let Some(b) = name.strip_prefix("emit").and_then(|b| b.parse::<u32>().ok()) {
            if ![64, 32, 16, 8, 4].contains(&b) {
                return false;
            }
            self.emit_q = 64 / b;
            return true;
        }
        if let Some(k) = name.strip_prefix("fast").and_then(|b| b.parse::<u32>().ok()) {
            self.fastk = k;
            return true;
        }
        let (name, on) = match name.strip_prefix('-') {
            Some(n) => (n, false),
            None => (name, true),
        };
        match Self::NAMES.iter().position(|n| *n == name) {
            Some(i) => {
                *self.flags()[i] = on;
                true
            }
            None => false,
        }
    }
    fn defs(&self) -> Vec<&'static str> {
        let mut o = *self;
        let on = o.flags().map(|b| *b);
        Self::NAMES.iter().zip(on).filter(|x| x.1).map(|x| *x.0).collect()
    }
}

/// Select shader variants: lines between `//#if NAME` (or `//#if !NAME`),
/// an optional `//#else`, and `//#endif` are kept or dropped. Not nested.
fn preprocess(body: &str, defs: &[&str]) -> String {
    let mut out = String::with_capacity(body.len());
    let mut keep = true;
    for line in body.lines() {
        let t = line.trim();
        if let Some(c) = t.strip_prefix("//#if ") {
            let c = c.trim();
            keep = match c.strip_prefix('!') {
                Some(n) => !defs.contains(&n),
                None => defs.contains(&c),
            };
        } else if t == "//#else" {
            keep = !keep;
        } else if t == "//#endif" {
            keep = true;
        } else if keep {
            out += line;
            out.push('\n');
        }
    }
    out
}

struct Buf {
    buf: vk::Buffer,
    #[allow(dead_code)]
    mem: vk::DeviceMemory,
    size: u64,
    ptr: *mut u8,
}

/// Why a batch could not be decided on the GPU.
#[derive(Debug)]
pub enum Bail {
    /// More tokens / slots / scratch than the buffers hold: split the batch.
    TooBig(&'static str),
    /// The command chain does not line up with the statement list.
    Framing,
}

pub struct Gpu {
    dev: ash::Device,
    q: vk::Queue,
    cb: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    ds: vk::DescriptorSet,
    pipes: HashMap<String, vk::Pipeline>,
    bufs: Vec<Buf>,
    stage: Buf,
    /// More staging buffers for `upload_piped`, so that filling overlaps copying.
    tstage: Vec<Buf>,
    /// Time spent in each step of the set-up.
    laps: Vec<(&'static str, f64)>,
    /// Batch staging buffers, filled by `fill` (possibly on another thread).
    bstage: Vec<Buf>,
    /// Small host-visible buffer for reading results back.
    rback: Buf,
    /// Capacity in tokens.
    pub cap: u64,
    nterms: u32,
    nthms: u32,
    /// Shadow of the parameter block, copied into P for every dispatch.
    pv: [u32; PBLOCK],
    /// Dispatches recorded in the open command buffer.
    recorded: usize,
    /// Submit and wait after every pass (for per-pass timings).
    pub profile: bool,
    pub times: Vec<(String, f64)>,
    pub debug: bool,
    /// Totals over all batches: tokens, slots, jobs, scratch words, heap, conv.
    pub counts: [u64; 6],
    pub opts: Opts,
    /// Two-pass resolve: tokens deferred to the slow pass, over all batches.
    pub ndef: u64,
}

fn shader_source(opts: &Opts) -> String {
    let mut src = String::new();
    for (i, n) in PNAMES.iter().enumerate() {
        src += &format!("const P_{n}: u32 = {i}u;\n");
    }
    src += &format!("const P_MOFF: u32 = {P_MOFF}u;\nconst P_MSZ: u32 = {P_MSZ}u;\nconst EMIT_Q: u32 = {}u;\nconst FASTK: u32 = {}u;\n", opts.emit_q, opts.fastk);
    src += &format!("const G_TOTAL: u32 = {G_TOTAL}u;\nconst G_FRAME: u32 = {G_FRAME}u;\nconst G_ANYDEPS: u32 = {G_ANYDEPS}u;\nconst G_CHANGED: u32 = {G_CHANGED}u;\n");
    // MM0_SHADER: load the shader from a file instead (for experiments).
    let over = std::env::var("MM0_SHADER").ok().map(|p| std::fs::read_to_string(p).unwrap());
    let body = preprocess(over.as_deref().unwrap_or(include_str!("shader.wgsl")), &opts.defs());
    let (a, rest) = body.split_once("//SCAN_BEGIN").unwrap();
    let (tmpl, b) = rest.split_once("//SCAN_END").unwrap();
    src += a;
    for (name, f, ident) in SCANS {
        src += &tmpl.replace("NAME", name).replace("OPFN", f).replace("IDENT", ident);
    }
    src += b;
    src
}

/// A staging buffer: host memory the GPU can copy from.
#[derive(Clone, Copy)]
pub struct Stage {
    ptr: *mut u8,
    size: usize,
}
unsafe impl Send for Stage {}
unsafe impl Sync for Stage {}

fn sr_offset(b: usize) -> usize {
    (b + 200 + 3) & !3
}

/// Copy a batch (file bytes and statement rows) into a staging buffer. Plain
/// memory copies, so this can run on another thread while the GPU works.
/// Returns false if the batch does not fit.
pub fn fill(st: Stage, m: &Mmb, rows: &[SRow], hi: usize) -> bool {
    let lo = rows[0].off;
    let b = hi - lo;
    let so = sr_offset(b);
    if so + rows.len() * 48 > st.size {
        return false;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(m.d.as_ptr().add(lo), st.ptr, b);
        std::ptr::write_bytes(st.ptr.add(b), 0, so - b);
        let sr = st.ptr.add(so) as *mut u32;
        for (i, r) in rows.iter().enumerate() {
            // (the zeros are filled in on the GPU by stmt_init)
            let row = [
                (r.off - lo) as u32,
                r.eligible as u32 | (r.is_axiom as u32) << 1 | r.n_sorts << 8 | r.nbound << 16,
                r.n_terms, r.n_thms,
                r.nargs, r.p_args, 0, 0,
                0, 0, 0, 0,
            ];
            std::ptr::copy_nonoverlapping(row.as_ptr(), sr.add(i * 12), 12);
        }
    }
    true
}

impl Gpu {
    /// `cap`: token capacity of the per-token buffers.
    /// Open the device and allocate the buffers. This needs only the file's
    /// header; `load_file` and `load_tables` must follow before `check`.
    pub fn new(m: &Mmb, max_stmts: usize, cap: u64, opts: Opts) -> Gpu {
        unsafe {
            let lap0 = Instant::now();
            let mut laps: Vec<(&str, f64)> = vec![];
            let entry = ash::Entry::load().expect("vulkan loader");
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
            let inst = entry
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
                .expect("vulkan instance");
            let pds = inst.enumerate_physical_devices().unwrap();
            let pd = pds
                .iter()
                .copied()
                .find(|&p| inst.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
                .or(pds.first().copied())
                .expect("no vulkan device");
            let qf = inst
                .get_physical_device_queue_family_properties(pd)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .unwrap() as u32;
            let prio = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
            let feats = vk::PhysicalDeviceFeatures::default().robust_buffer_access(std::env::var("MM0_UNCHECKED").is_err());
            let dev = inst
                .create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_features(&feats), None)
                .unwrap();
            let q = dev.get_device_queue(qf, 0);
            let pool = dev
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(qf)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            let cb = dev
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
                .unwrap()[0];

            laps.push(("device", lap0.elapsed().as_secs_f64()));
            // Shaders.
            let src = shader_source(&opts);
            let module = match naga::front::wgsl::parse_str(&src) {
                Ok(m) => m,
                Err(e) => panic!("{}", e.emit_to_string(&src)),
            };
            let info = match naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
            {
                Ok(i) => i,
                Err(e) => panic!("{}", e.emit_to_string(&src)),
            };
            let mut sopts = naga::back::spv::Options::default();
            // Local arrays are bounds-checked by naga; buffers by the driver
            // (robustBufferAccess, enabled at device creation), since naga
            // cannot bounds-check atomics.
            sopts.bounds_check_policies.index = naga::proc::BoundsCheckPolicy::ReadZeroSkipWrite;
            let spv = naga::back::spv::write_vec(&module, &info, &sopts, None).unwrap();
            laps.push(("wgsl to spir-v", lap0.elapsed().as_secs_f64()));
            let sm = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv), None).unwrap();
            let binds: Vec<_> = (0..NBIND as u32)
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b)
                        .descriptor_type(if b == 0 {
                            vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                        } else {
                            vk::DescriptorType::STORAGE_BUFFER
                        })
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let dsl = dev
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None)
                .unwrap();
            let dsls = [dsl];
            let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls), None).unwrap();
            // (entry points a variant leaves out are simply not built)
            let mut names: Vec<String> =
                ENTRIES.iter().filter(|e| src.contains(&format!("fn {e}("))).map(|s| s.to_string()).collect();
            for (n, _, _) in SCANS {
                for k in ["up", "down", "top"] {
                    names.push(format!("scan_{k}_{n}"));
                }
            }
            names.extend(["scan4_up", "scan4_down", "scan4_top"].map(String::from));
            let mut pipes = HashMap::new();
            for n in names {
                let cn = std::ffi::CString::new(n.clone()).unwrap();
                let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(&cn);
                let p = dev
                    .create_compute_pipelines(
                        vk::PipelineCache::null(),
                        &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
                        None,
                    )
                    .unwrap_or_else(|e| panic!("pipeline {n}: {:?}", e.1))[0];
                pipes.insert(n, p);
            }

            laps.push(("pipelines", lap0.elapsed().as_secs_f64()));
            // Buffers.
            let mp = inst.get_physical_device_memory_properties(pd);
            let mk = |size: u64, host: bool| -> Buf {
                let size = (size.max(64) + 63) & !63;
                let buf = dev
                    .create_buffer(
                        &vk::BufferCreateInfo::default().size(size).usage(
                            vk::BufferUsageFlags::STORAGE_BUFFER
                                | vk::BufferUsageFlags::TRANSFER_SRC
                                | vk::BufferUsageFlags::TRANSFER_DST,
                        ),
                        None,
                    )
                    .unwrap();
                let r = dev.get_buffer_memory_requirements(buf);
                let ty = (0..mp.memory_type_count)
                    .find(|&i| {
                        let f = mp.memory_types[i as usize].property_flags;
                        r.memory_type_bits & (1 << i) != 0
                            && if host {
                                f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
                            } else {
                                f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                                    && !f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                            }
                    })
                    .expect("memory type");
                let mem = dev
                    .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(r.size).memory_type_index(ty), None)
                    .unwrap_or_else(|e| panic!("allocating {} MB of GPU memory: {e:?}", size >> 20));
                dev.bind_buffer_memory(buf, mem, 0).unwrap();
                let ptr = if host {
                    dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u8
                } else {
                    std::ptr::null_mut()
                };
                Buf { buf, mem, size, ptr }
            };
            let w = |n: usize| n as u64 * 4;
            let sizes: [(u64, bool); NBUF] = [
                ((PBLOCK * PBLOCKS * 4) as u64, true),        // P
                (4096, true),                                 // G
                (cap * 4 + 256, false),                       // BY
                (w(max_stmts * 12 + 12), false),              // SR
                (w(m.terms.len() * 8), false),                // TM
                (w(m.thms.len() * 8), false),                 // TH
                (m.p_proof as u64 + 64, false),               // TB
                (w(128), false),                              // SO
                (cap * if opts.fastk != 0 { 14 } else { 8 } + w(max_stmts * 8) + 65536, false), // S
                (cap * 16 + 256, false),                      // T
                (cap + 65536, false),                         // A
                // (arena layout: a header slot per node, and V(e) per slot)
                (cap * if opts.arena { 8 } else { 4 } + 256, false),  // SV
                (cap * if opts.arena { 16 } else { 8 } + 256, false), // DP
                (cap * 6 + 256, false),                       // SC
            ];
            let bufs: Vec<Buf> = sizes.iter().map(|&(s, h)| mk(s, h)).collect();
            let stage = mk(64 << 20, true);
            let tstage: Vec<Buf> = (0..3).map(|_| mk(64 << 20, true)).collect();
            let bstage: Vec<Buf> = (0..3).map(|_| mk(cap * 4 + 4096 + w(max_stmts * 12 + 12), true)).collect();
            let rback = mk(w(max_stmts + 16), true);

            let ps = [
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(NBIND as u32),
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC).descriptor_count(1),
            ];
            let dpool = dev
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&ps), None)
                .unwrap();
            let ds = dev
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&dsls))
                .unwrap()[0];
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> = (0..NBIND)
                .map(|i| {
                    let range = if i == 0 { PBLOCK as u64 * 4 } else { vk::WHOLE_SIZE };
                    [vk::DescriptorBufferInfo::default().buffer(bufs[bind_buf(i)].buf).range(range)]
                })
                .collect();
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(i, inf)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(i as u32)
                        .descriptor_type(if i == 0 {
                            vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                        } else {
                            vk::DescriptorType::STORAGE_BUFFER
                        })
                        .buffer_info(inf)
                })
                .collect();
            dev.update_descriptor_sets(&writes, &[]);

            let mut g = Gpu {
                dev, q, cb, layout, ds, pipes, bufs, stage, tstage, bstage, rback, cap,
                nterms: m.terms.len() as u32,
                nthms: m.thms.len() as u32,
                laps: vec![],
                pv: [0; PBLOCK],
                recorded: 0,
                profile: std::env::var("MM0_TIMES").is_ok(),
                times: vec![],
                debug: false,
                counts: [0; 6],
                opts,
                ndef: 0,
            };
            assert!(!opts.arena || m.terms.len() < 1 << 20, "arena layout: too many terms for the node header");
            laps.push(("buffers", lap0.elapsed().as_secs_f64()));
            let mut prev = 0.0;
            for (n, t) in laps {
                g.laps.push((n, t - prev));
                prev = t;
            }
            g
        }
    }

    /// Upload the file up to the proof stream (the binders and unify streams
    /// of every term and theorem). That part of the file must have been read.
    pub fn load_file(&mut self, m: &Mmb) {
        let t0 = Instant::now();
        self.upload_piped(B_TB, &m.d[..m.p_proof], 16);
        let mut so = [0u32; 128];
        for (i, &s) in m.sorts.iter().enumerate() {
            so[i] = s as u32;
        }
        self.upload(B_SO, bytemuck::cast_slice(&so), 0, 0);
        self.laps.push(("file upload", t0.elapsed().as_secs_f64()));
    }

    /// Upload the table rows and parse every unify stream on the GPU
    /// (hypothesis counts, scratch needs, well-formedness). Comes after
    /// `load_file`.
    pub fn load_tables(&mut self, m: &Mmb, t: &Tables) {
        let t0 = Instant::now();
        assert!(t.terms.len() == m.terms.len() && t.thms.len() == m.thms.len());
        let rows = |v: &[crate::tables::Row]| -> Vec<u32> {
            v.iter().flat_map(|r| [r.nargs | r.flags << 16, r.aux, r.p_args, r.upos, r.need, 0, 0, 0]).collect()
        };
        self.upload(B_TM, bytemuck::cast_slice(&rows(&t.terms)), 0, 0);
        self.upload(B_TH, bytemuck::cast_slice(&rows(&t.thms)), 0, 0);
        self.laps.push(("row upload", t0.elapsed().as_secs_f64()));
        let t0 = Instant::now();
        self.set(Pm::NTERMS, self.nterms);
        self.set(Pm::NTHMS, self.nthms);
        self.set(Pm::TBLEN, m.p_proof as u32);
        self.run("streams", self.nterms as u64 + self.nthms as u64);
        self.run("streams_fix", self.nterms as u64 + self.nthms as u64);
        self.flush();
        self.times.clear();
        self.times.push(("streams".into(), t0.elapsed().as_secs_f64()));
        self.laps.push(("stream parse", t0.elapsed().as_secs_f64()));
        if std::env::var_os("MM0_TIMES").is_some() {
            for (n, t) in &self.laps {
                eprintln!("    engine: {n:<15} {:.1} ms", t * 1e3);
            }
        }
    }

    /// Submit the recorded dispatches and wait for them.
    fn flush(&mut self) {
        if self.recorded == 0 {
            return;
        }
        let t0 = Instant::now();
        unsafe {
            self.dev.end_command_buffer(self.cb).unwrap();
            let cbs = [self.cb];
            self.dev.queue_submit(self.q, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).unwrap();
            self.dev.queue_wait_idle(self.q).unwrap();
        }
        self.recorded = 0;
        if !self.profile {
            self.time("gpu passes", t0.elapsed().as_secs_f64());
        }
    }

    fn time(&mut self, key: &str, dt: f64) {
        match self.times.iter_mut().find(|(n, _)| n == key) {
            Some(e) => e.1 += dt,
            None => self.times.push((key.to_string(), dt)),
        }
    }

    /// One-off command (buffer copies), run immediately.
    fn submit(&mut self, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) {
        self.flush();
        unsafe {
            self.dev.begin_command_buffer(self.cb, &vk::CommandBufferBeginInfo::default()).unwrap();
            f(&self.dev, self.cb);
            self.dev.end_command_buffer(self.cb).unwrap();
            let cbs = [self.cb];
            self.dev.queue_submit(self.q, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).unwrap();
            self.dev.queue_wait_idle(self.q).unwrap();
        }
    }

    /// Copy `data` (plus `pad` zero bytes) into buffer `b` at byte `off`,
    /// through the staging buffer, in pieces if necessary.
    fn upload(&mut self, b: usize, data: &[u8], pad: usize, off: u64) {
        let total = (data.len() + pad) as u64;
        assert!(off + total <= self.bufs[b].size, "upload too large for buffer {b}");
        let piece = self.stage.size as usize - 4096;
        let mut done = 0usize;
        while (done as u64) < total {
            let n = (total as usize - done).min(piece);
            let from_data = data.len().saturating_sub(done).min(n);
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr().add(done.min(data.len())), self.stage.ptr, from_data);
                std::ptr::write_bytes(self.stage.ptr.add(from_data), 0, n - from_data);
            }
            let (src, dst) = (self.stage.buf, self.bufs[b].buf);
            let region = vk::BufferCopy::default().dst_offset(off + done as u64).size(n as u64);
            self.submit(|dev, cb| unsafe { dev.cmd_copy_buffer(cb, src, dst, &[region]) });
            done += n;
        }
    }

    /// `upload` to the start of buffer `b` for big data: helper threads fill
    /// the staging buffers while the GPU copies from the ones already full.
    /// (Filling is the slower half; the pieces may land in any order.)
    fn upload_piped(&mut self, b: usize, data: &[u8], pad: usize) {
        let total = data.len() + pad;
        assert!(total as u64 <= self.bufs[b].size, "upload too large for buffer {b}");
        let piece = self.stage.size as usize - 4096;
        let bufs: Vec<&Buf> = std::iter::once(&self.stage).chain(&self.tstage).collect();
        let stages: Vec<Stage> = bufs.iter().map(|b| Stage { ptr: b.ptr, size: piece }).collect();
        let handles: Vec<vk::Buffer> = bufs.iter().map(|b| b.buf).collect();
        let stages = &stages;
        // (stage, offset, length) of a filled piece; and the stages free to fill
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, usize, usize)>(stages.len());
        let (free_tx, free_rx) = std::sync::mpsc::channel::<usize>();
        for i in 0..stages.len() {
            free_tx.send(i).unwrap();
        }
        let free_rx = std::sync::Mutex::new(free_rx);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let (free_rx, next) = (&free_rx, &next);
        std::thread::scope(|sc| {
            for _ in 0..stages.len() - 1 {
                let tx = tx.clone();
                sc.spawn(move || loop {
                    let done = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) * piece;
                    if done >= total {
                        return;
                    }
                    let n = (total - done).min(piece);
                    let Ok(i) = free_rx.lock().unwrap().recv() else { return };
                    let from_data = data.len().saturating_sub(done).min(n);
                    unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr().add(done.min(data.len())), stages[i].ptr, from_data);
                        std::ptr::write_bytes(stages[i].ptr.add(from_data), 0, n - from_data);
                    }
                    if tx.send((i, done, n)).is_err() {
                        return;
                    }
                });
            }
            drop(tx);
            for (i, done, n) in rx {
                let (src, dst) = (handles[i], self.bufs[b].buf);
                let region = vk::BufferCopy::default().dst_offset(done as u64).size(n as u64);
                self.submit(|dev, cb| unsafe { dev.cmd_copy_buffer(cb, src, dst, &[region]) });
                let _ = free_tx.send(i);
            }
        });
    }

    /// Read `len` words of buffer `b` starting at word `off`.
    pub fn read(&mut self, b: usize, off: u64, len: usize) -> Vec<u32> {
        if len == 0 {
            return vec![];
        }
        assert!(len as u64 * 4 <= self.rback.size);
        let (src, dst) = (self.bufs[b].buf, self.rback.buf);
        let region = vk::BufferCopy::default().src_offset(off * 4).size(len as u64 * 4);
        self.submit(|dev, cb| unsafe { dev.cmd_copy_buffer(cb, src, dst, &[region]) });
        unsafe { std::slice::from_raw_parts(self.rback.ptr as *const u32, len).to_vec() }
    }

    fn setp(&mut self, i: usize, v: u32) {
        self.pv[i] = v;
    }
    fn set(&mut self, p: Pm, v: u32) {
        self.pv[p as usize] = v;
    }
    /// Read a global written by the shaders (runs everything recorded first).
    fn g(&mut self, i: usize) -> u32 {
        self.flush();
        unsafe { *(self.bufs[B_G].ptr as *const u32).add(i) }
    }
    fn setg(&mut self, i: usize, v: u32) {
        self.flush();
        unsafe { *(self.bufs[B_G].ptr as *mut u32).add(i) = v }
    }

    /// Record one pass over `threads` invocations with the current parameters.
    fn run(&mut self, name: &str, threads: u64) {
        let t0 = Instant::now();
        let groups = threads.div_ceil(64).max(1);
        let gx = groups.min(16384);
        let gy = groups.div_ceil(gx);
        self.set(Pm::ROW, (gx * 64) as u32);
        let pipe = self.pipes[name];
        unsafe {
            if self.recorded == 0 {
                self.dev.begin_command_buffer(self.cb, &vk::CommandBufferBeginInfo::default()).unwrap();
            }
            let blk = self.recorded;
            std::ptr::copy_nonoverlapping(self.pv.as_ptr(), (self.bufs[B_P].ptr as *mut u32).add(blk * PBLOCK), PBLOCK);
            self.dev.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, pipe);
            self.dev.cmd_bind_descriptor_sets(
                self.cb,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.ds],
                &[(blk * PBLOCK * 4) as u32],
            );
            self.dev.cmd_dispatch(self.cb, gx as u32, gy as u32, 1);
            // Passes depend on each other's writes: without a barrier the
            // GPU may overlap consecutive dispatches.
            let mb = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            self.dev.cmd_pipeline_barrier(
                self.cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
        self.recorded += 1;
        if self.profile || self.recorded == PBLOCKS {
            self.flush();
            let key = if name.starts_with("scan") { "scan" } else { name };
            self.time(key, t0.elapsed().as_secs_f64());
        }
    }

    /// Exclusive prefix scan of S[off..off+len) with operator `kind`; the
    /// total is left in G[gslot]. `tmp` is free arena space for block sums.
    fn scan(&mut self, kind: &str, off: u32, len: u32, tmp: u32, gslot: usize) {
        self.set(Pm::GSLOT, gslot as u32);
        if len <= 64 {
            self.set(Pm::SOFF, off);
            self.set(Pm::SLEN, len);
            self.run(&format!("scan_top_{kind}"), 1);
            return;
        }
        let nb = len.div_ceil(64);
        self.set(Pm::SOFF, off);
        self.set(Pm::SLEN, len);
        self.set(Pm::STMP, tmp);
        self.run(&format!("scan_up_{kind}"), nb as u64);
        self.scan(kind, tmp, nb, tmp + nb, gslot);
        self.set(Pm::SOFF, off);
        self.set(Pm::SLEN, len);
        self.set(Pm::STMP, tmp);
        self.run(&format!("scan_down_{kind}"), nb as u64);
    }

    /// Four scans at once over `len` vec4s (sums; channel y saturates). `off`
    /// and `tmp` are in units of four words; totals go to G[gslot..gslot+4].
    fn scan4(&mut self, off: u32, len: u32, tmp: u32, gslot: usize) {
        self.set(Pm::GSLOT, gslot as u32);
        self.set(Pm::SOFF, off);
        self.set(Pm::SLEN, len);
        if len <= 64 {
            self.run("scan4_top", 1);
            return;
        }
        let nb = len.div_ceil(64);
        self.set(Pm::STMP, tmp);
        self.run("scan4_up", nb as u64);
        self.scan4(tmp, nb, tmp + nb, gslot);
        self.set(Pm::SOFF, off);
        self.set(Pm::SLEN, len);
        self.set(Pm::STMP, tmp);
        self.run("scan4_down", nb as u64);
    }

    /// Handles to the batch staging buffers, for `fill`.
    pub fn stages(&self) -> Vec<Stage> {
        self.bstage.iter().map(|b| Stage { ptr: b.ptr, size: b.size as usize }).collect()
    }

    /// Check a batch that `fill` has put in staging buffer `stage`: the
    /// statements `rows` occupy bytes `lo..hi` of the file.
    /// Returns, per statement, whether it is established as valid.
    pub fn check(&mut self, rows: &[SRow], hi: usize, stage: usize) -> Result<Vec<bool>, Bail> {
        let lo = rows[0].off;
        let ns = rows.len();
        let b = hi - lo;
        if b as u64 + 256 > self.bufs[B_BY].size {
            return Err(Bail::TooBig("bytes"));
        }
        let t0 = Instant::now();
        let (src, by, sr) = (self.bstage[stage].buf, self.bufs[B_BY].buf, self.bufs[B_SR].buf);
        let r1 = vk::BufferCopy::default().size(b as u64 + 200);
        let r2 = vk::BufferCopy::default().src_offset(sr_offset(b) as u64).size(ns as u64 * 48);
        self.submit(|dev, cb| unsafe {
            dev.cmd_copy_buffer(cb, src, by, &[r1]);
            dev.cmd_copy_buffer(cb, src, sr, &[r2]);
        });
        self.time("copy to vram", t0.elapsed().as_secs_f64());

        let s_words = (self.bufs[B_S].size / 4) as u64;
        let a_words = (self.bufs[B_A].size / 4) as u64;
        if ns >= 1 << 19 {
            return Err(Bail::TooBig("statements"));
        }
        let nch = (b / 64 + 1) as u32;
        self.setg(G_FRAME, 0);
        self.setg(G_ANYDEPS, 0);
        self.set(Pm::B, b as u32);
        self.set(Pm::NS, ns as u32);
        self.set(Pm::NCH, nch);
        self.set(Pm::NTERMS, self.nterms);
        self.set(Pm::NTHMS, self.nthms);

        // Arena layout, part 1: chunk arrays.
        let top = std::cell::Cell::new(0u64);
        let alloc = |n: u32| {
            let o = top.get();
            top.set(o + n as u64);
            o.min(u32::MAX as u64) as u32
        };
        let fits = |extra: u64| top.get() + extra + 4096 <= s_words;
        let ocmap = alloc(nch + 1);
        // (scan4: two arrays of vec4, addressed in units of four words)
        let oc = alloc(8 * (nch + 1) + 8);
        let (oc4a, oc4b) = (oc.div_ceil(4), oc.div_ceil(4) + nch + 1);
        let ohb = alloc(nch + 1);
        self.set(Pm::OHB, ohb);
        self.set(Pm::OCMAP, ocmap);
        self.set(Pm::OC, if self.opts.scan4 { oc4a } else { oc });
        self.set(Pm::OC2, oc4b);
        let tmp0 = top.get() as u32;
        if !fits(nch as u64 / 8 + 64) {
            return Err(Bail::TooBig("arena"));
        }
        // Phase 1: command boundaries and per-chunk counts.
        self.run("tok_map", nch as u64);
        self.scan("comp", ocmap, nch, tmp0, 8);
        self.run("tok_count", nch as u64);
        if self.opts.scan4 {
            let tmp4 = tmp0.div_ceil(4);
            self.scan4(oc4a, nch, tmp4, 9);
            self.scan4(oc4b, nch, tmp4, 13);
        } else {
            for k in 0..8u32 {
                // slot counts saturate, so a bounded total means nothing wrapped
                self.scan(if k == 1 { "sat" } else { "add" }, oc + k * (nch + 1), nch, tmp0, 9 + k as usize);
            }
        }
        self.run("chunk_hb", nch as u64);
        self.scan("last", ohb, nch, tmp0, 24);
        let n = self.g(9);
        let nslot = self.g(10);
        let (nstmt, nheap, nconv, nhyp, njob) = (self.g(12), self.g(13), self.g(14), self.g(15), self.g(16));
        if std::env::var("MM0_DEBUG").is_ok() {
            let gs: Vec<u32> = (8..17).map(|i| self.g(i)).collect();
            eprintln!("b={b} ns={ns} nch={nch} totals(comp,n,slot,dep,stmt,heap,conv,hyp,job)={gs:?}");
        }
        if n as u64 > self.cap {
            return Err(Bail::TooBig("tokens"));
        }
        if nslot as u64 * 4 + 256 > self.bufs[B_SV].size {
            return Err(Bail::TooBig("slots"));
        }
        if nstmt != ns as u32 {
            return Err(Bail::Framing);
        }
        self.set(Pm::N, n);
        self.set(Pm::NCONV, nconv);
        self.set(Pm::NJOB, njob);

        // Part 2: atomic buffer (class masks, min tree), statements, lists.
        let nblk = n / 32 + 1;
        self.set(Pm::NBLK, nblk);
        // (each level starts on a 16-word boundary and is padded to whole nodes)
        let mut atop = (3 * nblk as u64 + 15) & !15;
        let mut lv = 0;
        let mut sz = n;
        loop {
            sz = sz / 16 + 1;
            lv += 1;
            self.setp(P_MOFF + lv, atop as u32);
            self.setp(P_MSZ + lv, sz);
            atop += (sz as u64 + 15) & !15;
            if lv == 1 {
                self.set(Pm::ACLR, atop as u32);
            }
            if sz <= 1 || lv == 12 {
                break;
            }
        }
        self.set(Pm::MLV, lv as u32);
        self.set(Pm::ACLRZ, 3 * nblk);
        if atop + 64 > a_words {
            return Err(Bail::TooBig("atomics"));
        }
        let orpre = alloc(3 * nblk);
        self.set(Pm::ORPRE, orpre);
        let v = alloc(ns as u32 + 1);
        self.set(Pm::OSTOK, v);
        let ofail = alloc(ns as u32);
        self.set(Pm::OFAIL, ofail);
        let v = alloc(ns as u32);
        self.set(Pm::OSFLG, v);
        let v = alloc(nheap);
        self.set(Pm::OHEAPL, v);
        let v = alloc(nconv);
        self.set(Pm::OCONVL, v);
        let v = alloc(nconv);
        self.set(Pm::OCINFO, v);
        let v = alloc(nhyp);
        self.set(Pm::OHYPL, v);
        let v = alloc(njob);
        self.set(Pm::OJOBL, v);
        let ojbase = alloc(njob + 1);
        self.set(Pm::OJBASE, ojbase);
        if self.opts.heapres {
            let v = alloc(2 * nheap);
            self.set(Pm::OHV, v);
            self.set(Pm::NHEAP, nheap);
        }
        let tmp1 = top.get() as u32;
        if !fits(n as u64 / 32 + njob as u64 / 32) {
            return Err(Bail::TooBig("arena"));
        }

        // Phase 2: everything per token.
        let aclr = self.pv[Pm::ACLR as usize];
        self.run("aclear", (aclr as u64).div_ceil(64));
        self.run("emit", nch as u64 * self.opts.emit_q as u64);
        self.run("rank_pre", nblk as u64);
        for c in 0..3 {
            self.scan("add", orpre + c * nblk, nblk, tmp1, 17 + c as usize);
        }
        self.run("stmt_tok", ns as u64 + 1);
        if self.g(G_FRAME) != 0 {
            return Err(Bail::Framing);
        }
        self.run("stmt_init", ns as u64);
        for l in 2..=lv {
            self.set(Pm::A, l as u32);
            let sz = self.pv[P_MSZ + l];
            self.run("mintree", (sz as u64 + 15) & !15);
        }
        if self.opts.heapres {
            self.run("heap_res", nheap as u64);
        }
        let two = self.opts.fastk != 0;
        let mut odfp = 0;
        if two {
            let v = alloc(n);
            self.set(Pm::ODEF, v);
            let odfm = alloc(nblk);
            odfp = alloc(nblk);
            self.set(Pm::ODFM, odfm);
            self.set(Pm::ODFP, odfp);
            if !fits(n as u64 / 32 + 64) {
                return Err(Bail::TooBig("arena"));
            }
        }
        self.run("resolve", n as u64);
        if two {
            let tmp = top.get() as u32;
            self.run("def_build", nblk as u64);
            self.scan("add", odfp, nblk, tmp, 23);
            let ndef = self.g(23);
            let odfl = alloc(ndef);
            if !fits(0) {
                return Err(Bail::TooBig("arena"));
            }
            self.set(Pm::ODFL, odfl);
            self.set(Pm::NDEF, ndef);
            self.run("def_list", nblk as u64);
            self.run("resolve_slow", ndef as u64);
            self.ndef += ndef as u64;
        }
        if self.g(G_ANYDEPS) != 0 {
            let odtm = alloc(nblk);
            let odtp = alloc(nblk);
            self.set(Pm::ODTM, odtm);
            self.set(Pm::ODTP, odtp);
            let tmp3 = top.get() as u32;
            if !fits(n as u64 / 32) {
                return Err(Bail::TooBig("arena"));
            }
            self.run("dt_build", nblk as u64);
            self.scan("add", odtp, nblk, tmp3, 21);
            let ndt = self.g(21);
            let odtl = alloc(ndt);
            if !fits(0) {
                return Err(Bail::TooBig("arena"));
            }
            self.set(Pm::ODTL, odtl);
            self.set(Pm::NDT, ndt);
            self.run("dt_list", nblk as u64);
            self.set(Pm::A, 32768);
            self.run("deps_stmt", ns as u64);
        }
        self.run("regions", nconv as u64);
        // (jobcls: class per job, two vec4 count arrays per block of 16 jobs, the grouped list)
        let nb16 = njob / 16 + 1;
        let (mut ocla, mut oclb) = (0, 0);
        if self.opts.jobcls {
            let v = alloc(njob);
            self.set(Pm::OJCLS, v);
            let v = alloc(8 * nb16 + 8);
            ocla = v.div_ceil(4);
            oclb = ocla + nb16;
            self.set(Pm::OCLA, ocla);
            self.set(Pm::OCLB, oclb);
            let v = alloc(njob);
            self.set(Pm::OJL2, v);
        }
        let tmp4 = top.get() as u32;
        if !fits(njob as u64 / 8 + 64) {
            return Err(Bail::TooBig("arena"));
        }
        self.run("job_len", njob.max(1) as u64);
        self.scan("sat", ojbase, njob + 1, tmp4, 22);
        if self.opts.jobcls {
            self.run("cls_count", nb16 as u64);
            self.scan4(ocla, nb16, tmp4.div_ceil(4), 24);
            self.scan4(oclb, nb16, tmp4.div_ceil(4), 28);
        }
        let nscratch = self.g(22);
        if nscratch as u64 * 4 + 256 > self.bufs[B_SC].size {
            return Err(Bail::TooBig("scratch"));
        }
        if self.opts.jobcls {
            let mut base = 0u32;
            for c in 0..8 {
                self.setp(Pm::CB0 as usize + c, base);
                base += self.g(24 + c);
            }
            self.run("cls_list", nb16 as u64);
        }
        self.run("unify", njob as u64);
        self.flush();
        for (i, v) in [n, nslot, njob, nscratch, nheap, nconv].into_iter().enumerate() {
            self.counts[i] += v as u64;
        }

        let t0 = Instant::now();
        let fail = self.read(B_S, ofail as u64, ns);
        self.time("readback", t0.elapsed().as_secs_f64());
        Ok((0..ns).map(|s| rows[s].eligible && fail[s] == 0).collect())
    }
}
