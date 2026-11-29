//! Raw-Vulkan probe: how fast can bytes reach a compute shader if we skip
//! wgpu's staging path? Tests mapped host-visible (GTT) memory, GTT->VRAM
//! copies, and zero-copy import of host pages (VK_EXT_external_memory_host).
use ash::vk;
use std::ffi::c_void;
use std::time::Instant;

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i * 1024u >= arrayLength(&data)) { return; }
  var acc = 0u;
  let b = i * 1024u;
  for (var k = 0u; k < 1024u; k++) { acc += data[b + k]; }
  outp[i] = acc;
}
"#;

struct Ctx {
    inst: ash::Instance,
    pd: vk::PhysicalDevice,
    dev: ash::Device,
    q: vk::Queue,
    pool: vk::CommandPool,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    dsl: vk::DescriptorSetLayout,
    dpool: vk::DescriptorPool,
}

impl Ctx {
    unsafe fn mem_type(&self, bits: u32, want: vk::MemoryPropertyFlags, exact: bool) -> u32 {
        let mp = unsafe { self.inst.get_physical_device_memory_properties(self.pd) };
        (0..mp.memory_type_count)
            .find(|&i| {
                let f = mp.memory_types[i as usize].property_flags;
                bits & (1 << i) != 0 && if exact { f == want } else { f.contains(want) }
            })
            .expect("memory type")
    }
    unsafe fn buffer(&self, size: u64, props: vk::MemoryPropertyFlags) -> (vk::Buffer, vk::DeviceMemory) {
        unsafe {
            let b = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST), None).unwrap();
            let r = self.dev.get_buffer_memory_requirements(b);
            let exact = props == vk::MemoryPropertyFlags::DEVICE_LOCAL;
            let ty = self.mem_type(r.memory_type_bits, props, exact);
            let m = self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(r.size).memory_type_index(ty), None).unwrap();
            self.dev.bind_buffer_memory(b, m, 0).unwrap();
            (b, m)
        }
    }
    unsafe fn import(&self, ptr: *mut c_void, size: u64) -> Result<(vk::Buffer, vk::DeviceMemory), vk::Result> {
        unsafe {
            let ext = ash::ext::external_memory_host::Device::new(&self.inst, &self.dev);
            let ht = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
            let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
            (ext.fp().get_memory_host_pointer_properties_ext)(self.dev.handle(), ht, ptr, &mut hp).result()?;
            let mut ebi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
            let b = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC).push_next(&mut ebi), None)?;
            let r = self.dev.get_buffer_memory_requirements(b);
            let ty = (0..32).find(|i| hp.memory_type_bits & r.memory_type_bits & (1 << i) != 0).ok_or(vk::Result::ERROR_UNKNOWN)?;
            let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(ht).host_pointer(ptr);
            let m = self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut imp), None)?;
            self.dev.bind_buffer_memory(b, m, 0)?;
            Ok((b, m))
        }
    }
    unsafe fn submit(&self, f: impl FnOnce(vk::CommandBuffer)) {
        unsafe {
            let cb = self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)).unwrap()[0];
            self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
            f(cb);
            self.dev.end_command_buffer(cb).unwrap();
            let cbs = [cb];
            self.dev.queue_submit(self.q, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).unwrap();
            self.dev.queue_wait_idle(self.q).unwrap();
            self.dev.free_command_buffers(self.pool, &cbs);
        }
    }
    /// Run the block-sum shader over `data` (size bytes); returns seconds.
    unsafe fn compute(&self, data: vk::Buffer, size: u64, out: vk::Buffer) -> f64 {
        unsafe {
            let layouts = [self.dsl];
            let ds = self.dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.dpool).set_layouts(&layouts)).unwrap()[0];
            let i0 = [vk::DescriptorBufferInfo::default().buffer(data).range(size)];
            let i1 = [vk::DescriptorBufferInfo::default().buffer(out).range(vk::WHOLE_SIZE)];
            self.dev.update_descriptor_sets(&[
                vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&i0),
                vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&i1)], &[]);
            let groups = (size / 4096).div_ceil(64) as u32;
            let t = Instant::now();
            self.submit(|cb| {
                self.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe);
                self.dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[ds], &[]);
                self.dev.cmd_dispatch(cb, groups, 1, 1);
            });
            let dt = t.elapsed().as_secs_f64();
            self.dev.free_descriptor_sets(self.dpool, &[ds]).unwrap();
            dt
        }
    }
}

fn gbps(bytes: u64, s: f64) -> String { format!("{:.3}s = {:.1} GB/s", s, bytes as f64 / 1e9 / s) }

fn main() { unsafe { run() } }

unsafe fn run() { unsafe {
    let file_arg = std::env::args().nth(1);
    let entry = ash::Entry::load().unwrap();
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let inst = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
    let pd = inst.enumerate_physical_devices().unwrap().into_iter()
        .find(|&p| inst.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).expect("discrete gpu");
    let qf = inst.get_physical_device_queue_family_properties(pd).iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).unwrap() as u32;
    let prio = [1.0f32];
    let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
    let exts = [ash::ext::external_memory_host::NAME.as_ptr()];
    let dev = inst.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&exts), None).unwrap();
    let q = dev.get_device_queue(qf, 0);
    let pool = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None).unwrap();

    let module = naga::front::wgsl::parse_str(SHADER).unwrap();
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
    let spv = naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None).unwrap();
    let sm = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv), None).unwrap();
    let binds = [0, 1].map(|b| vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE));
    let dsl = dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None).unwrap();
    let dsls = [dsl];
    let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls), None).unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(c"main");
    let pipe = dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).unwrap()[0];
    let ps = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(8)];
    let dpool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(4).pool_sizes(&ps).flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET), None).unwrap();
    let c = Ctx { inst, pd, dev, q, pool, layout, pipe, dsl, dpool };

    let size: u64 = 1 << 30;
    let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    // Source data in anonymous, page-aligned host memory.
    let mut host = memmap2::MmapMut::map_anon(size as usize).unwrap();
    {
        let w: &mut [u32] = std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u32, size as usize / 4);
        let mut s = 0x9E3779B9u32;
        for v in w.iter_mut() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; *v = s; }
    }
    let words = |p: *const u8, n: u64| std::slice::from_raw_parts(p as *const u32, n as usize / 4);
    let expect = words(host.as_ptr(), size).iter().fold(0u32, |a, &b| a.wrapping_add(b));

    let (out, outm) = c.buffer(size / 1024, hv);
    let outp = c.dev.map_memory(outm, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *const u8;
    let check = |n: u64| words(outp, n / 1024).iter().fold(0u32, |a, &b| a.wrapping_add(b));

    let (gtt, gttm) = c.buffer(size, hv);
    let gp = c.dev.map_memory(gttm, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;
    let (vram, _) = c.buffer(size, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    c.compute(vram, size, out); // warm up pipeline + touch VRAM

    for r in 0..3 {
        println!("--- round {r} (1 GiB)");
        let t = Instant::now();
        std::ptr::copy_nonoverlapping(host.as_ptr(), gp, size as usize);
        println!("A memcpy host -> mapped GTT      {}", gbps(size, t.elapsed().as_secs_f64()));
        let dt = c.compute(gtt, size, out);
        println!("B shader reads GTT directly      {}  ok={}", gbps(size, dt), check(size) == expect);
        let t = Instant::now();
        c.submit(|cb| c.dev.cmd_copy_buffer(cb, gtt, vram, &[vk::BufferCopy::default().size(size)]));
        println!("C GPU copy GTT -> VRAM           {}", gbps(size, t.elapsed().as_secs_f64()));
        let dt = c.compute(vram, size, out);
        println!("D shader reads VRAM              {}  ok={}", gbps(size, dt), check(size) == expect);
        let t = Instant::now();
        match c.import(host.as_mut_ptr() as *mut c_void, size) {
            Ok((b, m)) => {
                let ti = t.elapsed().as_secs_f64();
                let dt = c.compute(b, size, out);
                println!("E zero-copy import anon pages    import {:.3}s, shader {}  ok={}", ti, gbps(size, dt), check(size) == expect);
                let t = Instant::now();
                c.submit(|cb| c.dev.cmd_copy_buffer(cb, b, vram, &[vk::BufferCopy::default().size(size)]));
                println!("F GPU copy imported -> VRAM      {}", gbps(size, t.elapsed().as_secs_f64()));
                c.dev.destroy_buffer(b, None);
                c.dev.free_memory(m, None);
            }
            Err(e) => println!("E import anon pages failed: {e:?}"),
        }
    }

    if let Some(path) = file_arg {
        let mut f = std::fs::File::open(&path).unwrap();
        let flen = (f.metadata().unwrap().len().min(size)) & !4095;
        let fm = memmap2::MmapOptions::new().len(flen as usize).map_copy_read_only(&f).unwrap();
        let fexpect = words(fm.as_ptr(), flen).iter().fold(0u32, |a, &b| a.wrapping_add(b));
        println!("--- file {path} ({} MB, page cache warm)", flen >> 20);
        match c.import(fm.as_ptr() as *mut c_void, flen) {
            Ok((b, _)) => {
                let dt = c.compute(b, flen, out);
                println!("G zero-copy import of file mmap  shader {}  ok={}", gbps(flen, dt), check(flen) == fexpect);
            }
            Err(e) => println!("G import of file-backed mmap failed: {e:?}"),
        }
        for _ in 0..2 {
            let t = Instant::now();
            f.read_exact_at_start(std::slice::from_raw_parts_mut(gp, flen as usize));
            let tr = t.elapsed().as_secs_f64();
            let dt = c.compute(gtt, flen, out);
            println!("H read() file -> mapped GTT      {}; shader {}  ok={}", gbps(flen, tr), gbps(flen, dt), check(flen) == fexpect);
        }
    }
}}

trait ReadStart { fn read_exact_at_start(&mut self, buf: &mut [u8]); }
impl ReadStart for std::fs::File {
    fn read_exact_at_start(&mut self, buf: &mut [u8]) {
        use std::os::unix::fs::FileExt;
        self.read_exact_at(buf, 0).unwrap();
    }
}
