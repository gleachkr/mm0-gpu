//! Throughput probe: how fast can this GPU ingest bytes and chase pointers?
use std::time::Instant;
use wgpu::util::DeviceExt;

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32>;
@group(0) @binding(2) var<uniform> prm: vec4<u32>; // n, base, steps, _

// sequential streaming pass
@compute @workgroup_size(256)
fn stream(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = prm.y + g.x;
  if (i + 1u >= prm.x) { return; }
  outp[i] = data[i] * 2654435761u + data[i + 1u];
}

// dependent random gathers, `steps` per thread
@compute @workgroup_size(256)
fn chase(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = prm.y + g.x;
  var x = i;
  var acc = 0u;
  for (var s = 0u; s < prm.z; s++) { x = data[x % prm.x]; acc ^= x; }
  outp[i] = acc;
}
"#;

fn main() {
    pollster::block_on(run());
}

async fn run() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .expect("adapter");
    let info = adapter.get_info();
    let lim = adapter.limits();
    println!("{} ({:?}), max_buffer {} MB, max_binding {} MB", info.name, info.backend,
        lim.max_buffer_size >> 20, lim.max_storage_buffer_binding_size >> 20);
    let (dev, q) = adapter
        .request_device(&wgpu::DeviceDescriptor { required_limits: lim.clone(), ..Default::default() })
        .await
        .expect("device");

    let n: u32 = 64 << 20; // 64M words = 256 MB
    let mut host = vec![0u32; n as usize];
    let mut s = 0x9E3779B9u32;
    for v in host.iter_mut() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; *v = s; }

    let mk = |usage| dev.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: n as u64 * 4, usage, mapped_at_creation: false });
    let data = mk(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
    let outp = mk(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let wait = |dev: &wgpu::Device| { dev.poll(wgpu::PollType::wait_indefinitely()).unwrap(); };
    let small = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    // Force completion by reading 16 bytes back.
    let sync = |off: u64| -> u32 {
        let mut e = dev.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(&outp, off, &small, 0, 16);
        q.submit([e.finish()]);
        small.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        wait(&dev);
        let v = u32::from_le_bytes(small.slice(..).get_mapped_range().unwrap()[0..4].try_into().unwrap());
        small.unmap();
        v
    };

    for round in 0..3 {
        let t = Instant::now();
        q.write_buffer(&data, 0, bytemuck::cast_slice(&host));
        q.submit([]);
        sync(0);
        let dt = t.elapsed().as_secs_f64();
        println!("upload[{round}] 256 MB: {:.3}s = {:.2} GB/s", dt, 0.256 / dt);
    }

    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    for (entry, total, steps) in [("stream", n, 0u32), ("chase", n / 16, 16), ("chase", n / 64, 64)] {
        let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some(entry),
            compilation_options: Default::default(), cache: None });
        for round in 0..3 {
            let t = Instant::now();
            let mut e = dev.create_command_encoder(&Default::default());
            // 65535 workgroups max per dispatch dimension: chunk it.
            let per = 65535u32 * 256;
            let mut base = 0;
            while base < total {
                let cnt = (total - base).min(per);
                let prm = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None,
                    contents: bytemuck::cast_slice(&[n, base, steps, 0]), usage: wgpu::BufferUsages::UNIFORM });
                let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None,
                    layout: &pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: data.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: outp.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: prm.as_entire_binding() },
                    ] });
                let mut p = e.begin_compute_pass(&Default::default());
                p.set_pipeline(&pipe);
                p.set_bind_group(0, &bg, &[]);
                p.dispatch_workgroups(cnt.div_ceil(256), 1, 1);
                drop(p);
                base += cnt;
            }
            q.submit([e.finish()]);
            let v = sync(4096);
            let dt = t.elapsed().as_secs_f64();
            let ops = total as f64 * steps.max(1) as f64;
            println!("{entry}/{steps}[{round}]: {:.3}s = {:.0} M ops/s (check {v:08x})", dt, ops / dt / 1e6);
        }
    }

    // CPU comparison for the chase, 8 threads
    use rayon::prelude::*;
    let t = Instant::now();
    let total = n / 16;
    let x: u32 = (0..total).into_par_iter().map(|i| {
        let mut x = i; let mut acc = 0;
        for _ in 0..16 { x = host[(x % n) as usize]; acc ^= x; }
        acc }).reduce(|| 0, |a, b| a ^ b);
    let dt = t.elapsed().as_secs_f64();
    println!("cpu chase/16 ({} threads): {:.3}s = {:.0} M ops/s ({x:08x})", rayon::current_num_threads(), dt, total as f64 * 16.0 / dt / 1e6);
}
