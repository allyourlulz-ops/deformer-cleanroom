//! Optional GPU backend (cargo feature `gpu`): wgpu compute shaders in WGSL,
//! running on Vulkan (Windows/Linux), DX12 (Windows) or Metal (macOS).
//!
//! Weights stay resident on the device as f32. Activations are streamed through
//! bounded scratch buffers and attention is tiled (flash-style online softmax),
//! so no buffer exceeds [`SCRATCH_BYTES`] apart from the per-slot De-Mix streams
//! and the decoder's skip K/V, whose sizes are fixed by the model shape.
//! STFT / iSTFT and the overlap-add stay on the CPU.

mod model;
mod shaders;

pub use model::{memory_estimate, GpuDeFormer};

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// Upper bound for a single streamed scratch buffer.
pub const SCRATCH_BYTES: usize = 64 << 20;
const UNI_SLOT: u64 = 256;
const UNI_SLOTS: u64 = 1024;
const NPARAM: usize = 32;

/// What the GPU backend ran on.
#[derive(Clone, Debug)]
pub struct AdapterSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
}

impl std::fmt::Display for AdapterSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}, {}, driver {})", self.name, self.backend, self.device_type, self.driver)
    }
}

struct Dev {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: HashMap<&'static str, wgpu::ComputePipeline>,
    uni: wgpu::Buffer,
    dummy: wgpu::Buffer,
    enc: Mutex<Option<wgpu::CommandEncoder>>,
    slot: AtomicU64,
}

/// Byte accounting of live device buffers (allocation-time view).
#[derive(Default)]
struct MemStat {
    live: AtomicU64,
    peak: AtomicU64,
}

/// A device context. `dev == None` is a dry run: buffers are only counted,
/// nothing executes (used for memory estimates without an adapter).
pub struct Gpu {
    dev: Option<Dev>,
    mem: Arc<MemStat>,
    pub adapter: Option<AdapterSummary>,
    pub max_binding: u64,
}

/// A device buffer of f32 elements.
pub struct GBuf {
    buf: Option<wgpu::Buffer>,
    pub len: usize,
    mem: Arc<MemStat>,
}

impl Drop for GBuf {
    fn drop(&mut self) {
        self.mem.live.fetch_sub(4 * self.len as u64, Relaxed);
    }
}

fn pick_adapter(instance: &wgpu::Instance) -> Result<wgpu::Adapter, String> {
    if let Ok(want) = std::env::var("DEFORMER_GPU_ADAPTER") {
        let want = want.to_ascii_lowercase();
        let all = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
        let names: Vec<String> = all.iter().map(|a| a.get_info().name).collect();
        return all
            .into_iter()
            .find(|a| a.get_info().name.to_ascii_lowercase().contains(&want))
            .ok_or_else(|| format!("no adapter matches DEFORMER_GPU_ADAPTER={want}; available: {names:?}"));
    }
    let opts = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    };
    if let Ok(a) = pollster::block_on(instance.request_adapter(&opts)) {
        return Ok(a);
    }
    let opts = wgpu::RequestAdapterOptions { force_fallback_adapter: true, ..opts };
    pollster::block_on(instance.request_adapter(&opts)).map_err(|e| format!("no GPU adapter available: {e}"))
}

impl Gpu {
    /// Open the best available adapter (high-performance first, then a
    /// software fallback). `DEFORMER_GPU_ADAPTER=<substring>` selects by name;
    /// `WGPU_BACKEND=vulkan|dx12|metal` restricts backends.
    pub fn new() -> Result<Gpu, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pick_adapter(&instance)?;
        let info = adapter.get_info();
        let summary = AdapterSummary {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: format!("{} {}", info.driver, info.driver_info).trim().to_string(),
        };
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("deformer"),
            required_features: wgpu::Features::empty(),
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| format!("request_device failed: {e}"))?;
        if limits.max_compute_workgroup_storage_size < 16384 || limits.max_compute_invocations_per_workgroup < 256 {
            return Err("adapter compute limits too small (need 16 KiB workgroup memory, 256 invocations)".into());
        }
        let mut pipelines = HashMap::new();
        for (name, body) in shaders::ALL {
            let src = format!("{}{}", shaders::PRELUDE, body);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            pipelines.insert(*name, p);
        }
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let uni = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: UNI_SLOT * UNI_SLOTS,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy = device.create_buffer(&wgpu::BufferDescriptor { label: Some("dummy"), size: 16, usage, mapped_at_creation: false });
        let max_binding = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        Ok(Gpu {
            dev: Some(Dev { device, queue, pipelines, uni, dummy, enc: Mutex::new(None), slot: AtomicU64::new(0) }),
            mem: Arc::new(MemStat::default()),
            adapter: Some(summary),
            max_binding,
        })
    }

    /// A context that executes nothing and only counts buffer bytes.
    pub fn dry() -> Gpu {
        Gpu { dev: None, mem: Arc::new(MemStat::default()), adapter: None, max_binding: u64::MAX }
    }

    pub fn is_dry(&self) -> bool {
        self.dev.is_none()
    }

    /// Peak bytes of simultaneously live buffers since the last reset.
    pub fn peak_bytes(&self) -> u64 {
        self.mem.peak.load(Relaxed)
    }
    pub fn live_bytes(&self) -> u64 {
        self.mem.live.load(Relaxed)
    }
    pub fn reset_peak(&self) {
        self.mem.peak.store(self.mem.live.load(Relaxed), Relaxed);
    }

    pub fn alloc(&self, len: usize) -> GBuf {
        let bytes = (4 * len.max(1)) as u64;
        assert!(bytes <= self.max_binding, "buffer of {bytes} bytes exceeds the adapter's binding limit {}", self.max_binding);
        let buf = self.dev.as_ref().map(|d| {
            d.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes.next_multiple_of(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let live = self.mem.live.fetch_add(4 * len as u64, Relaxed) + 4 * len as u64;
        self.mem.peak.fetch_max(live, Relaxed);
        GBuf { buf, len, mem: self.mem.clone() }
    }

    pub fn upload(&self, data: &[f32]) -> GBuf {
        let b = self.alloc(data.len());
        if let (Some(d), Some(buf)) = (&self.dev, &b.buf) {
            if !data.is_empty() {
                let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                d.queue.write_buffer(buf, 0, &bytes);
            }
        }
        b
    }

    /// Submit pending work.
    pub fn flush(&self) {
        if let Some(d) = &self.dev {
            if let Some(enc) = d.enc.lock().unwrap().take() {
                d.queue.submit([enc.finish()]);
            }
            d.slot.store(0, Relaxed);
        }
    }

    /// Read a buffer back (blocks until all submitted work is done).
    pub fn download(&self, b: &GBuf, off: usize, len: usize) -> Vec<f32> {
        let (Some(d), Some(buf)) = (&self.dev, &b.buf) else {
            return vec![0.0; len];
        };
        assert!(off + len <= b.len);
        let size = (4 * len) as u64;
        let staging = d.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        {
            let mut e = d.enc.lock().unwrap();
            let enc = e.get_or_insert_with(|| d.device.create_command_encoder(&Default::default()));
            enc.copy_buffer_to_buffer(buf, (4 * off) as u64, &staging, 0, size);
        }
        self.flush();
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        d.device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll failed");
        rx.recv().expect("map callback").expect("buffer map failed");
        let view = staging.get_mapped_range(..).expect("mapped range");
        let out: Vec<f32> = view.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        drop(view);
        staging.unmap();
        out
    }

    /// Record one dispatch of `kernel` with the given storage buffers
    /// (bindings 1..) and scalar params (binding 0).
    pub(crate) fn run(&self, kernel: &str, bufs: &[&GBuf], params: &[u32], groups: [u32; 3]) {
        let Some(d) = &self.dev else { return };
        assert!(params.len() <= NPARAM);
        if groups.contains(&0) {
            return;
        }
        if d.slot.load(Relaxed) >= UNI_SLOTS {
            self.flush();
        }
        let slot = d.slot.fetch_add(1, Relaxed);
        let mut words = [0u32; NPARAM];
        words[..params.len()].copy_from_slice(params);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        d.queue.write_buffer(&d.uni, slot * UNI_SLOT, &bytes);
        let pipe = d.pipelines.get(kernel).unwrap_or_else(|| panic!("unknown kernel {kernel}"));
        let layout = pipe.get_bind_group_layout(0);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &d.uni,
                offset: slot * UNI_SLOT,
                size: std::num::NonZeroU64::new((NPARAM * 4) as u64),
            }),
        }];
        for (i, b) in bufs.iter().enumerate() {
            let buf = b.buf.as_ref().unwrap_or(&d.dummy);
            entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: buf.as_entire_binding() });
        }
        let bg = d.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries });
        let mut e = d.enc.lock().unwrap();
        let enc = e.get_or_insert_with(|| d.device.create_command_encoder(&Default::default()));
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
        drop(pass);
        drop(e);
        if std::env::var_os("DEFORMER_GPU_SYNC").is_some() {
            eprintln!("gpu: {kernel} {groups:?} {:?}", &params[..params.len().min(12)]);
            self.flush();
            let _ = d.device.poll(wgpu::PollType::wait_indefinitely());
        }
    }

    /// Dispatch an element-wise kernel over `n` items (256 per workgroup, 2-D grid).
    pub(crate) fn run1d(&self, kernel: &str, bufs: &[&GBuf], params: &[u32], n: usize) {
        let g = n.div_ceil(256);
        let x = g.min(65535);
        let y = g.div_ceil(x.max(1));
        self.run(kernel, bufs, params, [x as u32, y as u32, 1]);
    }
}
