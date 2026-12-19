//! cargo run --release --example bench -- <variant> <window_samples> [cpu|gpu|both]
//! (`gpu` / `both` need `--features gpu`). `mem` prints the GPU memory estimate
//! for S/M/paper at the full window without running anything.
use deformer::{Config, DeFormer, Variant};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(|s| s.as_str()) == Some("mem") {
        mem();
        return;
    }
    let v = Variant::parse(a.get(1).map(|s| s.as_str()).unwrap_or("s")).unwrap();
    let w: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(176_400);
    let mode = a.get(3).map(|s| s.as_str()).unwrap_or("cpu");
    let m = DeFormer::random(Config::new(v).with_window(w), 1);
    let mut st = 12345u64;
    let x: Vec<Vec<f32>> = (0..2)
        .map(|_| {
            (0..w)
                .map(|_| {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((st >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2
                })
                .collect()
        })
        .collect();
    let rms = |y: &Vec<Vec<Vec<f32>>>| (y.iter().flatten().flatten().map(|v| (*v as f64).powi(2)).sum::<f64>() / (12 * 2 * w) as f64).sqrt();
    let mut cpu_out = None;
    if mode == "cpu" || mode == "both" {
        let t0 = std::time::Instant::now();
        let mut tr = Vec::new();
        let y = m.forward_chunk_traced(&x, &mut tr);
        let dt = t0.elapsed().as_secs_f64();
        for (n, s) in &tr {
            println!("{n}: {s:?}");
        }
        println!(
            "cpu: variant {} params {} window {} forward {:.2} s, out rms {:.4e}, threads {}",
            v.name(),
            m.param_count(),
            w,
            dt,
            rms(&y),
            rayon::current_num_threads()
        );
        cpu_out = Some(y);
    }
    if mode == "gpu" || mode == "both" {
        gpu(m, &x, w, cpu_out, rms);
    }
}

#[cfg(feature = "gpu")]
fn gpu(m: DeFormer, x: &[Vec<f32>], w: usize, cpu_out: Option<Vec<Vec<Vec<f32>>>>, rms: impl Fn(&Vec<Vec<Vec<f32>>>) -> f64) {
    use deformer::gpu::{Gpu, GpuDeFormer};
    let name = m.cfg.variant.name();
    let t0 = std::time::Instant::now();
    let g = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("gpu: unavailable: {e}");
            return;
        }
    };
    let adapter = g.adapter.clone().unwrap();
    let g = GpuDeFormer::new(m, g);
    let setup = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let y = g.forward_chunk(x);
    let first = t1.elapsed().as_secs_f64();
    let t2 = std::time::Instant::now();
    let y2 = g.forward_chunk(x);
    let second = t2.elapsed().as_secs_f64();
    assert_eq!(y, y2, "GPU forward not deterministic");
    println!(
        "gpu: {adapter}\ngpu: variant {name} window {w} setup+upload {setup:.2} s, forward {first:.2} s (1st) {second:.2} s (2nd), out rms {:.4e}, tracked peak {:.0} MiB",
        rms(&y),
        g.gpu.peak_bytes() as f64 / (1 << 20) as f64
    );
    if let Some(c) = cpu_out {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (a, b) in y.iter().flatten().flatten().zip(c.iter().flatten().flatten()) {
            num += (*a as f64 - *b as f64).powi(2);
            den += (*b as f64).powi(2);
        }
        println!("gpu vs cpu: relative L2 error {:.3e}", (num / den).sqrt());
    }
}

#[cfg(not(feature = "gpu"))]
fn gpu(_: DeFormer, _: &[Vec<f32>], _: usize, _: Option<Vec<Vec<Vec<f32>>>>, _: impl Fn(&Vec<Vec<Vec<f32>>>) -> f64) {
    println!("gpu: built without `--features gpu`");
}

#[cfg(feature = "gpu")]
fn mem() {
    for v in [Variant::S, Variant::M, Variant::Paper] {
        let (res, peak) = deformer::gpu::memory_estimate(&Config::new(v));
        let mib = |b: u64| b as f64 / (1 << 20) as f64;
        println!("{}: resident weights {:.0} MiB, peak live buffers {:.0} MiB (window 176400)", v.name(), mib(res), mib(peak));
    }
}

#[cfg(not(feature = "gpu"))]
fn mem() {
    println!("memory estimate needs `--features gpu`");
}
