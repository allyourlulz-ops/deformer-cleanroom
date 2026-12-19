//! `separate <in.wav> -o <dir> --weights <file.safetensors> --variant s|m|paper`

use std::path::PathBuf;
use std::process::exit;

use deformer::wav::{read_wav_file, write_wav_file, Audio};
use deformer::{fold4, separate, Config, DeFormer, Variant, STEMS};

const USAGE: &str = "usage: separate <in.wav> -o <dir> [--weights <file.safetensors>] [--variant s|m|paper]
                [--random-init <seed>] [--four-stem] [--threads N] [--save-random <file>]
                [--device cpu|gpu]

  --weights       weights in the deformer-cleanroom/v1 safetensors format (see WEIGHTS-FORMAT.md)
  --random-init   run with randomly initialised weights (no trained weights exist yet)
  --four-stem     also fold the 12 stems into drums/bass/vocals/other
  --save-random   write the random-init weights to a file and exit
  --device        cpu (default) or gpu (needs a build with `--features gpu`;
                  DEFORMER_GPU_ADAPTER=<name substring> picks an adapter,
                  WGPU_BACKEND=vulkan|dx12|metal restricts the backend)";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut input: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut weights: Option<PathBuf> = None;
    let mut variant: Option<Variant> = None;
    let mut seed: Option<u64> = None;
    let mut four = false;
    let mut threads: Option<usize> = None;
    let mut save_random: Option<PathBuf> = None;
    let mut device = String::from("cpu");
    let mut i = 0;
    let need = |i: usize| -> String {
        args.get(i + 1).cloned().unwrap_or_else(|| {
            eprintln!("missing value for {}\n{USAGE}", args[i]);
            exit(2)
        })
    };
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => {
                out_dir = Some(need(i).into());
                i += 1;
            }
            "--weights" => {
                weights = Some(need(i).into());
                i += 1;
            }
            "--variant" => {
                variant = Some(Variant::parse(&need(i)).unwrap_or_else(|| {
                    eprintln!("unknown variant\n{USAGE}");
                    exit(2)
                }));
                i += 1;
            }
            "--random-init" => {
                seed = Some(need(i).parse().unwrap_or_else(|_| exit(2)));
                i += 1;
            }
            "--threads" => {
                threads = Some(need(i).parse().unwrap_or_else(|_| exit(2)));
                i += 1;
            }
            "--save-random" => {
                save_random = Some(need(i).into());
                i += 1;
            }
            "--device" => {
                device = need(i).to_ascii_lowercase();
                if device != "cpu" && device != "gpu" {
                    eprintln!("--device must be cpu or gpu\n{USAGE}");
                    exit(2)
                }
                i += 1;
            }
            "--four-stem" => four = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            s if input.is_none() && !s.starts_with('-') => input = Some(s.into()),
            s => {
                eprintln!("unexpected argument {s}\n{USAGE}");
                exit(2)
            }
        }
        i += 1;
    }
    if let Some(n) = threads {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global().expect("thread pool");
    }
    if let Some(path) = save_random {
        let v = variant.unwrap_or(Variant::S);
        let m = DeFormer::random(Config::new(v), seed.unwrap_or(0));
        m.save(&path).unwrap_or_else(|e| {
            eprintln!("write failed: {e}");
            exit(1)
        });
        eprintln!("wrote {} ({} params, variant {})", path.display(), m.param_count(), v.name());
        return;
    }
    let (Some(input), Some(out_dir)) = (input, out_dir) else {
        eprintln!("{USAGE}");
        exit(2)
    };
    let model = match (weights, seed) {
        (Some(w), _) => DeFormer::load(&w, variant).unwrap_or_else(|e| {
            eprintln!("cannot load weights: {e}");
            exit(1)
        }),
        (None, Some(s)) => {
            eprintln!("warning: random weights (seed {s}); output is not a real separation");
            DeFormer::random(Config::new(variant.unwrap_or(Variant::S)), s)
        }
        (None, None) => {
            eprintln!("give --weights <file> or --random-init <seed>\n{USAGE}");
            exit(2)
        }
    };
    let audio = read_wav_file(&input).unwrap_or_else(|e| {
        eprintln!("cannot read {}: {e}", input.display());
        exit(1)
    });
    let t0 = std::time::Instant::now();
    let stems = run(model, &device, &audio).unwrap_or_else(|e| {
        eprintln!("separation failed: {e}");
        exit(1)
    });
    eprintln!("separated in {:.1} s", t0.elapsed().as_secs_f64());
    std::fs::create_dir_all(&out_dir).expect("create output dir");
    let write = |name: &str, ch: &Vec<Vec<f32>>| {
        let p = out_dir.join(format!("{name}.wav"));
        write_wav_file(&p, &Audio { sample_rate: audio.sample_rate, channels: ch.clone() }).expect("write wav");
    };
    for (name, s) in STEMS.iter().zip(&stems) {
        write(name, s);
    }
    if four {
        for (name, s) in deformer::separator::FOLD4_NAMES.iter().zip(fold4(&stems)) {
            write(&format!("4stem_{name}"), &s);
        }
    }
}

fn run(model: DeFormer, device: &str, audio: &Audio) -> Result<Vec<Vec<Vec<f32>>>, String> {
    if device == "gpu" {
        return run_gpu(model, audio);
    }
    separate(&model, &audio.channels, audio.sample_rate).map_err(|e| e.to_string())
}

#[cfg(feature = "gpu")]
fn run_gpu(model: DeFormer, audio: &Audio) -> Result<Vec<Vec<Vec<f32>>>, String> {
    let g = deformer::gpu::GpuDeFormer::on_default_adapter(model)?;
    if let Some(a) = &g.gpu.adapter {
        eprintln!("gpu: {a}");
    }
    separate(&g, &audio.channels, audio.sample_rate).map_err(|e| e.to_string())
}

#[cfg(not(feature = "gpu"))]
fn run_gpu(_: DeFormer, _: &Audio) -> Result<Vec<Vec<Vec<f32>>>, String> {
    Err("this binary was built without GPU support; rebuild with `cargo build --release --features gpu`".into())
}
