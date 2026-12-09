mod frame_ring;
mod input;
mod meta;
mod model;
mod npy_npz;
mod overlay;
mod player;
mod post;
mod processor;
mod wgc_source;
mod window;

use clap::{Parser, Subcommand};
use frame_ring::{now_seconds, FrameRing, MaskRect, FRAME_H, FRAME_W, HUD_MASKS};
use meta::{load_meta, model_label};
use model::Model;
use npy_npz::load_npy;
use player::{PlayOptions, Player};
use post::{decode_to_playfield, sigmoid, KeyExecutor};
use processor::GpuProcessor;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use wgc_source::WgcSource;
use window::{find_window, set_dpi_aware, window_geometry, Crop};
use windows::Win32::System::WinRT::{RoInitialize, RO_INIT_MULTITHREADED};
use windows::Win32::UI::Input::KeyboardAndMouse::{RegisterHotKey, MOD_NOREPEAT, VK_F8, VK_F9};
use windows::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, GetMessageW, SetTimer, TranslateMessage, MSG, WM_HOTKEY, WM_TIMER,
};

const DEFAULT_MODEL: &str = "data/models/current/joint_best.onnx";
const OVERLAY_PAGE: &str = "play/overlay/index.html";

#[derive(Parser)]
#[command(name = "osu-auto-runner", about = "Rust native player for osu!lazer (100 Hz WGC + D3D11 compute + ONNX Runtime)")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Play osu!lazer live at 100 Hz
    Play {
        /// Optional path to ONNX model (defaults to data/models/current/joint_best.onnx)
        model: Option<PathBuf>,
        #[arg(long, default_value = "osu!")]
        window: String,
        #[arg(long)]
        no_inject: bool,
        #[arg(long)]
        cpu: bool,
        #[arg(long)]
        start_now: bool,
        #[arg(long, default_value_t = 0)]
        duration: u64,
        #[arg(long, default_value = "keyboard")]
        buttons: String,
        #[arg(long, default_value = "zx")]
        keys: String,
        #[arg(long, default_value = "data/play_logs")]
        log_dir: PathBuf,
        #[arg(long, default_value_t = 8.0)]
        latency_extra: f64,
        #[arg(long = "mask")]
        masks: Vec<String>,
        #[arg(long)]
        mask_hud: bool,
        #[arg(long)]
        overlay: Option<Option<u16>>,
        #[arg(long)]
        overlay_dir: Option<PathBuf>,
    },
    /// Verify ONNX output, aim decode, and KeyExecutor against a recorded Python fixture
    Verify {
        model: PathBuf,
        fixture_dir: PathBuf,
        #[arg(default_value = "cuda")]
        device: String,
    },
    /// Verify D3D11 compute shader grayscale + area downsample against OpenCV expected.npy
    ShaderTest { dir: PathBuf },
    /// Test WGC + D3D11 shader capture on a live window and optionally save PGM
    Capture {
        prefix: String,
        seconds: u64,
        out_pgm: Option<PathBuf>,
    },
}

fn find_up(relative: &str) -> Option<PathBuf> {
    let mut starts = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        starts.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            starts.push(p.to_path_buf());
        }
    }
    for start in starts {
        for anc in start.ancestors() {
            let cand = anc.join(relative);
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    None
}

fn parse_mask(s: &str) -> Result<MaskRect, String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 4 {
        return Err(format!("--mask wants x,y,w,h in 160x120 pixels, got '{s}'"));
    }
    let vals: Result<Vec<i32>, _> = parts.iter().map(|p| p.trim().parse::<i32>()).collect();
    let v = vals.map_err(|_| format!("invalid integer in --mask '{s}'"))?;
    Ok(MaskRect {
        x: v[0],
        y: v[1],
        w: v[2],
        h: v[3],
    })
}

fn cmd_verify(model_path: &Path, dir: &Path, cuda: bool) -> Result<(), String> {
    let frames = load_npy(&dir.join("frames.npy"))?;
    let aux = load_npy(&dir.join("aux.npy"))?;
    let out_ref = load_npy(&dir.join("out.npy"))?;
    let post_ref = load_npy(&dir.join("post.npy"))?;

    if frames.shape.len() != 4 {
        return Err(format!("expected 4D frames.npy, got {:?}", frames.shape));
    }
    let ticks = frames.shape[0];
    let stack = frames.shape[1];
    let h = frames.shape[2];
    let w = frames.shape[3];
    let frame_bytes = frames.as_u8()?;
    let aux_vals = aux.as_f32_vec()?;
    let out_vals = out_ref.as_f64_vec()?;
    let post_vals = post_ref.as_f64_vec()?;

    let meta = load_meta(&model_path.with_extension("json"))?;
    if meta.stack != stack || meta.frame_h() != h || meta.frame_w() != w {
        return Err(format!(
            "fixture shape ({stack}, {h}, {w}) != model meta ({}, {}, {})",
            meta.stack,
            meta.frame_h(),
            meta.frame_w()
        ));
    }

    let mut model = Model::new(model_path, &meta, cuda, true)?;
    let frame_elems = stack * h * w;
    let mut keys = KeyExecutor::new(2, 0.5, 1.0, 0.25);

    let mut worst_out = 0.0f64;
    let mut worst_aim = 0.0f64;
    let mut total_ms = 0.0f64;
    let mut key_mismatch = 0i64;

    for t in 0..ticks {
        let src = &frame_bytes[t * frame_elems..(t + 1) * frame_elems];
        for (dst, &px) in model.frames_mut().iter_mut().zip(src.iter()) {
            *dst = (px as f32) / 255.0;
        }
        let (o, ms) = model.run(aux_vals[t])?;
        total_ms += ms;

        let r = &out_vals[t * 4..(t + 1) * 4];
        worst_out = worst_out
            .max((o.x - r[0]).abs())
            .max((o.y - r[1]).abs())
            .max((sigmoid(o.press_logit) - r[2]).abs())
            .max((sigmoid(o.down_logit) - r[3]).abs());

        let (px, py) = decode_to_playfield(r[0], r[1]);
        let k = keys.apply(r[2], r[3]);
        let want = &post_vals[t * 4..(t + 1) * 4];
        worst_aim = worst_aim.max((px - want[0]).abs()).max((py - want[1]).abs());
        let k1_f = if k.k1 { 1.0 } else { 0.0 };
        let k2_f = if k.k2 { 1.0 } else { 0.0 };
        if k1_f != want[2] || k2_f != want[3] {
            key_mismatch += 1;
        }
    }

    println!(
        "{}, {ticks} ticks, {:.3} ms/tick",
        if cuda { "cuda" } else { "cpu" },
        total_ms / (ticks as f64)
    );
    println!("model output max abs diff vs torch (x, y, p_press, p_down): {worst_out:.2e}");
    println!("aim max abs diff vs python (playfield units): {worst_aim:.2e}");
    println!("key state mismatches vs python: {key_mismatch} of {ticks}");
    if key_mismatch == 0 && worst_aim < 1e-6 && worst_out < 1e-2 {
        Ok(())
    } else {
        Err("parity threshold failed".to_string())
    }
}

fn cmd_shader_test(dir: &Path) -> Result<(), String> {
    let frame = load_npy(&dir.join("frame.npy"))?;
    let expected = load_npy(&dir.join("expected.npy"))?;
    let crop_npy = load_npy(&dir.join("crop.npy"))?;
    if frame.shape.len() != 3 || frame.shape[2] != 4 {
        return Err(format!("expected HxWx4 frame.npy, got {:?}", frame.shape));
    }
    let height = frame.shape[0] as u32;
    let width = frame.shape[1] as u32;
    let c = crop_npy.as_i32_vec()?;
    if c.len() != 4 {
        return Err("crop.npy must have 4 ints".to_string());
    }
    let crop = Crop {
        x: c[0],
        y: c[1],
        w: c[2],
        h: c[3],
    };

    let out = GpuProcessor::run_synthetic_bgra_test(width, height, frame.as_u8()?, crop)?;
    let want = expected.as_u8()?;
    if out.len() != want.len() {
        return Err(format!("expected {} bytes, got {}", out.len(), want.len()));
    }
    let mut worst = 0i32;
    let mut sum = 0.0f64;
    let mut off_by_more_than_one = 0i32;
    for (&o, &w) in out.iter().zip(want.iter()) {
        let d = (o as i32 - w as i32).abs();
        worst = worst.max(d);
        sum += d as f64;
        if d > 1 {
            off_by_more_than_one += 1;
        }
    }
    println!(
        "crop {},{} {}x{} of {}x{}: mean abs diff {:.4}, max {}, pixels off by more than 1: {}",
        crop.x,
        crop.y,
        crop.w,
        crop.h,
        width,
        height,
        sum / (out.len() as f64),
        worst,
        off_by_more_than_one
    );
    if worst <= 1 && off_by_more_than_one == 0 {
        Ok(())
    } else {
        Err("shader parity threshold failed".to_string())
    }
}

fn cmd_capture(prefix: &str, seconds: u64, out_pgm: Option<&Path>) -> Result<(), String> {
    let hwnd = find_window(prefix).ok_or_else(|| format!("no window starting with '{prefix}'"))?;
    let g = window_geometry(hwnd);
    println!(
        "client {}x{}, box {},{} {}x{}",
        g.client_w, g.client_h, g.bx.x, g.bx.y, g.bx.w, g.bx.h
    );
    let ring = Arc::new(FrameRing::new(vec![]));
    let source = WgcSource::new(hwnd, Arc::clone(&ring))?;
    let mut last = 0u64;
    for _ in 0..seconds {
        thread::sleep(Duration::from_secs(1));
        let n = ring.count();
        let latest = ring.latest();
        let age = latest
            .as_ref()
            .map(|f| (now_seconds() - f.t) * 1000.0)
            .unwrap_or(-1.0);
        println!(
            "frames {n} (+{}), capture {:.0} fps, newest age {age:.1} ms",
            n - last,
            source.fps()
        );
        last = n;
    }
    if let (Some(f), Some(pgm_path)) = (ring.latest(), out_pgm) {
        let mut file = File::create(pgm_path).map_err(|e| e.to_string())?;
        write!(file, "P5\n{FRAME_W} {FRAME_H}\n255\n").map_err(|e| e.to_string())?;
        file.write_all(&*f.pixels).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_play(
    model_arg: Option<PathBuf>,
    window_prefix: String,
    no_inject: bool,
    cpu: bool,
    start_now: bool,
    duration: u64,
    buttons: String,
    keys_str: String,
    log_dir: PathBuf,
    latency_extra_ms: f64,
    mask_strs: Vec<String>,
    mask_hud: bool,
    overlay_opt: Option<Option<u16>>,
    overlay_dir_opt: Option<PathBuf>,
) -> Result<(), String> {
    if buttons != "keyboard" && buttons != "mouse" {
        return Err("--buttons must be 'keyboard' or 'mouse'".to_string());
    }
    let key_chars: Vec<char> = keys_str.chars().collect();
    if key_chars.len() != 2 || !key_chars.iter().all(|c| c.is_ascii_alphanumeric()) {
        return Err("--keys wants two letters or digits, like zx".to_string());
    }
    let (model_path, is_default) = match model_arg {
        Some(p) => (p, false),
        None => (
            find_up(DEFAULT_MODEL)
                .ok_or_else(|| format!("no model given and {DEFAULT_MODEL} not found"))?,
            true,
        ),
    };
    println!("model: {}", model_label(&model_path, is_default));

    let mut masks = Vec::new();
    for s in mask_strs {
        masks.push(parse_mask(&s)?);
    }
    if mask_hud {
        masks.extend_from_slice(&HUD_MASKS);
    }

    let overlay_port = match overlay_opt {
        None => None,
        Some(None) => Some(7270u16),
        Some(Some(p)) => {
            if p == 0 {
                return Err("--overlay port must be 1 to 65535".to_string());
            }
            Some(p)
        }
    };
    let overlay_dir = if overlay_port.is_some() {
        Some(match overlay_dir_opt {
            Some(d) => d,
            None => find_up(OVERLAY_PAGE)
                .and_then(|p| p.parent().map(|pp| pp.to_path_buf()))
                .ok_or_else(|| format!("{OVERLAY_PAGE} not found, pass --overlay-dir"))?,
        })
    } else {
        None
    };

    let hwnd = find_window(&window_prefix)
        .ok_or_else(|| format!("no window starting with '{window_prefix}'"))?;

    let opts = PlayOptions {
        model: model_path,
        window_prefix,
        inject: !no_inject,
        cuda: !cpu,
        buttons,
        keys: [key_chars[0], key_chars[1]],
        latency_extra_ms,
        log_dir: fs::canonicalize(&log_dir).unwrap_or(log_dir),
        masks,
        overlay_port,
        overlay_dir,
    };

    let player = Player::new(hwnd, opts)?;
    if let Some(port) = overlay_port {
        println!("overlay: http://127.0.0.1:{port}/ (add it as an OBS browser source)");
    }

    const K_TOGGLE: i32 = 1;
    const K_STOP: i32 = 2;
    unsafe {
        let _ = RegisterHotKey(None, K_TOGGLE, MOD_NOREPEAT, VK_F8.0 as u32);
        let _ = RegisterHotKey(None, K_STOP, MOD_NOREPEAT, VK_F9.0 as u32);
        let _ = SetTimer(None, 1, 1000, None);
    }
    println!("F8 starts and stops the agent, F9 quits. Input is only sent while the game window is focused.");
    if start_now {
        player.start();
    }

    let mut elapsed = 0u64;
    let mut msg = MSG::default();
    let _started = Instant::now();
    unsafe {
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            if msg.message == WM_HOTKEY {
                if msg.wParam.0 as i32 == K_TOGGLE {
                    player.toggle();
                    println!("agent {}", if player.active() { "on" } else { "off" });
                } else if msg.wParam.0 as i32 == K_STOP {
                    break;
                }
            } else if msg.message == WM_TIMER {
                if let Some(err) = player.last_error() {
                    eprintln!("agent halted due to error: {err}");
                }
                if player.active() {
                    let s = player.stats();
                    println!(
                        "capture {:.0} fps | frame age {:.1} ms | loop {:.2} ms | ticks {} | presses {} | stall max tick {:.0} frame {:.0} infer {:.0} ms",
                        s.capture_fps, s.frame_age_ms, s.loop_ms, s.ticks, s.presses, s.tick_gap_max_ms, s.frame_age_max_ms, s.infer_max_ms
                    );
                    if !s.focused && !no_inject {
                        println!("game window not focused, input paused");
                    }
                    if duration > 0 {
                        elapsed += 1;
                        if elapsed >= duration {
                            break;
                        }
                    }
                }
            } else {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }
    player.stop();
    Ok(())
}

fn main() {
    set_dpi_aware();
    unsafe {
        let _ = RoInitialize(RO_INIT_MULTITHREADED);
    }
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Play {
            model,
            window,
            no_inject,
            cpu,
            start_now,
            duration,
            buttons,
            keys,
            log_dir,
            latency_extra,
            masks,
            mask_hud,
            overlay,
            overlay_dir,
        } => cmd_play(
            model,
            window,
            no_inject,
            cpu,
            start_now,
            duration,
            buttons,
            keys,
            log_dir,
            latency_extra,
            masks,
            mask_hud,
            overlay,
            overlay_dir,
        ),
        Commands::Verify {
            model,
            fixture_dir,
            device,
        } => cmd_verify(&model, &fixture_dir, device == "cuda"),
        Commands::ShaderTest { dir } => cmd_shader_test(&dir),
        Commands::Capture {
            prefix,
            seconds,
            out_pgm,
        } => cmd_capture(&prefix, seconds, out_pgm.as_deref()),
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
