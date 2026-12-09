use crate::frame_ring::{now_seconds, FrameRing, MaskRect, FRAME_PIXELS};
use crate::input::Injector;
use crate::meta::load_meta;
use crate::model::Model;
use crate::npy_npz::{matrix_f64_npy, strings_npy, write_npz};
use crate::overlay::{OverlayServer, OverlaySnapshot};
use crate::post::{decode_to_playfield, sigmoid, KeyExecutor};
use crate::wgc_source::WgcSource;
use crate::window::{is_foreground, playfield_to_box, playfield_to_screen, window_title};
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND};
use windows::Win32::System::Threading::{
    CreateWaitableTimerExW, GetCurrentProcess, GetCurrentThread, SetPriorityClass, SetThreadPriority,
    SetWaitableTimer, WaitForSingleObject, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
    HIGH_PRIORITY_CLASS, INFINITE, THREAD_PRIORITY_HIGHEST, TIMER_ALL_ACCESS,
};

const PERIOD_S: f64 = 0.01;
const TRACE_COLUMNS: usize = 9;

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct PlayOptions {
    pub model: PathBuf,
    pub window_prefix: String,
    pub inject: bool,
    pub cuda: bool,
    pub buttons: String,
    pub keys: [char; 2],
    pub latency_extra_ms: f64,
    pub log_dir: PathBuf,
    pub masks: Vec<MaskRect>,
    pub overlay_port: Option<u16>,
    pub overlay_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Default)]
pub struct PlayStats {
    pub capture_fps: f64,
    pub loop_ms: f64,
    pub frame_age_ms: f64,
    pub latency_ms: f64,
    pub tick_gap_max_ms: f64,
    pub frame_age_max_ms: f64,
    pub infer_max_ms: f64,
    pub presses: i64,
    pub ticks: i64,
    pub focused: bool,
    pub target: (i32, i32),
    pub p_press: f64,
    pub p_down: f64,
}

struct Waiter {
    timer: HANDLE,
}

impl Waiter {
    fn new() -> Self {
        let timer = unsafe {
            CreateWaitableTimerExW(
                None,
                None,
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS.0,
            )
            .unwrap_or(HANDLE::default())
        };
        Self { timer }
    }

    fn until(&self, deadline: f64) {
        let remaining = deadline - now_seconds();
        if remaining > 0.002 {
            if !self.timer.is_invalid() {
                let due: i64 = -(((remaining - 0.0015) * 1e7) as i64);
                unsafe {
                    if SetWaitableTimer(self.timer, &due, 0, None, None, false).is_ok() {
                        WaitForSingleObject(self.timer, INFINITE);
                    }
                }
            } else {
                thread::sleep(Duration::from_secs_f64((remaining - 0.002).max(0.0)));
            }
        }
        while now_seconds() < deadline {}
    }
}

impl Drop for Waiter {
    fn drop(&mut self) {
        if !self.timer.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.timer);
            }
        }
    }
}

fn epoch_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn stamp() -> String {
    // Compact unique session stamp: epoch seconds + millis avoids external chrono dep.
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!("{}", dur.as_secs())
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

struct RuntimeState {
    keys: KeyExecutor,
    held_key: Option<usize>,
    trace: Vec<f64>,
    trace_path: PathBuf,
    k1_presses: i64,
    k2_presses: i64,
    prev_k1: bool,
    prev_k2: bool,
    last_error: Option<String>,
}

pub struct Player {
    hwnd_raw: isize,
    options: PlayOptions,
    active: Arc<AtomicBool>,
    closing: Arc<AtomicBool>,
    stats: Arc<Mutex<PlayStats>>,
    runtime: Arc<Mutex<RuntimeState>>,
    overlay: Option<Arc<OverlayServer>>,
    logfile: Arc<Mutex<File>>,
    injector: Injector,
    scans: [u16; 2],
    use_mouse: bool,
    handle: Option<JoinHandle<()>>,
}

impl Player {
    pub fn new(hwnd: HWND, options: PlayOptions) -> Result<Self, String> {
        let dot_json = options.model.with_extension("json");
        let meta = load_meta(&dot_json)?;
        let steps = meta.steps();
        let scans = [Injector::scan_code(options.keys[0]), Injector::scan_code(options.keys[1])];
        let use_mouse = options.buttons == "mouse";

        let overlay = if let Some(port) = options.overlay_port {
            let dir = options
                .overlay_dir
                .clone()
                .ok_or("overlay_dir missing")?;
            Some(Arc::new(OverlayServer::start(port, dir)?))
        } else {
            None
        };

        fs::create_dir_all(&options.log_dir)
            .map_err(|e| format!("cannot create log_dir {}: {e}", options.log_dir.display()))?;
        let sess_stamp = stamp();
        let log_path = options.log_dir.join(format!("play-{sess_stamp}-rs.jsonl"));
        let logfile = Arc::new(Mutex::new(
            File::options()
                .create(true)
                .append(true)
                .open(&log_path)
                .map_err(|e| format!("open log {}: {e}", log_path.display()))?,
        ));

        unsafe {
            let _ = SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
        }

        let model = Model::new(&options.model, &meta, options.cuda, true)?;
        let ring = Arc::new(FrameRing::new(options.masks.clone()));
        let source = WgcSource::new(hwnd, Arc::clone(&ring))?;

        let g = source.geometry();
        let title = window_title(hwnd);
        write_event(
            &logfile,
            "init",
            &format!(
                "\"model\": \"{}\", \"window\": \"{}\", \"client\": [{}, {}, {}, {}], \"latency_extra\": {}, \"latency_max\": {}, \"runner\": \"rust\"",
                json_escape(&options.model.to_string_lossy()),
                json_escape(&title),
                g.client_x,
                g.client_y,
                g.client_w,
                g.client_h,
                options.latency_extra_ms,
                meta.latency_max_ms
            ),
        );

        let active = Arc::new(AtomicBool::new(false));
        let closing = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(Mutex::new(PlayStats::default()));
        let runtime = Arc::new(Mutex::new(RuntimeState {
            keys: KeyExecutor::new(2, 0.5, 1.0, 0.25),
            held_key: None,
            trace: Vec::new(),
            trace_path: options.log_dir.join(format!("play-{sess_stamp}-rs-trace.npz")),
            k1_presses: 0,
            k2_presses: 0,
            prev_k1: false,
            prev_k2: false,
            last_error: None,
        }));

        let hwnd_raw = hwnd.0 as isize;
        let opts_cl = options.clone();
        let act_cl = Arc::clone(&active);
        let cls_cl = Arc::clone(&closing);
        let st_cl = Arc::clone(&stats);
        let rt_cl = Arc::clone(&runtime);
        let ov_cl = overlay.clone();
        let log_cl = Arc::clone(&logfile);
        let latency_max = meta.latency_max_ms;

        let handle = thread::spawn(move || {
            run_loop(
                hwnd_raw,
                opts_cl,
                meta.stack,
                steps,
                latency_max,
                model,
                ring,
                source,
                scans,
                use_mouse,
                act_cl,
                cls_cl,
                st_cl,
                rt_cl,
                ov_cl,
                log_cl,
            );
        });

        Ok(Self {
            hwnd_raw,
            options,
            active,
            closing,
            stats,
            runtime,
            overlay,
            logfile,
            injector: Injector::new(),
            scans,
            use_mouse,
            handle: Some(handle),
        })
    }

    pub fn active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    pub fn last_error(&self) -> Option<String> {
        self.runtime.lock().expect("runtime mutex").last_error.clone()
    }

    pub fn stats(&self) -> PlayStats {
        self.stats.lock().expect("stats mutex").clone()
    }

    pub fn start(&self) {
        let mut rt = self.runtime.lock().expect("runtime mutex");
        rt.keys = KeyExecutor::new(2, 0.5, 1.0, 0.25);
        rt.held_key = None;
        rt.k1_presses = 0;
        rt.k2_presses = 0;
        rt.prev_k1 = false;
        rt.prev_k2 = false;
        rt.last_error = None;
        rt.trace.clear();
        rt.trace_path = self.options.log_dir.join(format!("play-{}-rs-trace.npz", stamp()));
        {
            let mut s = self.stats.lock().expect("stats mutex");
            *s = PlayStats::default();
        }
        self.active.store(true, Ordering::Relaxed);
        if let Some(ref ov) = self.overlay {
            ov.set_active(true);
        }
        let hwnd = HWND(self.hwnd_raw as *mut core::ffi::c_void);
        let title = window_title(hwnd);
        write_event(&self.logfile, "start", &format!("\"window\": \"{}\"", json_escape(&title)));
    }

    pub fn stop(&self) {
        if !self.active.swap(false, Ordering::Relaxed) {
            return;
        }
        let mut rt = self.runtime.lock().expect("runtime mutex");
        if let Some(idx) = rt.held_key.take() {
            release_input(&self.injector, self.use_mouse, self.scans[idx], idx);
        } else {
            for idx in [0usize, 1usize] {
                release_input(&self.injector, self.use_mouse, self.scans[idx], idx);
            }
        }
        if let Some(ref ov) = self.overlay {
            ov.set_active(false);
        }
        let (presses, ticks) = {
            let s = self.stats.lock().expect("stats mutex");
            (s.presses, s.ticks)
        };
        let trace_str = if rt.trace.is_empty() {
            String::new()
        } else {
            json_escape(&rt.trace_path.to_string_lossy())
        };
        write_event(
            &self.logfile,
            "stop",
            &format!("\"presses\": {presses}, \"ticks\": {ticks}, \"trace\": \"{trace_str}\""),
        );
        if !rt.trace.is_empty() {
            let rows = rt.trace.len() / TRACE_COLUMNS;
            let entries = [
                ("trace.npy", matrix_f64_npy(&rt.trace, rows, TRACE_COLUMNS)),
                (
                    "columns.npy",
                    strings_npy(
                        &["t", "x", "y", "p_press", "p_down", "k1", "k2", "frame_age_ms", "infer_ms"],
                        12,
                    ),
                ),
            ];
            if let Err(e) = write_npz(&rt.trace_path, &entries) {
                eprintln!("[play] write_npz failed: {e}");
            }
            rt.trace.clear();
        }
    }

    pub fn toggle(&self) {
        if self.active() {
            self.stop();
        } else {
            self.start();
        }
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.stop();
        self.closing.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn release_input(inj: &Injector, use_mouse: bool, scan: u16, index: usize) {
    if use_mouse {
        inj.button(index, false);
    } else {
        inj.key(scan, false);
    }
}

fn press_input(inj: &Injector, use_mouse: bool, scan: u16, index: usize) {
    if use_mouse {
        inj.button(index, true);
    } else {
        inj.key(scan, true);
    }
}

fn write_event(logfile: &Mutex<File>, kind: &str, fields: &str) {
    if let Ok(mut f) = logfile.lock() {
        let sep = if fields.is_empty() { "" } else { ", " };
        let _ = writeln!(f, "{{\"t\": {:.6}, \"event\": \"{kind}\"{sep}{fields}}}", epoch_seconds());
        let _ = f.flush();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_loop(
    hwnd_raw: isize,
    options: PlayOptions,
    stack_len: usize,
    steps: Vec<usize>,
    latency_max_ms: f64,
    mut model: Model,
    ring: Arc<FrameRing>,
    source: WgcSource,
    scans: [u16; 2],
    use_mouse: bool,
    active: Arc<AtomicBool>,
    closing: Arc<AtomicBool>,
    stats: Arc<Mutex<PlayStats>>,
    runtime: Arc<Mutex<RuntimeState>>,
    overlay: Option<Arc<OverlayServer>>,
    logfile: Arc<Mutex<File>>,
) {
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
    let waiter = Waiter::new();
    let injector = Injector::new();
    let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
    let mut loop_ms_hist = std::collections::VecDeque::with_capacity(100);
    let mut next_tick = now_seconds();
    let mut last_tick = next_tick;
    let mut window_start = next_tick;
    let mut gap_max = 0.0f64;
    let mut age_max = 0.0f64;
    let mut infer_max = 0.0f64;
    let mut last_sx = 0.0f64;
    let mut last_sy = 0.0f64;
    let mut last_press = 0.0f64;
    let mut last_down = 0.0f64;
    let mut last_infer_ms = 1.0f64;
    let mut was_active = false;

    while !closing.load(Ordering::Relaxed) {
        if !active.load(Ordering::Relaxed) {
            was_active = false;
            thread::sleep(Duration::from_millis(20));
            next_tick = now_seconds();
            continue;
        }
        if !was_active {
            was_active = true;
            let now = now_seconds();
            next_tick = now;
            last_tick = now;
            window_start = now;
            gap_max = 0.0;
            age_max = 0.0;
            infer_max = 0.0;
            loop_ms_hist.clear();
        }
        next_tick += PERIOD_S;
        let t_start = now_seconds();
        gap_max = gap_max.max((t_start - last_tick) * 1000.0);
        last_tick = t_start;

        if t_start - window_start >= 1.0 {
            let s = {
                let mut g = stats.lock().expect("stats mutex");
                g.tick_gap_max_ms = gap_max;
                g.frame_age_max_ms = age_max;
                g.infer_max_ms = infer_max;
                g.capture_fps = source.fps();
                g.clone()
            };
            write_event(
                &logfile,
                "stats",
                &format!(
                    "\"active\": true, \"capture_fps\": {:.3}, \"loop_ms\": {:.4}, \"frame_age_ms\": {:.3}, \"presses\": {}, \"ticks\": {}, \"target\": [{:.0}, {:.0}], \"p_press\": {:.5}, \"p_down\": {:.5}, \"tick_gap_max_ms\": {:.3}, \"frame_age_max_ms\": {:.3}, \"infer_max_ms\": {:.3}, \"latency_ms\": {:.3}",
                    s.capture_fps, s.loop_ms, s.frame_age_ms, s.presses, s.ticks, last_sx, last_sy, last_press, last_down, s.tick_gap_max_ms, s.frame_age_max_ms, s.infer_max_ms, s.latency_ms
                ),
            );
            gap_max = 0.0;
            age_max = 0.0;
            infer_max = 0.0;
            window_start = t_start;
        }

        // Sample AFTER stats logging so disk flush jitter never yields negative frame age.
        let t_sample = now_seconds();
        if let Some(age_s) = ring.stack_into(t_sample, &steps, PERIOD_S, model.frames_mut()) {
            let mut latency_ms = 0.0;
            let mut aux0 = 0.0f32;
            if latency_max_ms > 0.0 {
                latency_ms = (age_s * 1000.0 + last_infer_ms + options.latency_extra_ms).max(0.0);
                aux0 = (latency_ms.min(latency_max_ms) / latency_max_ms) as f32;
            }
            match model.run(aux0) {
                Ok((o, infer_ms)) => {
                    last_infer_ms = infer_ms;
                    infer_max = infer_max.max(infer_ms);
                    let p_press = sigmoid(o.press_logit);
                    let p_down = sigmoid(o.down_logit);
                    let (px, py) = decode_to_playfield(o.x, o.y);
                    let (sx, sy) = playfield_to_screen(&source.geometry(), px, py);
                    let focused = is_foreground(hwnd);

                    let mut rt = runtime.lock().expect("runtime mutex");
                    if active.load(Ordering::Relaxed) {
                        let k = rt.keys.apply(p_press, p_down);
                        if options.inject {
                            if focused {
                                injector.move_cursor(sx, sy);
                            }
                            let want = if focused && rt.keys.down() {
                                Some(rt.keys.key())
                            } else {
                                None
                            };
                            if want != rt.held_key {
                                if let Some(prev) = rt.held_key.take() {
                                    release_input(&injector, use_mouse, scans[prev], prev);
                                }
                                if let Some(w) = want {
                                    press_input(&injector, use_mouse, scans[w], w);
                                }
                                rt.held_key = want;
                            }
                        }

                        if k.k1 && !rt.prev_k1 {
                            rt.k1_presses += 1;
                        }
                        if k.k2 && !rt.prev_k2 {
                            rt.k2_presses += 1;
                        }
                        rt.prev_k1 = k.k1;
                        rt.prev_k2 = k.k2;

                        age_max = age_max.max(age_s * 1000.0);
                        last_sx = sx;
                        last_sy = sy;
                        last_press = p_press;
                        last_down = p_down;
                        {
                            let mut s = stats.lock().expect("stats mutex");
                            s.presses += i64::from(rt.keys.pressed());
                            s.frame_age_ms = age_s * 1000.0;
                            s.latency_ms = latency_ms;
                            s.focused = focused;
                            s.target = (sx.round() as i32, sy.round() as i32);
                            s.p_press = p_press;
                            s.p_down = p_down;
                        }
                        if let Some(ref ov) = overlay {
                            let (bx, by) = playfield_to_box(px, py);
                            let mut frame_u8 = [0u8; FRAME_PIXELS];
                            let newest_start = (stack_len.saturating_sub(1)) * FRAME_PIXELS;
                            let newest = &model.frames()[newest_start..newest_start + FRAME_PIXELS];
                            for (dst, &val) in frame_u8.iter_mut().zip(newest.iter()) {
                                *dst = (val * 255.0).round().clamp(0.0, 255.0) as u8;
                            }
                            let ashape = model.attention_shape();
                            ov.publish(OverlaySnapshot {
                                active: true,
                                focused,
                                box_x: bx,
                                box_y: by,
                                p_press,
                                p_down,
                                k1: k.k1,
                                k2: k.k2,
                                key_names: options.keys,
                                k1_presses: rt.k1_presses,
                                k2_presses: rt.k2_presses,
                                frame_age_ms: age_s * 1000.0,
                                infer_ms,
                                capture_fps: source.fps(),
                                frame: frame_u8,
                                attention_h: ashape.h,
                                attention_w: ashape.w,
                                attention: model.attention().to_vec(),
                            });
                        }
                        rt.trace.extend_from_slice(&[
                            t_start,
                            px,
                            py,
                            p_press,
                            p_down,
                            if k.k1 { 1.0 } else { 0.0 },
                            if k.k2 { 1.0 } else { 0.0 },
                            age_s * 1000.0,
                            infer_ms,
                        ]);
                    }
                }
                Err(err) => {
                    // Fail-safe: release held key, record error event, pause agent cleanly.
                    {
                        let mut rt = runtime.lock().expect("runtime mutex");
                        if let Some(prev) = rt.held_key.take() {
                            release_input(&injector, use_mouse, scans[prev], prev);
                        } else {
                            for idx in [0usize, 1usize] {
                                release_input(&injector, use_mouse, scans[idx], idx);
                            }
                        }
                        rt.last_error = Some(err.clone());
                    }
                    active.store(false, Ordering::Relaxed);
                    if let Some(ref ov) = overlay {
                        ov.set_active(false);
                    }
                    write_event(&logfile, "error", &format!("\"message\": \"{}\"", json_escape(&err)));
                    eprintln!("[error] inference stopped cleanly (keys released): {err}");
                    continue;
                }
            }
        }

        let elapsed_ms = (now_seconds() - t_start) * 1000.0;
        if loop_ms_hist.len() == 100 {
            loop_ms_hist.pop_front();
        }
        loop_ms_hist.push_back(elapsed_ms);
        let mean_loop = loop_ms_hist.iter().sum::<f64>() / (loop_ms_hist.len() as f64);
        {
            let mut s = stats.lock().expect("stats mutex");
            s.loop_ms = mean_loop;
            s.ticks += 1;
        }

        let now = now_seconds();
        if next_tick < now - PERIOD_S {
            next_tick = now;
        }
        waiter.until(next_tick);
    }
}
