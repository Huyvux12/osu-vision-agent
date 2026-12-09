use crate::frame_ring::FRAME_PIXELS;
use std::fs;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[derive(Clone)]
pub struct OverlaySnapshot {
    pub active: bool,
    pub focused: bool,
    pub box_x: f64,
    pub box_y: f64,
    pub p_press: f64,
    pub p_down: f64,
    pub k1: bool,
    pub k2: bool,
    pub key_names: [char; 2],
    pub k1_presses: i64,
    pub k2_presses: i64,
    pub frame_age_ms: f64,
    pub infer_ms: f64,
    pub capture_fps: f64,
    pub frame: [u8; FRAME_PIXELS],
    pub attention_h: usize,
    pub attention_w: usize,
    pub attention: Vec<f32>,
}

impl Default for OverlaySnapshot {
    fn default() -> Self {
        Self {
            active: false,
            focused: true,
            box_x: 0.5,
            box_y: 0.5,
            p_press: 0.0,
            p_down: 0.0,
            k1: false,
            k2: false,
            key_names: ['z', 'x'],
            k1_presses: 0,
            k2_presses: 0,
            frame_age_ms: 0.0,
            infer_ms: 0.0,
            capture_fps: 0.0,
            frame: [0u8; FRAME_PIXELS],
            attention_h: 0,
            attention_w: 0,
            attention: Vec::new(),
        }
    }
}

struct SharedState {
    snapshot: OverlaySnapshot,
    version: u64,
}

pub struct OverlayServer {
    shared: Arc<Mutex<SharedState>>,
    closing: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl OverlayServer {
    pub fn start(port: u16, dir: PathBuf) -> Result<Self, String> {
        let listener = TcpListener::bind(("127.0.0.1", port))
            .map_err(|e| format!("overlay: cannot listen on 127.0.0.1:{port}: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("set_nonblocking: {e}"))?;

        let shared = Arc::new(Mutex::new(SharedState {
            snapshot: OverlaySnapshot::default(),
            version: 0,
        }));
        let closing = Arc::new(AtomicBool::new(false));
        let sh = Arc::clone(&shared);
        let cl = Arc::clone(&closing);

        let handle = thread::spawn(move || serve_loop(listener, port, dir, sh, cl));
        Ok(Self {
            shared,
            closing,
            handle: Some(handle),
        })
    }

    pub fn publish(&self, snapshot: OverlaySnapshot) {
        let mut g = self.shared.lock().expect("overlay mutex poisoned");
        g.snapshot = snapshot;
        g.version += 1;
    }

    pub fn set_active(&self, active: bool) {
        let mut g = self.shared.lock().expect("overlay mutex poisoned");
        g.snapshot.active = active;
        g.version += 1;
    }
}

impl Drop for OverlayServer {
    fn drop(&mut self) {
        self.closing.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let a = chunk[0] as u32;
        let b = chunk.get(1).copied().unwrap_or(0) as u32;
        let c = chunk.get(2).copied().unwrap_or(0) as u32;
        let v = (a << 16) | (b << 8) | c;
        out.push(TABLE[((v >> 18) & 63) as usize] as char);
        out.push(TABLE[((v >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((v >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(v & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn encode_sse(s: &OverlaySnapshot) -> String {
    let att_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            s.attention.as_ptr() as *const u8,
            s.attention.len() * std::mem::size_of::<f32>(),
        )
    };
    format!(
        "data: {{\"active\":{},\"focused\":{},\"x\":{:.5},\"y\":{:.5},\"p_press\":{:.4},\"p_down\":{:.4},\"k1\":{},\"k2\":{},\"key_names\":\"{}{}\",\"k1_presses\":{},\"k2_presses\":{},\"frame_age_ms\":{:.2},\"infer_ms\":{:.2},\"capture_fps\":{:.0},\"aw\":{},\"ah\":{},\"frame\":\"{}\",\"attention\":\"{}\"}}\n\n",
        s.active,
        s.focused,
        s.box_x,
        s.box_y,
        s.p_press,
        s.p_down,
        if s.k1 { 1 } else { 0 },
        if s.k2 { 1 } else { 0 },
        s.key_names[0],
        s.key_names[1],
        s.k1_presses,
        s.k2_presses,
        s.frame_age_ms,
        s.infer_ms,
        s.capture_fps,
        s.attention_w,
        s.attention_h,
        base64_encode(&s.frame),
        base64_encode(att_bytes),
    )
}

fn content_type(p: &Path) -> &'static str {
    match p.extension().and_then(|s| s.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "text/javascript",
        Some("css") => "text/css",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        _ => "application/octet-stream",
    }
}

fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
}

fn parse_header_host(req: &str) -> Option<String> {
    for line in req.split("\r\n").skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("host") {
                return Some(v.trim().to_ascii_lowercase());
            }
        }
    }
    None
}

fn handle_client(mut stream: TcpStream, port: u16, dir: &Path, clients: &mut Vec<TcpStream>) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let _ = stream.set_nodelay(true);

    let mut req = Vec::new();
    let mut buf = [0u8; 2048];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                req.extend_from_slice(&buf[..n]);
                if req.windows(4).any(|w| w == b"\r\n\r\n") || req.len() >= 16384 {
                    break;
                }
            }
            Err(_) => break,
        }
    }

    let req_str = String::from_utf8_lossy(&req);
    let mut path = String::new();
    if let Some(rest) = req_str.strip_prefix("GET ") {
        if let Some(end) = rest.find(' ') {
            path = rest[..end].to_string();
        }
    }
    if let Some(q) = path.find('?') {
        path.truncate(q);
    }

    let host = parse_header_host(&req_str).unwrap_or_default();
    if host != format!("127.0.0.1:{port}") && host != format!("localhost:{port}") {
        path.clear();
    }

    if path == "/events" {
        let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n";
        if stream.write_all(head).is_ok() {
            clients.push(stream);
        }
        return;
    }

    let name = if path == "/" {
        "index.html"
    } else if path.starts_with('/') {
        &path[1..]
    } else {
        ""
    };
    let file = dir.join(name);
    let (status, ct, body) = if safe_name(name) {
        if let Ok(b) = fs::read(&file) {
            ("200 OK", content_type(&file), b)
        } else {
            ("404 Not Found", "text/plain", Vec::new())
        }
    } else {
        ("404 Not Found", "text/plain", Vec::new())
    };
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ct}\r\nCache-Control: no-cache\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&body);
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Write);
}

fn serve_loop(
    listener: TcpListener,
    port: u16,
    dir: PathBuf,
    shared: Arc<Mutex<SharedState>>,
    closing: Arc<AtomicBool>,
) {
    let period = Duration::from_secs_f64(1.0 / 60.0);
    let mut next = Instant::now();
    let mut last_send = next;
    let mut sent_version = 0u64;
    let mut clients: Vec<TcpStream> = Vec::new();

    while !closing.load(Ordering::Relaxed) {
        while let Ok((stream, _)) = listener.accept() {
            let _ = stream.set_nonblocking(false);
            handle_client(stream, port, &dir, &mut clients);
        }

        let now = Instant::now();
        if now < next {
            thread::sleep((next - now).min(Duration::from_millis(5)));
            continue;
        }
        next += period;
        if next + period < now {
            next = now;
        }

        if !clients.is_empty() {
            let snap = {
                let g = shared.lock().expect("overlay mutex poisoned");
                let fresh = g.version != sent_version;
                if !fresh && now.duration_since(last_send) < Duration::from_millis(250) {
                    None
                } else {
                    sent_version = g.version;
                    Some(g.snapshot.clone())
                }
            };
            if let Some(s) = snap {
                let msg = encode_sse(&s);
                last_send = now;
                clients.retain_mut(|c| c.write_all(msg.as_bytes()).is_ok());
            }
        }
    }
}
