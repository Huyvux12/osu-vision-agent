use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};

pub const FRAME_W: usize = 160;
pub const FRAME_H: usize = 120;
pub const FRAME_PIXELS: usize = FRAME_W * FRAME_H;
const MAX_FRAMES: usize = 256;

#[derive(Debug, Clone, Copy)]
pub struct MaskRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

pub const HUD_MASKS: [MaskRect; 3] = [
    MaskRect { x: 0, y: 0, w: 60, h: 5 },
    MaskRect { x: 140, y: 0, w: 20, h: 10 },
    MaskRect { x: 64, y: 114, w: 32, h: 6 },
];

pub type GrayFrame = [u8; FRAME_PIXELS];

#[inline]
pub fn now_seconds() -> f64 {
    static INV_FREQ: OnceLock<f64> = OnceLock::new();
    let inv = *INV_FREQ.get_or_init(|| {
        let mut f = 0i64;
        unsafe {
            let _ = QueryPerformanceFrequency(&mut f);
        }
        1.0 / (f as f64)
    });
    let mut c = 0i64;
    unsafe {
        let _ = QueryPerformanceCounter(&mut c);
    }
    (c as f64) * inv
}

#[derive(Clone)]
pub struct TimedFrame {
    pub t: f64,
    pub pixels: Box<GrayFrame>,
}

struct RingInner {
    items: VecDeque<TimedFrame>,
    count: u64,
}

pub struct FrameRing {
    masks: Vec<MaskRect>,
    inner: Mutex<RingInner>,
}

impl FrameRing {
    pub fn new(masks: Vec<MaskRect>) -> Self {
        Self {
            masks,
            inner: Mutex::new(RingInner {
                items: VecDeque::with_capacity(MAX_FRAMES),
                count: 0,
            }),
        }
    }

    pub fn push(&self, t: f64, mut pixels: Box<GrayFrame>) {
        for m in &self.masks {
            let y0 = m.y.max(0) as usize;
            let y1 = (m.y + m.h).min(FRAME_H as i32).max(0) as usize;
            let x0 = m.x.max(0) as usize;
            let x1 = (m.x + m.w).min(FRAME_W as i32).max(0) as usize;
            if x1 > x0 {
                for y in y0..y1 {
                    let start = y * FRAME_W + x0;
                    pixels[start..start + (x1 - x0)].fill(0);
                }
            }
        }
        let mut guard = self.inner.lock().expect("FrameRing mutex poisoned");
        if guard.items.len() == MAX_FRAMES {
            guard.items.pop_front();
        }
        guard.items.push_back(TimedFrame { t, pixels });
        guard.count += 1;
    }

    pub fn latest(&self) -> Option<TimedFrame> {
        let guard = self.inner.lock().expect("FrameRing mutex poisoned");
        guard.items.back().cloned()
    }

    pub fn count(&self) -> u64 {
        let guard = self.inner.lock().expect("FrameRing mutex poisoned");
        guard.count
    }

    /// Anchors frame sampling at `t_latest = items.back().t` (NOT `now`), so high frame age
    /// never causes duplicate newest frames across the stack. Returns clamped `age = (now - t_latest).max(0.0)`.
    pub fn stack_into(&self, now: f64, steps: &[usize], spacing: f64, dst: &mut [f32]) -> Option<f64> {
        let guard = self.inner.lock().expect("FrameRing mutex poisoned");
        let latest = guard.items.back()?;
        let t_latest = latest.t;

        for (k, &step) in steps.iter().enumerate() {
            let want = t_latest - (step as f64) * spacing;
            let mut best = &guard.items[0];
            let mut best_dist = (best.t - want).abs();
            for item in guard.items.iter().skip(1) {
                let d = (item.t - want).abs();
                if d < best_dist {
                    best = item;
                    best_dist = d;
                }
            }
            let out_slice = &mut dst[k * FRAME_PIXELS..(k + 1) * FRAME_PIXELS];
            for (o, &p) in out_slice.iter_mut().zip(best.pixels.iter()) {
                *o = (p as f32) / 255.0;
            }
        }
        Some((now - t_latest).max(0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_stack_into_distinct_at_high_age_and_clamped_negative_age() {
        let ring = FrameRing::new(vec![]);
        let mut times = Vec::new();
        for i in 0..20 {
            let t = (i as f64) * 0.0042;
            times.push(t);
            ring.push(t, Box::new([i as u8; FRAME_PIXELS]));
        }
        let t_latest = *times.last().unwrap();
        let steps = [3, 2, 1, 0];
        let mut buf = vec![0.0f32; 4 * FRAME_PIXELS];

        let age = ring.stack_into(t_latest + 0.016, &steps, 0.010, &mut buf).unwrap();
        assert!((age - 0.016).abs() < 1e-9);
        let picked: Vec<u8> = (0..4).map(|k| (buf[k * FRAME_PIXELS] * 255.0).round() as u8).collect();
        let unique: HashSet<u8> = picked.iter().copied().collect();
        assert_eq!(unique.len(), 4, "expected 4 distinct frames, got {picked:?}");
        assert_eq!(picked, vec![12, 14, 17, 19]);

        let clamped_age = ring.stack_into(t_latest - 0.005, &steps, 0.010, &mut buf).unwrap();
        assert_eq!(clamped_age, 0.0);
    }
}
