pub const PLAYFIELD_W: f64 = 512.0;
pub const PLAYFIELD_H: f64 = 384.0;
pub const AIM_LO: f64 = 0.25;
pub const AIM_HI: f64 = 0.75;

#[inline]
pub fn decode_to_playfield(nx: f64, ny: f64) -> (f64, f64) {
    (
        (nx - AIM_LO) / (AIM_HI - AIM_LO) * PLAYFIELD_W,
        (ny - AIM_LO) / (AIM_HI - AIM_LO) * PLAYFIELD_H,
    )
}

#[inline]
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Keys {
    pub k1: bool,
    pub k2: bool,
}

#[derive(Debug, Clone)]
pub struct KeyExecutor {
    down: bool,
    key: usize,
    pressed: bool,
    min_press_gap: usize,
    since_press: usize,
    press_threshold: f64,
    armed: bool,
    prev_down: f64,
    rearm: f64,
    release: f64,
}

impl KeyExecutor {
    pub fn new(min_press_gap: usize, press_threshold: f64, rearm: f64, release: f64) -> Self {
        Self {
            down: false,
            key: 1,
            pressed: false,
            min_press_gap,
            since_press: 1_000_000,
            press_threshold,
            armed: true,
            prev_down: 0.0,
            rearm,
            release,
        }
    }

    pub fn apply(&mut self, p_press: f64, p_down: f64) -> Keys {
        let mut hold = p_down > 0.5;
        if p_press < self.rearm {
            self.armed = true;
        }
        if self.down {
            hold = p_down > self.release;
        }
        let edge = self.prev_down < 0.5 && 0.5 <= p_down && !self.down;
        self.prev_down = p_down;
        let press =
            ((self.armed && p_press > self.press_threshold) || edge) && self.since_press >= self.min_press_gap;
        self.since_press = self.since_press.saturating_add(1);
        if press {
            self.key = 1 - self.key;
            self.down = true;
            self.since_press = 0;
            self.armed = false;
        } else if !(self.down && hold) {
            self.down = false;
        }
        self.pressed = press;
        Keys {
            k1: self.down && self.key == 0,
            k2: self.down && self.key == 1,
        }
    }

    pub fn down(&self) -> bool {
        self.down
    }

    pub fn key(&self) -> usize {
        self.key
    }

    pub fn pressed(&self) -> bool {
        self.pressed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode() {
        let (x0, y0) = decode_to_playfield(0.25, 0.25);
        let (xc, yc) = decode_to_playfield(0.5, 0.5);
        let (x1, y1) = decode_to_playfield(0.75, 0.75);
        assert!((x0 - 0.0).abs() < 1e-12 && (y0 - 0.0).abs() < 1e-12);
        assert!((xc - 256.0).abs() < 1e-12 && (yc - 192.0).abs() < 1e-12);
        assert!((x1 - 512.0).abs() < 1e-12 && (y1 - 384.0).abs() < 1e-12);
    }

    #[test]
    fn test_key_executor_alternates_and_hysteresis() {
        let mut ke = KeyExecutor::new(2, 0.5, 1.0, 0.25);
        assert_eq!(ke.apply(0.8, 0.8), Keys { k1: true, k2: false });
        assert!(ke.pressed());
        // Held while p_down stays above release=0.25 (two steps so since_press reaches min_press_gap=2)
        assert_eq!(ke.apply(0.1, 0.30), Keys { k1: true, k2: false });
        assert!(!ke.pressed());
        assert_eq!(ke.apply(0.1, 0.30), Keys { k1: true, k2: false });
        assert!(!ke.pressed());
        // New press after min_press_gap=2 alternates to k2
        assert_eq!(ke.apply(0.9, 0.9), Keys { k1: false, k2: true });
        assert!(ke.pressed());
        // Release when below 0.25
        assert_eq!(ke.apply(0.0, 0.20), Keys { k1: false, k2: false });
        // One gap tick, then rising edge of p_down triggers press back to k1
        assert_eq!(ke.apply(0.0, 0.10), Keys { k1: false, k2: false });
        assert_eq!(ke.apply(0.0, 0.60), Keys { k1: true, k2: false });
        assert!(ke.pressed());
    }
}
