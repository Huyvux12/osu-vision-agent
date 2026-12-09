use windows::Win32::Foundation::{BOOL, HWND, LPARAM, POINT, RECT};
use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
use windows::Win32::Graphics::Gdi::{ClientToScreen, ScreenToClient};
use windows::Win32::UI::HiDpi::{SetProcessDpiAwareness, PROCESS_PER_MONITOR_DPI_AWARE};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetClientRect, GetForegroundWindow, GetWindowTextW, IsWindowVisible,
};

const PLAYFIELD_W: f64 = 512.0;
const PLAYFIELD_H: f64 = 384.0;
const SIZE_ADJUST: f64 = 0.8;
const STORYBOARD_SHIFT: f64 = 8.0;

#[derive(Debug, Clone, Copy, Default)]
pub struct Crop {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WindowGeometry {
    pub client_w: i32,
    pub client_h: i32,
    pub client_x: i32,
    pub client_y: i32,
    pub bx: Crop,
}

pub fn set_dpi_aware() {
    unsafe {
        let _ = SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE);
    }
}

pub fn is_foreground(hwnd: HWND) -> bool {
    unsafe { GetForegroundWindow() == hwnd }
}

pub fn window_title(hwnd: HWND) -> String {
    let mut buf = [0u16; 256];
    let n = unsafe { GetWindowTextW(hwnd, &mut buf) };
    if n <= 0 {
        String::new()
    } else {
        String::from_utf16_lossy(&buf[..n as usize])
    }
}

struct SearchState {
    prefix_lower: String,
    found: Option<HWND>,
}

unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
    let state = &mut *(lparam.0 as *mut SearchState);
    if !IsWindowVisible(hwnd).as_bool() {
        return BOOL(1);
    }
    let mut buf = [0u16; 256];
    let n = GetWindowTextW(hwnd, &mut buf);
    if n > 0 {
        let title = String::from_utf16_lossy(&buf[..n as usize]);
        if title.to_lowercase().starts_with(&state.prefix_lower) {
            state.found = Some(hwnd);
            return BOOL(0);
        }
    }
    BOOL(1)
}

pub fn find_window(title_prefix: &str) -> Option<HWND> {
    let mut state = SearchState {
        prefix_lower: title_prefix.to_lowercase(),
        found: None,
    };
    unsafe {
        let _ = EnumWindows(Some(enum_cb), LPARAM(&mut state as *mut SearchState as isize));
    }
    state.found
}

/// Same as PlayArea.capture rounded: 4:3 box centred in the client area.
pub fn capture_box(client_w: i32, client_h: i32, offset_x: i32, offset_y: i32) -> Crop {
    let cw = client_w as f64;
    let ch = client_h as f64;
    let box_w = cw.min(ch * 4.0 / 3.0);
    let box_h = box_w * 3.0 / 4.0;
    Crop {
        x: offset_x + ((cw - box_w) / 2.0).round_ties_even() as i32,
        y: offset_y + ((ch - box_h) / 2.0).round_ties_even() as i32,
        w: box_w.round_ties_even() as i32,
        h: box_h.round_ties_even() as i32,
    }
}

pub fn window_geometry(hwnd: HWND) -> WindowGeometry {
    let mut client = RECT::default();
    let mut origin = POINT::default();
    let mut bounds = RECT::default();
    unsafe {
        let _ = GetClientRect(hwnd, &mut client);
        origin.x = client.left;
        origin.y = client.top;
        let _ = ClientToScreen(hwnd, &mut origin);
        let _ = DwmGetWindowAttribute(
            hwnd,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            &mut bounds as *mut RECT as *mut core::ffi::c_void,
            std::mem::size_of::<RECT>() as u32,
        );
        let _ = ScreenToClient(hwnd, &mut POINT { x: 0, y: 0 });
    }
    let w = client.right - client.left;
    let h = client.bottom - client.top;
    WindowGeometry {
        client_w: w,
        client_h: h,
        client_x: origin.x,
        client_y: origin.y,
        bx: capture_box(w, h, origin.x - bounds.left, origin.y - bounds.top),
    }
}

pub fn playfield_to_box(px: f64, py: f64) -> (f64, f64) {
    let scale = SIZE_ADJUST / PLAYFIELD_W;
    (
        0.5 + (px - PLAYFIELD_W / 2.0) * scale,
        0.5 + (py + STORYBOARD_SHIFT - PLAYFIELD_H / 2.0) * scale * 4.0 / 3.0,
    )
}

pub fn playfield_to_screen(g: &WindowGeometry, px: f64, py: f64) -> (f64, f64) {
    let box_w = (g.client_w as f64).min(g.client_h as f64 * 4.0 / 3.0);
    let scale = SIZE_ADJUST * box_w / PLAYFIELD_W;
    let pf_x = g.client_w as f64 / 2.0 - PLAYFIELD_W * scale / 2.0;
    let pf_y = g.client_h as f64 / 2.0 + STORYBOARD_SHIFT * scale - PLAYFIELD_H * scale / 2.0;
    (g.client_x as f64 + pf_x + px * scale, g.client_y as f64 + pf_y + py * scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_capture_box_1366x768() {
        let c = capture_box(1366, 768, 8, 31);
        assert_eq!((c.x, c.y, c.w, c.h), (179, 31, 1024, 768));
    }

    #[test]
    fn test_playfield_to_screen_center() {
        let g = WindowGeometry {
            client_w: 1366,
            client_h: 768,
            client_x: 277,
            client_y: 156,
            bx: capture_box(1366, 768, 0, 0),
        };
        let (sx, sy) = playfield_to_screen(&g, 256.0, 192.0);
        // scale = 0.8 * 1024 / 512 = 1.6, pf center y shifted by +8 * 1.6 = 12.8
        assert!((sx - (277.0 + 683.0)).abs() < 1e-9);
        assert!((sy - (156.0 + 384.0 + 12.8)).abs() < 1e-9);
    }
}
