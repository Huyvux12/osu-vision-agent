use std::mem::size_of;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    MapVirtualKeyW, SendInput, VkKeyScanW, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT,
    KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE, MAPVK_VK_TO_VSC, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEINPUT,
};
use windows::Win32::UI::WindowsAndMessaging::SetCursorPos;

#[derive(Debug, Default, Clone, Copy)]
pub struct Injector;

impl Injector {
    pub fn new() -> Self {
        Self
    }

    pub fn move_cursor(&self, x: f64, y: f64) {
        unsafe {
            let _ = SetCursorPos(x.round_ties_even() as i32, y.round_ties_even() as i32);
        }
    }

    pub fn key(&self, scan: u16, down: bool) {
        let inp = INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: Default::default(),
                    wScan: scan,
                    dwFlags: if down {
                        KEYEVENTF_SCANCODE
                    } else {
                        KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP
                    },
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        };
        unsafe {
            SendInput(&[inp], size_of::<INPUT>() as i32);
        }
    }

    pub fn button(&self, index: usize, down: bool) {
        let dw_flags = match (index, down) {
            (0, true) => MOUSEEVENTF_LEFTDOWN,
            (0, false) => MOUSEEVENTF_LEFTUP,
            (_, true) => MOUSEEVENTF_RIGHTDOWN,
            (_, false) => MOUSEEVENTF_RIGHTUP,
        };
        let inp = INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx: 0,
                    dy: 0,
                    mouseData: 0,
                    dwFlags: dw_flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        };
        unsafe {
            SendInput(&[inp], size_of::<INPUT>() as i32);
        }
    }

    pub fn scan_code(c: char) -> u16 {
        unsafe {
            let vk = (VkKeyScanW(c as u16) & 0xFF) as u32;
            MapVirtualKeyW(vk, MAPVK_VK_TO_VSC) as u16
        }
    }
}
