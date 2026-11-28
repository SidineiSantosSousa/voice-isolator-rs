//! The Win32 calls the tray application makes directly: showing and hiding
//! the window from outside its own event loop, and a message loop for the
//! thread the tray icon lives on. Everything `unsafe` of the window is here
//! (ADR-005 as amended by ADR-023); the tray icon itself, its menu, the
//! notifications and the registry go through crates.

use std::time::Duration;

use windows::Win32::Foundation::HWND;
use windows::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, GetMessageW, IsIconic, KillTimer, SetForegroundWindow, SetTimer, ShowWindow,
    TranslateMessage, MSG, SW_HIDE, SW_RESTORE, SW_SHOW, WM_TIMER,
};

fn handle(window: isize) -> HWND {
    HWND(window as *mut std::ffi::c_void)
}

/// Shows a window that was hidden or minimized and brings it to the front.
/// It works from any thread, and while the window's own loop is idle: a
/// hidden window is not drawn, so nothing inside it could do this.
pub fn show_window(window: isize) {
    // SAFETY: the three calls take a window handle and no pointers; with a
    // handle that names no window any more they fail, which changes nothing.
    unsafe {
        let window = handle(window);
        let how = if IsIconic(window).as_bool() {
            SW_RESTORE
        } else {
            SW_SHOW
        };
        let _ = ShowWindow(window, how);
        let _ = SetForegroundWindow(window);
    }
}

/// Whether a window is minimized to the taskbar.
pub fn is_minimized(window: isize) -> bool {
    // SAFETY: as in `show_window`.
    unsafe { IsIconic(handle(window)).as_bool() }
}

/// Hides a window: no taskbar button, nothing drawn, its program running.
pub fn hide_window(window: isize) {
    // SAFETY: as in `show_window`.
    unsafe {
        let _ = ShowWindow(handle(window), SW_HIDE);
    }
}

/// Runs a message loop on this thread, which is what a tray icon created on
/// it needs, and calls `tick` every `every` from inside it. Returns when
/// `tick` returns false.
pub fn pump(every: Duration, mut tick: impl FnMut() -> bool) {
    // SAFETY: a timer without a window posts WM_TIMER to this thread's queue;
    // `message` outlives each call that fills or reads it; every other
    // message goes to the procedure of the window it was sent to, as in any
    // message loop. The timer is removed before returning.
    unsafe {
        let timer = SetTimer(None, 0, every.as_millis().max(10) as u32, None);
        let mut message = MSG::default();
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let ours = message.message == WM_TIMER
                && message.hwnd.0.is_null()
                && message.wParam.0 == timer;
            if ours {
                if !tick() {
                    break;
                }
            } else {
                let _ = TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
        let _ = KillTimer(None, timer);
    }
}
