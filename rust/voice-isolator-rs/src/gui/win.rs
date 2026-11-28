//! The Win32 calls the tray application makes directly: showing and hiding
//! the window from outside its own event loop, a message loop for the
//! thread the tray icon lives on, and the named objects by which a second
//! copy of the program finds the first. Everything `unsafe` of the window is here
//! (ADR-005 as amended by ADR-023); the tray icon itself, its menu, the
//! notifications and the registry go through crates.

use std::time::Duration;

use windows::core::PCWSTR;
use windows::Win32::Foundation::{
    CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE, HWND, WAIT_OBJECT_0,
};
use windows::Win32::System::Threading::{
    CreateEventW, CreateMutexW, GetCurrentProcess, SetEvent, SetPriorityClass, WaitForSingleObject,
    HIGH_PRIORITY_CLASS, NORMAL_PRIORITY_CLASS,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AllowSetForegroundWindow, DispatchMessageW, GetMessageW, GetSystemMetrics, IsIconic, KillTimer,
    SetForegroundWindow, SetTimer, ShowWindow, TranslateMessage, ASFW_ANY, MSG, SM_CXVIRTUALSCREEN,
    SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, SW_HIDE, SW_RESTORE, SW_SHOW,
    WM_TIMER,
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

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

/// The claim of being the one copy of the program a user runs, and the
/// signals by which another copy asks this one to show its window, or to
/// leave. They are named objects of Windows, in the namespace of the user's
/// session; they go when the process ends.
pub struct Instance {
    /// The handles, as numbers so that this can move to the tray's thread.
    mutex: isize,
    signal: isize,
    quit: isize,
}

/// What a copy of the program finds when it starts.
pub enum Claim {
    /// It is the only one.
    First(Instance),
    /// Another is running.
    Second,
}

/// The auto-reset event `what` of `name`, created or opened.
fn signal_of(name: &str, what: &str) -> Option<HANDLE> {
    let name = wide(&format!("{name}.{what}"));
    // SAFETY: `name` is a NUL-terminated string that outlives the call; the
    // event has no security attributes of its own.
    unsafe { CreateEventW(None, false, false, PCWSTR(name.as_ptr())).ok() }
}

/// Claims `name` for this process. A failure to create the objects counts
/// as being the first: the program must start even where it cannot tell.
pub fn claim_instance(name: &str) -> Claim {
    let wide_name = wide(name);
    // SAFETY: `wide_name` is a NUL-terminated string that outlives the call.
    // The last error is read right after the call that sets it; a handle to
    // a mutex that already existed is closed, and belongs to nothing else.
    let mutex = unsafe {
        match CreateMutexW(None, false, PCWSTR(wide_name.as_ptr())) {
            Ok(handle) if GetLastError() == ERROR_ALREADY_EXISTS => {
                let _ = CloseHandle(handle);
                return Claim::Second;
            }
            Ok(handle) => handle.0 as isize,
            Err(_) => 0,
        }
    };
    Claim::First(Instance {
        mutex,
        signal: signal_of(name, "show").map_or(0, |h| h.0 as isize),
        quit: signal_of(name, "quit").map_or(0, |h| h.0 as isize),
    })
}

/// Whether a copy of the program holds `name`.
fn instance_running(name: &str) -> bool {
    match claim_instance(name) {
        // ours for an instant: dropped here, which gives it back
        Claim::First(_) => false,
        Claim::Second => true,
    }
}

/// Asks the copy that holds `name` to leave, as by "Sair", and waits for it
/// to be gone, for at most `patience`. Returns whether none is left.
pub fn quit_instance(name: &str, patience: Duration) -> bool {
    if !instance_running(name) {
        return true;
    }
    if let Some(signal) = signal_of(name, "quit") {
        // SAFETY: `signal` is the event handle just opened, closed here.
        unsafe {
            let _ = SetEvent(signal);
            let _ = CloseHandle(signal);
        }
    }
    let begun = std::time::Instant::now();
    while begun.elapsed() < patience {
        std::thread::sleep(Duration::from_millis(100));
        if !instance_running(name) {
            return true;
        }
    }
    false
}

/// Asks the copy that holds `name` to show its window, and lets it come to
/// the front though it is this process the user just started.
pub fn signal_instance(name: &str) {
    let Some(signal) = signal_of(name, "show") else {
        return;
    };
    // SAFETY: `signal` is the event handle just opened, closed here; the
    // first call takes a process id and no pointers.
    unsafe {
        let _ = AllowSetForegroundWindow(ASFW_ANY);
        let _ = SetEvent(signal);
        let _ = CloseHandle(signal);
    }
}

impl Instance {
    fn set(event: isize) -> bool {
        if event == 0 {
            return false;
        }
        // SAFETY: the handle is one of this instance's own events, open for
        // as long as the instance lives; a wait of no time only reads it.
        unsafe { WaitForSingleObject(HANDLE(event as *mut _), 0) == WAIT_OBJECT_0 }
    }

    /// Whether another copy asked for the window since the last call.
    pub fn signalled(&self) -> bool {
        Instance::set(self.signal)
    }

    /// Whether another copy (`--quit`: an installer, a script) asked this
    /// one to leave.
    pub fn quit_asked(&self) -> bool {
        Instance::set(self.quit)
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: the handles were opened by `claim_instance` and are
        // closed once, here.
        unsafe {
            for handle in [self.mutex, self.signal, self.quit] {
                if handle != 0 {
                    let _ = CloseHandle(HANDLE(handle as *mut _));
                }
            }
        }
    }
}

/// Runs the process at a high priority, or at the normal one again. The
/// audio threads already ask for the highest priority a process's class
/// allows; this raises the class, and with it the thread the model runs on.
pub fn set_high_priority(high: bool) {
    let class = if high {
        HIGH_PRIORITY_CLASS
    } else {
        NORMAL_PRIORITY_CLASS
    };
    // SAFETY: the handle is the pseudo-handle of this process, which needs
    // no closing; the call takes it and a constant.
    unsafe {
        let _ = SetPriorityClass(GetCurrentProcess(), class);
    }
}

/// Whether a point is on one of the screens: a window's saved place may be
/// on a monitor that is no longer there.
pub fn on_a_screen(x: f32, y: f32) -> bool {
    // SAFETY: four reads of system metrics, which take a constant each.
    let (left, top, width, height) = unsafe {
        (
            GetSystemMetrics(SM_XVIRTUALSCREEN),
            GetSystemMetrics(SM_YVIRTUALSCREEN),
            GetSystemMetrics(SM_CXVIRTUALSCREEN),
            GetSystemMetrics(SM_CYVIRTUALSCREEN),
        )
    };
    // with room for the title bar to be caught by the mouse
    let (x, y) = (x as i32, y as i32);
    x >= left - 50 && y >= top - 10 && x <= left + width - 120 && y <= top + height - 60
}
