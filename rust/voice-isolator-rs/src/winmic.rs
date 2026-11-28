//! Windows recording endpoints: listing them, finding virtual audio cables
//! and choosing the default microphone (the live mode's `--as-microphone`).
//!
//! Windows only lets an audio *driver* create a microphone, so the live mode
//! plays the isolated voice into the render side of a virtual cable (for
//! example VB-CABLE's "CABLE Input") and every application records it from
//! the cable's capture side ("CABLE Output"). Making that capture side the
//! default recording device uses `IPolicyConfig`, the interface the Sound
//! control panel itself uses; it is not documented by Microsoft, which is why
//! it is called through its vtable here rather than a generated binding.
//!
//! The previous default is put back when the session ends: by the guard's
//! `Drop` on a normal exit or Ctrl+C, by a console control handler when the
//! window is closed, and, after a kill or a power loss, by the next live run,
//! which finds the state file this module leaves while a switch is in force.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::{anyhow, bail, Context, Result};
use windows::core::{Interface, GUID, HRESULT, HSTRING, PCWSTR};
use windows::Win32::Devices::FunctionDiscovery::PKEY_Device_FriendlyName;
use windows::Win32::Foundation::{BOOL, HINSTANCE, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::Media::Audio::{
    eCapture, eCommunications, eConsole, eMultimedia, eRender, EDataFlow, ERole, IMMDevice,
    IMMDeviceEnumerator, MMDeviceEnumerator, DEVICE_STATE_ACTIVE,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CLSCTX_ALL, COINIT_APARTMENTTHREADED,
    STGM_READ,
};
use windows::Win32::System::Console::SetConsoleCtrlHandler;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, GetMessageW, RegisterClassW,
    ENDSESSION_CLOSEAPP, MSG, WINDOW_EX_STYLE, WM_CLOSE, WM_ENDSESSION, WM_QUERYENDSESSION,
    WNDCLASSW, WS_OVERLAPPED,
};

const CLSID_POLICY_CONFIG_CLIENT: GUID = GUID::from_u128(0x870af99c_171d_4f9e_af0d_e63df40c2bc9);
const IID_POLICY_CONFIG: GUID = GUID::from_u128(0xf8679f50_850a_41cf_9c72_430f290290c8);
/// IUnknown's three methods, then ten before `SetDefaultEndpoint`.
const SET_DEFAULT_ENDPOINT_SLOT: usize = 13;
const ROLES: [ERole; 3] = [eConsole, eMultimedia, eCommunications];
const CTRL_CLOSE_EVENT: u32 = 2;
const CTRL_LOGOFF_EVENT: u32 = 5;
const CTRL_SHUTDOWN_EVENT: u32 = 6;

/// The default recording endpoint of each role before the switch in force.
static PREVIOUS: Mutex<Option<Vec<Option<String>>>> = Mutex::new(None);

#[derive(Clone, Debug)]
pub struct Endpoint {
    pub id: String,
    pub name: String,
}

/// A virtual cable: what is played into `render` is recorded from `capture`.
#[derive(Clone, Debug)]
pub struct Cable {
    pub render: Endpoint,
    pub capture: Endpoint,
    /// False for a mixer's endpoints (VoiceMeeter), which pair up by name
    /// like a cable but carry the mixer's own routing, not a pass-through.
    pub passthrough: bool,
}

fn enumerator() -> Result<IMMDeviceEnumerator> {
    // SAFETY: COM calls with valid arguments; a thread already initialized in
    // another mode keeps working (the HRESULT is ignored on purpose).
    unsafe {
        let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
            .context("creating the audio device enumerator")
    }
}

fn describe(device: &IMMDevice) -> Result<Endpoint> {
    // SAFETY: `device` is a live endpoint; the id string is freed after copying.
    unsafe {
        let raw = device.GetId()?;
        let id = raw.to_string();
        CoTaskMemFree(Some(raw.0 as *const c_void));
        let store = device.OpenPropertyStore(STGM_READ)?;
        let name = store.GetValue(&PKEY_Device_FriendlyName)?.to_string();
        Ok(Endpoint { id: id?, name })
    }
}

fn endpoints(flow: EDataFlow) -> Result<Vec<Endpoint>> {
    let e = enumerator()?;
    // SAFETY: plain enumeration of active endpoints.
    unsafe {
        let all = e.EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE)?;
        (0..all.GetCount()?)
            .map(|i| describe(&all.Item(i)?))
            .collect()
    }
}

/// The active recording endpoints (microphones).
pub fn capture_endpoints() -> Result<Vec<Endpoint>> {
    endpoints(eCapture)
}

/// The id of the default recording endpoint for each role (console,
/// multimedia, communications); None where there is none.
pub fn default_capture() -> Result<Vec<Option<String>>> {
    let e = enumerator()?;
    Ok(ROLES
        .iter()
        .map(|&role| {
            // SAFETY: a failed lookup (no endpoint) is reported as None.
            unsafe {
                e.GetDefaultAudioEndpoint(eCapture, role)
                    .ok()
                    .and_then(|d| describe(&d).ok())
                    .map(|d| d.id)
            }
        })
        .collect())
}

/// Splits "CABLE Input (VB-Audio Virtual Cable)" into ("CABLE", "(VB-Audio Virtual Cable)").
fn split_side<'a>(name: &'a str, side: &str) -> Option<(&'a str, &'a str)> {
    let (head, device) = match name.find(" (") {
        Some(i) => (&name[..i], &name[i + 1..]),
        None => (name, ""),
    };
    let prefix = head.strip_suffix(side)?;
    Some((prefix.trim_end(), device))
}

/// Pairs "<name> Input (<driver>)" render endpoints with their
/// "<name> Output (<driver>)" capture endpoints: the naming of VB-CABLE and
/// its siblings (CABLE-A, CABLE-B, Hi-Fi Cable). VoiceMeeter's endpoints
/// follow the same naming but are a mixer's, and are marked so.
pub fn pair_cables(render: &[Endpoint], capture: &[Endpoint]) -> Vec<Cable> {
    let mut out = vec![];
    for r in render {
        let Some(key) = split_side(&r.name, "Input") else {
            continue;
        };
        if let Some(c) = capture
            .iter()
            .find(|c| split_side(&c.name, "Output") == Some(key))
        {
            out.push(Cable {
                render: r.clone(),
                capture: c.clone(),
                passthrough: !r.name.to_lowercase().contains("voicemeeter"),
            });
        }
    }
    out
}

/// The virtual cables installed on this machine.
pub fn cables() -> Result<Vec<Cable>> {
    Ok(pair_cables(&endpoints(eRender)?, &endpoints(eCapture)?))
}

/// Makes the endpoint `id` the default recording device for `roles`
/// (indexes into console, multimedia, communications).
pub fn set_default(id: &str, roles: &[usize]) -> Result<()> {
    let _ = enumerator()?; // COM is initialized on this thread
    let wide = HSTRING::from(id);
    // SAFETY: CPolicyConfigClient implements IPolicyConfig, whose vtable holds
    // `SetDefaultEndpoint(this, PCWSTR, ERole) -> HRESULT` in slot 13 and
    // `Release` in slot 2 (IUnknown). The pointer comes from QueryInterface
    // for that exact IID and is released once.
    unsafe {
        let unknown: windows::core::IUnknown =
            CoCreateInstance(&CLSID_POLICY_CONFIG_CLIENT, None, CLSCTX_ALL)
                .context("Windows' audio policy service is not available")?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        unknown
            .query(&IID_POLICY_CONFIG, &mut raw)
            .ok()
            .context("this Windows version does not expose IPolicyConfig")?;
        if raw.is_null() {
            bail!("this Windows version does not expose IPolicyConfig");
        }
        let vtable = *(raw as *const *const usize);
        let set: unsafe extern "system" fn(*mut c_void, PCWSTR, ERole) -> HRESULT =
            std::mem::transmute(*vtable.add(SET_DEFAULT_ENDPOINT_SLOT));
        let release: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(*vtable.add(2));
        let mut result = Ok(());
        for &role in roles {
            let hr = set(raw, PCWSTR(wide.as_ptr()), ROLES[role]);
            if hr.is_err() {
                result = Err(anyhow!(
                    "Windows refused to change the default recording device ({hr:?})"
                ));
            }
        }
        release(raw);
        result
    }
}

/// The open state file of the switch in force (see `save_state`).
static STATE_LOCK: Mutex<Option<std::fs::File>> = Mutex::new(None);

/// Where the previous defaults are kept while a switch is in force, so that
/// a later run can put them back after a kill or a power loss.
fn state_file() -> PathBuf {
    crate::registry::cache_dir().join("default-microphone.txt")
}

/// What a switch leaves on disk: the default of each role before it, and
/// the recording endpoint it switched to.
#[derive(Clone, Debug, Default, PartialEq)]
struct Record {
    previous: Vec<Option<String>>,
    cable: Option<String>,
}

impl Record {
    fn parse(text: &str) -> Record {
        let mut record = Record {
            previous: vec![None; ROLES.len()],
            cable: None,
        };
        for line in text.lines() {
            let Some((key, id)) = line.split_once('\t') else {
                continue;
            };
            if key == "cable" {
                record.cable = Some(id.to_string());
            } else if let Some(slot) = key
                .parse::<usize>()
                .ok()
                .and_then(|r| record.previous.get_mut(r))
            {
                *slot = Some(id.to_string());
            }
        }
        record
    }

    fn format(&self) -> String {
        let mut text: String = self
            .previous
            .iter()
            .enumerate()
            .filter_map(|(role, id)| id.as_ref().map(|id| format!("{role}\t{id}\n")))
            .collect();
        if let Some(cable) = &self.cable {
            text.push_str(&format!("cable\t{cable}\n"));
        }
        text
    }

    /// The record of a session that is not running any more, if there is one
    /// and no live session holds it.
    fn read() -> Option<Record> {
        std::fs::read_to_string(state_file())
            .ok()
            .map(|t| Record::parse(&t))
    }
}

/// Records the previous defaults and keeps the file open without sharing
/// for as long as the switch is in force: another session that starts
/// meanwhile cannot read it, so it neither "recovers" (undoing this
/// session's switch) nor switches on top of it. A crash closes the handle,
/// and the next run then recovers from the file.
fn save_state(record: &Record) -> Result<()> {
    use std::io::Write;
    use std::os::windows::fs::OpenOptionsExt;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    let path = state_file();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let opened = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .share_mode(0)
        .open(&path);
    match opened {
        Ok(mut file) => {
            if let Err(e) = file
                .write_all(record.format().as_bytes())
                .and_then(|_| file.flush())
            {
                eprintln!(
                    "note: could not record the previous microphone in {}: {e}",
                    path.display()
                );
            }
            *STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner()) = Some(file);
            Ok(())
        }
        Err(e) if e.raw_os_error() == Some(ERROR_SHARING_VIOLATION) => {
            bail!("another voice-isolate session already holds the default microphone: stop it first.")
        }
        Err(e) => {
            // the switch still works; only the recovery after a kill is lost
            eprintln!(
                "note: could not record the previous microphone in {}: {e}",
                path.display()
            );
            Ok(())
        }
    }
}

fn apply(previous: &[Option<String>]) -> bool {
    let mut ok = true;
    for (role, id) in previous.iter().enumerate() {
        if let Some(id) = id {
            if let Err(e) = set_default(id, &[role]) {
                eprintln!("could not restore the default microphone: {e:#}");
                ok = false;
            }
        }
    }
    ok
}

/// Puts the previous default recording devices back; does nothing when no
/// switch is in force. Safe to call from any thread, any number of times.
pub fn restore() {
    let previous = PREVIOUS.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(previous) = previous {
        let restored = apply(&previous);
        // release the record; it stays on disk for the next run's `recover`
        // only if the defaults could not be put back now
        drop(STATE_LOCK.lock().unwrap_or_else(|e| e.into_inner()).take());
        if restored {
            let _ = std::fs::remove_file(state_file());
        }
    }
}

/// What `recover` does for one role.
#[derive(Clone, Debug, PartialEq)]
enum Recovery {
    /// Nothing to undo: no previous default was recorded, or the role is no
    /// longer on the cable (the user chose a microphone by hand since).
    Settled,
    /// The role is still on the cable and its microphone is there: restore it.
    Restore(String),
    /// Still on the cable, but the microphone is not connected now (a
    /// Bluetooth or USB headset): keep the record for a later run.
    Wait,
}

/// Decides, role by role, what to undo of a switch whose session is gone.
/// `current` is the default of each role now, `active` the recording
/// endpoints present now and `cables` the endpoints that count as "still
/// switched".
fn plan_recovery(
    record: &Record,
    current: &[Option<String>],
    active: &[String],
    cables: &[String],
) -> Vec<Recovery> {
    record
        .previous
        .iter()
        .enumerate()
        .map(|(role, previous)| {
            let on_cable = current
                .get(role)
                .and_then(|c| c.as_ref())
                .is_some_and(|c| cables.contains(c));
            match previous {
                Some(id) if on_cable && active.contains(id) => Recovery::Restore(id.clone()),
                Some(_) if on_cable => Recovery::Wait,
                _ => Recovery::Settled,
            }
        })
        .collect()
}

/// Puts back the defaults a previous run left switched (it was killed, or
/// Windows was shut down under it). Returns whether anything was restored.
/// The record is deleted only when nothing is left to undo: while a role is
/// still on the cable and its microphone is not connected, it stays for a
/// later run.
pub fn recover() -> bool {
    // unreadable while a live session holds it: that switch is not ours to undo
    let Some(record) = Record::read() else {
        return false;
    };
    let (Ok(active), Ok(current)) = (capture_endpoints(), default_capture()) else {
        return false;
    };
    let active: Vec<String> = active.into_iter().map(|e| e.id).collect();
    let cable_ids: Vec<String> = match &record.cable {
        Some(id) => vec![id.clone()],
        None => match cables() {
            Ok(c) => c.into_iter().map(|c| c.capture.id).collect(),
            Err(_) => return false,
        },
    };
    let (mut restored, mut waiting) = (false, false);
    for (role, action) in plan_recovery(&record, &current, &active, &cable_ids)
        .into_iter()
        .enumerate()
    {
        match action {
            Recovery::Settled => {}
            Recovery::Wait => waiting = true,
            Recovery::Restore(id) => match set_default(&id, &[role]) {
                Ok(()) => restored = true,
                Err(e) => {
                    eprintln!("could not restore the default microphone: {e:#}");
                    waiting = true;
                }
            },
        }
    }
    if !waiting {
        let _ = std::fs::remove_file(state_file());
    }
    restored
}

/// Runs on the console's control thread. Closing the window, logging off
/// and shutting down end the process without unwinding, so the previous
/// microphone is restored here; Ctrl+C is left to the stop flag and `Drop`.
unsafe extern "system" fn on_console_event(kind: u32) -> BOOL {
    if matches!(
        kind,
        CTRL_CLOSE_EVENT | CTRL_LOGOFF_EVENT | CTRL_SHUTDOWN_EVENT
    ) {
        restore();
    }
    BOOL(0)
}

/// How many times Windows announced the end of the session to this process.
static SESSION_ENDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const SESSION_END_CLASS: PCWSTR = windows::core::w!("VoiceIsolatorSessionEnd");
/// The hidden window of this process, once created (0 before). It is kept
/// here and never looked up by its class: another copy of the program has a
/// window of the same class, and must not get this one's messages.
static SESSION_END_WINDOW: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);

/// Whether this process was asked to close: see `close_asked`.
static CLOSE_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the process was asked to close since the last call: by a
/// WM_CLOSE to its hidden window (`taskkill` without `/F`, a script), or by
/// the end of the session with "close the application" in it, which is how
/// the Restart Manager ends a program whose files an installer is about to
/// replace. The microphone is already restored when this is true; a program
/// that stays in the tray reads it and leaves.
pub fn close_asked() -> bool {
    CLOSE_ASKED.swap(false, std::sync::atomic::Ordering::Relaxed)
}

/// The window procedure of the hidden window below. Windows sends
/// WM_ENDSESSION with a true wParam when the user signs out or shuts down:
/// the process is ended right after, without unwinding, so the microphone
/// is restored here. WM_QUERYENDSESSION is only agreed to: the shutdown can
/// still be cancelled after it. With ENDSESSION_CLOSEAPP it is not Windows
/// that ends but an installer that wants the program gone, and waits for it
/// to go: that, and a WM_CLOSE, are recorded for `close_asked`.
unsafe extern "system" fn session_end_proc(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match message {
        WM_QUERYENDSESSION => LRESULT(1),
        WM_ENDSESSION => {
            if wparam.0 != 0 {
                SESSION_ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                restore();
                if lparam.0 as u32 & ENDSESSION_CLOSEAPP != 0 {
                    CLOSE_ASKED.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
            LRESULT(0)
        }
        // not destroyed: the window is there for as long as the process
        WM_CLOSE => {
            CLOSE_ASKED.store(true, std::sync::atomic::Ordering::Relaxed);
            LRESULT(0)
        }
        // SAFETY: forwards the arguments this procedure was called with.
        _ => unsafe { DefWindowProcW(window, message, wparam, lparam) },
    }
}

/// Starts, once per process, a thread with a hidden top-level window that
/// hears the end of the Windows session. A window program gets no console
/// events, and its own window does not turn a shutdown into a close, so
/// this is what restores the microphone when the user signs out or shuts
/// down with a session running. A program that stays running starts it as
/// it opens, to be told to close as well (`close_asked`).
pub fn watch_session_end() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        std::thread::spawn(|| {
            // SAFETY: registers a window class whose procedure lives for the
            // whole program, creates one window of it (never shown) and runs
            // its message loop on this thread.
            unsafe {
                let instance: HINSTANCE =
                    GetModuleHandleW(None).map(|m| m.into()).unwrap_or_default();
                let class = WNDCLASSW {
                    lpfnWndProc: Some(session_end_proc),
                    hInstance: instance,
                    lpszClassName: SESSION_END_CLASS,
                    ..Default::default()
                };
                if RegisterClassW(&class) == 0 {
                    return;
                }
                let created = CreateWindowExW(
                    WINDOW_EX_STYLE(0),
                    SESSION_END_CLASS,
                    windows::core::w!("Voice Isolator"),
                    WS_OVERLAPPED,
                    0,
                    0,
                    0,
                    0,
                    None,
                    None,
                    instance,
                    None,
                );
                let Ok(window) = created else {
                    return;
                };
                SESSION_END_WINDOW.store(window.0 as isize, std::sync::atomic::Ordering::Relaxed);
                let mut message = MSG::default();
                while GetMessageW(&mut message, None, 0, 0).as_bool() {
                    DispatchMessageW(&message);
                }
            }
        });
    });
}

/// Puts the default recording devices back when dropped.
pub struct DefaultMicrophone(());

impl DefaultMicrophone {
    /// Makes `capture` the default microphone for every role.
    pub fn switch_to(capture: &Endpoint) -> Result<DefaultMicrophone> {
        let mut previous = default_capture()?;
        // a record left by a session that could not be undone yet (its
        // microphone was not connected) still names the real microphone of
        // a role that is on the cable now: carry it over, not the cable
        if let Some(old) = Record::read() {
            for (role, slot) in previous.iter_mut().enumerate() {
                if slot.as_deref() == Some(capture.id.as_str()) {
                    if let Some(real) = old.previous.get(role).and_then(|p| p.clone()) {
                        *slot = Some(real);
                    }
                }
            }
        }
        save_state(&Record {
            previous: previous.clone(),
            cable: Some(capture.id.clone()),
        })?;
        *PREVIOUS.lock().unwrap_or_else(|e| e.into_inner()) = Some(previous);
        // from here the guard's Drop undoes a switch that fails half way
        let guard = DefaultMicrophone(());
        // SAFETY: registers a handler that lives for the whole program.
        if let Err(e) = unsafe { SetConsoleCtrlHandler(Some(on_console_event), true) } {
            eprintln!("note: closing the console will not restore the microphone ({e})");
        }
        watch_session_end();
        set_default(&capture.id, &[0, 1, 2])?;
        Ok(guard)
    }
}

impl Drop for DefaultMicrophone {
    fn drop(&mut self) {
        restore();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ep(name: &str) -> Endpoint {
        Endpoint {
            id: name.to_string(),
            name: name.to_string(),
        }
    }

    #[test]
    fn pairs_cables_by_name() {
        let render = [
            ep("Alto-falantes (USB Headset)"),
            ep("CABLE Input (VB-Audio Virtual Cable)"),
            ep("CABLE-A Input (VB-Audio Cable A)"),
        ];
        let capture = [
            ep("Microfone (USB Headset)"),
            ep("CABLE-A Output (VB-Audio Cable A)"),
            ep("CABLE Output (VB-Audio Virtual Cable)"),
        ];
        let pairs = pair_cables(&render, &capture);
        assert_eq!(pairs.len(), 2);
        assert_eq!(
            pairs[0].capture.name,
            "CABLE Output (VB-Audio Virtual Cable)"
        );
        assert_eq!(pairs[1].capture.name, "CABLE-A Output (VB-Audio Cable A)");
        assert!(pairs.iter().all(|p| p.passthrough));
    }

    #[test]
    fn the_state_file_is_held_while_a_switch_is_in_force() {
        let dir =
            std::env::temp_dir().join(format!("voice-isolator-winmic-{}", std::process::id()));
        std::env::set_var("VOICE_ISOLATOR_CACHE", &dir);
        save_state(&Record {
            previous: vec![Some("endpoint-a".into()), None, Some("endpoint-c".into())],
            cable: Some("cable-x".into()),
        })
        .unwrap();
        // what another session would do: it can neither read the record
        // (so it does not "recover") nor take the switch over
        assert!(std::fs::read_to_string(state_file()).is_err());
        assert!(std::fs::OpenOptions::new()
            .write(true)
            .open(state_file())
            .is_err());
        // released, the record is there for the next run
        drop(STATE_LOCK.lock().unwrap().take());
        assert_eq!(
            std::fs::read_to_string(state_file()).unwrap(),
            "0\tendpoint-a\n2\tendpoint-c\ncable\tcable-x\n"
        );
        let _ = std::fs::remove_dir_all(&dir);
        std::env::remove_var("VOICE_ISOLATOR_CACHE");
    }

    fn record(previous: [Option<&str>; 3]) -> Record {
        Record {
            previous: previous.iter().map(|p| p.map(String::from)).collect(),
            cable: Some("cable".into()),
        }
    }

    fn ids(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn recovery_is_decided_role_by_role() {
        let r = record([Some("headset"), Some("headset"), Some("usb")]);
        let on_cable = vec![Some("cable".to_string()); 3];
        let cables = ids(&["cable"]);
        // every microphone is there: all three roles go back
        assert_eq!(
            plan_recovery(&r, &on_cable, &ids(&["cable", "headset", "usb"]), &cables),
            vec![
                Recovery::Restore("headset".into()),
                Recovery::Restore("headset".into()),
                Recovery::Restore("usb".into())
            ]
        );
        // the headset is not connected yet: those roles wait, and the record must stay
        assert_eq!(
            plan_recovery(&r, &on_cable, &ids(&["cable", "usb"]), &cables),
            vec![
                Recovery::Wait,
                Recovery::Wait,
                Recovery::Restore("usb".into())
            ]
        );
        // the user chose a microphone by hand since: nothing to undo for that role
        let by_hand = vec![Some("other".to_string()), Some("cable".to_string()), None];
        assert_eq!(
            plan_recovery(
                &r,
                &by_hand,
                &ids(&["cable", "headset", "usb", "other"]),
                &cables
            ),
            vec![
                Recovery::Settled,
                Recovery::Restore("headset".into()),
                Recovery::Settled
            ]
        );
        // a role that had no default before the switch has nothing to go back to
        let none = record([None, Some("headset"), None]);
        assert_eq!(
            plan_recovery(&none, &on_cable, &ids(&["cable", "headset"]), &cables),
            vec![
                Recovery::Settled,
                Recovery::Restore("headset".into()),
                Recovery::Settled
            ]
        );
    }

    #[test]
    fn a_record_survives_its_file() {
        let r = record([Some("headset"), None, Some("usb")]);
        assert_eq!(Record::parse(&r.format()), r);
        // a record written before the cable was noted still parses
        assert_eq!(Record::parse("0\theadset\n").cable, None);
    }

    #[test]
    fn the_end_of_the_windows_session_is_heard() {
        use windows::Win32::UI::WindowsAndMessaging::SendMessageW;
        watch_session_end();
        // the window is created on its own thread: wait for it. It is this
        // process's own, by its handle: a search by class finds the window of
        // a copy of the program that is running, and would end its session
        let mut window = 0;
        for _ in 0..200 {
            window = SESSION_END_WINDOW.load(std::sync::atomic::Ordering::Relaxed);
            if window != 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_ne!(window, 0, "the session-end window was not created");
        let window = HWND(window as *mut std::ffi::c_void);
        let before = SESSION_ENDS.load(std::sync::atomic::Ordering::Relaxed);
        // SAFETY: sends the messages Windows sends at sign-out to our own window.
        unsafe {
            // the query is agreed to and restores nothing: a shutdown can still be cancelled
            assert_eq!(
                SendMessageW(window, WM_QUERYENDSESSION, WPARAM(0), LPARAM(0)).0,
                1
            );
            // a cancelled end of session (wParam false) is ignored
            SendMessageW(window, WM_ENDSESSION, WPARAM(0), LPARAM(0));
            assert_eq!(
                SESSION_ENDS.load(std::sync::atomic::Ordering::Relaxed),
                before
            );
            // the real one runs the restore (a no-op here: no switch is in force)
            SendMessageW(window, WM_ENDSESSION, WPARAM(1), LPARAM(0));
        }
        assert_eq!(
            SESSION_ENDS.load(std::sync::atomic::Ordering::Relaxed),
            before + 1
        );
        // none of that was a request to close
        assert!(!close_asked());
        // SAFETY: as above, to our own window.
        unsafe {
            // a WM_CLOSE is one, and the window stays
            SendMessageW(window, WM_CLOSE, WPARAM(0), LPARAM(0));
            assert!(close_asked() && !close_asked());
            // so is the Restart Manager's end of session, after its query
            assert_eq!(
                SendMessageW(
                    window,
                    WM_QUERYENDSESSION,
                    WPARAM(0),
                    LPARAM(ENDSESSION_CLOSEAPP as isize)
                )
                .0,
                1
            );
            SendMessageW(
                window,
                WM_ENDSESSION,
                WPARAM(1),
                LPARAM(ENDSESSION_CLOSEAPP as isize),
            );
        }
        assert!(close_asked());
        assert_eq!(
            SESSION_ENDS.load(std::sync::atomic::Ordering::Relaxed),
            before + 2
        );
    }

    #[test]
    fn voicemeeter_is_a_mixer_not_a_cable() {
        let render = [
            ep("VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)"),
            ep("VoiceMeeter Aux Input (VB-Audio VoiceMeeter AUX VAIO)"),
        ];
        let capture = [
            ep("VoiceMeeter Output (VB-Audio VoiceMeeter VAIO)"),
            ep("VoiceMeeter Aux Output (VB-Audio VoiceMeeter AUX VAIO)"),
        ];
        let pairs = pair_cables(&render, &capture);
        assert_eq!(pairs.len(), 2);
        assert!(pairs.iter().all(|p| !p.passthrough));
    }
}
