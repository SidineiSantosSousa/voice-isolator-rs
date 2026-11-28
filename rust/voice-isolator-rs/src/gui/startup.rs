//! "Start with Windows": the program's value under the user's `Run` key.
//!
//! What to write is decided here, in functions that touch nothing; the
//! registry itself is in `registry`, which the tests never call.

/// The name of the value under `Run`, and under `StartupApproved\Run`.
pub const VALUE: &str = "VoiceIsolator";

/// The command of the `Run` value: the program, in quotes because its path
/// has spaces, and for the tray when asked.
pub fn command_line(exe: &str, minimized: bool) -> String {
    if minimized {
        format!("\"{exe}\" --minimized")
    } else {
        format!("\"{exe}\"")
    }
}

/// Whether Windows will run the value. Settings > Apps > Startup turns an
/// item off without removing it, with a value of the same name under
/// `StartupApproved\Run` whose first byte is odd; no such value, or an even
/// first byte, is "on".
pub fn approved(flag: Option<&[u8]>) -> bool {
    flag.and_then(|bytes| bytes.first())
        .is_none_or(|first| first % 2 == 0)
}

/// The command to write as the program opens, if any: the option is on and
/// the value is there, but it names another path (the program was moved or
/// updated elsewhere) or another way of starting. A value that is not there
/// is not put back: someone removed it.
pub fn repair(wanted: bool, expected: &str, current: Option<&str>) -> Option<String> {
    match current {
        Some(found) if wanted && found != expected => Some(expected.to_string()),
        _ => None,
    }
}

/// The registry side. Everything is under the current user's key, so it
/// needs no elevation.
#[cfg(windows)]
pub mod registry {
    use winreg::enums::{HKEY_CURRENT_USER, KEY_SET_VALUE};
    use winreg::RegKey;

    use super::VALUE;

    /// The name of the value: `VALUE`, or what `VOICE_ISOLATOR_RUN_VALUE`
    /// says for a copy under test, which must not take the place of the
    /// installed one.
    fn value() -> String {
        std::env::var("VOICE_ISOLATOR_RUN_VALUE").unwrap_or_else(|_| VALUE.to_string())
    }

    const RUN: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
    const APPROVED: &str =
        r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run";

    /// The command Windows runs at sign-in, if the value is there.
    pub fn command() -> Option<String> {
        RegKey::predef(HKEY_CURRENT_USER)
            .open_subkey(RUN)
            .ok()?
            .get_value::<String, _>(value())
            .ok()
    }

    /// Whether the program will start with Windows: the value is there and
    /// was not turned off in Settings.
    pub fn enabled() -> bool {
        let flag = RegKey::predef(HKEY_CURRENT_USER)
            .open_subkey(APPROVED)
            .ok()
            .and_then(|key| key.get_raw_value(value()).ok())
            .map(|value| value.bytes);
        command().is_some() && super::approved(flag.as_deref())
    }

    /// Writes the command, and nothing else: an item turned off in Settings
    /// stays off.
    pub fn write_command(command: &str) {
        if let Ok((key, _)) = RegKey::predef(HKEY_CURRENT_USER).create_subkey(RUN) {
            let _ = key.set_value(value(), &command);
        }
    }

    /// Turns starting with Windows on: the command, and no "off" from Settings.
    pub fn turn_on(command: &str) {
        write_command(command);
        if let Ok(key) =
            RegKey::predef(HKEY_CURRENT_USER).open_subkey_with_flags(APPROVED, KEY_SET_VALUE)
        {
            let _ = key.delete_value(value());
        }
    }

    /// Removes the value: what the program created, and only that.
    pub fn turn_off() {
        if let Ok(key) =
            RegKey::predef(HKEY_CURRENT_USER).open_subkey_with_flags(RUN, KEY_SET_VALUE)
        {
            let _ = key.delete_value(value());
        }
    }
}

/// Where there is no such thing, nothing is registered and nothing is written.
#[cfg(not(windows))]
pub mod registry {
    pub fn command() -> Option<String> {
        None
    }

    pub fn enabled() -> bool {
        false
    }

    pub fn write_command(_command: &str) {}

    pub fn turn_on(_command: &str) {}

    pub fn turn_off() {}
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXE: &str =
        r"C:\Users\Someone Else\AppData\Local\Programs\Voice Isolator\voice-isolate-gui.exe";

    #[test]
    fn the_run_value_quotes_the_path_and_asks_for_the_tray() {
        assert_eq!(
            command_line(EXE, true),
            "\"C:\\Users\\Someone Else\\AppData\\Local\\Programs\\Voice Isolator\\voice-isolate-gui.exe\" --minimized"
        );
        assert_eq!(command_line(EXE, false), format!("\"{EXE}\""));
    }

    #[test]
    fn the_value_is_rewritten_only_when_it_is_there_and_stale() {
        let expected = command_line(EXE, true);
        // as it should be, or the option off: nothing
        assert_eq!(repair(true, &expected, Some(&expected)), None);
        assert_eq!(repair(false, &expected, Some("\"C:\\old\\app.exe\"")), None);
        // removed by someone: not put back
        assert_eq!(repair(true, &expected, None), None);
        // the program moved, or the tray option changed
        assert_eq!(
            repair(
                true,
                &expected,
                Some("\"C:\\old\\voice-isolate-gui.exe\" --minimized")
            ),
            Some(expected.clone())
        );
        assert_eq!(
            repair(true, &expected, Some(&command_line(EXE, false))),
            Some(expected)
        );
    }

    #[test]
    fn settings_can_turn_the_item_off_without_removing_it() {
        assert!(approved(None));
        assert!(approved(Some(&[2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])));
        assert!(approved(Some(&[6, 0, 0, 0])));
        assert!(!approved(Some(&[
            3, 0, 0, 0, 0x10, 0x20, 0x30, 0x40, 0, 0, 0, 0
        ])));
        assert!(!approved(Some(&[7])));
        assert!(approved(Some(&[])));
    }
}
