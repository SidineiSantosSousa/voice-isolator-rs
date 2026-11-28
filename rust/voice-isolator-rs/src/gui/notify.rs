//! Windows notifications: a toast in the corner and in the notification
//! centre, under the program's own name.

use std::sync::Once;

use tauri_winrt_notification::Toast;
use winreg::enums::HKEY_CURRENT_USER;
use winreg::RegKey;

/// The identity the notifications are sent under. Windows shows a toast of
/// a program that is not a packaged app only when this is in the registry
/// with a name to show (`register`).
pub const APP_ID: &str = "VoiceIsolator.Gui";

/// The registry key, under the current user's, that names `APP_ID`.
pub fn app_id_key() -> String {
    format!("Software\\Classes\\AppUserModelId\\{APP_ID}")
}

/// Tells Windows the name to show beside the notifications, once.
fn register() {
    static DONE: Once = Once::new();
    DONE.call_once(|| {
        if let Ok((key, _)) = RegKey::predef(HKEY_CURRENT_USER).create_subkey(app_id_key()) {
            let _ = key.set_value("DisplayName", &"Voice Isolator");
        }
    });
}

/// Takes the name back out of the registry: the program is being removed.
pub fn unregister() {
    let _ = RegKey::predef(HKEY_CURRENT_USER).delete_subkey(app_id_key());
}

/// Shows a notification, without a sound: this is an audio program.
pub fn show(title: &str, text: &str) -> Result<(), String> {
    register();
    Toast::new(APP_ID)
        .title(title)
        .text1(text)
        .sound(None)
        .show()
        .map_err(|e| e.to_string())
}
