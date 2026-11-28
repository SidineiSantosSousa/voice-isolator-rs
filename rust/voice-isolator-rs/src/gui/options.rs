//! The window's options: how it behaves as a program that stays running,
//! apart from what a session is (those choices are the main panel's).
//!
//! Each is one `key=value` line of `gui-settings.txt`. A file written by an
//! older version has none of them and loads with the defaults; a key this
//! version does not know is skipped by the reader.

/// What a global hotkey does, in the order of `Options::hotkeys`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotkeyAction {
    /// Start the session, or end it.
    Toggle,
    Mute,
    Bypass,
}

impl HotkeyAction {
    pub const ALL: [HotkeyAction; 3] = [
        HotkeyAction::Toggle,
        HotkeyAction::Mute,
        HotkeyAction::Bypass,
    ];
}

/// Why a hotkey is not in force.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotkeyError {
    /// The text is not a key combination.
    Invalid,
    /// Windows refused it: another program has it.
    Taken,
}

/// The options of the window as a program that stays running.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// The close button hides the window and the program stays in the tray
    /// (the default); otherwise it quits.
    pub close_to_tray: bool,
    /// Minimizing hides the window too, instead of leaving a taskbar button.
    pub minimize_to_tray: bool,
    /// The notice "still running in the tray" was shown once already.
    pub tray_notice_shown: bool,
    /// Start with Windows. What Windows will do is in the registry, and the
    /// window shows that; this records that it was asked for, so that the
    /// registry is corrected when the program has moved.
    pub start_with_windows: bool,
    /// When started with Windows, open in the tray only.
    pub start_minimized: bool,
    /// Start the session, with the saved choices, as the program opens.
    pub auto_start: bool,
    /// Start a session again when it falls (a device unplugged, the
    /// computer back from sleep, the GPU lost).
    pub auto_restart: bool,
    /// A Windows notification when the session falls, cannot start, comes
    /// back, or the processor does not keep up.
    pub notify_errors: bool,
    /// The global hotkeys, as text ("Ctrl+Alt+M"), in the order of
    /// `HotkeyAction::ALL`; empty for none, which is the default.
    pub hotkeys: [String; 3],
    /// How much of what the model removes stays removed, 0 to 1: at 1, the
    /// default, the output is the voice alone, as it always was.
    pub intensity: f32,
    /// Run the process at a high priority, so that other programs' work
    /// delays the audio less.
    pub high_priority: bool,
    /// Where the window was and how large, in points: x, y, width, height.
    pub window: Option<[f32; 4]>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            close_to_tray: true,
            minimize_to_tray: false,
            tray_notice_shown: false,
            start_with_windows: false,
            start_minimized: true,
            auto_start: false,
            auto_restart: true,
            notify_errors: true,
            hotkeys: Default::default(),
            intensity: 1.0,
            high_priority: false,
            window: None,
        }
    }
}

/// "x,y,width,height" as four numbers, when it is that and a size a window
/// can have.
fn rectangle(text: &str) -> Option<[f32; 4]> {
    let numbers: Vec<f32> = text
        .split(',')
        .map(|n| n.trim().parse())
        .collect::<Result<_, _>>()
        .ok()?;
    let rect: [f32; 4] = numbers.try_into().ok()?;
    (rect.iter().all(|v| v.is_finite()) && rect[2] >= 100.0 && rect[3] >= 100.0).then_some(rect)
}

/// The keys of the settings file for the hotkeys, in the same order.
const HOTKEY_KEYS: [&str; 3] = ["hotkey_toggle", "hotkey_mute", "hotkey_bypass"];

fn flag(value: &str) -> bool {
    value == "1"
}

impl Options {
    /// Takes one line of the settings file; false when the key is not an
    /// option's.
    pub fn read(&mut self, key: &str, value: &str) -> bool {
        match key {
            "close_to_tray" => self.close_to_tray = flag(value),
            "minimize_to_tray" => self.minimize_to_tray = flag(value),
            "tray_notice_shown" => self.tray_notice_shown = flag(value),
            "start_with_windows" => self.start_with_windows = flag(value),
            "start_minimized" => self.start_minimized = flag(value),
            "auto_start" => self.auto_start = flag(value),
            "auto_restart" => self.auto_restart = flag(value),
            "notify_errors" => self.notify_errors = flag(value),
            "intensity" => self.intensity = value.parse().map_or(1.0, |v: f32| v.clamp(0.0, 1.0)),
            "high_priority" => self.high_priority = flag(value),
            "window" => self.window = rectangle(value),
            other => match HOTKEY_KEYS.iter().position(|k| *k == other) {
                Some(i) => self.hotkeys[i] = value.trim().to_string(),
                None => return false,
            },
        }
        true
    }

    /// The options as lines of the settings file.
    pub fn lines(&self) -> String {
        let hotkeys: String = HOTKEY_KEYS
            .iter()
            .zip(&self.hotkeys)
            .map(|(key, value)| format!("{key}={value}\n"))
            .collect();
        let window = match self.window {
            Some([x, y, w, h]) => format!("window={x:.0},{y:.0},{w:.0},{h:.0}\n"),
            None => String::new(),
        };
        format!(
            "close_to_tray={}\nminimize_to_tray={}\ntray_notice_shown={}\n\
             start_with_windows={}\nstart_minimized={}\nauto_start={}\n\
             auto_restart={}\nnotify_errors={}\nintensity={:.2}\nhigh_priority={}\n\
             {hotkeys}{window}",
            u8::from(self.close_to_tray),
            u8::from(self.minimize_to_tray),
            u8::from(self.tray_notice_shown),
            u8::from(self.start_with_windows),
            u8::from(self.start_minimized),
            u8::from(self.auto_start),
            u8::from(self.auto_restart),
            u8::from(self.notify_errors),
            self.intensity,
            u8::from(self.high_priority),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_all(text: &str) -> Options {
        let mut o = Options::default();
        for line in text.lines() {
            if let Some((key, value)) = line.split_once('=') {
                o.read(key, value);
            }
        }
        o
    }

    #[test]
    fn options_come_back_as_they_were_written() {
        let changed = Options {
            close_to_tray: false,
            minimize_to_tray: true,
            tray_notice_shown: true,
            start_with_windows: true,
            start_minimized: false,
            auto_start: true,
            auto_restart: false,
            notify_errors: false,
            hotkeys: ["Ctrl+Alt+L".into(), String::new(), "F9".into()],
            intensity: 0.65,
            high_priority: true,
            window: Some([120.0, -40.0, 700.0, 520.0]),
        };
        assert_eq!(read_all(&changed.lines()), changed);
        assert_eq!(read_all(&Options::default().lines()), Options::default());
    }

    #[test]
    fn a_file_without_them_gives_the_defaults() {
        // what 1.1.0 wrote, and a key from some later version
        let old = "input=\noutput=Speakers\nprocessor=rocm:1\nas_microphone=1\nlookahead=0\n\
                   gpu_use=balanced\nengine=dtln\nlanguage=pt\nfrom_the_future=7\n";
        assert_eq!(read_all(old), Options::default());
        let o = Options::default();
        assert!(o.close_to_tray && !o.minimize_to_tray && !o.tray_notice_shown);
        assert!(!o.start_with_windows && o.start_minimized && !o.auto_start);
        assert!(o.auto_restart && o.notify_errors);
        assert!(o.hotkeys.iter().all(String::is_empty));
        assert_eq!(o.intensity, 1.0);
        // a value that is not a number, or out of range, is the nearest sense
        assert_eq!(read_all("intensity=abc\n").intensity, 1.0);
        assert_eq!(read_all("intensity=7\n").intensity, 1.0);
        assert_eq!(read_all("intensity=-1\n").intensity, 0.0);
        assert!(!o.high_priority && o.window.is_none());
        // a place that is not four numbers, or not a window's size, is none
        assert_eq!(
            read_all("window=10,20,640,480\n").window,
            Some([10.0, 20.0, 640.0, 480.0])
        );
        assert_eq!(read_all("window=10,20,640\n").window, None);
        assert_eq!(read_all("window=a,b,c,d\n").window, None);
        assert_eq!(read_all("window=0,0,5,5\n").window, None);
    }
}
