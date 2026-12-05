//! Fonts for names in other scripts.
//!
//! The window's own fonts (egui's) have Latin, Greek and Cyrillic letters,
//! but no Japanese, Chinese or Korean ones: a file named in Japanese showed
//! as empty boxes in the Files page. Windows has fonts for them; one is
//! added, as a fallback after the window's own, the first time a name
//! needs it, and not before: they are 10 to 20 MB each, and the program
//! stays open all day in the tray.

use eframe::egui;

/// A script the window's own fonts lack, and the Windows fonts that have it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Script {
    /// Kana and the Han characters: Microsoft YaHei (Windows 7 and later),
    /// which has the kana, the Simplified and the Traditional characters;
    /// then Yu Gothic or MS Gothic for the Japanese characters it lacks.
    Cjk,
    /// Hangul: Malgun Gothic.
    Hangul,
}

impl Script {
    /// The fonts added for it, in the order a character is looked for in
    /// them: each is the first of its files found. (file, index in a
    /// collection.)
    fn fonts(self) -> &'static [&'static [(&'static str, u32)]] {
        match self {
            // YaHei first: drawn beside the window's letters, it has their
            // size and baseline, as Malgun Gothic has; Yu Gothic's characters
            // come out smaller and higher, a line of two fonts uneven
            // (and light weights first: the window's own letters are light)
            Script::Cjk => &[
                &[("msyhl.ttc", 0), ("msyh.ttc", 0)],
                &[("YuGothL.ttc", 0), ("YuGothR.ttc", 0), ("msgothic.ttc", 0)],
            ],
            Script::Hangul => &[&[("malgunsl.ttf", 0), ("malgun.ttf", 0)]],
        }
    }

    /// How far down its characters are moved, in ems, to stand on the line
    /// of the window's letters. Measured in the window, beside an "H":
    /// YaHei needs nothing, Malgun Gothic stands 0.1 em low without it,
    /// Yu Gothic and MS Gothic high.
    fn lowered(self, slot: usize) -> f32 {
        match (self, slot) {
            (Script::Cjk, 0) => 0.0,
            (Script::Cjk, _) => 0.12,
            (Script::Hangul, _) => -0.10,
        }
    }

    fn key(self, slot: usize) -> String {
        let name = match self {
            Script::Cjk => "cjk",
            Script::Hangul => "hangul",
        };
        format!("system-{name}-{slot}")
    }
}

/// The script a character needs, if the window's own fonts lack it.
fn script_of(c: char) -> Option<Script> {
    match c as u32 {
        0x1100..=0x11FF | 0x3130..=0x318F | 0xA960..=0xA97F | 0xAC00..=0xD7FF => {
            Some(Script::Hangul)
        }
        // CJK punctuation, kana, Han, compatibility and full-width forms
        0x2E80..=0x9FFF | 0xF900..=0xFAFF | 0xFE30..=0xFE4F | 0xFF00..=0xFFEF => Some(Script::Cjk),
        0x20000..=0x3FFFF => Some(Script::Cjk),
        _ => None,
    }
}

/// The scripts a text needs that the window's own fonts lack.
pub fn needed(text: &str) -> Vec<Script> {
    let mut out = vec![];
    for script in text.chars().filter_map(script_of) {
        if !out.contains(&script) {
            out.push(script);
        }
    }
    out
}

/// The fonts added so far, and the means to add more.
#[derive(Default)]
pub struct Fallbacks {
    /// The scripts asked for, found or not: each is looked for once.
    asked: Vec<Script>,
    /// The fonts read, by key: read once and kept for the life of the
    /// program, as egui keeps them, so never twice in memory.
    /// (key, bytes, index in a collection, ems moved down.)
    loaded: Vec<(String, &'static [u8], u32, f32)>,
    /// The jobs whose names were looked at: ids below this one.
    pub checked: usize,
}

impl Fallbacks {
    /// Makes sure the window can draw `texts`: a script none of its fonts
    /// has gets a Windows font, and the window's fonts are set again.
    pub fn cover<'a>(&mut self, ctx: &egui::Context, texts: impl IntoIterator<Item = &'a str>) {
        let mut wanted = vec![];
        for text in texts {
            for script in needed(text) {
                if !self.asked.contains(&script) && !wanted.contains(&script) {
                    wanted.push(script);
                }
            }
        }
        if wanted.is_empty() {
            return;
        }
        let mut added = false;
        for script in wanted {
            self.asked.push(script);
            for (slot, files) in script.fonts().iter().enumerate() {
                if let Some((bytes, index)) = read_font(files) {
                    self.loaded.push((
                        script.key(slot),
                        Box::leak(bytes.into_boxed_slice()),
                        index,
                        script.lowered(slot),
                    ));
                    added = true;
                }
            }
        }
        if added {
            ctx.set_fonts(self.definitions());
        }
    }

    fn definitions(&self) -> egui::FontDefinitions {
        let mut fonts = egui::FontDefinitions::default();
        for (key, bytes, index, lowered) in &self.loaded {
            let mut data = egui::FontData::from_static(bytes);
            data.index = *index;
            data.tweak.y_offset_factor = *lowered;
            fonts.font_data.insert(key.clone(), data);
            // after the window's letters and emoji: only what they lack comes
            // from it. Before its icon font, though, which has full-width
            // letters and digits ("ＡＢＣ") of its own, heavy and small
            // beside the kana of a name
            for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                let list = fonts.families.entry(family).or_default();
                let at = list
                    .iter()
                    .position(|name| name == "emoji-icon-font")
                    .unwrap_or(list.len());
                list.insert(at, key.clone());
            }
        }
        fonts
    }
}

/// The first of these fonts that is in the system's fonts folder.
fn read_font(files: &[(&str, u32)]) -> Option<(Vec<u8>, u32)> {
    let dir = std::env::var_os("WINDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("C:\\Windows"))
        .join("Fonts");
    files
        .iter()
        .find_map(|(file, index)| std::fs::read(dir.join(file)).ok().map(|b| (b, *index)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The window's icon font has full-width letters of its own ("ＡＢＣ"),
    /// heavy beside the kana of a name: a system font is asked first.
    #[test]
    fn a_system_font_is_asked_before_the_icon_font() {
        let mut fallbacks = Fallbacks::default();
        fallbacks.loaded.push((Script::Cjk.key(0), &[], 0, 0.0));
        fallbacks.loaded.push((Script::Hangul.key(0), &[], 0, -0.1));
        let fonts = fallbacks.definitions();
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            let list = &fonts.families[&family];
            let at = |name: &str| list.iter().position(|n| n == name).unwrap();
            assert!(at("Ubuntu-Light") < at("system-cjk-0"), "{list:?}");
            assert!(at("NotoEmoji-Regular") < at("system-cjk-0"), "{list:?}");
            assert!(at("system-cjk-0") < at("system-hangul-0"), "{list:?}");
            assert!(at("system-hangul-0") < at("emoji-icon-font"), "{list:?}");
        }
    }

    #[test]
    fn a_name_says_which_fonts_it_needs() {
        assert!(needed("reunião de sexta.mp4").is_empty());
        assert!(needed("Встреча ΑΒΓ.wav").is_empty());
        assert_eq!(
            needed("こんにちは Rec (Take)【録音テスト】.mp3"),
            vec![Script::Cjk]
        );
        assert_eq!(
            needed("회의 녹음 会議.m4a"),
            vec![Script::Hangul, Script::Cjk]
        );
    }
}
