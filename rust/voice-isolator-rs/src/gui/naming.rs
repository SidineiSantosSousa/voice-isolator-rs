//! Which dropped or picked files the window takes, and where it writes what
//! it makes of them.
//!
//! The names are the command line's and the README's: `<stem>_clean.wav`
//! for the voice and `<stem>_clean_background.wav` for what was removed,
//! beside the source or in a folder that was chosen. A name that is taken
//! gets a number, ` (2)`, ` (3)` and so on, the same number for both files:
//! nothing that exists is ever overwritten.

use std::path::{Path, PathBuf};

/// The extensions of the files the window offers to isolate, lower case.
/// Containers that hold video too (mp4, mov, mkv, webm) are read for their
/// audio track.
/// They are what `audio::load_audio` decodes; a file of one of these kinds
/// can still hold a codec it does not (AC-3 in a film, for one), and says so
/// when it is read.
pub const EXTENSIONS: &[&str] = &[
    "wav", "flac", "mp3", "mp2", "ogg", "oga", "opus", "m4a", "m4b", "mp4", "m4v", "mov", "aac",
    "mkv", "mka", "webm", "weba", "aif", "aiff", "aifc", "caf",
];

/// The longest stem an output keeps of its source's, in UTF-16 units: 255,
/// the longest name Windows and most file systems take, less
/// "_clean_background (99999).wav".
const MAX_STEM: usize = 255 - 29;

/// Whether a path names a file of a kind the window takes, by its extension.
pub fn accepted(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// Whether a file is named as this program names what it writes: a folder
/// dropped again after a first run would otherwise have its results
/// cleaned once more.
pub fn is_output(path: &Path) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    // a copy being written, or left by a program that was killed meanwhile
    if stem.starts_with(".partial-") {
        return true;
    }
    // "<stem>_clean", "<stem>_clean_background", and either with " (n)"
    let base = match stem.rsplit_once(" (") {
        Some((base, n))
            if n.strip_suffix(')')
                .is_some_and(|n| n.parse::<u32>().is_ok()) =>
        {
            base
        }
        _ => stem,
    };
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        && (base.ends_with("_clean") || base.ends_with("_clean_background"))
}

/// The files to take from what was dropped or picked: the accepted files
/// themselves, and those directly inside a folder (not its subfolders, to
/// keep a dropped "Documents" from becoming thousands of jobs, nor results
/// of an earlier run, `is_output`), each once, in the order given.
pub fn collect(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = vec![];
    let mut push = |p: PathBuf| {
        if !found.contains(&p) {
            found.push(p);
        }
    };
    for path in paths {
        if path.is_dir() {
            let mut inside: Vec<PathBuf> = std::fs::read_dir(path)
                .map(|entries| {
                    entries
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| p.is_file() && accepted(p) && !is_output(p))
                        .collect()
                })
                .unwrap_or_default();
            inside.sort();
            inside.into_iter().for_each(&mut push);
        } else if accepted(path) {
            push(path.clone());
        }
    }
    found
}

/// What a source becomes: the voice, and the background when it is asked
/// for. `folder` is where to write them; `None` is beside the source.
/// `taken` says whether a path is already in use (a file there, or the
/// output of another job of the same batch).
pub fn outputs(
    source: &Path,
    folder: Option<&Path>,
    background: bool,
    taken: impl Fn(&Path) -> bool,
) -> (PathBuf, Option<PathBuf>) {
    let mut stem = source
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "audio".to_string());
    // a name is at most 255 UTF-16 units: a source whose own name just fits
    // must still give room for "_clean_background (n).wav"
    while stem.encode_utf16().count() > MAX_STEM {
        stem.pop();
    }
    let dir = folder
        .map(Path::to_path_buf)
        .or_else(|| source.parent().map(Path::to_path_buf))
        .unwrap_or_default();
    for n in 1.. {
        let suffix = if n == 1 {
            String::new()
        } else {
            format!(" ({n})")
        };
        let voice = dir.join(format!("{stem}_clean{suffix}.wav"));
        let rest = background.then(|| dir.join(format!("{stem}_clean_background{suffix}.wav")));
        // a source is never written over either: a file named like an
        // output may be the one being cleaned
        let free = |p: &Path| !taken(p) && p != source;
        if free(&voice) && rest.as_deref().is_none_or(free) {
            return (voice, rest);
        }
    }
    unreachable!("the numbers run out before the names do")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_and_video_files_are_taken_by_their_extension() {
        for name in [
            "a.wav", "b.MP4", "c.ogg", "voz.opus", "d.m4a", "e.WebM", "f.mkv", "g.mp3",
        ] {
            assert!(accepted(Path::new(name)), "{name}");
        }
        for name in ["a.txt", "b.png", "c", "d.wav.part", ".ogg"] {
            assert!(!accepted(Path::new(name)), "{name}");
        }
    }

    #[test]
    fn the_outputs_are_beside_the_source_and_never_overwrite() {
        let src = Path::new("C:/Gravações/reunião.mp4");
        let none = |_: &Path| false;
        assert_eq!(
            outputs(src, None, true, none),
            (
                PathBuf::from("C:/Gravações/reunião_clean.wav"),
                Some(PathBuf::from("C:/Gravações/reunião_clean_background.wav"))
            )
        );
        assert_eq!(outputs(src, None, false, none).1, None);

        // the voice's name is taken: both move to the same number
        let first = |p: &Path| p.ends_with("reunião_clean.wav");
        assert_eq!(
            outputs(src, None, true, first),
            (
                PathBuf::from("C:/Gravações/reunião_clean (2).wav"),
                Some(PathBuf::from(
                    "C:/Gravações/reunião_clean_background (2).wav"
                ))
            )
        );
        // only the background's is taken: the pair moves too
        let bg = |p: &Path| p.ends_with("reunião_clean_background.wav");
        assert_eq!(
            outputs(src, None, true, bg).0,
            PathBuf::from("C:/Gravações/reunião_clean (2).wav")
        );
        // without a background, its name does not matter
        assert_eq!(
            outputs(src, None, false, bg).0,
            PathBuf::from("C:/Gravações/reunião_clean.wav")
        );
        // in a chosen folder
        assert_eq!(
            outputs(src, Some(Path::new("D:/saída")), false, none).0,
            PathBuf::from("D:/saída/reunião_clean.wav")
        );
    }

    #[test]
    fn a_source_named_like_an_output_is_not_written_over() {
        let src = Path::new("C:/a/x_clean.wav");
        // x_clean.wav makes x_clean_clean.wav, not itself; and a source that
        // is exactly the would-be output is skipped
        assert_eq!(
            outputs(src, None, false, |_| false).0,
            PathBuf::from("C:/a/x_clean_clean.wav")
        );
        let src = Path::new("C:/a/x_clean_clean.wav");
        let same_dir = outputs(Path::new("C:/a/x_clean.wav"), None, false, |p| p == src).0;
        assert_eq!(same_dir, PathBuf::from("C:/a/x_clean_clean (2).wav"));
    }

    #[test]
    fn a_long_name_is_cut_so_that_both_outputs_fit() {
        let stem: String = "ã".repeat(250);
        let src = PathBuf::from(format!("C:/v/{stem}.mp4"));
        let (voice, background) = outputs(&src, None, true, |_| false);
        for out in [voice, background.unwrap()] {
            let name = out.file_name().unwrap().to_string_lossy().into_owned();
            assert!(name.encode_utf16().count() <= 255, "{}", name.len());
            assert!(name.starts_with(&"ã".repeat(MAX_STEM)));
        }
        // a short name is kept whole
        let (voice, _) = outputs(Path::new("C:/v/a.mp4"), None, false, |_| false);
        assert_eq!(voice, PathBuf::from("C:/v/a_clean.wav"));
    }

    #[test]
    fn the_results_of_an_earlier_run_are_known_by_their_names() {
        for name in [
            ".partial-0a1b2c3d.wav",
            "a_clean.wav",
            "a_clean (2).wav",
            "a b_clean_background.wav",
            "a_clean_background (12).WAV",
        ] {
            assert!(is_output(Path::new(name)), "{name}");
        }
        for name in [
            "a.wav",
            "a_clean.mp4",
            "a_cleaner.wav",
            "clean.wav",
            "a_clean (x).wav",
            "a_clean (2) copy.wav",
        ] {
            assert!(!is_output(Path::new(name)), "{name}");
        }
    }

    #[test]
    fn a_folder_gives_its_audio_files_once_and_in_order() {
        let dir = std::env::temp_dir().join(format!("vi-gui-collect-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        for name in [
            "b.mp4",
            "a.ogg",
            "notes.txt",
            "sub/c.wav",
            "b_clean.wav",
            "a_clean (2).wav",
        ] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        let loose = dir.join("a.ogg");
        let found = collect(&[dir.clone(), loose.clone(), dir.join("notes.txt")]);
        assert_eq!(found, vec![dir.join("a.ogg"), dir.join("b.mp4")]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
