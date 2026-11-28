//! A log in a file, for what happens when nobody is looking: a start at
//! sign-in with the window hidden, a session that fell at night.
//!
//! It is in the cache folder, beside the settings, and is kept small: when
//! it passes `LIMIT` it becomes `.log.1`, replacing the one before, and a
//! new file is started.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use voice_isolator::registry;

/// The size at which the file is put aside.
pub const LIMIT: u64 = 256 * 1024;

/// The folder the log is in.
pub fn folder() -> PathBuf {
    registry::cache_dir()
}

fn file() -> PathBuf {
    folder().join("voice-isolate-gui.log")
}

/// The date and time of `seconds` since 1970, in UTC, as text.
fn stamp(seconds: u64) -> String {
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    // the civil date of a day count (Howard Hinnant's algorithm)
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}Z",
        rest / 3_600,
        rest % 3_600 / 60,
        rest % 60
    )
}

/// Adds a line to the log at `path`, putting the file aside first when it
/// has grown past `limit`.
fn append(path: &Path, limit: u64, seconds: u64, line: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    if std::fs::metadata(path).is_ok_and(|m| m.len() >= limit) {
        let mut aside = path.as_os_str().to_owned();
        aside.push(".1");
        let _ = std::fs::remove_file(&aside);
        std::fs::rename(path, &aside)?;
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(file, "{} {line}", stamp(seconds))
}

/// Adds a line to the program's log. A test writes none, and a failure to
/// write is nobody's problem.
pub fn write(line: &str) {
    if cfg!(test) {
        return;
    }
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let _ = append(&file(), LIMIT, seconds, line);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_time_is_written_as_a_date() {
        assert_eq!(stamp(0), "1970-01-01 00:00:00Z");
        assert_eq!(stamp(951_782_400), "2000-02-29 00:00:00Z");
        assert_eq!(stamp(1_795_885_402), "2026-11-28 17:03:22Z");
        assert_eq!(stamp(1_798_761_599), "2026-12-31 23:59:59Z");
    }

    #[test]
    fn the_file_is_put_aside_when_it_has_grown() {
        let dir = std::env::temp_dir().join(format!("vi-gui-log-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("nested").join("x.log");
        let aside = dir.join("nested").join("x.log.1");

        append(&path, 60, 0, "first").unwrap();
        append(&path, 60, 1, "second").unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "1970-01-01 00:00:00Z first\n1970-01-01 00:00:01Z second\n"
        );
        assert!(!aside.exists());
        // past the limit: what there was is kept beside it, once
        append(&path, 20, 2, "third").unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "1970-01-01 00:00:02Z third\n"
        );
        assert!(std::fs::read_to_string(&aside)
            .unwrap()
            .ends_with("second\n"));
        append(&path, 20, 3, "fourth").unwrap();
        assert_eq!(
            std::fs::read_to_string(&aside).unwrap(),
            "1970-01-01 00:00:02Z third\n"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
