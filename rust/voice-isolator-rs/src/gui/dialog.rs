//! The "open files" and "choose folder" dialogs of the Files page.
//!
//! Each is shown from a thread of its own, so that the window goes on
//! drawing (the progress of files already running) while it is open, and
//! answers through a channel the page reads as it draws. A new thread every
//! time, never one of a pool: rfd makes it a COM single-threaded apartment,
//! and on a thread already in the other kind it shows nothing and answers
//! as if the dialog had been closed. No `unsafe` here: rfd makes the COM
//! calls, and the parent window comes from eframe's `Frame`, set once on a
//! template the window keeps (`Gui::dialog_parent`).

use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};

use super::naming;

/// Runs `show` on a thread of its own; its answer comes through the channel.
/// If the thread cannot start, the channel is closed and reads as "nothing".
fn spawn<T: Send + 'static>(show: impl FnOnce() -> T + Send + 'static) -> Receiver<T> {
    let (tx, rx) = channel();
    let _ = std::thread::Builder::new()
        .name("file dialog".into())
        .spawn(move || {
            let _ = tx.send(show());
        });
    rx
}

/// The dialog, opening in `start` if it is a folder. Called on the dialog's
/// thread: asking a network folder that is gone whether it is a folder can
/// take a long while, and the window must not wait for it.
fn base(template: Option<rfd::FileDialog>, title: &str, start: Option<&Path>) -> rfd::FileDialog {
    let mut dialog = template.unwrap_or_default().set_title(title);
    if let Some(dir) = start.filter(|dir| dir.is_dir()) {
        dialog = dialog.set_directory(dir);
    }
    dialog
}

/// "Open files": several audio or video files. `filter` names the kinds the
/// page takes; the answer holds only files that exist (a name typed by hand
/// in the dialog may not), and is empty when the dialog was closed.
pub fn pick_files(
    template: Option<rfd::FileDialog>,
    title: &str,
    filter: &str,
    everything: &str,
    start: Option<&Path>,
) -> Receiver<Vec<PathBuf>> {
    let (title, filter, everything) = (
        title.to_string(),
        filter.to_string(),
        everything.to_string(),
    );
    let start = start.map(Path::to_path_buf);
    spawn(move || {
        let dialog = base(template, &title, start.as_deref())
            .add_filter(&filter, naming::EXTENSIONS)
            .add_filter(&everything, &["*"]);
        let mut files = dialog.pick_files().unwrap_or_default();
        files.retain(|f| f.is_file());
        files
    })
}

/// "Choose folder": where the results go. `None` when it was closed.
pub fn pick_folder(
    template: Option<rfd::FileDialog>,
    title: &str,
    start: Option<&Path>,
) -> Receiver<Option<PathBuf>> {
    let title = title.to_string();
    let start = start.map(Path::to_path_buf);
    spawn(move || base(template, &title, start.as_deref()).pick_folder())
}
