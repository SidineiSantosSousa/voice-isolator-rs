//! Named model registry (`registry.py`): release names, Hub locations and
//! checksums. Downloads go straight to the Hugging Face resolve URL and land
//! in a cache folder (`VOICE_ISOLATOR_CACHE`, else the user's cache dir).

use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};

pub struct Entry {
    pub name: &'static str,
    pub repo_id: &'static str,
    pub filename: &'static str,
    pub sha256: &'static str,
    pub revision: &'static str,
    pub description: &'static str,
}

pub const MODELS: &[Entry] = &[
    Entry {
        name: "voice-isolator-v1",
        repo_id: "inworld/voice-isolator",
        filename: "denoiser.safetensors",
        sha256: "647335a6aeb4dc706b895532c209d51e0e84a4849d17b339f00d4392a050ae53",
        revision: "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970",
        description: "Voice Isolator v1 for recorded audio, 48 kHz: offline only, keeps the foreground voice, 8 s chunks overlapping by 2 s.",
    },
    Entry {
        name: "voice-isolator-v1-realtime",
        repo_id: "inworld/voice-isolator",
        filename: "denoiser_realtime.safetensors",
        sha256: "76598f05523c0669e76562a8b2f31c9d395fca316e80c907ee11775e7497ae0f",
        revision: "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970",
        description: "Voice Isolator v1 for live audio, 48 kHz: streaming only, keeps the foreground voice, look-ahead 0, 20 or 40 ms.",
    },
];

pub const PINNED: &[Entry] = &[
    Entry {
        name: "voice-isolator-v0",
        repo_id: "inworld/voice-isolator",
        filename: "denoiser.safetensors",
        sha256: "647335a6aeb4dc706b895532c209d51e0e84a4849d17b339f00d4392a050ae53",
        revision: "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970",
        description: "The weights of the published v0 offline board row.",
    },
    Entry {
        name: "voice-isolator-v0-realtime",
        repo_id: "inworld/voice-isolator",
        filename: "denoiser_realtime.safetensors",
        sha256: "76598f05523c0669e76562a8b2f31c9d395fca316e80c907ee11775e7497ae0f",
        revision: "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970",
        description: "The weights of the published v0 realtime board row.",
    },
];

pub const HF_SCHEME: &str = "hf://";
pub const REPO_ID: &str = "inworld/voice-isolator";

pub fn mode_model(mode: &str) -> Result<&'static str> {
    match mode {
        "offline" => Ok("voice-isolator-v1"),
        "streaming" => Ok("voice-isolator-v1-realtime"),
        _ => bail!("mode must be one of (offline, streaming), got {mode:?}."),
    }
}

/// Splits `hf://<org>/<repo>/<file>[@<revision>]`.
pub fn parse_hf(spec: &str) -> Result<(String, String, Option<String>)> {
    let body = &spec[HF_SCHEME.len()..];
    let (body, revision) = match body.split_once('@') {
        Some((b, r)) => (b, Some(r.to_string()).filter(|r| !r.is_empty())),
        None => (body, None),
    };
    let parts: Vec<&str> = body.split('/').collect();
    if parts.len() < 3 || parts.iter().any(|p| p.is_empty()) {
        bail!("'{spec}' must look like hf://<org>/<repo>/<file>[@<revision>].");
    }
    Ok((parts[..2].join("/"), parts[2..].join("/"), revision))
}

pub fn sha256_file(path: &str) -> Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 24];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

pub fn cache_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("VOICE_ISOLATOR_CACHE") {
        return PathBuf::from(p);
    }
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from))
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("voice-isolator-rs")
}

/// A temporary download older than this belongs to no live process.
const STALE_PARTIAL: std::time::Duration = std::time::Duration::from_secs(24 * 3600);

/// Removes the temporary files of downloads that were interrupted long ago
/// (a killed process leaves its own uniquely named one behind).
fn sweep_partials(dir: &std::path::Path, name: &str) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let file = entry.file_name().to_string_lossy().into_owned();
        let stale = entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > STALE_PARTIAL);
        if stale && file.starts_with(&format!("{name}.")) && file.ends_with(".partial") {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Fetches a Hub file into the cache and returns (its path, whether it was
/// downloaded now). The bytes go to a temporary name of this process's own
/// and are published by a rename only after they are complete and, when a
/// checksum is given, verified: workers starting together do not write over
/// each other, and a bad download never lands in the cache. A connection
/// that stops sending fails after 30 s, and `cancel`, when set, ends the
/// download between reads.
fn download(
    repo_id: &str,
    filename: &str,
    revision: &str,
    sha256: Option<&str>,
    cancel: Option<&AtomicBool>,
) -> Result<(String, bool)> {
    let dir = cache_dir().join(repo_id.replace('/', "--")).join(revision);
    let path = dir.join(filename);
    if path.is_file() {
        return Ok((path.to_string_lossy().into_owned(), false));
    }
    let url = format!("https://huggingface.co/{repo_id}/resolve/{revision}/{filename}");
    fetch(
        &url,
        &path,
        &format!("{repo_id}/{filename}"),
        sha256,
        cancel,
    )?;
    Ok((path.to_string_lossy().into_owned(), true))
}

/// Downloads `url` to `path`: written under another name, its checksum
/// verified, then renamed, so `path` only ever holds a whole, checked file.
fn fetch(
    url: &str,
    path: &std::path::Path,
    label: &str,
    sha256: Option<&str>,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    fetch_observed(url, path, label, sha256, cancel, &mut |_| {})
}

/// `fetch`, telling `arrived` the bytes of each read as they come.
pub fn fetch_observed(
    url: &str,
    path: &std::path::Path,
    label: &str,
    sha256: Option<&str>,
    cancel: Option<&AtomicBool>,
    arrived: &mut dyn FnMut(usize),
) -> Result<()> {
    let folder = path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(cache_dir);
    std::fs::create_dir_all(&folder)?;
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    sweep_partials(&folder, &name);
    eprintln!("downloading {url}");
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let tmp = path.with_file_name(format!("{name}.{}.{nanos:08x}.partial", std::process::id()));
    let fetched = (|| -> Result<()> {
        // a per-read limit, not one for the whole transfer of a large file
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(std::time::Duration::from_secs(30))
            .timeout_read(std::time::Duration::from_secs(30))
            .build();
        let response = agent
            .get(url)
            .call()
            .with_context(|| format!("{label} could not be fetched ({url})"))?;
        let mut reader = response.into_reader();
        let mut out = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        let mut buf = vec![0u8; 1 << 20];
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                bail!("the download of {label} was cancelled");
            }
            let n = reader
                .read(&mut buf)
                .with_context(|| format!("the download of {label} stopped"))?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
            arrived(n);
        }
        out.flush()?;
        drop(out);
        if let Some(want) = sha256 {
            let digest = sha256_file(&tmp.to_string_lossy())?;
            if digest != want {
                bail!("Checksum mismatch for {label}: expected {want}, got {digest} (the download was discarded).");
            }
        }
        Ok(())
    })();
    if let Err(e) = fetched {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        // another worker published the same file first: use theirs
        if !path.is_file() {
            return Err(e.into());
        }
    }
    Ok(())
}

/// A file of another project that a light engine needs: fetched from that
/// project's own repository at a fixed commit, under its own licence, and
/// never shipped with this one.
pub struct External {
    pub name: &'static str,
    pub url: &'static str,
    /// Where it is kept under the cache folder.
    pub folder: &'static str,
    pub filename: &'static str,
    pub sha256: &'static str,
    pub description: &'static str,
}

pub const EXTERNAL: &[External] = &[
    External {
        name: "dtln-stage-1",
        url: "https://raw.githubusercontent.com/breizhn/DTLN/1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc/pretrained_model/model_1.onnx",
        folder: "breizhn--DTLN/1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc",
        filename: "model_1.onnx",
        sha256: "22b91cae3855e5a0620e66a917ca6c82c58db0e842c770f58d86751c5e8d4ae3",
        description: "DTLN, first stage (MIT, Nils L. Westhausen): 16 kHz noise suppression.",
    },
    External {
        name: "dtln-stage-2",
        url: "https://raw.githubusercontent.com/breizhn/DTLN/1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc/pretrained_model/model_2.onnx",
        folder: "breizhn--DTLN/1de1f15a8b5b7e1c44905618ff2ef70ca8277fbc",
        filename: "model_2.onnx",
        sha256: "e20c92f9233fccf29cddf86970d0d0161a03aebccc26d6f4d5639c4d5ec2e639",
        description: "DTLN, second stage.",
    },
    External {
        name: "deepfilternet3",
        url: "https://raw.githubusercontent.com/Rikorose/DeepFilterNet/978576aa8400552a4ce9730838c635aa30db5e61/models/DeepFilterNet3_onnx.tar.gz",
        folder: "Rikorose--DeepFilterNet/978576aa8400552a4ce9730838c635aa30db5e61",
        filename: "DeepFilterNet3_onnx.tar.gz",
        sha256: "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616",
        description: "DeepFilterNet3 (MIT or Apache-2.0, Hendrik Schroeter): 48 kHz noise suppression.",
    },
];

/// The cached copy of an `EXTERNAL` file when there is one and its checksum
/// matches; never downloads.
pub fn external_cached(name: &str) -> Option<String> {
    let e = EXTERNAL.iter().find(|e| e.name == name)?;
    let path = cache_dir().join(e.folder).join(e.filename);
    let text = path.to_string_lossy().into_owned();
    (path.is_file() && sha256_file(&text).ok()? == e.sha256).then_some(text)
}

/// The local copy of an `EXTERNAL` file, downloaded on first use. A cached
/// copy is checked against its checksum at every use (these files are a few
/// megabytes) and fetched again once if it does not match.
pub fn resolve_external(name: &str, cancel: Option<&AtomicBool>) -> Result<String> {
    let e = EXTERNAL
        .iter()
        .find(|e| e.name == name)
        .ok_or_else(|| anyhow::anyhow!("'{name}' is not a known external file"))?;
    // a copy shipped with the program (an installer's `models` folder beside
    // it) is used when its checksum matches
    if let Some(beside) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("models").join(e.filename)))
    {
        let text = beside.to_string_lossy().into_owned();
        if beside.is_file() && sha256_file(&text)? == e.sha256 {
            return Ok(text);
        }
    }
    let path = cache_dir().join(e.folder).join(e.filename);
    let text = path.to_string_lossy().into_owned();
    if path.is_file() {
        if sha256_file(&text)? == e.sha256 {
            return Ok(text);
        }
        eprintln!("{text} does not match the checksum of {name}: downloading it again");
        std::fs::remove_file(&path)?;
    }
    fetch(e.url, &path, e.name, Some(e.sha256), cancel)?;
    Ok(text)
}

/// A local file for a released model, an `hf://` spec or a path.
pub fn resolve(name_or_path: &str, mode: &str) -> Result<String> {
    resolve_cancellable(name_or_path, mode, None)
}

/// `resolve`, with a flag that ends a download in progress when it is set.
pub fn resolve_cancellable(
    name_or_path: &str,
    mode: &str,
    cancel: Option<&AtomicBool>,
) -> Result<String> {
    let name = if name_or_path == REPO_ID {
        mode_model(mode)?
    } else {
        name_or_path
    };
    if let Some(e) = MODELS.iter().chain(PINNED).find(|e| e.name == name) {
        // a released file already on disk is used when its checksum matches:
        // a models/ folder beside the working directory or the program
        // (the repository's own, from its root, the crate or rust/bin)
        let mut locals = vec![
            format!("models/{}", e.filename),
            format!("../../models/{}", e.filename),
        ];
        if let Some(dir) = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        {
            for up in ["models", "../models", "../../models"] {
                locals.push(dir.join(up).join(e.filename).to_string_lossy().into_owned());
            }
        }
        for local in locals {
            if std::path::Path::new(&local).is_file() && sha256_file(&local)? == e.sha256 {
                return Ok(local);
            }
        }
        // a fresh download was verified before it reached the cache; a file
        // already cached is checked here, and replaced once if it is bad
        let (path, fresh) = download(e.repo_id, e.filename, e.revision, Some(e.sha256), cancel)?;
        if !fresh && sha256_file(&path)? != e.sha256 {
            eprintln!("{path} does not match the checksum of {name}: downloading it again");
            std::fs::remove_file(&path)?;
            return Ok(download(e.repo_id, e.filename, e.revision, Some(e.sha256), cancel)?.0);
        }
        return Ok(path);
    }
    if name.starts_with(HF_SCHEME) {
        let (repo, file, rev) = parse_hf(name)?;
        return Ok(download(&repo, &file, rev.as_deref().unwrap_or("main"), None, cancel)?.0);
    }
    if std::path::Path::new(name).exists() {
        return Ok(name.to_string());
    }
    let mut known: Vec<&str> = MODELS.iter().map(|e| e.name).collect();
    known.sort();
    bail!(
        "'{name}' is neither a local file, an hf:// spec, nor a known model ({REPO_ID}, {}).",
        known.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_files_are_pinned_to_a_commit_and_a_checksum() {
        let hex = |s: &str, n: usize| s.len() == n && s.chars().all(|c| c.is_ascii_hexdigit());
        for e in EXTERNAL {
            assert!(hex(e.sha256, 64), "{}", e.name);
            // the commit is in the address and names the cache folder
            let commit = e.folder.rsplit('/').next().unwrap();
            assert!(hex(commit, 40) && e.url.contains(commit), "{}", e.name);
            assert!(
                e.url.starts_with("https://") && e.url.ends_with(e.filename),
                "{}",
                e.name
            );
        }
        assert!(resolve_external("no-such-file", None).is_err());
        assert!(external_cached("no-such-file").is_none());
    }

    #[test]
    fn parses_hf_specs() {
        let (r, f, v) = parse_hf("hf://org/repo/dir/file.safetensors@abc").unwrap();
        assert_eq!(
            (r.as_str(), f.as_str(), v.as_deref()),
            ("org/repo", "dir/file.safetensors", Some("abc"))
        );
        assert!(parse_hf("hf://org/repo").is_err());
    }
}
