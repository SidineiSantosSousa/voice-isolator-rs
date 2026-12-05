//! The interpreter's pieces: the library and the models it runs, none of
//! them this project's, each fetched from its own project's release under
//! its own licence the first time the interpreter is asked for, into the
//! cache folder (`interpreter/`), and checked against a checksum fixed here.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{anyhow, bail, Context, Result};

use super::Language;
use crate::registry;

enum Place {
    /// The file itself, at this path under the folder.
    File(&'static str),
    /// A `.tar.bz2` with one folder inside: the files taken from that
    /// folder, and where each goes under the pieces' folder.
    Archive(&'static [(&'static str, &'static str)]),
}

/// What a piece is needed for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Need {
    /// Whatever language is spoken.
    Always,
    /// To speak this language.
    To(Language),
}

pub struct Piece {
    /// What it is, for a message.
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    /// The bytes of the download.
    pub bytes: u64,
    pub licence: &'static str,
    need: Need,
    place: Place,
}

/// sherpa-onnx's releases, where the library and its models are published.
macro_rules! sherpa {
    ($file:literal) => {
        concat!(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/",
            $file
        )
    };
}

/// The translator as exported for transformers.js, at a fixed commit.
macro_rules! opus_mt {
    ($file:literal) => {
        concat!(
            "https://huggingface.co/Xenova/opus-mt-ROMANCE-en/resolve/f60feaabe8bb435a5871e7702b25f53a01e770f8/",
            $file
        )
    };
}

/// The translator from English into Japanese (FuguMT), as exported for
/// transformers.js, at a fixed commit.
macro_rules! fugumt {
    ($file:literal) => {
        concat!(
            "https://huggingface.co/Kadonox/fugumt-en-ja-onnx/resolve/0997e6ce157c3e784fcfc9917bf57ab4c74dbadc/",
            $file
        )
    };
}

/// Portuguese (and the other Romance languages) heard; English spoken, or
/// Japanese through it.
pub const PIECES: &[Piece] = &[
    Piece {
        name: "sherpa-onnx 2.0.3 and its ONNX Runtime",
        url: sherpa!("v2.0.3/sherpa-onnx-v2.0.3-win-x64-shared-MT-Release-lib.tar.bz2"),
        sha256: "61a0b0371b54554c65068f994c83de482e78928fa9d0b7dfb7c35a451595e7fb",
        bytes: 8_551_938,
        licence: "Apache-2.0 (sherpa-onnx), MIT (ONNX Runtime)",
        need: Need::Always,
        place: Place::Archive(&[
            ("lib/onnxruntime.dll", "lib/onnxruntime.dll"),
            (
                "lib/onnxruntime_providers_shared.dll",
                "lib/onnxruntime_providers_shared.dll",
            ),
            ("lib/sherpa-onnx-c-api.dll", "lib/sherpa-onnx-c-api.dll"),
        ]),
    },
    Piece {
        name: "voice detector (Silero VAD)",
        url: sherpa!("asr-models/silero_vad.onnx"),
        sha256: "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        bytes: 643_854,
        licence: "MIT",
        need: Need::Always,
        place: Place::File("vad/silero_vad.onnx"),
    },
    Piece {
        name: "speech recognizer (NVIDIA Parakeet TDT 0.6b v3)",
        url: sherpa!("asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2"),
        sha256: "1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9",
        bytes: 487_211_443,
        licence: "CC-BY-4.0",
        need: Need::Always,
        place: Place::Archive(&[
            ("encoder.int8.onnx", "asr/encoder.int8.onnx"),
            ("decoder.int8.onnx", "asr/decoder.int8.onnx"),
            ("joiner.int8.onnx", "asr/joiner.int8.onnx"),
            ("tokens.txt", "asr/tokens.txt"),
        ]),
    },
    Piece {
        name: "translator, its settings (OPUS-MT ROMANCE-en)",
        url: opus_mt!("config.json"),
        sha256: "df1876a346b1852ef4590bc74c6e180eb2ba10193cf2bded24c31876f357d83c",
        bytes: 1_361,
        licence: "Apache-2.0",
        need: Need::Always,
        place: Place::File("mt/config.json"),
    },
    Piece {
        name: "translator, its words (OPUS-MT ROMANCE-en)",
        url: opus_mt!("tokenizer.json"),
        sha256: "34979cc78f4dfa92f7b39ad8f0d4068dc7d1be61940f09db5ac77818e013bd99",
        bytes: 6_120_151,
        licence: "Apache-2.0",
        need: Need::Always,
        place: Place::File("mt/tokenizer.json"),
    },
    Piece {
        name: "translator, the reader (OPUS-MT ROMANCE-en)",
        url: opus_mt!("onnx/encoder_model_quantized.onnx"),
        sha256: "13750ba31ee80c88f6bbb28aa03320674c50394efb95f791d5c4f5c8894232bf",
        bytes: 52_899_741,
        licence: "Apache-2.0",
        need: Need::Always,
        place: Place::File("mt/onnx/encoder_model_quantized.onnx"),
    },
    Piece {
        name: "translator, the writer (OPUS-MT ROMANCE-en)",
        url: opus_mt!("onnx/decoder_model_merged_quantized.onnx"),
        sha256: "5c0d95a8072a463c747343cf25ac9b4a17e9a90e08131e7efab12691ca13c979",
        bytes: 60_212_803,
        licence: "Apache-2.0",
        need: Need::Always,
        place: Place::File("mt/onnx/decoder_model_merged_quantized.onnx"),
    },
    Piece {
        name: "voice (Kyutai Pocket TTS, English)",
        url: sherpa!("tts-models/sherpa-onnx-pocket-tts-int8-2026-01-26.tar.bz2"),
        sha256: "f4da7c7bd465f7b91e89191487fe90504396a51d6f0bcf94d0787633e2657293",
        bytes: 98_337_865,
        licence: "CC-BY-4.0",
        need: Need::To(Language::English),
        place: Place::Archive(&[
            ("lm_flow.int8.onnx", "tts/lm_flow.int8.onnx"),
            ("lm_main.int8.onnx", "tts/lm_main.int8.onnx"),
            ("encoder.onnx", "tts/encoder.onnx"),
            ("decoder.int8.onnx", "tts/decoder.int8.onnx"),
            ("text_conditioner.onnx", "tts/text_conditioner.onnx"),
            ("vocab.json", "tts/vocab.json"),
            ("token_scores.json", "tts/token_scores.json"),
            ("LICENSE", "tts/LICENSE"),
        ]),
    },
    Piece {
        name: "translator into Japanese, its settings (FuguMT en-ja)",
        url: fugumt!("config.json"),
        sha256: "add3cc696c382672ac06c390cb9877b0eb6b6cf49da8d2e0bb0c710e6145b9df",
        bytes: 1_045,
        licence: "CC-BY-SA-4.0",
        need: Need::To(Language::Japanese),
        place: Place::File("mt-en-ja/config.json"),
    },
    Piece {
        name: "translator into Japanese, its words (FuguMT en-ja)",
        url: fugumt!("tokenizer.json"),
        sha256: "d69293c4be36a8396f33befcc2ab4f2badeb048a33d824a104c794e11726cb7b",
        bytes: 3_099_932,
        licence: "CC-BY-SA-4.0",
        need: Need::To(Language::Japanese),
        place: Place::File("mt-en-ja/tokenizer.json"),
    },
    Piece {
        name: "translator into Japanese, the reader (FuguMT en-ja)",
        url: fugumt!("onnx/encoder_model_quantized.onnx"),
        sha256: "60b290662bcb83d7ac1f20749dcbac95d4ff92752389ae418fd514ef0d4ce50b",
        bytes: 35_979_078,
        licence: "CC-BY-SA-4.0",
        need: Need::To(Language::Japanese),
        place: Place::File("mt-en-ja/onnx/encoder_model_quantized.onnx"),
    },
    Piece {
        name: "translator into Japanese, the writer (FuguMT en-ja)",
        url: fugumt!("onnx/decoder_model_merged_quantized.onnx"),
        sha256: "669dbec3443a70f278b9e713598751d0f34d5b0b28aeab8d0f1a9f20ccd87c97",
        bytes: 108_678_224,
        licence: "CC-BY-SA-4.0",
        need: Need::To(Language::Japanese),
        place: Place::File("mt-en-ja/onnx/decoder_model_merged_quantized.onnx"),
    },
    Piece {
        name: "voice (Supertonic 3, preset voices)",
        url: sherpa!("tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2"),
        sha256: "82fa96f91c4ef8abaae3a14a3f4153facf88bed821d1f7331cec2700f432c427",
        bytes: 128_774_318,
        licence: "OpenRAIL-M (model), MIT (code)",
        need: Need::To(Language::Japanese),
        place: Place::Archive(&[
            (
                "duration_predictor.int8.onnx",
                "tts-ja/duration_predictor.int8.onnx",
            ),
            ("text_encoder.int8.onnx", "tts-ja/text_encoder.int8.onnx"),
            (
                "vector_estimator.int8.onnx",
                "tts-ja/vector_estimator.int8.onnx",
            ),
            ("vocoder.int8.onnx", "tts-ja/vocoder.int8.onnx"),
            ("tts.json", "tts-ja/tts.json"),
            ("unicode_indexer.bin", "tts-ja/unicode_indexer.bin"),
            ("voice.bin", "tts-ja/voice.bin"),
            ("LICENSE", "tts-ja/LICENSE"),
        ]),
    },
];

/// Whether the interpreter can run on this kind of computer: its library is
/// fetched as built for 64-bit Windows.
pub fn supported() -> bool {
    cfg!(all(windows, target_arch = "x86_64"))
}

/// Where the pieces are kept: `VOICE_ISOLATOR_INTERPRETER`, else
/// `interpreter` in the cache folder.
pub fn folder() -> PathBuf {
    match std::env::var_os("VOICE_ISOLATOR_INTERPRETER") {
        Some(dir) => PathBuf::from(dir),
        None => registry::cache_dir().join("interpreter"),
    }
}

/// Where each part is, under the pieces' folder.
pub struct Layout {
    pub lib: PathBuf,
    pub vad: PathBuf,
    pub asr: PathBuf,
    pub mt: PathBuf,
    pub tts: PathBuf,
    /// The translator from English into Japanese, and the voice for it.
    pub mt_ja: PathBuf,
    pub tts_ja: PathBuf,
    /// Some seconds of the person's own speech, kept from one session to
    /// the next: the voice the translation is spoken with.
    pub own_voice: PathBuf,
}

pub fn layout(folder: &Path) -> Layout {
    Layout {
        lib: folder.join("lib"),
        vad: folder.join("vad").join("silero_vad.onnx"),
        asr: folder.join("asr"),
        mt: folder.join("mt"),
        tts: folder.join("tts"),
        mt_ja: folder.join("mt-en-ja"),
        tts_ja: folder.join("tts-ja"),
        own_voice: folder.join("own-voice.wav"),
    }
}

impl Piece {
    /// The files it leaves under the pieces' folder.
    pub fn files(&self) -> Vec<&'static str> {
        match &self.place {
            Place::File(to) => vec![to],
            Place::Archive(files) => files.iter().map(|(_, to)| *to).collect(),
        }
    }

    pub fn present(&self, folder: &Path) -> bool {
        self.files().iter().all(|f| folder.join(f).is_file())
    }

    /// Whether the interpreter needs it to speak `to`.
    pub fn needed(&self, to: Language) -> bool {
        self.need == Need::Always || self.need == Need::To(to)
    }
}

/// The pieces needed to speak `to` that are not yet in `folder`.
pub fn missing(folder: &Path, to: Language) -> Vec<&'static Piece> {
    PIECES
        .iter()
        .filter(|p| p.needed(to) && !p.present(folder))
        .collect()
}

/// The bytes still to download to speak `to`.
pub fn missing_bytes(folder: &Path, to: Language) -> u64 {
    missing(folder, to).iter().map(|p| p.bytes).sum()
}

/// How far a fetch of the missing pieces is.
#[derive(Clone, Copy, Debug)]
pub struct Progress {
    pub piece: &'static str,
    /// Bytes downloaded so far, of all the missing pieces.
    pub done: u64,
    pub total: u64,
    /// The piece is downloaded and being unpacked.
    pub unpacking: bool,
}

/// Fetches what is missing in `folder` to speak `to`. A file lands only
/// whole and checked; a fetch that was stopped goes on from the pieces it
/// finished.
pub fn fetch_missing(
    folder: &Path,
    to: Language,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<()> {
    if !supported() {
        bail!("the interpreter's library is fetched for 64-bit Windows only");
    }
    let wanted = missing(folder, to);
    let total: u64 = wanted.iter().map(|p| p.bytes).sum();
    let mut done = 0u64;
    for piece in wanted {
        let before = done;
        let mut arrived = |n: usize| {
            done += n as u64;
            progress(Progress {
                piece: piece.name,
                done,
                total,
                unpacking: false,
            });
        };
        match &piece.place {
            Place::File(to) => registry::fetch_observed(
                piece.url,
                &folder.join(to),
                piece.name,
                Some(piece.sha256),
                Some(cancel),
                &mut arrived,
            )?,
            Place::Archive(files) => {
                let name = piece.url.rsplit('/').next().unwrap_or("archive");
                let archive = folder.join("downloads").join(name);
                if !archive.is_file() {
                    registry::fetch_observed(
                        piece.url,
                        &archive,
                        piece.name,
                        Some(piece.sha256),
                        Some(cancel),
                        &mut arrived,
                    )?;
                }
                done = before + piece.bytes;
                progress(Progress {
                    piece: piece.name,
                    done,
                    total,
                    unpacking: true,
                });
                unpack(&archive, folder, files, cancel)
                    .with_context(|| format!("unpacking {}", archive.display()))?;
                let _ = std::fs::remove_file(&archive);
            }
        }
        done = before + piece.bytes;
    }
    let _ = std::fs::remove_dir(folder.join("downloads"));
    Ok(())
}

/// Takes `files` out of a `.tar.bz2` whose entries are under one folder.
/// Each is written under another name and renamed when whole.
pub fn unpack(
    archive: &Path,
    folder: &Path,
    files: &[(&str, &str)],
    cancel: &AtomicBool,
) -> Result<()> {
    let file = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(archive)?);
    let mut tar = tar::Archive::new(bzip2_rs::DecoderReader::new(file));
    let mut found = 0;
    for entry in tar.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.to_string_lossy().replace('\\', "/");
        // without the one folder everything is under
        let inner = path.split_once('/').map_or("", |(_, rest)| rest);
        let Some((_, to)) = files.iter().find(|(from, _)| *from == inner) else {
            continue;
        };
        let to = folder.join(to);
        if let Some(parent) = to.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let partial = to.with_extension(format!("{}.partial", std::process::id()));
        let written = (|| -> Result<()> {
            let mut out = std::fs::File::create(&partial)?;
            let mut buf = vec![0u8; 1 << 20];
            loop {
                if cancel.load(Ordering::Relaxed) {
                    bail!("cancelled");
                }
                let n = entry.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                std::io::Write::write_all(&mut out, &buf[..n])?;
            }
            Ok(())
        })();
        if let Err(e) = written {
            let _ = std::fs::remove_file(&partial);
            return Err(e);
        }
        let _ = std::fs::remove_file(&to);
        std::fs::rename(&partial, &to)?;
        found += 1;
        if found == files.len() {
            // nothing else is wanted: the rest is not read
            break;
        }
    }
    if found < files.len() {
        let lacking = files
            .iter()
            .find(|(_, to)| !folder.join(to).is_file())
            .map_or("a file", |(from, _)| from);
        return Err(anyhow!("{lacking} is not in the archive"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_piece_names_its_source_and_its_checksum() {
        let mut places = vec![];
        for piece in PIECES {
            assert!(piece.url.starts_with("https://"), "{}", piece.name);
            assert_eq!(piece.sha256.len(), 64, "{}", piece.name);
            assert!(
                piece.bytes > 0 && !piece.licence.is_empty(),
                "{}",
                piece.name
            );
            // the sources are the projects' own, at a fixed release or commit
            assert!(
                piece.url.starts_with(sherpa!(""))
                    || piece.url.starts_with(opus_mt!(""))
                    || piece.url.starts_with(fugumt!("")),
                "{}",
                piece.url
            );
            places.extend(piece.files());
        }
        let mut unique = places.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), places.len(), "two pieces write the same file");
        // 681 MiB for English and 851 MiB for Japanese, as the window says
        // before fetching; with English there, Japanese is 264 MiB more
        let total = |to| -> u64 {
            PIECES
                .iter()
                .filter(|p| p.needed(to))
                .map(|p| p.bytes)
                .sum()
        };
        let (english, japanese) = (total(Language::English), total(Language::Japanese));
        assert_eq!(english.div_ceil(1 << 20), 681);
        assert_eq!(japanese.div_ceil(1 << 20), 851);
        let both: u64 = PIECES.iter().map(|p| p.bytes).sum();
        assert_eq!((both - english).div_ceil(1 << 20), 264);
    }

    #[test]
    fn a_language_needs_its_own_translator_and_voice_only() {
        let needed = |to| -> Vec<&str> {
            PIECES
                .iter()
                .filter(|p| p.needed(to))
                .map(|p| p.name)
                .collect()
        };
        let (english, japanese) = (needed(Language::English), needed(Language::Japanese));
        assert!(english.iter().any(|n| n.contains("Pocket")));
        assert!(!english
            .iter()
            .any(|n| n.contains("FuguMT") || n.contains("Supertonic")));
        assert!(japanese.iter().any(|n| n.contains("Supertonic")));
        assert_eq!(japanese.iter().filter(|n| n.contains("FuguMT")).count(), 4);
        assert!(!japanese.iter().any(|n| n.contains("Pocket")));
        // what hears, and what turns into English, is for both
        for shared in ["Silero", "Parakeet", "ROMANCE-en", "sherpa-onnx"] {
            assert!(english.iter().any(|n| n.contains(shared)), "{shared}");
            assert!(japanese.iter().any(|n| n.contains(shared)), "{shared}");
        }
    }

    #[test]
    fn a_folder_without_a_piece_says_which() {
        let dir = std::env::temp_dir().join(format!("vi-pieces-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let english = Language::English;
        let all = PIECES.iter().filter(|p| p.needed(english)).count();
        assert_eq!(missing(&dir, english).len(), all);
        std::fs::create_dir_all(dir.join("vad")).unwrap();
        std::fs::write(dir.join("vad/silero_vad.onnx"), b"x").unwrap();
        let lacking = missing(&dir, english);
        assert_eq!(lacking.len(), all - 1);
        assert!(lacking.iter().all(|p| !p.name.contains("Silero")));
        let bytes: u64 = PIECES
            .iter()
            .filter(|p| p.needed(english))
            .map(|p| p.bytes)
            .sum();
        assert_eq!(missing_bytes(&dir, english), bytes - 643_854);
        // with everything English needs, Japanese still lacks its own
        for file in PIECES
            .iter()
            .filter(|p| p.needed(english))
            .flat_map(|p| p.files())
        {
            std::fs::create_dir_all(dir.join(file).parent().unwrap()).unwrap();
            std::fs::write(dir.join(file), b"x").unwrap();
        }
        assert!(missing(&dir, english).is_empty());
        assert_eq!(missing(&dir, Language::Japanese).len(), 5);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `tests/interp/bundle.tar.bz2`: `bundle-1.0/` with README.md,
    /// model.onnx (the bytes 0 to 255, eight times), lib/words.txt and
    /// after.txt.
    #[test]
    fn the_wanted_files_come_out_of_an_archive_under_their_new_names() {
        let archive = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/interp/bundle.tar.bz2");
        let dir = std::env::temp_dir().join(format!("vi-unpack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let go = AtomicBool::new(false);
        let wanted = [
            ("model.onnx", "asr/m.onnx"),
            ("lib/words.txt", "asr/words.txt"),
        ];
        unpack(&archive, &dir, &wanted, &go).unwrap();

        let model = std::fs::read(dir.join("asr/m.onnx")).unwrap();
        assert_eq!(model.len(), 2048);
        assert!(model.iter().enumerate().all(|(i, b)| *b == i as u8));
        assert_eq!(
            std::fs::read(dir.join("asr/words.txt")).unwrap(),
            b"bom dia\n"
        );
        // nothing else is written, and nothing is left half made
        let mut names: Vec<String> = std::fs::read_dir(dir.join("asr"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["m.onnx", "words.txt"]);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);

        // a file that is not in it is named
        let lacking = unpack(&archive, &dir, &[("missing.bin", "x/missing.bin")], &go);
        assert!(lacking.unwrap_err().to_string().contains("missing.bin"));
        // and a fetch that was cancelled leaves no file behind
        let stop = AtomicBool::new(true);
        let stopped = unpack(&archive, &dir, &[("after.txt", "y/after.txt")], &stop);
        assert!(stopped.is_err());
        assert_eq!(std::fs::read_dir(dir.join("y")).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
