//! Audio I/O (`audio.py`): mono float32 loading, WAV writing through a
//! staged file, and `fit_length`.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use anyhow::{bail, Context, Result};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub const SR: usize = 48000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subtype {
    Pcm16,
    Float,
}

/// Reads a file as (mono float32 samples, rate): WAV through hound, FLAC,
/// MP3 and Ogg Vorbis through symphonia. Channels are averaged; integer PCM
/// is scaled by its range, as soundfile does.
pub fn load_audio(path: &str) -> Result<(Vec<f32>, usize)> {
    if path.to_ascii_lowercase().ends_with(".wav") {
        // hound first; whatever it cannot open or read through (extensible
        // formats, a file cut short) goes to symphonia
        if let Ok(v) = hound::WavReader::open(path)
            .map_err(anyhow::Error::from)
            .and_then(load_wav)
        {
            return Ok(v);
        }
    }
    load_symphonia(path)
}

fn load_wav(reader: hound::WavReader<BufReader<File>>) -> Result<(Vec<f32>, usize)> {
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    // 24 valid bits may sit in 3 or 4 bytes, which hound's spec does not
    // tell apart: those files are left to symphonia
    if spec.sample_format == hound::SampleFormat::Int
        && ![8, 16, 32].contains(&spec.bits_per_sample)
    {
        bail!("{}-bit PCM is read through symphonia", spec.bits_per_sample);
    }
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.into_samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .into_samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    };
    Ok((mix(&interleaved, channels), spec.sample_rate as usize))
}

fn mix(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels == 1 {
        return interleaved.to_vec();
    }
    interleaved
        .chunks_exact(channels)
        .map(|frame| (frame.iter().map(|&v| v as f64).sum::<f64>() / channels as f64) as f32)
        .collect()
}

fn load_symphonia(path: &str) -> Result<(Vec<f32>, usize)> {
    let file = File::open(path).with_context(|| format!("opening {path}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = Path::new(path).extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            // trims the encoder delay and padding of MP3 and Ogg Vorbis
            &FormatOptions {
                enable_gapless: true,
                ..Default::default()
            },
            &MetadataOptions::default(),
        )
        .with_context(|| format!("{path}: unsupported audio format"))?;
    let mut format = probed.format;
    let track = format.default_track().context("no audio track")?;
    let track_id = track.id;
    let rate = track
        .codec_params
        .sample_rate
        .context("unknown sample rate")? as usize;
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;
    let mut samples = vec![];
    let mut channels = 1;
    let mut skipped = 0usize;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(symphonia::core::errors::Error::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break
            }
            // a chained stream starts over with its own format: keep the first
            Err(symphonia::core::errors::Error::ResetRequired) => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        // one bad packet does not reject the file: skip it and resynchronize
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(symphonia::core::errors::Error::DecodeError(_)) => {
                skipped += 1;
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        channels = decoded.spec().channels.count().max(1);
        let mut buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, *decoded.spec());
        buf.copy_interleaved_ref(decoded);
        samples.extend_from_slice(buf.samples());
    }
    if samples.is_empty() && skipped > 0 {
        bail!("{path}: no packet of the file could be decoded");
    }
    Ok((mix(&samples, channels), rate))
}

/// Trims to `n` samples or pads with trailing zeros.
pub fn fit_length(wav: &[f32], n: usize) -> Vec<f32> {
    let mut out = wav[..wav.len().min(n)].to_vec();
    out.resize(n, 0.0);
    out
}

/// An unused hidden name beside `destination` with its extension.
pub fn staging_path(destination: &str, prefix: &str) -> Result<String> {
    let dest = Path::new(destination);
    let folder = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let ext = dest
        .extension()
        .map(|e| format!(".{}", e.to_string_lossy()))
        .unwrap_or_default();
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0) as u64;
    for attempt in 0..100u64 {
        let token =
            (seed ^ (attempt.wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ std::process::id() as u64)
                & 0xffff_ffff;
        let path = folder.join(format!("{prefix}{token:08x}{ext}"));
        if std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .is_ok()
        {
            return Ok(path.to_string_lossy().into_owned());
        }
    }
    bail!("No free staging name beside {destination}")
}

/// Writes a mono waveform. PCM16 scales a waveform peaking above 1.0 down to
/// 1.0 rather than clipping; float is written unchanged. The file is written
/// under a staging name and renamed into place.
pub fn save_audio(path: &str, wav: &[f32], sample_rate: usize, subtype: Subtype) -> Result<()> {
    let tmp = staging_path(path, ".partial-")?;
    let result = write_wav(&tmp, wav, sample_rate, subtype)
        .and_then(|_| std::fs::rename(&tmp, path).with_context(|| format!("writing {path}")));
    if Path::new(&tmp).exists() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

pub fn write_wav(path: &str, wav: &[f32], sample_rate: usize, subtype: Subtype) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sample_rate as u32,
        bits_per_sample: if subtype == Subtype::Float { 32 } else { 16 },
        sample_format: if subtype == Subtype::Float {
            hound::SampleFormat::Float
        } else {
            hound::SampleFormat::Int
        },
    };
    let mut w = hound::WavWriter::create(path, spec)?;
    match subtype {
        Subtype::Float => {
            for &s in wav {
                w.write_sample(s)?;
            }
        }
        Subtype::Pcm16 => {
            let peak = wav.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = if peak > 1.0 { 1.0 / peak } else { 1.0 };
            for &s in wav {
                let v = (s * scale * 32767.0)
                    .round_ties_even()
                    .clamp(-32768.0, 32767.0);
                w.write_sample(v as i16)?;
            }
        }
    }
    w.finalize()?;
    Ok(())
}

/// Reads a little-endian float32 `.npy` vector (the golden fixtures' format).
pub fn read_npy_f32(path: &str) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        bail!("{path}: not a .npy file");
    }
    let (header_len, start) = if bytes[6] == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes(bytes[8..12].try_into()?) as usize, 12)
    };
    let header = String::from_utf8_lossy(&bytes[start..start + header_len]);
    if !header.contains("'<f4'") || header.contains("'fortran_order': True") {
        bail!("{path}: expected a little-endian float32 C-order array, got {header}");
    }
    Ok(bytes[start + header_len..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}
