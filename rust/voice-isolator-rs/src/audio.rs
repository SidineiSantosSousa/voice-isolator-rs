//! Audio I/O (`audio.py`): mono float32 loading (of audio files, and of the
//! audio track of video files), WAV writing through a staged file, and
//! `fit_length`.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{bail, Context, Result};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CodecRegistry, CodecType, Decoder, DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::formats::{FormatOptions, FormatReader};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::{Hint, Probe};

#[path = "audio_fixes.rs"]
mod fixes;

pub const SR: usize = 48000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subtype {
    Pcm16,
    Float,
}

/// Reads a file as (mono float32 samples, rate): WAV through hound; FLAC,
/// MP3, Ogg Vorbis and Opus, AAC and ALAC (in MP4, M4A, MOV or raw ADTS),
/// Matroska and WebM, AIFF, CAF and ADPCM through symphonia, with the Opus
/// decoder of `opus_dec.rs`. The audio track of a video file is found
/// whatever its place. Channels are averaged; integer PCM is scaled by its
/// range, as soundfile does.
pub fn load_audio(path: &str) -> Result<(Vec<f32>, usize)> {
    let read = load_audio_observed(path, &mut |_| true)?;
    Ok(read.expect("an observer that never stops"))
}

/// `load_audio`, telling `observe` how far into the file it is (0 to 1, by
/// bytes read) as it decodes, and stopping when it returns false: then
/// `None`. The samples are `load_audio`'s.
pub fn load_audio_observed(
    path: &str,
    observe: &mut dyn FnMut(f64) -> bool,
) -> Result<Option<(Vec<f32>, usize)>> {
    if path.to_ascii_lowercase().ends_with(".wav") {
        // hound first; whatever it cannot open or read through (extensible
        // formats, ADPCM, a file cut short) goes to symphonia
        if let Ok(v) = hound::WavReader::open(path)
            .map_err(anyhow::Error::from)
            .and_then(load_wav)
        {
            return Ok(observe(1.0).then_some(v));
        }
    }
    load_symphonia(path, observe)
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
    let mut mono = Vec::with_capacity(interleaved.len() / channels);
    mix_into(&interleaved, channels, &mut mono);
    Ok((mono, spec.sample_rate as usize))
}

/// Appends the frames of `interleaved` to `mono`, each the average of its
/// channels (summed in f64).
fn mix_into(interleaved: &[f32], channels: usize, mono: &mut Vec<f32>) {
    if channels == 1 {
        mono.extend_from_slice(interleaved);
        return;
    }
    mono.extend(
        interleaved
            .chunks_exact(channels)
            .map(|frame| (frame.iter().map(|&v| v as f64).sum::<f64>() / channels as f64) as f32),
    );
}

/// A piece of what symphonia is shown: bytes of its own, or a range of the
/// file.
enum Part {
    Bytes(Vec<u8>),
    File { at: u64, len: u64 },
}

impl Part {
    fn len(&self) -> u64 {
        match self {
            Part::Bytes(b) => b.len() as u64,
            Part::File { len, .. } => *len,
        }
    }
}

/// A file as symphonia reads it, counting how far into it the reader has
/// gone, for progress. It may be shown rebuilt from `parts`: a CAF file's
/// chunks before its audio (`audio_fixes::Caf`), or the pages of an Ogg
/// file's audio streams alone (`audio_fixes::ogg_audio_pages`); and four
/// bytes may be read as others (`patch`, an AIFF-C compression type).
struct Counted {
    file: File,
    at: Arc<AtomicU64>,
    parts: Vec<Part>,
    /// Where each part starts in what is shown, and its length, last.
    starts: Vec<u64>,
    patch: Option<(u64, [u8; 4])>,
    pos: u64,
}

impl Counted {
    fn new(
        file: File,
        at: Arc<AtomicU64>,
        parts: Vec<Part>,
        patch: Option<(u64, [u8; 4])>,
    ) -> Self {
        let mut starts = vec![0u64];
        for part in &parts {
            starts.push(starts.last().unwrap() + part.len());
        }
        Counted {
            file,
            at,
            parts,
            starts,
            patch,
            pos: 0,
        }
    }

    /// The length shown.
    fn len(&self) -> u64 {
        *self.starts.last().unwrap()
    }
}

impl Read for Counted {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.len() || buf.is_empty() {
            return Ok(0);
        }
        // the part `pos` is in (empty parts are passed over)
        let i = self.starts.partition_point(|&s| s <= self.pos) - 1;
        let offset = self.pos - self.starts[i];
        let left = self.starts[i + 1] - self.pos;
        let want = buf.len().min(usize::try_from(left).unwrap_or(usize::MAX));
        let n = match &self.parts[i] {
            Part::Bytes(bytes) => {
                let from = offset as usize;
                buf[..want].copy_from_slice(&bytes[from..from + want]);
                want
            }
            Part::File { at, .. } => {
                self.file.seek(SeekFrom::Start(at + offset))?;
                self.file.read(&mut buf[..want])?
            }
        };
        if let Some((at, bytes)) = self.patch {
            for (k, b) in bytes.iter().enumerate() {
                let at = at + k as u64;
                if at >= self.pos && at < self.pos + n as u64 {
                    buf[(at - self.pos) as usize] = *b;
                }
            }
        }
        self.pos += n as u64;
        self.at.store(self.pos, Ordering::Relaxed);
        Ok(n)
    }
}

impl Seek for Counted {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let to = match pos {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::End(d) => self.len().checked_add_signed(d),
            SeekFrom::Current(d) => self.pos.checked_add_signed(d),
        }
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "seek before 0"))?;
        self.pos = to;
        self.at.store(to, Ordering::Relaxed);
        Ok(to)
    }
}

impl MediaSource for Counted {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        Some(self.len())
    }
}

/// symphonia's decoders, and Opus.
fn codecs() -> &'static CodecRegistry {
    static REGISTRY: OnceLock<CodecRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut registry = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut registry);
        registry.register_all::<crate::opus_dec::OpusDecoder>();
        registry
    })
}

fn is_pcm(codec: CodecType) -> bool {
    use symphonia::core::codecs::*;
    [
        CODEC_TYPE_PCM_S16LE,
        CODEC_TYPE_PCM_S16BE,
        CODEC_TYPE_PCM_S24LE,
        CODEC_TYPE_PCM_S24BE,
        CODEC_TYPE_PCM_S32LE,
        CODEC_TYPE_PCM_S32BE,
        CODEC_TYPE_PCM_F32LE,
        CODEC_TYPE_PCM_F32BE,
        CODEC_TYPE_PCM_F64LE,
        CODEC_TYPE_PCM_F64BE,
        CODEC_TYPE_PCM_U8,
        CODEC_TYPE_PCM_S8,
        CODEC_TYPE_PCM_ALAW,
        CODEC_TYPE_PCM_MULAW,
    ]
    .contains(&codec)
}

/// The track to decode and its decoder: the default track when it can be
/// decoded, otherwise the first that can. In a video file the default track
/// is often the video; video, subtitle and unknown tracks have no codec in
/// symphonia and are passed over, and so are audio tracks of codecs it
/// cannot decode (AC-3, DTS, AAC of more than two channels).
fn pick_track(format: &dyn FormatReader, path: &str) -> Result<(u32, Box<dyn Decoder>)> {
    let default_id = format.default_track().map(|t| t.id);
    let mut tracks: Vec<_> = format.tracks().iter().collect();
    // stable: the default track first, the others in file order
    tracks.sort_by_key(|t| Some(t.id) != default_id);
    let mut reasons = vec![];
    // audio tracks of a codec symphonia does not know at all (AC-3, E-AC-3,
    // DTS, TrueHD in Matroska): no codec, but a rate or channels
    let mut unknown = 0;
    for track in tracks {
        if track.codec_params.codec == CODEC_TYPE_NULL {
            let p = &track.codec_params;
            if p.sample_rate.is_some() || p.channels.is_some() {
                unknown += 1;
            }
            continue;
        }
        let mut params = track.codec_params.clone();
        // a Matroska PCM track has no packet size, which the PCM decoder needs
        // for its buffer (it would drop what does not fit): room for 4 s
        if params.max_frames_per_packet.is_none() && is_pcm(params.codec) {
            let rate = params.sample_rate.unwrap_or(48_000).max(8_000) as u64;
            params.with_max_frames_per_packet(4 * rate);
        }
        match codecs().make(&params, &DecoderOptions::default()) {
            Ok(decoder) => return Ok((track.id, decoder)),
            Err(e) => {
                let name = codecs().get_codec(params.codec).map_or_else(
                    || format!("codec {}", params.codec),
                    |d| d.short_name.to_string(),
                );
                reasons.push(format!("track {} ({name}): {e}", track.id));
            }
        }
    }
    if reasons.is_empty() && unknown > 0 {
        bail!("{path}: its audio is in a codec this program cannot decode (AC-3, E-AC-3, DTS or another)");
    }
    if reasons.is_empty() {
        bail!("{path}: the file has no audio track");
    }
    bail!(
        "{path}: no audio track that can be decoded ({})",
        reasons.join("; ")
    )
}

/// The readers of containers: symphonia's, with raw AAC (ADTS) only for a
/// file named so. Its marker, the two bytes FF F1, can come before the first
/// frame of an MP3 file too (in junk or a damaged frame), and the probe gives
/// a file to the first reader whose marker it meets: such an MP3 would then
/// fail as AAC, where it was read as MP3 before ADTS was added.
fn probe_for(path: &str) -> &'static Probe {
    let aac = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("aac") || e.eq_ignore_ascii_case("adts"));
    if aac {
        return symphonia::default::get_probe();
    }
    static WITHOUT_ADTS: OnceLock<Probe> = OnceLock::new();
    WITHOUT_ADTS.get_or_init(|| {
        use symphonia::default::formats::{
            AiffReader, CafReader, FlacReader, IsoMp4Reader, MkvReader, MpaReader, OggReader,
            WavReader,
        };
        // the order of symphonia's own probe, without ADTS
        let mut probe = Probe::default();
        probe.register_all::<CafReader>();
        probe.register_all::<FlacReader>();
        probe.register_all::<IsoMp4Reader>();
        probe.register_all::<MpaReader>();
        probe.register_all::<AiffReader>();
        probe.register_all::<WavReader>();
        probe.register_all::<OggReader>();
        probe.register_all::<MkvReader>();
        probe.register_all::<symphonia_metadata::id3v2::Id3v2Reader>();
        probe
    })
}

fn load_symphonia(
    path: &str,
    observe: &mut dyn FnMut(f64) -> bool,
) -> Result<Option<(Vec<f32>, usize)>> {
    let read = decode_symphonia(path, observe, None)?;
    // symphonia's Ogg reader, looking at the first page of each stream, can
    // be left on another stream's page and never give the packets of an
    // Opus stream's only page (a short voice note beside a video): such a
    // file is read again with its audio streams' pages alone
    if matches!(&read, Some((mono, _)) if mono.is_empty()) {
        if let Some(pages) = File::open(path)
            .ok()
            .and_then(|mut f| fixes::ogg_audio_pages(&mut f))
        {
            return decode_symphonia(path, observe, Some(pages));
        }
    }
    Ok(read)
}

/// Decodes a file, or only these byte ranges of it (`ogg_pages`).
fn decode_symphonia(
    path: &str,
    observe: &mut dyn FnMut(f64) -> bool,
    ogg_pages: Option<Vec<(u64, u64)>>,
) -> Result<Option<(Vec<f32>, usize)>> {
    let mut file = File::open(path).with_context(|| format!("opening {path}"))?;
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let at = Arc::new(AtomicU64::new(0));
    let caf = fixes::read_caf(&mut file);
    let patch = fixes::aifc_float_patch(&mut file);
    let parts = match (&caf, ogg_pages) {
        (Some(c), _) => vec![
            Part::Bytes(c.head.clone()),
            Part::File {
                at: c.data_at,
                len: c.data_len,
            },
        ],
        (None, Some(pages)) => pages
            .into_iter()
            .map(|(at, len)| Part::File { at, len })
            .collect(),
        (None, None) => vec![Part::File {
            at: 0,
            len: file_len,
        }],
    };
    let source = Counted::new(
        file.try_clone()
            .with_context(|| format!("opening {path}"))?,
        at.clone(),
        parts,
        patch,
    );
    let len = source.len();
    let mss = MediaSourceStream::new(Box::new(source), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = Path::new(path).extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = probe_for(path)
        .format(
            &hint,
            mss,
            // trims the encoder delay and padding of MP3 and Ogg Vorbis (the
            // MP4, Matroska, CAF and ADTS readers of symphonia 0.5 do not)
            &FormatOptions {
                enable_gapless: true,
                ..Default::default()
            },
            &MetadataOptions::default(),
        )
        .with_context(|| format!("{path}: not an audio or video format this program reads"))?;
    let mut format = probed.format;
    let (track_id, mut decoder) = pick_track(format.as_ref(), path)?;
    // an Opus stream's pre-skip, from its header
    let opus_pre_skip = format
        .tracks()
        .iter()
        .find(|t| t.id == track_id)
        .filter(|t| t.codec_params.codec == symphonia::core::codecs::CODEC_TYPE_OPUS)
        .and_then(|t| t.codec_params.extra_data.as_deref())
        .filter(|head| head.len() >= 12 && head.starts_with(b"OpusHead"))
        .map(|head| u16::from_le_bytes([head[10], head[11]]) as u64);
    // mixed to mono packet by packet: a long multichannel video never needs
    // all its channels in memory at once
    let mut mono = vec![];
    // the rate the decoder puts out, not the container's: an HE-AAC file
    // decodes at its core rate, and Opus always at 48 kHz
    let mut rate = None;
    let mut skipped = 0usize;
    // how far the reader has been: a reader of interleaved tracks (MP4)
    // goes back and forth, and the progress shown must not
    let mut furthest = 0u64;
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
            // a file cut short (a recording stopped by a crash, a partial
            // download): what was read up to the cut is kept. Matroska says
            // so with a decode error, not an end of file
            Err(
                symphonia::core::errors::Error::DecodeError(_)
                | symphonia::core::errors::Error::IoError(_),
            ) if !mono.is_empty() => break,
            Err(e) => {
                return Err(anyhow::Error::from(e)
                    .context(format!("{path}: the file is damaged or cut short")))
            }
        };
        furthest = furthest.max(at.load(Ordering::Relaxed));
        if len > 0 && !observe((furthest as f64 / len as f64).min(1.0)) {
            return Ok(None);
        }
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
        if decoded.frames() == 0 {
            continue;
        }
        let spec = *decoded.spec();
        match rate {
            None => rate = Some(spec.rate as usize),
            Some(r) if r != spec.rate as usize => {
                bail!(
                    "{path}: the sample rate changes inside the stream ({r} -> {})",
                    spec.rate
                )
            }
            _ => {}
        }
        let mut interleaved = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        interleaved.copy_interleaved_ref(decoded);
        mix_into(
            interleaved.samples(),
            spec.channels.count().max(1),
            &mut mono,
        );
    }
    if mono.is_empty() && skipped > 0 {
        bail!("{path}: no packet of the file could be decoded");
    }
    if !observe(1.0) {
        return Ok(None);
    }
    let rate = match rate {
        Some(r) => r,
        // nothing decoded: what the container says
        None => decoder
            .codec_params()
            .sample_rate
            .context("unknown sample rate")? as usize,
    };
    // the encoder's priming and padding, where the container says how much
    // and symphonia does not take it off; frames are counted at the
    // container's rate, so only where the decoder puts out that rate
    if let Some((priming, valid)) = caf
        .as_ref()
        .and_then(|c| c.trim.filter(|_| c.rate == rate as f64))
    {
        let from = (priming as usize).min(mono.len());
        let to = from.saturating_add(valid as usize).min(mono.len());
        mono.truncate(to);
        mono.drain(..from);
    }
    if let Some(pre_skip) = opus_pre_skip {
        if let Some(n) = fixes::ogg_opus_length(&mut file, track_id, pre_skip) {
            mono.truncate(n as usize);
        }
    }
    Ok(Some((mono, rate)))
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
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(_) => return Ok(path.to_string_lossy().into_owned()),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            // a folder that is read-only or gone: its own error, not a
            // search for a free name
            Err(e) => return Err(e).with_context(|| format!("writing in {}", folder.display())),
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
