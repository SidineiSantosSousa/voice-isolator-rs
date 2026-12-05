//! Reading the audio of audio and video files (`audio::load_audio`): the
//! formats the window's "Files" page takes.
//!
//! The files in `tests/media/` were made on Windows from a synthetic
//! speech-like signal (`src-48k-mono.wav`), with the generators in
//! `tests/media/make/`: Media Foundation's AAC encoder for the MP4 and M4A
//! files, and a small Matroska writer for the MKV. The MP4 and MKV have a
//! video track before the audio track, as recordings of a screen or a
//! camera do. Opus has no encoder in Windows; its files are made here, with
//! the pure-Rust encoder of the same crate the decoder comes from, in Ogg
//! (as WhatsApp voice notes are) and in WebM with a video track first (as a
//! browser records).

use std::path::{Path, PathBuf};

use opus_pure::{Application, OggOpusWriter, OpusEncoder, OpusHead, MAX_PACKET_BYTES};
use voice_isolator::audio::{load_audio, load_audio_observed};

fn media(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("media")
        .join(name)
        .to_string_lossy()
        .into_owned()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vi-media-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// The largest normalized cross-correlation of `a` with `b` shifted by up
/// to `reach` samples either way, and that shift. Opus's encoder shifts its
/// output by a few samples; a pre-skip dropped wrongly would shift it by
/// hundreds (312 at 48 kHz).
fn best_correlation(a: &[f32], b: &[f32], reach: isize) -> (f64, isize) {
    let n = a.len().min(b.len()) as isize;
    let score = |lag: isize| {
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for i in reach..n - reach {
            let (x, y) = (a[i as usize] as f64, b[(i + lag) as usize] as f64);
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
        ab / (aa * bb).sqrt().max(1e-12)
    };
    (-reach..=reach)
        .map(|lag| (score(lag), lag))
        .fold((f64::MIN, 0), |best, c| if c.0 > best.0 { c } else { best })
}

/// The source of the generated files, at 48 kHz, mono.
fn source() -> Vec<f32> {
    let (x, sr) = load_audio(&media("src-48k-mono.wav")).unwrap();
    assert_eq!(sr, 48_000);
    x
}

#[test]
fn the_audio_track_of_a_video_is_found_whatever_its_place() {
    let reference = source();
    for name in [
        "video-first-aac.mp4",
        "video-first-aac.mkv",
        "aac-lc-48k-mono.m4a",
    ] {
        let (x, sr) = load_audio(&media(name)).unwrap_or_else(|e| panic!("{name}: {e:#}"));
        assert_eq!(sr, 48_000, "{name}");
        // AAC adds its priming and padding (symphonia does not trim them in
        // MP4 or Matroska): a little longer, a little late
        let extra = x.len() as isize - reference.len() as isize;
        assert!((0..=4096).contains(&extra), "{name}: {extra} samples more");
        let (corr, lag) = best_correlation(&reference, &x, 2400);
        eprintln!(
            "{name}: {} samples, correlation {corr:.5} at {lag}",
            x.len()
        );
        assert!(corr > 0.99, "{name}: correlation {corr}");
    }
}

#[test]
fn he_aac_comes_at_its_core_rate_and_its_true_length() {
    // symphonia decodes the AAC core without its SBR half: 22050 Hz for a
    // 44.1 kHz file. The rate must be the decoder's, or the audio would be
    // twice too fast.
    let (x, sr) = load_audio(&media("he-aac-44k-stereo.m4a")).unwrap();
    assert_eq!(sr, 22_050);
    let seconds = x.len() as f64 / sr as f64;
    assert!((3.9..4.3).contains(&seconds), "{seconds} s");
}

#[test]
fn progress_rises_to_one_and_a_stop_stops() {
    let path = media("video-first-aac.mp4");
    let mut seen = vec![];
    let read = load_audio_observed(&path, &mut |done| {
        seen.push(done);
        true
    })
    .unwrap()
    .expect("never stopped");
    assert_eq!(read.0, load_audio(&path).unwrap().0);
    assert!(seen.len() > 2, "{seen:?}");
    assert!(seen.windows(2).all(|w| w[0] <= w[1]), "{seen:?}");
    assert_eq!(*seen.last().unwrap(), 1.0);
    assert!(seen.iter().all(|d| (0.0..=1.0).contains(d)));

    let mut calls = 0;
    let stopped = load_audio_observed(&path, &mut |_| {
        calls += 1;
        calls < 3
    })
    .unwrap();
    assert!(stopped.is_none());
    assert_eq!(calls, 3);
}

#[test]
fn a_file_that_is_not_audio_says_so() {
    let path = scratch("notes.ogg");
    std::fs::write(&path, b"this is text, not a recording").unwrap();
    let e = load_audio(path.to_str().unwrap()).unwrap_err();
    assert!(
        format!("{e:#}").contains("not an audio or video format"),
        "{e:#}"
    );
}

// ---------------------------------------------------------------- Opus

/// The speech-like signal of the generators, at `rate`.
fn speech(rate: usize, seconds: f64) -> Vec<f32> {
    let n = (rate as f64 * seconds) as usize;
    let mut phase = 0f64;
    let mut noise = 0x2545_f491u32;
    (0..n)
        .map(|i| {
            let t = i as f64 / rate as f64;
            let f0 = 140.0
                + 30.0 * (std::f64::consts::TAU * 0.7 * t).sin()
                + 8.0 * (std::f64::consts::TAU * 5.0 * t).sin();
            phase += std::f64::consts::TAU * f0 / rate as f64;
            let v: f64 = (1..=12)
                .map(|h| {
                    let fh = h as f64 * f0;
                    let w = (-((fh - 500.0) / 300.0).powi(2)).exp()
                        + 0.6 * (-((fh - 1500.0) / 400.0).powi(2)).exp()
                        + 0.05;
                    w * (h as f64 * phase).sin() / h as f64
                })
                .sum();
            let env = (std::f64::consts::TAU * 2.5 * t).sin().max(0.0).powf(0.6);
            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            let n = noise as f64 / u32::MAX as f64 * 2.0 - 1.0;
            (0.35 * env * v + 0.01 * n) as f32
        })
        .collect()
}

/// Encodes `pcm` (interleaved, `channels`, at `rate`) in 20 ms Opus packets.
/// Returns the header and the packets; the last packet's real length in
/// samples at 48 kHz is the true length, for an end trim.
fn encode(pcm: &[f32], rate: usize, channels: usize) -> (OpusHead, Vec<Vec<u8>>, u64) {
    let mut encoder = OpusEncoder::new(rate as i32, channels, Application::Voip).unwrap();
    encoder.bitrate_bps = 32_000;
    let head = OpusHead::for_encoder(&encoder, rate as u32);
    let frame = rate / 50;
    let n = pcm.len() / channels;
    let ticks = 48_000 / rate;
    let frames = (n + (head.pre_skip as usize).div_ceil(ticks)).div_ceil(frame);
    let mut packets = vec![];
    let mut out = vec![0u8; MAX_PACKET_BYTES];
    let mut block = vec![0f32; frame * channels];
    for i in 0..frames {
        let s = (i * frame * channels).min(pcm.len());
        let e = (s + frame * channels).min(pcm.len());
        block[..e - s].copy_from_slice(&pcm[s..e]);
        block[e - s..].fill(0.0);
        let k = encoder.encode(&block, frame, &mut out).unwrap();
        packets.push(out[..k].to_vec());
    }
    let final_granule = head.pre_skip as u64 + (n * ticks) as u64;
    (head, packets, final_granule)
}

/// An Ogg Opus file, with the end trimmed to the true length.
fn ogg_opus(path: &Path, pcm: &[f32], rate: usize, channels: usize, one_page: bool) {
    let (head, packets, final_granule) = encode(pcm, rate, channels);
    let file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = OggOpusWriter::new(file, head).unwrap();
    if one_page {
        w.set_page_target(1 << 20);
    }
    let last = packets.len() - 1;
    for (i, p) in packets.iter().enumerate() {
        if i == last {
            let d = final_granule - w.granule() as u64;
            w.write_packet_with_duration(p, d as u32).unwrap();
        } else {
            w.write_packet(p).unwrap();
        }
    }
    w.finish().unwrap();
}

#[test]
fn ogg_opus_decodes_at_48_khz_to_its_true_length() {
    // mono at 48 kHz, as a recorder writes it: many pages, exact end trim
    let x = speech(48_000, 3.0);
    let path = scratch("voice.ogg");
    ogg_opus(&path, &x, 48_000, 1, false);
    let (y, sr) = load_audio(path.to_str().unwrap()).unwrap();
    assert_eq!((sr, y.len()), (48_000, x.len()));
    let (corr, lag) = best_correlation(&x, &y, 480);
    eprintln!("ogg opus 48k: correlation {corr:.4} at {lag}");
    assert!(corr > 0.9 && lag.abs() <= 24, "{corr} at {lag}");

    // 16 kHz, as WhatsApp records: decoded at 48 kHz, three times the samples
    let x16 = speech(16_000, 2.0);
    let path = scratch("whatsapp-like.opus");
    ogg_opus(&path, &x16, 16_000, 1, false);
    let (y, sr) = load_audio(path.to_str().unwrap()).unwrap();
    assert_eq!((sr, y.len()), (48_000, 3 * x16.len()));
}

#[test]
fn a_short_voice_note_of_one_page_keeps_its_start_and_its_length() {
    // one page: symphonia's Ogg reader gets the start delay wrong there and
    // keeps the last packet's padding, so the pre-skip is taken from the
    // header and the length from the last granule position
    let x = speech(48_000, 0.7);
    let path = scratch("note.ogg");
    ogg_opus(&path, &x, 48_000, 1, true);
    let (y, sr) = load_audio(path.to_str().unwrap()).unwrap();
    assert_eq!((sr, y.len()), (48_000, x.len()));
    let (corr, lag) = best_correlation(&x, &y, 240);
    assert!(corr > 0.85 && lag.abs() <= 24, "{corr} at {lag}");
}

#[test]
fn stereo_opus_is_averaged_to_mono() {
    let mono = speech(48_000, 2.0);
    // the right channel at half level: the average is three quarters
    let stereo: Vec<f32> = mono.iter().flat_map(|&v| [v, 0.5 * v]).collect();
    let path = scratch("stereo.opus");
    ogg_opus(&path, &stereo, 48_000, 2, false);
    let (y, _) = load_audio(path.to_str().unwrap()).unwrap();
    assert_eq!(y.len(), mono.len());
    let rms =
        |s: &[f32]| (s.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / s.len() as f64).sqrt();
    let ratio = rms(&y) / rms(&mono);
    assert!((0.7..0.8).contains(&ratio), "{ratio}");
}

// A WebM as a browser records it: a video track, then the Opus track.

fn vint(n: usize) -> Vec<u8> {
    for len in 1..=8usize {
        if n < (1usize << (7 * len)) - 1 {
            let mut b = vec![0u8; len];
            let v = (1u64 << (7 * len)) | n as u64;
            for (i, byte) in b.iter_mut().enumerate() {
                *byte = (v >> (8 * (len - 1 - i))) as u8;
            }
            return b;
        }
    }
    unreachable!()
}

fn element(id: u32, payload: &[u8]) -> Vec<u8> {
    let id_bytes = id.to_be_bytes();
    let skip = id_bytes.iter().take_while(|b| **b == 0).count();
    let mut out = id_bytes[skip..].to_vec();
    out.extend(vint(payload.len()));
    out.extend_from_slice(payload);
    out
}

fn uint(id: u32, v: u64) -> Vec<u8> {
    let bytes = v.to_be_bytes();
    let skip = bytes.iter().take_while(|b| **b == 0).count().min(7);
    element(id, &bytes[skip..])
}

fn float(id: u32, v: f64) -> Vec<u8> {
    element(id, &v.to_be_bytes())
}

fn text(id: u32, v: &str) -> Vec<u8> {
    element(id, v.as_bytes())
}

/// The OpusHead an Ogg stream carries (version 1, little-endian).
fn opus_head_bytes(channels: u8, pre_skip: u16, rate: u32) -> Vec<u8> {
    let mut h = b"OpusHead".to_vec();
    h.push(1);
    h.push(channels);
    h.extend_from_slice(&pre_skip.to_le_bytes());
    h.extend_from_slice(&rate.to_le_bytes());
    h.extend_from_slice(&0u16.to_le_bytes());
    h.push(0);
    h
}

fn webm_with_video_first(path: &Path, pcm: &[f32], rate: usize) {
    let (head, packets, _) = encode(pcm, rate, 1);
    let header = [
        uint(0x4286, 1),
        uint(0x42F7, 1),
        uint(0x42F2, 4),
        uint(0x42F3, 8),
        text(0x4282, "webm"),
        uint(0x4287, 4),
        uint(0x4285, 2),
    ]
    .concat();
    let ebml = element(0x1A45_DFA3, &header);
    let info = element(
        0x1549_A966,
        &[
            uint(0x2A_D7B1, 1_000_000),
            text(0x4D80, "test"),
            text(0x5741, "test"),
        ]
        .concat(),
    );
    let video = element(
        0xAE,
        &[
            uint(0xD7, 1),
            uint(0x73C5, 1),
            uint(0x83, 1),
            text(0x86, "V_VP9"),
            element(0xE0, &[uint(0xB0, 64), uint(0xBA, 64)].concat()),
        ]
        .concat(),
    );
    let audio = element(
        0xAE,
        &[
            uint(0xD7, 2),
            uint(0x73C5, 2),
            uint(0x83, 2),
            text(0x86, "A_OPUS"),
            element(0x63A2, &opus_head_bytes(1, head.pre_skip, rate as u32)),
            // the track says 16 kHz like some recorders do: the decode rate is
            // still 48 kHz
            element(0xE1, &[float(0xB5, rate as f64), uint(0x9F, 1)].concat()),
        ]
        .concat(),
    );
    let tracks = element(0x1654_AE6B, &[video, audio].concat());
    // 20 ms per packet: one cluster per second
    let mut clusters = vec![];
    for (c, group) in packets.chunks(50).enumerate() {
        let mut blocks = uint(0xE7, (c * 1000) as u64);
        for (i, p) in group.iter().enumerate() {
            let mut block = vec![0x82];
            block.extend_from_slice(&((i * 20) as i16).to_be_bytes());
            block.push(0x80);
            block.extend_from_slice(p);
            blocks.extend(element(0xA3, &block));
        }
        clusters.extend(element(0x1F43_B675, &blocks));
    }
    let segment = element(0x1853_8067, &[info, tracks, clusters].concat());
    std::fs::write(path, [ebml, segment].concat()).unwrap();
}

#[test]
fn webm_with_video_first_gives_its_opus_audio_at_48_khz() {
    let x = speech(16_000, 2.0);
    let path = scratch("browser.webm");
    webm_with_video_first(&path, &x, 16_000);
    let (y, sr) = load_audio(path.to_str().unwrap()).unwrap();
    assert_eq!(sr, 48_000);
    // Matroska carries no end trim that symphonia reads: up to one frame more
    let extra = y.len() as isize - 3 * x.len() as isize;
    assert!((0..=960).contains(&extra), "{extra}");
    let up: Vec<f32> = x.iter().flat_map(|&v| [v, v, v]).collect();
    let (corr, lag) = best_correlation(&up, &y, 480);
    eprintln!("webm opus: correlation {corr:.4} at {lag}");
    assert!(corr > 0.8 && lag.abs() <= 24, "{corr} at {lag}");
}

// ---------------------------------------------------- damaged and odd files

/// An MPEG-1 Layer III frame of silence: 128 kbit/s, 44.1 kHz, stereo, no
/// padding (417 bytes), its side information all zero.
fn silent_mp3_frame() -> Vec<u8> {
    let mut frame = vec![0xFF, 0xFB, 0x90, 0x00];
    frame.resize(417, 0);
    frame
}

#[test]
fn an_mp3_with_the_bytes_of_raw_aac_before_its_first_frame_is_still_an_mp3() {
    // FF F1 is the marker of raw AAC (ADTS); in front of an MP3 it once made
    // the file be read as AAC, and fail
    let mut bytes = vec![0xFF, 0xF1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
    for _ in 0..40 {
        bytes.extend(silent_mp3_frame());
    }
    let path = scratch("junk-first.mp3");
    std::fs::write(&path, &bytes).unwrap();
    let (y, sr) = load_audio(path.to_str().unwrap()).unwrap();
    assert_eq!(sr, 44_100);
    assert!(y.len() >= 30 * 1152, "{}", y.len());
    assert!(y.iter().all(|v| v.abs() < 1e-6));
}

#[test]
fn a_matroska_file_cut_short_gives_what_it_holds() {
    let full = std::fs::read(media("video-first-aac.mkv")).unwrap();
    let (whole, _) = load_audio(&media("video-first-aac.mkv")).unwrap();
    for percent in [50, 80, 99] {
        let path = scratch(&format!("cut-{percent}.mkv"));
        std::fs::write(&path, &full[..full.len() * percent / 100]).unwrap();
        let (y, sr) = load_audio(path.to_str().unwrap())
            .unwrap_or_else(|e| panic!("cut at {percent}%: {e:#}"));
        assert_eq!(sr, 48_000);
        assert!(
            !y.is_empty() && y.len() < whole.len(),
            "{percent}%: {}",
            y.len()
        );
        // what was read is the start of the whole, sample for sample
        assert_eq!(y[..], whole[..y.len()], "{percent}%");
    }
}

#[test]
fn an_audio_track_of_a_codec_not_read_is_named_as_such() {
    // a film's Matroska with AC-3 sound only
    let ebml = element(
        0x1A45_DFA3,
        &[text(0x4282, "matroska"), uint(0x4287, 4), uint(0x4285, 2)].concat(),
    );
    let info = element(0x1549_A966, &uint(0x2A_D7B1, 1_000_000));
    let ac3 = element(
        0xAE,
        &[
            uint(0xD7, 1),
            uint(0x73C5, 1),
            uint(0x83, 2),
            text(0x86, "A_AC3"),
            element(0xE1, &[float(0xB5, 48_000.0), uint(0x9F, 6)].concat()),
        ]
        .concat(),
    );
    let tracks = element(0x1654_AE6B, &ac3);
    let cluster = element(
        0x1F43_B675,
        &[
            uint(0xE7, 0),
            element(0xA3, &[0x81, 0, 0, 0x80, 0x0B, 0x77, 0, 0]),
        ]
        .concat(),
    );
    let path = scratch("film.mkv");
    std::fs::write(
        &path,
        [
            ebml,
            element(0x1853_8067, &[info, tracks, cluster].concat()),
        ]
        .concat(),
    )
    .unwrap();
    let e = load_audio(path.to_str().unwrap()).unwrap_err();
    assert!(
        format!("{e:#}").contains("codec this program cannot decode"),
        "{e:#}"
    );
}

#[test]
fn a_folder_that_cannot_be_written_in_says_so() {
    let gone = scratch("no-such-folder").join("voice.wav");
    let e = voice_isolator::audio::staging_path(gone.to_str().unwrap(), ".partial-").unwrap_err();
    let text = format!("{e:#}");
    assert!(
        text.contains("writing in") && !text.contains("No free"),
        "{text}"
    );
}

// CAF and AIFF-C as libsndfile and Apple write them.

struct Bits {
    bytes: Vec<u8>,
    used: u32,
}

impl Bits {
    fn put(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            if self.used.is_multiple_of(8) {
                self.bytes.push(0);
            }
            let bit = ((value >> i) & 1) as u8;
            *self.bytes.last_mut().unwrap() |= bit << (7 - self.used % 8);
            self.used += 1;
        }
    }
}

/// One ALAC packet of a mono 16-bit frame, stored uncompressed.
fn alac_packet(frame: &[i16]) -> Vec<u8> {
    let mut b = Bits {
        bytes: vec![],
        used: 0,
    };
    // a single channel element, instance 0, unused bits, not partial, no
    // shift, uncompressed
    b.put(0, 3);
    b.put(0, 4);
    b.put(0, 12);
    b.put(0, 1);
    b.put(0, 2);
    b.put(1, 1);
    for &s in frame {
        b.put(s as u16 as u32, 16);
    }
    // the end element
    b.put(7, 3);
    b.bytes
}

fn caf_chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = kind.to_vec();
    out.extend_from_slice(&(body.len() as i64).to_be_bytes());
    out.extend_from_slice(body);
    out
}

fn ber(mut v: u64) -> Vec<u8> {
    let mut out = vec![(v & 0x7f) as u8];
    v >>= 7;
    while v > 0 {
        out.insert(0, 0x80 | (v & 0x7f) as u8);
        v >>= 7;
    }
    out
}

#[test]
fn alac_in_caf_as_libsndfile_writes_it_is_read_and_trimmed() {
    // libsndfile pads the packet table past its entries and may leave a
    // byte after the last chunk; symphonia's reader stopped at both. The
    // packet table's priming and valid frames are taken off here.
    let x = speech(48_000, 1.0);
    let pcm: Vec<i16> = x.iter().map(|&v| (v * 32767.0).round() as i16).collect();
    let (frame, priming) = (4096usize, 100usize);
    let mut stream = vec![0i16; priming];
    stream.extend_from_slice(&pcm);
    let packets = stream.len().div_ceil(frame);
    stream.resize(packets * frame, 0);
    let encoded: Vec<Vec<u8>> = stream.chunks(frame).map(alac_packet).collect();

    let mut desc = 48_000f64.to_be_bytes().to_vec();
    desc.extend_from_slice(b"alac");
    for v in [1u32, 0, frame as u32, 1, 0] {
        desc.extend_from_slice(&v.to_be_bytes());
    }
    let mut kuki = (frame as u32).to_be_bytes().to_vec();
    kuki.extend_from_slice(&[0, 16, 40, 10, 14, 1]);
    kuki.extend_from_slice(&255u16.to_be_bytes());
    let biggest = encoded.iter().map(Vec::len).max().unwrap() as u32;
    for v in [biggest, 0, 48_000] {
        kuki.extend_from_slice(&v.to_be_bytes());
    }
    let mut pakt = (packets as i64).to_be_bytes().to_vec();
    pakt.extend_from_slice(&(pcm.len() as i64).to_be_bytes());
    pakt.extend_from_slice(&(priming as i32).to_be_bytes());
    let remainder = packets * frame - priming - pcm.len();
    pakt.extend_from_slice(&(remainder as i32).to_be_bytes());
    for p in &encoded {
        pakt.extend(ber(p.len() as u64));
    }
    pakt.extend_from_slice(&[0, 0]);
    let mut data = 0u32.to_be_bytes().to_vec();
    for p in &encoded {
        data.extend_from_slice(p);
    }
    let mut file = b"caff\x00\x01\x00\x00".to_vec();
    file.extend(caf_chunk(b"desc", &desc));
    file.extend(caf_chunk(b"kuki", &kuki));
    file.extend(caf_chunk(b"pakt", &pakt));
    file.extend(caf_chunk(b"data", &data));
    file.push(0);
    let path = scratch("libsndfile-alac.caf");
    std::fs::write(&path, &file).unwrap();

    let (y, sr) = load_audio(path.to_str().unwrap()).unwrap();

    assert_eq!((sr, y.len()), (48_000, pcm.len()));
    let worst = y
        .iter()
        .zip(&pcm)
        .map(|(a, &b)| (a - b as f32 / 32768.0).abs())
        .fold(0f32, f32::max);
    assert!(worst < 1e-6, "{worst}");
}

#[test]
fn float_aiff_c_with_its_type_in_upper_case_is_read() {
    // Apple and libsndfile write the float type as FL32; symphonia took
    // only fl32
    let x = speech(48_000, 0.5);
    let mut comm = 1u16.to_be_bytes().to_vec();
    comm.extend_from_slice(&(x.len() as u32).to_be_bytes());
    comm.extend_from_slice(&32u16.to_be_bytes());
    comm.extend_from_slice(&[0x40, 0x0e, 0xbb, 0x80, 0, 0, 0, 0, 0, 0]);
    comm.extend_from_slice(b"FL32");
    // its name, a Pascal string padded to an even length
    comm.extend_from_slice(b"\x0c32-bit float\x00");
    let mut ssnd = vec![0u8; 8];
    for v in &x {
        ssnd.extend_from_slice(&v.to_be_bytes());
    }
    let mut body = b"AIFC".to_vec();
    for (kind, chunk) in [
        (b"FVER", &0xa280_5140u32.to_be_bytes()[..]),
        (b"COMM", &comm[..]),
        (b"SSND", &ssnd[..]),
    ] {
        body.extend_from_slice(kind);
        body.extend_from_slice(&(chunk.len() as u32).to_be_bytes());
        body.extend_from_slice(chunk);
    }
    let mut file = b"FORM".to_vec();
    file.extend_from_slice(&(body.len() as u32).to_be_bytes());
    file.extend(body);
    let path = scratch("float.aifc");
    std::fs::write(&path, &file).unwrap();

    let (y, sr) = load_audio(path.to_str().unwrap()).unwrap();

    assert_eq!((sr, y), (48_000, x));
}

// An Ogg file with another stream beside the Opus one, as a video in Ogg
// has: its first page and its last page are the other stream's.

fn ogg_crc(bytes: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in bytes {
        crc ^= (b as u32) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04c1_1db7
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn ogg_page(flags: u8, granule: i64, serial: u32, sequence: u32, body: &[u8]) -> Vec<u8> {
    assert!(body.len() < 255);
    let mut page = b"OggS\x00".to_vec();
    page.push(flags);
    page.extend_from_slice(&granule.to_le_bytes());
    page.extend_from_slice(&serial.to_le_bytes());
    page.extend_from_slice(&sequence.to_le_bytes());
    page.extend_from_slice(&[0; 4]);
    page.push(1);
    page.push(body.len() as u8);
    page.extend_from_slice(body);
    let crc = ogg_crc(&page);
    page[22..26].copy_from_slice(&crc.to_le_bytes());
    page
}

#[test]
fn the_opus_length_is_read_from_the_opus_stream_of_a_file_with_another() {
    let x = speech(48_000, 1.5);
    let path = scratch("with-other-stream.ogg");
    ogg_opus(&path, &x, 48_000, 1, false);
    let opus = std::fs::read(&path).unwrap();
    // a stream no decoder here knows: its header page first, its last page
    // last, with a granule position that is no count of Opus samples
    let other = 0x5eed_u32;
    let mut file = ogg_page(0x02, 0, other, 0, b"\x80unknown codec");
    file.extend_from_slice(&opus);
    file.extend(ogg_page(0x04, 4_000, other, 1, b"end"));
    std::fs::write(&path, &file).unwrap();

    let (y, sr) = load_audio(path.to_str().unwrap()).unwrap();

    assert_eq!((sr, y.len()), (48_000, x.len()));
}

/// The pages of an Ogg file, whole.
fn ogg_pages(file: &[u8]) -> Vec<Vec<u8>> {
    let mut pages = vec![];
    let mut at = 0;
    while at < file.len() {
        let segments = file[at + 26] as usize;
        let body: usize = file[at + 27..at + 27 + segments]
            .iter()
            .map(|&s| s as usize)
            .sum();
        let end = at + 27 + segments + body;
        pages.push(file[at..end].to_vec());
        at = end;
    }
    pages
}

#[test]
fn a_voice_note_of_one_page_with_another_streams_page_after_it_is_read_whole() {
    // symphonia's reader, having looked for the end of the file, gave none of
    // the only Opus page's packets: "no audio"; read again without seeking
    let x = speech(48_000, 0.7);
    let path = scratch("note-with-other-stream.ogg");
    ogg_opus(&path, &x, 48_000, 1, true);
    let opus = std::fs::read(&path).unwrap();
    let other = 0x0bad_f00d_u32;
    let mut file = ogg_page(0x02, 0, other, 0, b"\x80unknown codec");
    file.extend_from_slice(&opus);
    file.extend(ogg_page(0x04, 100, other, 1, b"end"));
    std::fs::write(&path, &file).unwrap();

    let (y, sr) = load_audio(path.to_str().unwrap()).unwrap();

    assert_eq!((sr, y.len()), (48_000, x.len()));
    let (corr, lag) = best_correlation(&x, &y, 240);
    assert!(corr > 0.85 && lag.abs() <= 24, "{corr} at {lag}");
}

#[test]
fn an_opus_stream_whose_last_page_is_followed_by_another_streams_is_trimmed() {
    // the other stream's pages between the Opus ones and after the last:
    // the length is the Opus stream's last page's, wherever that page is
    let x = speech(48_000, 1.5);
    let path = scratch("interleaved.ogg");
    ogg_opus(&path, &x, 48_000, 1, false);
    let pages = ogg_pages(&std::fs::read(&path).unwrap());
    assert!(pages.len() > 3, "{}", pages.len());
    let other = 0x0bad_f00d_u32;
    let mut file = ogg_page(0x02, 0, other, 0, b"\x80unknown codec");
    let last = pages.len() - 1;
    for (i, page) in pages.iter().enumerate() {
        if i == last {
            file.extend(ogg_page(0, 10, other, 1, b"middle"));
        }
        file.extend_from_slice(page);
    }
    file.extend(ogg_page(0x04, 11, other, 2, b"end"));
    std::fs::write(&path, &file).unwrap();

    let (y, sr) = load_audio(path.to_str().unwrap()).unwrap();

    assert_eq!((sr, y.len()), (48_000, x.len()));
}
