//! Opus for symphonia 0.5: a `Decoder` for `CODEC_TYPE_OPUS`, on the
//! pure-Rust `opus-pure` crate (BSD-3-Clause, no build script, no C).
//!
//! symphonia 0.5's Ogg, Matroska/WebM and MP4 readers already hand out Opus
//! tracks (WhatsApp voice notes are Ogg Opus; so is most WebM audio); only
//! the decoder is missing from symphonia itself.
//!
//! - The output is always 48 kHz, which is what Opus codes at whatever the
//!   header says the input was.
//! - The pre-skip (the encoder's look-ahead at the start) is read from the
//!   OpusHead in `extra_data` and dropped here. symphonia 0.5.5's Ogg reader
//!   does not trim it, and the `delay` it reports is wrong for files of one
//!   page (short voice notes); its Matroska reader ignores CodecDelay.
//! - `packet.trim_start` is ignored on purpose: the Ogg reader's start trim
//!   mixes up end padding and start delay, and honouring it would cut real
//!   audio at the start of one-page files. `packet.trim_end`, the padding of
//!   the last packet, is honoured.
//! - Surround files (mapping family 1) decode with the standard layout of
//!   their channel count; one whose streams differ from it is refused with a
//!   clear message rather than failing on every packet. The order of the
//!   channels does not matter here: they are averaged to mono.

use symphonia::core::audio::{
    AsAudioBufferRef, AudioBuffer, AudioBufferRef, Channels, Signal, SignalSpec,
};
use symphonia::core::codecs::{
    CodecDescriptor, CodecParameters, Decoder, DecoderOptions, FinalizeResult, CODEC_TYPE_OPUS,
};
use symphonia::core::errors::{decode_error, unsupported_error, Error, Result};
use symphonia::core::formats::Packet;
use symphonia::core::support_codec;

const RATE: usize = 48_000;
/// 120 ms, the longest Opus packet, at 48 kHz.
const MAX_FRAME: usize = 5760;

/// The decoder of a mono or stereo stream, or of a surround one (boxed: a
/// single-stream decoder is large, and the other holds several).
enum Inner {
    Single(Box<opus_pure::OpusDecoder>),
    Multi(Box<opus_pure::OpusMSDecoder>),
}

pub struct OpusDecoder {
    params: CodecParameters,
    inner: Inner,
    channels: usize,
    /// Samples (per channel) still to drop at the start.
    skip_left: usize,
    pcm: Vec<f32>,
    buf: AudioBuffer<f32>,
}

/// What the decoder needs of an identification header.
#[derive(Debug, PartialEq)]
struct Head {
    channels: usize,
    pre_skip: usize,
    gain_q8: i16,
    family: u8,
    /// Streams and coupled streams, for mapping families other than 0.
    streams: Option<(usize, usize)>,
}

/// An OpusHead as Ogg and Matroska carry it (version 1, little-endian), or
/// the MP4 'dOps' box, which symphonia's MP4 reader hands over as "OpusHead"
/// followed by the box (version 0, big-endian fields).
fn parse_head(extra: &[u8]) -> Option<Head> {
    if extra.len() < 19 || &extra[..8] != b"OpusHead" {
        return None;
    }
    let big_endian = extra[8] == 0;
    let u16_at = |i: usize| {
        let b = [extra[i], extra[i + 1]];
        if big_endian {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        }
    };
    let family = extra[18];
    Some(Head {
        channels: extra[9] as usize,
        pre_skip: u16_at(10) as usize,
        gain_q8: u16_at(16) as i16,
        family,
        streams: (family != 0 && extra.len() >= 21)
            .then(|| (extra[19] as usize, extra[20] as usize)),
    })
}

/// A channel set of `n` channels, for the buffer: only the count matters to
/// the caller, which averages them.
fn layout(n: usize) -> Channels {
    match n {
        1 => Channels::FRONT_LEFT,
        2 => Channels::FRONT_LEFT | Channels::FRONT_RIGHT,
        _ => Channels::from_bits_truncate((1u32 << n) - 1),
    }
}

impl Decoder for OpusDecoder {
    fn try_new(params: &CodecParameters, _options: &DecoderOptions) -> Result<Self> {
        let head = match params.extra_data.as_deref().and_then(parse_head) {
            Some(h) => h,
            // a track without an identification header (rare): RFC 7845's
            // defaults for mono and stereo
            None => Head {
                channels: params.channels.map(|c| c.count()).unwrap_or(2),
                pre_skip: params.delay.unwrap_or(0) as usize,
                gain_q8: 0,
                family: 0,
                streams: None,
            },
        };
        let channels = head.channels;
        if channels == 0 || channels > 8 {
            return unsupported_error("opus: unsupported channel count");
        }
        let inner = if head.family == 0 && channels <= 2 {
            let mut d = opus_pure::OpusDecoder::new(RATE as i32, channels)
                .map_err(|_| Error::Unsupported("opus: the decoder could not be made"))?;
            d.gain_q8 = i32::from(head.gain_q8);
            Inner::Single(Box::new(d))
        } else {
            let standard = opus_pure::ChannelLayout::surround(channels, head.family)
                .map_err(|_| Error::Unsupported("opus: unsupported channel mapping"))?;
            if let Some(streams) = head.streams {
                if streams != (standard.nb_streams, standard.nb_coupled_streams) {
                    return unsupported_error("opus: non-standard channel mapping");
                }
            }
            let mut d = opus_pure::OpusMSDecoder::new(RATE as i32, channels, head.family)
                .map_err(|_| Error::Unsupported("opus: unsupported channel mapping"))?;
            for stream in d.streams_mut() {
                stream.gain_q8 = i32::from(head.gain_q8);
            }
            Inner::Multi(Box::new(d))
        };
        let mut params = params.clone();
        params.with_sample_rate(RATE as u32);
        Ok(OpusDecoder {
            params,
            inner,
            channels,
            skip_left: head.pre_skip,
            pcm: vec![0.0; MAX_FRAME * channels],
            buf: AudioBuffer::new(
                MAX_FRAME as u64,
                SignalSpec::new(RATE as u32, layout(channels)),
            ),
        })
    }

    fn supported_codecs() -> &'static [CodecDescriptor] {
        &[support_codec!(CODEC_TYPE_OPUS, "opus", "Opus (opus-pure)")]
    }

    fn reset(&mut self) {
        // after a seek: a fresh state (the header gain is kept) and no
        // pre-skip; RFC 7845 asks for some pre-roll instead
        let _ = match &mut self.inner {
            Inner::Single(d) => d.reset_state(),
            Inner::Multi(d) => d.reset_state(),
        };
        self.skip_left = 0;
    }

    fn codec_params(&self) -> &CodecParameters {
        &self.params
    }

    fn decode(&mut self, packet: &Packet) -> Result<AudioBufferRef<'_>> {
        let data = packet.buf();
        let decoded = match &mut self.inner {
            Inner::Single(d) => d.decode(data, MAX_FRAME, &mut self.pcm),
            Inner::Multi(d) => d.decode(data, MAX_FRAME, &mut self.pcm),
        };
        let Ok(n) = decoded else {
            self.buf.clear();
            return decode_error("opus: invalid packet");
        };
        // the pre-skip at the start, the reader's end trim at the end
        let start = self.skip_left.min(n);
        self.skip_left -= start;
        let end = n - (packet.trim_end as usize).min(n - start);
        let ch = self.channels;
        self.buf.clear();
        self.buf.render_reserved(Some(end - start));
        for c in 0..ch {
            for (i, s) in self.buf.chan_mut(c).iter_mut().enumerate() {
                *s = self.pcm[(start + i) * ch + c];
            }
        }
        Ok(self.buf.as_audio_buffer_ref())
    }

    fn finalize(&mut self) -> FinalizeResult {
        FinalizeResult::default()
    }

    fn last_decoded(&self) -> AudioBufferRef<'_> {
        self.buf.as_audio_buffer_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head_bytes(version: u8, channels: u8, pre_skip: u16, gain: i16, family: u8) -> Vec<u8> {
        let mut h = b"OpusHead".to_vec();
        h.push(version);
        h.push(channels);
        let le = version != 0;
        let put16 = |h: &mut Vec<u8>, v: u16| {
            h.extend_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() })
        };
        put16(&mut h, pre_skip);
        h.extend_from_slice(&48_000u32.to_le_bytes());
        put16(&mut h, gain as u16);
        h.push(family);
        h
    }

    #[test]
    fn the_header_is_read_in_both_byte_orders() {
        let ogg = parse_head(&head_bytes(1, 2, 312, -256, 0)).unwrap();
        assert_eq!(
            ogg,
            Head {
                channels: 2,
                pre_skip: 312,
                gain_q8: -256,
                family: 0,
                streams: None
            }
        );
        let mp4 = parse_head(&head_bytes(0, 1, 3840, 0, 0)).unwrap();
        assert_eq!((mp4.channels, mp4.pre_skip), (1, 3840));
        // surround: the stream counts follow the family
        let mut surround = head_bytes(1, 6, 312, 0, 1);
        surround.extend_from_slice(&[4, 2, 0, 4, 1, 2, 3, 5]);
        assert_eq!(parse_head(&surround).unwrap().streams, Some((4, 2)));
        assert_eq!(parse_head(b"OpusTags........."), None);
        assert_eq!(parse_head(b"OpusHead"), None);
    }
}
