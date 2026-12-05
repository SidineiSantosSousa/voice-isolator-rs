//! What symphonia 0.5's readers get wrong in files other programs write,
//! read here from the file's own bytes.
//!
//! - **CAF**: its reader stops at a packet table longer than its entries
//!   (libsndfile pads it) and at bytes after the last chunk, with "end of
//!   stream"; and it trims neither the encoder's priming frames nor the
//!   padding of the last packet. The file is shown to it rebuilt (`Caf`),
//!   and the samples are cut to what the packet table says.
//! - **AIFF-C**: its reader takes the float compression types only in
//!   lower case (`fl32`); Apple and libsndfile write `FL32`. The four bytes
//!   are shown to it in lower case (`aifc_float_patch`).
//! - **Ogg Opus**: in a stream of one page its reader gets the start delay
//!   wrong and keeps the last packet's padding, and so it does when another
//!   stream's page ends the file: the samples are cut to the last granule
//!   position less the pre-skip (`ogg_opus_length`). And when another
//!   stream's page follows the only page of an Opus stream, its reader,
//!   having looked for the end of the file, never gives that page's
//!   packets: such a file is read again without seeking (`audio.rs`).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

/// The largest chunk read whole into memory: a packet table of a long file
/// is a few hundred kilobytes.
const MAX_CHUNK: u64 = 64 << 20;

fn read_exact_at(file: &mut File, at: u64, buf: &mut [u8]) -> Option<()> {
    file.seek(SeekFrom::Start(at)).ok()?;
    file.read_exact(buf).ok()
}

/// A CAF file as its chunks say: the ones symphonia needs, rebuilt, and
/// where the audio bytes are.
#[derive(Debug)]
pub struct Caf {
    /// "caff", the description, the magic cookie, the channel layout, the
    /// packet table cut to its entries, and the data chunk's header; the
    /// audio bytes follow it.
    pub head: Vec<u8>,
    /// Where the audio bytes start in the file, and how many there are.
    pub data_at: u64,
    pub data_len: u64,
    /// The description's sample rate.
    pub rate: f64,
    /// From the packet table: the encoder's priming frames and the frames
    /// that are the recording.
    pub trim: Option<(u64, u64)>,
}

fn varint(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    for _ in 0..10 {
        let b = *bytes.get(*at)?;
        *at += 1;
        v = (v << 7) | (b & 0x7f) as u64;
        if b & 0x80 == 0 {
            return Some(v);
        }
    }
    None
}

fn chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + body.len());
    out.extend_from_slice(kind);
    out.extend_from_slice(&(body.len() as i64).to_be_bytes());
    out.extend_from_slice(body);
    out
}

/// Reads a CAF file's chunks; `None` if it is not one, or is one this
/// cannot make sense of (left to symphonia as it is).
pub fn read_caf(file: &mut File) -> Option<Caf> {
    let len = file.metadata().ok()?.len();
    let mut magic = [0u8; 8];
    read_exact_at(file, 0, &mut magic)?;
    if &magic[..4] != b"caff" {
        return None;
    }
    let (mut desc, mut kuki, mut chan, mut pakt) = (None, None, None, None);
    let mut data = None;
    let mut at = 8u64;
    while at + 12 <= len {
        let mut header = [0u8; 12];
        read_exact_at(file, at, &mut header)?;
        let kind: [u8; 4] = header[..4].try_into().ok()?;
        let size = i64::from_be_bytes(header[4..].try_into().ok()?);
        let body = at + 12;
        if &kind == b"data" {
            // an edit count, then the audio; a size of -1: up to the end
            let available = len.saturating_sub(body + 4);
            let data_len = if size < 0 {
                available
            } else {
                (size as u64).saturating_sub(4).min(available)
            };
            data = Some((body + 4, data_len));
            if size < 0 {
                break;
            }
        } else if matches!(&kind, b"desc" | b"kuki" | b"chan" | b"pakt") {
            if !(0..=MAX_CHUNK as i64).contains(&size) || body + size as u64 > len {
                return None;
            }
            let mut bytes = vec![0u8; size as usize];
            read_exact_at(file, body, &mut bytes)?;
            let slot = match &kind {
                b"desc" => &mut desc,
                b"kuki" => &mut kuki,
                b"chan" => &mut chan,
                _ => &mut pakt,
            };
            slot.get_or_insert(bytes);
        }
        if size < 0 {
            return None;
        }
        at = body.checked_add(size as u64)?;
    }
    let desc: Vec<u8> = desc?;
    let (data_at, data_len) = data?;
    if desc.len() != 32 {
        return None;
    }
    let rate = f64::from_be_bytes(desc[..8].try_into().ok()?);
    let bytes_per_packet = u32::from_be_bytes(desc[16..20].try_into().ok()?);
    let frames_per_packet = u32::from_be_bytes(desc[20..24].try_into().ok()?);

    let mut head = magic.to_vec();
    head.extend(chunk(b"desc", &desc));
    if let Some(k) = &kuki {
        head.extend(chunk(b"kuki", k));
    }
    if let Some(c) = &chan {
        head.extend(chunk(b"chan", c));
    }
    let mut trim = None;
    if let Some(p) = &pakt {
        if p.len() < 24 {
            return None;
        }
        let packets = i64::from_be_bytes(p[..8].try_into().ok()?);
        let valid = i64::from_be_bytes(p[8..16].try_into().ok()?);
        let priming = i32::from_be_bytes(p[16..20].try_into().ok()?);
        if packets < 0 || valid < 0 || priming < 0 {
            return None;
        }
        // the entries: a size where packets vary in size, a frame count
        // where they vary in length
        let mut end = 24usize;
        for _ in 0..packets {
            if bytes_per_packet == 0 {
                varint(p, &mut end)?;
            }
            if frames_per_packet == 0 {
                varint(p, &mut end)?;
            }
            if bytes_per_packet != 0 && frames_per_packet != 0 {
                break;
            }
        }
        head.extend(chunk(b"pakt", &p[..end]));
        // a table of zeros (a stream written without one) trims nothing
        if valid > 0 {
            trim = Some((priming as u64, valid as u64));
        }
    }
    head.extend_from_slice(b"data");
    head.extend_from_slice(&((data_len + 4) as i64).to_be_bytes());
    head.extend_from_slice(&0u32.to_be_bytes());
    Some(Caf {
        head,
        data_at,
        data_len,
        rate,
        trim,
    })
}

/// Where an AIFF-C file's compression type is, and what to read there
/// instead, when it is `FL32` or `FL64`.
pub fn aifc_float_patch(file: &mut File) -> Option<(u64, [u8; 4])> {
    let len = file.metadata().ok()?.len();
    let mut form = [0u8; 12];
    read_exact_at(file, 0, &mut form)?;
    if &form[..4] != b"FORM" || &form[8..] != b"AIFC" {
        return None;
    }
    let mut at = 12u64;
    while at + 8 <= len {
        let mut header = [0u8; 8];
        read_exact_at(file, at, &mut header)?;
        let size = u32::from_be_bytes(header[4..].try_into().ok()?) as u64;
        if &header[..4] == b"COMM" {
            // channels (2), frames (4), sample size (2), rate (10), then the
            // compression type
            let type_at = at + 8 + 18;
            let mut kind = [0u8; 4];
            read_exact_at(file, type_at, &mut kind)?;
            return match &kind {
                b"FL32" => Some((type_at, *b"fl32")),
                b"FL64" => Some((type_at, *b"fl64")),
                _ => None,
            };
        }
        // chunks are padded to an even size
        at += 8 + size + (size & 1);
    }
    None
}

/// Whether a file is an Ogg file.
pub fn is_ogg(file: &mut File) -> bool {
    let mut magic = [0u8; 4];
    read_exact_at(file, 0, &mut magic).is_some() && &magic == b"OggS"
}

/// The byte ranges of an Ogg file's pages that belong to its audio streams
/// (Opus, Vorbis, FLAC, Speex), adjacent ones joined; `None` if it is not an
/// Ogg file or has no other stream's page to leave out. The walk stops at
/// the first thing that is not a page (a file cut short).
pub fn ogg_audio_pages(file: &mut File) -> Option<Vec<(u64, u64)>> {
    if !is_ogg(file) {
        return None;
    }
    let len = file.metadata().ok()?.len();
    let mut audio = vec![];
    let mut ranges: Vec<(u64, u64)> = vec![];
    let mut left_out = false;
    let mut at = 0u64;
    while at + 27 <= len {
        let mut header = [0u8; 27];
        read_exact_at(file, at, &mut header)?;
        if &header[..4] != b"OggS" {
            break;
        }
        let serial = u32::from_le_bytes(header[14..18].try_into().ok()?);
        let mut table = vec![0u8; header[26] as usize];
        if read_exact_at(file, at + 27, &mut table).is_none() {
            break;
        }
        let body_at = at + 27 + table.len() as u64;
        let size = 27 + table.len() as u64 + table.iter().map(|&s| s as u64).sum::<u64>();
        if header[5] & 0x02 != 0 {
            // a stream's first page: its first packet says what it is
            let mut start = [0u8; 8];
            let n = (size - 27 - table.len() as u64).min(8) as usize;
            if read_exact_at(file, body_at, &mut start[..n]).is_some() {
                let kind = &start[..n];
                if kind.starts_with(b"OpusHead")
                    || kind.starts_with(b"\x01vorbis")
                    || kind.starts_with(b"\x7fFLAC")
                    || kind.starts_with(b"Speex")
                {
                    audio.push(serial);
                }
            }
        }
        if audio.contains(&serial) {
            match ranges.last_mut() {
                Some(last) if last.0 + last.1 == at => last.1 += size,
                _ => ranges.push((at, size)),
            }
        } else {
            left_out = true;
        }
        at += size;
    }
    (left_out && !ranges.is_empty()).then_some(ranges)
}

/// The CRC of an Ogg page: CRC-32, polynomial 0x04c11db7, not reflected,
/// over the page with its CRC field as zeros.
fn ogg_crc(page: &[u8]) -> u32 {
    let mut crc = 0u32;
    for (i, &b) in page.iter().enumerate() {
        let b = if (22..26).contains(&i) { 0 } else { b };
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

/// How far back from the end of a file the last page of a stream is looked
/// for: other streams' pages (a video's) may come after it.
const OGG_TAIL: u64 = 8 << 20;

/// An Ogg Opus stream's length in samples at 48 kHz, as its last page
/// says: the granule position less the header's pre-skip. `serial` is the
/// stream's (symphonia's track id): an Ogg file may hold other streams, a
/// video's among them, whose granule positions count otherwise, and whose
/// pages may follow the stream's last one. The page is the last whole one of
/// the stream in the file's last 8 MB, its CRC checked. `None` if there is
/// none.
pub fn ogg_opus_length(file: &mut File, serial: u32, pre_skip: u64) -> Option<u64> {
    if !is_ogg(file) {
        return None;
    }
    let len = file.metadata().ok()?.len();
    let serial = serial.to_le_bytes();
    let tail_len = len.min(OGG_TAIL);
    let mut tail = vec![0u8; tail_len as usize];
    read_exact_at(file, len - tail_len, &mut tail)?;
    for start in (0..tail.len().saturating_sub(26)).rev() {
        let page = &tail[start..];
        if &page[..4] != b"OggS" || page[4] != 0 || page[14..18] != serial {
            continue;
        }
        let segments = page[26] as usize;
        let Some(table) = page.get(27..27 + segments) else {
            continue;
        };
        let size = 27 + segments + table.iter().map(|&s| s as usize).sum::<usize>();
        let Some(page) = page.get(..size) else {
            continue;
        };
        if ogg_crc(page) != u32::from_le_bytes(page[22..26].try_into().ok()?) {
            continue;
        }
        let granule = i64::from_le_bytes(page[6..14].try_into().ok()?);
        // -1: no packet ends on this page; an earlier one says
        if granule >= 0 {
            return Some((granule as u64).saturating_sub(pre_skip));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ogg_page_crc_is_the_one_of_the_format() {
        // the first page of an Ogg Opus file that libsndfile reads (libogg
        // checks the CRC): OpusHead, serial 0x664b6e53, CRC 0xe3c32c86
        let mut page = b"OggS\x00\x02".to_vec();
        page.extend_from_slice(&0i64.to_le_bytes());
        page.extend_from_slice(&0x664b_6e53u32.to_le_bytes());
        page.extend_from_slice(&0u32.to_le_bytes());
        page.extend_from_slice(&0xe3c3_2c86u32.to_le_bytes());
        page.push(1);
        page.push(19);
        page.extend_from_slice(b"OpusHead\x01\x01\x38\x01\x80\xbb\x00\x00\x00\x00\x00");
        assert_eq!(page.len(), 47);

        assert_eq!(ogg_crc(&page), 0xe3c3_2c86);
    }

    #[test]
    fn a_varint_is_read_seven_bits_at_a_time() {
        let bytes = [0x05, 0x81, 0x00, 0xff, 0x7f];
        let mut at = 0;
        assert_eq!(varint(&bytes, &mut at), Some(5));
        assert_eq!(varint(&bytes, &mut at), Some(128));
        assert_eq!(varint(&bytes, &mut at), Some(0x3fff));
        assert_eq!(at, 5);
        assert_eq!(varint(&[0x80], &mut 0), None);
    }
}
