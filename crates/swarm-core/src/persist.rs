//! Durable storage primitives: checksummed append-only frame logs and atomic snapshot files.
//!
//! Frame = `len: u32 LE | checksum: first 8 bytes of blake3(payload) | payload (postcard)`.
//! On open, a torn or corrupt tail (partial write at crash) is truncated away; everything
//! before it is intact by construction (append-only, one `write_all` per frame).
//!
//! Durability: each frame is handed to the OS with one `write` before the effects it
//! describes run, so a process crash (kill -9) loses nothing; with `Durability::Fsync` every
//! frame is also `fdatasync`ed, which additionally survives power loss.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde::de::DeserializeOwned;

const HEADER: usize = 12;
/// Upper bound for one frame; larger lengths are treated as corruption.
pub const MAX_FRAME: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Durability {
    /// write(2) per record; survives process crashes, not power loss.
    #[default]
    OsBuffered,
    /// write(2) + fdatasync per record.
    Fsync,
}

fn checksum(payload: &[u8]) -> [u8; 8] {
    let mut c = [0u8; 8];
    c.copy_from_slice(&blake3::hash(payload).as_bytes()[..8]);
    c
}

pub fn encode<T: Serialize>(value: &T) -> io::Result<Vec<u8>> {
    postcard::to_stdvec(value).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> io::Result<T> {
    postcard::from_bytes(bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn frame(payload: &[u8]) -> io::Result<Vec<u8>> {
    if payload.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "frame payload of {} bytes exceeds MAX_FRAME ({MAX_FRAME})",
                payload.len()
            ),
        ));
    }
    let len = u32::try_from(payload.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "frame length overflows u32"))?;
    let mut out = Vec::with_capacity(HEADER + payload.len());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&checksum(payload));
    out.extend_from_slice(payload);
    Ok(out)
}

fn parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

fn sync_dir(dir: &Path) -> io::Result<()> {
    let d = File::open(dir)?;
    d.sync_all()
}

/// Splits `bytes` into valid frames; returns payload ranges and the length of the valid prefix.
fn scan(bytes: &[u8]) -> (Vec<(usize, usize)>, usize) {
    let mut frames = Vec::new();
    let mut pos = 0;
    while bytes.len() - pos >= HEADER {
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().expect("4 bytes")) as usize;
        if len > MAX_FRAME || bytes.len() - pos - HEADER < len {
            break;
        }
        let start = pos + HEADER;
        if checksum(&bytes[start..start + len]) != bytes[pos + 4..pos + HEADER] {
            break;
        }
        frames.push((start, start + len));
        pos = start + len;
    }
    (frames, pos)
}

/// Reads the intact records of a log without opening it for writing (safe while another
/// handle appends to it; a torn tail is ignored, not truncated).
pub fn read_log<T: DeserializeOwned>(path: &Path) -> io::Result<Vec<T>> {
    let bytes = fs::read(path)?;
    let (frames, _) = scan(&bytes);
    let mut records = Vec::with_capacity(frames.len());
    for (s, e) in frames {
        match decode(&bytes[s..e]) {
            Ok(r) => records.push(r),
            Err(_) => break,
        }
    }
    Ok(records)
}

/// Append-only log of typed records.
pub struct FrameLog {
    file: File,
    durability: Durability,
}

impl std::fmt::Debug for FrameLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrameLog")
            .field("durability", &self.durability)
            .finish()
    }
}

impl FrameLog {
    /// Opens (creating) the log, truncates a torn tail, and returns all intact records.
    pub fn open<T: DeserializeOwned>(
        path: &Path,
        durability: Durability,
    ) -> io::Result<(Self, Vec<T>)> {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        let mut file = OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        let (frames, valid) = scan(&bytes);
        let mut records = Vec::with_capacity(frames.len());
        let mut valid_len = valid;
        for (s, e) in frames {
            match decode(&bytes[s..e]) {
                Ok(r) => records.push(r),
                Err(_) => {
                    // Checksum ok but undecodable: format change or bug; stop here.
                    valid_len = s - HEADER;
                    break;
                }
            }
        }
        if valid_len < bytes.len() {
            file.set_len(valid_len as u64)?;
            file.sync_all()?;
        }
        Ok((Self { file, durability }, records))
    }

    pub fn append<T: Serialize>(&mut self, record: &T) -> io::Result<()> {
        let payload = encode(record)?;
        let framed = frame(&payload)?;
        self.file.write_all(&framed)?;
        if self.durability == Durability::Fsync {
            self.file.sync_data()?;
        }
        Ok(())
    }

    pub fn sync(&self) -> io::Result<()> {
        self.file.sync_data()
    }
}

/// Writes `value` as one checksummed frame to `path` atomically (tmp + fsync + rename + dir fsync).
pub fn write_snapshot<T: Serialize>(path: &Path, value: &T) -> io::Result<()> {
    let framed = frame(&encode(value)?)?;
    let dir = parent_dir(path);
    fs::create_dir_all(dir)?;
    let tmp = tmp_path(path);
    {
        let mut f = File::create(&tmp)?;
        f.write_all(&framed)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    sync_dir(dir)?;
    Ok(())
}

/// Reads a snapshot written by [`write_snapshot`]. `Ok(None)` if absent; `Err` if corrupt.
pub fn read_snapshot<T: DeserializeOwned>(path: &Path) -> io::Result<Option<T>> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let (frames, valid) = scan(&bytes);
    match frames.as_slice() {
        [(s, e)] if valid == bytes.len() => decode(&bytes[*s..*e]).map(Some),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corrupt snapshot",
        )),
    }
}

pub fn tmp_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".tmp");
    PathBuf::from(s)
}

/// Replaces `path` with the records in `records` atomically, returning the reopened log.
pub fn rewrite_log<T: Serialize>(
    path: &Path,
    records: &[T],
    durability: Durability,
) -> io::Result<FrameLog> {
    let dir = parent_dir(path);
    fs::create_dir_all(dir)?;
    let mut framed = Vec::with_capacity(records.len());
    for r in records {
        framed.push(frame(&encode(r)?)?);
    }
    let tmp = tmp_path(path);
    {
        let mut f = File::create(&tmp)?;
        for buf in &framed {
            f.write_all(buf)?;
        }
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    sync_dir(dir)?;
    let file = OpenOptions::new().append(true).open(path)?;
    Ok(FrameLog { file, durability })
}

/// Fresh test directory `<temp>/<prefix>-<pid>`, removed with its contents on drop (also
/// when the test panics).
#[cfg(test)]
pub(crate) struct TestDir(pub std::path::PathBuf);

#[cfg(test)]
impl TestDir {
    pub(crate) fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        TestDir(dir)
    }
}

#[cfg(test)]
impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame that claims more than `MAX_FRAME` bytes is refused even when its checksum matches: the
    /// bound is what keeps a corrupt or hostile header from making the reader decode up to the file's
    /// size. Unpinned until the 2026-11-11 sweep (`runs/mutation/persist-guards-20261111/`) dropped it.
    #[test]
    fn a_frame_claiming_more_than_max_frame_is_refused() {
        let len = MAX_FRAME + 1;
        let payload = vec![0u8; len];
        assert!(
            frame(&payload).is_err(),
            "encoding a frame larger than MAX_FRAME must fail at write time"
        );
        let mut bytes = Vec::with_capacity(HEADER + len);
        bytes.extend_from_slice(&(len as u32).to_le_bytes());
        bytes.extend_from_slice(&checksum(&payload));
        bytes.extend_from_slice(&payload);
        let (frames, valid) = scan(&bytes);
        assert!(
            frames.is_empty(),
            "a frame larger than MAX_FRAME must be refused"
        );
        assert_eq!(valid, 0, "nothing valid was consumed");
    }

    #[test]
    fn torn_tail_is_truncated_and_log_stays_appendable() {
        let guard = TestDir::new("persist-test");
        let dir = &guard.0;
        let path = dir.join("log");
        {
            let (mut log, recs) = FrameLog::open::<u64>(&path, Durability::OsBuffered).unwrap();
            assert!(recs.is_empty());
            for i in 0..3u64 {
                log.append(&i).unwrap();
            }
        }
        // Simulate a crash in the middle of writing a 4th frame.
        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(&frame(&encode(&99u64).unwrap()).unwrap()[..7])
            .unwrap();
        drop(f);
        {
            let (mut log, recs) = FrameLog::open::<u64>(&path, Durability::OsBuffered).unwrap();
            assert_eq!(recs, vec![0, 1, 2]);
            log.append(&3u64).unwrap();
        }
        // Flip a payload byte of record 1: records after the corruption are not trusted.
        let mut bytes = fs::read(&path).unwrap();
        let second_payload = 2 * HEADER + encode(&0u64).unwrap().len();
        bytes[second_payload] ^= 0xff;
        fs::write(&path, &bytes).unwrap();
        let (_, recs) = FrameLog::open::<u64>(&path, Durability::OsBuffered).unwrap();
        assert_eq!(recs, vec![0]);

        let snap = dir.join("snap");
        write_snapshot(&snap, &(7u32, "x".to_string())).unwrap();
        assert_eq!(
            read_snapshot::<(u32, String)>(&snap).unwrap(),
            Some((7, "x".into()))
        );
        let mut b = fs::read(&snap).unwrap();
        let last = b.len() - 1;
        b[last] ^= 1;
        fs::write(&snap, b).unwrap();
        assert!(read_snapshot::<(u32, String)>(&snap).is_err());
    }

    /// A checksummed payload that is not a postcard `u64` (an unterminated varint).
    const UNDECODABLE: [u8; 3] = [0xff; 3];

    #[test]
    fn a_record_appended_after_a_torn_or_undecodable_tail_survives_the_next_open() {
        let guard = TestDir::new("persist-tail");
        let path = guard.0.join("log");
        let open = || FrameLog::open::<u64>(&path, Durability::OsBuffered).unwrap();
        open().0.append(&1u64).unwrap();
        // a torn frame: its whole header, part of its payload
        let torn = frame(&encode(&u64::MAX).unwrap()).unwrap();
        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(&torn[..torn.len() - 2]).unwrap();
        drop(f);
        let (mut log, recs) = open();
        assert_eq!(recs, vec![1]);
        log.append(&2u64).unwrap();
        drop(log);
        assert_eq!(open().1, vec![1, 2]);
        // a frame whose checksum holds but whose payload does not decode cuts the log there
        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(&frame(&UNDECODABLE).unwrap()).unwrap();
        drop(f);
        let (mut log, recs) = open();
        assert_eq!(recs, vec![1, 2]);
        log.append(&3u64).unwrap();
        drop(log);
        assert_eq!(open().1, vec![1, 2, 3]);
    }

    #[test]
    fn a_reader_stops_at_the_first_undecodable_record_and_never_truncates() {
        let guard = TestDir::new("persist-read");
        fs::create_dir_all(&guard.0).unwrap();
        let path = guard.0.join("log");
        let mut bytes = frame(&encode(&1u64).unwrap()).unwrap();
        bytes.extend(frame(&UNDECODABLE).unwrap());
        bytes.extend(frame(&encode(&2u64).unwrap()).unwrap());
        fs::write(&path, &bytes).unwrap();
        assert_eq!(read_log::<u64>(&path).unwrap(), vec![1]);
        assert_eq!(fs::read(&path).unwrap(), bytes);
    }

    #[test]
    fn a_snapshot_is_exactly_one_whole_frame_and_an_absent_one_is_none() {
        let guard = TestDir::new("persist-snap");
        let path = guard.0.join("snap");
        assert_eq!(read_snapshot::<u64>(&path).unwrap(), None);
        write_snapshot(&path, &5u64).unwrap();
        let one = fs::read(&path).unwrap();
        let corrupt = |bytes: &[u8]| {
            fs::write(&path, bytes).unwrap();
            read_snapshot::<u64>(&path).unwrap_err().to_string()
        };
        let mut two = one.clone();
        two.extend(frame(&encode(&6u64).unwrap()).unwrap());
        assert_eq!(corrupt(&two), "corrupt snapshot");
        let mut trailing = one.clone();
        trailing.push(0);
        assert_eq!(corrupt(&trailing), "corrupt snapshot");
    }
}
