//! Links the bytes of each live [`TetFile`](super::TetFile) mapping to the handle it came from.
//!
//! The query engine receives only `&[u8]`. Looking the slice up here lets streaming reads use
//! the original file even after its path has been replaced.

use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Start address → (length, handle). Live non-empty mappings never share a start address.
static MAPPED: Mutex<BTreeMap<usize, (usize, Arc<File>)>> = Mutex::new(BTreeMap::new());

fn mapped() -> MutexGuard<'static, BTreeMap<usize, (usize, Arc<File>)>> {
    MAPPED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Keeps a registration alive. Must be dropped before the mapping it describes.
pub(crate) struct MappedFile {
    addr: Option<usize>,
}

impl MappedFile {
    /// `bytes` must be a mapping of `file` starting at offset 0.
    pub(crate) fn register(bytes: &[u8], file: File) -> Self {
        if bytes.is_empty() || !cfg!(any(unix, windows)) {
            return Self { addr: None };
        }
        let addr = bytes.as_ptr().addr();
        mapped().insert(addr, (bytes.len(), Arc::new(file)));
        Self { addr: Some(addr) }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        if let Some(addr) = self.addr {
            mapped().remove(&addr);
        }
    }
}

/// Handle behind `bytes` when they are exactly one live registered mapping.
pub(crate) fn mapped_file(bytes: &[u8]) -> Option<Arc<File>> {
    mapped()
        .get(&bytes.as_ptr().addr())
        .filter(|(len, _)| *len == bytes.len())
        .map(|(_, file)| Arc::clone(file))
}

/// Positional read, safe for concurrent scans sharing one handle.
#[cfg(unix)]
pub(crate) fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

/// Positional read, safe for concurrent scans sharing one handle.
#[cfg(windows)]
pub(crate) fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Unreachable: other platforms register no mappings.
#[cfg(not(any(unix, windows)))]
pub(crate) fn read_exact_at(_file: &File, _buf: &mut [u8], _offset: u64) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}
