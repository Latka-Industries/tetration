//! Filesystem / volume identity helpers for atomic publish (rename vs copy).
//!
//! Sidecar `.tet` writes build in platform cache then land beside the source file.
//! [`same_filesystem`] picks [`publish_file`]'s strategy without relying on a failed `rename`.
//!
//! Used by transform sidecar publish ([`crate::query::transform::sidecar`]) and covered by
//! integration tests in `src/tests/fs_device.rs` and `src/tests/query.rs`.

#![allow(dead_code)]

use std::io;
use std::path::Path;

/// Stable device / volume id for the filesystem hosting `path` (parent used when `path` is a file).
///
/// # Errors
///
/// I/O errors from [`std::fs::metadata`] (missing path, permissions).
pub fn device_id(path: &Path) -> io::Result<u64> {
    let probe = path_for_device_probe(path);
    device_id_metadata(&probe)
}

/// `true` when `a` and `b` reside on the same mounted filesystem / volume.
///
/// Compares [`device_id`] of each path (files probe their parent directory). Bind mounts
/// that share a device id are treated as same-filesystem.
///
/// # Errors
///
/// Propagates metadata errors from either path.
pub fn same_filesystem(a: &Path, b: &Path) -> io::Result<bool> {
    Ok(device_id(a)? == device_id(b)?)
}

/// Move `temp` to `dest`, using `rename` on one filesystem or `copy` + `remove_file` across volumes.
///
/// Creates `dest`'s parent directories when missing. On success `temp` no longer exists.
///
/// # Errors
///
/// I/O errors from probe, directory creation, rename, copy, or remove.
pub fn publish_file(temp: &Path, dest: &Path) -> io::Result<()> {
    if temp == dest {
        return Ok(());
    }
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    if same_filesystem(temp, dest)? {
        std::fs::rename(temp, dest)?;
    } else {
        std::fs::copy(temp, dest)?;
        std::fs::remove_file(temp)?;
    }
    Ok(())
}

/// `true` when `a` and `b` name the same file, including through hard links.
///
/// Returns `false` when either path cannot be inspected.
pub(crate) fn same_file(a: &Path, b: &Path) -> bool {
    match (file_id(a), file_id(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

#[cfg(unix)]
fn file_id(path: &Path) -> io::Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path)?;
    Ok((meta.dev(), meta.ino()))
}

#[cfg(windows)]
fn file_id(path: &Path) -> io::Result<(u64, u64)> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;

    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    // No access rights are needed to query identity; the flag also admits directories.
    let file = std::fs::OpenOptions::new()
        .access_mode(0)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?;
    // BY_HANDLE_FILE_INFORMATION is thirteen consecutive DWORDs.
    let mut info = [0u32; 13];
    // SAFETY: the handle is open and `info` has the size and alignment the call expects.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), info.as_mut_ptr()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let index = (u64::from(info[11]) << 32) | u64::from(info[12]);
    Ok((u64::from(info[7]), index))
}

#[cfg(not(any(unix, windows)))]
fn file_id(_path: &Path) -> io::Result<(u64, u64)> {
    Err(io::ErrorKind::Unsupported.into())
}

/// Refuse to replace a symlink or anything other than a regular file at `dest`.
pub(crate) fn check_replaceable(dest: &Path) -> io::Result<Option<std::fs::Metadata>> {
    match std::fs::symlink_metadata(dest) {
        Ok(meta) if meta.is_symlink() => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("refusing to write through symlink {}", dest.display()),
        )),
        Ok(meta) if !meta.is_file() => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a regular file", dest.display()),
        )),
        Ok(meta) => Ok(Some(meta)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Output written to a new file beside `dest` and renamed over it by [`Self::commit`].
///
/// The existing file at `dest` is never opened, so a link swapped in there cannot redirect
/// the write. Dropping without committing removes the staged file.
pub(crate) struct StagedOutput {
    temp: std::path::PathBuf,
    dest: std::path::PathBuf,
    file: Option<std::fs::File>,
    committed: bool,
}

impl StagedOutput {
    pub(crate) fn create(dest: &Path) -> io::Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);

        let existing = check_replaceable(dest)?;
        let dir = dest.parent().unwrap_or_else(|| Path::new(""));
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        loop {
            let temp = dir.join(format!(
                ".tet-out-{}-{}-{nanos}.tmp",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&temp)
            {
                Ok(file) => {
                    let staged = Self {
                        temp,
                        dest: dest.to_path_buf(),
                        file: Some(file),
                        committed: false,
                    };
                    // Keep the replaced file's access bits.
                    if cfg!(unix)
                        && let Some(meta) = existing
                    {
                        staged.file().set_permissions(meta.permissions())?;
                    }
                    return Ok(staged);
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
    }

    pub(crate) fn file(&self) -> &std::fs::File {
        self.file
            .as_ref()
            .expect("staged file is open until commit")
    }

    /// Close the staged file and rename it over `dest`. Drop any mapping first.
    pub(crate) fn commit(mut self) -> io::Result<()> {
        self.file = None;
        check_replaceable(&self.dest)?;
        std::fs::rename(&self.temp, &self.dest)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for StagedOutput {
    fn drop(&mut self) {
        if !self.committed {
            self.file = None;
            let _ = std::fs::remove_file(&self.temp);
        }
    }
}

/// Like [`publish_file`], but always ends in a rename so `dest` is never written in place.
pub(crate) fn publish_file_replacing(temp: &Path, dest: &Path) -> io::Result<()> {
    if temp == dest {
        return Ok(());
    }
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    check_replaceable(dest)?;
    if same_filesystem(temp, dest)? {
        return std::fs::rename(temp, dest);
    }
    copy_replacing(temp, dest)
}

fn copy_replacing(temp: &Path, dest: &Path) -> io::Result<()> {
    let staged = StagedOutput::create(dest)?;
    io::copy(&mut std::fs::File::open(temp)?, &mut staged.file())?;
    staged.commit()?;
    std::fs::remove_file(temp)
}

fn path_for_device_probe(path: &Path) -> std::path::PathBuf {
    if let Ok(meta) = path.metadata() {
        if meta.is_file() {
            return path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map_or_else(|| path.to_path_buf(), std::path::Path::to_path_buf);
        }
        return path.to_path_buf();
    }
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| path.to_path_buf(), std::path::Path::to_path_buf)
}

fn device_id_metadata(path: &Path) -> io::Result<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(std::fs::metadata(path)?.dev())
    }
    #[cfg(windows)]
    {
        volume_serial_number(path)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "device_id is only supported on Unix and Windows",
        ))
    }
}

#[cfg(windows)]
fn volume_serial_number(path: &Path) -> io::Result<u64> {
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;

    fn wide(path: &Path) -> Vec<u16> {
        path.as_os_str().encode_wide().chain([0]).collect()
    }

    const MAX_PATH: usize = 260;

    let input = wide(path);
    let mut volume_path = vec![0u16; MAX_PATH];
    let volume_len = unsafe {
        GetVolumePathNameW(
            input.as_ptr(),
            volume_path.as_mut_ptr(),
            u32::try_from(MAX_PATH).expect("MAX_PATH fits in u32"),
        )
    };
    if volume_len == 0 {
        return Err(io::Error::last_os_error());
    }
    volume_path.truncate(volume_len as usize);

    let mut serial = 0u32;
    let ok = unsafe {
        GetVolumeInformationW(
            volume_path.as_ptr(),
            ptr::null_mut(),
            0,
            &mut serial,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            0,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(u64::from(serial))
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetFileInformationByHandle(
        h_file: *mut std::ffi::c_void,
        lp_file_information: *mut u32,
    ) -> i32;

    fn GetVolumePathNameW(
        lpsz_file_name: *const u16,
        lpsz_volume_path_name: *mut u16,
        cch_buffer_length: u32,
    ) -> u32;

    fn GetVolumeInformationW(
        lp_root_path_name: *const u16,
        lp_volume_name_buffer: *mut u16,
        n_volume_name_size: u32,
        lp_volume_serial_number: *mut u32,
        lp_maximum_component_length: *mut u32,
        lp_file_system_flags: *mut u32,
        lp_file_system_name_buffer: *mut u16,
        n_file_system_name_size: u32,
    ) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn same_directory_is_same_filesystem() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.bin");
        let b = dir.path().join("b.bin");
        fs::write(&a, b"x").unwrap();
        assert!(same_filesystem(&a, &b).unwrap());
    }

    #[test]
    fn publish_file_rename_within_tempdir() {
        let dir = tempfile::tempdir().unwrap();
        let temp = dir.path().join("temp.bin");
        let dest = dir.path().join("dest.bin");
        fs::write(&temp, b"payload").unwrap();
        publish_file(&temp, &dest).unwrap();
        assert!(!temp.exists());
        assert_eq!(fs::read(&dest).unwrap(), b"payload");
    }

    #[test]
    fn copy_replacing_leaves_linked_file_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let temp = dir.path().join("temp.bin");
        let other = dir.path().join("other.bin");
        let dest = dir.path().join("dest.bin");
        fs::write(&temp, b"payload").unwrap();
        fs::write(&other, b"old").unwrap();
        fs::hard_link(&other, &dest).unwrap();
        assert!(same_file(&other, &dest));
        copy_replacing(&temp, &dest).unwrap();
        assert!(!temp.exists());
        assert_eq!(fs::read(&dest).unwrap(), b"payload");
        assert_eq!(fs::read(&other).unwrap(), b"old");
        assert!(!same_file(&other, &dest));
    }
}
