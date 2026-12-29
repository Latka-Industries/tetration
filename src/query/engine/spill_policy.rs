//! Host-controlled spill path allowlist (not set from query JSON).

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};

use crate::query::types::TetError;
use crate::utils::fs_device;

/// Allowed directory roots for query JSON `spill` paths.
///
/// Default policy (see [`Self::default_for_tet`]): `.tet` parent directory plus OS cache/scratch
/// locations. Relative spill handles resolve against the `.tet` parent directory, or against
/// the directory holding the `.tet.d` package when the source is inside one.
#[derive(Debug, Clone)]
pub struct SpillPathAllowlist {
    roots: Vec<PathBuf>,
    relative_base: PathBuf,
    /// Source paths that output must never replace.
    sources: Vec<PathBuf>,
}

impl SpillPathAllowlist {
    /// Build the default allowlist for a query against `tet_path`.
    ///
    /// Roots: canonical `.tet` parent, platform cache dirs ([`platform_cache_roots`]), then
    /// `extra_roots` from `--spill-allow` (union, deduped). When `tet_path` is inside a `.tet.d`
    /// package, the directory holding that package takes the place of the `.tet` parent.
    /// A bare filename is treated as living in the current directory.
    /// [`Self::validate`] refuses `tet_path` itself as an output.
    ///
    /// # Errors
    ///
    /// Returns [`TetError::Validation`] when the `.tet` parent or a cache root cannot be resolved.
    pub fn default_for_tet(
        tet_path: &Path,
        extra_roots: impl IntoIterator<Item = PathBuf>,
    ) -> Result<Self, TetError> {
        let mut relative_base = tet_parent_dir(tet_path)?;
        let package = enclosing_package(&relative_base).or_else(|| {
            std::fs::canonicalize(&relative_base)
                .ok()
                .and_then(|dir| enclosing_package(&dir))
        });
        if let Some(outside) = package.as_deref().and_then(Path::parent) {
            relative_base = outside.to_path_buf();
        }
        let mut roots = Vec::new();
        push_root(&mut roots, &relative_base)?;
        for r in platform_cache_roots() {
            try_push_root(&mut roots, &r);
        }
        for r in extra_roots {
            push_root(&mut roots, &r)?;
        }
        Ok(Self {
            roots,
            relative_base,
            sources: vec![tet_path.to_path_buf()],
        })
    }

    /// Explicit roots for tests or custom hosts; relative spill handles use `relative_base`.
    #[must_use]
    pub fn from_roots(relative_base: PathBuf, roots: impl IntoIterator<Item = PathBuf>) -> Self {
        Self {
            roots: roots.into_iter().collect(),
            relative_base,
            sources: Vec::new(),
        }
    }

    /// Copy of this allowlist that also protects `tet_path`, or `None` when it already does.
    pub(crate) fn protecting(&self, tet_path: &Path) -> Option<Self> {
        if self.sources.iter().any(|s| s == tet_path) {
            return None;
        }
        let mut copy = self.clone();
        copy.sources.push(tet_path.to_path_buf());
        Some(copy)
    }

    /// True when no spill roots were configured.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }

    /// Allocate a unique temp spill path under platform cache roots (fallback: allowlist roots).
    ///
    /// Engine-managed temp spills are deleted when execution finishes; they are not export spill paths.
    ///
    /// # Errors
    ///
    /// Returns [`TetError::Validation`] when no writable root is available.
    pub fn allocate_temp_spill_path(&self) -> Result<PathBuf, TetError> {
        use std::time::{SystemTime, UNIX_EPOCH};

        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let file_name = format!("spill-{pid}-{nanos}-{}.bin", next_temp_id());

        for root in platform_cache_roots() {
            if let Ok(path) = try_allocate_temp_in_root(&root, &file_name) {
                return Ok(path);
            }
        }
        for root in &self.roots {
            if let Ok(path) = try_allocate_temp_in_root(root, &file_name) {
                return Ok(path);
            }
        }
        Err(TetError::Validation(
            "no writable temp spill directory under platform cache or spill allowlist roots".into(),
        ))
    }

    /// Allocate a unique draft `.tet` under platform cache for sidecar publish.
    ///
    /// # Errors
    ///
    /// Returns [`TetError::Validation`] when no writable root is available.
    pub fn allocate_temp_sidecar_draft(&self) -> Result<PathBuf, TetError> {
        use std::time::{SystemTime, UNIX_EPOCH};

        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let file_name = format!("sidecar-draft-{pid}-{nanos}-{}.tet", next_temp_id());

        for root in platform_cache_roots() {
            if let Ok(path) = try_allocate_temp_in_root(&root, &file_name) {
                return Ok(path);
            }
        }
        for root in &self.roots {
            if let Ok(path) = try_allocate_temp_in_root(root, &file_name) {
                return Ok(path);
            }
        }
        Err(TetError::Validation(
            "no writable cache directory for sidecar draft".into(),
        ))
    }

    /// Resolve `path` (relative to [`.tet` parent](Self::default_for_tet)) and ensure it lies under a root.
    ///
    /// Missing parent directories are created only after every check passes.
    ///
    /// # Errors
    ///
    /// Returns [`TetError::Validation`] when resolution fails, the path is outside all roots,
    /// or it names the source `.tet`, a location inside a `.tet.d` package, or a symlink.
    pub fn validate(&self, path: &Path) -> Result<PathBuf, TetError> {
        let (mut resolved, missing) = resolve_spill_path(path, &self.relative_base)?;
        self.check(path, &resolved)?;
        if missing && let (Some(parent), Some(name)) = (resolved.parent(), resolved.file_name()) {
            std::fs::create_dir_all(parent).map_err(|e| {
                TetError::Validation(format!(
                    "spill path parent {} could not be created: {e}",
                    parent.display()
                ))
            })?;
            let created = std::fs::canonicalize(parent).map_err(|e| {
                TetError::Validation(format!(
                    "spill path parent {} could not be canonicalized: {e}",
                    parent.display()
                ))
            })?;
            resolved = created.join(name);
            self.check(path, &resolved)?;
        }
        Ok(resolved)
    }

    fn check(&self, path: &Path, resolved: &Path) -> Result<(), TetError> {
        let mut allowed = false;
        for root in &self.roots {
            if resolved.starts_with(canonicalize_root(root)?) {
                allowed = true;
                break;
            }
        }
        if !allowed {
            return Err(TetError::Validation(format!(
                "spill path {} is not under an allowed root (.tet directory, platform cache, or --spill-allow); resolved to {}",
                path.display(),
                resolved.display()
            )));
        }
        if self.sources.iter().any(|s| is_source(resolved, s)) {
            return Err(TetError::Validation(format!(
                "spill path {} would overwrite the source `.tet`; choose another output path",
                path.display()
            )));
        }
        if let Some(package) = resolved.parent().and_then(enclosing_package) {
            return Err(TetError::Validation(format!(
                "spill path {} is inside `.tet.d` package {}; choose an output path outside the package",
                path.display(),
                package.display()
            )));
        }
        if std::fs::symlink_metadata(resolved).is_ok_and(|m| m.is_symlink()) {
            return Err(TetError::Validation(format!(
                "spill path {} is a symlink; refusing to write through it",
                path.display()
            )));
        }
        Ok(())
    }
}

/// Whether `resolved` (canonical parent + file name) names the source file or its directory entry.
fn is_source(resolved: &Path, source: &Path) -> bool {
    let Ok(source) = std::path::absolute(source) else {
        return false;
    };
    if let (Some(parent), Some(name)) = (source.parent(), source.file_name())
        && let Ok((parent, _)) = resolve_dir(parent)
        && parent.join(name) == resolved
    {
        return true;
    }
    if std::fs::symlink_metadata(resolved).is_err() {
        return false;
    }
    let same = |s: &Path| {
        std::fs::canonicalize(s).is_ok_and(|c| c == resolved) || fs_device::same_file(s, resolved)
    };
    same(&source)
        || (is_package(&source)
            && crate::catalog::resolve_tet_read_path(&source).is_ok_and(|p| same(&p)))
}

fn is_package(dir: &Path) -> bool {
    let protocol = dir.join("PROTOCOL");
    protocol.is_file()
        && std::fs::read(protocol)
            .is_ok_and(|b| serde_json::from_slice::<crate::catalog::PackageProtocol>(&b).is_ok())
}

/// Outermost `.tet.d` package that is `dir` or contains it.
pub(crate) fn enclosing_package(dir: &Path) -> Option<PathBuf> {
    let dir = std::path::absolute(dir).ok()?;
    dir.ancestors()
        .filter(|a| is_package(a))
        .last()
        .map(Path::to_path_buf)
}

fn tet_parent_dir(tet_path: &Path) -> Result<PathBuf, TetError> {
    tet_path
        .parent()
        // A bare filename has an empty parent, which means the current directory.
        .map(|p| {
            if p.as_os_str().is_empty() {
                Path::new(".")
            } else {
                p
            }
        })
        .map(std::path::absolute)
        .ok_or_else(|| {
            TetError::Validation(format!(
                "cannot derive spill relative base from `.tet` path {}",
                tet_path.display()
            ))
        })?
        .map_err(|e| TetError::Validation(format!("`.tet` path resolution failed: {e}")))
}

fn push_root(roots: &mut Vec<PathBuf>, path: &Path) -> Result<(), TetError> {
    let canon = canonicalize_root(path)?;
    try_push_root(roots, &canon);
    Ok(())
}

fn try_push_root(roots: &mut Vec<PathBuf>, canon: &Path) {
    let canon = canon.to_path_buf();
    if roots.iter().all(|r| r != &canon) {
        roots.push(canon);
    }
}

/// Keeps temp names unique when two threads read the same clock value.
fn next_temp_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn try_allocate_temp_in_root(root: &Path, file_name: &str) -> Result<PathBuf, TetError> {
    if enclosing_package(root).is_some() || std::fs::create_dir_all(root).is_err() {
        return Err(TetError::Validation("temp spill root not writable".into()));
    }
    let path = root.join(file_name);
    std::fs::File::create_new(&path).map_err(|e| {
        TetError::Validation(format!(
            "temp spill path {} could not be created: {e}",
            path.display()
        ))
    })?;
    Ok(path)
}

fn canonicalize_root(path: &Path) -> Result<PathBuf, TetError> {
    if path.exists() {
        std::fs::canonicalize(path).map_err(|e| {
            TetError::Validation(format!(
                "spill root {} is not accessible: {e}",
                path.display()
            ))
        })
    } else {
        std::fs::create_dir_all(path).map_err(|e| {
            TetError::Validation(format!(
                "spill root {} could not be created: {e}",
                path.display()
            ))
        })?;
        std::fs::canonicalize(path).map_err(|e| {
            TetError::Validation(format!(
                "spill root {} could not be canonicalized: {e}",
                path.display()
            ))
        })
    }
}

/// Resolve without touching the filesystem. The flag is `true` when parents are missing.
fn resolve_spill_path(path: &Path, relative_base: &Path) -> Result<(PathBuf, bool), TetError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        relative_base.join(path)
    };
    let parent = abs
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = abs.file_name().ok_or_else(|| {
        TetError::Validation("spill path must name a file, not a directory".into())
    })?;
    let (parent_canon, missing) = resolve_dir(parent).map_err(|e| {
        TetError::Validation(format!("spill path parent {}: {e}", parent.display()))
    })?;
    Ok((parent_canon.join(file_name), missing))
}

/// Canonical form of `dir`, extending its deepest existing ancestor over missing components.
fn resolve_dir(dir: &Path) -> std::io::Result<(PathBuf, bool)> {
    let dir = std::path::absolute(dir)?;
    let mut existing = dir.as_path();
    while std::fs::symlink_metadata(existing).is_err() {
        match existing.parent() {
            Some(up) => existing = up,
            None => break,
        }
    }
    let mut out = std::fs::canonicalize(existing)?;
    let rest = dir.strip_prefix(existing).unwrap_or(Path::new(""));
    for component in rest.components() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(name) => {
                out.push(name);
                // Stepping back up with `..` can lead into an existing symlink.
                if std::fs::symlink_metadata(&out).is_ok() {
                    out = std::fs::canonicalize(&out)?;
                }
            }
            _ => {}
        }
    }
    let missing = !out.exists();
    Ok((out, missing))
}

// --- Engine-managed temp spill (deleted when guard drops) ---

/// Temp spill file removed on [`Drop`] unless [`Self::keep`] is set.
pub struct TempSpillFile {
    path: PathBuf,
    keep: bool,
}

impl TempSpillFile {
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Allocate a unique spill path under platform cache roots (fallback: allowlist roots).
    ///
    /// # Errors
    ///
    /// Returns [`TetError::Validation`] when no writable temp root is available.
    pub fn create(allowlist: &SpillPathAllowlist) -> Result<Self, TetError> {
        let path = allowlist.allocate_temp_spill_path()?;
        Ok(Self { path, keep: false })
    }

    /// Construct a guard for integration tests (same drop cleanup as engine temp spills).
    #[doc(hidden)]
    #[must_use]
    pub fn with_path_for_test(path: PathBuf) -> Self {
        Self { path, keep: false }
    }
}

impl Drop for TempSpillFile {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Best-effort platform cache / scratch directories for spill (`…/tetration` subdirs).
fn platform_cache_roots() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    let mut seen = HashSet::new();
    let mut push_candidate = |p: PathBuf| {
        if seen.insert(p.clone()) {
            candidates.push(p);
        }
    };

    if let Some(home) = user_home_dir() {
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
            push_candidate(PathBuf::from(xdg));
        } else if cfg!(target_os = "macos") {
            push_candidate(home.join(".local").join("cache"));
        } else {
            push_candidate(home.join(".cache"));
            push_candidate(home.join(".local").join("cache"));
        }
    }

    #[cfg(windows)]
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        push_candidate(PathBuf::from(local));
    }

    for var in ["TMPDIR", "TEMP", "TMP"] {
        if let Ok(v) = std::env::var(var) {
            push_candidate(PathBuf::from(v));
        }
    }

    let mut out = Vec::new();
    for root in candidates {
        if let Ok(canon) = canonicalize_root(&root.join("tetration")) {
            try_push_root(&mut out, &canon);
        }
    }
    out
}

/// First resolved platform cache directory (`…/tetration`), shared by spill temps and CLI history.
pub(crate) fn platform_tetration_cache_dir() -> Option<PathBuf> {
    platform_cache_roots().into_iter().next()
}

fn user_home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("USERPROFILE").map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME").map(PathBuf::from)
    }
}

/// Move a finished temp output (cache spill or sidecar draft) to `dest`.
///
/// Uses `rename` when [`crate::utils::fs_device::same_filesystem`] agrees; otherwise copies to a
/// staged file beside `dest`, renames that, and removes `temp` so cross-volume paths (e.g. cache
/// on SSD, `.tet` on HDD) still work. A symlink at `dest` is refused.
///
/// # Errors
///
/// [`TetError::Validation`] on I/O failure.
pub(crate) fn publish_output_file(temp: &Path, dest: &Path) -> Result<(), TetError> {
    fs_device::publish_file_replacing(temp, dest).map_err(|e| {
        TetError::Validation(format!(
            "publish output {} → {}: {e}",
            temp.display(),
            dest.display()
        ))
    })
}
