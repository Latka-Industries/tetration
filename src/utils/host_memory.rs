//! Best-effort host RAM available for new allocations.

/// Returns an estimate of bytes the OS considers available for new allocations, if detectable.
#[must_use]
pub fn available_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        read_linux_mem_available()
    }
    #[cfg(target_os = "macos")]
    {
        read_macos_available()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

#[cfg(target_os = "linux")]
fn read_linux_mem_available() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn read_macos_available() -> Option<u64> {
    // `vm.page_free_count` already includes speculative pages. File-backed pages are the
    // reclaimable page cache, which is what makes this comparable to Linux `MemAvailable`.
    let free = sysctl_u64(c"vm.page_free_count")?;
    let cached = sysctl_u64(c"vm.page_pageable_external_count").unwrap_or(0);
    let page_size = sysctl_u64(c"hw.pagesize")?;
    free.checked_add(cached)?.checked_mul(page_size)
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &std::ffi::CStr) -> Option<u64> {
    let mut value = 0u64;
    let mut len = size_of::<u64>();
    // SAFETY: `name` is NUL-terminated and `len` is the writable size of `value`.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&raw mut value).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    // Narrower (32-bit) values land in the low bytes of the zeroed buffer on little-endian.
    (rc == 0 && matches!(len, 4 | 8)).then_some(u64::from_le(value))
}
