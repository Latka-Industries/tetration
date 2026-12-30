//! Utils integration tests.

use crate::utils::host_memory::available_memory_bytes;

#[test]
fn host_memory_probe_does_not_panic() {
    let _ = available_memory_bytes();
}

#[cfg(target_os = "macos")]
#[test]
fn host_memory_probe_reads_macos_sysctls() {
    assert!(available_memory_bytes().is_some_and(|b| b > 0));
}
