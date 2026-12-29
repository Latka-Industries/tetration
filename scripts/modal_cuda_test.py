# /// script
# requires-python = ">=3.12"
# dependencies = ["modal>=1.7,<2"]
# ///
"""Run tetration's CUDA hardware tests on Modal T4s.

One-time setup: `uvx modal setup`
One GPU:        `uv run scripts/modal_cuda_test.py`
Two GPUs:       `uv run scripts/modal_cuda_test.py --multi`

The test binary is compiled on CPU while Modal builds the image, so the GPU
only runs it. Modal caches each image layer, and dependencies are rebuilt only
when Cargo.toml or Cargo.lock changes. Exits non-zero if the test fails, if no
GPU is available, or if the test did not run.
"""

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

# Some workspaces still default to a builder this client no longer supports.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

REPO = Path(__file__).resolve().parent.parent
REMOTE = "/tetration"
TEST_BIN = "/usr/local/bin/tetration-cuda-test"
TEST_NAME = "tests::reduction_matrix::gpu::cuda_reductions_match_reference"
MULTI_TEST_NAME = "tests::reduction_matrix::gpu::multi::hardware::cuda_multi_reductions_match_reference"

# `cudarc` is pinned to the CUDA 12.8 ABI. The runtime image ships libnvrtc.
BASE_IMAGE = "nvidia/cuda:12.8.1-runtime-ubuntu24.04"
RUST_VERSION = "1.95.0"

# Everything `cargo test --lib` needs at compile or run time.
SOURCES = ["Cargo.toml", "Cargo.lock", ".cargo", "src", "examples", "docs", "include"]
SOURCES += ["fixtures/small", "fixtures/jobs"]

CARGO = (
    f'cd {REMOTE} && PATH="/opt/cargo/bin:$PATH" CARGO_PROFILE_DEV_DEBUG=0 '
    "cargo test --locked --lib --features tetration-gpu --no-run"
)

app = modal.App("tetration-cuda-test")
_staging = tempfile.TemporaryDirectory(prefix="tetration-modal-")


def stage_checkout() -> Path:
    """Copy tracked and new, non-ignored build inputs, including local edits."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        + ["--", *SOURCES],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    dest = Path(_staging.name)
    for name in filter(None, listed.split("\0")):
        src = REPO / name
        if src.is_file():  # Skips tracked files deleted locally.
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / name)
    return dest


def build_image() -> modal.Image:
    checkout = stage_checkout()
    return (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.12")
        .apt_install(
            "build-essential",
            "ca-certificates",
            "cmake",
            "curl",
            "libhdf5-dev",
            "libnetcdf-dev",
            "pkg-config",
        )
        .env({"RUSTUP_HOME": "/opt/rustup", "CARGO_HOME": "/opt/cargo"})
        .run_commands(
            "curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path "
            f"--profile minimal --default-toolchain {RUST_VERSION}",
        )
        .add_local_file(checkout / "Cargo.toml", f"{REMOTE}/Cargo.toml", copy=True)
        .add_local_file(checkout / "Cargo.lock", f"{REMOTE}/Cargo.lock", copy=True)
        # Cache compiled dependencies against an empty crate.
        .run_commands(
            f"mkdir -p {REMOTE}/src/bin && touch {REMOTE}/src/lib.rs "
            f"{REMOTE}/src/bin/tet.rs",
            CARGO,
            f"rm -rf {REMOTE}/src",
        )
        .add_local_dir(checkout, REMOTE, copy=True)
        .run_commands(
            # Uploaded files can predate the cached layer; force a rebuild.
            f"touch {REMOTE}/src/lib.rs",
            CARGO,
            f"find {REMOTE}/target/debug/deps -maxdepth 1 -type f "
            f"-name 'tetration-*' -perm -u+x -exec cp {{}} {TEST_BIN} \\;",
            f"{TEST_BIN} --list --ignored | grep -F '{TEST_NAME}'",
            f"{TEST_BIN} --list --ignored | grep -F '{MULTI_TEST_NAME}'",
            f"rm -rf {REMOTE}/target",
        )
    )


def run_test(name: str, min_gpus: int) -> int:
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,uuid,driver_version", "--format=csv"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(smi.stdout)
    if smi.returncode != 0:
        print("nvidia-smi failed: no usable GPU")
        return 1
    found = len(smi.stdout.strip().splitlines()) - 1
    if found < min_gpus:
        print(f"need {min_gpus} GPUs, found {found}")
        return 1

    # Versioned names that cudarc searches for on Linux.
    for lib in ("libcuda.so.1", "libnvrtc.so.12"):
        try:
            ctypes.CDLL(lib)
        except OSError as err:
            print(f"cannot load {lib}: {err}")
            return 1
        print(f"loaded {lib}")

    result = subprocess.run(
        [TEST_BIN, name, "--exact", "--ignored", "--nocapture"],
        cwd=REMOTE,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(result.stdout)
    if result.returncode != 0:
        return 1
    # libtest exits 0 when a filter matches nothing.
    if "test result: ok. 1 passed" not in result.stdout:
        print(f"{name} did not run")
        return 1
    return 0


image = build_image() if modal.is_local() else None


@app.function(image=image, gpu="T4", timeout=300, scaledown_window=2, max_containers=1)
def run_cuda_test() -> int:
    return run_test(TEST_NAME, 1)


@app.function(
    image=image, gpu="T4:2", timeout=300, scaledown_window=2, max_containers=1
)
def run_cuda_multi_test() -> int:
    return run_test(MULTI_TEST_NAME, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CUDA tests on Modal.")
    parser.add_argument(
        "--multi", action="store_true", help="run the multi-GPU test on two T4s"
    )
    args = parser.parse_args()
    test = run_cuda_multi_test if args.multi else run_cuda_test
    with modal.enable_output(), app.run():
        code = test.remote()
    _staging.cleanup()
    sys.exit(code)
