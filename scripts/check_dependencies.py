"""Run pip check and diagnose the one mislabeled NVIDIA Linux ARM64 wheel.

The pinned PyPI archive is manylinux2014_aarch64, but its inner WHEEL
declares manylinux2014_sbsa. Never edit site-packages. Verify the shipped
files and load the actual library before accepting this one diagnostic.
"""
from __future__ import annotations

import ctypes
import hashlib
import importlib.metadata as metadata
import platform
import subprocess
import sys
from pathlib import Path

NAME = "nvidia-cusparselt-cu13"
VERSION = "0.8.0"
MESSAGE = f"{NAME} {VERSION} is not supported on this platform"
WHEEL_SHA = "400c6ed1cf6780fc6efedd64ec9f1345871767e6a1a0a552a1ea0578117ea77c"
DIST = "nvidia_cusparselt_cu13-0.8.0.dist-info"
LIB = "nvidia/cusparselt/lib/libcusparseLt.so.0"
# Uncompressed bytes from the exact PyPI wheel in runtime.aarch64.hashes.txt.
DIGESTS = {
    f"{DIST}/WHEEL": "f44130c350c4a5261dabead1793c18f3c1b9d54a075af0015ae445e92cbff01b",
    f"{DIST}/METADATA": "72e9b5bb91a38047d99145a1a802ad947ff555431e3bf33751cb31a5fa91f6e2",
    LIB: "20de6b36cbbf5753b26826eec753a2005608e14cbc3bfdd4681138098be86941",
}


def verify_arm_wheel() -> None:
    from packaging.tags import Tag, sys_tags

    if Tag("py3", "none", "manylinux2014_aarch64") not in set(sys_tags()):
        raise RuntimeError("platform does not support the wheel filename tag")
    lock = Path(__file__).resolve().parents[1] / "requirements/runtime.aarch64.hashes.txt"
    if f"{NAME}=={VERSION} --hash=sha256:{WHEEL_SHA}" not in [
        " ".join(line.split("#", 1)[0].split())
        for line in lock.read_text().replace("\\\n", " ").splitlines()
    ]:
        raise RuntimeError("unexpected ARM64 wheel pin")
    dists = list(metadata.distributions(name=NAME))
    if len(dists) != 1 or dists[0].version != VERSION:
        raise RuntimeError("missing, duplicate or unexpected cuSPARSELt distribution")
    dist = dists[0]
    prefix = Path(sys.prefix).resolve()
    for rel, expected in DIGESTS.items():
        path = Path(dist.locate_file(rel)).resolve(strict=True)
        if prefix not in path.parents:
            raise RuntimeError(f"outside rewrite environment: {rel}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise RuntimeError(f"incorrect installed bytes: {rel}")
    # The known library digest identifies the little-endian ELF64 AArch64 build.
    # Loading its absolute path also checks the host dynamic linker and dependencies.
    lib = ctypes.CDLL(str(Path(dist.locate_file(LIB)).resolve(strict=True)))
    getattr(lib, "cusparseLtInit")


def main() -> int:
    proc = subprocess.run(
        [sys.executable, "-I", "-m", "pip", "--isolated", "--no-cache-dir", "check"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    print(proc.stdout, end="", flush=True)
    if sys.platform != "linux" or platform.machine() != "aarch64":
        return int(proc.returncode != 0)
    if proc.returncode != 0 and (proc.returncode != 1 or proc.stdout.splitlines() != [MESSAGE]):
        return 1
    # Check a clean result too: a hand-edited WHEEL must not bypass verification.
    try:
        verify_arm_wheel()
    except Exception as exc:
        print(f"[env] cuSPARSELt verification failed: {exc}", file=sys.stderr)
        return 1
    if proc.returncode == 0:
        return 0
    print(f"[env] Verified {NAME} {VERSION} on Linux aarch64. Only the upstream sbsa tag "
          f"diagnostic was accepted. Wheel sha256={WHEEL_SHA}, library sha256={DIGESTS[LIB]}. "
          "Installed files unchanged. Environment self-test and GPU smoke still required.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
