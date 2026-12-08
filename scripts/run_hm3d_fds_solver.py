"""Install the pinned official Linux FDS OpenMP build locally and run an exported HM3D deck.

No system installation, shell initialization, MPI service, or Smokeview is required.
The run command accepts self-contained, trusted decks only, not external asset trees.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


FDS_VERSION = "6.11.2"
TAG = f"FDS-{FDS_VERSION}"
BUNDLE = f"{TAG}_SMV-6.11.3_lnx"
RELEASE_URL = f"https://github.com/firemodels/fds/releases/download/{TAG}/{BUNDLE}.sh"
RELEASE_SHA256 = "54f11881997efc7f59c2c4f057e620a09c363b9e861411c48eb010c200744e63"
EXE_SHA256 = "f6418eaf769a8336a0cbcbeba9528b932a8ef8c50379cbad295c6ee8d5c073fa"
RUNTIME = {
    "fds_openmp": EXE_SHA256,
    "intelmpi/lib/libmpifort.so.12": "dd756ea87a74afd860dd5e7a936a3b774591f97fe931b7af94080689859d2b34",
    "intelmpi/lib/libiomp5.so": "19cd02fbb18d948db4c4936afc5e07929ef16d676f72d0e76e9e853e665b5146",
    "intelmpi/lib/libintlc.so.5": "612ab119242ccda945de6eb354369b5bee6a158bc9724e4da5e466cb0ad630db",
    "intelmpi/lib/libimf.so": "67a4b6c27002f59f26c411f4ec384300d781365af19d6a2eb9f0dd94d2a0f470",
    "intelmpi/lib/libfabric.so.1": "632686c53814e59b37667a034956bb000c82034c00450c58259f0f7b86c13ec1",
    "intelmpi/lib/libfabric.so": "632686c53814e59b37667a034956bb000c82034c00450c58259f0f7b86c13ec1",
    "intelmpi/lib/libmpi.so.12": "0b7a6b01b8342c12453797f6f0bf2224d7d357ef8dfccd46ea2cd26ea646fb4d",
    "intelmpi/prov/libshm-fi.so": "a5291f857008393d2e47ebfa4da5d7c6b445e1649f07e28b7b25a4438d9b7948",
}
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data/external/nist_fds"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def executable(root):
    return Path(root).resolve() / TAG / "bin/fds_openmp"


def _verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def install(root=DEFAULT_ROOT):
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise ValueError("This pinned binary is for Linux x86_64 only.")
    root = Path(root).resolve()
    exe = executable(root)
    missing = set()
    for name, expected in RUNTIME.items():
        target = exe.parent / name
        if target.exists():
            _verify(target, expected)
        else:
            missing.add(name)
    if not missing:
        return exe
    archive = root / "releases" / (BUNDLE + ".sh")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        with tempfile.TemporaryDirectory(dir=archive.parent) as stage:
            candidate = Path(stage) / "download"
            with urllib.request.urlopen(RELEASE_URL, timeout=60) as response, candidate.open("wb") as f:
                shutil.copyfileobj(response, f)
            _verify(candidate, RELEASE_SHA256)
            candidate.replace(archive)
    _verify(archive, RELEASE_SHA256)
    # The official installer also edits shell startup files. Do not execute it:
    # stream only listed regular runtime members from the authenticated payload.
    exe.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=exe.parent) as stage, archive.open("rb") as raw:
        marker = b"\n__TARFILE_FOLLOWS__\n"
        offset = raw.read(1 << 18).find(marker)
        if offset < 0:
            raise ValueError("Installer tar marker missing")
        raw.seek(offset + len(marker))
        with tarfile.open(fileobj=raw, mode="r|gz") as tar:
            for member in tar:
                prefix = f"{BUNDLE}/bin/"
                name = member.name[len(prefix):]
                if not member.name.startswith(prefix) or name not in missing or not member.isreg():
                    continue
                candidate = Path(stage) / "runtime_file"
                with tar.extractfile(member) as src, candidate.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                _verify(candidate, RUNTIME[name])
                candidate.chmod(0o755)
                target = exe.parent / name
                target.parent.mkdir(parents=True, exist_ok=True)
                candidate.replace(target)
                missing.remove(name)
                if not missing:
                    return exe
    raise ValueError(f"Official runtime members missing: {sorted(missing)}")


def read_chid(deck):
    # Exported files use standalone namelists and a filename-safe quoted CHID.
    content = re.sub(r"!.*", "", deck.read_text(encoding="utf-8"))
    head = re.search(r"&HEAD\b([^/]*?)/", content, re.I | re.S)
    match = head and re.search(r"""\bCHID\s*=\s*(['"])([A-Za-z0-9_-]+)\1""", head[1], re.I)
    if not match:
        raise ValueError("Deck requires &HEAD with a quoted filename-safe CHID")
    return match[2]


def _save(out, record):
    dest = out / "run_manifest.json"
    staging = out / ".run_manifest.tmp"
    staging.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    staging.replace(dest)


def run(deck, out, threads=1, timeout=3600.0, root=DEFAULT_ROOT):
    """Execute an installed official build once; return the successful run record."""
    if not (threads >= 1 and math.isfinite(timeout) and timeout > 0):
        raise ValueError("threads must be >= 1, timeout finite and > 0")
    deck, out = Path(deck).resolve(), Path(out).resolve()
    chid = read_chid(deck)
    exe = executable(root)
    if not exe.is_file():
        raise ValueError("Verified FDS is not installed; run the install command first")
    for name, expected in RUNTIME.items():
        _verify(exe.parent / name, expected)
    out.mkdir(exist_ok=False, parents=True)
    copied = out / f"{chid}.fds"
    shutil.copyfile(deck, copied)
    command = [str(exe), copied.name]
    record = dict(status="running", chid=chid, fds_version=FDS_VERSION, release_url=RELEASE_URL,
                  release_sha256=RELEASE_SHA256, executable_sha256=EXE_SHA256, build="fds_openmp",
                  deck_sha256=sha256(copied), threads=threads, timeout_s=timeout, command=command,
                  started_utc=datetime.now(timezone.utc).isoformat())
    _save(out, record)
    tic = time.monotonic()
    try:
        with (out / "solver.log").open("wb") as log:
            lib = str(exe.parent / "intelmpi/lib")
            process = subprocess.run(command, cwd=out, env={**os.environ, "OMP_NUM_THREADS": str(threads),
                                     "OMP_DYNAMIC": "FALSE", "OMP_STACKSIZE": "16M",
                                     "LD_LIBRARY_PATH": os.pathsep.join(filter(None, (lib, os.getenv("LD_LIBRARY_PATH")))),
                                     "I_MPI_FABRICS": "shm", "FI_PROVIDER_PATH": str(exe.parent / "intelmpi/prov")},
                                     stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        record["returncode"] = process.returncode
        diagnostic = out / f"{chid}.out"
        report = diagnostic.read_text(errors="replace") if diagnostic.is_file() else ""
        ok = f"STOP: FDS completed successfully (CHID: {chid})" in report
        if process.returncode or not ok or f"FDS-{FDS_VERSION}" not in report:
            raise RuntimeError(f"Missing official completion/version marker or nonzero exit; inspect {out}/solver.log")
        record["status"] = "completed"
    except (Exception, KeyboardInterrupt) as err:
        record.update(status="failed", error=str(err) or type(err).__name__)
        raise
    finally:
        record["wall_seconds"] = round(time.monotonic() - tic, 4)
        _save(out, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("install").add_argument("--root", type=Path, default=DEFAULT_ROOT)
    subrun = sub.add_parser("run")
    subrun.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    subrun.add_argument("--deck", type=Path, required=True)
    subrun.add_argument("--out", type=Path, required=True, help="new result directory, never overwritten")
    subrun.add_argument("--threads", type=int, default=1)
    subrun.add_argument("--timeout", type=float, default=3600.0)
    args = parser.parse_args(argv)
    if args.action == "install":
        print(install(args.root))
    else:
        print(json.dumps(run(args.deck, args.out, args.threads, args.timeout, args.root), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"FDS runner: {exc}", file=sys.stderr)
        sys.exit(1)
