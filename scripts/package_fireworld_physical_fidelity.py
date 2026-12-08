"""Collect the full local FireWorld physical-validation study without changing any originals.

Standard library only. Building requires the completed study's original raw and
generated files; those are not all distributed in the public results subset.
Do not publish a full local snapshot without a separate data and metadata audit.
Use --verify either in the original checkout or in a relocated snapshot.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SPEC = "configs/validation/fireworld_physical_fidelity_v1.json"
MANIFEST = "BUNDLE_MANIFEST.json"
FORMAT = "fireworld-physical-fidelity/v1"
DEFAULT = ROOT / "outputs/fireworld_physical_fidelity"


def relative(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or path == Path("."):
        raise ValueError(f"Expected safe relative path, got {name!r}")
    return path


def local(base, name):
    path = base / relative(name)
    if path != path.resolve():
        raise ValueError(f"Symbolic links are not bundle inputs: {path}")
    return path


def transient(path):
    return "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo")


def inputs(root):
    root = Path(root).resolve()
    spec = json.loads((root / SPEC).read_text(encoding="utf-8"))
    names = [SPEC, "scripts/package_fireworld_physical_fidelity.py",
             "tests/test_fireworld_physical_fidelity_bundle.py", *spec["trees"]]
    names += ["scripts/" + f for f in spec["scripts"]]
    names += ["tests/" + f for f in spec["tests"]]
    mapping = {"index.html": "docs/fireworld_physical_fidelity_index.html"}
    for name in names:
        p = local(root, name)
        if not p.exists():
            raise FileNotFoundError(p)
        for f in (p.rglob("*") if p.is_dir() else (p,)):
            if transient(f.relative_to(root)):
                continue
            if f.is_symlink():
                raise ValueError(f"Unexpected link in study: {f}")
            if f.is_file():
                rel = f.relative_to(root).as_posix()
                mapping[rel] = rel
    return mapping


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build(root, dest, paths):
    root = Path(root).resolve()
    dest = Path(dest).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Snapshot already exists: {dest}. Use --verify or a new --out.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".physical-fidelity-", dir=dest.parent) as tmp:
        staging = Path(tmp).resolve() / "release"
        staging.mkdir()
        records = {}
        for target, source in sorted(paths.items()):
            out = local(staging, target)
            if out == staging / MANIFEST:
                raise ValueError("Reserved manifest path")
            src = local(root, source)
            if not src.is_file():
                raise FileNotFoundError(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out)
            checksum = digest(src)
            if digest(out) != checksum:
                raise ValueError(f"Copy mismatch: {source}")
            records[target] = dict(source=source, bytes=out.stat().st_size, sha256=checksum)
        (staging / MANIFEST).write_text(
            json.dumps(dict(format=FORMAT, files=records), ensure_ascii=False, indent=2)
            + "\n", encoding="utf-8")
        dest.mkdir()  # exclusive reservation; never replace a pre-existing snapshot
        staging.replace(dest)
    return len(records)


def verify(dest):
    dest = Path(dest).resolve()
    manifest = json.loads(local(dest, MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise ValueError("Not a FireWorld physical-fidelity manifest")
    records = manifest["files"]
    actual = set()
    for path in dest.rglob("*"):
        rel = path.relative_to(dest)
        if transient(rel):
            continue
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {rel}")
        if path.is_file() and str(rel) != MANIFEST:
            actual.add(rel.as_posix())
    expected = set(records)
    if actual != expected:
        raise ValueError(f"Missing: {sorted(expected-actual)}; unexpected: {sorted(actual-expected)}")
    for rel, record in records.items():
        path = local(dest, rel)
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Checksum/size mismatch: {rel}")
    return len(records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="Snapshot folder (must be new when building)")
    cli.add_argument("--verify", action="store_true", help="Check existing snapshot without originals")
    opt = cli.parse_args()
    out = opt.out or DEFAULT
    if opt.verify and opt.out is None:
        for candidate in (ROOT, ROOT / "physical_fidelity", DEFAULT):
            if (candidate / MANIFEST).is_file():
                out = candidate
                break
    if opt.verify:
        print(f"Verified {verify(out)} files: {out}")
    else:
        print(f"Collected {build(ROOT, out, inputs(ROOT))} files: {out / 'index.html'}")
