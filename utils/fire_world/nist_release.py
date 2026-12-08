"""Identity and preflight guard for the frozen NIST-experiment transfer release."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path("configs/fire_world/nist_transfer_release_v1.json")


def verify_frozen_release(root=ROOT):
    """Refuse to bake under this release name if a sealed core or profile drifted."""
    root = Path(root)
    data = (root / MANIFEST).read_bytes()
    release = json.loads(data)
    for path, expected in release["sha256"].items():
        observed = hashlib.sha256((root / path).read_bytes()).hexdigest()
        if observed != expected:
            raise ValueError(f"{release['release_id']}: frozen dependency changed: {path}")
    return dict(release_id=release["release_id"], manifest_sha256=hashlib.sha256(data).hexdigest(),
                sha256=release["sha256"])
