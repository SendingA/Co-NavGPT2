"""Discover precomputed, backend-labelled HM3D fields. Never select across backends."""
import json
import math
from pathlib import Path

from .plan_selection import is_auto_plan_id, resolve_project_path


BACKEND_TAGS = {"fireworld": "fireworld", "fds": "nist_fds", "fireworld_nist": "fireworld_nist"}
DEFAULT_CATALOG_ROOTS = {
    "fds": "outputs/fds",
    "fireworld_nist": "outputs/validation/hm3d_fireworld_nist_v1/timelines/fireworld_nist",
}


def uses_backend_catalog(args):
    return getattr(args, "fire_sim_backend", "fireworld") in DEFAULT_CATALOG_ROOTS or bool(
        getattr(args, "fire_backend_root", None))


def backend_root(args):
    backend = getattr(args, "fire_sim_backend", "fireworld")
    root = getattr(args, "fire_backend_root", None) or DEFAULT_CATALOG_ROOTS.get(backend)
    if root is None:
        raise ValueError(f"{backend!r} has no default tagged catalog; supply --fire_backend_root")
    return resolve_project_path(root)


def _safe_id(value):
    if value in ("", ".", "..") or Path(value).name != value:
        raise ValueError(f"invalid scene or plan id: {value!r}")
    return value


def backend_catalog(args, active_scene=None):
    """Return scene -> unique selected timeline directory, after checking sidecars."""
    root = backend_root(args)
    backend = getattr(args, "fire_sim_backend", "fireworld")
    tag = BACKEND_TAGS[backend]
    requested = getattr(args, "fire_world_plan_id", None)
    scene = getattr(args, "fire_backend_scene", None)
    if active_scene and scene and active_scene != scene:
        raise ValueError(f"active Habitat scene {active_scene} differs from requested {scene}")
    scene = active_scene or scene
    if not root.is_dir():
        raise FileNotFoundError(f"{backend} timeline root does not exist: {root}")
    found = {}
    for folder in ([root / _safe_id(scene)] if scene else sorted(root.iterdir())):
        if not folder.is_dir():
            continue
        plans = (sorted(folder.iterdir()) if is_auto_plan_id(requested)
                 else [folder / _safe_id(requested)])
        for plan in plans:
            if not (plan / "timeline.npz").is_file():
                continue
            meta = json.loads((plan / "timeline_meta.json").read_text())
            if (meta.get("backend"), meta.get("scene_id"), meta.get("plan_id")) != (
                    tag, folder.name, plan.name):
                raise ValueError(f"wrong backend or scene/plan identity for {plan} (expected {tag})")
            calibration = meta["fds"] if backend == "fds" else meta
            if not math.isclose(float(calibration["smoke_k_ext_per_m"]),
                                float(getattr(args,"fire_world_smoke_k_ext",4.))):
                raise ValueError(f"sensor smoke_k_ext does not match the baked optical scale in {plan}")
            if folder.name in found:
                raise ValueError(f"multiple {backend} plans in {folder}; supply --fire_world_plan_id")
            found[folder.name] = plan
    if not found:
        raise FileNotFoundError(f"no matching {backend} timeline in {root} (scene={scene}, plan={requested})")
    return found
