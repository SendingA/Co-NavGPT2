"""Derive the optional plume-exchange profile for ONE room and source program.

Example: python scripts/prepare_plume_exchange_profile.py --room room.json
    --material material.json --out new-profile.json
Then use export_fixed_room_timeline.py with the SAME --room and the derived
--profile (no --fuel-profile). This step changes no native timelines.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.fire_world.calibrated_smoke import RoomSmokeInputs
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke
from utils.fire_world.fuel_optics import power_schedule_from_mass_loss
from utils.fire_world.plume_exchange import effective_profile

BASE = ROOT / "configs/fire_world/cargo_layer_faa_v2.json"
RULE = ROOT / "configs/fire_world/plume_turnover_v1.json"
KEYS = ("heat_of_combustion_mj_per_kg", "soot_yield_kg_per_kg", "mass_extinction_m2_per_kg")


def load(path):
    raw = Path(path).read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value, sha256(raw).hexdigest()


def material_values(raw):
    if raw.get("schema") == "fuel_optics_v1":
        if any(k in raw for k in KEYS) or not isinstance(raw.get("fuel"), dict):
            raise ValueError("Ambiguous material: use the fuel object for all three optical properties")
        raw = raw["fuel"]
    elif "fuel" in raw or "reference" in raw or "material" in raw:
        raise ValueError("Pass a flat physical material object or a fuel_optics_v1 material file")
    for key in KEYS:
        v = raw.get(key)
        if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"Missing or invalid positive physical property: {key}")
    if raw["soot_yield_kg_per_kg"] > 1:
        raise ValueError("Soot yield must not exceed 1 kg/kg")
    return deepcopy(raw)


def prepare(room_path, out, *, base_profile=BASE, rule_path=RULE, material=None):
    room, room_hash = load(room_path)
    base, base_hash = load(base_profile)
    rule, rule_hash = load(rule_path)
    if (base.get("model") != "cargo_layer_smoke_v2" or "plume_profile_preparation" in base
            or "plume_exchange" in base):
        raise ValueError("Expected an underived cargo_layer_smoke_v2 base profile")
    if room.pop("mechanical_ventilation", None) != "off":
        raise ValueError("Explicit mechanical_ventilation:'off' required")
    vol = room.pop("free_volume_m3", None)
    if isinstance(vol, bool) or not isinstance(vol, (int,float)) or not math.isfinite(vol) or vol<=0:
        raise ValueError("A positive geometric free_volume_m3 is required")
    if material is None:
        mat, mat_hash = material_values(base["material"]), None
    else:
        raw, mat_hash = load(material)
        mat = material_values(raw)
    base["material"] = mat
    if ("source_schedule" in room) == ("mass_loss_schedule_kg_per_s" in room):
        raise ValueError("Supply exactly one source: physical MW OR mass_loss_schedule_kg_per_s")
    from_mass = "mass_loss_schedule_kg_per_s" in room
    if from_mass:
        # Same input convention and unit conversion as the existing exporter.
        named = dict(mat, name="room material")
        room["source_schedule"] = power_schedule_from_mass_loss(room.pop("mass_loss_schedule_kg_per_s"),
            {"schema":"fuel_optics_v1", "reference":named, "fuel":named})
    inputs = RoomSmokeInputs(**room)
    CargoLayerSmoke(inputs,base,.5,free_volume_m3=vol)  # geometry, bounds and finite full schedule
    profile = effective_profile(inputs,base,rule)
    profile["plume_profile_preparation"] = {
        "room_sha256":room_hash,"base_profile_sha256":base_hash,"material_file_sha256":mat_hash,
        "rule_sha256":rule_hash, "input_kind":"mass_loss_kg_per_s" if from_mass else "prescribed_HRR_MW",
        "free_volume_m3":vol, "use":"Use only with the same room definition/source schedule and material; regenerate for any change."}
    dest = Path(out)
    data = (json.dumps(profile, indent=2, allow_nan=False)+"\n").encode()
    if dest.exists() and dest.read_bytes()==data:
        return profile
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("xb") as fp:  # refuse to clobber an existing different profile or any input
        fp.write(data)
    return profile


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--room",type=Path,required=True,help="No-fan room JSON accepted by the v2 exporter")
    p.add_argument("--out",type=Path,required=True,help="New JSON (byte-identical replays are allowed)")
    p.add_argument("--base-profile",type=Path,default=BASE)
    p.add_argument("--rule",type=Path,default=RULE)
    p.add_argument("--material",type=Path,help="Flat fuel properties or fuel_optics_v1 with mass extinction; otherwise use base material")
    a=p.parse_args()
    result=prepare(a.room,a.out,base_profile=a.base_profile,rule_path=a.rule,material=a.material)
    print(f"{a.out}: exchange_time_s={result['parameters']['exchange_time_s']:.8g}; room sha256={result['plume_profile_preparation']['room_sha256']}")
