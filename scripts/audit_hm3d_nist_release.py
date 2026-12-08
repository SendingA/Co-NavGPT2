"""Independently check HM3D release identity, playback units and invariant native flame."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.fire_world.nist_release import verify_frozen_release


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def replay_case(casefile, sub, native, output):
    # Recreate from the registered inputs and native cache only. In particular
    # there is no FDS fields/device/HRR directory in the reproduced fixture.
    from scripts.bake_hm3d_fireworld_nist import bake
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        case_dir=work/"case"
        src_dir=work/"native"/sub
        src_dir.mkdir(parents=True)
        case_dir.mkdir()
        for name in ("timeline.npz","timeline_meta.json"):
            shutil.copy2(native/name,src_dir/name)
        for name in (casefile.name,"solid.npy"):
            shutil.copy2(casefile.parent/name,case_dir/name)
        again=bake(case_dir/casefile.name, work/"native",work/"baked")
        for fname in ("timeline.npz","fireworld_nist_physical.npz"):
            with np.load(again/fname,allow_pickle=False) as a, np.load(output/fname,allow_pickle=False) as b:
                if set(a.files)!=set(b.files):
                    raise ValueError(f"replay field names changed in {fname}")
                for k in a.files:
                    np.testing.assert_array_equal(a[k],b[k],err_msg=f"replay {sub}/{fname}/{k}")


def audit(reference, target, replay=False):
    release = verify_frozen_release()
    records = []
    for file in sorted((reference/"cases").glob("*/case.json")):
        case = json.loads(file.read_text())
        sub = Path(case["scene_id"])/case["plan_id"]
        native = reference/"timelines"/"fireworld"/sub
        output = target/"timelines"/"fireworld_nist"/sub
        meta = json.loads((output/"timeline_meta.json").read_text())
        if (meta["backend"] != "fireworld_nist" or meta["scene_id"] != case["scene_id"] or
                meta["plan_id"] != case["plan_id"] or meta["release"] != release or
                meta["case_sha256"] != digest(file) or meta["solid_sha256"] != case["solid_sha256"]):
            raise ValueError(f"release or case identity mismatch for {sub}")
        paths = {k:p for k,p in (
            ("native",native/"timeline.npz"),("transfer",output/"timeline.npz"),
            ("physical",output/"fireworld_nist_physical.npz"))}
        with np.load(paths["native"],allow_pickle=False) as old, \
             np.load(paths["transfer"],allow_pickle=False) as new, \
             np.load(paths["physical"],allow_pickle=False) as raw:
            k, temp = raw["extinction_per_m"], raw["temperature_c"]
            solid = np.load(file.with_name("solid.npy"),allow_pickle=False)
            np.testing.assert_array_equal(solid,raw["solid"])
            np.testing.assert_array_equal(old["times"],new["times"])
            np.testing.assert_array_equal(new["times"],raw["times"])
            if old["flame"].dtype != new["flame"].dtype or old["flame"].tobytes()!=new["flame"].tobytes():
                raise ValueError(f"native flame bytes not preserved for {sub}")
            if np.any(k<0) or not np.isfinite(k).all() or not np.isfinite(temp).all():
                raise ValueError(f"invalid physical field for {sub}")
            np.testing.assert_array_equal(k[:,solid],0.)
            np.testing.assert_array_equal(temp[:,solid],case["ambient_c"])
            np.testing.assert_array_equal(temp.astype(new["temp"].dtype),new["temp"])
            np.testing.assert_array_equal(np.clip(k/meta["smoke_k_ext_per_m"],0,1)
                                          .astype(new["smoke"].dtype),new["smoke"])
            records.append(dict(scene=case["scene_id"],frames=len(raw["times"]),
                                gas_cells=int((~solid).sum()),flame_bytes_unchanged=True,
                                sensor_fields_exact_at_storage_precision=True,
                                max_uncapped_K_per_m=float(k.max()),
                                file_sha256={key:digest(p) for key,p in paths.items()}))
            beam=case["beam"]
            ends=np.asarray([beam["start_index_xyz"],beam["end_index_xyz"]],int)
            origin=np.asarray(meta["origin"])
            heights=origin[1]+(ends[:,1]+.5)*meta["voxel_m"]
            records[-1]["beam_height_minus_model_layer_interface_m"]=(
                heights-float(meta["smoke_interface_y_m"])).tolist()
        if replay:
            replay_case(file,sub,native,output)
            records[-1]["replay_without_fds_result_files_exact"] = True
    if not records:
        raise ValueError("no registered scenes")
    return dict(release=release,scenes=records)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference",type=Path,default=ROOT/"outputs/validation/hm3d_fds_backend_v2")
    ap.add_argument("--target",type=Path,default=ROOT/"outputs/validation/hm3d_fireworld_nist_v1")
    ap.add_argument("--out",type=Path)
    ap.add_argument("--replay",action="store_true",help="Rebuild each case from inputs only and compare every field.")
    args=ap.parse_args()
    result=json.dumps(audit(args.reference,args.target,args.replay),indent=2,allow_nan=False)+"\n"
    if args.out:
        args.out.write_text(result)
    else:
        print(result,end="")
