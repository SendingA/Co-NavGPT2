import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from utils.fire_world import fds_fields as fields
from utils.fire_world.runtime import FireWorld


def record(data, endian):
    mark = struct.pack(endian+"i", len(data))
    return mark+data+mark


def fixture(tmp, endian="<"):
    case_dir = tmp/"registration"
    run = tmp/"solve"
    case_dir.mkdir()
    run.mkdir()
    (case_dir/"case.fds").write_text("test data only\n")
    (run/"case.fds").write_bytes((case_dir/"case.fds").read_bytes())
    deck_hash = fields.sha256(case_dir/"case.fds")
    case = {
        "scene_id": "room", "plan_id": "burn", "chid": "case", "ambient_c": 20,
        "t_end_s": 1, "output_interval_s":1, "solid_file": "solid.npy", "deck_file": "case.fds", "deck_sha256": deck_hash,
        "grid": {"shape_xyz": [2,3,4], "fds_ijk": [2,4,3], "voxel_m": 1.,
                 "origin_world_m": [7,8,9], "fds_bounds_m": [0,2,0,4,0,3],
                 "fds_local_from_world":"(X-Xmin, Zmax-Z, Y-Ymin)", "solid_axes":"world_xyz_y_up"},
    }
    solid = np.zeros((2,3,4), dtype=bool)
    solid[1,2,0] = True
    np.save(case_dir/"solid.npy", solid)
    case["solid_sha256"] = fields.sha256(case_dir/"solid.npy")
    manifest = case_dir/"case.json"
    manifest.write_text(json.dumps(case))
    solver = {"status":"completed", "chid":"case", "deck_sha256":deck_hash, "fds_version":"unit test",
              "executable_sha256":"test", "release_url":"test", "release_sha256":"test"}
    (run/"run_manifest.json").write_text(json.dumps(solver))
    (run/"case.out").write_text("STOP: FDS completed successfully (CHID: case)\n")
    smv = ["GRID mesh", " 2 4 3", "PDIM", "0 2 0 4 0 3 1 1 1"]
    for ax, dim in zip("XYZ", (2,4,3)):
        smv += ["TRN"+ax, "0"] + [f"{i}  {i}." for i in range(dim+1)]
    # encoded sentinel ensures half-cell crop or axis/sign errors are visible.
    i,j,k = np.indices((3,5,4))
    data = 100*i+10*j+k
    for idx, (quantity, (_, units, short)) in enumerate(fields.FIELDS.items()):
        name = f"slice{idx}.sf"
        smv += ["SLCC 1 # STRUCTURED", name, quantity, short, units]
        header = [s.encode().ljust(30) for s in (quantity, short, units)]
        header += [struct.pack(endian+"6i", 0,2,0,4,0,3)]
        for frame in (0, 1):
            header += [struct.pack(endian+"f", frame), (data+1000*frame).astype(endian+"f4").tobytes(order="F")]
        (run/name).write_bytes(b"".join(record(b,endian) for b in header))
    (run/"case.smv").write_text("\n".join(smv)+"\n")
    return manifest, run, tmp/"results"


class TestFields(TestCase):
    def test_instantaneous_probe_detects_misregistered_volume(self):
        for match in (True, False):
            with self.subTest(match=match), TemporaryDirectory() as tmp:
                manifest, run, root = fixture(Path(tmp))
                case = json.loads(manifest.read_text())
                case["probes"] = [{"id":"off_axis", "index_xyz":[0,1,3], "world_xyz_m":[7.5,9.5,12.5]}]
                manifest.write_text(json.dumps(case))
                measured = 112 if match else 142
                (run/"case_devc.csv").write_text(
                    f"s,C,1/m,kW/m3\nTime,off_axis_T,off_axis_K,off_axis_Q\n"
                    f"0,{measured},112,112\n1,1112,1112,1112\n")
                if match:
                    dest = fields.import_case(manifest,run,root)
                    check = json.loads((dest/"timeline_meta.json").read_text())["fds"]["independent_device_crosscheck"]
                    self.assertEqual(check["off_axis_T"]["max_abs_diff"], 0)
                else:
                    with self.assertRaisesRegex(ValueError,"Independent device"):
                        fields.import_case(manifest,run,root)
                    self.assertFalse((root/"room"/"burn").exists())

    def test_asymmetric_registration_units_runtime_and_caps(self):
        for endian in ("<", ">"):
            with self.subTest(endian=endian), TemporaryDirectory() as tmp:
                manifest, run, root = fixture(Path(tmp), endian)
                dest = fields.import_case(manifest,run,root)
                with np.load(dest/"fds_physical.npz",allow_pickle=False) as data:
                    self.assertEqual(data["temperature_c"].shape,(2,2,3,4))
                    self.assertEqual(data["temperature_c"][0,0,0,0],141)
                    self.assertEqual(data["temperature_c"][0,0,0,3],111)
                    self.assertEqual(data["hrrpuv_kw_m3"][1,1,2,0],1243)
                    self.assertEqual(data["extinction_per_m"][0,0,0,0],141)
                    self.assertTrue(data["solid"][1,2,0])
                replay = FireWorld.load("room","burn",root)
                self.assertEqual(replay.temp[0,1,2,0],20)
                self.assertEqual(replay.temp[1,0,0,3],1111)
                self.assertEqual(replay.smoke[0,0,0,0],1)
                self.assertAlmostEqual(replay.flame[0,0,0,0],0.141,places=6)
                self.assertEqual(replay.flame[1,1,2,0],0)
                np.testing.assert_array_equal(replay.origin,[7,8,9])
                with self.assertRaises(FileExistsError):
                    fields.import_case(manifest,run,root)

    def test_reject_stale_corrupt_and_incompatible_data_without_publication(self):
        for error in ("stale deck", "failed", "truncated", "units", "node", "wrong grid","different clocks", "cadence"):
            with self.subTest(error=error), TemporaryDirectory() as tmp:
                manifest, run, root = fixture(Path(tmp))
                if error == "cadence":
                    case = json.loads(manifest.read_text())
                    case["output_interval_s"] = .5
                    manifest.write_text(json.dumps(case))
                if error == "stale deck":
                    (run/"case.fds").write_text("changed")
                if error == "failed":
                    (run/"case.out").write_text("STOP: Numerical Instability (CHID: case)")
                if error == "truncated":
                    f = run/"slice2.sf"
                    f.write_bytes(f.read_bytes()[:-1])
                if error == "different clocks":
                    f = run/"slice2.sf"
                    contents = bytearray(f.read_bytes())
                    # header = 3*(30+8)+(24+8); each frame holds 60 floats + 20 bytes
                    contents[146+260+4:146+260+8] = struct.pack("<f",.75)
                    f.write_bytes(contents)
                if error in ("units","node","wrong grid"):
                    f = run/"case.smv"
                    old,new = {"units":("1/m","1/s"),"node":("SLCC","SLCF"),"wrong grid":("1  1.","1  1.2")}[error]
                    f.write_text(f.read_text().replace(old,new))
                with self.assertRaises(ValueError):
                    fields.import_case(manifest,run,root)
                self.assertFalse((root/"room"/"burn").exists())

    def test_camera_extinction_default(self):
        # The importer itself need not load the project's optional renderer stack.
        import runpy
        module = runpy.run_path(str(Path(__file__).resolve().parents[1]/"utils/fire_sensors/config.py"))
        self.assertEqual(fields.DEFAULT_K_EXT,module["VoxelSmokeConfig"]().smoke_k_ext)
