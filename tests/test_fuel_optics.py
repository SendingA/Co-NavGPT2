import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.export_fixed_room_timeline import ROOT, export
from utils.fire_world.calibrated_smoke import CompartmentSmoke, RoomSmokeInputs
from utils.fire_world.fuel_optics import EMISSION, power_schedule_from_mass_loss, source_factor, with_fuel_optics


def materials():
    return {
        "schema": "fuel_optics_v1",
        "reference": {"name": "A", "soot_yield_kg_per_kg": .02, "heat_of_combustion_mj_per_kg": 40},
        "fuel": {"name": "B", "soot_yield_kg_per_kg": .04, "heat_of_combustion_mj_per_kg": 20},
    }


PROFILE = ROOT / "configs/fire_world/fixed_smoke_v1.json"


class FuelOpticsTests(unittest.TestCase):
    def test_source_factor_and_identity(self):
        s = materials()
        self.assertEqual(source_factor(s), 4)
        self.assertEqual(source_factor(s, "yield_only"), 2)
        s["fuel"] = copy.deepcopy(s["reference"])
        for mode in ("energy_normalized", "yield_only"):
            self.assertEqual(source_factor(s, mode), 1)

    def test_nonmutation_and_transform_of_optical_depth(self):
        s = materials()
        p = json.loads(PROFILE.read_text())
        saved = copy.deepcopy(p)
        pf = with_fuel_optics(p,s)
        self.assertDictEqual(p, saved)
        self.assertDictEqual(pf["fixed"], p["fixed"])
        for k, v in p["parameters"].items():
            self.assertEqual(pf["parameters"][k], v*(4 if k == EMISSION else 1))
        with self.assertRaises(ValueError):
            with_fuel_optics(pf,s)
        room = RoomSmokeInputs((0,0,0,4,4,4), (1,1,1), ((0.,.003),), 1.1)
        models = [CompartmentSmoke(room, pp, duration_s=120) for pp in (p,pf)]
        times = np.arange(0,120,10)
        before, after = [m.beam_percent((1,2,1),(3,2,1), times)/100 for m in models]
        self.assertGreater(np.ptp(before), 1.e-3)
        # For unsaturated smoke generated in the same flow, optical depth scales
        # by 4, NOT transmission itself. This also checks the door loss is fixed.
        np.testing.assert_allclose(after, before**4, rtol=1.e-10)

    def test_physical_units_and_rejection(self):
        s = materials()
        self.assertEqual(power_schedule_from_mass_loss([(0,0),(1,.001)],s), ((0.,0.),(1.,.02)))
        with self.assertRaises(ValueError):
            power_schedule_from_mass_loss([(1,.1),(1,.2)],s)
        with self.assertRaises(ValueError):
            source_factor(dict(s, mass_loss_to_hrr_heat_mj_per_kg=22))
        for prop, val in [("heat_of_combustion_mj_per_kg",0), ("heat_of_combustion_mj_per_kg",float("inf")),
                          ("soot_yield_kg_per_kg",1.2), ("soot_yield_kg_per_kg",-1)]:
            bad = copy.deepcopy(s)
            bad["fuel"][prop] = val
            with self.assertRaises(ValueError):
                source_factor(bad)
        with self.assertRaises(ValueError):
            source_factor(s,"bad_mode")

    def test_default_and_opt_in_export(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            native_dir = tmp/"original"; native_dir.mkdir()
            nat = native_dir/"timeline.npz"
            shape=(3,4,4,4)
            meta={"shape":[4,4,4],"voxel_m":1.,"origin":[0,0,0],"ambient_c":25.}
            base=np.zeros(shape, dtype=np.float16)
            np.savez_compressed(nat, smoke=base, temp=base+25, flame=base+.1,
                                times=np.array([0.,20.,60.]),meta_json=np.array(json.dumps(meta)))
            path=tmp/"room.json"; materialfile=tmp/"fuel.json"; materialfile.write_text(json.dumps(materials()))
            room={"bounds_xyz_m":[0,0,0,4,4,4],"source_xyz_m":[1,1,1],"door_area_m2":1.,
                  "source_schedule":[[0,0.],[1,.002]],"mechanical_ventilation":"off"}
            path.write_text(json.dumps(room))
            default=export(nat,path,PROFILE,tmp/"baseline")
            self.assertNotIn("fuel_optics",default)
            room.pop("source_schedule")
            room["mass_loss_schedule_kg_per_s"]=[[0.,0.],[1.,.0001]]
            path.write_text(json.dumps(room))
            alt=export(nat,path,PROFILE,tmp/"treated",fuel_profile=materialfile)
            self.assertEqual(alt["fuel_optics"]["source_factor"], 4)
            self.assertEqual(alt["fuel_optics"]["input_kind"],"prescribed_mass_loss_kg_per_s")
            with np.load(tmp/"baseline"/"timeline.npz") as a, np.load(tmp/"treated"/"timeline.npz") as b:
                for k in ("times","temp","flame"):
                    np.testing.assert_array_equal(a[k],b[k])
                self.assertGreater(float(b["smoke"].max()),0)
                np.testing.assert_allclose(b["smoke"], 4*a["smoke"], rtol=.003, atol=1.e-7)
            room["source_schedule"]=[[0.,0.],[1.,.002]]
            path.write_text(json.dumps(room))
            with self.assertRaisesRegex(ValueError,"not both"):
                export(nat,path,PROFILE,tmp/"both",fuel_profile=materialfile)


if __name__ == "__main__":
    unittest.main()
