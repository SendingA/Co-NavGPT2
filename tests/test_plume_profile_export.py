"""Synthetic integration tests of the optional profile -> existing timeline exporter."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.prepare_plume_exchange_profile import BASE, material_values, prepare
from scripts.export_fixed_room_timeline import export
from utils.fire_world.calibrated_smoke import RoomSmokeInputs
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke


class PlumeProfileExportTest(unittest.TestCase):
    def test_mass_power_and_export_roundtrip(self):
        with TemporaryDirectory() as temp:
            d=Path(temp);native=d/"original";native.mkdir()
            p=native/"timeline.npz";times=np.array([0.,20.,60.])
            a=np.full((3,4,4,4),.125,np.float16)
            meta={"origin":[0.,0.,0.],"shape":[4,4,4],"voxel_m":.5}
            np.savez_compressed(p,smoke=a,flame=a+.125,temp=a+25,times=times,meta_json=np.array(json.dumps(meta)))
            original=p.read_bytes()
            mat={"name":"test material","heat_of_combustion_mj_per_kg":20.,
                 "soot_yield_kg_per_kg":.08,"mass_extinction_m2_per_kg":8500.}
            flat=d/"flat.json";nested=d/"nested.json"
            flat.write_text(json.dumps(mat));nested.write_text(json.dumps(
                {"schema":"fuel_optics_v1","reference":mat,"fuel":mat}))
            r={"mechanical_ventilation":"off","free_volume_m3":8.,"source_xyz_m":[.5,.2,.5],
               "bounds_xyz_m":[0.,0.,0.,2.,2.,2.],"door_area_m2":0.}
            mass=[[0.,.0001],[60.,.0001]];hrr=[[t,m*20.] for t,m in mass]
            mpath=d/"room_mass.json";ppath=d/"room_power.json"
            mpath.write_text(json.dumps(dict(r,mass_loss_schedule_kg_per_s=mass)))
            ppath.write_text(json.dumps(dict(r,source_schedule=hrr)))
            mconfig=d/"derived"/"mass.json";pconfig=d/"power.json"
            mp=prepare(mpath,mconfig,material=flat);pp=prepare(ppath,pconfig,material=nested)
            self.assertEqual(mp["material"],mat)
            self.assertEqual(mp["plume_exchange"],pp["plume_exchange"])
            self.assertNotEqual(mp["parameters"]["exchange_time_s"],json.loads(BASE.read_text())["parameters"]["exchange_time_s"])
            self.assertEqual(mp,prepare(mpath,mconfig,material=flat))
            with self.assertRaises(FileExistsError):
                prepare(ppath,mconfig,material=nested)
            with self.assertRaises(ValueError):
                prepare(ppath,d/"duplicate.json",base_profile=mconfig)
            export(p,mpath,mconfig,d/"mass");export(p,ppath,pconfig,d/"power")
            geom=RoomSmokeInputs(r["bounds_xyz_m"],r["source_xyz_m"],hrr,0.)
            fi=CargoLayerSmoke(geom,pp,60.,free_volume_m3=8.)
            pts=np.stack(np.meshgrid(*([np.arange(.25,2.,.5)]*3),indexing="ij"),axis=-1)
            with np.load(d/"mass"/"timeline.npz") as aa,np.load(d/"power"/"timeline.npz") as bb:
                np.testing.assert_array_equal(aa["smoke"],bb["smoke"])
                np.testing.assert_array_equal(aa["smoke"],np.asarray([fi.smoke(pts,t) for t in times],np.float16))
                self.assertGreater(aa["smoke"][-1].max(),0)
                np.testing.assert_array_equal(aa["times"],times)
                np.testing.assert_array_equal(aa["temp"],a+25)
                np.testing.assert_array_equal(aa["flame"],a+.125)
            self.assertEqual(p.read_bytes(),original)

    def test_fail_closed_on_ambiguous_material_room(self):
        v={"heat_of_combustion_mj_per_kg":20.,"soot_yield_kg_per_kg":.1,"mass_extinction_m2_per_kg":7400.}
        for wrong in ({"fuel":v}, dict(v,schema="fuel_optics_v1",fuel=v),
                      {"schema":"fuel_optics_v1","fuel":{"soot_yield_kg_per_kg":.1}},
                      dict(v,mass_extinction_m2_per_kg=float("nan")),dict(v,soot_yield_kg_per_kg=1.1)):
            with self.subTest(wrong=wrong),self.assertRaises(ValueError):
                material_values(wrong)
        with TemporaryDirectory() as tmp:
            d=Path(tmp);r={"mechanical_ventilation":"off","free_volume_m3":1.,
              "bounds_xyz_m":[0,0,0,1,1,1],"source_xyz_m":[.5,.1,.5],"door_area_m2":0}
            for delta in ({},{"mechanical_ventilation":"on","source_schedule":[[0,.02]]},
                          {"free_volume_m3":2.,"source_schedule":[[0,.02]]},
                          {"source_schedule":[[0,.02]],"mass_loss_schedule_kg_per_s":[[0,.01]]}):
                room=d/"room.json";room.write_text(json.dumps(dict(r,**delta)))
                with self.subTest(room=delta),self.assertRaises(ValueError):
                    prepare(room,d/"new.json")
                self.assertFalse((d/"new.json").exists())


if __name__=="__main__":
    unittest.main()
