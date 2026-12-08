import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from scripts import bake_hm3d_fireworld_nist as tr


def fixture(folder):
    """Independent input fixture; no FDS run, sensor, native heat or FDS files exist."""
    case_dir=folder/"registered";case_dir.mkdir()
    solid=np.zeros((7,8,5),bool)
    solid[4,:,:]=True  # disconnected two-cell-width compartment
    np.save(case_dir/"solid.npy",solid)
    native=folder/"native"/"mock"/"reference"
    native.mkdir(parents=True)
    shape=solid.shape;times=np.arange(31,dtype=np.float32)
    origin=[1.,-2.,3.]; pitch=.25
    case=dict(schema_version=1,scene_id="mock",plan_id="reference",ambient_c=20.,
              duration_s=30.,solid_file="solid.npy",solid_sha256=tr.digest(case_dir/"solid.npy"),
              boundaries=dict(crop_faces="All six external faces OPEN except where scan solids cover them; no HVAC."),
              grid=dict(origin_world_m=origin,voxel_m=pitch,shape_xyz=shape),
              source=dict(fuel="PROPANE",area_m2=.125,radiative_fraction=.35,soot_yield=.015,
                          gas_indices_xyz=[[1,1,2],[2,1,2]],heat_of_combustion_kj_kg=46400.,
                          position_world_m=[1.5,-1.75,3.625],schedule_kw=[[0.,0.],[5,40],[20,40],[25,0],[30,0]]))
    path=case_dir/"case.json";path.write_text(json.dumps(case))
    side=dict(backend="fireworld",scene_id="mock",plan_id="reference",solid_sha256=case["solid_sha256"],
              case_sha256=tr.digest(path),voxel_m=pitch,shape=shape,origin=origin,ambient_c=20.)
    (native/"timeline_meta.json").write_text(json.dumps(side))
    flame=np.zeros((len(times),*shape),np.float16)
    flame[5:9,1,1,2]=.875
    np.savez(native/"timeline.npz",flame=flame,times=times)
    return path,solid,flame


class TransferTests(TestCase):
    def test_disconnected_volume_and_passive_aperture(self):
        with TemporaryDirectory() as tmp:
            path,solid,_=fixture(Path(tmp))
            c=json.loads(path.read_text());s=c["source"]
            air,g=tr.geometry(solid,s["gas_indices_xyz"],np.array([1.,-2.,3.]),.25)
            self.assertEqual(g["connected_air_cells"],4*8*5)
            self.assertEqual(g["disconnected_air_cells"],2*8*5)
            self.assertEqual(g["heat_bounding_volume_m3"],g["free_volume_m3"])
            self.assertEqual(g["open_face_areas_m2"]["Xmax"],0.)
            self.assertEqual(g["passive_vertical_area_m2"],.25**2*(8*5+2*8*4))
            self.assertAlmostEqual(g["equivalent_opening_height_m"],2.)
            self.assertFalse(air[-1].any())
            with self.assertRaisesRegex(ValueError,"single air"):
                tr.geometry(solid,[[2,1,2],[6,1,2]],np.zeros(3),.25)

    def test_public_field_agrees_with_uncapped_extinction(self):
        b=tr.load(tr.ROOT/tr.SMOKE)
        inp=tr.RoomSmokeInputs((0,0,0,2,2,2),(1,.5,1),((0,0),(1,1),(90,1)),0.,20.)
        model=tr.CargoLayerSmoke(inp,b,90,free_volume_m3=8)
        pts=np.array([[1,1.99,1],[1,.7,1],[.3,1.,.3]])
        raw=tr.raw_extinction(model,pts,90)
        self.assertGreater(raw.max(),model.ext)
        np.testing.assert_allclose(np.clip(raw/model.ext,0.,1.),model.smoke(pts,90))

    def test_flame_identity_and_no_fds_access(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            path,solid,flame=fixture(root)
            dest=tr.bake(path,root/"native",root/"new")
            meta=tr.load(dest/"timeline_meta.json")
            self.assertEqual(meta["heat_closures"],tr.load(tr.ROOT/tr.HEAT)["parameters"])
            self.assertEqual(meta["transferred_heat_source"]["radiant_fraction"],.35)
            self.assertAlmostEqual(meta["transferred_heat_source"]["source_radius_m"],np.sqrt(.125/np.pi))
            self.assertEqual(meta["material"]["heat_of_combustion_mj_per_kg"],46.4)
            self.assertAlmostEqual(meta["energy_budget_j"]["prescribed"],8e5)
            with np.load(dest/"timeline.npz") as z,np.load(dest/"fireworld_nist_physical.npz") as p:
                np.testing.assert_array_equal(z["flame"],flame)
                self.assertEqual(z["flame"].dtype,flame.dtype)
                self.assertEqual(z["temp"].dtype,np.float16)
                keep=p["source_connected_air"]
                self.assertFalse(np.any(solid & keep))
                self.assertTrue((p["temperature_c"][:,~keep]==20.).all())
                self.assertTrue((p["extinction_per_m"][:,~keep]==0.).all())
                self.assertTrue((p["temperature_c"][0]==20).all())
                self.assertGreater(p["temperature_c"][:,keep].max(),20)
                self.assertGreater(p["extinction_per_m"][:,keep].max(),0)
                np.testing.assert_array_equal(z["smoke"],np.clip(p["extinction_per_m"]/4.,0.,1.).astype("f2"))
            with self.assertRaises(FileExistsError):
                tr.bake(path,root/"native",root/"new")
