"""Physical invariants on synthetic cases. Do not use any validation outcomes here."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.export_fixed_room_timeline import export
from utils.fire_world.calibrated_smoke import RoomSmokeInputs
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke


class CargoLayerTests(unittest.TestCase):
    def setUp(self):
        self.material = {"heat_of_combustion_mj_per_kg": 20.0, "soot_yield_kg_per_kg": 0.10,
                         "mass_extinction_m2_per_kg": 8000.0}
        self.profile = {
            "model": "cargo_layer_smoke_v2", "material": self.material,
            "parameters": {"upper_volume_fraction": 0.35, "exchange_time_s": 25.0,
                           "ceiling_speed_m_per_s": 0.25},
            "fixed": {"plume_rise_m_per_s": 1., "renderer_extinction_per_m": 4.,
                      "background_decay_per_s": .0008, "passive_door_exchange_m_per_s": .657966059329904},
        }
        self.room = RoomSmokeInputs((0,0,0,2,2,2), (.5,.2,.5), ((0.,.001),), 0.)

    def field(self, room=None, config=None, dt=.5, volume=8., end=60.):
        return CargoLayerSmoke(self.room if room is None else room,
                               self.profile if config is None else config,
                               duration_s=end, dt_s=dt, free_volume_m3=volume)

    def test_units_volume_and_burden_balance(self):
        f = self.field()
        # 1 kW / (20 MJ/kg) * 0.1 kg soot/kg * 8000 m²/kg = 0.04 m²/s.
        # In an 8 m³ enclosure this adds 0.005 m^-1 per second (before loss).
        expected = .001/20*.1*8000/8 * (f.t[1]-f.t[0])
        self.assertAlmostEqual(f.mean_extinction[1], expected, delta=expected*.001)
        reduced = self.field(volume=6.)  # explicit volume; do not silently use box volume
        self.assertAlmostEqual(reduced.mean_extinction[1]/f.mean_extinction[1], 8/6, places=6)
        self.assertEqual(f.mean_extinction[0], 0.)
        for field in (f, reduced):
            np.testing.assert_allclose(.35*field.upper_extinction+.65*field.lower_extinction,
                                       field.mean_extinction, atol=1e-13)
            self.assertTrue(np.all(field.upper_extinction >= field.lower_extinction-1e-12))
            self.assertTrue(np.all(field.lower_extinction >= 0))

    def test_source_contrast_and_delay_are_separate(self):
        zero = self.field(room=replace(self.room, source_schedule=((0.,0.),)))
        near = np.array([.5,1.95,.5])
        far = np.array([1.5,1.95,.5])
        f = self.field()
        zero_t = np.linspace(0,60,19)
        np.testing.assert_array_equal(zero.beam_percent(near,far,zero_t), np.full(19,100.))
        d = f.delay_s(np.stack([near,far]))
        self.assertGreater(d[0],0)
        self.assertAlmostEqual(d[1]-d[0],1/.25,places=8)
        between = float(np.mean(d))
        smoke = f.smoke(np.stack([near,far,near+[4,0,0]]),between)
        self.assertGreater(smoke[0],0.)
        np.testing.assert_array_equal(smoke[1:], [0.,0.])
        self.assertEqual(f.smoke(near,0.),0.)
        # Doubling mass-specific extinction increases optical depth, not the
        # speed of the gas. The synthetic concentrations are below clipping.
        strong = deepcopy(self.profile)
        strong["material"]["mass_extinction_m2_per_kg"] *= 2
        other = self.field(config=strong)
        np.testing.assert_allclose(other.delay_s(np.stack([near,far])),d)
        np.testing.assert_allclose(other.beam_percent(near,far,zero_t)/100,
                                   (f.beam_percent(near,far,zero_t)/100)**2,rtol=3e-8)

    def test_observer_matches_native_quadrature_and_refined_time_step(self):
        n=10
        start=np.array([.15,1.92,.65]); stop=np.array([1.8,1.50,1.4])
        points = np.linspace(start,stop,n)
        samples = np.arange(0.,61.,2.)
        f=self.field()
        direct = np.array([100*np.exp(-4*f.smoke(points,t).sum()/(n-1)) for t in samples])
        beam=f.beam_percent(start,stop,samples,n=n)
        np.testing.assert_allclose(beam,direct,rtol=2e-9)
        self.assertLess(beam.min(),99.)
        self.assertTrue(np.all((beam>0) & (beam<=100)))
        np.testing.assert_allclose(beam,self.field(dt=.25).beam_percent(start,stop,samples,n=n),atol=.10,rtol=0.)

    def test_invalid_geometry_time_and_material_rejected(self):
        for vol in (0., 8.1, float("nan")):
            with self.subTest(vol=vol), self.assertRaises(ValueError):
                self.field(volume=vol)
        for k in self.material:
            spec = deepcopy(self.profile)
            spec["material"][k] = -1
            with self.subTest(prop=k), self.assertRaises(ValueError):
                self.field(config=spec)
        f=self.field()
        with self.assertRaises(ValueError):
            f.smoke([.5,.5,.5],61)
        with self.assertRaises(ValueError):
            f.smoke([.5,np.nan,.5],1)

    def test_no_loss_conservation_and_source_off_mixing(self):
        spec = deepcopy(self.profile)
        spec["fixed"]["background_decay_per_s"] = 0.
        sch = ((0.,0.),(5.,.002),(10.,0.))  # triangular 10 kJ integrated HRR
        f = self.field(room=replace(self.room,source_schedule=sch), config=spec, volume=6.)
        k_final = .010/20*.1*8000/6  # extinction per metre, independent hand calculation
        np.testing.assert_allclose(f.mean_extinction[f.t>=10],k_final,rtol=1e-12)
        i10 = np.where(f.t==10)[0][0]
        self.assertLess(f.upper_extinction[-1], f.upper_extinction[i10])
        self.assertGreater(f.lower_extinction[-1], f.lower_extinction[i10])
        self.assertAlmostEqual(f.upper_depth_m,.35*6/(2*2))
        self.assertAlmostEqual(f.interface_height_m,2-f.upper_depth_m)

    def test_masked_export_same_mass_or_power_original_protected(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            original = d/"native"; original.mkdir()
            p = original/"timeline.npz"
            shape = (3,2,2,2)
            base = np.full(shape,.75,dtype=np.float16)
            meta = {"shape": [2,2,2], "voxel_m": 1., "origin": [0.,0.,0.], "ambient_c": 25.}
            times = np.array([0.,20.,60.])
            np.savez_compressed(p, smoke=base, temp=base+25, flame=base+.125,
                                times=times, meta_json=np.array(json.dumps(meta)))
            original_bytes = p.read_bytes()
            mask=np.ones(shape[1:],bool); mask[:,0,1]=False  # 6 valid m³
            mask_path = d/"air.npy"; np.save(mask_path,mask)
            room_path=d/"room.json"; profile_path=d/"profile.json"
            profile_path.write_text(json.dumps(self.profile))
            spec={"mechanical_ventilation":"off", "source_xyz_m":[.5,.2,.5],
                  "bounds_xyz_m":[0,0,0,2,2,2], "free_volume_m3":6., "door_area_m2":0.,
                  "mass_loss_schedule_kg_per_s":[[0.,.00005]]}
            room_path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,"air.mask"):
                export(p,room_path,profile_path,d/"unmasked")
            with self.assertRaisesRegex(ValueError,"second fuel"):
                export(p,room_path,profile_path,d/"double",mask_path,fuel_profile=profile_path)
            rec=export(p,room_path,profile_path,d/"mass",mask_path)
            self.assertEqual(rec["fuel_optics"]["input_kind"],"prescribed_mass_loss_kg_per_s")
            self.assertEqual(rec["modified_cells_per_frame"],6)
            spec.pop("mass_loss_schedule_kg_per_s"); spec["source_schedule"]=[[0.,.001]]
            room_path.write_text(json.dumps(spec))
            export(p,room_path,profile_path,d/"power",mask_path)
            with (d/"mass"/"timeline.npz").open("rb") as fh, np.load(fh) as out, np.load(d/"power"/"timeline.npz") as power:
                np.testing.assert_array_equal(out["smoke"],power["smoke"])
                np.testing.assert_array_equal(out["smoke"][:,~mask],base[:,~mask])
                np.testing.assert_array_equal(out["smoke"][0,mask],np.zeros(mask.sum()))
                self.assertGreater(out["smoke"][-1,mask].max(),0.)
                np.testing.assert_array_equal(out["flame"],base+.125)
                np.testing.assert_array_equal(out["temp"],base+25)
                np.testing.assert_array_equal(out["times"],times)
            self.assertEqual(p.read_bytes(),original_bytes)
            self.assertFalse((d/"unmasked").exists())


if __name__ == "__main__":
    unittest.main()
