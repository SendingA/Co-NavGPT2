"""Synthetic coverage of the opt-in plume-turnover rule; no measured curves."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import unittest

import numpy as np

from utils.fire_world.calibrated_smoke import RoomSmokeInputs
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke
from utils.fire_world.plume_exchange import effective_profile


class PlumeExchangeTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.profile = json.loads((root/"configs/fire_world/cargo_layer_faa_v2.json").read_text())
        self.rule = dict(model="plume_turnover_v1", reference_peak_mw=.0042925365,
                         reference_height_m=1.35, min_time_ratio=.25, max_time_ratio=4)
        self.inp = RoomSmokeInputs(bounds_xyz_m=(-1.59,0.,0.,1.59,1.37,6.73),
                                   source_xyz_m=(.08,.02,3.73),
                                   source_schedule=((0.,0.),(10.,.0042925365),(20.,0.)),door_area_m2=.112)

    def eff(self, inputs=None, rule=None):
        return effective_profile(self.inp if inputs is None else inputs, self.profile,
                                 self.rule if rule is None else rule)

    def test_anchor_gives_identical_field_and_does_not_mutate(self):
        base = copy.deepcopy(self.profile)
        changed = self.eff()
        self.assertEqual(changed["plume_exchange"]["status"], "at_reference")
        self.assertEqual(changed["plume_exchange"]["time_ratio"], 1.)
        a,b = (CargoLayerSmoke(self.inp,p,25,free_volume_m3=24.75) for p in (self.profile,changed))
        coords=([-.8,1.3,3.2],[.8,1.3,3.2],np.arange(26.))
        np.testing.assert_array_equal(a.beam_percent(*coords),b.beam_percent(*coords))
        changed["material"]["name"] = "changed independent copy"
        self.assertEqual(self.profile,base)
        with self.assertRaises(ValueError):
            effective_profile(self.inp,changed,self.rule)

    def test_only_exchange_time_varies_and_mean_burden_is_preserved(self):
        peak = self.rule["reference_peak_mw"]*8
        inp = replace(self.inp,source_schedule=((0.,0.),(10.,peak),(20.,0.)))
        changed = self.eff(inp)
        prior = self.profile["parameters"]["exchange_time_s"]
        self.assertAlmostEqual(changed["plume_exchange"]["time_ratio"],.5,places=12)
        expected=copy.deepcopy(self.profile)
        expected["parameters"]["exchange_time_s"]=changed["plume_exchange"]["exchange_time_s"]
        self.assertEqual(expected,{k:v for k,v in changed.items() if k!="plume_exchange"})
        self.assertAlmostEqual(changed["parameters"]["exchange_time_s"],prior/2)
        a,b=(CargoLayerSmoke(inp,p,25,free_volume_m3=24.75) for p in (self.profile,changed))
        np.testing.assert_array_equal(a.mean_extinction,b.mean_extinction)
        self.assertTrue(np.all(b.upper_extinction<=a.upper_extinction+1e-14))
        self.assertTrue(np.any(b.lower_extinction>a.lower_extinction+1e-8))
        self.assertEqual(b.upper_depth_m,a.upper_depth_m)

    def test_height_peak_power_scaling_zero_and_clamps(self):
        h = 2*self.rule["reference_height_m"]
        inp = replace(self.inp,bounds_xyz_m=(-1.59,0.,0.,1.59,.02+h,6.73))
        self.assertAlmostEqual(self.eff(inp)["plume_exchange"]["time_ratio"], 2**(4/3))
        for q,ratio,status in ((0.,1.,"zero_peak"),(1.e-250,4.,"upper_bound"),(1.e250,.25,"lower_bound")):
            result=self.eff(replace(self.inp,source_schedule=((0.,q),)))["plume_exchange"]
            self.assertEqual((result["time_ratio"],result["status"]),(ratio,status))
        ceiling=replace(self.inp,source_xyz_m=(0.,1.37,3.73))
        self.assertEqual(self.eff(ceiling)["plume_exchange"]["status"],"zero_clearance")

    def test_bad_inputs(self):
        for sch in ([],[(0.,-1.)],[(0.,float("nan"))],[(0.,0.),(0.,2.)],[(True,0.)]):
            with self.subTest(sch=sch), self.assertRaises(ValueError):
                self.eff(replace(self.inp,source_schedule=sch))
        for p in ((0.,1.38,3.73),(0.,0.),(0.,float("inf"),0.)):
            with self.subTest(p=p), self.assertRaises(ValueError):
                self.eff(replace(self.inp,source_xyz_m=p))
        for item in (dict(reference_peak_mw=0.), dict(reference_height_m=float("inf")),
                     dict(max_time_ratio=.5), dict(min_time_ratio=2.),dict(model="wrong")):
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.eff(rule={**self.rule,**item})


if __name__=="__main__":
    unittest.main()
