import csv
import json
import unittest
from dataclasses import replace

import numpy as np
from scripts import evaluate_compartment_heat as ev
from utils.fire_world.calibrated_smoke import RoomSmokeInputs
from utils.fire_world.compartment_heat import CompartmentHeat, MODEL, DEFAULTS


class HeatFieldV4Tests(unittest.TestCase):
    def setUp(self):
        self.input=RoomSmokeInputs((1.,2.,3.,11.,6.,13.),(4.,2.5,5.),
            ((0.,0.),(10.,.25),(60.,.25),(64.,0.)),1.,24.)
        self.profile=dict(model=MODEL,parameters=DEFAULTS.copy())

    def test_no_source_constant_and_outside(self):
        f=CompartmentHeat(replace(self.input,source_schedule=((0.,0.),)),self.profile,70.)
        pts=np.array([[1.,2.,3.],[4.,4.,5.],[6.,12.,8.]])
        np.testing.assert_equal(f.temperature(pts,42),[24.,24.,24.])
        self.assertEqual(f.budget_j["prescribed"],0)
        self.assertEqual(f.temperature(pts.reshape(3,1,3),20).shape,(3,1))

    def test_conservation_and_fluxes(self):
        f=CompartmentHeat(self.input,self.profile,70.)
        b=f.budget_j
        self.assertAlmostEqual(b["prescribed"],.25e6*(5.+50.+2.))
        self.assertLess(abs(b["residual"]),1.e-10*b["prescribed"])
        self.assertGreater(b["exhaust"],0)
        self.assertGreater(b["external_wall"],0)
        self.assertGreater(b["stored"],0)
        closed=CompartmentHeat(replace(self.input,door_area_m2=0.),self.profile,70.)
        self.assertEqual(closed.budget_j["exhaust"],0.)
        # Independent midpoint-volume integration of the 3D point observable,
        # including the radially nonuniform plume: avg. enthalpy matches
        # the two-zone gas state, not an unbudgeted plume added afterwards.
        coords=[np.linspace(l,h,60,endpoint=False)+(h-l)/120. for l,h in zip(f.lo,f.hi)]
        xx=np.stack(np.meshgrid(*coords,indexing="ij"),axis=-1)
        avg=f.temperature(xx,57).mean()-f.ambient
        expected=np.average(f.rises[57,:2],weights=f.capacities_j_k[:2])
        self.assertLess(abs(avg-expected),.03)

    def test_sampling_and_dt(self):
        m=CompartmentHeat(self.input,self.profile,70.); fine=CompartmentHeat(self.input,self.profile,70.,dt_s=.5)
        pts=np.array([[4.,4.,5.],[8.,4.,9.],[8.,5.5,9.],[0.,0.,0.]])
        series=m.temperature_series(pts,[0,55,70])
        np.testing.assert_allclose(m.temperature(pts,55),series[1]); self.assertTrue(np.all(series[0]==24))
        self.assertGreater(series[1,0],series[1,1]);self.assertGreater(series[1,2],series[1,1])
        self.assertEqual(series[1,3],24);self.assertLess(np.abs(fine.temperature(pts,55)-series[1]).max(),1.)
        with self.assertRaises(ValueError):m.temperature(pts,-1)
        with self.assertRaises(ValueError):m.temperature(pts,71)
        with self.assertRaises(ValueError):CompartmentHeat(self.input,self.profile,70.,door_height_m=4.2)

    @unittest.skipUnless((ev.OUT/"case_scores.csv").is_file(),"run the optional validation first")
    def test_locked_case_protocol(self):
        fit=json.loads((ev.OUT/"fit_lock.json").read_text());pred=json.loads((ev.OUT/"prediction_lock.json").read_text())
        self.assertEqual(fit["training_cases"],["03"]);self.assertEqual(set(fit["heldout"]),{"02","14","09","15"})
        self.assertEqual(fit["profile_sha256"],ev.sha(ev.PROFILE));self.assertEqual(fit["physics_sha256"],ev.sha(ev.SOURCE))
        self.assertEqual(set(pred["cases"]),set(ev.CASES))
        with (ev.OUT/"case_scores.csv").open() as s: scores=list(csv.DictReader(s))
        for r in scores:
            self.assertEqual(int(r["n_probes"]),sum(int(r[x]) for x in ("hit","miss","false_alarm","neither")))
            self.assertLessEqual(int(r["common_hits"]),int(r["hit"]))
        self.assertEqual([int(r["n_probes"]) for r in scores if r["case"]=="heldout"],[224]*3)

if __name__=="__main__": unittest.main()
