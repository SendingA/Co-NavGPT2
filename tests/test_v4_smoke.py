"""Engineering checks independent of the nine NRC optical target curves."""
from dataclasses import replace
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.linalg import expm

from utils.fire_world.calibrated_smoke import RoomSmokeInputs
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke
from utils.fire_world.plume_exchange import effective_profile
from utils.fire_world.v4_smoke import FixedRoomV4Smoke, _operators, upper_fractions


class TestV4DoorSmoke(unittest.TestCase):
    def setUp(self):
        cfg=Path(__file__).resolve().parents[1]/'configs/fire_world'
        self.raw=json.loads((cfg/'cargo_layer_faa_v2.json').read_text())
        self.rule=json.loads((cfg/'plume_turnover_v1.json').read_text())
        self.room=RoomSmokeInputs((0.,0.,0.,4.,3.,4.),(2.,.1,2.),((0.,.03),(30.,.03),(31.,0.)),2.)

    def field(self,room=None,span=(0.,2.),dt=.5):
        room=self.room if room is None else room
        return FixedRoomV4Smoke(room,effective_profile(room,self.raw,self.rule),60,dt,
                                free_volume_m3=48.,opening_vertical_span_m=span)

    def test_face_split(self):
        for z,pair in [(-1.,(1,1)),(0,(1,1)),(1,(1,0)),(2,(0,0)),(3,(0,0))]:
            np.testing.assert_allclose(upper_fractions(z,0.,2.),pair)
        np.testing.assert_allclose(upper_fractions(1.5,0.,2.),[1-0.5**1.5,0.])

    def test_solve_independent_matrix_exponential(self):
        matrices=np.array([[[-.08,.04],[.02,-.06]],[[-.02,.02],[.03,-.03]]]); steps=np.array([.5,5.])
        a,b,c=_operators(matrices,steps)
        for j,(m,dt) in enumerate(zip(matrices,steps)):
            aug=np.zeros((6,6));aug[:2,:2]=m;aug[:2,2:4]=np.eye(2);aug[2:4,4:]=np.eye(2)
            ex=expm(aug*dt)
            for actual,truth in [(a[j],ex[:2,:2]),(b[j],ex[:2,2:4]),(c[j],ex[:2,4:])]:
                np.testing.assert_allclose(actual,truth,atol=2.e-13,rtol=1.e-13)

    def test_mass_conserved_and_positive(self):
        for h in [(0.,2.),(2.7,2.95),(2.97,3.)]:
            v=self.field(span=h);d=v.vent_diagnostics
            self.assertEqual(d['mode'],'single_fixed_vertical_door')
            np.testing.assert_allclose(d['introduced_m2'],d['exported_m2']+d['background_loss_m2']+d['ending_burden_m2'],rtol=1.e-12)
            self.assertTrue(np.all(v.upper_extinction>=0) and np.all(v.lower_extinction>=0))
            self.assertLess(d['balance_error_m2'],1.e-10)
        self.assertGreater(self.field(span=(0.,2.)).mean_extinction[-1],self.field(span=(2.97,3.)).mean_extinction[-1])

    def test_unchanged_fallback_and_zero_source(self):
        for r in [self.room,replace(self.room,door_area_m2=0.)]:
            v=self.field(r,None);ref=CargoLayerSmoke(r,effective_profile(r,self.raw,self.rule),60,free_volume_m3=48.)
            for attr in ('upper_extinction','lower_extinction','mean_extinction'):
                np.testing.assert_array_equal(getattr(v,attr),getattr(ref,attr))
        r=replace(self.room,source_schedule=((0.,0.),)); v=self.field(r)
        self.assertTrue(np.all(v.mean_extinction==0))

    def test_bad_geometry(self):
        for span in ((3.,3.1),(-2.,1.),(1.,1.),(np.nan,1.),(2.,)):
            with self.subTest(span=span),self.assertRaises(ValueError): self.field(span=span)
        with self.assertRaises(ValueError):self.field(replace(self.room,door_area_m2=0.))
        with self.assertRaises(ValueError):FixedRoomV4Smoke(self.room,self.raw,60,free_volume_m3=48.)


if __name__=='__main__':unittest.main()
