"""Reduced-order smoke equations, sampling conventions and opt-in field scope."""
import unittest

import numpy as np

from utils.fire_world.calibrated_smoke import CompartmentSmoke, RoomSmokeInputs
from utils.fire_world.voxel_world import VoxelWorld


PROFILE = {"model":"fixed_compartment_smoke_v1",
           "parameters":{"optical_emission_m2_per_s_per_mw":.5,"passive_door_exchange_m_per_s":.5,
                         "transport_m_per_s":1.},
           "fixed":{"renderer_extinction_per_m":4.,"background_decay_per_s":.01,
                    "vertical_floor_weight":.2,"vertical_power":3.}}
BOUNDS = (0.,0.,0.,4.,3.,4.)
SRC = (1.,1.,1.)


class CalibratedSmokeTests(unittest.TestCase):
    def model(self, sch=((0.,1.),), area=0., duration=200.):
        return CompartmentSmoke(RoomSmokeInputs(BOUNDS,SRC,sch,area), PROFILE, duration, .5)

    def test_causal_finite_and_room_only(self):
        a = self.model(sch=((10,0), (11,1), (30,0)))
        self.assertEqual(a.smoke(SRC, 10), 0.)
        self.assertEqual(a.smoke((3.,1.,1.), 12), 0.)
        self.assertGreater(a.smoke((3.,1.,1.), 14), 0.)
        self.assertEqual(a.smoke((4.1,2.,2.), 50), 0.)
        self.assertGreater(a.smoke(SRC, 50), a.smoke(SRC, 180))
        self.assertRaises(ValueError, a.smoke, SRC, 201)

    def test_uniform_time_analytic_burden_and_passive_exchange(self):
        a,b=self.model(),self.model(area=2.)
        # At the source, travel time is zero. The constant-power burden has
        # an analytic solution; compare unit conversions and finite-room volume.
        t=50.
        burden=.5/48./.01*(1.-np.exp(-.01*t))
        vertical=(.2+.8*(1./3.)**3)/.4
        self.assertAlmostEqual(a.smoke(SRC,t), burden*vertical/4., places=10)
        self.assertLess(b.smoke(SRC,t), a.smoke(SRC,t))

    def test_beam_reuses_native_endpoint_weight(self):
        a=self.model()
        start,end=np.asarray((.75,2.75,.75)),np.asarray((2.25,2.75,.75))
        pts=np.linspace(start,end,10)
        v=float(100*np.exp(-4*a.smoke(pts,40.).sum()/9.))
        self.assertAlmostEqual(a.beam_percent(start,end,[40.])[0],v,places=10)
        self.assertRaises(ValueError, a.beam_percent, SRC,SRC,[40.])
        self.assertRaises(ValueError, a.beam_percent, start,end,[-1.])

    def test_dense_cell_centres_match_readout_zero_solids_other_fields_unchanged(self):
        a=self.model()
        w=VoxelWorld.from_aabb(BOUNDS,1.)
        w.walls=np.zeros(w.shape, dtype=bool)
        w.walls[0,0,0]=True
        w.flame.fill(.12); w.temp.fill(77.)
        a.fill_world(w,40.)
        self.assertEqual(w.smoke[0,0,0],0.)
        self.assertAlmostEqual(float(w.smoke[1,2,3]), a.smoke([1.5,2.5,3.5],40.), places=6)
        self.assertTrue(np.all(w.flame==np.float32(.12)) and np.all(w.temp==77.))


if __name__=="__main__":
    unittest.main()
