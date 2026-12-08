import unittest

import numpy as np

from utils.fire_world.material_front import (
    FrontConfig, MaterialFront, connected_transect_arrivals, transect_segment_metrics)


class TestMaterialFront(unittest.TestCase):
    def test_manufactured_plane_units_and_time_origin(self):
        # A temperature step delayed by 1 s per 0.2 m across the first axis.
        cfg = FrontConfig(contact_drive=0., memory_s=1., burn_duration_s=3.)
        m = np.ones((6,3), bool)
        f = MaterialFront(m, (.2,.4), config=cfg)
        t0 = 30.
        for i in range(9):
            gas = np.broadcast_to(np.where(np.arange(6) <= i,620.,20.)[:,None], m.shape)
            f.update(t0+i, gas)
        expected = t0 + np.arange(6) + np.log(2.)
        np.testing.assert_allclose(f.first_arrival_s[:,0], expected, atol=2.e-6)
        s = transect_segment_metrics(f.first_arrival_s,m,(.2,.4),start=(0,1),stop=(5,1))
        self.assertAlmostEqual(s["speed_m_s"], .2, places=6)
        self.assertEqual(s["status"], "measured")
        self.assertAlmostEqual(f.summary()["ever_area_m2"], 18*.08)
        self.assertAlmostEqual(f.summary()["active_area_m2"], 3*.08)
        self.assertEqual(f.fuel_remaining[0,0], 0)

    def test_contact_spread_but_no_jump_or_periodic_wrap(self):
        m = np.array([1,1,1,0,1,1], bool)
        c = FrontConfig(memory_s=1., burn_duration_s=6., max_substep_s=.1)
        f = MaterialFront(m,.1,config=c)
        cold = np.full(m.shape,20.)
        source = np.array([1,0,0,0,0,0],bool)
        f.update(0,cold,forced_mask=source)
        f.update(3,cold,forced_mask=source)
        self.assertEqual(f.ever_active.tolist(),[False, True, True, False, False, False])
        self.assertLess(f.first_arrival_s[1], f.first_arrival_s[2])
        self.assertTrue(f.forced_ever[0] and np.isnan(f.first_arrival_s[0]))
        # Independently exposed far material can still respond; no spontaneous ignition.
        hot = cold.copy(); hot[-1] = 620.
        f.update(4,hot); f.update(5,hot)
        self.assertTrue(f.ever_active[-1])
        self.assertIsNone(f.summary()["ever_area_m2"])  # line cannot identify area
        f.update(30,cold)
        self.assertFalse(f.active.any())

    def test_adjacent_disjoint_regions_and_invalid_frames(self):
        f = MaterialFront([1,1],.1, region_ids=[1,2], config=FrontConfig(memory_s=1.))
        f.update(0,[20,20],forced_mask=[1,0])
        f.update(4,[20,20])
        self.assertFalse(f.ever_active.any())
        before = (f.time_s, f.first_arrival_s.copy(),f.exposure.copy())
        for t,gas in ((4,[20,20]),(3,[20,20]),(5,[20,np.nan]),(5,[20])):
            with self.assertRaises(ValueError): f.update(t,gas)
        self.assertEqual(f.time_s,before[0])
        np.testing.assert_equal(f.first_arrival_s,before[1])
        np.testing.assert_equal(f.exposure,before[2])

    def test_extent_gaps_and_censoring(self):
        a = [1.,4.,3.,np.nan,7.]
        c = connected_transect_arrivals(a,[1]*5)
        np.testing.assert_equal(c,[1.,4.,4.,np.nan,np.nan])
        np.testing.assert_equal(connected_transect_arrivals([1.,2.,3.],[1,0,1]),[1.,np.nan,np.nan])
        opts = dict(start=(0,),stop=(2,))
        self.assertEqual(transect_segment_metrics(a,[1]*5,.1,**opts)["status"],"nonmonotone_arrivals")
        self.assertEqual(transect_segment_metrics(c,[1]*5,.1,observed_until_s=3.,**opts)["status"],"not_all_arrived")
        self.assertEqual(transect_segment_metrics(c,[1,0,1,1,1],.1,**opts)["status"],"material_gap")
        self.assertEqual(transect_segment_metrics(c,[1]*5,.1,forced_ever=[1,0,0,0,0],**opts)["status"],"externally_forced")
        f=MaterialFront(np.ones((2,2,2)),.2)
        self.assertIsNone(f.summary()["ever_area_m2"])  # no implicit 3D -> 2D conversion


if __name__ == "__main__":
    unittest.main()
