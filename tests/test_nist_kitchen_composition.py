from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from scripts.render_nist_kitchen_fireworld import clock_seconds, interpolation, upper_limit, temp_chart


class KitchenCompositionTests(TestCase):
    def test_preserves_repeated_embedded_clocks_and_irregular_steps(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"clocks.csv"
            path.write_text("frame_index,experiment_s\n0,-1.2\n1,0.6\n2,0.6\n3,12.0\n")
            np.testing.assert_array_equal(clock_seconds(path,4),[-1.2,.6,.6,12.])
            with self.assertRaises(ValueError):
                clock_seconds(path,5)

    def test_no_extrapolation_and_exact_boundary_time(self):
        ts=np.array([0., 3., 5.])
        self.assertIsNone(interpolation(-.1,ts))
        self.assertIsNone(interpolation(5.1,ts))
        self.assertEqual(interpolation(0.,ts),(0,0.))
        self.assertEqual(interpolation(5.,ts),(1,1.))
        self.assertEqual(interpolation(1.5,ts),(0,.5))

    def test_global_limits_not_clipping_high_bins(self):
        for x in (.00546,19.6,84.,437.2,1500.):
            self.assertGreaterEqual(upper_limit(x),x)

    def test_tc_chart_masks_measurements_outside_model(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"tc.csv"
            p.write_text("time_s,measured_c\n-1,20\n0,20\n1,100\n2,140\n3,130\n")
            _,(lo,hi,*_)=temp_chart(p,np.array([0.,1.,2.]),np.array([19.,99.,150.]))
            self.assertEqual((lo,hi),(0.,2.))
