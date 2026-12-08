"""No measurements, network or previously generated artifacts needed."""
from copy import deepcopy
from unittest import TestCase

import numpy as np

from scripts.bake_nist_kitchen_hrr_replay import (
    AMBIENT, D, H, STOP, TCS, W, create_models, read_forcing, sample,
)
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke


class KitchenHRRReplayTests(TestCase):
    def test_negative_calorimeter_baseline_is_not_negative_power(self):
        t = np.arange(0, 31)
        heat, smoke, *_ = create_models(t, -np.ones_like(t), 30)
        field = sample(heat, smoke, [0, 9, 30], nx=4, ny=6)
        np.testing.assert_array_equal(field["relative_smoke"], 0)
        np.testing.assert_allclose(field["temperature_c"], AMBIENT)
        np.testing.assert_allclose(field["upper_tc_mean_c"], AMBIENT)

    def test_constant_emission_factors_cancel_but_temporal_trend_remains(self):
        t = np.arange(0, 101)
        heat, smoke, _, profile = create_models(t, 1000 * (t >= 25), 100)
        profile = deepcopy(profile)
        profile["material"].update(soot_yield_kg_per_kg=.04,
                                   mass_extinction_m2_per_kg=100)
        alt = CargoLayerSmoke(smoke.inputs, profile, 100, dt_s=.5, free_volume_m3=W*H*D)
        frames = [0, 20, 40, 60, 80, 100]
        a = sample(heat, smoke, frames, 4, 6)["relative_smoke"]
        b = sample(heat, alt, frames, 4, 6)["relative_smoke"]
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[:2], 0)
        self.assertGreater(np.max(a[2]), 0)
        self.assertLess(np.max(a[2]), np.max(a[-1]))
        self.assertEqual(a.max(), 1)

    def test_nominal_probe_observer_in_bounds_and_cutoff_before_damage(self):
        self.assertEqual(TCS.shape, (4, 3))
        np.testing.assert_allclose(TCS.mean(axis=0)[[0,2]], [W/2, D/2])
        np.testing.assert_allclose(np.diff(np.unique(TCS[:,0])), [46*.0254])
        np.testing.assert_allclose(np.diff(np.unique(TCS[:,1])), [24*.0254])
        self.assertAlmostEqual(H-TCS[:,1].max(), .0254)
        self.assertLess(STOP, 63.32*60)
        self.assertGreaterEqual(STOP+1, 63.32*60)

    def test_wrong_case_or_wrong_clock_rejected(self):
        with self.assertRaisesRegex(ValueError, "pinned NIST"):
            read_forcing(b"Time,HRR\n0,0")
        with self.assertRaisesRegex(ValueError, "span exactly"):
            create_models([0, 2, 2, 4], [0, 0, 0, 0], 4)
        with self.assertRaisesRegex(ValueError, "span exactly"):
            create_models([1, 2, 3, 4], [0, 0, 0, 0], 4)
