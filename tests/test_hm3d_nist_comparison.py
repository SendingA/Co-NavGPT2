import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import compare_hm3d_fireworld_nist as cmp


class TransferMetricsTests(unittest.TestCase):
    def setUp(self):
        self.solid=np.zeros((4,2,2),bool)
        self.solid[0,1,0]=True
        self.case={"scene_id":"synthetic","grid":{"voxel_m":.25},
                   "probes":[{"id":n,"index_xyz":[i,0,0]} for i,n in enumerate(("plume","middle","distal"))],
                   "beam":{"start_index_xyz":[0,0,0],"end_index_xyz":[3,0,0]}}
        self.clock=np.array([0.,1.,2.])
        self.vol={}
        self.z=np.zeros((len(self.clock),*self.solid.shape))
        for b,dt,k in zip(cmp.MODELS,(0.,12.,-3.),(0.,.4,.2)):
            self.vol[b]={"temperature_c":self.z+20+dt,"extinction_per_m":self.z+k}

    def test_same_observers_error_directions_and_abs_vs_signed(self):
        self.vol["fireworld_nist"]["temperature_c"][:,self.solid]=900.
        summary,pr,rows=cmp.score_aligned(self.case,self.solid,self.clock,self.vol)
        fds,old,new=summary
        self.assertAlmostEqual(fds["gas_temperature_mae_c"],0.)
        self.assertAlmostEqual(new["gas_temperature_bias_c"],-3.)
        self.assertAlmostEqual(new["gas_temperature_mae_c"],3.)
        self.assertAlmostEqual(new["plume_temperature_peak_abs_difference_c"],3.)
        self.assertAlmostEqual(new["probe_temperatures_mae_c"]-old["probe_temperatures_mae_c"],-9.)
        self.assertAlmostEqual(new["beam_transmission_mae_pp"],100*(1-np.exp(-.75*.2)))
        self.assertAlmostEqual(new["beam_transmission_min_abs_difference_pp"],new["beam_transmission_mae_pp"])
        self.assertEqual(len(pr),18)
        self.assertEqual(len(rows),3)
        archive={"gas_cells":15,"frames":3,"beam_length_m":.75,"gas_mae_temperature_c":12.,
                 "gas_bias_fw_minus_fds_temperature_c":12.,"gas_mae_extinction_per_m":.4,
                 "gas_bias_fw_minus_fds_extinction_per_m":.4,"beam_transmission_mae_pp":100*(1-np.exp(-.3)),
                 "fds_peak_plume_c":20.,"fds_min_beam_transmission_pct":100.,
                 "fireworld_peak_plume_c":32.,"fireworld_min_beam_transmission_pct":100*np.exp(-.3)}
        self.assertEqual(cmp.check_archive(archive,summary),12)
        archive["fireworld_peak_plume_c"]=20.
        with self.assertRaisesRegex(ValueError,"not reproduced"):
            cmp.check_archive(archive,summary)

    def test_occluded_detector_is_not_silently_sampled(self):
        self.solid[0,0,0]=True
        with self.assertRaisesRegex(ValueError,"probe not"):
            cmp.score_aligned(self.case,self.solid,self.clock,self.vol)
