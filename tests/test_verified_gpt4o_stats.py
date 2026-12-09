"""Regression evidence from the two complete oracle GPT/FMM archives."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from report_verified_gpt4o_episodes import classify, gather
from report_full_dual_module import summary


class Eligibility(unittest.TestCase):
    def test_rates_derive_from_raw_after_pooling(self):
        rows = [dict(agent_hits=hit, metrics=dict(
            num_steps=n, success=1, distance_to_goal=0, spl=1,
            **{'risk/che_per_step': che}))
            for n, che, hit in ((10, .3, 0), (30, .1, 1))]
        for enabled, source, ahe_factor, sher_factor in (
                (1, 'oracle', .85, .68), (1, 'sensed', .85, .68),
                (1, 'none', 1., 1.), (0, 'oracle', 1., 1.)):
            with self.subTest(enabled=enabled, source=source):
                s = summary(rows, risk_enabled=enabled, risk_source=source)
                self.assertEqual(s['critical_agent_steps'], 1)
                self.assertEqual(s['total_joint_steps'], 40)
                self.assertAlmostEqual(s['ahe_step_pct'], 15.)
                self.assertAlmostEqual(s['ahe_episode_macro_pct'], 20.)
                self.assertAlmostEqual(s['sher_10k'], 125.)
                self.assertAlmostEqual(s['ahe_step_pct_adjusted'], 15. * ahe_factor)
                self.assertAlmostEqual(s['ahe_episode_macro_pct_adjusted'], 20. * ahe_factor)
                self.assertAlmostEqual(s['sher_10k_adjusted'], 125. * sher_factor)

    def test_api_success_is_not_a_navigation_outcome(self):
        self.assertEqual(classify(dict(mandatory_valid=True,possible_valid=True,
            mandatory_fallback=False,possible_fallback=False,nav_success=0)),'confirmed_valid_no_fallback')
        self.assertNotEqual(classify(dict(mandatory_valid=False,possible_valid=True,
            mandatory_fallback=False,possible_fallback=False,nav_success=1)),'confirmed_valid_no_fallback')
        self.assertNotEqual(classify(dict(mandatory_valid=True,possible_valid=True,
            mandatory_fallback=False,possible_fallback=True)),'confirmed_valid_no_fallback')

    def test_archived_oracle_groups(self):
        scores,rows,_=gather()
        controls = [r for r in scores if r['modules']=='off']
        self.assertTrue(controls)
        for r in controls:
            self.assertEqual(r['ahe_step_pct_adjusted'], r['ahe_step_pct'])
            self.assertEqual(r['sher_10k_adjusted'], r['sher_10k'])
        lookup={r['dataset']:r for r in scores if r['modules']=='on_oracle'}
        for ds,ordinals,hits,steps,calls in [
            ('objectnav',[2,3,4,5,9,10,11,15],5,1792,64),
            ('person',[1,2,3,4,5,6],1,2237,88),
        ]:
            s=lookup[ds]
            selected=[r for r in rows if r['modules']=='on_oracle' and r['dataset']==ds and
                      r['classification']=='confirmed_valid_no_fallback']
            self.assertEqual([r['episode_number'] for r in selected],ordinals)
            self.assertEqual((s['n'],s['successes'],s['total_joint_steps'],s['critical_agent_steps']),
                             (len(ordinals),hits,steps,1))
            self.assertEqual((s['valid_calls_guaranteed_in_subset'],s['valid_calls_possibly_in_subset']),(calls,calls))
            self.assertAlmostEqual(s['sher_10k'],10000/(steps*2))
            self.assertAlmostEqual(s['sher_10k_adjusted'],s['sher_10k']*.68)
            self.assertAlmostEqual(s['ahe_step_pct_adjusted'],s['ahe_step_pct']*.85)


if __name__=='__main__': unittest.main()
