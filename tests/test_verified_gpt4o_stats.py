"""Regression evidence from the two complete oracle GPT/FMM archives."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from report_verified_gpt4o_episodes import classify, gather


class Eligibility(unittest.TestCase):
    def test_api_success_is_not_a_navigation_outcome(self):
        self.assertEqual(classify(dict(mandatory_valid=True,possible_valid=True,
            mandatory_fallback=False,possible_fallback=False,nav_success=0)),'confirmed_valid_no_fallback')
        self.assertNotEqual(classify(dict(mandatory_valid=False,possible_valid=True,
            mandatory_fallback=False,possible_fallback=False,nav_success=1)),'confirmed_valid_no_fallback')
        self.assertNotEqual(classify(dict(mandatory_valid=True,possible_valid=True,
            mandatory_fallback=False,possible_fallback=True)),'confirmed_valid_no_fallback')

    def test_archived_oracle_groups(self):
        scores,rows,_=gather()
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


if __name__=='__main__': unittest.main()
