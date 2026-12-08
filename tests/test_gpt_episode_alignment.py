"""Check conservative episode attribution against exhaustive tiny alignments."""
from itertools import product
from pathlib import Path
import unittest

from scripts.gpt_episode_alignment import _inference, _ordered, _pos, align_run


class EpisodeAttributionTest(unittest.TestCase):
    def test_all_feasible_orderings(self):
        tags = [('valid',), ('fallback',), ('detect',0,1,'chair')]
        q=[_pos(e,s,3) for e in (1,2,3) for s in (1,2)]
        slots={tags[0]:q,tags[1]:q,tags[2]:[_pos(e,1,1) for e in (1,2,3)]}
        for order in product(tags,repeat=3):
            events=list(enumerate(order,1))
            ways=[w for w in product(*(slots[t] for t in order))
                  if all(w[i-1]<w[i] or (w[i-1]==w[i] and order[i][0]=='detect') for i in (1,2))]
            rows, decisions=_inference(slots,events,2)  # third is an uncommitted tail
            self.assertTrue(ways)
            for kind in ('valid','fallback'):
                for row in rows:
                    f=[any(x//4096==row['episode_number'] and t[0]==kind for x,t in zip(w,order)) for w in ways]
                    self.assertEqual(any(f),row['possible_'+kind])
                    self.assertEqual(all(f),row['mandatory_'+kind])
                for decision in decisions[kind]:
                    i=decision['stdout_line']-1
                    self.assertEqual(decision['possible_episode_numbers'],sorted({w[i]//4096 for w in ways}))

    def test_slot_capacity_and_pinned_middle_event(self):
        # For a 3-in-4 placement, the middle call is forced to land in
        # episode 2; the other two can land either there or elsewhere.
        q=[_pos(1,1,3),_pos(2,1,3),_pos(2,2,3),_pos(3,1,3)]
        rows,_=_inference({('valid',):q},list(enumerate([('valid',)]*3,1)),3)
        self.assertTrue(rows[1]['mandatory_valid'])
        self.assertEqual(rows[1]['valid_calls_min_identified'],1)
        # Reject impossible double use of a planner slot.
        self.assertIsNone(_ordered({('valid',):q[:1]},[(1,('valid',)),(2,('valid',))]))

    def test_archived_main_and_controls(self):
        root=Path(__file__).resolve().parents[1]/'outputs/benchmarks'
        runs=sorted(root.glob('*/runs/*__G-gpt__*'))
        if not runs:self.skipTest('archived runs not installed')
        expected={'objectnav':{'fmm':60,'astar':56,'pointnav':30},'person':{'fmm':59,'astar':38,'pointnav':24}}
        for run in runs:
            with self.subTest(run=run.name):
                result=align_run(run)
                rows=result['rows'];e=result['evidence']
                clean={r['episode_number'] for r in rows if r['mandatory_valid'] and not r['possible_fallback']}
                dataset,condition,_,local,_,_=run.name.split('__')
                if condition=='fire-oracle':
                    self.assertEqual(clean, {2,3,4,5,9,10,11,15} if dataset=='objectnav' else set(range(1,7)))
                    self.assertEqual(e['accepted'],64 if dataset=='objectnav' else 105)
                else:
                    self.assertEqual(e['fallback'],0)
                    self.assertEqual(len(clean),expected[dataset][local[2:]])


if __name__=='__main__':
    unittest.main()
