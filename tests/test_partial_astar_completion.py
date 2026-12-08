import tempfile
import unittest
from pathlib import Path
import json
import csv

from scripts.audit_partial_astar_completion import committed, count_segment, severe_agents, validate
from scripts.audit_partial_astar_completion import ORIGINAL_MATRIX, PREFIX, METRICS, STUDY, updated_matrix


def row(i, sid, eid, critical, steps=4):
    return dict(episode_number=i, scene_id=f"{sid}.basis.glb", episode_id=eid, fire_plan_id=sid+"plan",
                risk_source="oracle", diagnostic={"early_stop": bool(critical)},
                metrics={"risk/critical_steps": int(critical), "num_steps": steps})


class TestAudit(unittest.TestCase):
    def test_attempt_rollback_excludes_uncommitted_trailing_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"attempts").mkdir()
            (p/"attempts/attempt_01_stdout.log").write_text(
                "[risk] early stop: step=3 agents=['1']\n[risk] early stop: step=30 agents=['0','1']\n")
            (p/"stdout.log").write_text("[risk] early stop: step=3 agents=['0','1']\n")
            (p/"status_history.jsonl").write_text(json.dumps(dict(attempt=1, status="interrupted", resume=None))+"\n")
            records = [row(1,"aa","1",True), row(2,"aa","2",False), row(3,"bb","1",True)]
            status = dict(attempt=2, status="completed", resume=dict(start_episode=3))
            self.assertEqual(severe_agents(p, status, records, 2), 3)

    def test_reject_wrong_event_and_duplicate_agent(self):
        r = row(1,"aa","1",True)
        for events in [[(4, ["0"])], [(3, ["1","1"])], [(3, ["0"]),(3,["1"])]]:
            with self.subTest(events=events), self.assertRaises(ValueError):
                count_segment(events, [r], 2, False)

    def test_pending_row_can_be_half_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"episode_metrics.jsonl"
            f.write_text('{"episode_number":1}\n{"episode')
            self.assertEqual(committed(f, 1), [{"episode_number":1}])
            with self.assertRaises(ValueError):
                committed(f, 1, final=True)

    def test_pair_and_sums_and_plan_must_match(self):
        first = row(1,"aa","42",False)
        second = row(2,"bb","42",True)
        cp = dict(episodes_completed=2, episodes_planned=200, precision="exact", metric_contract="fireworld-risk-v4",
                  last_scene_id="bb.basis.glb", last_episode_id="42", metric_sums={"risk/critical_steps":1,"num_steps":8},
                  metrics={"risk/critical_steps":.5,"num_steps":4})
        plans = dict(aa="aaplan",bb="bbplan")
        validate(cp, [first,second], plans)
        with self.assertRaises(ValueError):
            validate(cp, [first,{**first,"episode_number":2}], plans)
        with self.assertRaises(ValueError):
            validate(cp, [first,second], {**plans,"bb":"different"})
        with self.assertRaises(ValueError):
            validate({**cp,"metric_sums":dict(cp["metric_sums"],num_steps=7)}, [first,second], plans)

    @unittest.skipUnless(ORIGINAL_MATRIX.is_file(), "requires archived matrix")
    def test_matrix_in_memory_preserves_22_unrelated_rows_and_blocks_partial_export(self):
        with ORIGINAL_MATRIX.open(encoding="utf-8-sig", newline="") as f:
            archived = list(csv.DictReader(f))
        final = [dict(dataset=d, global_planner=p, local_planner="astar", run_id=f"{d}__fire-oracle__G-{p}__L-astar__s-1__n-200",
                      original=n, final=True, episodes=200, status="completed", attempt=2,
                      checkpoint_updated_at="fixture", critical_agent_steps=3, total_joint_steps=40000,
                      ahe_episode_macro_pct=.5, **{m: float(i) for i,m in enumerate(METRICS)})
                 for d,ps in PREFIX.items() for p,n in ps.items()]
        new = updated_matrix(final, STUDY)
        changed = [(o,r) for o,r in zip(archived,new) if o != r]
        self.assertEqual(len(changed), 8)
        for old,r in changed:
            self.assertEqual(r["local_planner"],"astar")
            self.assertNotEqual(r["global_planner"],"gpt")
            self.assertEqual(r["run_id"],old["run_id"])
            self.assertEqual((r["episodes_completed"],r["completion"],r["return_code"]),(200,"complete",0))
            self.assertEqual(r["sher_10k"],5.0)
        with self.assertRaises(ValueError):
            updated_matrix([{**final[0],"final":False},*final[1:]], STUDY)


if __name__ == "__main__":
    unittest.main()
