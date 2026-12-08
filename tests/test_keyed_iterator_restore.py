"""Keyed, step-aware resume, including the August 2026 A* archive when available."""
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

from utils.evaluation_resume import episode_identity, restore_keyed_episode_iterator


def ep(scene, id_):
    return SimpleNamespace(scene_id=scene, episode_id=id_)


def row(i, scene, id_, steps=1):
    return dict(episode_number=i, scene_id=scene, episode_id=id_, metrics={"num_steps": steps})


def state(rows):
    return SimpleNamespace(episodes_completed=len(rows), last_scene_id=rows[-1]["scene_id"],
                           last_episode_id=str(rows[-1]["episode_id"]))


class SimpleIt:
    def __init__(self, episodes):
        self.it = iter(episodes)
        self.step_count = 0

    def __next__(self):
        return next(self.it)

    def step_taken(self):
        self.step_count += 1


class KeyedIteratorTests(unittest.TestCase):
    def replay(self, rows, episodes, checkpoint=None):
        it = SimpleIt(episodes)
        env = SimpleNamespace(current_episode=next(it), episode_iterator=it)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "metrics.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))
            last, seen, corrections = restore_keyed_episode_iterator(env, p, checkpoint or state(rows))
        return last, seen, corrections, env

    def test_equal_numeric_ids_in_different_scenes_valid(self):
        rows = [row(1, "A", "3", 7), row(2, "B", "3", 4)]
        last, seen, n, env = self.replay(rows + [row(3, "orphan", "1")],
                                          [ep("A", "3"), ep("B", "3"), ep("C", "7")], state(rows))
        self.assertEqual(episode_identity(last), ("B", "3"))
        self.assertEqual((n, len(seen), env.episode_iterator.step_count), (0, 2, 11))
        self.assertEqual(episode_identity(env.current_episode), ("C", "7"))

    def test_incomplete_corrupt_or_duplicated_prefix_rejected(self):
        rows = [row(1, "A", "3"), row(2, "B", "3")]
        for bad in [rows[:1], [rows[0], row(2, "A", "3")],
                    [rows[0], row(2, "B", "3", -1)], [rows[0], row(3, "B", "3")]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.replay(bad, [ep("A", "3"), ep("B", "3"), ep("C", "1")], state(rows))
        with self.assertRaisesRegex(ValueError, "mismatch at record 1"):
            self.replay(rows, [ep("wrong", "3"), ep("B", "3"), ep("C", "1")])
        with self.assertRaisesRegex(ValueError, "duplicates"):
            self.replay(rows, [ep("A", "3"), ep("B", "3"), ep("A", "3")])

    def test_peeking_does_not_consume_rng_or_queue(self):
        from utils.evaluation_resume import _peek_habitat
        class Trial:
            def __init__(self):
                self._iterator = iter([ep("a", "1"), ep("b", "1")])

            def __next__(self):
                random.random()
                return next(self._iterator)

        it = Trial()
        before = random.getstate()
        self.assertEqual(_peek_habitat(it), ("a", "1"))
        self.assertEqual(_peek_habitat(it), ("a", "1"))
        self.assertEqual(random.getstate(), before)
        self.assertEqual(episode_identity(next(it)), ("a", "1"))

    def test_real_eight_prefixes_when_archive_present(self):
        root = Path(__file__).resolve().parents[1]
        archive = root / ("outputs/benchmarks/multimodal_oracle_a4_t025_hard_"
                          "objectnav_person_4global_2local_200ep_s1_20260831/runs")
        if not archive.is_dir():
            self.skipTest("private benchmark archive unavailable")
        try:
            import habitat
            from habitat.config import read_write
        except ImportError:
            self.skipTest("use firenav environment for Habitat integration")
        from utils.fire_world.plan_selection import discover_runnable_fire_scenes
        from unittest.mock import patch
        from arguments import get_args, load_config
        recorded = {"objectnav": (161, 163, 123, 194), "person": (128, 121, 124, 167)}
        ready = set(discover_runnable_fire_scenes(intensity="medium", fire_type="multi_origin"))
        for dataset, counts in recorded.items():
            with patch("sys.argv", ["test"]):
                args = get_args()
            args.task_config = ("multi_objectnav_hm3d.yaml" if dataset == "objectnav"
                                else "person_objectnav_hm3d.yaml")
            cfg = load_config(args).habitat
            ds = cfg.dataset
            content = Path(ds.data_path.format(split=ds.split)).parent / "content"
            with read_write(cfg):
                ds.content_scenes = sorted(ready & {p.name[:-8] for p in content.glob("*.json.gz")})
            data = habitat.make_dataset(ds.type, config=ds)
            unshuffled = data.episodes.copy()
            opts = {k.lower(): v for k, v in cfg.environment.iterator_options.items()}
            for global_, number in zip(("co_ut", "fill", "nearest", "random"), counts):
                with self.subTest(dataset=dataset, planner=global_):
                    p = archive / (f"{dataset}__fire-oracle__G-{global_}__L-astar__s-1__n-200"
                                   "/navigation/metrics/episode_metrics.jsonl")
                    rows = [json.loads(line) for line in p.read_text().splitlines()[:number]]
                    self.assertEqual(len(rows), number)
                    data.episodes = unshuffled.copy()
                    it = data.get_episode_iterator(seed=cfg.seed, **opts)
                    env = SimpleNamespace(episode_iterator=it, current_episode=next(it))
                    last, seen, fixes = restore_keyed_episode_iterator(env, p, state(rows))
                    self.assertEqual(len(seen), number)
                    self.assertEqual(episode_identity(last), (rows[-1]["scene_id"], rows[-1]["episode_id"]))
                    self.assertNotIn(episode_identity(env.current_episode), seen)
                    if (dataset, global_) == ("objectnav", "random"):
                        self.assertGreater(fixes, 0)
