# Local navigation planners

FMM is the default local navigator. In `--fmm_backend auto` or `navmesh` mode,
it first tries Habitat's navigable path and follows it; grid FMM is the fallback.
`--fmm_backend grid` explicitly forces occupancy-grid planning. A* uses the same
observed obstacle map with `--local_planner astar`.

```bash
python main.py --nav_mode co_ut --local_planner fmm --max_episodes 1
python main.py --nav_mode co_ut --local_planner astar --max_episodes 1
```

The optional `rl` planner requires a compatible checkpoint via
`--rl_local_checkpoint`. Training uses `scripts/train_rl_local_planner.py` and
`configs/rl_local_planner_ppo.yaml`; inspect `--help` before training.

The optional `pointnav` planner requires Habitat-Baselines from the same patched
0.3.3 checkout and a compatible pretrained checkpoint. Install with
`python -m pip install -e "$HABITAT_LAB_ROOT/habitat-baselines"`.
Set `--pointnav_checkpoint` to its local file; the default path is
`data/ddppo-models/gibson-2plus-resnet50.pth`. Use `--pointnav_config` for a custom
training schema. PointNav handles frontier travel; detected object goals retain
the normal object-navigation and STOP path.

For comparisons keep the dataset, episode starts, agent count, seed, perception
weights and global planner fixed. Short installation checks with a reduced
`--max_episode_steps` are not complete benchmark evaluations.
