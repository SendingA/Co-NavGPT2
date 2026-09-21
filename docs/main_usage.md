# Normal indoor navigation

Run all commands from the repository root in the configured Habitat environment.

```bash
python main.py --num_agents 2 --max_episodes 1 --nav_mode co_ut \
    --local_planner fmm --dump_location outputs/semantic_navigation
```

Use `--num_agents 1` for a single robot, `--print_images 1` for saved RGB and
map frames, and `--visualize 1` for interactive visualization on a desktop.
The default scene has no added pedestrians or visible robot URDFs.

| Argument | Default | Meaning |
| --- | --- | --- |
| `--nav_mode` | `co_ut` | Global frontier policy; nearest, co_ut, fill, random, gpt |
| `--local_planner` | `fmm` | Local policy; fmm, astar, rl, pointnav |
| `--fmm_backend` | `auto` | Navmesh-first by default; `grid` forces grid FMM |
| `--num_agents` | `2` | Number of navigation robots |
| `--max_episodes` | `0` | All episodes; a positive value limits evaluation |
| `--max_episode_steps` | unset | Override the config's 500-step episode limit |
| `--num_local_steps` | `25` | Steps between global replanning |
| `--seed` | `1` | Random seed |
| `--dump_location` | `outputs/navigation` | Logs, metrics and optional frames |

`--task_config` selects a Hydra file under `configs/`. The default is
`multi_objectnav_hm3d.yaml`. Use `--config` for another config path.
`--dataset_path`, `--scene_dataset`, and `--scenes_dir` override asset locations.
The two old uppercase YACS configs are legacy files; use the Hydra config for
Habitat 0.3.3.

Resume the same episode ordering and evaluation budget with `--start_episode N`
and `--resume_metrics_path <previous-output>/metrics/resume_state.json`.
Only `habitat-native` resume metrics are accepted by this branch.

For manual RGB-D viewing, run `python scripts/keyboard_teleop.py --help`.
For parallel workers, run `python main_vec.py --help`; `--num_processes` is
specific to that entry point.
