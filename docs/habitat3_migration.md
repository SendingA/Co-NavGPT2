# Habitat 0.3.3 runtime

This branch uses the Hydra config `configs/multi_objectnav_hm3d.yaml` and the
Habitat 0.3.3 setup in the [README](../README.md). `arguments.load_config`
replicates the RGB-D agent configuration for `--num_agents` and resolves dataset
paths relative to the project root.

The required patch is `ref/habitat_lab_0.3.3_firenav.patch`. It provides the
multi-agent `Sim-v0` list-of-actions/list-of-observations contract, per-agent
starts, camera tilt actions and the matching navigation measurement lifecycle.
The name of the patch and the `firenav` config namespace are retained for
compatibility with the existing runtime and optional embodied assets.

Pedestrians and visible robot models are disabled in the default config.
`envs/random_humanoid.py` and `envs/robot_models.py` provide optional embodied
assets. They are unnecessary for the basic RGB-D ObjectNav command.
