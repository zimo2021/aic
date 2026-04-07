# Stage 1 ACT Baseline

This document captures the current "Stage 1" ACT baseline so it can be
reproduced later after further experiments.

The current baseline goal is:

- make the ACT model drive the robot arm in simulation
- verify motion in the 5 predefined board poses
- verify motion in at least one out-of-distribution board pose
- keep a stable runnable baseline before later modifications

## Baseline Summary

Two policy variants are available:

- Target-guided baseline:
  [`ActTargetFollower.py`](/home/ustc/ws_aic/src/aic/aic_example_policies/aic_example_policies/ros/ActTargetFollower.py)
- More pure-ACT baseline:
  [`PureACTMoveOnly.py`](/home/ustc/ws_aic/src/aic/aic_example_policies/aic_example_policies/ros/PureACTMoveOnly.py)

The current Stage 1 result considered usable is:

- the robot can move under ACT control
- the 5 fixed board poses can be reproduced with `seed`
- an OOD board pose can also be launched and tested
- the pipeline can be started with one command

## Baseline Files To Preserve

These files together define the Stage 1 baseline and should be preserved as-is.

### Scene Launch Files

- [`act_data_collection5.launch.py`](/home/ustc/ws_aic/src/aic/aic_bringup/launch/act_data_collection5.launch.py)
- [`act_data_collection_ood.launch.py`](/home/ustc/ws_aic/src/aic/aic_bringup/launch/act_data_collection_ood.launch.py)

### Policy Files

- [`ActTargetFollower.py`](/home/ustc/ws_aic/src/aic/aic_example_policies/aic_example_policies/ros/ActTargetFollower.py)
- [`PureACTMoveOnly.py`](/home/ustc/ws_aic/src/aic/aic_example_policies/aic_example_policies/ros/PureACTMoveOnly.py)

### Task / Entry Files

- [`scene_task_runner.py`](/home/ustc/ws_aic/src/aic/aic_example_policies/aic_example_policies/scene_task_runner.py)
- [`run_act_pipeline.sh`](/home/ustc/ws_aic/src/aic/scripts/run_act_pipeline.sh)
- [`run_pure_act_pipeline.sh`](/home/ustc/ws_aic/src/aic/scripts/run_pure_act_pipeline.sh)
- [`run_act_ood_pipeline.sh`](/home/ustc/ws_aic/src/aic/scripts/run_act_ood_pipeline.sh)
- [`run_act_target_follower.sh`](/home/ustc/ws_aic/src/aic/scripts/run_act_target_follower.sh)

### Package Wiring

- [`setup.py`](/home/ustc/ws_aic/src/aic/aic_example_policies/setup.py)
- [`package.xml`](/home/ustc/ws_aic/src/aic/aic_example_policies/package.xml)

### Dataset Definition Reference

- [`convert_aic_act_to_lerobot_v9.py`](/home/ustc/ws_aic/src/aic/scripts/convert_aic_act_to_lerobot_v9.py)

### Runtime Assets To Preserve

- ACT checkpoint:
  `/home/ustc/ws_aic/output/train_act_9/checkpoints/last/pretrained_model`
- Latest tested scene metadata:
  [`latest_scene.json`](/home/ustc/ws_aic/output/aic_scene/latest_scene.json)

## What The Model Uses

Current ACT training/inference assumptions for the v9 dataset:

- image inputs:
  - `observation.images.left`
  - `observation.images.center`
  - `observation.images.right`
- state input:
  - 24D `observation.state`
- action output:
  - 3D action
  - interpreted as base-frame linear motion / velocity style command

The v9 dataset explicitly includes target-slot geometry in the state:

- target entrance position
- target approach position
- delta from TCP to approach point
- approach direction
- board pose information

This means the model is not a pure visual end-to-end policy. It is a
target-conditioned ACT policy.

## Repro Commands

Before rerunning after Python edits:

```bash
cd /home/ustc/ws_aic/src/aic
pixi reinstall ros-kilted-aic-example-policies
```

### Target-Guided Baseline

```bash
/home/ustc/ws_aic/src/aic/scripts/run_act_pipeline.sh
```

### Pure-ACT Baseline

```bash
/home/ustc/ws_aic/src/aic/scripts/run_pure_act_pipeline.sh
```

### OOD Board Pose Test

```bash
/home/ustc/ws_aic/src/aic/scripts/run_act_ood_pipeline.sh
```

## Fixed Seeds For The 5 Training Board Poses

These seeds map to the 5 predefined positions in
[`act_data_collection5.launch.py`](/home/ustc/ws_aic/src/aic/aic_bringup/launch/act_data_collection5.launch.py).

- `SEED=2` -> Position 1
- `SEED=1` -> Position 2
- `SEED=7` -> Position 3
- `SEED=0` -> Position 4
- `SEED=5` -> Position 5

Example:

```bash
SEED=7 /home/ustc/ws_aic/src/aic/scripts/run_pure_act_pipeline.sh
```

## OOD Pose

The Stage 1 OOD test uses
[`act_data_collection_ood.launch.py`](/home/ustc/ws_aic/src/aic/aic_bringup/launch/act_data_collection_ood.launch.py).

Default OOD pose:

- `x=0.23`
- `y=-0.18`
- `z=1.14`
- `yaw=pi-0.15`

This pose is intended to be outside the original 5 fixed board poses.

## Baseline Freeze Rule

From this point onward, this Stage 1 baseline should be treated as frozen.

Recommended rule for later work:

- do not modify the files listed in "Baseline Files To Preserve" unless there is
  a critical bug fix
- add new launch files, new policy files, or new wrapper scripts instead
- use suffixes such as `_v2`, `_exp`, `_ood2`, or `Stage2...` for new work

Recommended examples:

- add `PureACTMoveOnlyV2.py` instead of editing `PureACTMoveOnly.py`
- add `act_data_collection_ood_v2.launch.py` instead of editing the current OOD launch
- add `run_act_pipeline_stage2.sh` instead of changing Stage 1 entry behavior

## Suggested Archive Practice

For long-term reproducibility, keep all three of these together:

- code files listed above
- checkpoint directory
- one short run note with:
  - policy used
  - launch file used
  - seed or OOD pose used
  - whether CPU or GPU was used

Example run note:

```text
Stage1 baseline
policy = aic_example_policies.ros.PureACTMoveOnly
launch = act_data_collection5.launch.py
seed = 7
device = cpu
checkpoint = /home/ustc/ws_aic/output/train_act_9/checkpoints/last/pretrained_model
```
