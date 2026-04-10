# FOXHOUND — Implementation PRD

## Module Summary

- **Module**: FOXHOUND
- **Wave**: 10 WARDOG
- **Paper**: Learning Motion Blur Robust Vision Transformers for Real-Time UAV Tracking
- **ArXiv**: https://arxiv.org/abs/2407.05383
- **Reference repo**: https://github.com/wuyou3474/BDTrack
- **Status**: Conditional go
- **Tier**: T3
- **Primary adaptation**: BDTrack tracking ideas + YOLO26 proposal stage + dual MLX/CUDA runtime

## Executive Decision

FOXHOUND should proceed, but as a paper-driven bootstrap rather than a repo-driven reproduction.

The paper is real and technically coherent. The public repo is not reproducible today, and the paper leaves part of the training recipe implicit by inheriting from Aba-ViTrack. That is not enough to kill the module, but it is enough to require explicit risk tracking and a staged implementation plan.

## Verification Verdict

- `Paper reality`: verified from bundled PDF and arXiv
- `Repo existence`: verified
- `Repo usability`: failed, source not publicly released
- `Dataset identification`: verified for `UAV123`, `UAV123@10fps`, `VisDrone2018`, `UAVDT`, plus FOXHOUND adaptation datasets
- `Metric plausibility`: plausible relative to adjacent UAV trackers
- `Independent reproduction evidence`: none found in initial audit

**Verdict**: `CONDITIONAL GO`

## What We Take

- Single-stream ViT tracking structure
- Motion blur robust representation loss `L_br`
- Dynamic early exit module `DEEM`
- FCN-style prediction head over search tokens
- Real-time UAV tracking emphasis

## What We Skip

- Any assumption that the public GitHub repo is usable today
- Blind dependence on unspecified paper defaults
- Non-UAV-specific extras that do not improve Shenzhen demo readiness

## What We Adapt

- YOLO26 as the proposal and reacquisition interface where detector support is needed
- Internal `1.8M` UAV dataset for large-scale adaptation
- MLX and CUDA dual compute path
- ANIMA API, Docker, and ROS2 integration path

## Paper Facts That Matter

- Section `3.2`: blur robustness is learned by minimizing MSE between template token features from the original template and a motion-blurred version
- Section `3.3`: DEEM performs cumulative early exit with `epsilon = 0.05`, which means a confidence threshold of `0.95`
- Section `3.4`: tracking loss is `L_cls + 2 * L_iou + 5 * L_L1 + rho * L_br + gamma * L_spar`
- Section `4.1`: `search = 256 x 256`, `template = 128 x 128`
- Table `1`: `BDTrack-DeiT` reports `84.4` average precision and `64.5` average success across four UAV benchmarks
- Table `3`: `BDTrack-DeiT` reports `283.4` GPU FPS

## Red Flags

1. Public repo exists but does not provide executable code.
2. Training details are deferred to Aba-ViTrack instead of being fully restated.
3. Initial web audit did not find an independent reproduction.

## Build Plan

1. Lock project assets, configs, and bootstrap code around the paper facts that are actually stated.
2. Recover missing implementation details from Aba-ViTrack or adjacent ViT UAV trackers before training work starts.
3. Build a reproducible PyTorch-first reference path with MLX-compatible runtime abstractions.
4. Add YOLO26 integration hooks for proposal generation and re-detection.
5. Only then move to dataset plumbing, evaluation, and integration layers.

## Deliverables Created In This Pass

- `ASSETS.md`
- `prds/` full 7-PRD suite
- `tasks/` granular task plan
- runtime/config/bootstrap code under `src/anima_foxhound/`
- config refresh for paper-aligned defaults

## Success Criteria

- Paper constraints and risks are explicitly documented
- FOXHOUND can be invoked with `--backend mlx|cuda|cpu`
- Project has a buildable PRD/task package for downstream implementation
- Initial code reflects MBRV, DEEM, and YOLO26 integration intent without inventing unverified training claims
