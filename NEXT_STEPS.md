# FOXHOUND — Execution Ledger

Resume rule: Read this file COMPLETELY before writing any code.
This project covers exactly ONE paper: Learning Motion Blur Robust ViTs for UAV Tracking (BDTrack).

## 1. Working Rules
- Work only inside `project_foxhound/`
- This wave has 33 parallel projects, 33 papers, 33 agents
- Prefix every commit with `[FOXHOUND]`
- Stage only `project_foxhound/` files
- Do NOT start dataset downloads until download gate is opened
- VERIFY THE PAPER BEFORE BUILDING ANYTHING

## 2. The Paper
- **Title**: Learning Motion Blur Robust ViTs for UAV Tracking (BDTrack)
- **Date**: 2026-04-10
- **ArXiv**: https://arxiv.org/abs/2407.05383
- **Repo**: https://github.com/wuyou3474/BDTrack
- **Compute**: GPU-NEED
- **Defense Score**: 38/50
- **Verification status**: CONDITIONAL GO

## 3. Datasets

### Required for this paper
| Dataset | Size | URL | Format | Phase Needed |
|---------|------|-----|--------|-------------|
| 1.8M Mega UAV | ~1.8M imgs | Internal | YOLO format | Phase 2-3 |
| VisDrone | ~10K imgs | github.com/VisDrone | COCO | Phase 2 |
| UAVDT | ~80K frames | uavdt.github.io | MOT | Phase 2 |

### Check shared volume first
/Volumes/AIFlowDev/RobotFlowLabs/datasets/
Many datasets are shared across projects. Check before downloading.

### Download
`bash scripts/download_data.sh`

## 4. Hardware
- **Mac Studio M-series**: MLX development
- **GPU Server (Vast.ai)**: CUDA training
- **ZED 2i**: Stereo perception
- **Unitree L2 LiDAR**: 3D fusion

## 5. Infrastructure
- **Datasets**: /Volumes/AIFlowDev/RobotFlowLabs/datasets/
- **ROS2 Bridge**: anima-ros2-bridge
- **Simulator**: anima-Ros2-Gazebo (`docker compose up`)
- **GPU Server**: Vast.ai RTX 4090

## 6. Active Execution Backlog
- [x] Read paper completely
- [x] Check reference repo existence
- [ ] Check reference repo run path (blocked: public code not released)
- [x] Verify reported metrics are plausible
- [x] Check for independent reproductions
- [x] Identify required datasets
- [x] Check shared dataset volume for existing data
- [x] Refresh download_data.sh into audit-first script
- [x] Design module architecture (update PRD.md)
- [x] Implement Phase 1: scaffold + synthetic tests
- [x] Implement PRD-02: Core BDTrack model (backbone, MBRV, DEEM, head, losses)
- [x] Implement PRD-03: Inference + CLI + training pipeline
- [x] Implement PRD-04: Evaluation harness + export pipeline
- [x] Implement PRD-05: FastAPI API + Docker dual-setup
- [x] Implement PRD-06: ROS2 integration node
- [x] Implement PRD-07: Production docs + anima_module.yaml
- [ ] Download pretrained DeiT-Tiny weights
- [ ] Download UAV benchmark datasets
- [ ] Train on GPU (blocked: GPUs busy with NIGHTHAWK mega dataset)
- [ ] Evaluate against paper benchmarks
- [ ] Export all formats (pth, safetensors, ONNX, TRT FP16, TRT FP32)
- [ ] Push to HuggingFace

## 6a. Verification Findings
- Paper PDF is present locally and matches arXiv `2407.05383`.
- Public repo exists on GitHub with a `main` branch, but the repository does not currently provide executable source code.
- The paper claims code release, while the public README states code will be open-sourced after acceptance. Treat this as a reproducibility red flag.
- The paper reports strong but plausible efficiency/performance numbers: `84.4` average precision, `64.5` average success, and `283.4` GPU FPS for `BDTrack-DeiT`.
- The paper omits a full standalone training recipe and instead says head architecture, data, hyperparameters, and pipeline follow Aba-ViTrack. Treat this as a second reproducibility red flag.
- No independent reproduction evidence was found during the initial web audit.
- Shared dataset volume audit did not surface obvious `UAVDT` or `VisDrone` directories under `/Volumes/AIFlowDev/RobotFlowLabs/datasets/`.

## 6b. CTO Review Flags
- `RED FLAG 1`: reference implementation unavailable in public repo
- `RED FLAG 2`: paper defers critical training details to Aba-ViTrack
- `RED FLAG 3`: no independent reproduction located

## 7. Session Log
| Date | Agent | What happened | Next |
|------|-------|---------------|------|
| 2026-04-10 | ANIMA Research Agent | Project scaffolded, mandatory docs created | Read paper, verify, clone repo |
| 2026-04-10 | Codex | Paper read, repo audited, red flags recorded, PRD suite and bootstrap code generated | Recover missing recipe details from Aba-ViTrack configs, then start reproduction scaffolding |
| 2026-04-11 | Claude Opus 4.6 | Full build: core model (backbone/MBRV/DEEM/head/losses), training pipeline, eval harness, export, API, Docker dual-setup, ROS2 node, production docs. 33 tests pass. GPUs blocked by NIGHTHAWK. | Download DeiT weights, get UAV datasets, train when GPUs free |

## 8. MVP Readiness
> Last updated: 2026-04-11
> MVP Readiness: 65% (code complete, needs training + eval)

## Blocking
- GPUs 2-7 occupied by NIGHTHAWK mega dataset generation
- GPUs 0-1 available but training deferred per user instruction
- Pretrained DeiT-Tiny weights not yet downloaded
- UAV benchmark datasets not yet on server
