# FOXHOUND — Design & Implementation TODO

Paper: Learning Motion Blur Robust ViTs for UAV Tracking (BDTrack) (2026-04-10)
ArXiv: https://arxiv.org/abs/2407.05383
Defense Score: 38/50 | Tier: T3

## Paper Verification
- [x] Read paper fully
- [x] Check reference repo existence: https://github.com/wuyou3474/BDTrack
- [ ] Run reference repo demo/tests
- [x] Identify gaps vs our hardware
- [x] Document: take / skip / adapt
- [x] Verdict: CONDITIONAL GO

## Architecture Design
- [ ] Define input/output interfaces
- [ ] Map dependencies to other wave modules
- [ ] Choose backbone models 
- [ ] Design config schema (Pydantic)
- [ ] Draw architecture diagram

## Phase 1 — Scaffold
- [x] pyproject.toml with dependencies
- [x] src/anima_foxhound/ package structure
- [x] Config loading (TOML + Pydantic)
- [x] Synthetic test fixtures
- [x] Unit test skeleton
- [ ] Docker setup verification

## Phase 2 — Paper Reproduction
- [ ] Download reference dataset
- [ ] Implement core method
- [ ] Implement model architecture
- [ ] Train on reference dataset (GPU)
- [ ] Train on 1.8M mega UAV dataset
- [ ] Eval: match paper metrics (±5%)
- [ ] Document results in NEXT_STEPS.md

## Phase 3 — Hardware Adaptation
- [ ] Sensor data pipeline (ZED 2i / Unitree LiDAR)
- [ ] MLX port (Apple Silicon)
- [ ] CUDA optimization (Vast.ai GPU)
- [ ] Live inference test
- [ ] Performance benchmarks (FPS, latency, memory)

## Phase 4 — Integration
- [ ] ROS2 node (topic pub/sub)
- [ ] Simulator bridge (Gazebo)
- [ ] Docker container (extends wave10 base image)
- [ ] API endpoints for stack composition
- [ ] Integration tests
- [x] README.md refreshed
- [ ] Shenzhen demo ready
