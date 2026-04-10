# FOXHOUND PRD Index

## Build Order

| PRD | Title | Priority | Depends On | Status |
|-----|-------|----------|------------|--------|
| `PRD-01` | Foundation | `P0` | None | ⬜ |
| `PRD-02` | Core Model | `P0` | `PRD-01` | ⬜ |
| `PRD-03` | Inference | `P0` | `PRD-02` | ⬜ |
| `PRD-04` | Evaluation | `P1` | `PRD-03` | ⬜ |
| `PRD-05` | API Docker | `P1` | `PRD-03` | ⬜ |
| `PRD-06` | ROS2 Integration | `P1` | `PRD-05` | ⬜ |
| `PRD-07` | Production | `P2` | `PRD-04`, `PRD-05`, `PRD-06` | ⬜ |

## Execution Notes

- FOXHOUND is a paper-first implementation because the public repo is not yet reproducible.
- Every PRD assumes YOLO26 is the detector family for proposal and reacquisition.
- Every runtime path must accept `--backend mlx|cuda|cpu`.
- Any missing recipe detail inherited from Aba-ViTrack must be called out explicitly, not silently guessed.
