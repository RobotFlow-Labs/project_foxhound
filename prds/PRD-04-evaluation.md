# PRD-04: Evaluation

> Module: FOXHOUND | Priority: P1
> Depends on: PRD-03
> Status: ⬜ Not started

## Objective

FOXHOUND can reproduce and report benchmark results against the paper's published tables with clear gap analysis.

## Context

The paper evaluates on `UAV123`, `UAV123@10fps`, `VisDrone2018`, and `UAVDT`, and reports both precision and success.

**Paper reference**: `§4`, `Table 1`, `Table 2`, `Table 3`, `Figure 4`, `Table 5`

## Acceptance Criteria

- [ ] Evaluation harness reads benchmark splits consistently
- [ ] Report includes paper value, reproduced value, and delta
- [ ] Motion blur ablation includes with/without `MBRV`
- [ ] Efficiency report includes FPS and backend notes

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_foxhound/eval.py` | benchmark runner | `§4` | ~180 |
| `configs/eval.toml` | evaluation presets | `§4` | ~40 |
| `reports/initial_eval_template.md` | result template | `Table 1-5` | ~60 |

## Architecture Detail

### Inputs

```text
dataset_name: str
predictions: tracking outputs
ground_truth: benchmark annotations
```

### Outputs

```text
precision: float
success: float
fps: float
delta_vs_paper: dict
```

## Dependencies

- benchmark dataset loaders
- report templating

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| `UAV123` | benchmark | dataset volume | pending |
| `VisDrone2018` | benchmark | dataset volume | pending |
| `UAVDT` | benchmark | dataset volume | pending |

## Test Plan

```bash
uv run python -m anima_foxhound.eval --dataset UAVDT --dry-run
```

## References

- Paper `Table 1`
- Paper `Table 3`
- Paper `Figure 4`
