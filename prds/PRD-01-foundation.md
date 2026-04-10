# PRD-01: Foundation

> Module: FOXHOUND | Priority: P0
> Depends on: None
> Status: ⬜ Not started

## Objective

FOXHOUND has paper-aligned config, dataset manifests, runtime selection, and verification utilities that make later implementation deterministic.

## Context

BDTrack is a ViT tracker for UAV tracking with motion-blur robustness and dynamic early exit. The paper gives clear architectural direction, but not a fully self-contained training recipe.

**Paper reference**: `§4.1 Implementation Details`, `§3.4 Prediction Head and Training Objective`

## Acceptance Criteria

- [ ] FOXHOUND loads merged TOML configs for `default`, `paper`, and `debug`
- [ ] Verification utilities expose paper facts, red flags, and dataset expectations
- [ ] Dataset audit script remains download-gated by default
- [ ] CLI accepts `--backend mlx|cuda|cpu`
- [ ] Tests for config loading and exit policy exist

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_foxhound/config.py` | validated TOML config | `§4.1` | ~180 |
| `src/anima_foxhound/paper.py` | paper metrics and red flags | `Table 1`, `Table 3` | ~120 |
| `scripts/verify_assets.sh` | repo/paper/data audit | — | ~30 |
| `tests/test_config.py` | config smoke tests | — | ~40 |

## Architecture Detail

### Inputs

```text
config_path: Path
backend: one of {mlx, cuda, cpu, auto}
```

### Outputs

```text
FoxhoundSettings
runtime_summary: dict
```

## Dependencies

- `pydantic`
- `tomli` on Python `< 3.11`

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| `papers/2407.05383.pdf` | local PDF | `papers/2407.05383.pdf` | DONE |
| `UAVDT` | benchmark | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/UAVDT` | pending |

## Test Plan

```bash
uv run pytest tests/test_config.py -v
uv run python -m anima_foxhound --describe-paper
```

## References

- Paper `§4.1`
- Paper `Eq. 7`
- Feeds into `PRD-02`
