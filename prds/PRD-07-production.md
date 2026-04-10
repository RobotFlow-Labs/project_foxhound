# PRD-07: Production

> Module: FOXHOUND | Priority: P2
> Depends on: PRD-04, PRD-05, PRD-06
> Status: ⬜ Not started

## Objective

FOXHOUND has export, monitoring, error handling, and deployment discipline suitable for demo and pre-production use.

## Context

Real-time UAV tracking is only useful if failures are visible, model assets are exportable, and degraded behavior is explicit.

## Acceptance Criteria

- [ ] Export plan covers checkpoint, safetensors, ONNX, and optimized runtime artifacts
- [ ] Runtime surfaces missing-asset and backend-degradation warnings
- [ ] Training/evaluation report is generated after reproduction
- [ ] Deployment checklist exists for Shenzhen demo readiness

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_foxhound/export.py` | model export path | adaptation layer | ~120 |
| `reports/TRAINING_REPORT.md` | reproduction record | `§4` | ~120 |
| `docs/shenzhen-checklist.md` | deployment checklist | — | ~60 |

## Architecture Detail

### Inputs

```text
trained_checkpoint
backend profile
benchmark report
```

### Outputs

```text
portable model artifacts
runtime health policy
deployment checklist
```

## Dependencies

- exporter toolchain
- benchmark outputs

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| trained model | variable | model store | pending |

## Test Plan

```bash
uv run python -m anima_foxhound.export --dry-run
```

## References

- Depends on `PRD-04`, `PRD-05`, `PRD-06`
