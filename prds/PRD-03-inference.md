# PRD-03: Inference

> Module: FOXHOUND | Priority: P0
> Depends on: PRD-02
> Status: ⬜ Not started

## Objective

FOXHOUND can execute a bootstrap inference path that selects a backend, prepares template/search inputs, applies DEEM exit logic, and uses YOLO26 hooks for target proposal and reacquisition.

## Context

The paper is a tracking paper, but ANIMA deployment benefits from a detector-backed reacquisition path. FOXHOUND therefore treats YOLO26 as a deployment adapter rather than part of the original BDTrack paper.

**Paper reference**: `§3 Overview`, `§3.3`, `§3.4`

## Acceptance Criteria

- [ ] `python -m anima_foxhound --backend <name>` prints a valid runtime summary
- [ ] YOLO26 adapter supports proposal ranking without importing external internal code
- [ ] Bootstrap model reports the forward-path stages
- [ ] Tracker state contract is documented for later full implementation

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_foxhound/yolo26_adapter.py` | proposal hooks | adaptation layer | ~100 |
| `src/anima_foxhound/runtime.py` | bootstrap runtime summary | `§3` | ~90 |
| `src/anima_foxhound/__main__.py` | CLI | — | ~60 |

## Architecture Detail

### Inputs

```text
backend: str
detections: list[YOLO26Proposal]
exit_scores: list[float]
```

### Outputs

```text
runtime_summary: dict
selected_target: YOLO26Proposal | None
exit_layer: int
```

## Dependencies

- `argparse`
- `json`

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| `yolo26m.pt` | detector weight | internal model store | pending |

## Test Plan

```bash
uv run python -m anima_foxhound --backend cpu
uv run python -m anima_foxhound --describe-paper
```

## References

- Paper `§3.3`
- Paper `§3.4`
- Feeds into `PRD-04` and `PRD-05`
