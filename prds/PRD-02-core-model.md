# PRD-02: Core Model

> Module: FOXHOUND | Priority: P0
> Depends on: PRD-01
> Status: ⬜ Not started

## Objective

FOXHOUND exposes a paper-faithful BDTrack model assembly plan covering MBRV, DEEM, and the FCN prediction head.

## Context

BDTrack combines a single-stream ViT backbone with two key additions: blur-invariant template representation learning and dynamic early exiting.

**Paper reference**: `§3.2`, `§3.3`, `§3.4`, `Eq. 3`, `Eq. 5`, `Eq. 7`

## Acceptance Criteria

- [ ] MBRV template-blur loss is implemented against template token slices
- [ ] DEEM exposes cumulative exit scoring with `epsilon = 0.05`
- [ ] Prediction head contract produces class score, offset, and size maps
- [ ] Model configuration keeps YOLO26 integration outside the core tracker
- [ ] Tests cover blur kernel and exit-layer selection

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_foxhound/blur.py` | simulated linear motion blur | `§3.2` | ~80 |
| `src/anima_foxhound/exit_policy.py` | DEEM decision logic | `§3.3` | ~80 |
| `src/anima_foxhound/bootstrap_model.py` | paper-grounded assembly scaffold | `§3.2-§3.4` | ~140 |
| `tests/test_blur.py` | blur checks | — | ~30 |
| `tests/test_exit_policy.py` | DEEM checks | — | ~40 |

## Architecture Detail

### Inputs

```text
template: image tensor or ndarray
search: image tensor or ndarray
blurred_template = m(template)
exit_scores: sequence[float]
```

### Outputs

```text
L_br: float
exit_layer: int
prediction_head_contract:
  cls_map
  offset_map
  size_map
```

## Dependencies

- `numpy`
- `opencv-python-headless`

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| template patch | `128 x 128` | runtime | generated |
| search patch | `256 x 256` | runtime | generated |

## Test Plan

```bash
uv run pytest tests/test_blur.py tests/test_exit_policy.py -v
```

## References

- Paper `Eq. 3`
- Paper `Eq. 5`
- Paper `Eq. 7`
- Feeds into `PRD-03`
