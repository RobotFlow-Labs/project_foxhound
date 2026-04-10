# PRD-05: API Docker

> Module: FOXHOUND | Priority: P1
> Depends on: PRD-03
> Status: ⬜ Not started

## Objective

FOXHOUND exposes a serviceable API and Docker path for inference, health checks, and deployment into the ANIMA serving layer.

## Context

The Shenzhen demo needs a stable service boundary. This PRD packages the tracker behind predictable runtime contracts.

## Acceptance Criteria

- [ ] `/health`, `/ready`, and `/predict` endpoints exist
- [ ] Docker serve path supports backend selection via environment
- [ ] Health endpoint surfaces asset and backend readiness
- [ ] API accepts proposal hints from YOLO26

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_foxhound/api.py` | FastAPI service | adaptation layer | ~160 |
| `docker/Dockerfile.serve` | serving image | — | ~60 |
| `docker-compose.serve.yml` | local serve stack | — | ~40 |

## Architecture Detail

### Inputs

```text
POST /predict:
  frame
  template
  backend
  yolo26_proposals?
```

### Outputs

```text
tracking_box
score
exit_layer
backend
```

## Dependencies

- `fastapi`
- `uvicorn`

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| model weights | backend-specific | model store | pending |

## Test Plan

```bash
docker compose -f docker-compose.serve.yml up --build
curl localhost:8000/health
```

## References

- Depends on `PRD-03`
- Feeds into `PRD-06` and `PRD-07`
