# FOXHOUND Evaluation Report Template

## Model

| Field | Value |
|-------|-------|
| Model | BDTrack-DeiT |
| Checkpoint | `{checkpoint_path}` |
| Training epochs | `{epochs}` |
| Backend | `{backend}` |

## Benchmark Results

| Dataset | Metric | Paper | Ours | Delta |
|---------|--------|-------|------|-------|
| UAV123 | Precision | 84.8 | — | — |
| UAV123 | Success | 66.7 | — | — |
| UAV123@10fps | Precision | 83.5 | — | — |
| UAV123@10fps | Success | 65.9 | — | — |
| VisDrone2018 | Precision | 85.2 | — | — |
| VisDrone2018 | Success | 64.3 | — | — |
| UAVDT | Precision | 84.1 | — | — |
| UAVDT | Success | 61.0 | — | — |
| **Average** | **Precision** | **84.4** | — | — |
| **Average** | **Success** | **64.5** | — | — |

## Efficiency

| Metric | Paper | Ours |
|--------|-------|------|
| GPU FPS | 283.4 | — |
| Params (M) | ~5.8 | — |

## Ablation: MBRV

| Config | Precision | Success |
|--------|-----------|---------|
| Full model | — | — |
| Without MBRV | — | — |

## Ablation: DEEM

| Config | Precision | Success | FPS |
|--------|-----------|---------|-----|
| Full model (dynamic exit) | — | — | — |
| Fixed 12 layers (no exit) | — | — | — |

## Notes

- Fill in after training completes
- Delta = Ours - Paper (negative = below paper)
- Target: within 1-2% of paper values
