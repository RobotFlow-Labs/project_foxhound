# PRD-06: ROS2 Integration

> Module: FOXHOUND | Priority: P1
> Depends on: PRD-05
> Status: ⬜ Not started

## Objective

FOXHOUND runs as a ROS2-capable ANIMA node that consumes frames, proposals, and control metadata and publishes tracked UAV state.

## Context

The Shenzhen Robot Fair path requires ROS2 and simulator compatibility. FOXHOUND must publish stable track outputs, not just standalone scripts.

## Acceptance Criteria

- [ ] ROS2 node consumes image topics and optional YOLO26 proposals
- [ ] Launch file exists for local simulation
- [ ] Topic schema is documented for ANIMA bridge integration
- [ ] Node reports backend and readiness state

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `ros2/foxhound_node.py` | tracking node | adaptation layer | ~160 |
| `ros2/launch/foxhound.launch.py` | launch config | — | ~40 |
| `docs/ros2-topics.md` | topic contracts | — | ~40 |

## Architecture Detail

### Inputs

```text
/camera/image_raw
/detections/yolo26
/foxhound/template_update
```

### Outputs

```text
/foxhound/track
/foxhound/status
```

## Dependencies

- `rclpy`
- `sensor_msgs`
- ANIMA ROS2 bridge

## Data Requirements

| Asset | Size | Path | Download |
|-------|------|------|----------|
| simulator bag or camera source | runtime | ROS2 stack | pending |

## Test Plan

```bash
ros2 launch foxhound foxhound.launch.py
```

## References

- Depends on `PRD-05`
- Feeds into `PRD-07`
