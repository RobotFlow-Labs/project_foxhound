# FOXHOUND ROS2 Topic Contracts

## Subscriptions

| Topic | Type | Format | Description |
|-------|------|--------|-------------|
| `/camera/image_raw` | `sensor_msgs/Image` | RGB8, any size | Camera frame input |
| `/foxhound/template_update` | `sensor_msgs/Image` | RGB8, any size | New template for tracker |
| `/detections/yolo26` | `std_msgs/String` | JSON array of detections | YOLO26 proposal hints |

### YOLO26 Detection Format

```json
[
  {
    "class_name": "uav",
    "confidence": 0.87,
    "bbox": [x1, y1, x2, y2]
  }
]
```

## Publications

| Topic | Type | Rate | Description |
|-------|------|------|-------------|
| `/foxhound/track` | `std_msgs/String` | per-frame | Tracking result |
| `/foxhound/status` | `std_msgs/String` | 1 Hz | Node status |

### Track Message Format

```json
{
  "frame": 42,
  "score": 0.95,
  "bbox": [0.3, 0.3, 0.7, 0.7],
  "exit_layer": 8,
  "latency_ms": 3.5
}
```

### Status Message Format

```json
{
  "node": "foxhound_tracker",
  "frames_processed": 1000,
  "template_set": true,
  "backend": "cuda:0",
  "model_loaded": true
}
```

## Launch

```bash
ros2 launch foxhound foxhound.launch.py backend:=cuda checkpoint_path:=/path/to/best.pth
```

## Integration with ANIMA Bridge

The FOXHOUND node is compatible with the `anima-ros2-bridge` topic conventions.
Connect to the Gazebo simulator via `docker compose up` in `anima-Ros2-Gazebo`.
