# Shenzhen Robot Fair — Deployment Checklist

## Pre-Demo

- [ ] Model trained and evaluated (metrics within 2% of paper)
- [ ] Checkpoint exported: pth, safetensors, ONNX, TRT FP16, TRT FP32
- [ ] Docker serve image built and tested locally
- [ ] ROS2 node tested with simulated camera feed
- [ ] YOLO26 proposal integration tested end-to-end
- [ ] Latency < 10ms per frame on L4 GPU
- [ ] Template initialisation tested with live camera

## Hardware Setup

- [ ] GPU server accessible (L4 or RTX 4090)
- [ ] ZED 2i stereo camera connected and calibrated
- [ ] Unitree L2 LiDAR powered and publishing
- [ ] Network connectivity verified
- [ ] Backup checkpoint on USB drive

## Software Stack

- [ ] Docker compose up — serve container healthy
- [ ] ROS2 bridge running
- [ ] Gazebo simulator available as fallback
- [ ] Monitoring dashboard accessible
- [ ] Log collection active

## Demo Sequence

1. Show template initialisation on target UAV
2. Demonstrate real-time tracking with dynamic exit
3. Show blur robustness under motion
4. Show YOLO26 reacquisition after track loss
5. Display latency and exit layer metrics live

## Fallback Plans

- **GPU fails**: Switch to CPU mode (slower but functional)
- **Camera fails**: Use pre-recorded video sequence
- **Network fails**: Local inference only, skip cloud dashboard
- **Track lost**: YOLO26 auto-reacquisition within 3 frames
