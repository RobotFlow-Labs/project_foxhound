"""FOXHOUND ROS2 tracking node — PRD-06.

Subscribes to camera images and optional YOLO26 detections,
publishes tracked UAV bounding boxes and status.

Topics:
  Sub: /camera/image_raw (sensor_msgs/Image)
  Sub: /detections/yolo26 (std_msgs/String, JSON)
  Sub: /foxhound/template_update (sensor_msgs/Image)
  Pub: /foxhound/track (std_msgs/String, JSON)
  Pub: /foxhound/status (std_msgs/String, JSON)
"""

from __future__ import annotations

import json
import time
import sys
from pathlib import Path

# Add package to path for standalone ROS2 launch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False

import numpy as np
import torch

from anima_foxhound.config import load_settings
from anima_foxhound.device import resolve_backend
from anima_foxhound.model import BDTrack


class FoxhoundTrackingNode(Node if ROS2_AVAILABLE else object):
    """ROS2 node for BDTrack UAV tracking."""

    def __init__(self) -> None:
        if not ROS2_AVAILABLE:
            raise RuntimeError("rclpy not available. Install ROS2 first.")

        super().__init__("foxhound_tracker")

        # Parameters
        self.declare_parameter("config_path", "")
        self.declare_parameter("checkpoint_path", "")
        self.declare_parameter("backend", "auto")

        config_path = self.get_parameter("config_path").value or None
        checkpoint = self.get_parameter("checkpoint_path").value or None
        backend_req = self.get_parameter("backend").value

        # Load model
        self.settings = load_settings(config_path)
        backend = resolve_backend(backend_req)
        self.device = torch.device("cuda" if backend == "cuda" else "cpu")

        self.model = BDTrack(
            template_size=self.settings.tracking.template_size,
            search_size=self.settings.tracking.search_size,
            patch_size=self.settings.tracking.patch_size,
        )

        if checkpoint and Path(checkpoint).exists():
            ckpt = torch.load(checkpoint, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.get_logger().info(f"Loaded checkpoint: {checkpoint}")

        self.model.to(self.device).eval()
        self.template_tensor: torch.Tensor | None = None

        # Subscribers
        self.image_sub = self.create_subscription(
            Image, "/camera/image_raw", self._on_image, 10
        )
        self.template_sub = self.create_subscription(
            Image, "/foxhound/template_update", self._on_template, 10
        )
        self.detection_sub = self.create_subscription(
            String, "/detections/yolo26", self._on_detections, 10
        )

        # Publishers
        self.track_pub = self.create_publisher(String, "/foxhound/track", 10)
        self.status_pub = self.create_publisher(String, "/foxhound/status", 10)

        # Status timer
        self.create_timer(1.0, self._publish_status)

        self.get_logger().info(f"FOXHOUND tracker ready on {backend} ({self.device})")
        self.frame_count = 0
        self.last_detections: list[dict] = []

    def _image_to_tensor(self, msg: Image, size: int) -> torch.Tensor:
        """Convert ROS2 Image to normalised tensor."""
        import cv2
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        arr = cv2.resize(arr, (size, size))
        return torch.from_numpy(arr).permute(2, 0, 1).float().unsqueeze(0) / 255.0

    def _on_template(self, msg: Image) -> None:
        self.template_tensor = self._image_to_tensor(
            msg, self.settings.tracking.template_size
        ).to(self.device)
        self.get_logger().info("Template updated")

    def _on_detections(self, msg: String) -> None:
        try:
            self.last_detections = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def _on_image(self, msg: Image) -> None:
        if self.template_tensor is None:
            return

        search = self._image_to_tensor(msg, self.settings.tracking.search_size).to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model(self.template_tensor, search)
        latency_ms = (time.perf_counter() - t0) * 1000

        # Extract best prediction
        cls_score = torch.sigmoid(out.cls_map).max().item()
        B, _, H, W = out.cls_map.shape
        flat = out.cls_map.view(B, -1)
        peak = flat.argmax(dim=1)
        py, px = (peak // W).float() / H, (peak % W).float() / W
        sw = out.size_map[0, 0].view(-1)[peak].item()
        sh = out.size_map[0, 1].view(-1)[peak].item()

        track_msg = String()
        track_msg.data = json.dumps({
            "frame": self.frame_count,
            "score": round(cls_score, 4),
            "bbox": [
                round(px.item() - sw / 2, 4),
                round(py.item() - sh / 2, 4),
                round(px.item() + sw / 2, 4),
                round(py.item() + sh / 2, 4),
            ],
            "exit_layer": out.exit_layer,
            "latency_ms": round(latency_ms, 2),
        })
        self.track_pub.publish(track_msg)
        self.frame_count += 1

    def _publish_status(self) -> None:
        msg = String()
        msg.data = json.dumps({
            "node": "foxhound_tracker",
            "frames_processed": self.frame_count,
            "template_set": self.template_tensor is not None,
            "backend": str(self.device),
            "model_loaded": True,
        })
        self.status_pub.publish(msg)


def main(args=None) -> None:
    if not ROS2_AVAILABLE:
        print("ROS2 (rclpy) not available. Install ROS2 Humble/Jazzy first.")
        return

    rclpy.init(args=args)
    node = FoxhoundTrackingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
