import numpy as np

from anima_foxhound.blur import build_linear_motion_kernel, simulate_linear_motion_blur


def test_motion_kernel_is_normalized() -> None:
    kernel = build_linear_motion_kernel(kernel_size=5, angle_deg=0.0)
    assert kernel.shape == (5, 5)
    assert np.isclose(kernel.sum(), 1.0)


def test_blur_preserves_image_shape() -> None:
    image = np.zeros((8, 8, 3), dtype=np.float32)
    blurred = simulate_linear_motion_blur(image, kernel_size=3, angle_deg=15.0)
    assert blurred.shape == image.shape
