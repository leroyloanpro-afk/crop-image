import cv2
import numpy as np


def alpha_bleed_pixelfix(rgba: np.ndarray, iterations: int = 8) -> np.ndarray:
    """
    Dilates RGB values of opaque pixels outward into transparent (alpha == 0)
    neighbors so bilinear filtering never samples hidden black/white RGB.
    """
    out = rgba.copy()
    rgb = out[:, :, :3].astype(np.float32)
    alpha = out[:, :, 3]
    valid = alpha > 10

    kernel = np.ones((3, 3), np.uint8)
    for _ in range(iterations):
        if np.all(valid):
            break
        dilated_mask = cv2.dilate(valid.astype(np.uint8), kernel, iterations=1) > 0
        frontier = dilated_mask & (~valid)
        if not np.any(frontier):
            break

        sum_rgb = np.zeros_like(rgb)
        count = np.zeros(alpha.shape, dtype=np.float32)
        valid_f = valid.astype(np.float32)

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                shifted_v = np.roll(np.roll(valid_f, dy, axis=0), dx, axis=1)
                shifted_rgb = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
                if dy == 1:
                    shifted_v[0, :] = 0
                elif dy == -1:
                    shifted_v[-1, :] = 0
                if dx == 1:
                    shifted_v[:, 0] = 0
                elif dx == -1:
                    shifted_v[:, -1] = 0

                sum_rgb += shifted_rgb * shifted_v[:, :, None]
                count += shifted_v

        safe_count = np.maximum(count, 1.0)
        avg_rgb = sum_rgb / safe_count[:, :, None]
        rgb[frontier] = avg_rgb[frontier]
        valid = valid | frontier

    out[:, :, :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    return out
