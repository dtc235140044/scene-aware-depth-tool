from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np
from PIL import Image


@dataclass
class DepthOutput:
    """Chuẩn đầu ra thống nhất cho mọi mô hình ước lượng độ sâu."""

    model_id: str
    raw_map: np.ndarray          # float32 (H, W)
    norm_disparity: np.ndarray   # float32 (H, W) trong [0, 1], lớn hơn = gần camera hơn
    latency_ms: float


def normalize_to_disparity(
    raw_map: np.ndarray,
    output_type: Literal["disparity", "depth"],
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Chuẩn hóa đầu ra về quy ước chung [0, 1] theo kiểu disparity (lớn hơn = gần hơn).
    Sử dụng percentile [2, 98] để tránh nhiễu ngoại lai (outliers).
    """
    arr = raw_map.astype(np.float32)
    p2, p98 = np.percentile(arr, [2.0, 98.0])
    arr_clipped = np.clip(arr, p2, p98)
    norm = (arr_clipped - p2) / (p98 - p2 + eps)
    if output_type == "depth":
        # Với mô hình trả về depth (lớn = xa), đảo ngược thành disparity (lớn = gần)
        norm = 1.0 - norm
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def robust_zscore(arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Chuẩn hóa Median-MAD để tính Cross-Model Disagreement khi không có Ground Truth."""
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    return (arr - med) / (mad + eps)


def compute_disagreement_map(norm_maps: list[np.ndarray]) -> Tuple[np.ndarray, float]:
    """
    Tính bản đồ bất đồng (Disagreement Heatmap) giữa nhiều mô hình.
    Trả về: (heatmap [0, 1] dạng float32, điểm bất đồng trung bình toàn ảnh).
    """
    if len(norm_maps) < 2:
        zeros = np.zeros_like(norm_maps[0], dtype=np.float32)
        return zeros, 0.0

    # Đưa về cùng kích thước với map đầu tiên
    target_h, target_w = norm_maps[0].shape
    aligned = []
    for m in norm_maps:
        if m.shape != (target_h, target_w):
            pil_m = Image.fromarray(m).resize((target_w, target_h), Image.BILINEAR)
            m = np.array(pil_m, dtype=np.float32)
        aligned.append(robust_zscore(m))

    stack = np.stack(aligned, axis=0)  # (M, H, W)
    std_map = np.std(stack, axis=0).astype(np.float32)
    score = float(np.mean(std_map))

    p98 = np.percentile(std_map, 98.0)
    vis_map = np.clip(std_map / (p98 + 1e-6), 0.0, 1.0).astype(np.float32)
    return vis_map, score


class BaseDepthModel(ABC):
    """Giao diện plugin thống nhất cho các mô hình Depth trong hệ thống."""

    model_id: str
    display_name: str
    family: Literal["discriminative", "diffusion"]
    output_type: Literal["disparity", "depth"]

    @abstractmethod
    def load(self, device: str = "cuda") -> None:
        """Tải weights lên thiết bị."""

    @abstractmethod
    def predict(self, image: Image.Image) -> DepthOutput:
        """Chạy suy luận trên 1 ảnh PIL RGB."""

    def unload(self) -> None:
        """Giải phóng bộ nhớ GPU khi cần."""
        pass
