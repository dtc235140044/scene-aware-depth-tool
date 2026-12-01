import gc
import time
from typing import Optional

import numpy as np
import torch
from PIL import Image

from .base import BaseDepthModel, DepthOutput, normalize_to_disparity


def _sync_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


class DepthAnythingV2Model(BaseDepthModel):
    model_id = "dav2_small"
    display_name = "Depth Anything V2 (Small)"
    family = "discriminative"
    output_type = "disparity"

    def __init__(self, repo_id: str = "depth-anything/Depth-Anything-V2-Small-hf") -> None:
        self.repo_id = repo_id
        self.device = "cuda"
        self.processor = None
        self.model = None

    def load(self, device: str = "cuda") -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(self.repo_id)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForDepthEstimation.from_pretrained(
            self.repo_id, torch_dtype=dtype
        ).to(device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> DepthOutput:
        assert self.model is not None and self.processor is not None
        rgb = image.convert("RGB")
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        if self.device.startswith("cuda"):
            inputs = {k: v.half() if v.is_floating_point() else v for k, v in inputs.items()}

        _sync_cuda(self.device)
        t0 = time.perf_counter()
        outputs = self.model(**inputs)
        pred = outputs.predicted_depth
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=rgb.size[::-1],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        _sync_cuda(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw = pred.float().cpu().numpy()
        return DepthOutput(
            model_id=self.model_id,
            raw_map=raw,
            norm_disparity=normalize_to_disparity(raw, self.output_type),
            latency_ms=latency_ms,
        )

    def unload(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class MiDaSHybridModel(BaseDepthModel):
    model_id = "midas_dpt_hybrid"
    display_name = "MiDaS v3.1 (DPT-Hybrid)"
    family = "discriminative"
    output_type = "disparity"

    def __init__(self, repo_id: str = "Intel/dpt-hybrid-midas") -> None:
        self.repo_id = repo_id
        self.device = "cuda"
        self.processor = None
        self.model = None

    def load(self, device: str = "cuda") -> None:
        from transformers import DPTForDepthEstimation, DPTImageProcessor

        self.device = device
        self.processor = DPTImageProcessor.from_pretrained(self.repo_id)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = DPTForDepthEstimation.from_pretrained(
            self.repo_id, torch_dtype=dtype
        ).to(device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> DepthOutput:
        assert self.model is not None and self.processor is not None
        rgb = image.convert("RGB")
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        if self.device.startswith("cuda"):
            inputs = {k: v.half() if v.is_floating_point() else v for k, v in inputs.items()}

        _sync_cuda(self.device)
        t0 = time.perf_counter()
        outputs = self.model(**inputs)
        pred = outputs.predicted_depth
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=rgb.size[::-1],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        _sync_cuda(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw = pred.float().cpu().numpy()
        return DepthOutput(
            model_id=self.model_id,
            raw_map=raw,
            norm_disparity=normalize_to_disparity(raw, self.output_type),
            latency_ms=latency_ms,
        )

    def unload(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class MarigoldLCMModel(BaseDepthModel):
    model_id = "marigold_lcm"
    display_name = "Marigold-LCM (4-step fp16)"
    family = "diffusion"
    output_type = "depth"

    def __init__(
        self,
        repo_id: str = "prs-eth/marigold-lcm-v1-0",
        num_inference_steps: int = 4,
        ensemble_size: int = 1,
    ) -> None:
        self.repo_id = repo_id
        self.num_inference_steps = num_inference_steps
        self.ensemble_size = ensemble_size
        self.device = "cuda"
        self.pipe: Optional[object] = None

    def load(self, device: str = "cuda") -> None:
        from diffusers import MarigoldDepthPipeline

        self.device = device
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.pipe = MarigoldDepthPipeline.from_pretrained(
            self.repo_id,
            variant="fp16" if dtype == torch.float16 else None,
            torch_dtype=dtype,
        ).to(device)
        self.pipe.set_progress_bar_config(disable=True)

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> DepthOutput:
        assert self.pipe is not None
        rgb = image.convert("RGB")
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        result = self.pipe(
            rgb,
            num_inference_steps=self.num_inference_steps,
            ensemble_size=self.ensemble_size,
        )
        _sync_cuda(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw = np.squeeze(result.prediction).astype(np.float32)
        return DepthOutput(
            model_id=self.model_id,
            raw_map=raw,
            norm_disparity=normalize_to_disparity(raw, self.output_type),
            latency_ms=latency_ms,
        )

    def unload(self) -> None:
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
