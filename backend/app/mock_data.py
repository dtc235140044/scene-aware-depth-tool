from typing import Dict, List

from .schemas import (
    DepthMetrics,
    FailureInstance,
    ModelInfo,
    ModelPrediction,
    PairwiseAnnotation,
    SampleDetailResponse,
    SampleListItem,
    SampleMetricSummary,
    SceneAnalyticsItem,
    SceneTagScore,
)

MOCK_MODELS: List[ModelInfo] = [
    ModelInfo(
        id="dav2_small",
        name="Depth Anything V2 (Small)",
        family="discriminative",
        output_type="disparity",
        avg_latency_ms=62.4,
        vram_mb=480.0,
        is_cpu_fallback=True,
    ),
    ModelInfo(
        id="midas_dpt_hybrid",
        name="MiDaS v3.1 (DPT-Hybrid)",
        family="discriminative",
        output_type="disparity",
        avg_latency_ms=135.2,
        vram_mb=1120.0,
        is_cpu_fallback=True,
    ),
    ModelInfo(
        id="marigold_lcm",
        name="Marigold-LCM (4-step fp16)",
        family="diffusion",
        output_type="depth",
        avg_latency_ms=1180.0,
        vram_mb=4250.0,
        is_cpu_fallback=False,
    ),
]

MOCK_SAMPLE_DETAILS: Dict[str, SampleDetailResponse] = {
    "diode_indoor_0042": SampleDetailResponse(
        id="diode_indoor_0042",
        dataset="diode_indoor",
        filename="00019_00183_indoors_300_010.png",
        width=1024,
        height=768,
        has_gt_dense=True,
        has_gt_pairwise=False,
        rgb_url="/static/mock/diode_indoor_0042_rgb.png",
        gt_vis_url="/static/mock/diode_indoor_0042_gt.png",
        disagreement_map_url="/static/mock/diode_indoor_0042_disagreement.png",
        disagreement_score=0.284,
        created_at="2026-12-01T08:00:00Z",
        scene_tags=[
            SceneTagScore(tag="indoor", confidence=0.96),
            SceneTagScore(tag="reflective_transparent", confidence=0.84),
            SceneTagScore(tag="cluttered", confidence=0.61),
        ],
        predictions=[
            ModelPrediction(
                model_id="dav2_small",
                model_name="Depth Anything V2 (Small)",
                depth_vis_url="/static/mock/dav2_small_0042.png",
                error_map_url="/static/mock/dav2_small_0042_err.png",
                metrics=DepthMetrics(abs_rel=0.082, delta1=0.931, rmse=0.412),
                latency_ms=58.3,
            ),
            ModelPrediction(
                model_id="midas_dpt_hybrid",
                model_name="MiDaS v3.1 (DPT-Hybrid)",
                depth_vis_url="/static/mock/midas_0042.png",
                error_map_url="/static/mock/midas_0042_err.png",
                metrics=DepthMetrics(abs_rel=0.145, delta1=0.812, rmse=0.695),
                latency_ms=131.0,
            ),
            ModelPrediction(
                model_id="marigold_lcm",
                model_name="Marigold-LCM (4-step fp16)",
                depth_vis_url="/static/mock/marigold_0042.png",
                error_map_url="/static/mock/marigold_0042_err.png",
                metrics=DepthMetrics(abs_rel=0.091, delta1=0.914, rmse=0.458),
                latency_ms=1140.2,
            ),
        ],
        failures=[
            FailureInstance(
                id=101,
                model_id="midas_dpt_hybrid",
                failure_type="transparent_reflective",
                severity="high",
                affected_area_ratio=0.18,
                bbox=(0.42, 0.15, 0.31, 0.48),
                explanation="Sai số tập trung mạnh (AbsRel=0.39) trong vùng mask cửa kính/gương.",
            ),
            FailureInstance(
                id=102,
                model_id="dav2_small",
                failure_type="boundary_bleeding",
                severity="low",
                affected_area_ratio=0.04,
                bbox=(0.18, 0.52, 0.12, 0.25),
                explanation="Lem biên nhẹ quanh chân bàn mảnh phía trước nền tối.",
            ),
        ],
        pairwise_annotations=[],
    ),
    "da2k_0115": SampleDetailResponse(
        id="da2k_0115",
        dataset="da2k",
        filename="da2k_street_fence_0115.jpg",
        width=1280,
        height=720,
        has_gt_dense=False,
        has_gt_pairwise=True,
        rgb_url="/static/mock/da2k_0115_rgb.jpg",
        gt_vis_url=None,
        disagreement_map_url="/static/mock/da2k_0115_disagreement.png",
        disagreement_score=0.219,
        created_at="2026-12-01T08:05:00Z",
        scene_tags=[
            SceneTagScore(tag="outdoor", confidence=0.97),
            SceneTagScore(tag="thin_structures", confidence=0.88),
            SceneTagScore(tag="sky_open_horizon", confidence=0.73),
        ],
        predictions=[
            ModelPrediction(
                model_id="dav2_small",
                model_name="Depth Anything V2 (Small)",
                depth_vis_url="/static/mock/dav2_small_0115.png",
                error_map_url=None,
                metrics=DepthMetrics(pairwise_acc=0.95),
                latency_ms=61.0,
            ),
            ModelPrediction(
                model_id="midas_dpt_hybrid",
                model_name="MiDaS v3.1 (DPT-Hybrid)",
                depth_vis_url="/static/mock/midas_0115.png",
                error_map_url=None,
                metrics=DepthMetrics(pairwise_acc=0.80),
                latency_ms=138.4,
            ),
            ModelPrediction(
                model_id="marigold_lcm",
                model_name="Marigold-LCM (4-step fp16)",
                depth_vis_url="/static/mock/marigold_0115.png",
                error_map_url=None,
                metrics=DepthMetrics(pairwise_acc=0.98),
                latency_ms=1210.0,
            ),
        ],
        failures=[
            FailureInstance(
                id=201,
                model_id="midas_dpt_hybrid",
                failure_type="depth_order_inversion",
                severity="medium",
                affected_area_ratio=0.09,
                bbox=(0.22, 0.30, 0.25, 0.35),
                explanation="Đảo ngược thứ tự độ sâu giữa hàng rào kim loại mảnh và tòa nhà phía sau.",
            )
        ],
        pairwise_annotations=[
            PairwiseAnnotation(id=1, x1=0.31, y1=0.45, x2=0.58, y2=0.42, closer_point="p1")
        ],
    ),
}


def build_sample_list_items() -> List[SampleListItem]:
    items: List[SampleListItem] = []
    for sample in MOCK_SAMPLE_DETAILS.values():
        metrics_summary = {
            p.model_id: SampleMetricSummary(
                abs_rel=p.metrics.abs_rel,
                delta1=p.metrics.delta1,
                pairwise_acc=p.metrics.pairwise_acc,
            )
            for p in sample.predictions
        }
        failure_types = list(dict.fromkeys(f.failure_type for f in sample.failures))
        items.append(
            SampleListItem(
                id=sample.id,
                dataset=sample.dataset,
                filename=sample.filename,
                rgb_url=sample.rgb_url,
                has_gt_dense=sample.has_gt_dense,
                has_gt_pairwise=sample.has_gt_pairwise,
                disagreement_score=sample.disagreement_score,
                scene_tags=sample.scene_tags,
                failure_types=failure_types,
                metrics_summary=metrics_summary,
            )
        )
    return items


MOCK_SCENE_ANALYTICS: List[SceneAnalyticsItem] = [
    SceneAnalyticsItem(
        scene_tag="indoor",
        sample_count=410,
        models={
            "dav2_small": SampleMetricSummary(abs_rel=0.079, delta1=0.928, pairwise_acc=0.941),
            "midas_dpt_hybrid": SampleMetricSummary(abs_rel=0.121, delta1=0.854, pairwise_acc=0.882),
            "marigold_lcm": SampleMetricSummary(abs_rel=0.084, delta1=0.919, pairwise_acc=0.935),
        },
    ),
    SceneAnalyticsItem(
        scene_tag="outdoor",
        sample_count=361,
        models={
            "dav2_small": SampleMetricSummary(abs_rel=0.088, delta1=0.912, pairwise_acc=0.938),
            "midas_dpt_hybrid": SampleMetricSummary(abs_rel=0.132, delta1=0.831, pairwise_acc=0.870),
            "marigold_lcm": SampleMetricSummary(abs_rel=0.095, delta1=0.901, pairwise_acc=0.924),
        },
    ),
    SceneAnalyticsItem(
        scene_tag="reflective_transparent",
        sample_count=96,
        models={
            "dav2_small": SampleMetricSummary(abs_rel=0.138, delta1=0.810, pairwise_acc=0.845),
            "midas_dpt_hybrid": SampleMetricSummary(abs_rel=0.214, delta1=0.692, pairwise_acc=0.760),
            "marigold_lcm": SampleMetricSummary(abs_rel=0.149, delta1=0.795, pairwise_acc=0.830),
        },
    ),
    SceneAnalyticsItem(
        scene_tag="thin_structures",
        sample_count=128,
        models={
            "dav2_small": SampleMetricSummary(abs_rel=0.099, delta1=0.884, pairwise_acc=0.910),
            "midas_dpt_hybrid": SampleMetricSummary(abs_rel=0.162, delta1=0.771, pairwise_acc=0.805),
            "marigold_lcm": SampleMetricSummary(abs_rel=0.081, delta1=0.926, pairwise_acc=0.952),
        },
    ),
]
