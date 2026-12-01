from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

DatasetType = Literal["diode_indoor", "diode_outdoor", "da2k", "uploaded"]

SceneTag = Literal[
    "indoor",
    "outdoor",
    "low_light",
    "reflective_transparent",
    "thin_structures",
    "cluttered",
    "sky_open_horizon",
]

FailureType = Literal[
    "depth_order_inversion",
    "boundary_bleeding",
    "transparent_reflective",
    "shadow_texture_illusion",
    "sky_background_collapse",
]

Severity = Literal["low", "medium", "high"]


class DatabaseHealth(BaseModel):
    connected: bool
    total_samples: int


class InferenceBackendHealth(BaseModel):
    colab_gpu_available: bool
    colab_worker_url: Optional[str] = None
    cpu_fallback_available: bool
    active_mode: Literal["colab_gpu", "cpu_fallback", "offline_only"]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database: DatabaseHealth
    inference_backend: InferenceBackendHealth


class ModelInfo(BaseModel):
    id: str
    name: str
    family: Literal["discriminative", "diffusion"]
    output_type: Literal["disparity", "depth"]
    avg_latency_ms: float
    vram_mb: float
    is_cpu_fallback: bool


class ModelsResponse(BaseModel):
    models: List[ModelInfo]


class SceneTagScore(BaseModel):
    tag: SceneTag
    confidence: float = Field(ge=0.0, le=1.0)


class DepthMetrics(BaseModel):
    abs_rel: Optional[float] = None
    delta1: Optional[float] = None
    rmse: Optional[float] = None
    pairwise_acc: Optional[float] = None


class SampleMetricSummary(BaseModel):
    abs_rel: Optional[float] = None
    delta1: Optional[float] = None
    pairwise_acc: Optional[float] = None


class SampleListItem(BaseModel):
    id: str
    dataset: DatasetType
    filename: str
    rgb_url: str
    has_gt_dense: bool
    has_gt_pairwise: bool
    disagreement_score: Optional[float] = None
    scene_tags: List[SceneTagScore]
    failure_types: List[FailureType]
    metrics_summary: Dict[str, SampleMetricSummary]


class Pagination(BaseModel):
    page: int
    page_size: int
    total_items: int
    total_pages: int


class SampleListResponse(BaseModel):
    items: List[SampleListItem]
    pagination: Pagination


class ModelPrediction(BaseModel):
    model_id: str
    model_name: str
    depth_vis_url: str
    error_map_url: Optional[str] = None
    metrics: DepthMetrics
    latency_ms: Optional[float] = None


class FailureInstance(BaseModel):
    id: int
    model_id: str
    failure_type: FailureType
    severity: Severity
    affected_area_ratio: float
    bbox: Optional[Tuple[float, float, float, float]] = None
    explanation: str


class PairwiseAnnotation(BaseModel):
    id: int
    x1: float
    y1: float
    x2: float
    y2: float
    closer_point: Literal["p1", "p2"]


class SampleDetailResponse(BaseModel):
    id: str
    dataset: DatasetType
    filename: str
    width: int
    height: int
    has_gt_dense: bool
    has_gt_pairwise: bool
    rgb_url: str
    gt_vis_url: Optional[str] = None
    disagreement_map_url: Optional[str] = None
    disagreement_score: Optional[float] = None
    created_at: str
    scene_tags: List[SceneTagScore]
    predictions: List[ModelPrediction]
    failures: List[FailureInstance]
    pairwise_annotations: List[PairwiseAnnotation] = []


class Point2D(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class ProbeRequest(BaseModel):
    sample_id: str
    p1: Point2D
    p2: Point2D


class ProbeGroundTruth(BaseModel):
    available: bool
    p1_value: Optional[float] = None
    p2_value: Optional[float] = None
    closer_point: Optional[Literal["p1", "p2"]] = None


class ProbeModelResult(BaseModel):
    model_id: str
    p1_norm_depth: float
    p2_norm_depth: float
    closer_point: Literal["p1", "p2"]
    margin: float
    is_correct: Optional[bool] = None


class ProbeConsensus(BaseModel):
    all_agree: bool
    majority_closer: Literal["p1", "p2"]


class ProbeResponse(BaseModel):
    sample_id: str
    p1: Point2D
    p2: Point2D
    ground_truth: ProbeGroundTruth
    model_results: List[ProbeModelResult]
    consensus: ProbeConsensus


class SceneAnalyticsItem(BaseModel):
    scene_tag: SceneTag
    sample_count: int
    models: Dict[str, SampleMetricSummary]


class SceneAnalyticsResponse(BaseModel):
    dataset_filter: str
    scenes: List[SceneAnalyticsItem]
