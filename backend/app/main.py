import math
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .mock_data import (
    MOCK_MODELS,
    MOCK_SAMPLE_DETAILS,
    MOCK_SCENE_ANALYTICS,
    build_sample_list_items,
)
from .schemas import (
    DatabaseHealth,
    HealthResponse,
    InferenceBackendHealth,
    ModelsResponse,
    Pagination,
    ProbeConsensus,
    ProbeGroundTruth,
    ProbeModelResult,
    ProbeRequest,
    ProbeResponse,
    SampleDetailResponse,
    SampleListResponse,
    SceneAnalyticsResponse,
)

app = FastAPI(
    title="Scene-Aware Relative Depth Comparison Tool API",
    version="0.1.0",
    description="Backend API (Mock Mode - Week 1 Day 4) cho hệ thống so sánh độ sâu tương đối theo ngữ cảnh và phân tích lỗi.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
def get_health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        database=DatabaseHealth(connected=True, total_samples=len(MOCK_SAMPLE_DETAILS)),
        inference_backend=InferenceBackendHealth(
            colab_gpu_available=False,
            colab_worker_url=None,
            cpu_fallback_available=True,
            active_mode="cpu_fallback",
        ),
    )


@app.get("/api/v1/models", response_model=ModelsResponse, tags=["Models"])
def get_models() -> ModelsResponse:
    return ModelsResponse(models=MOCK_MODELS)


@app.get("/api/v1/samples", response_model=SampleListResponse, tags=["Samples"])
def list_samples(
    dataset: Optional[str] = Query(default=None),
    scene_tag: Optional[str] = Query(default=None),
    failure_type: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> SampleListResponse:
    items = build_sample_list_items()

    if dataset:
        items = [s for s in items if s.dataset == dataset]
    if scene_tag:
        items = [s for s in items if any(t.tag == scene_tag for t in s.scene_tags)]
    if failure_type:
        items = [s for s in items if failure_type in s.failure_types]

    total_items = len(items)
    total_pages = max(1, math.ceil(total_items / page_size))
    start = (page - 1) * page_size
    paged_items = items[start : start + page_size]

    return SampleListResponse(
        items=paged_items,
        pagination=Pagination(
            page=page,
            page_size=page_size,
            total_items=total_items,
            total_pages=total_pages,
        ),
    )


@app.get("/api/v1/samples/{sample_id}", response_model=SampleDetailResponse, tags=["Samples"])
def get_sample_detail(sample_id: str) -> SampleDetailResponse:
    sample = MOCK_SAMPLE_DETAILS.get(sample_id)
    if not sample:
        raise HTTPException(
            status_code=404,
            detail={
                "error": {
                    "code": "SAMPLE_NOT_FOUND",
                    "message": f"Không tìm thấy sample với id '{sample_id}'.",
                    "details": None,
                }
            },
        )
    return sample


@app.post("/api/v1/probe", response_model=ProbeResponse, tags=["Inspector"])
def probe_relative_depth(req: ProbeRequest) -> ProbeResponse:
    sample = MOCK_SAMPLE_DETAILS.get(req.sample_id)
    if not sample:
        raise HTTPException(status_code=404, detail="Sample not found")

    # Mock deterministic response dựa trên tọa độ y (điểm thấp hơn trong ảnh thường gần hơn)
    p1_gt = round(1.5 + (1.0 - req.p1.y) * 4.0, 2)
    p2_gt = round(1.5 + (1.0 - req.p2.y) * 4.0, 2)
    gt_closer = "p1" if p1_gt <= p2_gt else "p2"

    results = [
        ProbeModelResult(
            model_id="dav2_small",
            p1_norm_depth=round(req.p1.y, 3),
            p2_norm_depth=round(req.p2.y, 3),
            closer_point="p1" if req.p1.y >= req.p2.y else "p2",
            margin=round(abs(req.p1.y - req.p2.y), 3),
            is_correct=(("p1" if req.p1.y >= req.p2.y else "p2") == gt_closer)
            if sample.has_gt_dense
            else None,
        ),
        ProbeModelResult(
            model_id="midas_dpt_hybrid",
            p1_norm_depth=round(min(1.0, req.p1.y * 0.85 + 0.08), 3),
            p2_norm_depth=round(min(1.0, req.p2.y * 0.85 + 0.08), 3),
            closer_point="p1" if req.p1.y >= req.p2.y else "p2",
            margin=round(abs(req.p1.y - req.p2.y) * 0.85, 3),
            is_correct=(("p1" if req.p1.y >= req.p2.y else "p2") == gt_closer)
            if sample.has_gt_dense
            else None,
        ),
    ]

    closer_votes = [r.closer_point for r in results]
    all_agree = len(set(closer_votes)) == 1
    majority = "p1" if closer_votes.count("p1") >= closer_votes.count("p2") else "p2"

    return ProbeResponse(
        sample_id=req.sample_id,
        p1=req.p1,
        p2=req.p2,
        ground_truth=ProbeGroundTruth(
            available=sample.has_gt_dense,
            p1_value=p1_gt if sample.has_gt_dense else None,
            p2_value=p2_gt if sample.has_gt_dense else None,
            closer_point=gt_closer if sample.has_gt_dense else None,
        ),
        model_results=results,
        consensus=ProbeConsensus(all_agree=all_agree, majority_closer=majority),
    )


@app.get("/api/v1/analytics/by-scene", response_model=SceneAnalyticsResponse, tags=["Analytics"])
def analytics_by_scene(dataset: Optional[str] = Query(default=None)) -> SceneAnalyticsResponse:
    return SceneAnalyticsResponse(
        dataset_filter=dataset or "all",
        scenes=MOCK_SCENE_ANALYTICS,
    )
