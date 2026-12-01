# API Contract: Backend (FastAPI) ↔ Frontend (React)

> **Base URL:** `http://localhost:8000/api/v1`  
> **Static Files (Artifacts):** `http://localhost:8000/static/...`  
> **Mục tiêu:** Chốt định dạng JSON request/response ngay từ Tuần 1 để Backend và Frontend React phát triển song song, không lệch schema.

---

## 1. Quy ước chung (Enums & Error Format)

### 1.1. Enums chuẩn
- **`dataset`:** `"diode_indoor"` | `"diode_outdoor"` | `"da2k"` | `"uploaded"`
- **`model_id`:** `"dav2_small"` | `"midas_dpt_hybrid"` | `"marigold_lcm"`
- **`scene_tag`:** `"indoor"` | `"outdoor"` | `"low_light"` | `"reflective_transparent"` | `"thin_structures"` | `"cluttered"` | `"sky_open_horizon"`
- **`failure_type`:** `"depth_order_inversion"` | `"boundary_bleeding"` | `"transparent_reflective"` | `"shadow_texture_illusion"` | `"sky_background_collapse"`
- **`severity`:** `"low"` | `"medium"` | `"high"`

### 1.2. Chuẩn phản hồi lỗi (`ErrorResponse`)
Mọi lỗi HTTP (`400`, `404`, `422`, `500`, `503`) đều trả về định dạng thống nhất:

```json
{
  "error": {
    "code": "SAMPLE_NOT_FOUND",
    "message": "Không tìm thấy sample với id 'diode_9999'.",
    "details": null
  }
}
```

---

## 2. Danh sách Endpoints chi tiết

### 2.1. `GET /api/v1/health`
Kiểm tra trạng thái Backend, SQLite, và tình trạng kết nối tới Colab GPU Worker / CPU Fallback (dùng để hiển thị badge trạng thái trên Header của React).

**Response `200 OK`:**
```json
{
  "status": "ok",
  "database": {
    "connected": true,
    "total_samples": 1771
  },
  "inference_backend": {
    "colab_gpu_available": true,
    "colab_worker_url": "https://xxxx.trycloudflare.com",
    "cpu_fallback_available": true,
    "active_mode": "colab_gpu"
  }
}
```

---

### 2.2. `GET /api/v1/models`
Lấy danh sách các mô hình đang được cấu hình trong hệ thống.

**Response `200 OK`:**
```json
{
  "models": [
    {
      "id": "dav2_small",
      "name": "Depth Anything V2 (Small)",
      "family": "discriminative",
      "output_type": "disparity",
      "avg_latency_ms": 62.4,
      "vram_mb": 480.0,
      "is_cpu_fallback": true
    },
    {
      "id": "midas_dpt_hybrid",
      "name": "MiDaS v3.1 (DPT-Hybrid)",
      "family": "discriminative",
      "output_type": "disparity",
      "avg_latency_ms": 135.2,
      "vram_mb": 1120.0,
      "is_cpu_fallback": true
    },
    {
      "id": "marigold_lcm",
      "name": "Marigold-LCM (4-step fp16)",
      "family": "diffusion",
      "output_type": "depth",
      "avg_latency_ms": 1180.0,
      "vram_mb": 4250.0,
      "is_cpu_fallback": false
    }
  ]
}
```

---

### 2.3. `GET /api/v1/samples`
Lấy danh sách ảnh có lọc và phân trang cho trang **Dataset / Failure Explorer**.

**Query Parameters:**
| Tham số | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `dataset` | `string` (optional) | Lọc theo tập dữ liệu (`diode_indoor`, `da2k`, `uploaded`...) |
| `scene_tag` | `string` (optional) | Lọc theo nhãn ngữ cảnh (vd: `reflective_transparent`) |
| `failure_type` | `string` (optional) | Lọc ảnh có chứa loại lỗi cụ thể |
| `model_id` | `string` (optional) | Lọc/sắp xếp theo metric của mô hình cụ thể |
| `sort_by` | `string` (default: `disagreement_desc`) | `disagreement_desc` \| `abs_rel_desc` \| `delta1_asc` \| `created_at_desc` |
| `page` | `int` (default: `1`) | Số trang |
| `page_size` | `int` (default: `20`) | Số phần tử mỗi trang (tối đa 100) |

**Response `200 OK`:**
```json
{
  "items": [
    {
      "id": "diode_indoor_0042",
      "dataset": "diode_indoor",
      "filename": "00019_00183_indoors_300_010.png",
      "rgb_url": "/static/diode/rgb/00019_00183_indoors_300_010.png",
      "has_gt_dense": true,
      "has_gt_pairwise": false,
      "disagreement_score": 0.284,
      "scene_tags": [
        { "tag": "indoor", "confidence": 0.96 },
        { "tag": "reflective_transparent", "confidence": 0.84 }
      ],
      "failure_types": ["transparent_reflective", "boundary_bleeding"],
      "metrics_summary": {
        "dav2_small": { "abs_rel": 0.082, "delta1": 0.931 },
        "midas_dpt_hybrid": { "abs_rel": 0.145, "delta1": 0.812 },
        "marigold_lcm": { "abs_rel": 0.091, "delta1": 0.914 }
      }
    }
  ],
  "pagination": {
    "page": 1,
    "page_size": 20,
    "total_items": 148,
    "total_pages": 8
  }
}
```

---

### 2.4. `GET /api/v1/samples/{sample_id}`
Lấy toàn bộ dữ liệu chi tiết của một ảnh để hiển thị trên trang **Image Inspector**.

**Response `200 OK`:**
```json
{
  "id": "diode_indoor_0042",
  "dataset": "diode_indoor",
  "filename": "00019_00183_indoors_300_010.png",
  "width": 1024,
  "height": 768,
  "has_gt_dense": true,
  "has_gt_pairwise": false,
  "rgb_url": "/static/diode/rgb/00019_00183_indoors_300_010.png",
  "gt_vis_url": "/static/diode/gt_vis/00019_00183_indoors_300_010.png",
  "disagreement_map_url": "/static/diode/disagreement/00019_00183_indoors_300_010.png",
  "disagreement_score": 0.284,
  "created_at": "2026-12-05T10:15:00Z",
  "scene_tags": [
    { "tag": "indoor", "confidence": 0.96 },
    { "tag": "reflective_transparent", "confidence": 0.84 },
    { "tag": "cluttered", "confidence": 0.61 }
  ],
  "predictions": [
    {
      "model_id": "dav2_small",
      "model_name": "Depth Anything V2 (Small)",
      "depth_vis_url": "/static/diode/pred/dav2_small/00019_00183_vis.png",
      "error_map_url": "/static/diode/err/dav2_small/00019_00183_err.png",
      "metrics": {
        "abs_rel": 0.082,
        "delta1": 0.931,
        "rmse": 0.412,
        "pairwise_acc": null
      },
      "latency_ms": 58.3
    },
    {
      "model_id": "midas_dpt_hybrid",
      "model_name": "MiDaS v3.1 (DPT-Hybrid)",
      "depth_vis_url": "/static/diode/pred/midas_dpt_hybrid/00019_00183_vis.png",
      "error_map_url": "/static/diode/err/midas_dpt_hybrid/00019_00183_err.png",
      "metrics": {
        "abs_rel": 0.145,
        "delta1": 0.812,
        "rmse": 0.695,
        "pairwise_acc": null
      },
      "latency_ms": 131.0
    }
  ],
  "failures": [
    {
      "id": 102,
      "model_id": "midas_dpt_hybrid",
      "failure_type": "transparent_reflective",
      "severity": "high",
      "affected_area_ratio": 0.18,
      "bbox": [0.42, 0.15, 0.31, 0.48],
      "explanation": "Sai số tập trung mạnh (AbsRel=0.39) trong vùng mask cửa kính/gương."
    }
  ],
  "pairwise_annotations": []
}
```

---

### 2.5. `POST /api/v1/probe`
Tính năng **Relative Depth Probe**: người dùng click 2 điểm `p1`, `p2` (tọa độ chuẩn hóa trong `[0, 1]`) trên ảnh để so sánh xem mô hình nào dự đoán điểm nào gần camera hơn.

**Request Body:**
```json
{
  "sample_id": "diode_indoor_0042",
  "p1": { "x": 0.25, "y": 0.60 },
  "p2": { "x": 0.72, "y": 0.35 }
}
```

**Response `200 OK`:**
```json
{
  "sample_id": "diode_indoor_0042",
  "p1": { "x": 0.25, "y": 0.60 },
  "p2": { "x": 0.72, "y": 0.35 },
  "ground_truth": {
    "available": true,
    "p1_value": 1.85,
    "p2_value": 4.20,
    "closer_point": "p1"
  },
  "model_results": [
    {
      "model_id": "dav2_small",
      "p1_norm_depth": 0.78,
      "p2_norm_depth": 0.31,
      "closer_point": "p1",
      "margin": 0.47,
      "is_correct": true
    },
    {
      "model_id": "midas_dpt_hybrid",
      "p1_norm_depth": 0.41,
      "p2_norm_depth": 0.49,
      "closer_point": "p2",
      "margin": 0.08,
      "is_correct": false
    }
  ],
  "consensus": {
    "all_agree": false,
    "majority_closer": "p1"
  }
}
```
> *Lưu ý quy ước:* `p1_norm_depth` và `p2_norm_depth` nằm trong `[0, 1]` theo quy ước **giá trị lớn hơn = gần camera hơn**. Nếu ảnh không có GT (`uploaded`), `ground_truth.available = false` và `is_correct = null`.

---

### 2.6. `GET /api/v1/analytics/by-scene`
Trả về ma trận hiệu năng *(Model × Scene Tag)* để vẽ biểu đồ Radar / Grouped Bar / Heatmap trên trang **Scene-Aware Analytics**.

**Query Parameters:**
- `dataset` (optional): lọc theo 1 dataset cụ thể hoặc bỏ trống để tổng hợp tất cả.

**Response `200 OK`:**
```json
{
  "dataset_filter": "all",
  "scenes": [
    {
      "scene_tag": "indoor",
      "sample_count": 410,
      "models": {
        "dav2_small": { "abs_rel": 0.079, "delta1": 0.928, "pairwise_acc": 0.941 },
        "midas_dpt_hybrid": { "abs_rel": 0.121, "delta1": 0.854, "pairwise_acc": 0.882 },
        "marigold_lcm": { "abs_rel": 0.084, "delta1": 0.919, "pairwise_acc": 0.935 }
      }
    },
    {
      "scene_tag": "reflective_transparent",
      "sample_count": 96,
      "models": {
        "dav2_small": { "abs_rel": 0.138, "delta1": 0.810, "pairwise_acc": 0.845 },
        "midas_dpt_hybrid": { "abs_rel": 0.214, "delta1": 0.692, "pairwise_acc": 0.760 },
        "marigold_lcm": { "abs_rel": 0.149, "delta1": 0.795, "pairwise_acc": 0.830 }
      }
    }
  ]
}
```

---

### 2.7. `GET /api/v1/analytics/failures`
Thống kê phân bố lỗi theo *(Model × Failure Type)* và trả về Top-K mẫu lỗi nghiêm trọng nhất.

**Query Parameters:**
- `model_id` (optional)
- `scene_tag` (optional)
- `top_k` (default: `10`)

**Response `200 OK`:**
```json
{
  "failure_matrix": [
    {
      "failure_type": "transparent_reflective",
      "counts_by_model": {
        "dav2_small": 24,
        "midas_dpt_hybrid": 58,
        "marigold_lcm": 31
      }
    },
    {
      "failure_type": "boundary_bleeding",
      "counts_by_model": {
        "dav2_small": 35,
        "midas_dpt_hybrid": 64,
        "marigold_lcm": 12
      }
    }
  ],
  "top_worst_samples": [
    {
      "sample_id": "diode_indoor_0042",
      "rgb_url": "/static/diode/rgb/00019_00183_indoors_300_010.png",
      "model_id": "midas_dpt_hybrid",
      "failure_type": "transparent_reflective",
      "severity": "high",
      "disagreement_score": 0.284
    }
  ]
}
```

---

### 2.8. `POST /api/v1/infer`
Tải ảnh thực tế lên để chạy so sánh trực tiếp (Live Inference). Backend tự động gọi Colab GPU Worker hoặc dùng CPU Fallback, lưu kết quả vào SQLite rồi trả về cấu trúc giống hệt `GET /api/v1/samples/{sample_id}`.

**Request (`multipart/form-data`):**
- `file`: ảnh RGB (`.jpg`, `.png`, `.webp`, tối đa 10 MB)
- `models`: chuỗi ngăn cách bởi dấu phẩy, vd: `"dav2_small,midas_dpt_hybrid,marigold_lcm"` (mặc định chạy tất cả mô hình khả dụng)
- `execution_mode`: `"auto"` (mặc định) | `"colab_gpu"` | `"cpu_fallback"`

**Response `200 OK`:**
```json
{
  "execution_info": {
    "mode_used": "colab_gpu",
    "fallback_triggered": false,
    "total_time_ms": 1620.5
  },
  "sample": {
    "id": "upload_20261205_9f2a1c",
    "dataset": "uploaded",
    "filename": "living_room_mirror.jpg",
    "width": 1280,
    "height": 720,
    "has_gt_dense": false,
    "has_gt_pairwise": false,
    "rgb_url": "/static/uploads/upload_20261205_9f2a1c/rgb.jpg",
    "gt_vis_url": null,
    "disagreement_map_url": "/static/uploads/upload_20261205_9f2a1c/disagreement.png",
    "disagreement_score": 0.312,
    "created_at": "2026-12-05T14:22:10Z",
    "scene_tags": [
      { "tag": "indoor", "confidence": 0.94 },
      { "tag": "reflective_transparent", "confidence": 0.89 }
    ],
    "predictions": [
      {
        "model_id": "dav2_small",
        "model_name": "Depth Anything V2 (Small)",
        "depth_vis_url": "/static/uploads/upload_20261205_9f2a1c/dav2_small_vis.png",
        "error_map_url": null,
        "metrics": { "abs_rel": null, "delta1": null, "rmse": null, "pairwise_acc": null },
        "latency_ms": 64.1
      }
    ],
    "failures": [
      {
        "id": 501,
        "model_id": "midas_dpt_hybrid",
        "failure_type": "transparent_reflective",
        "severity": "medium",
        "affected_area_ratio": 0.14,
        "bbox": [0.55, 0.12, 0.28, 0.51],
        "explanation": "Bất đồng độ sâu cao giữa các mô hình trên vùng nghi ngờ bề mặt phản xạ/kính."
      }
    ],
    "pairwise_annotations": []
  }
}
```

---

### 2.9. `GET /api/v1/export/report`
Xuất báo cáo tổng hợp phân tích theo bộ lọc hiện tại.

**Query Parameters:**
- `format`: `"json"` | `"csv"`
- `dataset` (optional)
- `scene_tag` (optional)

**Response `200 OK`:** File download (`Content-Disposition: attachment; filename="depth_failure_report.csv"`).

---

## 3. TypeScript Interfaces (Dùng trực tiếp cho Frontend React)

Copy đoạn mã sau vào `frontend/src/types/api.ts` để đảm bảo type-safety 100% giữa React và FastAPI:

```typescript
export type DatasetType = 'diode_indoor' | 'diode_outdoor' | 'da2k' | 'uploaded';

export type SceneTag =
  | 'indoor'
  | 'outdoor'
  | 'low_light'
  | 'reflective_transparent'
  | 'thin_structures'
  | 'cluttered'
  | 'sky_open_horizon';

export type FailureType =
  | 'depth_order_inversion'
  | 'boundary_bleeding'
  | 'transparent_reflective'
  | 'shadow_texture_illusion'
  | 'sky_background_collapse';

export type Severity = 'low' | 'medium' | 'high';

export interface SceneTagScore {
  tag: SceneTag;
  confidence: number;
}

export interface DepthMetrics {
  abs_rel: number | null;
  delta1: number | null;
  rmse: number | null;
  pairwise_acc: number | null;
}

export interface ModelPrediction {
  model_id: string;
  model_name: string;
  depth_vis_url: string;
  error_map_url: string | null;
  metrics: DepthMetrics;
  latency_ms: number | null;
}

export interface FailureInstance {
  id: number;
  model_id: string;
  failure_type: FailureType;
  severity: Severity;
  affected_area_ratio: number;
  bbox: [number, number, number, number] | null;
  explanation: string;
}

export interface SampleDetailResponse {
  id: string;
  dataset: DatasetType;
  filename: string;
  width: number;
  height: number;
  has_gt_dense: boolean;
  has_gt_pairwise: boolean;
  rgb_url: string;
  gt_vis_url: string | null;
  disagreement_map_url: string | null;
  disagreement_score: number | null;
  created_at: string;
  scene_tags: SceneTagScore[];
  predictions: ModelPrediction[];
  failures: FailureInstance[];
  pairwise_annotations: Array<{
    id: number;
    x1: number;
    y1: number;
    x2: number;
    y2: number;
    closer_point: 'p1' | 'p2';
  }>;
}

export interface ProbeRequest {
  sample_id: string;
  p1: { x: number; y: number };
  p2: { x: number; y: number };
}

export interface ProbeResponse {
  sample_id: string;
  p1: { x: number; y: number };
  p2: { x: number; y: number };
  ground_truth: {
    available: boolean;
    p1_value: number | null;
    p2_value: number | null;
    closer_point: 'p1' | 'p2' | null;
  };
  model_results: Array<{
    model_id: string;
    p1_norm_depth: number;
    p2_norm_depth: number;
    closer_point: 'p1' | 'p2';
    margin: number;
    is_correct: boolean | null;
  }>;
  consensus: {
    all_agree: boolean;
    majority_closer: 'p1' | 'p2';
  };
}
```
