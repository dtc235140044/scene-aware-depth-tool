# Kiến trúc Hệ thống: A Scene-Aware Relative Depth Comparison Tool with Failure Analysis

> **Hướng đề tài:** H02 – Hệ thống AI và ứng dụng  
> **Môi trường triển khai:** Hybrid (Kaggle/Colab GPU T4 cho Batch & Live Worker + Local FastAPI/React không cần GPU)

---

## 1. Tổng quan Kiến trúc Hybrid

Vì môi trường huấn luyện/suy luận GPU sử dụng **Google Colab / Kaggle** (phiên chạy có giới hạn thời gian, dễ ngắt kết nối) trong khi ứng dụng cần trình diễn mượt mà trên máy cá nhân, hệ thống được thiết kế theo kiến trúc **Hybrid 2 luồng**:

1. **Luồng Offline Batch (Kaggle/Colab GPU → Local SQLite + Artifacts):**
   - Toàn bộ tập benchmark (`DIODE val` ~771 ảnh và `DA-2K` ~1,000 ảnh) được chạy suy luận, căn chỉnh, gắn nhãn ngữ cảnh và phân tích lỗi trên **Kaggle T4/P100**.
   - Kết quả được đóng gói thành `database.sqlite` + thư mục `artifacts/` (ảnh colormap `.png` và depth tensor nén `float16 .npz`) rồi tải về máy local.
   - Web App (**React + FastAPI**) chạy **100% cục bộ không cần GPU**, phản hồi tức thì cho toàn bộ tính năng duyệt benchmark, so sánh, chấm cặp điểm và dashboard phân tích lỗi.

2. **Luồng Live Upload (Ảnh thực tế không có Ground Truth):**
   - Khi người dùng tải ảnh mới từ giao diện React, Backend FastAPI ưu tiên gửi ảnh sang **Colab GPU Worker** (FastAPI nhẹ chạy trên Colab T4, expose qua Cloudflare Tunnel/ngrok).
   - **Cơ chế dự phòng (CPU Fallback):** Nếu Colab Worker không kết nối được hoặc timeout, Backend tự động chuyển sang chạy **ONNX Runtime (CPU)** trên máy local với 2 mô hình nhẹ (`Depth Anything V2 Small` + `MiDaS Small`) để đảm bảo tính năng Upload luôn hoạt động 100% kể cả khi mất mạng lúc bảo vệ.

---

## 2. Sơ đồ Kiến trúc Tổng thể

```mermaid
flowchart TB
    subgraph OFFLINE["1. Offline Batch Pipeline (Kaggle / Colab GPU T4)"]
        DS["Datasets: DIODE val & DA-2K"] --> DE["core/depth_engine\n(DAv2, MiDaS v3.1, Marigold-LCM)"]
        DE --> EV["core/evaluation\n(Scale-Shift Alignment & Metrics)"]
        DS --> SA["core/scene_analyzer\n(CLIP Zero-Shot + SegFormer)"]
        EV --> FA["core/failure_analyzer\n(Error/Disagreement Map + Taxonomy)"]
        SA --> FA
        FA --> EXP["Export Package\n(database.sqlite + artifacts/)"]
    end

    subgraph LOCAL["2. Local Application (Laptop - No GPU Required)"]
        FE["Frontend Web App\n(React + Vite + TS + Tailwind)"]
        BE["Backend API Server\n(FastAPI)"]
        DB[("SQLite DB\n(Metadata, Metrics, Failures)")]
        ART["Static Artifacts\n(RGB, Depth PNG, float16 NPZ)"]
        CPU["Local CPU Fallback\n(ONNX Runtime: DAv2-S, MiDaS-S)"]

        FE <-->|"REST API (JSON)"| BE
        FE <-->|"Static Images"| ART
        BE <--> DB
        BE <--> ART
        BE -.->|"Fallback khi Colab offline"| CPU
    end

    subgraph LIVE["3. Live GPU Worker (Google Colab T4)"]
        TUN["Cloudflare Tunnel / ngrok"]
        WK["Colab Inference Worker\n(FastAPI + 3 Models fp16)"]
        TUN <--> WK
    end

    EXP ==>|"Download 1 lần"| DB
    EXP ==>|"Download 1 lần"| ART
    BE <-->|"POST /worker/infer\n(Timeout 15s)"| TUN
```

---

## 3. Luồng xử lý chi tiết (Sequence Diagrams)

### Luồng A: Duyệt Benchmark & Relative Depth Probe (100% Local)

```mermaid
sequenceDiagram
    actor User
    participant React as Frontend (React)
    participant API as Backend (FastAPI)
    participant DB as SQLite
    participant NPZ as Artifacts (.npz)

    User->>React: Lọc ảnh (Scene = reflective, Model = MiDaS)
    React->>API: GET /api/v1/samples?scene_tag=reflective&sort_by=abs_rel_desc
    API->>DB: Query samples + scene_tags + predictions
    DB-->>API: Danh sách samples phù hợp
    API-->>React: JSON danh sách ảnh + metrics tóm tắt

    User->>React: Chọn 1 ảnh mở Image Inspector
    React->>API: GET /api/v1/samples/{sample_id}
    API->>DB: Lấy chi tiết predictions, scene_tags, failure_instances
    API-->>React: JSON đầy đủ + URL ảnh (RGB, Depth, Error, Disagreement)

    User->>React: Click chọn 2 điểm P1(x1,y1) và P2(x2,y2)
    React->>API: POST /api/v1/probe {sample_id, p1, p2}
    API->>NPZ: Đọc depth float16 đã căn chỉnh của từng mô hình tại P1, P2
    API-->>React: Kết quả từng mô hình (P1 gần hơn hay P2 gần hơn + so sánh GT)
    React-->>User: Hiển thị bảng đối chiếu trực quan ngay trên ảnh
```

### Luồng B: Upload ảnh thực tế không có Ground Truth (Live Inference)

```mermaid
sequenceDiagram
    actor User
    participant React as Frontend (React)
    participant API as Backend (FastAPI)
    participant Colab as Colab GPU Worker
    participant CPU as Local ONNX (CPU)
    participant DB as SQLite + Artifacts

    User->>React: Upload ảnh RGB mới + Chọn chế độ (auto)
    React->>API: POST /api/v1/infer (multipart/form-data)
    API->>Colab: Kiểm tra health / Gửi ảnh suy luận (timeout 15s)
    alt Colab Worker sẵn sàng
        Colab-->>API: Depth maps (3 models) + Scene tags + Disagreement map
    else Colab Offline / Timeout
        API->>CPU: Chạy fallback (DAv2-Small + MiDaS-Small ONNX)
        CPU-->>API: Depth maps (2 models) + Disagreement map
    end
    API->>DB: Lưu sample mới (dataset="uploaded") + artifacts
    API-->>React: Trả về SampleDetailResponse (dùng lại giao diện Inspector)
    React-->>User: Hiển thị Depth Comparison + Disagreement Heatmap + Probe 2 điểm
```

---

## 4. Chi tiết 4 Module Lõi (`core/`)

Mọi mã nguồn xử lý AI được đặt trong `core/` trên GitHub để cả **Kaggle/Colab Notebook** và **Backend Local** dùng chung một codebase duy nhất.

### 4.1. `core/depth_engine`
- Thiết kế theo mẫu **Plugin (`BaseDepthModel`)**: mỗi mô hình chỉ cần hiện thực hàm `predict(rgb_image) -> DepthOutput`.
- **Chuẩn hóa chiều sâu:** Thống nhất mọi mô hình về cùng một quy ước trước khi lưu (ví dụ: *relative inverse depth / disparity*, giá trị càng lớn = càng gần; hoặc *relative depth*, giá trị càng lớn = càng xa). Quy ước chung trong hệ thống này: **`normalized_depth` trong khoảng `[0, 1]`, giá trị lớn hơn = gần camera hơn (inverse depth / disparity convention)** để khớp với colormap trực quan (`Inferno`/`Magma`: sáng = gần, tối = xa).
- **Tối ưu dung lượng lưu trữ:** Depth map raw được resize giữ tỉ lệ về cạnh dài tối đa `512px` và nén bằng `np.savez_compressed(..., depth=arr.astype(np.float16))`. Với ~1,771 ảnh × 3 mô hình, tổng dung lượng chỉ khoảng **1.5 – 2.0 GB**.

### 4.2. `core/evaluation`
- **Khi có Dense Ground Truth (`DIODE`):**
  - Căn chỉnh affine (Scale & Shift Alignment) theo phương pháp Least-Squares (từ MiDaS): tìm $(s, t)$ tối ưu trên các pixel hợp lệ (`valid_mask`) sao cho $\hat{d}_{\text{aligned}} = s \cdot \hat{d} + t$ gần $d_{\text{gt}}$ nhất.
  - Tính các metric: `AbsRel`, `RMSE`, `δ1` ($\max(\hat{d}/d, d/\hat{d}) < 1.25$).
- **Khi có Pairwise Ground Truth (`DA-2K`):**
  - Với mỗi cặp điểm $(p_1, p_2)$ có nhãn $y \in \{\text{p1\_closer}, \text{p2\_closer}\}$, kiểm tra thứ tự dự đoán và tính `Pairwise Ordinal Accuracy`.
- **Khi không có Ground Truth (Live Upload):**
  - Chuẩn hóa từng mô hình bằng **Robust Median–MAD normalization**:
    $$\tilde{d} = \frac{d - \text{median}(d)}{\text{MAD}(d) + \epsilon}$$
  - Dùng để tính **Cross-Model Disagreement Map** (độ lệch chuẩn theo từng pixel giữa các mô hình).

### 4.3. `core/scene_analyzer`
- **CLIP Zero-Shot Classifier:** Tính độ tương đồng cosine giữa ảnh và bộ prompt cho 7 nhãn ngữ cảnh:
  `indoor`, `outdoor`, `low_light`, `reflective_transparent`, `thin_structures`, `cluttered`, `sky_open_horizon`.
- **Semantic Segmentation (`SegFormer-B2`):** Trích xuất mặt nạ các lớp quan trọng phục vụ Failure Analysis: `sky`, `window/glass`, `mirror`, `water`, `person`, `car`, `wall`, `floor`.

### 4.4. `core/failure_analyzer`
Tự động phân loại **5 dạng lỗi (Failure Taxonomy)** dựa trên luật kết hợp *(Error Map / Disagreement Map + Edge Map + Semantic Mask)*:

| Mã lỗi (`failure_type`) | Cách phát hiện tự động |
| :--- | :--- |
| `transparent_reflective` | Tỉ lệ pixel lỗi cao nằm bên trong mask `glass/window/mirror/water` vượt ngưỡng $\tau_{\text{mat}}$. |
| `boundary_bleeding` | Lỗi tập trung chủ yếu dọc theo vùng đệm (dilated edge) quanh biên vật thể (Canny/Sobel trên ảnh RGB hoặc GT). |
| `sky_background_collapse` | Vùng mask `sky` có giá trị depth dự đoán bị kéo lại gần bất thường hoặc sai số lớn so với nền xa. |
| `depth_order_inversion` | Đảo ngược thứ tự gần–xa giữa các vùng đối tượng (đo trực tiếp từ cặp điểm DA-2K hoặc lấy mẫu cặp điểm từ GT DIODE). |
| `shadow_texture_illusion` | Vùng có gradient màu/độ sáng mạnh trên bề mặt phẳng (mask `wall`/`floor`) gây ra nhảy bậc độ sâu giả (false depth discontinuity). |

---

## 5. Thiết kế Cơ sở Dữ liệu (SQLite Schema)

```mermaid
erDiagram
    MODELS ||--o{ PREDICTIONS : produces
    SAMPLES ||--o{ PREDICTIONS : has
    SAMPLES ||--o{ SAMPLE_SCENE_TAGS : tagged_with
    SAMPLES ||--o{ FAILURE_INSTANCES : exhibits
    MODELS ||--o{ FAILURE_INSTANCES : commits
    SAMPLES ||--o{ PAIRWISE_ANNOTATIONS : contains

    MODELS {
        text id PK
        text name
        text family
        text output_type
        real avg_latency_ms
        real vram_mb
        integer is_cpu_fallback
    }

    SAMPLES {
        text id PK
        text dataset
        text filename
        integer width
        integer height
        integer has_gt_dense
        integer has_gt_pairwise
        text rgb_path
        text gt_path
        text disagreement_map_path
        real disagreement_score
        text created_at
    }

    SAMPLE_SCENE_TAGS {
        text sample_id FK
        text tag
        real confidence
    }

    PREDICTIONS {
        integer id PK
        text sample_id FK
        text model_id FK
        text depth_npz_path
        text depth_vis_path
        text error_map_path
        real abs_rel
        real delta1
        real rmse
        real pairwise_acc
        real latency_ms
    }

    FAILURE_INSTANCES {
        integer id PK
        text sample_id FK
        text model_id FK
        text failure_type
        text severity
        real affected_area_ratio
        text bbox_json
        text explanation
    }

    PAIRWISE_ANNOTATIONS {
        integer id PK
        text sample_id FK
        real x1
        real y1
        real x2
        real y2
        text closer_point
    }
```

### Câu lệnh khởi tạo SQLite (`schema.sql`)

```sql
CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,                 -- 'dav2_small', 'midas_dpt_hybrid', 'marigold_lcm'
    name TEXT NOT NULL,
    family TEXT NOT NULL,                -- 'discriminative' | 'diffusion'
    output_type TEXT NOT NULL,           -- 'disparity' | 'depth'
    avg_latency_ms REAL,
    vram_mb REAL,
    is_cpu_fallback INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS samples (
    id TEXT PRIMARY KEY,                 -- 'diode_0001', 'da2k_0042', 'upload_20261201_a1b2'
    dataset TEXT NOT NULL,               -- 'diode_indoor' | 'diode_outdoor' | 'da2k' | 'uploaded'
    filename TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    has_gt_dense INTEGER DEFAULT 0,
    has_gt_pairwise INTEGER DEFAULT 0,
    rgb_path TEXT NOT NULL,
    gt_path TEXT,                        -- nullable nếu không có dense GT
    disagreement_map_path TEXT,
    disagreement_score REAL,             -- điểm bất đồng trung bình toàn ảnh
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS sample_scene_tags (
    sample_id TEXT NOT NULL,
    tag TEXT NOT NULL,
    confidence REAL NOT NULL,
    PRIMARY KEY (sample_id, tag),
    FOREIGN KEY (sample_id) REFERENCES samples(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    depth_npz_path TEXT NOT NULL,
    depth_vis_path TEXT NOT NULL,
    error_map_path TEXT,                 -- nullable nếu không có dense GT
    abs_rel REAL,
    delta1 REAL,
    rmse REAL,
    pairwise_acc REAL,
    latency_ms REAL,
    UNIQUE(sample_id, model_id),
    FOREIGN KEY (sample_id) REFERENCES samples(id) ON DELETE CASCADE,
    FOREIGN KEY (model_id) REFERENCES models(id)
);

CREATE TABLE IF NOT EXISTS failure_instances (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    failure_type TEXT NOT NULL,
    severity TEXT NOT NULL,              -- 'low' | 'medium' | 'high'
    affected_area_ratio REAL NOT NULL,
    bbox_json TEXT,                      -- JSON "[x, y, w, h]" chuẩn hóa [0, 1]
    explanation TEXT,
    FOREIGN KEY (sample_id) REFERENCES samples(id) ON DELETE CASCADE,
    FOREIGN KEY (model_id) REFERENCES models(id)
);

CREATE TABLE IF NOT EXISTS pairwise_annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id TEXT NOT NULL,
    x1 REAL NOT NULL,                    -- tọa độ chuẩn hóa [0, 1]
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL,
    closer_point TEXT NOT NULL,          -- 'p1' | 'p2'
    FOREIGN KEY (sample_id) REFERENCES samples(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_samples_dataset ON samples(dataset);
CREATE INDEX IF NOT EXISTS idx_tags_tag ON sample_scene_tags(tag);
CREATE INDEX IF NOT EXISTS idx_failures_type ON failure_instances(failure_type);
CREATE INDEX IF NOT EXISTS idx_predictions_sample ON predictions(sample_id);
```
