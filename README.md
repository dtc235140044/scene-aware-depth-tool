# A Scene-Aware Relative Depth Comparison Tool with Failure Analysis

> **Hướng đề tài:** H02 – Hệ thống AI và ứng dụng

Công cụ tương tác hỗ trợ so sánh nhiều mô hình ước lượng độ sâu tương đối (*Monocular Relative Depth Estimation*) theo ngữ cảnh (*Scene-Aware*) và tự động phát hiện, phân loại lỗi (*Failure Analysis*).

## Cấu trúc dự án

```text
.
├── docs/                  # Tài liệu kiến trúc (architecture.md) & API Contract (api_contract.md)
├── core/                  # Code AI dùng chung cho Kaggle/Colab và Backend Local
│   ├── depth_engine/      # Wrapper cho Depth Anything V2, MiDaS v3.1, Marigold-LCM
│   ├── evaluation/        # Scale-Shift Alignment & Metrics (AbsRel, δ1, Pairwise Acc)
│   ├── scene_analyzer/    # CLIP Zero-Shot + SegFormer
│   └── failure_analyzer/  # Error/Disagreement Map & Failure Taxonomy
├── backend/               # FastAPI server + SQLite
├── frontend/              # React + Vite + TypeScript + TailwindCSS
├── notebooks/             # Notebook chạy batch / smoke test trên Kaggle & Colab T4
├── scripts/               # Script tiện ích (tải dữ liệu, pre-compute, export DB)
└── tests/                 # Unit tests
```

## Chạy nhanh trên máy Local (Development)

### 1. Khởi động Backend (FastAPI)
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Mở Swagger Docs tại: `http://localhost:8000/docs`

### 2. Khởi động Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Mở ứng dụng tại: `http://localhost:5173`
