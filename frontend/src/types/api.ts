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

export interface HealthResponse {
  status: 'ok' | 'degraded';
  database: {
    connected: boolean;
    total_samples: number;
  };
  inference_backend: {
    colab_gpu_available: boolean;
    colab_worker_url: string | null;
    cpu_fallback_available: boolean;
    active_mode: 'colab_gpu' | 'cpu_fallback' | 'offline_only';
  };
}

export interface ModelInfo {
  id: string;
  name: string;
  family: 'discriminative' | 'diffusion';
  output_type: 'disparity' | 'depth';
  avg_latency_ms: number;
  vram_mb: number;
  is_cpu_fallback: boolean;
}

export interface ModelsResponse {
  models: ModelInfo[];
}

export interface SceneTagScore {
  tag: SceneTag;
  confidence: number;
}

export interface SampleMetricSummary {
  abs_rel: number | null;
  delta1: number | null;
  pairwise_acc: number | null;
}

export interface SampleListItem {
  id: string;
  dataset: DatasetType;
  filename: string;
  rgb_url: string;
  has_gt_dense: boolean;
  has_gt_pairwise: boolean;
  disagreement_score: number | null;
  scene_tags: SceneTagScore[];
  failure_types: FailureType[];
  metrics_summary: Record<string, SampleMetricSummary>;
}

export interface SampleListResponse {
  items: SampleListItem[];
  pagination: {
    page: number;
    page_size: number;
    total_items: number;
    total_pages: number;
  };
}

export interface SceneAnalyticsItem {
  scene_tag: SceneTag;
  sample_count: number;
  models: Record<string, SampleMetricSummary>;
}

export interface SceneAnalyticsResponse {
  dataset_filter: string;
  scenes: SceneAnalyticsItem[];
}
