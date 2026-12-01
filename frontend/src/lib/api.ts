import type {
  HealthResponse,
  ModelsResponse,
  SampleListResponse,
  SceneAnalyticsResponse,
} from '../types/api';

const API_BASE = '/api/v1';

async function fetchJson<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => fetchJson<HealthResponse>('/health'),
  getModels: () => fetchJson<ModelsResponse>('/models'),
  getSamples: (params?: { scene_tag?: string; failure_type?: string }) => {
    const qs = new URLSearchParams();
    if (params?.scene_tag) qs.set('scene_tag', params.scene_tag);
    if (params?.failure_type) qs.set('failure_type', params.failure_type);
    const query = qs.toString() ? `?${qs.toString()}` : '';
    return fetchJson<SampleListResponse>(`/samples${query}`);
  },
  getSceneAnalytics: () => fetchJson<SceneAnalyticsResponse>('/analytics/by-scene'),
};
