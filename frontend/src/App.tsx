import { useEffect, useState } from 'react';
import { api } from './lib/api';
import type {
  HealthResponse,
  ModelInfo,
  SampleListItem,
  SceneAnalyticsItem,
} from './types/api';

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [samples, setSamples] = useState<SampleListItem[]>([]);
  const [scenes, setScenes] = useState<SceneAnalyticsItem[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([
      api.getHealth(),
      api.getModels(),
      api.getSamples(),
      api.getSceneAnalytics(),
    ])
      .then(([h, m, s, a]) => {
        setHealth(h);
        setModels(m.models);
        setSamples(s.items);
        setScenes(a.scenes);
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : 'Không thể kết nối Backend');
      })
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/70 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-white">
              Scene-Aware Relative Depth Comparison Tool
            </h1>
            <p className="text-xs text-slate-400">
              H02 – Hệ thống AI và ứng dụng · Week 1 Day 4 (React ↔ FastAPI Skeleton)
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 font-medium ${
                health?.status === 'ok'
                  ? 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30'
                  : 'bg-rose-500/15 text-rose-300 ring-1 ring-rose-500/30'
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  health?.status === 'ok' ? 'bg-emerald-400' : 'bg-rose-400'
                }`}
              />
              {health
                ? `API Online · Mode: ${health.inference_backend.active_mode}`
                : 'API Offline'}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-8 px-6 py-8">
        {loading && (
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-6 text-sm text-slate-400">
            Đang kết nối tới FastAPI Backend...
          </div>
        )}

        {error && (
          <div className="rounded-xl border border-rose-500/30 bg-rose-950/40 p-4 text-sm text-rose-200">
            Lỗi kết nối Backend: <span className="font-mono">{error}</span>. Hãy chắc
            chắn FastAPI đang chạy tại <code className="font-mono">localhost:8000</code>.
          </div>
        )}

        {!loading && !error && (
          <>
            {/* Models Overview */}
            <section className="space-y-3">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
                1. Registered Depth Models ({models.length})
              </h2>
              <div className="grid gap-4 md:grid-cols-3">
                {models.map((m) => (
                  <div
                    key={m.id}
                    className="rounded-xl border border-slate-800 bg-slate-900 p-4"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-medium text-white">{m.name}</span>
                      <span className="rounded bg-slate-800 px-2 py-0.5 text-xs text-sky-300">
                        {m.family}
                      </span>
                    </div>
                    <div className="mt-3 grid grid-cols-2 gap-2 text-xs text-slate-400">
                      <div>Latency: {m.avg_latency_ms} ms</div>
                      <div>VRAM: {m.vram_mb} MB</div>
                      <div>Output: {m.output_type}</div>
                      <div>CPU Fallback: {m.is_cpu_fallback ? 'Yes' : 'No'}</div>
                    </div>
                  </div>
                ))}
              </div>
            </section>

            {/* Scene-Aware Performance Matrix */}
            <section className="space-y-3">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
                2. Scene-Aware Performance Preview (Mock Data · AbsRel ↓)
              </h2>
              <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900">
                <table className="w-full text-left text-sm">
                  <thead className="border-b border-slate-800 bg-slate-900/80 text-xs uppercase text-slate-400">
                    <tr>
                      <th className="px-4 py-3">Scene Tag</th>
                      <th className="px-4 py-3">Samples</th>
                      {models.map((m) => (
                        <th key={m.id} className="px-4 py-3">
                          {m.id}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {scenes.map((row) => (
                      <tr key={row.scene_tag} className="hover:bg-slate-800/40">
                        <td className="px-4 py-3 font-mono text-xs text-amber-300">
                          {row.scene_tag}
                        </td>
                        <td className="px-4 py-3 text-slate-300">{row.sample_count}</td>
                        {models.map((m) => {
                          const metric = row.models[m.id];
                          return (
                            <td key={m.id} className="px-4 py-3 font-mono text-xs">
                              {metric?.abs_rel != null
                                ? `${metric.abs_rel.toFixed(3)} (δ1: ${metric.delta1?.toFixed(2)})`
                                : '—'}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            {/* Mock Samples */}
            <section className="space-y-3">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
                3. Sample Explorer Preview ({samples.length} mock items)
              </h2>
              <div className="grid gap-4 md:grid-cols-2">
                {samples.map((s) => (
                  <div
                    key={s.id}
                    className="rounded-xl border border-slate-800 bg-slate-900 p-4"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-sm font-medium text-white">
                        {s.id}
                      </span>
                      <span className="rounded bg-indigo-500/20 px-2 py-0.5 text-xs text-indigo-300">
                        {s.dataset}
                      </span>
                    </div>
                    <p className="mt-1 text-xs text-slate-400">{s.filename}</p>
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {s.scene_tags.map((t) => (
                        <span
                          key={t.tag}
                          className="rounded-full bg-slate-800 px-2.5 py-0.5 text-xs text-slate-300"
                        >
                          {t.tag} ({Math.round(t.confidence * 100)}%)
                        </span>
                      ))}
                    </div>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {s.failure_types.map((f) => (
                        <span
                          key={f}
                          className="rounded-full bg-rose-500/15 px-2.5 py-0.5 text-xs text-rose-300"
                        >
                          ⚠ {f}
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </section>
          </>
        )}
      </main>
    </div>
  );
}
