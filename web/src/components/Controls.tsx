import { Pause, Play, RotateCcw } from "lucide-react";
import { getRuntime } from "../engine/runtime";
import { useDemo } from "../state/store";
import type { Speed } from "../types";

const SPEEDS: { id: Speed; label: string }[] = [
  { id: "slow", label: "느림" },
  { id: "normal", label: "보통" },
  { id: "fast", label: "빠름" },
  { id: "max", label: "최대" },
];

export function Controls() {
  const phase = useDemo((s) => s.phase);
  const speed = useDemo((s) => s.speed);
  const temperature = useDemo((s) => s.temperature);
  const topK = useDemo((s) => s.topK);
  const seed = useDemo((s) => s.seed);
  const set = useDemo((s) => s.set);
  const busy = phase === "loading" || phase === "error";

  return (
    <div className="controls">
      <button type="button" className="btn primary" disabled={busy || phase === "generating"} onClick={() => getRuntime()?.start()}>
        <Play size={16} strokeWidth={1.5} /> 생성
      </button>
      <button type="button" className="btn" disabled={phase !== "generating"} onClick={() => getRuntime()?.pause()}>
        <Pause size={16} strokeWidth={1.5} /> 멈춤
      </button>
      <button type="button" className="btn" disabled={busy} onClick={() => getRuntime()?.restart()}>
        <RotateCcw size={16} strokeWidth={1.5} /> 다시
      </button>
      <div className="seg" role="group" aria-label="생성 속도">
        {SPEEDS.map((item) => (
          <button key={item.id} type="button" className="label" aria-pressed={speed === item.id} onClick={() => set({ speed: item.id })}>
            {item.label}
          </button>
        ))}
      </div>
      <label className="slider label">
        온도
        <input
          type="range"
          min={0.1}
          max={1.5}
          step={0.05}
          value={temperature}
          aria-valuetext={temperature.toFixed(2)}
          onChange={(event) => set({ temperature: Number(event.target.value) })}
        />
        <span className="mono">{temperature.toFixed(2)}</span>
      </label>
      <label className="slider label">
        top-k
        <input
          type="range"
          min={1}
          max={100}
          step={1}
          value={topK}
          onChange={(event) => set({ topK: Number(event.target.value) })}
        />
        <span className="mono">{topK}</span>
      </label>
      <label className="slider label">
        시드
        <input
          className="mono"
          type="number"
          min={0}
          max={999999}
          value={seed}
          onChange={(event) => set({ seed: Number(event.target.value) || 0 })}
          style={{ width: 88, height: 36, borderRadius: 8, border: "1px solid var(--border-1)", background: "var(--bg-1)", padding: "0 8px" }}
        />
      </label>
    </div>
  );
}
