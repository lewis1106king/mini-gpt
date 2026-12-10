import type { LossFile } from "../types";

export function LossChart({ loss }: { loss: LossFile | null }) {
  if (!loss || loss.train.length === 0) {
    return <p className="caption">손실 곡선을 아직 불러오지 못했다.</p>;
  }
  const width = 720;
  const height = 280;
  const pad = { l: 48, r: 16, t: 16, b: 32 };
  const all = [...loss.train.map((p) => p.loss), ...loss.val.map((p) => p.loss)];
  const min = Math.min(...all) - 0.1;
  const max = Math.max(...all) + 0.1;
  const maxIter = Math.max(...loss.train.map((p) => p.iter), ...loss.val.map((p) => p.iter));
  const x = (iter: number) => pad.l + ((width - pad.l - pad.r) * iter) / Math.max(1, maxIter);
  const y = (value: number) => pad.t + ((height - pad.t - pad.b) * (max - value)) / (max - min);
  const path = (points: { iter: number; loss: number }[]) =>
    points.map((p, i) => `${i === 0 ? "M" : "L"}${x(p.iter).toFixed(1)},${y(p.loss).toFixed(1)}`).join(" ");

  return (
    <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="학습 손실과 검증 손실 곡선">
      <line x1={pad.l} y1={pad.t} x2={pad.l} y2={height - pad.b} stroke="var(--border-1)" />
      <line x1={pad.l} y1={height - pad.b} x2={width - pad.r} y2={height - pad.b} stroke="var(--border-1)" />
      <path d={path(loss.train)} fill="none" stroke="var(--text-3)" strokeWidth="1.5" />
      <path d={path(loss.val)} fill="none" stroke="var(--accent)" strokeWidth="2" />
      <text x={pad.l} y={height - 8} fill="var(--text-3)" fontSize="12">
        0
      </text>
      <text x={width - pad.r - 36} y={height - 8} fill="var(--text-3)" fontSize="12">
        {maxIter}
      </text>
      <text x={8} y={pad.t + 8} fill="var(--text-3)" fontSize="12">
        {max.toFixed(1)}
      </text>
      <text x={8} y={height - pad.b} fill="var(--text-3)" fontSize="12">
        {min.toFixed(1)}
      </text>
    </svg>
  );
}
