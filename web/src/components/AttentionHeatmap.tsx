import { useEffect, useMemo, useRef, useState } from "react";
import { useDemo } from "../state/store";

const STOPS = ["--heat-0", "--heat-1", "--heat-2", "--heat-3", "--heat-4", "--heat-5"] as const;

function readStops(): [number, number, number][] {
  const style = getComputedStyle(document.documentElement);
  return STOPS.map((name) => {
    const hex = style.getPropertyValue(name).trim().replace("#", "");
    const n = Number.parseInt(hex, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  });
}

function colorAt(stops: [number, number, number][], t: number): [number, number, number, number] {
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
    255,
  ];
}

export function AttentionHeatmap() {
  const attention = useDemo((s) => s.attention);
  const attnT = useDemo((s) => s.attnT);
  const layer = useDemo((s) => s.layer);
  const head = useDemo((s) => s.head);
  const meta = useDemo((s) => s.meta);
  const theme = useDemo((s) => s.theme);
  const showAll = useDemo((s) => s.showAllAttn);
  const set = useDemo((s) => s.set);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [cursor, setCursor] = useState({ row: 0, col: 0 });
  const [hover, setHover] = useState("");
  const nLayer = meta?.n_layer ?? 6;
  const nHead = meta?.n_head ?? 6;

  const matrix = useMemo(() => {
    if (!attention || !attention[layer] || attnT <= 0) return null;
    const full = attnT;
    const limit = showAll || full <= 64 || window.innerWidth >= 768 ? full : Math.min(full, 64);
    const start = full - limit;
    const slice = new Float32Array(limit * limit);
    const src = attention[layer];
    const heads = nHead;
    for (let q = 0; q < limit; q++) {
      for (let k = 0; k < limit; k++) {
        const qi = q + start;
        const ki = k + start;
        slice[q * limit + k] = src[((head * full + qi) * full) + ki];
      }
    }
    return { slice, limit, start, heads };
  }, [attention, attnT, layer, head, nHead, showAll]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !matrix) return;
    const stops = readStops();
    const { slice, limit } = matrix;
    let max = 1e-8;
    for (let i = 0; i < slice.length; i++) if (slice[i] > max) max = slice[i];
    const off = document.createElement("canvas");
    off.width = limit;
    off.height = limit;
    const octx = off.getContext("2d");
    if (!octx) return;
    const img = octx.createImageData(limit, limit);
    for (let i = 0; i < slice.length; i++) {
      const [r, g, b, a] = colorAt(stops, Math.pow(slice[i] / max, 0.55));
      const p = i * 4;
      img.data[p] = r;
      img.data[p + 1] = g;
      img.data[p + 2] = b;
      img.data[p + 3] = a;
    }
    octx.putImageData(img, 0, 0);
    const width = canvas.clientWidth || 280;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(width * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
    const cell = canvas.width / limit;
    const row = Math.min(cursor.row, limit - 1);
    const col = Math.min(cursor.col, limit - 1);
    ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--accent").trim();
    ctx.lineWidth = Math.max(1, dpr);
    ctx.strokeRect(col * cell, row * cell, cell, cell);
  }, [matrix, cursor, theme]);

  const onPointer = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!matrix) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const col = Math.min(matrix.limit - 1, Math.max(0, Math.floor(((event.clientX - rect.left) / rect.width) * matrix.limit)));
    const row = Math.min(matrix.limit - 1, Math.max(0, Math.floor(((event.clientY - rect.top) / rect.height) * matrix.limit)));
    setCursor({ row, col });
    const value = matrix.slice[row * matrix.limit + col];
    setHover(`행 ${row + matrix.start + 1}, 열 ${col + matrix.start + 1}, ${value.toFixed(3)}`);
  };

  const onKey = (event: React.KeyboardEvent<HTMLCanvasElement>) => {
    if (!matrix) return;
    const move: Record<string, [number, number]> = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    };
    const delta = move[event.key];
    if (!delta) return;
    event.preventDefault();
    const row = Math.min(matrix.limit - 1, Math.max(0, cursor.row + delta[0]));
    const col = Math.min(matrix.limit - 1, Math.max(0, cursor.col + delta[1]));
    setCursor({ row, col });
    const value = matrix.slice[row * matrix.limit + col];
    setHover(`행 ${row + matrix.start + 1}, 열 ${col + matrix.start + 1}, ${value.toFixed(3)}`);
  };

  return (
    <div className="side-block panel" data-pane="attn">
      <div className="head-row">
        <div className="h-m">어텐션</div>
        <div className="selects">
          <label className="caption">
            레이어
            <select className="select" aria-label="레이어" value={layer} onChange={(event) => set({ layer: Number(event.target.value) })}>
              {Array.from({ length: nLayer }, (_, i) => (
                <option key={i} value={i}>
                  {i + 1}
                </option>
              ))}
            </select>
          </label>
          <label className="caption">
            헤드
            <select className="select" aria-label="헤드" value={head} onChange={(event) => set({ head: Number(event.target.value) })}>
              {Array.from({ length: nHead }, (_, i) => (
                <option key={i} value={i}>
                  {i + 1}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>
      {matrix ? (
        <div className="heat-wrap">
          <canvas
            ref={canvasRef}
            role="application"
            tabIndex={0}
            aria-label="어텐션 히트맵. 방향키로 칸을 움직인다."
            onPointerMove={onPointer}
            onPointerDown={onPointer}
            onKeyDown={onKey}
          />
          <p className="caption" style={{ margin: "8px 0 0" }} aria-live="polite">
            {hover || "칸을 가리키면 값이 나온다. 아래쪽 행이 방금 고른 글자다."}
          </p>
          {attnT > 64 ? (
            <button type="button" className="btn" style={{ marginTop: 8 }} onClick={() => set({ showAllAttn: !showAll })}>
              {showAll ? "최근 64글자" : "전체 보기"}
            </button>
          ) : null}
        </div>
      ) : (
        <p className="caption" style={{ margin: 0 }}>
          글자가 정해지면 레이어와 헤드의 히트맵이 여기 나타난다.
        </p>
      )}
    </div>
  );
}
