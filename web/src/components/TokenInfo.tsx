import { useMemo } from "react";
import { logitsToProbs, rankOf } from "../engine/sampling";
import { useDemo } from "../state/store";

export function TokenInfo() {
  const selected = useDemo((s) => s.selected);
  const id = useDemo((s) => s.ids[s.selected]);
  const ch = useDemo((s) => s.chars[s.selected] ?? "");
  const logits = useDemo((s) => s.logits[s.selected] ?? null);
  const temperature = useDemo((s) => s.temperature);
  const topK = useDemo((s) => s.topK);

  const stat = useMemo(() => {
    if (!logits || selected <= 0 || id === undefined) return null;
    const probs = logitsToProbs(logits, temperature, topK);
    return { prob: probs[id] ?? 0, rank: rankOf(probs, id) };
  }, [logits, selected, id, temperature, topK]);

  const shown = ch === "\n" ? "줄바꿈" : ch === " " ? "공백" : ch || "—";

  return (
    <div className="side-block panel" data-pane="token">
      <div className="h-m" style={{ marginBottom: 12 }}>
        토큰 정보
      </div>
      <div className="token-grid">
        <div>
          <span className="caption">글자</span>
          <strong className="body">{shown}</strong>
        </div>
        <div>
          <span className="caption">id</span>
          <strong className="mono">{id ?? "—"}</strong>
        </div>
        <div>
          <span className="caption">확률</span>
          <strong className="mono">{stat ? `${(stat.prob * 100).toFixed(2)}%` : "—"}</strong>
        </div>
        <div>
          <span className="caption">순위</span>
          <strong className="mono">{stat ? stat.rank : "—"}</strong>
        </div>
      </div>
    </div>
  );
}
