import { useMemo } from "react";
import { logitsToProbs, topN } from "../engine/sampling";
import { useDemo } from "../state/store";

function glyph(itos: string[], id: number): string {
  const tok = itos[id];
  if (!tok || tok === "<unk>") return "□";
  if (tok === "<|endoftext|>") return "¶";
  if (tok === "\n") return "↵";
  if (tok === " ") return "␣";
  return tok;
}

export function ProbBars() {
  const logits = useDemo((s) => s.logits[s.selected] ?? null);
  const selected = useDemo((s) => s.selected);
  const temperature = useDemo((s) => s.temperature);
  const topK = useDemo((s) => s.topK);
  const id = useDemo((s) => s.ids[s.selected]);
  const ch = useDemo((s) => s.chars[s.selected] ?? "");
  const itos = useDemo((s) => s.itos);

  const view = useMemo(() => {
    if (!logits || selected <= 0) return null;
    const probs = logitsToProbs(logits, temperature, topK);
    return { rows: topN(probs, 10) };
  }, [logits, selected, temperature, topK]);

  return (
    <div className="side-block panel" data-pane="prob">
      <div className="h-m" style={{ marginBottom: 12 }}>
        다음 글자 확률
      </div>
      {!view ? (
        <p className="caption" style={{ margin: 0 }}>
          {selected <= 0 ? "첫 글자는 앞 문맥이 없어 확률을 매기지 않는다." : "이 글자의 확률을 계산하고 있다."}
        </p>
      ) : (
        <div className="bars" role="list" aria-label="다음 글자 확률 상위 10개">
          {view.rows.map((row) => {
            const chosen = row.id === id;
            const label = glyph(itos, row.id);
            return (
              <div key={row.id} className={`bar-row${chosen ? " is-chosen" : ""}`} role="listitem">
                <span className="mono">{label}</span>
                <div className="bar-track" aria-hidden="true">
                  <div className="bar-fill" style={{ width: `${Math.max(2, row.prob * 100)}%` }} />
                </div>
                <span className="mono">{(row.prob * 100).toFixed(1)}%</span>
              </div>
            );
          })}
          {view.rows.every((row) => row.id !== id) ? (
            <p className="caption" style={{ margin: "4px 0 0" }}>
              고른 글자 ‘{ch === "\n" ? "줄바꿈" : ch === " " ? "공백" : ch}’는 상위 10개 밖에 있다.
            </p>
          ) : null}
        </div>
      )}
    </div>
  );
}
