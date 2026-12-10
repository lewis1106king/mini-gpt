import { getRuntime } from "../engine/runtime";
import { useDemo } from "../state/store";

export function GeneratedText() {
  const chars = useDemo((s) => s.chars);
  const selected = useDemo((s) => s.selected);
  const freshIndex = useDemo((s) => s.freshIndex);
  const phase = useDemo((s) => s.phase);
  const prompt = useDemo((s) => s.prompt);
  const announcement = useDemo((s) => s.announcement);
  const error = useDemo((s) => s.error);

  return (
    <div className="panel paper">
      <div className="caption" style={{ marginBottom: 12 }}>
        생성된 글
      </div>
      {phase === "error" ? (
        <div className="error-box">
          <p className="body" style={{ margin: "0 0 12px" }}>
            {error || "모델을 불러오지 못했다."}
          </p>
          <button type="button" className="btn primary" onClick={() => getRuntime()?.retry()}>
            다시 시도
          </button>
        </div>
      ) : (
        <p className="generated paper-text" aria-label="생성된 글">
          {chars.map((ch, index) => (
            <button
              key={`${index}-${ch}`}
              type="button"
              className={`char${index === selected ? " is-selected" : ""}${index === freshIndex ? " is-fresh" : ""}`}
              style={{ ["--p" as string]: "0.45" }}
              aria-pressed={index === selected}
              aria-label={ch === " " ? "공백" : ch === "\n" ? "줄바꿈" : ch.trim() ? undefined : "빈 글자"}
              onClick={() => getRuntime()?.focus(index)}
            >
              {ch}
            </button>
          ))}
          {phase === "generating" || phase === "loading" ? <span className="caret" aria-hidden="true" /> : null}
          {chars.length === 0 && phase === "loading" ? <span className="muted">{prompt}</span> : null}
        </p>
      )}
      <div className="sr-only" aria-live="polite">
        {announcement}
      </div>
    </div>
  );
}
