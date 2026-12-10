import { getRuntime } from "../engine/runtime";
import { useDemo } from "../state/store";

export function PromptInput() {
  const draft = useDemo((s) => s.draft);
  const set = useDemo((s) => s.set);
  const phase = useDemo((s) => s.phase);

  return (
    <label className="field">
      <span className="label">프롬프트</span>
      <textarea
        value={draft}
        maxLength={200}
        disabled={phase === "loading"}
        aria-label="프롬프트"
        onChange={(event) => set({ draft: event.target.value })}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            getRuntime()?.restart();
          }
        }}
      />
    </label>
  );
}
