import { getRuntime } from "../engine/runtime";
import { useDemo } from "../state/store";

export function StepScrubber() {
  const chars = useDemo((s) => s.chars);
  const selected = useDemo((s) => s.selected);
  const generated = useDemo((s) => s.generated);
  const maxNew = useDemo((s) => s.maxNew);
  const charsPerSec = useDemo((s) => s.charsPerSec);
  const max = Math.max(0, chars.length - 1);

  return (
    <div className="scrubber">
      <label className="label" htmlFor="scrubber" style={{ flex: 1, display: "flex", gap: 12, alignItems: "center" }}>
        <span className="sr-only">생성 시점</span>
        <input
          id="scrubber"
          type="range"
          min={0}
          max={max}
          step={1}
          value={Math.min(selected, max)}
          disabled={chars.length === 0}
          onChange={(event) => getRuntime()?.focus(Number(event.target.value))}
        />
      </label>
      <span className="mono">
        {generated} / {maxNew}
      </span>
      {charsPerSec ? <span className="caption">{charsPerSec.toFixed(1)}자/초</span> : null}
    </div>
  );
}
