import type { ReactNode } from "react";
import { useDemo } from "../state/store";
import type { SideTab } from "../types";

const TABS: { id: SideTab; label: string }[] = [
  { id: "prob", label: "확률" },
  { id: "attn", label: "어텐션" },
  { id: "token", label: "토큰" },
];

export function MobileSheet({ children }: { children: ReactNode }) {
  const tab = useDemo((s) => s.tab);
  const sheetOpen = useDemo((s) => s.sheetOpen);
  const set = useDemo((s) => s.set);

  return (
    <aside className={`side${sheetOpen ? " is-open" : ""}`} data-tab={tab} aria-label="분석">
      <button
        type="button"
        className="sheet-handle"
        aria-expanded={sheetOpen}
        aria-label={sheetOpen ? "분석 패널 접기" : "분석 패널 펼치기"}
        onClick={() => set({ sheetOpen: !sheetOpen })}
      >
        <span />
      </button>
      <div className="mobile-tabs" role="tablist" aria-label="분석 탭">
        {TABS.map((item) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            className="btn"
            aria-selected={tab === item.id}
            onClick={() => set({ tab: item.id })}
          >
            {item.label}
          </button>
        ))}
      </div>
      {children}
    </aside>
  );
}
