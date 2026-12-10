import { Menu, Moon, Sun, X } from "lucide-react";
import { useDemo } from "../state/store";

function GitMark() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M9 19c-4.3 1.4-4.3-2.5-6-3m12 5v-3.9a3.4 3.4 0 0 0-.9-2.6c3.1-.3 6.4-1.5 6.4-6.9a5.4 5.4 0 0 0-1.5-3.7 5 5 0 0 0-.1-3.8S18.7.6 16 2.5a13 13 0 0 0-7 0C6.3.6 5.1 1 5.1 1a5 5 0 0 0-.1 3.8 5.4 5.4 0 0 0-1.5 3.8c0 5.3 3.3 6.5 6.4 6.8a3.4 3.4 0 0 0-.9 2.6V21" />
    </svg>
  );
}

const LINKS = [
  ["demo", "데모"],
  ["record", "학습 기록"],
  ["architecture", "구조 설명"],
  ["data", "데이터"],
  ["process", "만든 과정"],
] as const;

export function TopBar() {
  const theme = useDemo((s) => s.theme);
  const menuOpen = useDemo((s) => s.menuOpen);
  const progress = useDemo((s) => s.progress);
  const phase = useDemo((s) => s.phase);
  const set = useDemo((s) => s.set);

  const toggleTheme = () => {
    const next = theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("mini-gpt-theme", next);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", next === "dark" ? "#08090A" : "#ffffff");
    set({ theme: next });
  };

  return (
    <header className="topbar">
      <div className="topbar-inner">
        <a className="brand" href="#demo">
          <span className="brand-mark" aria-hidden="true" />
          mini·gpt
        </a>
        <nav className="nav" aria-label="섹션">
          {LINKS.map(([id, label]) => (
            <a key={id} href={`#${id}`} className="label">
              {label}
            </a>
          ))}
        </nav>
        <div className="top-actions">
          <button type="button" className="icon-btn" onClick={toggleTheme} aria-label={theme === "light" ? "다크 모드" : "라이트 모드"}>
            {theme === "light" ? <Moon size={18} strokeWidth={1.5} /> : <Sun size={18} strokeWidth={1.5} />}
          </button>
          <a className="icon-btn github" href="https://github.com/lewis1106king/mini-gpt" aria-label="GitHub 저장소">
            <GitMark />
          </a>
          <button
            type="button"
            className="menu-btn"
            aria-expanded={menuOpen}
            aria-label={menuOpen ? "메뉴 닫기" : "메뉴 열기"}
            onClick={() => set({ menuOpen: !menuOpen })}
          >
            {menuOpen ? <X size={18} strokeWidth={1.5} /> : <Menu size={18} strokeWidth={1.5} />}
          </button>
        </div>
      </div>
      {phase === "loading" ? <div className="progress" style={{ width: `${Math.round(progress * 100)}%` }} /> : null}
      {menuOpen ? (
        <div className="menu-panel">
          {LINKS.map(([id, label]) => (
            <a key={id} href={`#${id}`} className="label" onClick={() => set({ menuOpen: false })}>
              {label}
            </a>
          ))}
          <a className="label" href="https://github.com/lewis1106king/mini-gpt">
            GitHub
          </a>
        </div>
      ) : null}
    </header>
  );
}
