import { useEffect } from "react";
import { loadSession, forward, type ForwardOut } from "../engine/session";
import { mulberry32, sampleFromProbs, logitsToProbs } from "../engine/sampling";
import { CharTokenizer, type VocabFile } from "../engine/tokenizer";
import { setRuntime } from "../engine/runtime";
import { useDemo } from "../state/store";
import type { ModelMeta, Speed } from "../types";
import type { InferenceSession } from "onnxruntime-web";

const SPEED_MS: Record<Speed, number> = {
  slow: 500,
  normal: 1000 / 6,
  fast: 1000 / 15,
  max: 0,
};

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

function asset(path: string) {
  return `${import.meta.env.BASE_URL}${path}`;
}

export function useGeneration() {
  useEffect(() => {
    const tokBox: { tok: CharTokenizer | null } = { tok: null };
    const sessionBox: { session: InferenceSession | null } = { session: null };
    let loop = 0;
    let ids: number[] = [];
    let rng = mulberry32(useDemo.getState().seed);
    let sentence = "";
    let cancelled = false;
    let queue: Promise<unknown> = Promise.resolve();
    let focusBusy = false;
    let focusPending: number | null = null;

    const applyTheme = (theme: "light" | "dark") => {
      document.documentElement.dataset.theme = theme;
      localStorage.setItem("mini-gpt-theme", theme);
      const meta = document.querySelector('meta[name="theme-color"]');
      if (meta) meta.setAttribute("content", theme === "dark" ? "#08090A" : "#ffffff");
    };
    applyTheme(useDemo.getState().theme);

    function resetSequence(prompt: string) {
      const tok = tokBox.tok;
      if (!tok) return;
      ids = tok.encode(prompt);
      if (ids.length === 0) ids = [tok.unkId];
      const chars = ids.map((id) => tok.decode([id]));
      sentence = "";
      useDemo.getState().set({
        prompt,
        ids: [...ids],
        chars,
        logits: ids.map(() => null),
        generated: 0,
        selected: Math.max(0, ids.length - 1),
        freshIndex: -1,
        attention: null,
        attnFor: -1,
        attnT: 0,
        charsPerSec: null,
        announcement: "",
      });
    }

    function predict(prefix: number[]): Promise<ForwardOut> {
      const job = queue.then(async () => {
        const session = sessionBox.session;
        const block = useDemo.getState().meta?.block_size ?? 256;
        if (!session) throw new Error("모델이 없다");
        return forward(session, prefix.slice(-block));
      });
      queue = job.then(
        () => undefined,
        () => undefined,
      );
      return job;
    }

    async function focus(index: number) {
      const state = useDemo.getState();
      if (state.phase === "generating") {
        loop += 1;
        useDemo.getState().set({ phase: "paused" });
      }
      useDemo.getState().set({ selected: index, freshIndex: -1 });
      focusPending = index;
      if (focusBusy) return;
      focusBusy = true;
      try {
        while (focusPending !== null && !cancelled) {
          const target = focusPending;
          focusPending = null;
          if (target <= 0 || !sessionBox.session) {
            useDemo.getState().set({ attention: null, attnFor: target, attnT: 0 });
            continue;
          }
          const out = await predict(ids.slice(0, target));
          if (cancelled || useDemo.getState().selected !== target) continue;
          const logits = useDemo.getState().logits.slice();
          if (!logits[target]) logits[target] = out.last;
          useDemo.getState().set({
            logits,
            attention: out.attns,
            attnT: out.t,
            attnFor: target,
          });
        }
      } catch {
        /* 히트맵만 비운다. 글은 그대로 둔다. */
      } finally {
        focusBusy = false;
        if (focusPending !== null && !cancelled) {
          const next = focusPending;
          void focus(next);
        }
      }
    }

    async function run(token: number) {
      const t0 = performance.now();
      let produced = 0;
      while (!cancelled && token === loop) {
        const state = useDemo.getState();
        if (state.phase !== "generating") return;
        if (state.generated >= state.maxNew) {
          useDemo.getState().set({ phase: "done" });
          return;
        }
        const stepStarted = performance.now();
        let out: ForwardOut;
        try {
          out = await predict(ids);
        } catch (error) {
          useDemo.getState().set({
            phase: "error",
            error: error instanceof Error ? error.message : "생성에 실패했다",
          });
          return;
        }
        if (token !== loop) return;
        const live = useDemo.getState();
        const probs = logitsToProbs(out.last, live.temperature, live.topK);
        const id = sampleFromProbs(probs, rng);
        const ch = tokBox.tok?.decode([id]) ?? "";
        ids = [...ids, id];
        produced += 1;
        sentence += ch;
        let announcement = live.announcement;
        if (/[.!?…\n]/.test(ch) || sentence.length >= 40) {
          announcement = sentence.trim();
          sentence = "";
        }
        const logits = [...live.logits, out.last];
        useDemo.getState().set({
          ids: [...ids],
          chars: [...live.chars, ch],
          logits,
          generated: live.generated + 1,
          selected: ids.length - 1,
          freshIndex: ids.length - 1,
          attention: out.attns,
          attnT: out.t,
          attnFor: ids.length - 1,
          charsPerSec: produced / Math.max((performance.now() - t0) / 1000, 0.05),
          announcement,
        });
        const gap = SPEED_MS[useDemo.getState().speed];
        const wait = gap - (performance.now() - stepStarted);
        if (wait > 0) await sleep(wait);
      }
    }

    function start() {
      const state = useDemo.getState();
      if (!sessionBox.session || state.phase === "loading" || state.phase === "error") return;
      if (state.generated >= state.maxNew) return;
      loop += 1;
      const token = loop;
      useDemo.getState().set({ phase: "generating" });
      void run(token);
    }

    function pause() {
      loop += 1;
      const phase = useDemo.getState().phase;
      if (phase === "generating") useDemo.getState().set({ phase: "paused" });
    }

    function restart() {
      if (!tokBox.tok || !sessionBox.session) return;
      loop += 1;
      const token = loop;
      const draft = useDemo.getState().draft;
      rng = mulberry32(useDemo.getState().seed);
      resetSequence(draft);
      useDemo.getState().set({ phase: "generating" });
      void run(token);
    }

    async function boot() {
      try {
        useDemo.getState().set({ phase: "loading", progress: 0.02, error: "" });
        const [vocabRes, metaRes] = await Promise.all([
          fetch(asset("models/vocab.json")),
          fetch(asset("models/meta.json")),
        ]);
        if (!vocabRes.ok || !metaRes.ok) throw new Error("모델 파일을 찾지 못했다");
        const vocab = (await vocabRes.json()) as VocabFile;
        const meta = (await metaRes.json()) as ModelMeta;
        tokBox.tok = CharTokenizer.fromJson(vocab);
        useDemo.getState().set({ meta, itos: vocab.itos, progress: 0.08 });
        sessionBox.session = await loadSession((ratio) => {
          useDemo.getState().set({ progress: 0.08 + ratio * 0.9 });
        });
        if (cancelled) return;
        rng = mulberry32(useDemo.getState().seed);
        resetSequence(useDemo.getState().prompt);
        useDemo.getState().set({ phase: "generating", progress: 1 });
        loop += 1;
        void run(loop);
      } catch (error) {
        if (cancelled) return;
        useDemo.getState().set({
          phase: "error",
          error: error instanceof Error ? error.message : "모델을 불러오지 못했다",
        });
      }
    }

    setRuntime({ start, pause, restart, focus, retry: () => void boot() });
    void boot();
    return () => {
      cancelled = true;
      loop += 1;
      setRuntime(null);
    };
  }, []);
}
