import { create } from "zustand";
import type { ModelMeta, Phase, SideTab, Speed } from "../types";

export type DemoState = {
  theme: "light" | "dark";
  menuOpen: boolean;
  phase: Phase;
  progress: number;
  error: string;
  prompt: string;
  draft: string;
  ids: number[];
  chars: string[];
  logits: Array<Float32Array | null>;
  freshIndex: number;
  selected: number;
  temperature: number;
  topK: number;
  speed: Speed;
  seed: number;
  maxNew: number;
  generated: number;
  layer: number;
  head: number;
  tab: SideTab;
  sheetOpen: boolean;
  showAllAttn: boolean;
  attention: Float32Array[] | null;
  attnT: number;
  attnFor: number;
  charsPerSec: number | null;
  announcement: string;
  itos: string[];
  meta: ModelMeta | null;
  set: (partial: Partial<DemoState>) => void;
};

const stored = typeof localStorage === "undefined" ? null : localStorage.getItem("mini-gpt-theme");

export const useDemo = create<DemoState>((set) => ({
  theme: stored === "dark" ? "dark" : "light",
  menuOpen: false,
  phase: "loading",
  progress: 0,
  error: "",
  prompt: "나는 어릴 적에",
  draft: "나는 어릴 적에",
  ids: [],
  chars: [],
  logits: [],
  freshIndex: -1,
  selected: 0,
  temperature: 0.8,
  topK: 40,
  speed: "normal",
  seed: 1337,
  maxNew: 200,
  generated: 0,
  layer: 0,
  head: 0,
  tab: "prob",
  sheetOpen: false,
  showAllAttn: false,
  attention: null,
  attnT: 0,
  attnFor: -1,
  charsPerSec: null,
  announcement: "",
  itos: [],
  meta: null,
  set: (partial) => set(partial),
}));
