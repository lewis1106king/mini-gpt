export type Runtime = {
  start: () => void;
  pause: () => void;
  restart: () => void;
  focus: (index: number) => void;
  retry: () => void;
};

let runtime: Runtime | null = null;

export function setRuntime(next: Runtime | null) {
  runtime = next;
}

export function getRuntime(): Runtime | null {
  return runtime;
}
