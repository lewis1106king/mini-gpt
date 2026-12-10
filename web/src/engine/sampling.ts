/** 온도, top-k, top-p, 시드 난수. 슬라이더를 움직여도 다시 추론하지 않는다. */

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function logitsToProbs(
  logits: ArrayLike<number>,
  temperature: number,
  topK: number,
  topP = 1,
): Float32Array {
  const n = logits.length;
  const temp = Math.max(temperature, 1e-6);
  const scaled = new Float32Array(n);
  let max = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < n; i++) {
    const v = logits[i] / temp;
    scaled[i] = v;
    if (v > max) max = v;
  }
  if (topK > 0 && topK < n) {
    const ranked = Array.from(scaled).sort((a, b) => b - a);
    const threshold = ranked[topK - 1];
    for (let i = 0; i < n; i++) {
      if (scaled[i] < threshold) scaled[i] = Number.NEGATIVE_INFINITY;
    }
  }
  const probs = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = scaled[i] === Number.NEGATIVE_INFINITY ? 0 : Math.exp(scaled[i] - max);
    probs[i] = e;
    sum += e;
  }
  if (topP < 1 && sum > 0) {
    const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]);
    let cum = 0;
    const keep = new Set<number>();
    for (const i of order) {
      keep.add(i);
      cum += probs[i] / sum;
      if (cum >= topP) break;
    }
    sum = 0;
    for (let i = 0; i < n; i++) {
      if (!keep.has(i)) probs[i] = 0;
      sum += probs[i];
    }
  }
  const denom = sum || 1;
  for (let i = 0; i < n; i++) probs[i] /= denom;
  return probs;
}

export function sampleFromProbs(probs: ArrayLike<number>, rand: () => number): number {
  const r = rand();
  let cum = 0;
  for (let i = 0; i < probs.length; i++) {
    cum += probs[i];
    if (r <= cum) return i;
  }
  return probs.length - 1;
}

export function topN(probs: ArrayLike<number>, n: number): { id: number; prob: number }[] {
  return [...Array(probs.length).keys()]
    .sort((a, b) => probs[b] - probs[a] || a - b)
    .slice(0, n)
    .map((id) => ({ id, prob: probs[id] }));
}

export function rankOf(probs: ArrayLike<number>, id: number): number {
  const p = probs[id] ?? 0;
  let rank = 1;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] > p) rank += 1;
  }
  return rank;
}

export function argmax(probs: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[best]) best = i;
  }
  return best;
}
