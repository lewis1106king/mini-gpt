import { describe, expect, it } from "vitest";
import { argmax, logitsToProbs, mulberry32, rankOf, sampleFromProbs, topN } from "./sampling";

const logits = Float32Array.from([0.2, 3.5, 1.1, -0.4, 2.2]);

describe("sampling", () => {
  it("picks the max when temperature is near zero", () => {
    const probs = logitsToProbs(logits, 0.05, 0);
    expect(argmax(probs)).toBe(1);
    const rng = mulberry32(7);
    for (let i = 0; i < 15; i++) {
      expect(sampleFromProbs(probs, rng)).toBe(1);
    }
  });

  it("top-k keeps only the largest logits", () => {
    const probs = logitsToProbs(logits, 1, 2);
    const alive = [...probs].filter((p) => p > 1e-8);
    expect(alive).toHaveLength(2);
    expect(probs[1]).toBeGreaterThan(0);
    expect(probs[4]).toBeGreaterThan(0);
    expect(probs[2]).toBe(0);
    expect(topN(probs, 2).map((row) => row.id)).toEqual([1, 4]);
  });

  it("reproduces a sequence from the same seed", () => {
    const probs = logitsToProbs(logits, 0.9, 5);
    const draw = (seed: number) => {
      const rng = mulberry32(seed);
      return Array.from({ length: 12 }, () => sampleFromProbs(probs, rng));
    };
    expect(draw(1337)).toEqual(draw(1337));
    expect(draw(1337)).not.toEqual(draw(99));
  });

  it("ranks the chosen id", () => {
    const probs = logitsToProbs(logits, 1, 0);
    expect(rankOf(probs, 1)).toBe(1);
    expect(rankOf(probs, 4)).toBe(2);
  });
});
