import { describe, expect, it } from "vitest";
import { CharTokenizer } from "./tokenizer";

const tok = CharTokenizer.fromJson({
  itos: ["<unk>", "<|endoftext|>", "나", "는", " ", "어"],
  special: { unk: 0, eot: 1 },
});

describe("tokenizer", () => {
  it("roundtrips known Korean text", () => {
    const text = "나는 어";
    expect(tok.decode(tok.encode(text))).toBe(text);
  });

  it("maps rare characters to unk and keeps the end token", () => {
    const ids = tok.encode("나X<|endoftext|>는");
    expect(ids).toContain(0);
    expect(ids).toContain(1);
    expect(tok.decode(ids)).toBe("나□\n\n는");
  });
});
