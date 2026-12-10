export type VocabFile = {
  itos: string[];
  special: { unk: number; eot: number };
};

const EOT = "<|endoftext|>";
const UNK = "<unk>";

export class CharTokenizer {
  readonly stoi: Map<string, number>;

  constructor(readonly itos: string[], readonly unkId: number, readonly eotId: number) {
    this.stoi = new Map(itos.map((ch, i) => [ch, i]));
  }

  static fromJson(data: VocabFile): CharTokenizer {
    return new CharTokenizer(data.itos, data.special.unk, data.special.eot);
  }

  encode(text: string): number[] {
    const ids: number[] = [];
    const parts = text.split(EOT);
    parts.forEach((part, index) => {
      for (const ch of part) {
        if (ch === "\r") continue;
        ids.push(this.stoi.get(ch) ?? this.unkId);
      }
      if (index < parts.length - 1) ids.push(this.eotId);
    });
    return ids;
  }

  decode(ids: number[]): string {
    let out = "";
    for (const id of ids) {
      const tok = this.itos[id];
      if (tok === EOT) out += "\n\n";
      else if (tok === UNK || tok === undefined) out += "□";
      else out += tok;
    }
    return out;
  }
}
