export type ModelMeta = {
  name: string;
  n_layer: number;
  n_head: number;
  n_embd: number;
  block_size: number;
  vocab_size: number;
  n_params: number;
  dtype: string;
  onnx_bytes: number;
  fp16_logit_abs_err?: number;
  best_val_loss: number | null;
  seconds: number;
  device: string;
  schedule: "full" | "cpu-short";
  train: {
    batch_size: number;
    max_iters: number;
    dropout: number;
    learning_rate: number;
    min_lr: number;
    warmup_iters: number;
    weight_decay: number;
    seed: number;
    eval_interval: number;
  };
  corpus: {
    works: number;
    rejected?: number;
    train_works: number;
    val_works: number;
    train_chars: number;
    val_chars: number;
    authors: string[];
  };
};

export type LossFile = {
  train: { iter: number; loss: number }[];
  val: { iter: number; loss: number }[];
};

export type SampleFile = {
  iter: number;
  samples: { prompt: string; text: string }[];
}[];

export type SourceWork = {
  title: string;
  author: string;
  death: number;
  chars: number;
  url: string;
  split: string;
};

export type SourcesFile = {
  license: string;
  source: string;
  works: SourceWork[];
};

export type Speed = "slow" | "normal" | "fast" | "max";
export type Phase = "loading" | "ready" | "generating" | "paused" | "done" | "error";
export type SideTab = "prob" | "attn" | "token";
