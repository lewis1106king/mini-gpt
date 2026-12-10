"""학습 루프.

로그(log.csv), 체크포인트별 생성(samples.json), 검증 손실이 가장 낮은 가중치를 남긴다.
GPU가 있으면 bf16 autocast를 쓰고, 없으면 fp32로 돈다.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from minigpt.model import GPT, GPTConfig
from minigpt.tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ["나는 어릴 적에", "그 무렵 ", "어느 날 "]


def load_config(path: str) -> SimpleNamespace:
    import runpy

    data = runpy.run_path(str(ROOT / path if not Path(path).is_absolute() else path))
    return SimpleNamespace(**{k: v for k, v in data.items() if not k.startswith("_")})


def cosine_lr(it: int, cfg: SimpleNamespace) -> float:
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / max(1, cfg.warmup_iters)
    if it >= cfg.max_iters:
        return cfg.min_lr
    ratio = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: str):
    ix = torch.randint(0, data.size(0) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg, device, amp):
    model.eval()
    out = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(cfg.eval_batches):
            x, y = get_batch(data, cfg.batch_size, cfg.block_size, device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=amp):
                _, loss, _ = model(x, targets=y, use_sdpa=True)
            losses.append(loss.item())
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


@torch.no_grad()
def write_samples(model, tokenizer: CharTokenizer, cfg, device, iteration: int, dest: list):
    model.eval()
    rows = []
    for prompt in PROMPTS:
        ids = tokenizer.encode(prompt)
        if not ids:
            ids = [tokenizer.unk_id]
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        g = torch.Generator(device=device)
        g.manual_seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        out = model.generate(idx, max_new_tokens=cfg.sample_tokens, temperature=0.8, top_k=40)
        text = tokenizer.decode(out[0].tolist())
        rows.append({"prompt": prompt, "text": text})
    dest.append({"iter": iteration, "samples": rows})
    model.train()


def configure_optimizers(model: GPT, weight_decay: float, lr: float, betas):
    decay, nodecay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and not name.endswith("bias"):
            decay.append(param)
        else:
            nodecay.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": nodecay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def main() -> None:
    parser = argparse.ArgumentParser(description="미니 GPT 학습")
    parser.add_argument("--config", default="configs/small_char.py")
    parser.add_argument("--resume", default="", help="이어서 학습할 ckpt_best.pt")
    args = parser.parse_args()
    cfg = load_config(args.config)

    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    threads = int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1))
    torch.set_num_threads(max(1, threads))
    if device == "cuda":
        amp = bool(getattr(cfg, "bf16", True)) and torch.cuda.is_bf16_supported()
    else:
        # AVX-512 BF16에서 fp32보다 빠르다. 없는 CPU는 configs에서 bf16=False.
        amp = bool(getattr(cfg, "bf16", False))

    train_path = ROOT / cfg.train_path
    val_path = ROOT / cfg.val_path
    if not train_path.exists():
        raise SystemExit(f"{train_path} 가 없다. python data/download.py && python data/prepare.py")

    text = train_path.read_text(encoding="utf-8")
    tokenizer = CharTokenizer.build(text, vocab_size=cfg.vocab_size, min_count=cfg.min_count)
    train_ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    val_ids = torch.tensor(tokenizer.encode(val_path.read_text(encoding="utf-8")), dtype=torch.long)
    if train_ids.numel() < cfg.block_size + 2 or val_ids.numel() < cfg.block_size + 2:
        raise SystemExit("코퍼스가 block_size보다 짧다")

    model_cfg = GPTConfig(
        vocab_size=len(tokenizer),
        block_size=cfg.block_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        dropout=cfg.dropout,
    )
    model = GPT(model_cfg).to(device)
    optimizer = configure_optimizers(model, cfg.weight_decay, cfg.learning_rate, (cfg.beta1, cfg.beta2))

    out_dir = ROOT / cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(out_dir / "vocab.json")

    start_iter = 0
    best_val = float("inf")
    if args.resume:
        resumed = torch.load(ROOT / args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resumed["model"])
        start_iter = int(resumed["iter"])
        best_val = float(resumed.get("val_loss", best_val))
        print(f"resume iter {start_iter} best val {best_val:.4f}", flush=True)

    log_path = out_dir / "log.csv"
    if start_iter == 0 or not log_path.exists():
        with log_path.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow(["iter", "train_loss", "val_loss", "lr", "seconds"])

    samples_path = out_dir / "samples.json"
    samples: list[dict] = []
    if start_iter and samples_path.exists():
        samples = json.loads(samples_path.read_text(encoding="utf-8"))
    stale = 0
    started = time.time()
    running_loss = 0.0
    running_n = 0
    print(
        f"device {device} amp {amp} threads {torch.get_num_threads()} params {model.num_parameters():,} vocab {len(tokenizer)} tokens {train_ids.numel():,}",
        flush=True,
    )

    if start_iter == 0 and 0 in set(cfg.sample_iters):
        write_samples(model, tokenizer, cfg, device, 0, samples)

    for it in range(start_iter, cfg.max_iters):
        lr = cosine_lr(it, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_ids, cfg.batch_size, cfg.block_size, device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=amp):
            _, loss, _ = model(x, targets=y, use_sdpa=True)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        running_loss += loss.item()
        running_n += 1

        step = it + 1
        did_eval = step % cfg.eval_interval == 0 or step == cfg.max_iters
        if step % cfg.log_interval == 0 or did_eval:
            train_loss = running_loss / max(1, running_n)
            val_loss = ""
            if did_eval:
                losses = estimate_loss(model, train_ids, val_ids, cfg, device, amp)
                train_loss = losses["train"]
                val_loss = losses["val"]
                print(f"iter {step} train {train_loss:.4f} val {val_loss:.4f} lr {lr:.6f}", flush=True)
                if val_loss < best_val:
                    best_val = val_loss
                    stale = 0
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "config": model_cfg.__dict__,
                            "iter": step,
                            "val_loss": val_loss,
                            "train_loss": train_loss,
                        },
                        out_dir / "ckpt_best.pt",
                    )
                else:
                    stale += 1
            else:
                print(f"iter {step} train {train_loss:.4f} lr {lr:.6f}", flush=True)
            with log_path.open("a", encoding="utf-8", newline="") as handle:
                csv.writer(handle).writerow([step, f"{train_loss:.6f}", val_loss if val_loss == "" else f"{val_loss:.6f}", f"{lr:.8f}", f"{time.time() - started:.1f}"])
            running_loss = 0.0
            running_n = 0
            if step in set(cfg.sample_iters) or step == cfg.max_iters:
                write_samples(model, tokenizer, cfg, device, step, samples)
                (out_dir / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
            if did_eval and cfg.patience and stale >= cfg.patience:
                print(f"early stop at {step}, best val {best_val:.4f}")
                break

    (out_dir / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "n_params": model.num_parameters(),
        "vocab_size": len(tokenizer),
        "best_val_loss": None if best_val == float("inf") else best_val,
        "seconds": time.time() - started,
        "device": device,
        "config": {k: getattr(cfg, k) for k in vars(cfg)},
        "model": model_cfg.__dict__,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_loss(log_path, out_dir / "loss.png")
    print(f"done in {meta['seconds']:.0f}s  best val {best_val:.4f}  saved {out_dir}")


def _plot_loss(log_path: Path, image_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    iters, train, val = [], [], []
    with log_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            iters.append(int(row["iter"]))
            train.append(float(row["train_loss"]))
            val.append(float(row["val_loss"]) if row["val_loss"] else None)
    if not iters:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=140)
    ax.plot(iters, train, color="#8A8A8A", linewidth=1.5, label="train")
    vx = [i for i, v in zip(iters, val) if v is not None]
    vy = [v for v in val if v is not None]
    if vx:
        ax.plot(vx, vy, color="#4F5BD5", linewidth=1.8, label="val")
    ax.set_xlabel("iter")
    ax.set_ylabel("loss")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(image_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
