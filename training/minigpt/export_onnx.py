"""체크포인트를 어텐션 가중치가 포함된 ONNX(fp16)로 내보낸다.

출력 이름: logits, attn_0, attn_1, … 
브라우저 데모가 읽는 파일은 web/public/models/ 로 복사한다.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from minigpt.model import GPT, GPTConfig, OnnxWrapper

ROOT = Path(__file__).resolve().parents[1]
WEB_MODELS = ROOT.parent / "web" / "public" / "models"


def _to_float16(path: Path) -> Path:
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(path)
    # 그래프 전체를 fp16으로 둔다. 입출력만 fp32로 남기면 MatMul 타입이 어긋난다.
    converted = float16.convert_float_to_float16(model, keep_io_types=False)
    dest = path.with_name(path.stem + ".fp16.onnx")
    onnx.save(converted, dest)
    return dest


def export(ckpt_path: Path, out_dir: Path, copy_web: bool = False) -> None:
    import onnx
    import onnxruntime as ort

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    wrapper = OnnxWrapper(model).eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "minigpt.onnx"
    names = ["logits", *[f"attn_{i}" for i in range(cfg.n_layer)]]
    dummy = torch.zeros(1, 8, dtype=torch.long)
    dynamic_axes = {"input_ids": {0: "batch", 1: "seq"}}
    dynamic_axes["logits"] = {0: "batch", 1: "seq"}
    for name in names[1:]:
        dynamic_axes[name] = {0: "batch", 2: "seq", 3: "seq"}

    torch.onnx.export(
        wrapper,
        (dummy,),
        str(onnx_path),
        input_names=["input_ids"],
        output_names=names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        external_data=False,
    )
    onnx.checker.check_model(onnx.load(onnx_path))

    with torch.no_grad():
        ref = wrapper(dummy)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = session.run(None, {"input_ids": dummy.numpy()})
    max_err = max((ref[i] - torch.from_numpy(got[i])).abs().max().item() for i in range(len(names)))
    print(f"fp32 max abs err {max_err:.3e}")
    if max_err > 1e-4:
        raise SystemExit("PyTorch와 ONNX 로짓 차이가 1e-4보다 크다")

    fp16_path = _to_float16(onnx_path)
    session16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    got16 = session16.run(None, {"input_ids": dummy.numpy()})
    fp16_err = (ref[0] - torch.from_numpy(got16[0].astype("float32"))).abs().max().item()
    print(f"fp16 logits max abs err {fp16_err:.3e}  size {fp16_path.stat().st_size / 1e6:.2f} MB")
    final = onnx_path
    # 브라우저 용량을 위해 fp16을 기본 배포 파일로 쓴다. 오차가 크면 fp32를 남긴다.
    if fp16_err < 0.5:
        shutil.move(fp16_path, onnx_path)
        final = onnx_path
        dtype = "float16"
    else:
        print("fp16 오차가 커서 fp32를 유지한다")
        fp16_path.unlink(missing_ok=True)
        dtype = "float32"

    def copy_if_different(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() == dst.resolve():
            return
        shutil.copy(src, dst)

    vocab_src = ckpt_path.parent / "vocab.json"
    copy_if_different(vocab_src, out_dir / "vocab.json")
    meta_src = ckpt_path.parent / "meta.json"
    raw_meta = json.loads(meta_src.read_text(encoding="utf-8")) if meta_src.exists() else {}
    summary_path = ROOT / "data" / "processed" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    cfg_dict = raw_meta.get("config", {})
    model_dict = raw_meta.get("model", {})
    meta = {
        "name": "small-char",
        "n_layer": model_dict.get("n_layer", cfg.n_layer),
        "n_head": model_dict.get("n_head", cfg.n_head),
        "n_embd": model_dict.get("n_embd", cfg.n_embd),
        "block_size": model_dict.get("block_size", cfg.block_size),
        "vocab_size": model_dict.get("vocab_size", cfg.vocab_size),
        "n_params": raw_meta.get("n_params"),
        "dtype": dtype,
        "onnx_bytes": final.stat().st_size,
        "fp16_logit_abs_err": fp16_err,
        "best_val_loss": raw_meta.get("best_val_loss"),
        "seconds": raw_meta.get("seconds"),
        "device": raw_meta.get("device"),
        "schedule": "full" if cfg_dict.get("max_iters", 0) >= 5000 else "cpu-short",
        "train": {
            "batch_size": cfg_dict.get("batch_size"),
            "max_iters": cfg_dict.get("max_iters"),
            "dropout": cfg_dict.get("dropout"),
            "learning_rate": cfg_dict.get("learning_rate"),
            "min_lr": cfg_dict.get("min_lr"),
            "warmup_iters": cfg_dict.get("warmup_iters"),
            "weight_decay": cfg_dict.get("weight_decay"),
            "seed": cfg_dict.get("seed"),
            "eval_interval": cfg_dict.get("eval_interval"),
        },
        "corpus": summary,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in ("samples.json", "log.csv"):
        src = ckpt_path.parent / name
        if src.exists():
            copy_if_different(src, out_dir / name)
    _write_loss_json(ckpt_path.parent / "log.csv", out_dir / "loss.json")

    if copy_web:
        WEB_MODELS.mkdir(parents=True, exist_ok=True)
        for name in ("minigpt.onnx", "vocab.json", "meta.json", "samples.json", "loss.json"):
            src = out_dir / name
            if src.exists():
                copy_if_different(src, WEB_MODELS / name)
        print(f"copied to {WEB_MODELS}")


def _write_loss_json(log_path: Path, dest: Path) -> None:
    if not log_path.exists():
        return
    import csv

    train, val = [], []
    with log_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            train.append({"iter": int(row["iter"]), "loss": float(row["train_loss"])})
            if row["val_loss"]:
                val.append({"iter": int(row["iter"]), "loss": float(row["val_loss"])})
    dest.write_text(json.dumps({"train": train, "val": val}, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX 내보내기")
    parser.add_argument("--ckpt", default="runs/small_char/ckpt_best.pt")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    ckpt = ROOT / args.ckpt
    out = Path(args.out) if args.out else ckpt.parent
    export(ckpt, out, copy_web=True)


if __name__ == "__main__":
    main()
