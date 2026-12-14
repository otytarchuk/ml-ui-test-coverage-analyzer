"""Fine-tune a small pre-trained encoder as a token tagger and export it to int8 ONNX.

Needs the `train` dependency group: `uv sync --group train`.
"""

import json
import math
import random
import time
from pathlib import Path

from tca.ml.step_parser.labels import ACTION_PREFIX, EXPECTED_PREFIX, ID2LABEL, LABEL2ID, LABELS
from tca.ml.step_parser.synth import Example, generate

BASE_MODEL = "google/electra-small-discriminator"
MAX_LEN = 64


def encode(tokenizer, ex: Example) -> dict:
    prefix = ACTION_PREFIX if ex.kind == "action" else EXPECTED_PREFIX
    text = prefix + ex.text
    enc = tokenizer(text, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
    spans = [(s + len(prefix), e + len(prefix), lab) for s, e, lab in ex.spans]
    labels = []
    for start, end in enc["offset_mapping"]:
        if start == end or start < len(prefix):  # special tokens and the prefix are ignored
            labels.append(-100)
            continue
        tag = "O"
        for s, e, lab in spans:
            if s <= start < e:
                # first sub-token whose start is the span start (or follows a gap) opens the span
                tag = f"B-{lab}" if start == s or text[s:start].strip() == "" else f"I-{lab}"
                break
        labels.append(LABEL2ID[tag])
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels,
    }


def _batches(rows: list[dict], size: int, shuffle: bool, rng: random.Random):
    import torch

    order = list(range(len(rows)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), size):
        chunk = [rows[j] for j in order[i : i + size]]
        width = max(len(r["input_ids"]) for r in chunk)

        def pad(key: str, value: int, chunk: list[dict] = chunk, width: int = width):
            return torch.tensor([r[key] + [value] * (width - len(r[key])) for r in chunk])

        yield pad("input_ids", 0), pad("attention_mask", 0), pad("labels", -100)


def train(
    out_dir: Path,
    n_examples: int = 24000,
    epochs: int = 4,
    batch_size: int = 32,
    lr: float = 2e-4,
    seed: int = 13,
) -> dict:
    import torch
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )

    examples = generate(n_examples, seed=seed)
    rows = [encode(tokenizer, ex) for ex in examples]
    split = int(len(rows) * 0.95)
    train_rows, dev_rows = rows[:split], rows[split:]

    steps = math.ceil(len(train_rows) / batch_size) * epochs
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(optim, int(0.06 * steps), steps)

    history = []
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        total, n = 0.0, 0
        for ids, mask, labels in _batches(train_rows, batch_size, True, rng):
            n += 1
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad()
            total += loss.item()
        model.eval()
        correct = count = 0
        with torch.no_grad():
            for ids, mask, labels in _batches(dev_rows, 128, False, rng):
                pred = model(input_ids=ids, attention_mask=mask).logits.argmax(-1)
                keep = labels != -100
                correct += (pred[keep] == labels[keep]).sum().item()
                count += keep.sum().item()
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(total / n, 4),
                "dev_token_acc": round(correct / count, 4),
            }
        )
        print(
            f"epoch {epoch + 1}: loss {total / n:.4f}  dev token acc {correct / count:.4f}  ({time.time() - t0:.0f}s)"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    export_onnx(model, tokenizer, out_dir)
    meta = {
        "base_model": BASE_MODEL,
        "labels": LABELS,
        "max_len": MAX_LEN,
        "train_examples": len(train_rows),
        "epochs": epochs,
        "lr": lr,
        "seed": seed,
        "history": history,
        "train_seconds": round(time.time() - t0),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def export_onnx(model, tokenizer, out_dir: Path) -> None:
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model.eval()
    sample = tokenizer(ACTION_PREFIX + "Click the Log in button", return_tensors="pt")
    fp32 = out_dir / "model.fp32.onnx"
    torch.onnx.export(
        model,
        (sample["input_ids"], sample["attention_mask"]),
        str(fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch", 1: "seq"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32), str(out_dir / "model.onnx"), weight_type=QuantType.QInt8)
    fp32.unlink()
    tokenizer.backend_tokenizer.save(str(out_dir / "tokenizer.json"))
