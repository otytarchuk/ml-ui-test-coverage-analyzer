"""Learned step parser: int8 ONNX token tagger + span decoder. CPU only, no PyTorch."""

import json
from functools import cached_property
from pathlib import Path

import numpy as np

from tca.executor.parsing import ParsedStep
from tca.ml.step_parser.decode import Span, SpanDecoder, tidy_spans
from tca.ml.step_parser.labels import ACTION_PREFIX, EXPECTED_PREFIX


class ModelStepParser:
    def __init__(self, model_dir: Path, pages: dict[str, str] | None = None) -> None:
        self.model_dir = model_dir
        meta = json.loads((model_dir / "meta.json").read_text())
        self.labels: list[str] = meta["labels"]
        self.max_len: int = meta["max_len"]
        self.name = f"tagger:{meta['base_model'].split('/')[-1]}"
        self.decoder = SpanDecoder(pages)

    @cached_property
    def _session(self):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        return ort.InferenceSession(
            str(self.model_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )

    @cached_property
    def _tokenizer(self):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        tok.enable_truncation(self.max_len)
        return tok

    def tag(self, text: str, prefix: str) -> list[Span]:
        """Character spans (start, end, entity) over `text` (without the prefix)."""
        full = prefix + text
        enc = self._tokenizer.encode(full)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        logits = self._session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0][0]
        pred = logits.argmax(-1)

        spans: list[list] = []
        for (start, end), label_id in zip(enc.offsets, pred, strict=True):
            if start == end or start < len(prefix):
                continue
            label = self.labels[int(label_id)]
            if label == "O":
                continue
            bio, entity = label.split("-", 1)
            s, e = start - len(prefix), end - len(prefix)
            last = spans[-1] if spans else None
            # Continue the open span for I- (or a B- glued to the previous word piece).
            if (
                last
                and last[2] == entity
                and (bio == "I" or s == last[1])
                and text[last[1] : s].strip() in ("", "-", "'", "/")
            ):
                last[1] = e
            else:
                spans.append([s, e, entity])
        return [tuple(sp) for sp in spans]  # type: ignore[misc]

    def parse(self, action: str, expected: str = "") -> ParsedStep:
        actions = (
            self.decoder.actions(
                action, tidy_spans(action, self.tag(action, ACTION_PREFIX), "action")
            )
            if action.strip()
            else []
        )
        assertions = (
            self.decoder.assertions(
                expected, tidy_spans(expected, self.tag(expected, EXPECTED_PREFIX), "expected")
            )
            if expected.strip()
            else []
        )
        return ParsedStep(actions=actions, assertions=assertions, parser=self.name)
