"""Small one-shot MLX adapter for Qwen3 Embedding.

The API process intentionally stays in the regular virtualenv. This helper is
run with .venv-mlx/bin/python where MLX-VLM and the downloaded model exist.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from mlx_vlm.embedding_loader import load_embedding_model


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: embedding_worker.py MODEL [--revision REVISION] TEXT...", file=sys.stderr)
        return 2
    model_name = sys.argv[1]
    # The API captures the exact embedding revision in the job snapshot.  A
    # pinned revision is mandatory for reproducible indexes; keep the old
    # ``MODEL TEXT...`` form usable for local callers without a revision.
    arguments = sys.argv[2:]
    revision = ""
    if arguments[:1] == ["--revision"]:
        if len(arguments) < 2:
            print("--revision requires a value", file=sys.stderr)
            return 2
        revision = arguments[1]
        arguments = arguments[2:]
    texts = [text for text in arguments if text.strip()]
    if not texts:
        print("[]")
        return 0
    download_kwargs = {"local_files_only": True}
    if revision:
        download_kwargs["revision"] = revision
    model_path = Path(snapshot_download(model_name, **download_kwargs))
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=8192, return_tensors="np")
    input_ids = mx.array(encoded["input_ids"])
    attention_mask = mx.array(encoded["attention_mask"])
    model = load_embedding_model(model_path)
    output = model(input_ids, attention_mask=attention_mask).text_embeds
    mx.eval(output)
    # MLX keeps Qwen's native bfloat16 output; cast inside MLX before NumPy
    # because NumPy on macOS cannot consume a bfloat16 buffer directly.
    vectors = np.asarray(output.astype(mx.float32), dtype=np.float32).tolist()
    print(json.dumps(vectors, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
