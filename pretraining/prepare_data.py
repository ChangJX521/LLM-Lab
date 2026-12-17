"""Prepare EOS-terminated documents with python -m pretraining.prepare_data."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from omegaconf import OmegaConf
from tokenizers import Tokenizer


def split_for(text: str) -> str:
    """Reserve 1% of documents for validation, keeping duplicates together."""
    digest = hashlib.sha256(text.encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    return "val" if bucket == 0 else "train"


def text_batches(source, batch_size):
    for shard in sorted(source.glob("*.parquet")):
        with pq.ParquetFile(shard) as parquet:
            batches = parquet.iter_batches(batch_size=batch_size, columns=["text"])
            for batch in batches:
                texts = batch.column(0).to_pylist()
                yield [text for text in texts if text and text.strip()]


def documents(batches, tokenizer, eos):
    for texts in batches:
        encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
        for text, encoding in zip(texts, encodings):
            yield split_for(text), encoding.ids + [eos]


def prepare(cfg, root: Path, directory: Path):
    tokenizer = Tokenizer.from_file(str(root / cfg.tokenizer))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    eos = tokenizer.token_to_id("<|endoftext|>")
    assert eos is not None

    vocab_size = OmegaConf.load(root / cfg.model).vocab_size
    assert max(tokenizer.get_vocab().values()) < vocab_size <= 2**16

    batches = text_batches(root / cfg.data.source, cfg.data.batch_size)
    targets = {"train": cfg.data.train_tokens, "val": cfg.data.val_tokens}
    tokens = {"train": 0, "val": 0}
    counts = {"train": 0, "val": 0}
    seen = 0

    with (
        (directory / "train.bin").open("wb") as train,
        (directory / "val.bin").open("wb") as val,
    ):
        streams = {"train": train, "val": val}
        records = documents(batches, tokenizer, eos)
        for seen, (split, ids) in enumerate(records, start=1):
            if tokens[split] >= targets[split]:
                continue

            streams[split].write(np.asarray(ids, dtype="<u2").tobytes())
            tokens[split] += len(ids)
            counts[split] += 1

            # Finish the last document even if it crosses the token budget.
            if all(tokens[name] >= target for name, target in targets.items()):
                break

    assert min(tokens.values()) > 0
    metadata = {
        "tokenizer": cfg.tokenizer,
        "config": cfg.model,
        "dtype": "uint16",
        "eos_id": eos,
        "documents_seen": seen,
    }
    for split, target in targets.items():
        metadata[f"{split}_target"] = target
        metadata[f"{split}_tokens"] = tokens[split]
        metadata[f"{split}_documents"] = counts[split]

    summary = json.dumps(metadata, indent=2)
    (directory / "metadata.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    cfg = OmegaConf.load(root / "pretraining/configs/small.yaml")
    output = root / cfg.data.output

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        directory = Path(staging)
        prepare(cfg, root, directory)
        for name in ("train.bin", "val.bin", "metadata.json"):
            (directory / name).replace(output / name)
