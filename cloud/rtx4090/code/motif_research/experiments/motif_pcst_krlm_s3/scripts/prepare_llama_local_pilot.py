"""Stage the verified LinkSoul files from the local tar for mmap-based loading."""

import argparse
import datetime
import hashlib
import json
import tarfile
import time
from pathlib import Path


REVISION = "622351fe7d9ffdee329ca892024d2ee1e8edaa26"
PREFIX = "Chinese-Llama-2-7b-4bit"
FILES = {
    "config.json": (589, "b169b1fcd3b9d8c9104d2549c7450e6fd8e99a85"),
    "generation_config.json": (132, "89c31b8e044c6d3589cd86fe3be48558d8bab8fc"),
    "pytorch_model.bin.index.json": (26788, "db7264b24cac7a39947bb5fc02fe5c2d7ac9eaf4"),
    "special_tokens_map.json": (435, "f928b2409a393d47ce0d9fe519f17e048a471eca"),
    "tokenizer.model": (499723, "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"),
    "tokenizer_config.json": (727, "764a9f66b49328f70659baf26834d99762db1a5b"),
    "pytorch_model-00001-of-00002.bin": (9976637886, "632c3c8afbd17c601454817a74a8c85e94c5791fa7658867d8358969a1170fe9"),
    "pytorch_model-00002-of-00002.bin": (3500316627, "16b1d83f7b6b2f7a45e15f0c641b2de762c2d66903278592db7a3bf11505276f"),
}


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05)


def update(output, stage, current=0, total=0, started=None, **detail):
    remaining = None
    finish = None
    if started is not None and current > 0:
        remaining = round((time.monotonic() - started) * (total - current) / current)
        finish = datetime.datetime.fromtimestamp(time.time() + remaining).astimezone().isoformat(timespec="seconds")
    data = dict(stage=stage, current=current, total=total, eta_seconds=remaining, estimated_finish=finish, **detail)
    write_json(output / "progress.json", data)


def stage_assets(archive_path, model, output):
    total = sum(length for length, _ in FILES.values())
    current = 0
    started = time.monotonic()
    model.mkdir(parents=True, exist_ok=True)
    update(output, "Preparing local model", current, total, started, unit="bytes")
    with tarfile.open(archive_path, "r:") as archive:
        for name, (length, expected) in FILES.items():
            member = archive.getmember(f"{PREFIX}/{name}")
            if not member.isfile() or member.size != length:
                raise ValueError(f"Unexpected archive entry {name}")
            target = model / name
            temp = target.with_suffix(target.suffix + ".partial")
            hasher = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(f"blob {length}\0".encode())
            existing = target.is_file()
            source = target.open("rb") if existing else archive.extractfile(member)
            destination = None if existing else temp.open("wb")
            last_update = 0.0
            try:
                with source:
                    for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                        hasher.update(block)
                        if destination is not None:
                            destination.write(block)
                        current += len(block)
                        if time.monotonic() - last_update >= 0.5 and current <= total:
                            update(output, "Preparing local model", current, total, started, unit="bytes")
                            last_update = time.monotonic()
            finally:
                if destination is not None:
                    destination.close()
            if hasher.hexdigest() != expected:
                raise ValueError(f"Publisher hash mismatch for {name}")
            if not existing:
                temp.replace(target)
    if current != total:
        raise ValueError("Incorrect total number of bytes")
    write_json(model / "verified_assets.json", dict(model=f"LinkSoul/{PREFIX}", revision=REVISION, files=FILES))
    update(output, "Model staged; preparing NF4 trial", current, total, started, unit="bytes")
    print(f"Verified local weights: {current:,} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        stage_assets(args.archive, args.model, args.output)
    except Exception as exc:
        update(args.output, "Model staging failed", error=str(exc), terminal=True)
        raise
