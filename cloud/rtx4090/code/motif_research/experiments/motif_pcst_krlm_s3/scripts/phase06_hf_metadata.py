"""Verify gated access and fetch only named metadata files from one immutable HF revision."""

import argparse
import json
import os
from pathlib import Path
import re
import tempfile

import requests

from phase06_asset_audit import RESULTS, ROOT, digest, write_json

FILES = (
    "config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
    "tokenizer.model", "special_tokens_map.json", "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)
LIMIT = 20_000_000


def get_token():
    value = os.environ.get("HF_TOKEN")
    if not value and os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                value = winreg.QueryValueEx(key, "HF_TOKEN")[0]
        except OSError:
            pass
    env_file = ROOT / ".env.local"
    if not value and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            key, sep, candidate = line.partition("=")
            if sep and key.strip() == "HF_TOKEN":
                value = candidate.strip().strip("'\"")
                break
    return value


def download_file(response, target, budget):
    fd, name = tempfile.mkstemp(dir=target.parent, suffix=".partial")
    length = 0
    try:
        with os.fdopen(fd, "wb") as stream:
            for chunk in response.iter_content(65536):
                length += len(chunk)
                if length >= budget:
                    raise ValueError("HF metadata byte cap reached")
                stream.write(chunk)
        Path(name).replace(target)
    finally:
        Path(name).unlink(missing_ok=True)
    return length


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="meta-llama/Llama-2-7b-chat-hf")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision")
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo):
        raise SystemExit("Invalid repo ID")
    token = get_token()
    print("HF_TOKEN_PRESENT=true (masked)" if token else "HF_TOKEN_PRESENT=false")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    status = {"repo_id": args.repo}
    try:
        with requests.Session() as session:
            revision = args.revision
            if revision is None:
                model = session.get(f"https://huggingface.co/api/models/{args.repo}", timeout=20)
                status["api_http"] = model.status_code
                model.raise_for_status()
                revision = model.json()["sha"]
            if not re.fullmatch("[0-9a-f]{40}", revision):
                raise ValueError("Expected an immutable 40-digit revision")
            status["revision"] = revision
            endpoint = f"https://huggingface.co/{args.repo}/resolve/{revision}"
            destination = args.output / args.repo.split("/")[-1] / revision
            files = {}
            total = 0
            for name in FILES:
                if args.probe_only and name != "config.json":
                    break
                with session.get(f"{endpoint}/{name}", headers=headers, stream=True, timeout=30) as response:
                    if name == "config.json":
                        status["config_http"] = response.status_code
                        if args.probe_only or response.status_code != 200:
                            break
                    if response.status_code == 404:
                        continue
                    if response.status_code != 200:
                        status.setdefault("file_errors", {})[name] = response.status_code
                        continue
                    destination.mkdir(parents=True, exist_ok=True)
                    target = destination / name
                    length = download_file(response, target, LIMIT-total)
                    total += length
                    files[name] = {"bytes": length, "sha256": digest(target)[0]}
            if files:
                config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
                status["config"] = {key: config.get(key) for key in (
                    "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                    "vocab_size", "intermediate_size", "torch_dtype", "pretraining_tp", "model_type",
                )}
                status.update(files=files, total_metadata_bytes=total, path=str(destination))
                status["weight_indexes"] = {}
                for name in (f for f in files if f.endswith(".index.json")):
                    data = json.loads((destination / name).read_text(encoding="utf-8"))
                    status["weight_indexes"][name] = {
                        "total_tensor_bytes": data["metadata"]["total_size"],
                        "shard_names": sorted(set(data["weight_map"].values())),
                        "weight_keys": len(data["weight_map"]),
                    }
                status["metadata_complete"] = bool(status["weight_indexes"]) and bool({"tokenizer.json", "tokenizer.model"} & files.keys())
                write_json(destination / "phase06_metadata.json", status)
    except (requests.RequestException, KeyError, ValueError, OSError) as error:
        status["error_type"] = type(error).__name__
    write_json(RESULTS / ("hf_probe.json" if args.probe_only else "hf_metadata.json"), status)
    print(json.dumps(status))
    return 0 if status.get("config_http") == 200 and (args.probe_only or status.get("metadata_complete")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
