"""Inventory and verify a user-extracted official KRLM archive without executing its code."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile
import zlib

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/phase06_pt_audit"
EXPECTED_BYTES = 588_636_273
WEIGHTS = {".pt", ".pth", ".bin", ".safetensors"}
DOCUMENTS = re.compile(r"^(license|notice|copying|readme|config|generation_config|tokenizer_config)([._-]|$)", re.I)
KRL = re.compile(r"^llm\.model\.layers\.(\d+)\.self_attn\.structure_([qv])_proj\.(weight|bias)$")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path, crc=False):
    sha = hashlib.sha256()
    checksum = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha.update(block)
            if crc:
                checksum = zlib.crc32(block, checksum)
    return sha.hexdigest(), checksum


def inventory_archive(archive, extracted):
    archive_sha, _ = digest(archive)
    members = []
    paths = set()
    documents = {}
    checkpoints = {}
    with ZipFile(archive) as zipped:
        for member in zipped.infolist():
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts or any(":" in p or "\\" in p for p in relative.parts):
                raise ValueError(f"Unsafe member: {member.filename}")
            key = str(relative).casefold()
            if key in paths:
                raise ValueError(f"Duplicate ZIP path: {member.filename}")
            paths.add(key)
            path = extracted.joinpath(*relative.parts)
            if not path.resolve().is_relative_to(extracted):
                raise ValueError(f"Path resolves outside extraction: {member.filename}")
            row = {"path": str(relative), "directory": member.is_dir(), "bytes": member.file_size,
                   "compressed_bytes": member.compress_size}
            if not member.is_dir():
                if not path.is_file() or path.stat().st_size != member.file_size:
                    raise ValueError(f"Missing file or size mismatch: {path}")
                row["sha256"], crc = digest(path, crc=True)
                if crc != member.CRC:
                    raise ValueError(f"ZIP CRC mismatch: {path}")
                row["zip_crc32_verified"] = f"{crc:08x}"
                if DOCUMENTS.match(path.name) or path.suffix.lower() in {".yaml", ".yml", ".toml", ".ini"}:
                    documents[str(relative)] = path.read_text(encoding="utf-8", errors="replace") if path.stat().st_size < 2_000_000 else "(over 2 MB)"
                if path.suffix.lower() in WEIGHTS:
                    checkpoints[str(relative)] = path
            members.append(row)
    return {"path": str(archive), "bytes": archive.stat().st_size, "expected_bytes": EXPECTED_BYTES,
            "size_matches": archive.stat().st_size == EXPECTED_BYTES, "sha256": archive_sha,
            "extraction_root": str(extracted), "files": members, "documents": documents}, checkpoints


def checkpoint_metadata(path):
    if path.suffix.lower() == ".safetensors":
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if size > 16_000_000:
                raise ValueError("Oversized safetensors header")
            header = json.loads(stream.read(size))
        return {k: {"shape": v["shape"], "dtype": v["dtype"]} for k, v in header.items() if k != "__metadata__"}
    import torch
    raw = torch.load(path, map_location="meta", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Unexpected checkpoint root: {type(raw)}")
    for key in ("state_dict", "model"):
        if isinstance(raw.get(key), dict):
            raw = raw[key]
            break
    tensors = {}
    for key, value in raw.items():
        if torch.is_tensor(value):
            normalized = key.removeprefix("module.")
            if normalized in tensors:
                raise ValueError(f"Duplicate normalized parameter key: {key}")
            tensors[normalized] = {"raw_key": key, "shape": list(value.shape), "dtype": str(value.dtype)}
    if not tensors:
        raise ValueError(f"No tensors in {path}")
    return tensors


def breakdown(tensors):
    import math
    counts = Counter()
    parameters = Counter()
    projections = {}
    for key, item in sorted(tensors.items()):
        match = KRL.match(key)
        group = "KRL" if match else key.split(".")[0]
        counts[group] += 1
        parameters[group] += math.prod(item["shape"])
        if match:
            projections.setdefault(match[1], []).append(match[2] + "_" + match[3])
    return {"tensor_count": len(tensors), "tensor_elements": sum(parameters.values()),
            "tensor_counts_by_group": dict(counts), "tensor_elements_by_group": dict(parameters),
            "projection_layers": sorted(map(int, projections)), "layer_projection_keys": projections,
            "dtypes": dict(Counter(item["dtype"] for item in tensors.values()))}


def wordnet_coverage(data_dir):
    definitions = {}
    table = data_dir / "WN18RR_V1/name_entity.txt"
    for line in table.read_text(encoding="utf-8-sig").splitlines():
        identifier, separator, name = line.partition("\t")
        if separator and name.strip():
            definitions[identifier] = name.strip()
    overlay_path = ROOT / "results/phase05_vocab_check/WN18RRInductive_v1/text_vocab.json"
    overlay = json.loads(overlay_path.read_text(encoding="utf-8"))["entities"]
    found = sum(bool(definitions.get(entry["source_identifier"])) for entry in overlay.values())
    distinct = sum(definitions.get(entry["source_identifier"], "").partition(",")[0].casefold() != entry["name"].strip().casefold()
                   for entry in overlay.values() if entry["source_identifier"] in definitions)
    return {"official_entries": len(definitions), "phase05_overlay_entities": len(overlay),
            "matched_by_original_synset_id": found, "coverage": found / len(overlay),
            "different_display_names_among_matches": distinct, "official_table": str(table)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--extracted", type=Path, required=True)
    args = parser.parse_args()
    archive, checkpoints = inventory_archive(args.archive.resolve(), args.extracted.resolve())
    archive["checkpoints"] = {}
    for name, file in checkpoints.items():
        tensors = checkpoint_metadata(file)
        archive["checkpoints"][name] = {**breakdown(tensors), "tensors": tensors, "extracted_path": str(file)}
    data_dir = next(iter(checkpoints.values())).parent / "data"
    archive["datasets"] = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    archive["wordnet_comparison"] = wordnet_coverage(data_dir)
    write_json(RESULTS / "archive_audit.json", archive)
    print(json.dumps({"bytes": archive["bytes"], "sha256": archive["sha256"],
                      "file_count": sum(not m["directory"] for m in archive["files"]),
                      "datasets": len(archive["datasets"]), "document_count": len(archive["documents"]),
                      "wordnet": archive["wordnet_comparison"],
                      "checkpoints": {n: {k: v for k, v in c.items() if k != "tensors"} for n, c in archive["checkpoints"].items()}}))


if __name__ == "__main__":
    main()
