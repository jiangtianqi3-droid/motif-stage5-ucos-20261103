"""Build an isolated Llama development cache for the fixed 200-query P2 pilot."""

import argparse
import re
import time
from pathlib import Path

from experiments.motif_pcst_krlm_s3.scripts import export_real_sample as frozen
from experiments.motif_pcst_krlm_s3.scripts.prepare_llama_local_pilot import update, write_json
from experiments.motif_pcst_krlm_s3.src.cache_exporter import write_cache


QUERIES_PER_GRAPH = 50


def run(args):
    output = args.output.resolve()
    exports_dir = output / "exports"
    exports_dir.mkdir(exist_ok=False)
    args.queries_per_graph = QUERIES_PER_GRAPH
    started = time.monotonic()
    total = len(frozen.GRAPHS) * QUERIES_PER_GRAPH
    cfg = frozen.read(frozen.P2 / "configs/grounded_pcst_v2.json")
    upstream = frozen.P2 / "results"
    retained = upstream / "grounded_pcst_v2_pilot"
    historical = upstream / cfg["source_run_id"] / "pilot"
    checkpoint = frozen.HISTORY / "topology-semantic-stage4-20261102/checkpoints/B2_s1024_step1000.pth"
    frozen.require(frozen.sha256(checkpoint) == frozen.CHECKPOINT, "checkpoint hash drift")
    protected = [Path(frozen.__file__).resolve(), Path(__file__).resolve(), checkpoint, retained / "provenance.json"]
    protected += list((frozen.P2 / "p2f").glob("*.py"))
    expected = {}
    for name in frozen.GRAPHS:
        old_ids = historical / name / "query_ids.json"
        new_ids = retained / name / "query_ids.json"
        old_plan, new_plan = frozen.read(old_ids), frozen.read(new_ids)
        frozen.require(len(old_plan) == len(new_plan) == QUERIES_PER_GRAPH, f"Wrong fixed row count for {name}")
        frozen.require(old_plan == new_plan, f"Historical and v2 query plans diverge for {name}")
        expected[name] = [row["query_id"] for row in new_plan]
        protected.extend([old_ids, new_ids, historical / name / "full_scores.npz",
                          historical / name / "freeze_proof.json", historical / name / "full_scores_proof.json"])
        protected.extend(retained / name / "queries" / f"{row['fact_index']}-{row['direction']}.json" for row in new_plan)
    before = {path: frozen.sha256(path) for path in protected}

    def report(_, graph, done, stage=None):
        ordinal = frozen.GRAPHS.index(graph) * QUERIES_PER_GRAPH + done
        update(output, f"Exporting frozen features: {graph} ({done}/{QUERIES_PER_GRAPH})",
               ordinal, total, started)

    def write_development_cache(_, manifest, arrays, records, vocab, observed):
        manifest = dict(manifest)
        manifest["run_kind"] = "real_frozen_development_export"
        manifest["created_run_id"] = args.run_id
        script = Path(__file__).resolve()
        manifest["source_asset_hashes"] = dict(manifest["source_asset_hashes"], **{str(script): before[script]})
        return write_cache(output / "cache", manifest, arrays, records, vocab, observed)

    # Patch only the I/O destinations of the in-process frozen exporter.
    frozen.progress = report
    frozen.write_cache = write_development_cache
    p1 = frozen.p1_root()
    entries = []
    for name in frozen.GRAPHS:
        entry = frozen.export_graph(name, args, exports_dir, cfg, p1)
        proof = frozen.read(Path(entry["proof"]))
        seen = [item["query_id"] for item in proof["queries"]]
        frozen.require(seen == expected[name], "Export did not preserve the v2 query order")
        frozen.require(all(item["logits_bitwise_equal"] for item in proof["queries"]), "Raw logit changed")
        entry["query_ids"] = seen
        entries.append(entry)

    frozen.require(all(frozen.sha256(path) == hash_value for path, hash_value in before.items()),
                   "A frozen input was modified")
    write_json(output / "cache_index.json", dict(
        run_id=args.run_id, exports=entries, queries=total, frozen_logits_bitwise_equal=True,
        upstream_unchanged=True, protected_sha256={str(path): value for path, value in before.items()},
        export_seconds=round(time.monotonic()-started, 2),
    ))
    update(output, "200 cached queries verified; waiting for NF4 model", total, total, started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.code_commit):
        parser.error("Expected the Windows Git HEAD")
    try:
        run(args)
    except Exception as exc:
        update(args.output, "Frozen export stopped", error=f"{type(exc).__name__}: {exc}", terminal=True)
        raise
