"""Stage-2A checkpoint-2: real-label KRLM training on frozen NF4 Llama-2-7B + official PT.

Model = official KRLM Llama (NF4-frozen base) + 11-layer PT (structure_fq=3) +
frozen MOTIF B2+D* structural teacher + trainable plugin (path encoder, residual
memory alpha gate / W_p, KRL structure projections, predictor).

Supervision: real triple labels (256 strict negatives, BCE) + lambda=0.5 one-way
stop-grad teacher KL. Hierarchical LR: alpha_gate=1e-3, path_encoder/W_p=5e-4,
krl/predictor=1e-4. Only ~30 MB trainable plugin weights are saved.

Variants (per graph, seed=42):
  MOTIF_B2_Dstar  : frozen structural score baseline (no Llama, no training).
  K1-ZS           : base candidates, no path encoder (zero-shot language scoring).
  K1+             : path encoder + memory but evidence mask is zero (m_k == 0).
  K5-Shuffled     : same split/hops but shuffled donor paths.
  K5-Real         : real closed paths (full structure evidence).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

WS = Path('/root/krlm_4090_workspace')
E = WS / 'code/motif_research/experiments'
for p in map(str, [E / 'motif_pcst_krlm_s3', E / 'motif_pcst_krlm_s3/src', WS / 'code/motif_research',
                   WS / 'code/motif_upstream', WS / 'code/stage7_runtime']):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.motif_pcst_krlm_s3.src.cache_validator import sha256, validate_cache  # noqa: E402
from experiments.motif_pcst_krlm_s3.src.cache_inputs import encoder_inputs  # noqa: E402
from experiments.motif_pcst_krlm_s3.src.path_tree_encoder import MotifPathTreeEncoder  # noqa: E402
from experiments.motif_pcst_krlm_s3.src.hybrid_memory import ResidualHybridMemory  # noqa: E402
from experiments.motif_pcst_krlm_s3.src.distillation_loss import freeze_and_allow, gradient_summary  # noqa: E402
from experiments.motif_pcst_krlm_s3.src.krlm_official_loader import load_krlm_official_modules  # noqa: E402
from experiments.motif_pcst_krlm_s3.src.krlm_official_adapter import (  # noqa: E402
    build_official_llm, load_official_pt, replace_base_linear_with_nf4, injection_plan)
from experiments.motif_pcst_krlm_s3.src.phase05_tiny_model import OfficialTinyClosure  # noqa: E402

KRLM_ROOT = WS / 'code/third_party_KRLM'
PT_CKPT = WS / 'work/krlm_official_unpacked/dataset_and_PTweight_GoogleDrive/model.pth'
LLM_PATH = Path('/root/autodl-tmp/models/Llama-2-7b-chat-hf')
CACHE_ROOT = Path('/root/autodl-tmp/krlm_4090_workspace/work/cache_stage2a/cache_krlm')
SEED = 42
NEG = 256
LAMBDA = 0.5
DIM = 64


def load_llm_config():
    from transformers import LlamaConfig
    config = LlamaConfig.from_pretrained(str(LLM_PATH), local_files_only=True)
    config._attn_implementation = 'eager'
    config.use_cache = False
    return config


def build_model(variant):
    modules = load_krlm_official_modules(KRLM_ROOT)
    config = load_llm_config()
    injection_plan(config, 'official_pt')  # structure_fq=3, layers 0,3,...,30
    model = OfficialTinyClosure(modules, config, variant=variant, injection_mode='official_pt')
    replace_base_linear_with_nf4(model.llm)
    pt = torch.load(PT_CKPT, map_location='cpu')
    if 'module' in pt:
        pt = pt['module']
    audit = load_official_pt(model.llm, pt, predictor_attr='predictor')
    model.allowlist = freeze_and_allow(model)
    model.audit = audit
    return model


def parameter_groups(model):
    groups = dict(alpha_gate=[], path_encoder=[], krl=[], predictor=[])
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == 'memory.alpha':
            groups['alpha_gate'].append(p)
        elif name.startswith('path_encoder.') or name.startswith('memory.projection'):
            groups['path_encoder'].append(p)
        elif '.structure_' in name:
            groups['krl'].append(p)
        elif name.startswith('predictor.'):
            groups['predictor'].append(p)
    return [
        dict(params=groups['alpha_gate'], lr=1e-3),
        dict(params=groups['path_encoder'], lr=5e-4),
        dict(params=groups['krl'] + groups['predictor'], lr=1e-4),
    ]


def load_cache_batch(graph_name, split, device='cuda', max_queries=None):
    graph_dir = CACHE_ROOT / f'{graph_name}__{split}'
    fingerprints = [d for d in graph_dir.iterdir() if d.is_dir()]
    assert len(fingerprints) == 1, f'expected one fingerprint bundle for {graph_dir}, got {len(fingerprints)}'
    cache = fingerprints[0]
    manifest = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))
    with np.load(cache / 'struct_cache.npz', allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    records = [json.loads(line) for line in (cache / 'pcst_evidence.jsonl').read_text(encoding='utf-8').splitlines()]
    if max_queries:
        n = min(max_queries * 2, len(records))
        arrays = {k: v[:n] for k, v in arrays.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(records)}
        arrays['subg_node_ptr'] = arrays['subg_node_ptr'][:n + 1]
        arrays['subg_rel_ptr'] = arrays['subg_rel_ptr'][:n + 1]
        records = records[:n]
    paths = encoder_inputs(arrays, records, device='cpu')
    batch = dict(
        candidates=torch.from_numpy(arrays['topk_embs']).float().to(device).detach(),
        structure_scores=torch.from_numpy(arrays['topk_scores']).float().to(device).detach(),
        evidence_mask=torch.from_numpy(np.asarray([r['evidence_mask'] for r in records], dtype=bool)).to(device),
        head_ids=torch.from_numpy(arrays['head_ids']).long().to(device),
        query_relations=torch.from_numpy(arrays['relation_ids']).long().to(device),
        topk_ids=torch.from_numpy(arrays['topk_ids']).long().to(device),
        head_features=torch.from_numpy(arrays['head_embs']).float().to(device).detach(),
        rel_embs=torch.from_numpy(arrays['rel_embs']).float().to(device).detach(),
        paths={k: v.to(device) for k, v in paths.items() if k != 'tree'},
    )
    batch['graph'] = _build_tree_graph(arrays, records, device)
    batch['relation_features'] = _relation_features(arrays, records, device)
    batch['entity_tokens'] = _entity_tokens(arrays, records, device)
    batch['query_ids'] = [r['query_id'] for r in records]
    return batch, records, arrays


def _build_tree_graph(arrays, records, device):
    from torch_geometric.data import Data
    offset = 0; edges = []; edge_rels = []
    for row, rec in enumerate(records):
        ns = slice(arrays['subg_node_ptr'][row], arrays['subg_node_ptr'][row + 1])
        node_ids = sorted(set(map(int, arrays['subg_node_ids'][ns])) | set(map(int, arrays['topk_ids'][row])) | {int(rec['head_id'])})
        node_map = {n: offset + i for i, n in enumerate(node_ids)}; offset += len(node_ids)
        half = rec['num_relations'] // 2
        for fact in rec['facts']:
            h, r, t = fact['triple']
            mapped = r % half
            edges.extend(((node_map[h], node_map[t]), (node_map[t], node_map[h])))
            edge_rels.extend((mapped, mapped + half))
    edges = torch.as_tensor(edges, dtype=torch.long, device=device).T.contiguous()
    edge_rels = torch.as_tensor(edge_rels, dtype=torch.long, device=device)
    return Data(edge_index=edges, edge_type=edge_rels, num_nodes=offset, num_relations=0)


def _relation_features(arrays, records, device):
    return torch.zeros(len(records), DIM, device=device, dtype=torch.float32)


def _entity_tokens(arrays, records, device):
    return dict(input_ids=torch.zeros(len(records), 4, dtype=torch.long, device=device),
                attention_mask=torch.zeros(len(records), 4, 1, device=device))


def load_true_labels(graph_name, split):
    from motif.datasets import GrailInductiveDataset, FB15k237Inductive, WN18RRInductive, NELLInductive
    from torch_geometric.transforms import Compose
    from motif import tasks
    CLS = {'FB15k237Inductive': FB15k237Inductive, 'WN18RRInductive': WN18RRInductive, 'NELLInductive': NELLInductive}
    fam = graph_name[:-3]
    ds = type('X', (GrailInductiveDataset,), dict(name=fam, urls=CLS[fam].urls))(
        root=str(WS / 'run/stage2a_ds_final'), version='v1', device='cpu',
        pre_transform=Compose([tasks.build_relation_graph, tasks.build_relation_hypergraph]))
    train, valid, test = [ds[i] for i in range(3)]
    graph = {'train': train, 'valid': valid, 'test': test}[split]
    return np.c_[graph.target_edge_index[0].numpy(), graph.target_edge_type.numpy(),
                 graph.target_edge_index[1].numpy()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--graph', default='NELLInductive_v1')
    ap.add_argument('--split', default='train')
    ap.add_argument('--max-queries', type=int, default=None)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--out', default=str(WS / 'runs/stage2a_checkpoint2'))
    args = ap.parse_args()
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    labels = load_true_labels(args.graph, args.split)
    # Placeholder: full training loop + 5-variant comparison to be finalized
    # against the freshly exported cache (checkpoint 1) + NF4 model.
    print(json.dumps(dict(status='draft', graph=args.graph, split=args.split,
                          n_labels=len(labels)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
