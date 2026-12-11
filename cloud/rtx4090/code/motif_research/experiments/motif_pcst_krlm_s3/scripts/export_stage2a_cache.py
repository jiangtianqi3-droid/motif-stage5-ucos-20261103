"""Stage-2A checkpoint-1: full validator-compliant fingerprint cache export.

For each (graph, split) in {train, valid, test}:
  - Recompute frozen MOTIF B2(+D*) logits + embeddings (bidirectional; LOO for train).
  - Run GroundedPCST-v2 standalone retrieval (LOO banned_facts for train).
  - Serialize into <cache_root>/<graph__split>/<fingerprint>/{manifest.json, struct_cache.npz,
    pcst_evidence.jsonl, text_vocab.json}, validated by src/cache_validator.py.
"""
import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

WS = Path('/root/krlm_4090_workspace')
os.environ.setdefault('MOTIF_LEGACY_REPO', str(WS))
E = WS / 'code/motif_research/experiments'
for p in map(str, [E / 'motif_pcst_api_poc_v1', E / 'motif_pcst_structural_p1',
                   E / 'motif_pcst_diagnostic_p2', E / 'motif_pcst_structural_p2',
                   E / 'p2a_evidence_audit_v21', E, WS / 'code/stage7_runtime',
                   WS / 'code/motif_upstream', WS / 'code/motif_research',
                   E / 'motif_pcst_krlm_s3/src']):
    if p not in sys.path:
        sys.path.insert(0, p)

import s7util  # noqa: E402
import common  # noqa: E402
s7util.HISTORY = WS / 'weights/motif'
common.CKPT = WS / 'weights/motif/motif_3g.pth'
common.OLD = WS / 'weights/motif'

from triton_compat import install_pure_torch_aggregate  # noqa: E402
install_pure_torch_aggregate()

from motif import tasks  # noqa: E402
from motif.datasets import GrailInductiveDataset, FB15k237Inductive, WN18RRInductive, NELLInductive  # noqa: E402
from torch_geometric.transforms import Compose  # noqa: E402
from torch_geometric.data import Data  # noqa: E402
from topology import extract as topology_extract  # noqa: E402
from calibration import install as install_dstar  # noqa: E402
from query_community_v1.src.graph_adapter import ObservedGraph  # noqa: E402
from query_community_v1.src.edge_weighter import CommunityEdgeWeighter  # noqa: E402
from v21.graph import FactIndex  # noqa: E402
from p2f.grounding import MotifLookup  # noqa: E402
from grounded_pcst_v2_standalone import GroundedPCSTStandalone  # noqa: E402
from experiments.motif_pcst_krlm_s3.src.cache_exporter import select_topk, write_cache, write_json  # noqa: E402
from experiments.motif_pcst_krlm_s3.src.cache_validator import sha256, digest, observation_digest, require  # noqa: E402
from experiments.motif_pcst_krlm_s3.src.text_vocab import build_text_vocab  # noqa: E402

DSTAR = dict(kind='D-Sender', gamma=0.75, alpha=0.2, anchor=True)
DIM = 64
K = 50
CLS = {'FB15k237Inductive': FB15k237Inductive, 'WN18RRInductive': WN18RRInductive,
       'NELLInductive': NELLInductive}
GRAPHS = [('NELLInductive_v1', 'NELLInductive'), ('WN18RRInductive_v1', 'WN18RRInductive'),
          ('FB15k237Inductive_v1', 'FB15k237Inductive')]
OFFICIAL_ROOT = WS / 'work/krlm_official_unpacked/dataset_and_PTweight_GoogleDrive'
RAW_ROOT = WS / 'data/target_25g'


def _lines(path):
    return [l.split() for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]


def load_graphs(name, fam, root):
    cls = type('X', (GrailInductiveDataset,), dict(name=fam, urls=CLS[fam].urls))
    ds = cls(root=str(root), version='v1', device='cpu',
             pre_transform=Compose([tasks.build_relation_graph, tasks.build_relation_hypergraph]))
    return [ds[i] for i in range(3)]


def make_z(graph, queries_hr_t):
    n, R = int(graph.num_nodes), int(graph.num_relations)
    edge = graph.edge_index.numpy().astype(np.int64)
    rel = graph.edge_type.numpy().astype(np.int64)
    sig = topology_extract(edge, rel, n, R, cache=None)
    true_edges = torch.cat([graph.edge_index, graph.target_edge_index], 1)
    true_rel = torch.cat([graph.edge_type, graph.target_edge_type])
    alltrue = np.c_[true_edges[0].numpy(), true_rel.numpy(), true_edges[1].numpy()]
    return dict(n=n, R=R, edge_index=edge, edge_type=rel, queries=queries_hr_t, alltrue=alltrue,
                hyper_edge=sig['edge_index'], hyper_type=sig['edge_type'], z=sig['z'], raw=sig['raw'])


def load_motif():
    torch.manual_seed(1024); np.random.seed(1024)
    m = common.base_model(seed=1024).cuda().eval()
    from gated_model import install as relation_install
    relation_install(m, method='T3', freedom='joint', normalization='type')
    sd = torch.load(WS / 'weights/motif/B2_s1024_step1000.pth', map_location='cpu')['model']
    m.load_state_dict(sd, strict=True)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def build_context(z, m, d):
    n, R = int(z['n']), int(z['R'])
    edge = z['edge_index']; rel = z['edge_type']
    graph = ObservedGraph(edge, rel, n, R)
    index = FactIndex(graph)
    weights = CommunityEdgeWeighter(graph).compute()
    ql = np.zeros((len(z['queries']), 2, 2), np.int64)
    for i, (h, r, t) in enumerate(z['queries']):
        ql[i, 0] = (h, r); ql[i, 1] = (t, (r + R // 2) % R)
    class A: pass
    a = A(); a.arr = dict(hyper_edge=z['hyper_edge'], hyper_type=z['hyper_type'], z=z['z'])
    a.graph = graph; a.queries = ql; a.meta = dict(batch=16)
    class B: pass
    b = B(); b.net = m; b.data = d
    lookup = MotifLookup(a, b)
    pcst = GroundedPCSTStandalone(graph, index, weights, lookup)
    return graph, index, pcst


def compute_reps(m, d, relations, batch_size=32):
    reps = {}
    hyper = d.relation_hypergraph
    rels = sorted(set(map(int, relations)))
    for s in range(0, len(rels), batch_size):
        q = rels[s:s + batch_size]
        with torch.no_grad():
            out = m.relation_model(hyper, torch.tensor(q, device='cuda'))
        out = out.detach().cpu().numpy().astype(np.float32)
        for i, rel in enumerate(q):
            reps[rel] = out[i]
    return reps


def leave_one_out(d, qt):
    h, t, r = qt.unbind(-1)
    R2 = d.num_relations // 2
    fwd = torch.stack([h, r, t], 1)
    inv = torch.stack([t, r + R2, h], 1)
    qe = torch.cat([fwd, inv], 0)
    B1 = int(d.num_nodes) * int(d.num_relations); B2 = int(d.num_nodes)
    qk = qe[:, 0] * B1 + qe[:, 1] * B2 + qe[:, 2]
    ek = d.edge_index[0] * B1 + d.edge_type * B2 + d.edge_index[1]
    keep = ~torch.isin(ek, qk)
    out = Data(edge_index=d.edge_index[:, keep], edge_type=d.edge_type[keep],
               num_nodes=d.num_nodes, num_relations=d.num_relations,
               target_edge_index=d.target_edge_index, target_edge_type=d.target_edge_type,
               relation_hypergraph=d.relation_hypergraph)
    out.hub_log_degree = d.hub_log_degree
    return out


def restore_vocab(name, split, n, R, edge_index, edge_type):
    raw = RAW_ROOT / name
    ents, rels = {}, {}
    for fname in ('train.txt', 'valid.txt'):
        for h, r, t in _lines(raw / fname):
            rels.setdefault(r, len(rels))
    if split in ('train', 'valid'):
        files = ('train.txt', 'valid.txt')
        observed_file = 'train.txt'
    else:
        files = ('train_ind.txt', 'valid_ind.txt', 'test_ind.txt')
        observed_file = 'train_ind.txt'
    for fname in files:
        for h, r, t in _lines(raw / fname):
            ents.setdefault(h, len(ents)); ents.setdefault(t, len(ents))
            rels.setdefault(r, len(rels))
    require(len(ents) == n and 2 * len(rels) == R, 'restored vocabulary dimensions differ')
    facts = [(ents[h], rels[r], ents[t]) for h, r, t in _lines(raw / observed_file)]
    actual = list(zip(edge_index[0, :len(facts)].tolist(), edge_type[:len(facts)].tolist(),
                      edge_index[1, :len(facts)].tolist()))
    require(actual == facts, 'vocabulary ID order does not reproduce observation graph')
    raw_files = [raw / f for f in files] + [raw / 'train.txt', raw / 'valid.txt']
    return ents, rels, raw_files


def export_graph(name, fam, out, root, cache_root, max_queries=None, batch_size=32):
    t0 = time.time()
    train, valid, test = load_graphs(name, fam, root)
    train_q = np.c_[train.target_edge_index[0].numpy(), train.target_edge_type.numpy(),
                    train.target_edge_index[1].numpy()]
    valid_q = np.c_[valid.target_edge_index[0].numpy(), valid.target_edge_type.numpy(),
                    valid.target_edge_index[1].numpy()]
    test_q = np.c_[test.target_edge_index[0].numpy(), test.target_edge_type.numpy(),
                   test.target_edge_index[1].numpy()]

    m = load_motif()
    train_z = make_z(train, train_q)
    test_z = make_z(test, test_q)
    d_train, _ = common.make_data(train_z, device='cuda')
    d_test, _ = common.make_data(test_z, device='cuda')
    graph_train, index_train, pcst_train = build_context(train_z, m, d_train)
    graph_test, index_test, pcst_test = build_context(test_z, m, d_test)

    splits = []
    for split, queries, graph, index, pcst, d in (
            ('train', train_q, graph_train, index_train, pcst_train, d_train),
            ('valid', valid_q, graph_train, index_train, pcst_train, d_train),
            ('test', test_q, graph_test, index_test, pcst_test, d_test)):
        if max_queries:
            queries = queries[:max_queries]
        observed = set(zip(map(int, graph.edge_index[0]), map(int, graph.edge_type),
                           map(int, graph.edge_index[1])))
        splits.append((split, queries, graph, index, pcst, d, observed))

    summary = {}
    for split, queries, graph, index, pcst, d, observed in splits:
        sub = export_split(name, split, queries, graph, index, pcst, m, d, observed,
                           cache_root, batch_size=batch_size)
        summary[split] = sub
        gc.collect(); torch.cuda.empty_cache()

    result = dict(graph=name, seconds=round(time.time() - t0, 1), splits=summary)
    write_json(out / name / 'stage2a_export_summary.json', result)
    print(json.dumps(result), flush=True)
    return result


def export_split(name, split, queries, graph, index, pcst, m, d, observed, cache_root,
                 batch_size=32):
    n = int(graph.n); R = int(graph.R)
    loo = (split == 'train')
    graph_name = f'{name}__{split}'

    install_dstar(m, d, DSTAR)

    rels_all = set()
    for h, r, t in queries:
        rels_all.add(int(r)); rels_all.add((int(r) + R // 2) % R)
    reps = compute_reps(m, d, rels_all)

    dim = int(m.entity_model.dims[-1])
    require(dim == DIM, 'entity representation dimension differs')

    arrays = {k: [] for k in ('topk_ids', 'topk_scores', 'topk_embs', 'head_embs', 'rel_embs',
                              'margin_12', 'head_ids', 'relation_ids', 'directions', 'query_ids',
                              'subg_node_ids', 'subg_node_embs', 'subg_rel_ids', 'subg_rel_embs')}
    n_ptr, r_ptr, records = [0], [0], []

    ent_cap = []
    h1 = m.entity_model.mlp.register_forward_pre_hook(
        lambda mod, inp: ent_cap.append(inp[0][..., :dim].detach().cpu().numpy()))

    try:
        for start in range(0, len(queries), batch_size):
            q = queries[start:start + batch_size]
            heads = torch.tensor([int(x[0]) for x in q], device='cuda', dtype=torch.long)
            rels_t = torch.tensor([int(x[1]) for x in q], device='cuda', dtype=torch.long)
            tails = torch.tensor([int(x[2]) for x in q], device='cuda', dtype=torch.long)
            qt = torch.stack([heads, tails, rels_t], dim=1)
            dd = leave_one_out(d, qt) if loo else d
            with torch.no_grad():
                t_batch, h_batch = tasks.all_negative(dd, qt)
                ent_cap.clear(); score_t = m(dd, t_batch); ent_t = ent_cap[-1].copy()
                ent_cap.clear(); score_h = m(dd, h_batch); ent_h = ent_cap[-1].copy()
            score_t = score_t.cpu().numpy(); score_h = score_h.cpu().numpy()
            for i, (h, r, t) in enumerate(q):
                h, r, t = int(h), int(r), int(t)
                fact_id = start + i
                r_inv = (r + R // 2) % R
                banned = None
                if loo:
                    cf = (h, r, t) if r < R // 2 else (t, r - R // 2, h)
                    fid = index.fact_id.get(cf)
                    banned = [fid] if fid is not None else None
                for direction, logits, ent, anchor, arel in (
                        (0, score_t[i], ent_t[i], h, r),
                        (1, score_h[i], ent_h[i], t, r_inv)):
                    out_r = pcst.retrieve(anchor, arel, logits, banned_facts=banned)
                    sel = out_r['selected_fact_ids']
                    focus = out_r['focus_candidates']
                    topk_ids = select_topk(logits, anchor, arel, observed, k=K)
                    topk_scores = logits[topk_ids].astype(np.float32)
                    topk_embs = ent[topk_ids].astype(np.float32)
                    head_emb = ent[anchor].astype(np.float32)
                    rel_rep = reps[arel]
                    rel_emb = rel_rep[arel].astype(np.float32)

                    facts = [dict(triple=list(map(int, index.facts[fid])),
                                  canonical_fact_id=int(fid), is_inverse=False)
                             for fid in sel]
                    nodes = sorted({node for f in facts for node in (f['triple'][0], f['triple'][2])})
                    relations = sorted({rel for f in facts for rel in (f['triple'][1], f['triple'][1] + R // 2)})

                    sel_set = set(sel)
                    paths_out = {}
                    for c in focus:
                        paths_out[str(c)] = []
                    for c in focus:
                        for path in out_r['paths'].get(c, []):
                            if not frozenset(index.canonical(path)) <= sel_set:
                                continue
                            edges = []
                            for e in path:
                                u = int(graph.edge_index[0, e]); rel = int(graph.edge_type[e])
                                v = int(graph.edge_index[1, e])
                                edges.append([u, rel, v, int(rel >= R // 2)])
                            node_ids = [anchor] + [int(graph.edge_index[1, e]) for e in path]
                            deg_q = [float(pcst.degree_quantile[nd]) for nd in node_ids]
                            paths_out[str(c)].append(dict(
                                hops=len(path), facts=edges,
                                canonical_fact_ids=[int(index.directed_to_id[e]) for e in path],
                                b2_grounding=float(out_r['grounded'][path]),
                                intermediate_nodes=[int(graph.edge_index[1, e]) for e in path[:-1]],
                                deg_quantile=deg_q))
                    evidence_mask = [int(bool(paths_out.get(str(c)))) for c in topk_ids]
                    messages = set()
                    for f in facts:
                        hh, rr, tt = f['triple']
                        messages.update(((hh, rr, tt), (tt, rr + R // 2, hh)))
                    counts = dict(canonical_facts=len(facts), original_directed_facts=len(facts),
                                  message_edges=len(messages), paths=sum(map(len, paths_out.values())))
                    query_id = f'{name}:{fact_id}:{direction}'
                    rec = dict(query_id=query_id, graph_id=graph_name, head_id=anchor, relation_id=arel,
                               prediction_direction=direction, grounded_pcst_version='v2',
                               num_relations=R, facts=facts, paths=paths_out, evidence_mask=evidence_mask,
                               candidate_policy='observed_only_filter_no_test_siblings', counts=counts)
                    records.append(rec)

                    arrays['topk_ids'].append(topk_ids)
                    arrays['topk_scores'].append(topk_scores)
                    arrays['topk_embs'].append(topk_embs)
                    arrays['head_embs'].append(head_emb)
                    arrays['rel_embs'].append(rel_emb)
                    arrays['margin_12'].append(topk_scores[0] - topk_scores[1])
                    arrays['head_ids'].append(anchor)
                    arrays['relation_ids'].append(arel)
                    arrays['directions'].append(direction)
                    arrays['query_ids'].append(query_id)
                    arrays['subg_node_ids'].extend(nodes)
                    arrays['subg_node_embs'].extend(ent[nodes].astype(np.float32))
                    arrays['subg_rel_ids'].extend(relations)
                    arrays['subg_rel_embs'].extend(rel_rep[relations].astype(np.float32))
                    n_ptr.append(n_ptr[-1] + len(nodes))
                    r_ptr.append(r_ptr[-1] + len(relations))
    finally:
        h1.remove()

    arrays['subg_node_ptr'] = np.asarray(n_ptr, np.int64)
    arrays['subg_rel_ptr'] = np.asarray(r_ptr, np.int64)
    floats = {'topk_scores', 'topk_embs', 'head_embs', 'rel_embs', 'margin_12',
              'subg_node_embs', 'subg_rel_embs'}
    arrays = {k: np.asarray(v, dtype=np.float32 if k in floats else str if k == 'query_ids' else np.int64)
              for k, v in arrays.items()}
    arrays['subg_node_embs'] = arrays['subg_node_embs'].reshape(-1, DIM)
    arrays['subg_rel_embs'] = arrays['subg_rel_embs'].reshape(-1, DIM)

    ents, rels_vocab, raw_files = restore_vocab(name, split, n, R, graph.edge_index, graph.edge_type)
    text = build_text_vocab(name, ents, rels_vocab, OFFICIAL_ROOT, raw_files)

    src_dir = E / 'motif_pcst_krlm_s3/src'
    manifest = dict(
        graph_name=graph_name,
        dataset_sha256=graph.key,
        observation_graph_sha256=graph.key,
        embedding_source='motif_b2_dstar',
        backbone_checkpoint_sha256=sha256(WS / 'weights/motif/B2_s1024_step1000.pth'),
        grounded_pcst_version='v2',
        grounded_pcst_config_hash=digest(dict(sorted(pcst.cfg.items()))),
        num_entities=n, num_relations=R, num_queries=len(records),
        candidate_k=K, embedding_dim=DIM, path_max_hops=3, evidence_budget=32,
        has_entity_text=not text['anonymous_graph'],
        creation_code_commit=_git_head(),
        allowed_observation_sha256=observation_digest(observed),
        source_asset_hashes={
            'src/cache_validator.py': sha256(src_dir / 'cache_validator.py'),
            'src/grounded_pcst_v2_standalone.py': sha256(src_dir / 'grounded_pcst_v2_standalone.py'),
        },
        capabilities=dict(entity_features=True, relation_features=True, subgraph_features=True),
        score_semantics='raw_logits', candidate_policy='observed_only_filter_no_test_siblings',
        run_kind='stage2a_full_export',
        source_split_policy='GraIL inductive split: train/valid share train graph, test uses *_ind graph.',
        created_run_id=f'stage2a_{name}_{split}_{time.strftime("%Y%m%d_%H%M%S")}',
    )
    manifest['source_asset_hashes'].update(text['sources'])

    cache = write_cache(Path(cache_root), manifest, arrays, records, text, observed)
    return dict(graph=graph_name, queries=len(records), cache=str(cache),
                mean_facts=float(np.mean([len(r['facts']) for r in records])),
                mean_paths=float(np.mean([r['counts']['paths'] for r in records])))


def _git_head():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(WS),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return 'unknown'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--graphs', nargs='+', default=[g for g, _ in GRAPHS])
    ap.add_argument('--max-queries', type=int, default=None)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--root', default=str(WS / 'run/stage2a_ds_final'))
    ap.add_argument('--out', default='/root/autodl-tmp/krlm_4090_workspace/work/cache_stage2a')
    ap.add_argument('--cache-root', default='/root/autodl-tmp/krlm_4090_workspace/work/cache_stage2a/cache_krlm')
    args = ap.parse_args()
    for name, fam in GRAPHS:
        if name in args.graphs:
            export_graph(name, fam, Path(args.out), Path(args.root), Path(args.cache_root),
                         args.max_queries, args.batch_size)


if __name__ == '__main__':
    main()
