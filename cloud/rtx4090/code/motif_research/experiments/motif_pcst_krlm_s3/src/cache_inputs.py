"""Convert compact offline CSR caches into masked path/tree tensors."""
import numpy as np
import torch


def encoder_inputs(arrays, records, device='cpu'):
    q, k, dim = arrays['topk_embs'].shape
    paths_per_slot = max([1] + [len(pp) for rec in records for pp in rec['paths'].values()])
    nodes = np.zeros((q,k,paths_per_slot,4,dim), np.float32)
    relations = np.zeros((q,k,paths_per_slot,3,dim), np.float32)
    grounding = np.zeros((q,k,paths_per_slot), np.float32)
    degree = np.zeros((q,k,paths_per_slot,4), np.float32)
    mask = np.zeros((q,k,paths_per_slot,3), bool)
    path_nodes = np.zeros((q,k,paths_per_slot,4), np.int64)
    tree_nodes, tree_edges, tree_relations = [], [], []
    offset = 0
    for row, rec in enumerate(records):
        ns = slice(arrays['subg_node_ptr'][row], arrays['subg_node_ptr'][row+1])
        rs = slice(arrays['subg_rel_ptr'][row], arrays['subg_rel_ptr'][row+1])
        nids, rids = arrays['subg_node_ids'][ns], arrays['subg_rel_ids'][rs]
        ne, re = arrays['subg_node_embs'][ns], arrays['subg_rel_embs'][rs]
        ni, ri = {int(v):i for i,v in enumerate(nids)}, {int(v):i for i,v in enumerate(rids)}
        tree_nodes.extend(ne)
        # Expand both message directions; relations include the inverse channel.
        for fact in rec['facts']:
            h,r,t = fact['triple']
            # Relation CSR includes forward and inverse, whose offset is supplied
            # by the manifest by the caller; use record's explicit vocabulary.
            inverse = r + rec['num_relations']//2
            for u,rel,v in ((h,r,t),(t,inverse,h)):
                tree_edges.append((offset+ni[u],offset+ni[v]))
                tree_relations.append(re[ri[rel]])
        for slot, cid in enumerate(arrays['topk_ids'][row]):
            for pi, path in enumerate(rec['paths'].get(str(int(cid)), [])):
                edges = path['facts']
                node_ids = [edges[0][0]] + [e[2] for e in edges]
                for j,node in enumerate(node_ids):
                    nodes[row,slot,pi,j] = ne[ni[node]]
                    path_nodes[row,slot,pi,j] = offset+ni[node]
                for j,edge in enumerate(edges):
                    relations[row,slot,pi,j] = re[ri[edge[1]]]
                length = len(edges)
                grounding[row,slot,pi] = path['b2_grounding']
                degree[row,slot,pi,:length+1] = path['deg_quantile']
                mask[row,slot,pi,:length] = True
        offset += len(nids)
    def tensor(value):
        return torch.as_tensor(value, device=device)
    return dict(nodes=tensor(nodes), relations=tensor(relations), grounding=tensor(grounding),
                deg_quantile=tensor(degree), hop_mask=tensor(mask),
                tree=dict(node_embs=tensor(np.asarray(tree_nodes,np.float32).reshape(-1,dim)),
                          edge_index=tensor(np.asarray(tree_edges,np.int64).reshape(-1,2).T.copy()),
                          rel_embs=tensor(np.asarray(tree_relations,np.float32).reshape(-1,dim)),
                          path_nodes=tensor(path_nodes)))
