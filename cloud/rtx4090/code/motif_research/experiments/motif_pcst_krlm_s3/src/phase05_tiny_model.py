"""Real official decoder/attention on frozen CSR features; no test-label input."""
import json
import sys
import types
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .cache_inputs import encoder_inputs
from .cache_validator import sha256,validate_cache
from .path_tree_encoder import MotifPathTreeEncoder
from .hybrid_memory import ResidualHybridMemory,SlotSplitHybridMemory
from .krlm_official_adapter import build_official_llm
from .distillation_loss import freeze_and_allow

ROOT=Path(__file__).resolve().parents[1]


def host_path(value):
    return Path(value.replace('/mnt/d/','D:/',1)) if sys.platform=='win32' else Path(value)


def bytes_tokens(text,length=12):
    return ([1]+[int(b)+4 for b in text.encode('utf-8')]+[2])[:length]


def read_real_batch(device='cpu', *, tokenize=bytes_tokens):
    """One disjoint union of the 16 observed evidence subgraphs + candidates.

    No gold targets opened. Compact graph nodes preserve candidate order and
    actual observed edge directions. Relations are actual query-conditioned CSR.
    """
    index=json.loads((ROOT/'results/real_cache_index.json').read_text(encoding='utf-8'))
    samples=[]
    for entry in index['exports']:
        cache=host_path(entry['cache'])
        manifest=json.loads((cache/'manifest.json').read_text(encoding='utf-8'))
        proof_path=host_path(entry['proof'])
        proof=json.loads(proof_path.read_text(encoding='utf-8'))
        if sha256(cache/'manifest.json')!=proof['cache_manifest_sha256']:
            raise ValueError('Phase 0 manifest changed')
        with np.load(proof_path.parent/'allowed_observation.npz',allow_pickle=False) as z:
            observed=set(map(tuple,z['triples'].tolist()))
        _,a,records=validate_cache(cache,manifest,observed)
        vocab_file=ROOT/'results/phase05_vocab_check'/entry['graph']/'text_vocab.json'
        vocab=json.loads((vocab_file if vocab_file.exists() else cache/'text_vocab.json').read_text(encoding='utf-8'))
        for row,record in enumerate(records):
            samples.append((a,row,record,vocab))
    # Build path batches from each graph independently, then pad path count.
    path_data=[]
    for entry in index['exports']:
        cache=host_path(entry['cache'])
        with np.load(cache/'struct_cache.npz',allow_pickle=False) as z:
            a={key:z[key] for key in z.files}
        records=[json.loads(line) for line in (cache/'pcst_evidence.jsonl').read_text(encoding='utf-8').splitlines()]
        path_data.append(encoder_inputs(a,records))
    maximum=max(x['hop_mask'].shape[2] for x in path_data)
    paths={}
    for key in ('nodes','relations','grounding','deg_quantile','hop_mask'):
        parts=[]
        for part in path_data:
            value=part[key]; shape=list(value.shape); shape[2]=maximum
            padded=torch.zeros(shape,dtype=value.dtype)
            padded[:,:,:value.shape[2]]=value
            parts.append(padded)
        paths[key]=torch.cat(parts).to(device)
    node_maps=[]; relation_maps=[]; node_names=[]; edges=[]; edge_relations=[]
    offset=0; direct_relations=0
    for q,(a,row,record,vocab) in enumerate(samples):
        ns=slice(a['subg_node_ptr'][row],a['subg_node_ptr'][row+1])
        rs=slice(a['subg_rel_ptr'][row],a['subg_rel_ptr'][row+1])
        node_ids=sorted(set(map(int,a['subg_node_ids'][ns]))|set(map(int,a['topk_ids'][row]))|{record['head_id']})
        node_map={n:offset+i for i,n in enumerate(node_ids)}; offset+=len(node_ids)
        base_rels=sorted({int(r)%(record['num_relations']//2) for r in a['subg_rel_ids'][rs]}|{record['relation_id']%(record['num_relations']//2)})
        relation_map={r:direct_relations+i for i,r in enumerate(base_rels)}; direct_relations+=len(base_rels)
        node_maps.append(node_map); relation_maps.append(relation_map)
        node_names.extend(vocab['entities'].get(str(n),{}).get('name','unknown entity') for n in node_ids)
    b=len(samples); relation_features=torch.zeros(b,2*direct_relations,64)
    head_ids=[]; head_features=[]; query_relations=[]; candidate_ids=[]; candidates=[]; scores=[]; evidence_masks=[]; prompts=[]
    for q,(a,row,record,vocab) in enumerate(samples):
        node_map,rel_map=node_maps[q],relation_maps[q]
        rs=slice(a['subg_rel_ptr'][row],a['subg_rel_ptr'][row+1])
        half=record['num_relations']//2
        for rid,feature in zip(a['subg_rel_ids'][rs],a['subg_rel_embs'][rs]):
            rid=int(rid)
            mapped=rel_map[rid%half]+(direct_relations if rid>=half else 0)
            relation_features[q,mapped]=torch.from_numpy(feature)
        qr=record['relation_id']
        mapped_qr=rel_map[qr%half]+(direct_relations if qr>=half else 0)
        relation_features[q,mapped_qr]=torch.from_numpy(a['rel_embs'][row])
        for fact in record['facts']:
            h,r,t=fact['triple']; mapped=rel_map[r]
            edges.extend(((node_map[h],node_map[t]),(node_map[t],node_map[h])))
            edge_relations.extend((mapped,mapped+direct_relations))
        head_ids.append(node_map[record['head_id']]); query_relations.append(mapped_qr)
        head_features.append(a['head_embs'][row])
        candidate_ids.append([node_map[int(n)] for n in a['topk_ids'][row]])
        candidates.append(a['topk_embs'][row]); scores.append(a['topk_scores'][row]); evidence_masks.append(record['evidence_mask'])
        head_name=vocab['entities'].get(str(record['head_id']),{}).get('name','unknown entity')
        rel_name=vocab['relations'].get(str(qr),{}).get('name','unknown relation')
        prompts.append(tokenize('Query '+head_name+' '+rel_name+' answer',length=24))
    from torch_geometric.data import Data
    def t(value,dtype=None):
        return torch.as_tensor(np.asarray(value),dtype=dtype,device=device)
    graph=Data(edge_index=t(edges,torch.long).T.contiguous(),edge_type=t(edge_relations,torch.long),num_nodes=offset,num_relations=2*direct_relations)
    maxlen=max(map(len,prompts)); tokens=torch.zeros(b,maxlen,dtype=torch.long,device=device); token_mask=torch.zeros_like(tokens)
    for row,ids in enumerate(prompts):
        tokens[row,:len(ids)]=t(ids,torch.long); token_mask[row,:len(ids)]=1
    entity_tokens=[tokenize(name,length=8) for name in node_names]
    max_entity=max(map(len,entity_tokens)); et=torch.zeros(offset,max_entity,dtype=torch.long,device=device); em=torch.zeros(offset,max_entity,1,device=device)
    for row,ids in enumerate(entity_tokens):
        et[row,:len(ids)]=t(ids,torch.long); em[row,:len(ids)]=1
    heads=t(head_ids,torch.long); relations=t(query_relations,torch.long); ids=t(candidate_ids,torch.long)
    triples=torch.stack((heads[:,None].expand_as(ids),ids,relations[:,None].expand_as(ids)),-1)
    return dict(candidates=t(candidates,torch.float32).detach(),structure_scores=t(scores,torch.float32).detach(),
                evidence_mask=t(evidence_masks,torch.bool),paths=paths,graph=graph,relation_features=relation_features.to(device).detach(),
                head_ids=heads,head_features=t(head_features,torch.float32).detach(),query_relations=relations,candidate_ids=ids,triples=triples,
                token_ids=tokens,token_mask=token_mask,entity_tokens=dict(input_ids=et,attention_mask=em),
                queries=[r[2]['query_id'] for r in samples])


def install_native_sum_backend(decoder):
    """Native KRLM Triton sum orientation, using small differentiable torch ops.

    Keeps real EntityNBFNet/bellmanford/layer projections/update; avoids triggering
    a C++ build merely importing .rspmm on this tiny graph. Tested against dense
    reference, explicitly not advertised as the official fused kernel benchmark.
    """
    def message_and_aggregate(self,edge_index,input,relation,boundary,edge_type,edge_weight,index,dim_size):
        receiver,sender=edge_index
        message=input[:,sender]*relation[:,edge_type]*edge_weight[None,:,None]
        result=torch.zeros_like(boundary)
        result.index_add_(1,receiver,message)
        return result+boundary
    for layer in decoder.layers:
        layer.message_and_aggregate=types.MethodType(message_and_aggregate,layer)


class OfficialTinyClosure(nn.Module):
    def __init__(self,modules,config,variant='K5',injection_mode='every_layer'):
        super().__init__()
        self.variant=variant
        self.llm=build_official_llm(modules,config,64,injection_mode)
        args=types.SimpleNamespace(device='cpu',dim=64,aggregate_func_nbf='sum',aggregate_func_text='mean')
        cfg=types.SimpleNamespace(model=types.SimpleNamespace(entity_model=dict(input_dim=64,hidden_dims=[64,64],
              message_func='distmult',aggregate_func='sum',short_cut=True,layer_norm=True)))
        self.predictor=modules.prediction.LQLModel(args,cfg,llm=self.llm,kgmodel=None)
        install_native_sum_backend(self.predictor.tail_context_retriever)
        if variant!='K1':
            self.path_encoder=MotifPathTreeEncoder(64,32,use_tree_gnn=False)
            self.memory=SlotSplitHybridMemory(64,32,40,10) if variant=='K4' else ResidualHybridMemory(64,32)
        self.allowlist=freeze_and_allow(self)

    def memory_inputs(self,batch):
        base=batch['candidates']
        if self.variant=='K1':
            return base,torch.ones(base.shape[:2],dtype=torch.bool,device=base.device)
        # Evidence encoders/projections are stable FP32 islands; the real
        # official attention projection boundary is exercised under autocast.
        with torch.autocast(base.device.type,enabled=False):
            encoded=self.path_encoder(**batch['paths'])
            mask=batch['evidence_mask'] if self.variant!='K1+' else torch.zeros_like(batch['evidence_mask'])
            if self.variant=='K4':
                return self.memory(base,encoded,mask)
            return self.memory(base,encoded,mask),torch.ones_like(mask)

    def forward(self,batch,memory_override=None):
        memory,valid=self.memory_inputs(batch) if memory_override is None else memory_override
        device=batch['candidates'].device
        self.predictor.device=device; self.predictor.args.device=device
        self.predictor.text_aggregator_head.device=device
        self.predictor.text_aggregator_tail.device=device
        embedded=self.llm.get_input_embeddings()(batch['token_ids'])
        # Real official graph-to-token projection, one head feature per query.
        embedded=embedded.clone()
        embedded[:,1]=self.predictor.up_scaling_ent_rel_graph(batch['head_features']).to(embedded.dtype)
        outputs=self.llm(inputs_embeds=embedded,attention_mask=batch['token_mask'],structure_embeddings=memory,
                         memory_valid_mask=valid,output_hidden_states=True,use_cache=False,return_dict=True)
        with torch.autocast(device.type,enabled=False):
            hidden=outputs.hidden_states[-1][torch.arange(len(memory),device=device),batch['token_mask'].sum(-1)-1].float()
            hr=self.predictor.down_scaling_hidden(hidden)
            self.predictor.bs=len(memory)
            self.predictor.entity2orgTokens=batch['entity_tokens']
            # Train decoder parameters in eval mode to avoid altering G_obs via
            # remove_easy_edges/rebuilding hypergraphs from pseudo-label tuples.
            self.predictor.tail_context_retriever.eval()
            logits=self.predictor.get_target_embedding(self.llm.lm_head.weight.detach(),batch['graph'],hr,
                       batch['relation_features'],batch['head_ids'],batch['query_relations'],batch['triples'],
                       self.predictor.text_aggregator_tail)
        return logits
