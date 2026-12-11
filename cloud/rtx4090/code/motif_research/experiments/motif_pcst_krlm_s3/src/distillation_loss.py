"""Fixed lambda=.5, one-way frozen structural teacher; no target-based selection."""
import hashlib
import torch
from torch.nn import functional as F


def hybrid_distillation_loss(language_logits,structure_logits,targets=None):
    teacher=structure_logits.detach().float()
    student=language_logits.float()
    # Without gold supervision, source-free closure uses the frozen teacher's
    # argmax as a pseudo-label. This is NOT task-accuracy training/evaluation.
    labels=teacher.argmax(-1) if targets is None else targets
    ce=F.cross_entropy(student,labels)
    kl=F.kl_div(F.log_softmax(student,-1),F.softmax(teacher,-1),reduction='batchmean')
    return .5*ce+.5*kl,dict(ce=ce,kl=kl)


def freeze_and_allow(model):
    allowed=[]
    for name,parameter in model.named_parameters():
        plugin=name.startswith(('path_encoder.','memory.'))
        prediction=name.startswith(('predictor.tail_context_retriever.','predictor.mlp.','predictor.down_scaling_hidden.','predictor.text_aggregator_tail.','predictor.up_scaling_ent_rel_graph.'))
        krl=False
        if name.startswith('llm.model.layers.') and '.structure_' in name:
            krl=int(name.split('.')[3]) in model.llm.injected_layer_ids
        train=plugin or prediction or krl
        parameter.requires_grad_(train)
        if train:
            allowed.append(name)
    return allowed


def parameter_hashes(model,frozen_only=True):
    return {name:hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for name,p in model.named_parameters() if not frozen_only or not p.requires_grad}


def gradient_summary(model):
    groups={key:dict(norm=0.,missing=0,finite=True,parameter_norms={}) for key in ('path_encoder','memory_projection','alpha_gate','krl','predictor')}
    for name,p in model.named_parameters():
        key='path_encoder' if name.startswith('path_encoder.') else 'alpha_gate' if name=='memory.alpha' else 'memory_projection' if name.startswith('memory.') else 'krl' if '.structure_' in name and p.requires_grad else 'predictor' if name.startswith('predictor.') and p.requires_grad else None
        if key is None:
            continue
        group=groups[key]
        if p.grad is None:
            group['missing']+=1
            group['parameter_norms'][name]=None
        else:
            norm=float(p.grad.detach().float().norm())
            group['norm']+=norm
            group['parameter_norms'][name]=norm
            group['finite'] &= bool(torch.isfinite(p.grad).all())
    return groups
