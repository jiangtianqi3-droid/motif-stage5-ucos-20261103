"""Subclasses and instance hooks around real official attention/decoder classes."""
import contextvars
import math
from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

MEMORY=contextvars.ContextVar('krlm_official_memory',default=(None,None))


def injection_plan(config,mode):
    if mode=='official_default':
        config.structure_fq=4  # configs.py train_args default; no argparse side effects
        ids=list(range(0,config.num_hidden_layers,4))
    elif mode=='every_layer':
        config.structure_fq=1
        ids=list(range(config.num_hidden_layers))
    elif mode=='top_half_only':
        config.structure_fq=1
        ids=list(range(config.num_hidden_layers//2,config.num_hidden_layers))
    else:
        raise ValueError('unknown structure injection mode')
    config.injected_layer_ids=ids
    config.injection_mode=mode
    return ids


def official_attention_class(official):
    class MaskedGQAAttention(official.LlamaAttention):
        def __init__(self,config,layer_idx,dim,enabled):
            # Construct the official projections for every layer, then select
            # active injections explicitly, independent of modulo-only logic.
            old=config.structure_fq; config.structure_fq=1
            try:
                super().__init__(config,layer_idx=layer_idx,NBFdim=dim)
            finally:
                config.structure_fq=old
            if dim % self.num_key_value_heads or self.num_heads % self.num_key_value_heads:
                raise ValueError('memory dim / GQA head groups incompatible')
            self.inject_memory=enabled
            needed=self.num_heads*self.head_NBFdim
            if self.structure_q_proj.out_features!=needed:
                previous=self.structure_q_proj
                replacement=nn.Linear(self.hidden_size,needed,bias=config.attention_bias)
                with torch.no_grad():
                    replacement.weight.copy_(previous.weight.reshape(self.num_key_value_heads,self.head_NBFdim,-1).repeat_interleave(self.num_key_value_groups,0).reshape_as(replacement.weight))
                    if previous.bias is not None:
                        replacement.bias.copy_(previous.bias.reshape(self.num_key_value_heads,-1).repeat_interleave(self.num_key_value_groups,0).reshape(-1))
                self.structure_q_proj=replacement

        def forward(self,hidden_states,attention_mask=None,position_ids=None,past_key_value=None,
                    output_attentions=False,use_cache=False,cache_position=None,position_embeddings=None,
                    structure_embeddings=None,memory_valid_mask=None,**kwargs):
            b,length,_=hidden_states.shape
            context_memory,context_mask=MEMORY.get()
            memory=structure_embeddings if structure_embeddings is not None else context_memory
            valid=memory_valid_mask if memory_valid_mask is not None else context_mask
            def heads(x,count,dim):
                return x.reshape(b,-1,count,dim).transpose(1,2)
            # All parameters remain FP32; autocast owns GEMM output dtype.
            x=hidden_states.to(self.q_proj.weight.dtype)
            query=heads(self.q_proj(x),self.num_heads,self.head_dim)
            key=heads(self.k_proj(x),self.num_key_value_heads,self.head_dim)
            value=heads(self.v_proj(x),self.num_key_value_heads,self.head_dim)
            cos,sin=position_embeddings if position_embeddings is not None else self.rotary_emb(value,position_ids)
            query,key=official.apply_rotary_pos_emb(query,key,cos,sin)
            if past_key_value is not None:
                key,value=past_key_value.update(key,value,self.layer_idx,{'sin':sin,'cos':cos,'cache_position':cache_position})
            key=official.repeat_kv(key,self.num_key_value_groups)
            value=official.repeat_kv(value,self.num_key_value_groups)
            logits=query.float()@key.float().transpose(-1,-2)/math.sqrt(self.head_dim)
            if attention_mask is not None:
                logits=logits+attention_mask[:,:,:,:key.shape[-2]].float()
            else:
                causal=torch.ones(length,key.shape[-2],device=x.device,dtype=torch.bool).triu(1+key.shape[-2]-length)
                logits=logits.masked_fill(causal,-torch.inf)
            if self.inject_memory:
                if memory is None:
                    raise ValueError('active official injection requires real memory')
                if valid is None:
                    valid=torch.ones(memory.shape[:2],dtype=torch.bool,device=memory.device)
                if valid.dtype!=torch.bool or valid.shape!=memory.shape[:2]:
                    raise ValueError('memory_valid_mask must be bool [B,K]')
                # Remove masked garbage BEFORE projections, preventing Inf*0
                # and ensuring backward is identical to zero-padding as well.
                safe=torch.where(valid.unsqueeze(-1),memory,torch.zeros_like(memory)).to(self.structure_v_proj.weight.dtype)
                sq=heads(self.structure_q_proj(x),self.num_heads,self.head_NBFdim)
                sk=official.repeat_kv(heads(safe,self.num_key_value_heads,self.head_NBFdim),self.num_key_value_groups)
                sv=official.repeat_kv(heads(self.structure_v_proj(safe),self.num_key_value_heads,self.head_dim),self.num_key_value_groups)
                memory_logits=sq.float()@sk.float().transpose(-1,-2)/math.sqrt(self.head_dim)
                memory_logits=memory_logits.masked_fill(~valid[:,None,None,:],-torch.inf)
                logits=torch.cat((memory_logits,logits),-1)
                value=torch.cat((sv.to(value.dtype),value),-2)
            nonempty=torch.isfinite(logits).any(-1,keepdim=True)
            logits=torch.where(nonempty,logits,torch.zeros_like(logits))
            weights=logits.softmax(-1).to(value.dtype)
            weights=torch.where(nonempty,weights,torch.zeros_like(weights))
            weights=F.dropout(weights,p=self.attention_dropout,training=self.training)
            out=(weights@value).transpose(1,2).contiguous().reshape(b,length,-1)
            out=self.o_proj(out.to(self.o_proj.weight.dtype))
            return out,weights if output_attentions else None,past_key_value
    return MaskedGQAAttention


def build_official_llm(modules,config,dim=64,injection_mode='every_layer'):
    official=modules.llama
    ids=injection_plan(config,injection_mode)
    config._attn_implementation='eager'
    config.use_cache=False
    Attention=official_attention_class(official)

    class AdaptedOfficialLlama(official.LlamaForKGReasoning):
        def forward(self,*args,memory_valid_mask=None,structure_embeddings=None,**kwargs):
            token=MEMORY.set((structure_embeddings,memory_valid_mask))
            try:
                return super().forward(*args,structure_embeddings=structure_embeddings,**kwargs)
            finally:
                MEMORY.reset(token)

        def gradient_checkpointing_enable(self,gradient_checkpointing_kwargs=None):
            options=dict(gradient_checkpointing_kwargs or {'use_reentrant':False})
            super().gradient_checkpointing_enable(gradient_checkpointing_kwargs=options)
            def with_memory(function,*values):
                memory,mask=MEMORY.get()
                if memory is None:
                    raise ValueError('checkpoint lost explicit memory')
                if mask is None:
                    mask=torch.ones(memory.shape[:2],dtype=torch.bool,device=memory.device)
                hidden=values[0]
                # Reentrant checkpoint needs a grad input even with all base
                # weights frozen; this does not unfreeze any base parameter.
                if options.get('use_reentrant',False) and not hidden.requires_grad and not memory.requires_grad:
                    hidden=hidden.detach().requires_grad_(True)
                names=('attention_mask','position_ids','past_key_value','output_attentions','use_cache','cache_position','position_embeddings')
                layer_kwargs=dict(zip(names,values[1:]))
                def run(h,m,v):
                    return function(h,**layer_kwargs,structure_embeddings=m,memory_valid_mask=v)
                return checkpoint(run,hidden,memory,mask,**options)
            self.model._gradient_checkpointing_func=with_memory
    model=AdaptedOfficialLlama(config,dim=dim)
    for i,layer in enumerate(model.model.layers):
        original=layer.self_attn
        replacement=Attention(config,i,dim,i in ids)
        # Native-shaped projections copy exactly. GQA Q was expanded by the
        # subclass; copy its existing native rows via grouped repetition.
        state=original.state_dict(); destination=replacement.state_dict()
        for name,tensor in state.items():
            if name in destination and tensor.shape==destination[name].shape:
                destination[name]=tensor
            elif name in ('structure_q_proj.weight','structure_q_proj.bias'):
                # Preserve native PT Q projection groups when expanding KV-sized
                # structure queries into Hq-sized GQA queries.
                shape=(replacement.num_key_value_heads,replacement.head_NBFdim)+tuple(tensor.shape[1:])
                destination[name]=tensor.reshape(shape).repeat_interleave(replacement.num_key_value_groups,0).reshape_as(destination[name])
        replacement.load_state_dict(destination)
        layer.self_attn=replacement
    model.injected_layer_ids=ids
    return model


def simulate_nf4_frozen_linears(model):
    """Numerical NF4 codebook simulation, FP32 storage; NOT bitsandbytes NF4.

    Base frozen linears only. No memory saving or real NF4 kernel claim.
    """
    codebook=torch.tensor([-1.,-.6961928,-.5250731,-.3949175,-.2844414,-.1847734,-.09105,0.,.0795803,.1609302,.2461123,.3379152,.4407098,.562617,.7229568,1.])
    count=0
    with torch.no_grad():
        for name,module in model.named_modules():
            if isinstance(module,nn.Linear) and 'structure_' not in name:
                flat=module.weight.flatten()
                scale=flat.abs().max().clamp_min(1e-12)
                indices=(flat[:,None]/scale-codebook.to(flat.device)[None]).abs().argmin(-1)
                module.weight.copy_((codebook.to(flat.device)[indices]*scale).reshape_as(module.weight))
                count+=1
    return count
