import functools
from pathlib import Path
import torch
import transformers.configuration_utils  # torch2.1 Dynamo + Transformers lazy import boundary
from transformers import LlamaConfig
from experiments.motif_pcst_krlm_s3.src.krlm_official_loader import load_krlm_official_modules
from experiments.motif_pcst_krlm_s3.src.phase05_tiny_model import OfficialTinyClosure,read_real_batch

ROOT=Path(__file__).resolve().parents[1]
OFFICIAL=Path('/mnt/d/motif-phase4-work/motif-pcst-api-poc-20261117-codex/third_party_sources/KRLM')


@functools.lru_cache(None)
def official():
    return load_krlm_official_modules(OFFICIAL)


def config(gqa=False):
    return LlamaConfig(num_hidden_layers=4,hidden_size=128,intermediate_size=256,vocab_size=512,
                       num_attention_heads=4,num_key_value_heads=2 if gqa else 4,
                       attention_dropout=0.,hidden_act='silu',pad_token_id=0,use_cache=False)


def tiny(gqa=False,variant='K5',mode='every_layer'):
    torch.manual_seed(20261125)
    return OfficialTinyClosure(official(),config(gqa),variant,mode)


@functools.lru_cache(None)
def batch(device='cpu'):
    return read_real_batch(device)
