#!/usr/bin/env python3
"""Inspect trusted official PT weights with weights_only=True; no LLM allocation."""
import io,json,re,zipfile
from pathlib import Path
import torch
root=Path(__file__).resolve().parents[1]
with zipfile.ZipFile(root/'weights/krlm_official/dataset_and_PTweight_GoogleDrive.zip') as z:
    names=[n for n in z.namelist() if n.endswith('/model.pth')]
    assert len(names)==1
    sd=torch.load(io.BytesIO(z.read(names[0])),map_location='cpu',weights_only=True)
assert len(sd)==179
assert all(isinstance(v,torch.Tensor) and v.dtype==torch.float32 for v in sd.values())
layers=sorted({int(m.group(1)) for k in sd for m in [re.search(r'layers\.(\d+)\.self_attn\.structure_[qv]_proj\.weight$',k)] if m})
assert layers==list(range(0,32,3)),layers
print('PASS 179 FP32 tensors; structure_fq=3; layers',layers)
print('Next: construct the target Llama adapter with these explicit layer IDs and report every missing/unexpected/shape-mismatched key. No PT load into an LLM has been verified by this inspection.')
