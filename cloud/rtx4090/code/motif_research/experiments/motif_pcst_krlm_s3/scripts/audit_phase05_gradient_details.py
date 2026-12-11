"""Supplement matrix group checks with separate Wp/bp gradient witnesses."""
import json
import torch
import transformers.configuration_utils
from run_phase05_closure import run,dump,ROOT
from experiments.motif_pcst_krlm_s3.src.krlm_official_loader import load_krlm_official_modules
from experiments.motif_pcst_krlm_s3.src.phase05_tiny_model import read_real_batch


def main():
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    modules=load_krlm_official_modules('/mnt/d/motif-phase4-work/motif-pcst-api-poc-20261117-codex/third_party_sources/KRLM')
    batches={device:read_real_batch(device) for device in ('cpu','cuda')}
    rows=[]
    for gqa in (False,True):
        for device,precision in (('cpu','fp32'),('cuda','bf16'),('cuda','fp16')):
            result,_=run(modules,batches[device],gqa,'K5',device,precision,'nonreentrant')
            zero=result['history'][0]['gradients']; one=result['history'][1]['gradients']
            for name in ('memory.projection.weight','memory.projection.bias'):
                assert zero['memory_projection']['parameter_norms'][name]==0
                assert one['memory_projection']['parameter_norms'][name]>0
            assert all(value==0 for value in zero['path_encoder']['parameter_norms'].values())
            assert all(value is not None and value>0 for value in one['path_encoder']['parameter_norms'].values())
            result['separate_Wp_bp_assertions']=True
            rows.append(result)
            print(json.dumps(dict(architecture=result['architecture'],precision=precision,Wp_step1=one['memory_projection']['parameter_norms']['memory.projection.weight'],bp_step1=one['memory_projection']['parameter_norms']['memory.projection.bias'])),flush=True)
    dump(ROOT/'results/phase05_closure/gradient_details.json',dict(passed=True,runs=rows))


if __name__=='__main__':
    main()
