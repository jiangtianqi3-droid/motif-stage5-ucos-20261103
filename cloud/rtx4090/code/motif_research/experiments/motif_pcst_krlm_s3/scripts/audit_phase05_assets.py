# -*- coding: utf-8 -*-
"""Bounded metadata reads; never download an external model checkpoint."""
import hashlib
import json
import re
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[1]
OFFICIAL=Path('D:/motif-phase4-work/motif-pcst-api-poc-20261117-codex/third_party_sources/KRLM')
OUT=ROOT/'results/phase05_metadata'


def probe(url,filename=None,cap=2*1024*1024):
    result=dict(url=url)
    try:
        head=requests.head(url,allow_redirects=True,timeout=30)
        result.update(head_status=head.status_code,headers=dict(head.headers),resolved_url=head.url)
        if filename:
            with requests.get(url,stream=True,timeout=30) as response:
                result['get_status']=response.status_code
                content=bytearray()
                for chunk in response.iter_content(65536):
                    content.extend(chunk)
                    if len(content)>cap:
                        raise ValueError('metadata/body exceeds bounded cap; stopped')
                (OUT/filename).write_bytes(content)
                result.update(saved=filename,bytes=len(content),sha256=hashlib.sha256(content).hexdigest())
    except Exception as error:
        result['error']=repr(error)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    links=[]
    for file in [OFFICIAL/'README.md',*sorted(OFFICIAL.glob('*.py'))]:
        for url in re.findall(r'https?://[^\s\)\]<>"\x27]+',file.read_text(encoding='utf-8')):
            links.append(dict(source=file.name,url=url))
    probes=[probe('https://drive.google.com/file/d/1R4k55j2N6Xw_rPRdKX8Y6athEemZLKAl/view','drive_view.html'),
            probe('https://drive.usercontent.google.com/download?id=1R4k55j2N6Xw_rPRdKX8Y6athEemZLKAl&export=download'),
            probe('https://huggingface.co/api/models/meta-llama/Llama-2-7b-chat-hf?blobs=true','llama2_model_api.json'),
            probe('https://huggingface.co/meta-llama/Llama-2-7b-chat-hf/resolve/main/config.json','llama2_config_response.txt'),
            probe('https://huggingface.co/meta-llama/Llama-2-7b-chat-hf/resolve/main/tokenizer_config.json','llama2_tokenizer_response.txt'),
            probe('https://api.github.com/repos/lazyloafer/KRLM/releases','github_releases.json'),
            probe('https://wordnet.princeton.edu/license-and-commercial-use','wordnet_license.html'),
            probe('https://everest.hds.utc.fr/lib/exe/fetch.php?media=en:wordnet-mlj12.tar.gz'),
            probe('https://wordnetcode.princeton.edu/3.0/WordNet-3.0.tar.gz')]
    # Existing official 2MB structural checkpoint can be inspected with safe
    # weights_only loading; missing license forbids auto-downloading remote PT.
    import torch
    weight=OFFICIAL/'kgmodel_source/kgfm.pth'
    state=torch.load(weight,map_location='cpu',weights_only=True)
    tensors=state.get('model',state)
    inventory={str(k):dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in tensors.items() if torch.is_tensor(v)}
    (OUT/'local_kgfm_state_dict.json').write_text(json.dumps(dict(path=str(weight),bytes=weight.stat().st_size,
                    sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),top_keys=list(state),tensors=inventory),indent=2),encoding='utf-8')
    drive=(OUT/'drive_view.html').read_text(encoding='utf-8',errors='replace') if (OUT/'drive_view.html').exists() else ''
    result=dict(links=links,probes=probes,drive_titles=re.findall(r'<title>(.*?)</title>',drive),
                remote_weights_downloaded=False,remote_weight_license='No explicit KRLM checkpoint license found',
                source_license_files=[str(p.relative_to(OFFICIAL)) for p in OFFICIAL.rglob('*') if p.is_file() and 'license' in p.name.lower()],
                local_structure_tensor_count=len(inventory))
    (OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(probes=[{k:r.get(k) for k in ('url','head_status','get_status','bytes','error')} for r in probes],drive_titles=result['drive_titles'],tensors=len(inventory)),ensure_ascii=False))


if __name__=='__main__':
    main()
