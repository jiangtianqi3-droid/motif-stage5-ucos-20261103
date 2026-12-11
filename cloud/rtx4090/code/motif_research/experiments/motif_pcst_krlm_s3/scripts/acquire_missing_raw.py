"""Acquire small official triple files into this phase's isolated raw snapshot.

Does not run models or modify existing datasets. audit_exposure.py is read-only.
"""
import concurrent.futures
import hashlib
import json
import urllib.request
from audit_exposure import ROOT, SPECS, locate


def fetch(job):
    url, target = job
    if target.exists():
        data = target.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=45) as response:
            data = response.read(16*1024*1024)
        if len(data) >= 16*1024*1024 or not all(len(line.split()) == 3 for line in data.decode('utf-8-sig').splitlines() if line.strip()):
            raise ValueError('invalid/oversized triple snapshot '+url)
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
    return dict(url=url,path=str(target),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def main():
    jobs = []
    for name,version,_ in SPECS:
        base,_ = locate(name,version)
        if base is not None:
            continue
        dest = ROOT/'results/raw_snapshot'/(name+'_'+version)
        if 'Inductive' in name:
            prefix = {'FB15k237Inductive':'fb237','WN18RRInductive':'WN18RR','NELLInductive':'nell'}[name]
            for file,raw,ind in [('train.txt','train',False),('valid.txt','valid',False),('train_ind.txt','train',True),('valid_ind.txt','valid',True),('test_ind.txt','test',True)]:
                url = f'https://raw.githubusercontent.com/kkteru/grail/master/data/{prefix}_{version}'+('_ind' if ind else '')+f'/{raw}.txt'
                jobs.append((url,dest/file))
        else:
            prefix = {'FBIngram':'FB','WKIngram':'WK','NLIngram':'NL'}[name]
            for file,raw in [('transductive_train.txt','train'),('inference_graph.txt','msg'),('inf_valid.txt','valid'),('inf_test.txt','test')]:
                jobs.append((f'https://raw.githubusercontent.com/bdi-lab/InGram/master/data/{prefix}-{version}/{raw}.txt',dest/file))
    results, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        future_jobs = {pool.submit(fetch, job):job for job in jobs}
        for future in concurrent.futures.as_completed(future_jobs):
            try:
                results.append(future.result())
            except Exception as error:
                errors.append(dict(url=future_jobs[future][0],error=repr(error)))
    (ROOT/'results/raw_acquisition.json').write_text(json.dumps(dict(files=results,errors=errors),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(files=len(results),errors=errors)))


if __name__ == '__main__':
    main()
