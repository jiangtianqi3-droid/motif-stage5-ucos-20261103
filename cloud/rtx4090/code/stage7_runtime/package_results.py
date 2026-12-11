"""Package completed report, all tables, provenance, ranks and reproduction code."""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parent

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    completion=json.loads((ROOT/'results/completion.json').read_text(encoding='utf-8'))
    assert completion['passed'] and digest(ROOT/'report.md')==completion['report_sha256']
    assert all((ROOT/'results'/p).exists() for p in ['main_comparison.png','endpoint_mechanism.png'])
    files=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.py','.sh','.md','.json']]
    for folder in ['results','evaluation','runtime','logs']:
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith('.rrf.npy'))
    archive=ROOT/'stage7_report_and_data.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(set(files)):z.write(p,p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    result=dict(archive=str(archive),sha256=digest(archive),files=len(set(files)),bytes=archive.stat().st_size,
                excluded='large *.rrf.npy full-candidate features remain in the experiment directory; prior read-only datasets/checkpoints are external dependencies')
    (ROOT/'delivery_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
