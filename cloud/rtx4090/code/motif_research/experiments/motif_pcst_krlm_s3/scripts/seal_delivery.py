"""Record deliverable checksums after all checks complete; no background training."""
import datetime
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from experiments.motif_pcst_krlm_s3.src.cache_validator import sha256, require
from experiments.motif_pcst_krlm_s3.src.cache_exporter import write_json

ROOT=Path(__file__).resolve().parents[1]


def main():
    source_root=Path('D:/motif-phase4-work')
    source_manifest=json.loads((source_root/'datasets/audit/pretraining_sources.json').read_text(encoding='utf-8-sig'))
    source_checks=[]
    for row in source_manifest['files']:
        file=source_root/row['path']
        require(sha256(file)==row['sha256'],'historical training source snapshot changed')
        source_checks.append(dict(path=str(file),sha256=row['sha256'],verified=True))
    write_json(ROOT/'results/pretraining_source_verification.json',dict(sources=source_checks,
               config=str(source_root/'MOTIF/config/transductive/MOTIF_pretrain_3g.yaml'),
               config_sha256=sha256(source_root/'MOTIF/config/transductive/MOTIF_pretrain_3g.yaml')))
    files=[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'runtime' not in p.relative_to(ROOT).parts and p.name!='ARTIFACT_MANIFEST.json']
    for file in files:
        if file.suffix=='.py':
            compile(file.read_bytes(),str(file),'exec')
    # Keep generated Markdown tables/lists separated for CommonMark rendering.
    for file in (ROOT/'reports').glob('*.md'):
        lines=file.read_text(encoding='utf-8').splitlines()
        formatted=[]
        for line in lines:
            if line.startswith('|') and formatted and formatted[-1] and not formatted[-1].startswith('|'):
                formatted.append('')
            if line.startswith('#') and formatted and formatted[-1]:
                formatted.append('')
            if formatted and formatted[-1].startswith('#') and line:
                formatted.append('')
            formatted.append(line)
        file.write_text('\n'.join(formatted)+'\n',encoding='utf-8')
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    write_json(ROOT/'results/progress.json',dict(status='complete',percent=100,
              detail='Phase 0 已完成：16 条真实缓存；7 类 / 45 项测试通过；正式训练验收 No-Go',
              eta=f'结束时间 {now:%Y-%m-%d %H:%M:%S}（北京时间）；没有后台大模型训练',final_gate='No-Go'))
    files=[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'runtime' not in p.relative_to(ROOT).parts and p.name!='ARTIFACT_MANIFEST.json']
    manifest=dict(created_at=now.isoformat(),final_gate='No-Go',real_run='phase0_real_20261125_05',test_run='phase0_tests_20261125_02',
                  excluded=['__pycache__','results/runtime','ARTIFACT_MANIFEST.json (self)'],
                  files={p.relative_to(ROOT).as_posix():dict(bytes=p.stat().st_size,sha256=sha256(p)) for p in sorted(files)})
    write_json(ROOT/'ARTIFACT_MANIFEST.json',manifest)
    print(json.dumps(dict(files=len(files),bytes=sum(v['bytes'] for v in manifest['files'].values()),python_sources_compile=True,source_snapshots_verified=True,gate='No-Go')))


if __name__=='__main__':
    main()
