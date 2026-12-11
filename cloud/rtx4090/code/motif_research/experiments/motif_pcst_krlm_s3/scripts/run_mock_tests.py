"""Logged, deterministic CPU tests, separate from real model results."""
import argparse
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    output=ROOT/'results'/args.run_id; output.mkdir(exist_ok=False)
    status=dict(status='running',percent=80,detail='真实缓存已导出；正在运行 7 类 CPU Mock 与真实缓存契约测试',eta='测试通常数秒；完成后核对报告与源资产完整性')
    (ROOT/'results/progress.json').write_text(json.dumps(status,ensure_ascii=False),encoding='utf-8')
    start=time.monotonic()
    command=[sys.executable,'-m','pytest',str(ROOT/'tests'),'-q','-s','--junitxml='+str(output/'junit.xml')]
    with (output/'pytest.log').open('w',encoding='utf-8') as log:
        run=subprocess.run(command,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
    tree=ET.parse(output/'junit.xml')
    tests=tree.findall('.//testcase')
    failed=sum(t.find('failure') is not None or t.find('error') is not None for t in tests)
    skipped=sum(t.find('skipped') is not None for t in tests)
    summary=dict(run_id=args.run_id,run_kind='mock_and_contract_tests',device='cpu',tests=len(tests),failed=failed,skipped=skipped,
                 passed=len(tests)-failed-skipped,returncode=run.returncode,seconds=time.monotonic()-start,
                 command=command,python=sys.version,by_file={})
    for case in tests:
        key=case.get('classname')
        record=summary['by_file'].setdefault(key,dict(tests=0,failed=0,skipped=0))
        record['tests']+=1; record['failed']+=int(case.find('failure') is not None or case.find('error') is not None)
        record['skipped']+=int(case.find('skipped') is not None)
    import torch
    summary['torch']=torch.__version__
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    status.update(status='failed' if run.returncode else 'running',percent=90,
                  detail=f"测试：{summary['passed']}/{summary['tests']} 通过，失败 {failed}，跳过 {skipped}；正在核对报告",
                  eta='验证已结束；正在写入交付报告')
    (ROOT/'results/progress.json').write_text(json.dumps(status,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))
    raise SystemExit(run.returncode)


if __name__=='__main__':
    main()
