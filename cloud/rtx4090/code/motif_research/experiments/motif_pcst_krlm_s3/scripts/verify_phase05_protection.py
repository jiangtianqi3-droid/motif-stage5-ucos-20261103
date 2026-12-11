"""Verify protected Phase 0/P2/official files, never rewrite their manifests."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):
            value.update(chunk)
    return value.hexdigest()


def main():
    protected=json.loads((ROOT/'results/phase05_preflight/protected_sha256.json').read_text(encoding='utf-8'))
    mismatches=[]; counts={}
    for group in ('phase0','p2','official'):
        counts[group]=len(protected[group])
        for value,expected in protected[group].items():
            path=ROOT/value if group=='phase0' else REPO/value if group=='p2' else Path(value)
            if not path.exists() or sha(path)!=expected:
                mismatches.append(dict(group=group,path=str(path)))
    if sha(ROOT/'ARTIFACT_MANIFEST.json')!=protected['phase0_manifest_sha256']:
        mismatches.append(dict(group='phase0',path='ARTIFACT_MANIFEST.json'))
    checkpoint=Path('D:/motif-phase4-work/topology-semantic-stage4-20261102/checkpoints/B2_s1024_step1000.pth')
    if sha(checkpoint)!='1e85a7e85b57afa14b5b79813bab85c0fd075323b16ac05a5948f200c2aed790':
        mismatches.append(dict(group='checkpoint',path=str(checkpoint)))
    output=dict(verified=not mismatches,counts=counts,mismatches=mismatches,frozen_motif_checkpoint_sha256=sha(checkpoint))
    (ROOT/'results/phase05_preflight/protection_verified.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output))
    if mismatches:
        raise SystemExit(1)


if __name__=='__main__':
    main()
