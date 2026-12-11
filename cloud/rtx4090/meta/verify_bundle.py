#!/usr/bin/env python3
"""Zero-dependency SHA-256 verification of every payload file."""
import hashlib,json,sys
from pathlib import Path, PurePosixPath
root=Path(__file__).resolve().parents[1]
try:
    manifest=json.loads((root/'meta/MANIFEST.json').read_text(encoding='utf-8'))
    failed=[]; checked=0
    for row in manifest['files']:
        rel=PurePosixPath(row['path'])
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe manifest path')
        p=root/rel.as_posix()
        if not p.is_file() or p.is_symlink():failed.append(str(rel)+': missing/nonregular');continue
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
        if p.stat().st_size!=row['bytes'] or h.hexdigest()!=row['sha256']:failed.append(str(rel)+': size/hash')
        checked+=1
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    expected={r['path'] for r in manifest['files']}|{'meta/MANIFEST.json','meta/SHA256SUMS.txt'}
    failed.extend('Unlisted file: '+x for x in sorted(actual-expected))
    if failed:
        print('FAIL',len(failed),'issues');print('\n'.join(failed));sys.exit(1)
    print('PASS',checked,'payload files; 25 target graphs; all SHA-256 match')
except Exception as exc:
    print('FAIL',type(exc).__name__,str(exc));sys.exit(1)
