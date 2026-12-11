#!/usr/bin/env python3
"""Static local import closure; does not execute third-party training entrypoints."""
import ast,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
report=json.loads((root/'meta/import_audit.json').read_text(encoding='utf-8'))
for rel in report['parsed_python_files']:
    p=root/rel
    ast.parse(p.read_text(encoding='utf-8-sig'),str(p))
for rel in report['required_local_files']:
    assert (root/rel).is_file(),rel
assert not report['missing_local_modules'],report['missing_local_modules']
print('PASS',len(report['parsed_python_files']),'Python syntax trees;',len(report['required_local_files']),'required local modules present')
print('Static check only. Install dependencies and run GPU smoke on the Linux server.')
