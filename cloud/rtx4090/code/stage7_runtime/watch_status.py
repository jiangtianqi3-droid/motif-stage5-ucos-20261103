"""Compact read-only progress view; no experiment mutations."""
import json
from pathlib import Path
r=Path(__file__).resolve().parent
s=json.loads((r/'status.json').read_text(encoding='utf-8'))
counts={p.name:len(list(p.glob('*.json'))) for p in (r/'evaluation').iterdir() if p.is_dir()}
sources={k:counts.pop(k,0) for k in ['fb15k237_train','wn18rr_train','codex_medium_train']}
print(json.dumps(dict(sources=sources,target_records=sum(counts.values()),event=s['event'],key=s.get('key'),method=s.get('method'),progress=[s.get('done'),s.get('total')]),ensure_ascii=False))
