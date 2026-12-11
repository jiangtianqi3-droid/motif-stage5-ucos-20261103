from pathlib import Path
import json
import os
import resource
import time

import numpy as np
from src.io_utils import dump, read, identity, sha, write_csv, atomic
from p1.assets import verify

ROOT = Path(__file__).resolve().parents[1]
LEGACY = Path(os.environ['MOTIF_LEGACY_REPO'])


def config():
    cfg = read(ROOT/'configs/fixed.json')
    verify(cfg['llm_api_requests'] == 0 and cfg['train_backbone'] is False, 'structural-only protocol')
    return cfg


def emit(event, **kwargs):
    print(json.dumps(dict(event=event, **kwargs), ensure_ascii=False), flush=True)


def resources(cfg):
    import torch
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    free, total = torch.cuda.mem_get_info()
    # Device usage includes other applications; recorded alongside own allocator.
    rec = dict(rss_bytes=rss, gpu_peak_allocated=allocated, gpu_peak_reserved=reserved,
               device_used_bytes=total-free, wall_time=time.time())
    verify(rss < cfg['max_rss_gb'] * 1e9, f'RSS ceiling exceeded: {rec}')
    verify(max(allocated, reserved, total-free) < cfg['max_gpu_gb'] * 1e9, f'GPU ceiling exceeded: {rec}')
    return rec


def matched(selected, local, buckets, seed):
    """Uniform within exact hop strata; overlap is allowed and avoids conditioning on S."""
    from collections import Counter
    selected, local = set(selected), set(local)
    verify(selected <= local, 'selected facts outside Gq')
    rng = np.random.default_rng(seed)
    wanted = Counter(buckets[f] for f in selected)
    taken, details = set(), []
    for hop, count in sorted(wanted.items()):
        pool = sorted(f for f in local-taken if buckets[f] == hop)
        exact = min(count, len(pool))
        if exact:
            taken.update(map(int, rng.choice(pool, exact, replace=False)))
        for _ in range(count-exact):
            pool = sorted(local-taken, key=lambda f: (abs(buckets[f]-hop), f))
            nearest = abs(buckets[pool[0]]-hop)
            choices = [f for f in pool if abs(buckets[f]-hop) == nearest]
            f = int(rng.choice(choices))
            taken.add(f)
            details.append(dict(requested_hop=hop, actual_hop=buckets[f], fact=f))
    verify(len(taken) == len(selected) and taken <= local, 'local random budget mismatch')
    return tuple(sorted(taken)), dict(requested=dict(wanted), actual=dict(Counter(buckets[f] for f in taken)),
                                     relaxations=details, overlap=len(taken & selected), seed=seed)
