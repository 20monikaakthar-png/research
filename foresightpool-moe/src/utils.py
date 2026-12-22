from __future__ import annotations
import hashlib, json, os, random, tempfile
from pathlib import Path
import numpy as np

def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(2, os.cpu_count() or 1) )

def sha256_bytes(b: bytes) -> str: return hashlib.sha256(b).hexdigest()
def sha256_file(path) -> str:
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()
def sha256_state_dict(sd) -> str:
    import torch
    h=hashlib.sha256()
    for k,v in sorted(sd.items()):
        a=v.detach().to(device='cpu',dtype=torch.float32).contiguous().numpy()
        h.update(k.encode()); h.update(str(tuple(a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()
def atomic_write_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name)
    try:
        with os.fdopen(fd,'w') as f: json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
def append_jsonl(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f: f.write(json.dumps(obj,sort_keys=True,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
def get_memory_stats():
    out={'ram_mib':None,'vram_mib':None}
    try: import torch
    except ImportError: torch=None
    try:
        import psutil; out['ram_mib']=round(psutil.Process().memory_info().rss/2**20,2)
    except Exception: pass
    if torch is not None and torch.cuda.is_available(): out['vram_mib']=round(torch.cuda.max_memory_allocated()/2**20,2)
    return out
