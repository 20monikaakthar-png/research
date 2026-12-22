import hashlib,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import build_smoke_dataset,build_tinystories_noniid,AnchorBatchSampler

def test_smoke_disjoint_and_noniid(tmp_path):
 cfg={'seed':7,'data':{'vocab_size':512,'seq_len':64,'peer_train_seqs':12,'anchor_pool_seqs':16,'val_seqs':12}}
 r=build_smoke_dataset(cfg,tmp_path);h=json.load(open(r['split_hashes']));sets={k:set(v) for k,v in h.items()}
 assert all(not sets[a]&sets[b] for i,a in enumerate(sets) for b in list(sets)[i+1:])
 m=json.load(open(r['data_manifest']));js=m['pairwise_peer_unigram_jsd'];assert min(js[i][j] for i in range(4) for j in range(i+1,4))>.1

def test_mock_tinystories_dedup_noniid_hashes_and_tokenizer_disjoint(tmp_path,monkeypatch):
 import src.data as data
 stories=[]
 topics=[('A dog cat bird forest tree river fish animal nature','dog'),('My mother father sister brother home friend family','family'),('Adventure mountain journey rain storm field outdoors','journey'),('School toy game ball book pencil class study','school')]
 for t,(prefix,tag) in enumerate(topics):
  for i in range(100):stories.append(f'{prefix} story number {i} with a special {tag} ending and extra words to create tokens.')
 stories.append(stories[0]) # exact duplicate must be removed before split
 fitted=[]
 def fake_tokenizer(texts,tokenizer_id,vocab_size,fit_dir):
  fitted.extend(texts)
  def encode(s):return [4+(int(hashlib.sha256(w.encode()).hexdigest()[:8],16)%4090) for w in s.split()]
  return encode,8192,'bpe_8192_disjoint',hashlib.sha256(('fit:'+'|'.join(texts)).encode()).hexdigest()
 monkeypatch.setattr(data,'_build_tokenizer',fake_tokenizer)
 cfg={'seed':19,'data':{'dataset':'tinystories','tokenizer':'bpe_8192_disjoint','vocab_size':8192,'seq_len':12,'dirichlet_alpha':.3,'tokenizer_fit_docs':32,'anchor_docs':32,'val_docs':32}}
 r=build_tinystories_noniid(cfg,tmp_path,stories)
 hashes=json.load(open(r['split_hashes']));sets={k:set(v) for k,v in hashes.items()}
 assert 'tokenizer_fit_corpus' in sets
 assert all(not sets[a]&sets[b] for i,a in enumerate(sets) for b in list(sets)[i+1:])
 assert len(fitted)==32 and len(sets['tokenizer_fit_corpus'])==32
 dm=json.load(open(r['data_manifest']));matrix=dm['pairwise_peer_unigram_jsd'];assert min(matrix[i][j] for i in range(4) for j in range(i+1,4))>.1
 assert len({x for p in range(4) for x in sets[f'peer_train_{p}']})==sum(len(sets[f'peer_train_{p}']) for p in range(4))

def test_anchor_rotation_deterministic():
 p=np.arange(64*16).reshape(64,16);a=AnchorBatchSampler(p,42,2,8,16).sample();b=AnchorBatchSampler(p,42,2,8,16).sample();c=AnchorBatchSampler(p,42,3,8,16).sample()
 assert a[0].tolist()==b[0].tolist() and a[1]==b[1] and a[0].tolist()!=c[0].tolist()
