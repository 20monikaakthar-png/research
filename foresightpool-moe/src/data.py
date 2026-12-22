from __future__ import annotations
import hashlib,json,random,time
from pathlib import Path
import numpy as np
from .utils import atomic_write_json,sha256_bytes

def _norm(s):return ' '.join(str(s).strip().lower().split())
def _jsd(a,b):
    a=np.asarray(a,dtype=float)+1e-12;b=np.asarray(b,dtype=float)+1e-12;a/=a.sum();b/=b.sum();m=(a+b)/2
    return float((np.sum(a*np.log(a/m))+np.sum(b*np.log(b/m)))/2)
def _topic(text):
    t=text.lower();groups=[('animal','dog','cat','bird','forest','tree','river','fish'),('family','mother','father','sister','brother','home','friend'),('adventure','adventure','mountain','walk','journey','rain','storm','field'),('school','school','toy','game','ball','book','pencil','class')]
    scores=[sum(t.count(w) for w in group) for group in groups]
    return int(np.argmax(scores)) if max(scores)>0 else int(hashlib.sha256(t.encode()).hexdigest()[:8],16)%4

def _smoke_doc(regime,i,vocab,seq_len,seed):
    rng=np.random.default_rng(seed+regime*100003+i*97);base=4+regime*32;seq=np.empty(seq_len,dtype=np.uint16);seq[0]=base
    for t in range(1,seq_len):seq[t]=base+int(rng.integers(0,24)) if rng.random()<.78 else int(rng.choice([0,1,2,3,base+24+int(rng.integers(0,8))]))
    return {'id':f'r{regime}-d{i}','regime':regime,'tokens':seq,'norm':_norm(' '.join(map(str,seq.tolist())))}
def _write_splits(splits,out,manifest_meta):
    out=Path(out);out.mkdir(parents=True,exist_ok=True); hashes={}; stats={}; peer_hist=[]; vocab=manifest_meta['vocab_size'];seq_len=manifest_meta['seq_len']
    for name,docs in splits.items():
        ch=sorted({hashlib.sha256(d['norm'].encode()).hexdigest() for d in docs});hashes[name]=ch
        rows=[]
        for doc in docs:
            tok=doc['tokens'];
            if len(tok)>=seq_len: rows.extend(tok[i:i+seq_len] for i in range(0,len(tok)-seq_len+1,seq_len))
            elif len(tok):rows.append(np.pad(tok,(0,seq_len-len(tok))))
        arr=np.asarray(rows,dtype=np.uint16).reshape(-1,seq_len) if rows else np.zeros((0,seq_len),dtype=np.uint16)
        filename={'peer_train_0':'peer_0.bin','peer_train_1':'peer_1.bin','peer_train_2':'peer_2.bin','peer_train_3':'peer_3.bin','public_anchor_pool':'anchor.bin','val_holdout':'val.bin'}.get(name,name+'.bin')
        arr.tofile(out/filename)
        hist=np.bincount(arr.reshape(-1).astype(np.int64),minlength=vocab)[:vocab] if len(arr) else np.zeros(vocab,dtype=np.int64)
        if name.startswith('peer_train_'):peer_hist.append(hist)
        stats[name]={'doc_count':len(docs),'token_count':int(sum(len(x['tokens']) for x in docs)),'seq_count':int(len(arr)),'chunk_id_list_sha256':sha256_bytes(arr.tobytes()),'doc_content_sha256':ch,'file':filename}
    for i in range(4):
        if i>=len(peer_hist):peer_hist.append(np.zeros(vocab,dtype=np.int64))
    jsd=[[0.0 if i==j else _jsd(peer_hist[i],peer_hist[j]) for j in range(4)] for i in range(4)]
    atomic_write_json(out/'split_hashes.json',hashes)
    manifest={'dataset':manifest_meta['dataset'],'tokenizer_id':manifest_meta['tokenizer_id'],'vocab_size':vocab,'tokenizer_sha256':manifest_meta['tokenizer_sha256'],'split_seed':manifest_meta['seed'],'dirichlet_alpha':manifest_meta['alpha'],'seq_len':seq_len,'peer_train_shards':[f'peer_{i}.bin' for i in range(4)],'public_anchor_pool':'anchor.bin','val_holdout':'val.bin','split_hashes_file':'split_hashes.json','tokenizer_fit_hashes_file':manifest_meta.get('tokenizer_fit_hashes_file'),'splits':stats,'pairwise_peer_unigram_jsd':jsd}
    atomic_write_json(out/'data_manifest.json',manifest)
    return {'peer_train_shards':[out/f'peer_{i}.bin' for i in range(4)],'public_anchor_pool':out/'anchor.bin','val_holdout':out/'val.bin','data_manifest':out/'data_manifest.json','split_hashes':out/'split_hashes.json'}

def build_smoke_dataset(cfg,out_dir):
    d=cfg.get('data',cfg);vocab=int(d.get('vocab_size',512));sl=int(d.get('seq_len',64));seed=int(cfg.get('seed',42));peers=[]
    for p in range(4):peers.append([_smoke_doc(p,i,vocab,sl,seed) for i in range(int(d.get('peer_train_seqs',48)))])
    anchor=[_smoke_doc(i%4,1000+i,vocab,sl,seed) for i in range(int(d.get('anchor_pool_seqs',32)))];val=[_smoke_doc(i%4,2000+i,vocab,sl,seed) for i in range(int(d.get('val_seqs',24)))]
    splits={f'peer_train_{i}':peers[i] for i in range(4)};splits.update(public_anchor_pool=anchor,val_holdout=val)
    return _write_splits(splits,out_dir,{'dataset':'synthetic_noniid','tokenizer_id':'synthetic-token-ids-v1','tokenizer_sha256':sha256_bytes(b'synthetic-token-ids-v1'),'vocab_size':vocab,'seq_len':sl,'seed':seed,'alpha':d.get('dirichlet_alpha',.3)})

def _load_stories(max_stories,retries=3):
    from datasets import load_dataset
    last=None
    for i in range(retries):
        try:
            ds=load_dataset('roneneldan/TinyStories',split='train',streaming=True)
            out=[]
            for row in ds:
                text=_norm(row.get('text',''))
                if len(text)>10:out.append(text)
                if len(out)>=max_stories:break
            if out:return out
        except Exception as e:last=e
        time.sleep(2**i)
    raise RuntimeError(f'TinyStories streaming failed after {retries} attempts: {last}')

def _build_tokenizer(texts,tokenizer_id,vocab_size,fit_dir):
    """Fit BPE only to the separately held-aside tokenizer-fit documents."""
    if tokenizer_id=='gpt2':
        import tiktoken
        enc=tiktoken.get_encoding('gpt2')
        def encfn(s):return enc.encode(s,allowed_special=set())
        return encfn,50257,'gpt2',sha256_bytes(b'tiktoken:gpt2:50257')
    from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
    tok=Tokenizer(models.BPE(unk_token='[UNK]'));tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);tok.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=vocab_size,special_tokens=['[UNK]','[PAD]','[BOS]','[EOS]'])
    tok.train_from_iterator(texts,trainer=trainer);fit_dir=Path(fit_dir);fit_dir.mkdir(parents=True,exist_ok=True);tok.save(str(fit_dir/'tokenizer.json'))
    def encfn(s):return tok.encode(s).ids
    h=sha256_bytes((fit_dir/'tokenizer.json').read_bytes())
    return encfn,len(tok.get_vocab()),'bpe_8192_disjoint',h

def build_tinystories_noniid(cfg,out_dir,stories=None):
    """Deduplicate, reserve disjoint tokenizer/anchor/validation corpora, then skew train docs.

    `stories` is a deterministic test hook; production Colab calls stream TinyStories.
    Local runner never calls this function and therefore downloads no corpus.
    """
    d=cfg.get('data',cfg);seed=int(cfg.get('seed',42));alpha=float(d.get('dirichlet_alpha',.3));max_stories=int(d.get('max_stories',40000));sl=int(d.get('seq_len',256));out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    raw=list(stories) if stories is not None else _load_stories(max_stories,int(d.get('download_retries',3)))
    unique=[];seen=set()
    for i,item in enumerate(raw[:max_stories]):
        text=_norm(item.get('text','') if isinstance(item,dict) else item)
        if not text:continue
        h=hashlib.sha256(text.encode()).hexdigest()
        if h in seen:continue
        seen.add(h);unique.append({'id':f'doc-{h[:16]}','norm':text,'text':text,'hash':h,'topic':_topic(text)})
    if len(unique)<24:raise ValueError('need at least 24 unique stories for disjoint train/anchor/validation/tokenizer splits')
    rng=np.random.default_rng(seed);rng.shuffle(unique);n_fit=max(1,min(len(unique)//10,int(d.get('tokenizer_fit_docs',max(1,len(unique)//10)))))
    fit=unique[:n_fit];remaining=unique[n_fit:];anchor_n=min(int(d.get('anchor_docs',max(4,len(remaining)//20))),max(1,len(remaining)//5));val_n=min(int(d.get('val_docs',max(4,len(remaining)//20))),max(1,len(remaining)//5))
    anchor=remaining[:anchor_n];val=remaining[anchor_n:anchor_n+val_n];train=remaining[anchor_n+val_n:]
    tokcfg=d.get('tokenizer','bpe_8192_disjoint');fit_dir=out/'tokenizer';vocab=int(d.get('vocab_size',8192))
    if tokcfg=='bpe_8192_disjoint':
        try:encode,vocab,tokenizer_id,toksha=_build_tokenizer([x['text'] for x in fit],tokcfg,vocab,fit_dir)
        except (ImportError,ModuleNotFoundError):
            encode,vocab,tokenizer_id,toksha=_build_tokenizer([], 'gpt2',50257,fit_dir)
    else:encode,vocab,tokenizer_id,toksha=_build_tokenizer([], 'gpt2',50257,fit_dir)
    # Each peer gets a different Dirichlet-skewed mixture over topic labels.
    topic_probs=rng.dirichlet(np.full(4,alpha),size=4);peer_docs=[[] for _ in range(4)]
    for doc in train:
        probs=topic_probs[:,doc['topic']];probs=probs/probs.sum();p=int(rng.choice(4,p=probs));peer_docs[p].append(doc)
    # Guarantee all peer partitions nonempty by deterministic transfer from the largest donor.
    for p in range(4):
        if not peer_docs[p]:
            donor=max(range(4),key=lambda j:len(peer_docs[j]));peer_docs[p].append(peer_docs[donor].pop())
    def token_docs(ds):
        result=[]
        for doc in ds:
            ids=list(encode(doc['text']))
            if len(ids)<2:continue
            if max(ids,default=0)>=65536:raise ValueError('tokenizer IDs exceed uint16 cache limit')
            result.append({**doc,'tokens':np.asarray(ids,dtype=np.uint16)})
        return result
    split_docs={f'peer_train_{p}':token_docs(peer_docs[p]) for p in range(4)};split_docs['public_anchor_pool']=token_docs(anchor);split_docs['val_holdout']=token_docs(val)
    fit_hashes=sorted(x['hash'] for x in fit);atomic_write_json(out/'tokenizer_fit_hashes.json',fit_hashes)
    meta={'dataset':'TinyStories','tokenizer_id':tokenizer_id,'tokenizer_sha256':toksha,'tokenizer_fit_hashes_file':'tokenizer_fit_hashes.json','vocab_size':vocab,'seq_len':sl,'seed':seed,'alpha':alpha}
    res=_write_splits(split_docs,out,meta)
    # Add fit hashes as a named split for independent disjointness checks.
    hashes=json.loads((out/'split_hashes.json').read_text());hashes['tokenizer_fit_corpus']=fit_hashes;atomic_write_json(out/'split_hashes.json',hashes)
    manifest=json.loads((out/'data_manifest.json').read_text());manifest['tokenizer_fit_hashes_file']='tokenizer_fit_hashes.json';manifest['tokenizer_fit_doc_count']=len(fit);atomic_write_json(out/'data_manifest.json',manifest)
    return res

class AnchorBatchSampler:
    def __init__(self,pool,seed,round_id,n_seqs,seq_len):self.pool=np.asarray(pool);self.seed=int(seed);self.round_id=int(round_id);self.n_seqs=int(n_seqs);self.seq_len=int(seq_len)
    def sample(self):
        rng=np.random.Generator(np.random.PCG64((self.seed+0x9E3779B9*self.round_id)&0xffffffffffffffff));n=min(self.n_seqs,len(self.pool));seqs=rng.choice(len(self.pool),n,replace=False);usable=max(0,self.seq_len-1);table=[(int(s),int(p),1) for s in seqs for p in range(usable)];rng.shuffle(table);return seqs,table
