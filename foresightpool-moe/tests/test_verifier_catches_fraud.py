"""Adversarial tamper suite against the independent, zero-src-import auditor."""
import hashlib,json,os,pathlib,shutil,struct,subprocess,sys,zlib
import pytest
ROOT=pathlib.Path(__file__).resolve().parents[1];AUD=ROOT/'verify/audit_killtest.py';HDR=struct.Struct('<4sBBBBIHHIIII');SUB=struct.Struct('<IIBBeeH')
def packet(mid,peer,down=False,dup=False,round_id=0):
    if mid in (1,3):payload=b'';qbits=2;flags=1 if down else 0;n=0;items=0
    else:
        # One slot, top_m=2; ids 1 and 2 unless tamper requests duplicate IDs.
        payload=bytearray(SUB.pack(123,1,2,1,-1.0,0.0,0));payload.extend(struct.pack('<HB',1,255));payload.extend(struct.pack('<HB',1 if dup else 2,200));payload=bytes(payload)
        qbits=8;flags=(1 if down else 0);n=1;items=2|(1<<16)
    h0=HDR.pack(b'FP01',1,mid,qbits,flags,round_id,peer if not down else 65535,0,n,items,len(payload),0)
    crc=zlib.crc32(h0[:28]+payload)&0xffffffff
    return HDR.pack(b'FP01',1,mid,qbits,flags,round_id,peer if not down else 65535,0,n,items,len(payload),crc)+payload

def make_sweep(root):
    root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True);hashes={'peer_train_0':['a'*64],'peer_train_1':['b'*64],'peer_train_2':['c'*64],'peer_train_3':['d'*64],'public_anchor_pool':['e'*64],'val_holdout':['f'*64]}
    (root/'split_hashes.json').write_text(json.dumps(hashes));dm={'dataset':'mock','tokenizer_id':'mock','vocab_size':32,'tokenizer_sha256':'tok','split_hashes_file':'split_hashes.json'};(root/'data_manifest.json').write_text(json.dumps(dm));
    for method,budget in [('independent_local',0),('sparse_delta',128),('pure_summary',128),('hybrid',200)]:
        run=root/f'{method}_{budget}';run.mkdir();(run/'data_manifest.json').write_text(json.dumps(dm));(run/'split_hashes.json').write_text(json.dumps(hashes))
        init='init';rm={'run_id':run.name,'method':method,'budget_bytes':budget,'seed':42,'init_weight_sha256':init,'data_manifest_sha256':hashlib.sha256((run/'data_manifest.json').read_bytes()).hexdigest(),'tokenizer_sha256':'tok'};(run/'run_manifest.json').write_text(json.dumps(rm))
        ars=[];metrics=[]
        for rd,loss in [(-1,10.0),(0,9.7),(1,9.3),(2,9.0)]:
            if method=='independent_local': up=dn=[0]*4;du=dd=su=sd=[0]*4;comp=[]
            else:
                mids={'sparse_delta':[('delta',1,32)],'pure_summary':[('summary',2,54)],'hybrid':[('delta',3,32),('summary',4,54)]}[method]
                up=[sum(size for _,_,size in mids)]*4;dn=[sum(size for _,_,size in mids)]*4
                du=[32]*4 if method in ('sparse_delta','hybrid') else [0]*4;dd=du.copy();su=[54]*4 if method in ('pure_summary','hybrid') else [0]*4;sd=su.copy();comp=mids
                if rd==-1:up=dn=[0]*4;du=dd=su=sd=[0]*4;comp=[]
                if rd>=0:
                    for direction in ('up','down'):
                        for p in range(4):
                            for cname,mid,size in comp:
                                raw=packet(mid,p,direction=='down',round_id=rd);assert len(raw)==size
                                rel=f'audit_bins/r{rd}_{direction}_{cname}_p{p}.bin';f=run/rel;f.parent.mkdir(exist_ok=True);f.write_bytes(raw)
                                ars.append({'round':rd,'direction':direction,'component':cname,'peer_id':p,'exact_byte_length':len(raw),'crc32':zlib.crc32(raw[:28]+raw[32:])&0xffffffff,'packet_sha256':hashlib.sha256(raw).hexdigest(),'saved_bin_path':rel})
            peer=[loss]*4
            if method=='pure_summary' and rd>=0:peer=[loss-.3,loss+.1,loss+.1,loss+.1]
            row={'run_id':run.name,'method':method,'seed':42,'round':rd,'budget_bytes':budget,'tokens_seen_per_peer':max(rd,0)*10,'cumulative_wall_sec':.01+max(rd,0)*.1,'val_loss':loss,'val_perplexity':__import__('math').exp(loss),'evaluated_model_id':{'independent_local':'peer_mean_no_sync','sparse_delta':'global_synced_post_agg','pure_summary':'pure_summary_peer_mean','hybrid':'global_synced_hybrid_post_agg'}[method],'peer_val_losses':peer,'peer_val_loss_mean':loss,'peer_val_loss_std':0.0,'param_avg_val_loss':loss if method=='pure_summary' else None,'best_peer_val_loss':min(peer) if method=='pure_summary' else None,'peer_0_val_loss':peer[0] if method=='pure_summary' else None,'peer_weight_sha256s':['same']*4,'upload_bytes_per_peer':up,'download_bytes_per_peer':dn,'max_peer_total_bytes':max([u+d for u,d in zip(up,dn)]),'delta_upload_bytes_per_peer':du,'delta_download_bytes_per_peer':dd,'summary_upload_bytes_per_peer':su,'summary_download_bytes_per_peer':sd}
            if method=='pure_summary' and rd>=0:row['val_loss']=sum(peer)/4;row['val_perplexity']=__import__('math').exp(row['val_loss'])
            metrics.append(row)
        (run/'metrics.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in metrics));(run/'byte_audit_manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in ars))
    return root

def invoke(root,audit=AUD):
    return subprocess.run([sys.executable,str(audit),'--sweep-dir',str(root)],capture_output=True,text=True)
@pytest.fixture
def valid_sweep(tmp_path):
    root=make_sweep(tmp_path/'base');r=invoke(root);assert r.returncode==0,r.stdout+r.stderr;return root

def copy_sweep(valid_sweep,tmp_path):
    target=tmp_path/'sweep';shutil.copytree(valid_sweep,target);return target

def mutate_jsonl(path,fn):
    rows=[json.loads(x) for x in path.read_text().splitlines()];fn(rows);path.write_text(''.join(json.dumps(x,allow_nan=True)+'\n' for x in rows))
def hit(root):
    r=invoke(root);assert r.returncode==1 and '[FAIL]' in r.stdout,r.stdout+r.stderr

def test_valid_fixture_passes(valid_sweep):assert invoke(valid_sweep).returncode==0
def test_01_metrics_plus_one_overshoot(valid_sweep,tmp_path):
    r=copy_sweep(valid_sweep,tmp_path)/'sparse_delta_128';mutate_jsonl(r/'metrics.jsonl',lambda rows:rows.__setitem__(2,{**rows[2],'upload_bytes_per_peer':[129,32,32,32],'max_peer_total_bytes':161}));hit(r.parent)
def test_02_raw_packet_length_tamper(valid_sweep,tmp_path):
    root=copy_sweep(valid_sweep,tmp_path);f=next((root/'sparse_delta_128/audit_bins').glob('*.bin'));f.write_bytes(f.read_bytes()+b'\x00');hit(root)
def test_03_anchor_val_hash_overlap(valid_sweep,tmp_path):
    root=copy_sweep(valid_sweep,tmp_path);p=root/'pure_summary_128/split_hashes.json';h=json.loads(p.read_text());h['val_holdout'][0]=h['public_anchor_pool'][0];p.write_text(json.dumps(h));hit(root)
def test_04_peer_hash_overlap(valid_sweep,tmp_path):
    root=copy_sweep(valid_sweep,tmp_path);p=root/'pure_summary_128/split_hashes.json';h=json.loads(p.read_text());h['peer_train_1'][0]=h['peer_train_0'][0];p.write_text(json.dumps(h));hit(root)
def test_05_init_hash_mismatch(valid_sweep,tmp_path):
    root=copy_sweep(valid_sweep,tmp_path);p=root/'hybrid_200/run_manifest.json';r=json.loads(p.read_text());r['init_weight_sha256']='tampered';p.write_text(json.dumps(r));hit(root)
def test_06_crc_bitflip(valid_sweep,tmp_path):
    root=copy_sweep(valid_sweep,tmp_path);f=next((root/'sparse_delta_128/audit_bins').glob('*.bin'));b=bytearray(f.read_bytes());b[10]^=1;f.write_bytes(b);hit(root)
def test_07_duplicate_summary_id_with_valid_crc(valid_sweep,tmp_path):
    root=copy_sweep(valid_sweep,tmp_path);r=root/'pure_summary_128';f=next((r/'audit_bins').glob('*.bin'));b=bytearray(f.read_bytes());b[32+16+3]=1 # second token_id low byte -> duplicate first ID
    payload=bytes(b[32:]);h=HDR.unpack_from(b);h0=HDR.pack(*h[:11],0);crc=zlib.crc32(h0[:28]+payload)&0xffffffff;HDR.pack_into(b,0,*h[:11],crc);f.write_bytes(b)
    ars=[json.loads(x) for x in (r/'byte_audit_manifest.jsonl').read_text().splitlines()]
    for a in ars:
        if a['saved_bin_path']==str(f.relative_to(r)):a['packet_sha256']=hashlib.sha256(b).hexdigest();a['crc32']=crc
    (r/'byte_audit_manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in ars));hit(root)
def test_08_missing_eval_id(valid_sweep,tmp_path):
    root=copy_sweep(valid_sweep,tmp_path);p=root/'pure_summary_128/metrics.jsonl'
    def m(rows):rows[2].pop('evaluated_model_id')
    mutate_jsonl(p,m);hit(root)
def test_09_diverged_synced_hashes(valid_sweep,tmp_path):
    root=copy_sweep(valid_sweep,tmp_path);p=root/'sparse_delta_128/metrics.jsonl'
    mutate_jsonl(p,lambda rows:rows[2].update(peer_weight_sha256s=['a','b','a','a']));hit(root)
def test_10_nan_and_constant_placeholder_losses(valid_sweep,tmp_path):
    root=copy_sweep(valid_sweep,tmp_path);p=root/'pure_summary_128/metrics.jsonl';mutate_jsonl(p,lambda rows:[r.update(val_loss=float('nan')) for r in rows[1:]]);hit(root)
def test_11_zero_download_bytes(valid_sweep,tmp_path):
    root=copy_sweep(valid_sweep,tmp_path);p=root/'sparse_delta_128/metrics.jsonl';mutate_jsonl(p,lambda rows:rows[2].update(download_bytes_per_peer=[0]*4));hit(root)
def test_12_ast_src_import_injected_copy(valid_sweep,tmp_path):
    copy=tmp_path/'audit_injected.py';copy.write_text('from src.utils import sha256_bytes\n'+AUD.read_text());r=subprocess.run([sys.executable,str(copy),'--sweep-dir',str(valid_sweep)],capture_output=True,text=True,env={**os.environ,'PYTHONPATH':str(ROOT)});assert r.returncode==1 and '[FAIL] check_zero_src_imports' in r.stdout,r.stdout+r.stderr

def test_10b_constant_placeholder_losses(valid_sweep,tmp_path):
    root=copy_sweep(valid_sweep,tmp_path);p=root/'pure_summary_128/metrics.jsonl'
    def flatten(rows):
        for r in rows[1:]:r['val_loss']=9.0;r['val_perplexity']=__import__('math').exp(9.0);r['peer_val_losses']=[9.0]*4;r['peer_val_loss_mean']=9.0
    mutate_jsonl(p,flatten);hit(root)
def test_08b_pure_summary_loss_forged_to_best_peer(valid_sweep,tmp_path):
    root=copy_sweep(valid_sweep,tmp_path);p=root/'pure_summary_128/metrics.jsonl'
    def forge(rows):
        r=rows[2];r['val_loss']=r['best_peer_val_loss'];r['val_perplexity']=__import__('math').exp(r['val_loss'])
    mutate_jsonl(p,forge);hit(root)
