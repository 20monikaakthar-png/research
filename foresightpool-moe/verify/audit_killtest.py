#!/usr/bin/env python3
"""Standalone standard-library auditor. Deliberately imports nothing from src/."""
import ast,argparse,hashlib,json,math,pathlib,struct,sys,zlib
H=struct.Struct('<4sBBBBIHHIIII');S=struct.Struct('<IIBBeeH')
def read_json(p):
    with open(p) as f:return json.load(f)
def jsonl(p):
    with open(p) as f:return [json.loads(x) for x in f if x.strip()]
def _print(name,ok,detail=''):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}");return bool(ok)
def _packet_ok(raw,a,vocab_size):
    if len(raw)<32:return False
    h=H.unpack_from(raw);payload=raw[32:]
    if h[0]!=b'FP01' or h[1]!=1 or h[7]!=0 or len(raw)!=32+h[10]:return False
    if zlib.crc32(raw[:28]+payload)&0xffffffff!=h[11]:return False
    if a.get('crc32') is not None and zlib.crc32(raw[:28]+payload)&0xffffffff!=a['crc32']:return False
    mid=h[2]
    if h[5]!=int(a.get('round',-1)):return False
    if a.get('direction')=='down' and (h[6]!=65535 or not (h[4]&1)):return False
    if a.get('direction')=='up' and (h[6]!=int(a.get('peer_id',-1)) or (h[4]&1)):return False
    if a.get('component')=='delta' and mid not in (1,3):return False
    if a.get('component')=='summary' and mid not in (2,4):return False
    if mid in (1,3):
        if h[3] not in (2,8):return False
        unit=70 if h[3]==2 else 262
        if len(payload)%unit:return False
        ids=[struct.unpack_from('<I',payload,i)[0] for i in range(0,len(payload),unit)]
        if len(ids)!=len(set(ids)) or len(ids)!=h[9]:return False
        if any(cid>=((h[8]+255)//256) for cid in ids):return False
    if mid in (2,4):
        if len(payload)<16:return False
        seed,n,m,w,qmin,qmax,res=S.unpack_from(payload)
        wide=bool(h[4]&2);ib=4 if wide else 2;entry=ib+1
        if res or not math.isfinite(qmin+qmax) or qmin>qmax or h[8]!=n or (h[9]&0xffff)!=m or ((h[9]>>16)&0xffff)!=w or h[10]!=16+n*m*entry:return False
        off=16
        for _ in range(n):
            ids=[]
            for __ in range(m):
                tok=struct.unpack_from('<I' if wide else '<H',payload,off)[0];ids.append(tok);off+=ib+1
            if len(ids)!=len(set(ids)):return False
            if any(tok<0 or tok>=vocab_size for tok in ids):return False
    return True

def _cross_run_parity(run_dirs):
    try:
        entries=[]
        for r in run_dirs:
            rm=read_json(r/'run_manifest.json');rows=jsonl(r/'metrics.jsonl')
            entries.append((r,rm,rows))
        first=entries[0][1]
        for _,rm,_ in entries[1:]:
            for key in ('init_weight_sha256','data_manifest_sha256','tokenizer_sha256'):
                if rm.get(key)!=first.get(key):return False,f'{key} mismatch'
        seq0=[int(x['round']) for x in entries[0][2]]
        token0=[int(x.get('tokens_seen_per_peer',0)) for x in entries[0][2]]
        val0=next((float(x['val_loss']) for x in entries[0][2] if int(x['round'])==-1),None)
        if val0 is None:return False,'missing initial validation row'
        for r,rm,rows in entries[1:]:
            if [int(x['round']) for x in rows]!=seq0:return False,f'round sequence mismatch: {r.name}'
            if [int(x.get('tokens_seen_per_peer',0)) for x in rows]!=token0:return False,f'token counter mismatch: {r.name}'
            v=next((float(x['val_loss']) for x in rows if int(x['round'])==-1),None)
            if v is None or not math.isfinite(v) or abs(v-val0)>1e-4:return False,f'initial val mismatch: {r.name}'
        return True,f'{len(entries)} run directories share init/data/tokenizer hashes, rounds, tokens, and initial loss'
    except Exception as e:return False,str(e)

def audit(run,audit_file=None,parity_result=None):
    run=pathlib.Path(run);fails=[]
    def check(n,ok,d=''):
        if not _print(n,ok,d):fails.append(n)
    try:
        tree=ast.parse(pathlib.Path(audit_file or __file__).read_text());imports=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):imports.extend(x.name for x in node.names)
            if isinstance(node,ast.ImportFrom):imports.append(node.module or '')
        check('check_zero_src_imports',not any(x=='src' or x.startswith('src.') for x in imports),str(imports))
    except Exception as e:check('check_zero_src_imports',False,str(e))
    required=['run_manifest.json','data_manifest.json','metrics.jsonl','byte_audit_manifest.jsonl']
    try:
        for x in required:
            if not (run/x).is_file():raise FileNotFoundError(x)
        rm=read_json(run/'run_manifest.json');dm=read_json(run/'data_manifest.json');rows=jsonl(run/'metrics.jsonl');ars=jsonl(run/'byte_audit_manifest.jsonl')
        check('check_manifest_presence_and_schema',True,f'{len(rows)} JSONL metrics, {len(ars)} packet audit records')
    except Exception as e:
        check('check_manifest_presence_and_schema',False,str(e));return fails
    try:
        hashes=read_json(run/dm['split_hashes_file']);sets={k:set(v) for k,v in hashes.items()};over=[];keys=list(sets)
        fitfile=dm.get('tokenizer_fit_hashes_file')
        if fitfile:
            fitset=set(read_json(run/fitfile))
            if fitset!=sets.get('tokenizer_fit_corpus',set()):over.append(('tokenizer_fit_file_mismatch',fitfile,len(fitset)))
        for i,a in enumerate(keys):
            for b in keys[i+1:]:
                if sets[a]&sets[b]:over.append((a,b,len(sets[a]&sets[b])))
        check('check_data_disjointness',not over,str(over or 'all split hash sets disjoint'))
    except Exception as e:check('check_data_disjointness',False,str(e))
    byteok=True
    for r in rows:
        up=r.get('upload_bytes_per_peer',[]);dn=r.get('download_bytes_per_peer',[]);B=int(r.get('budget_bytes',-1));round_id=int(r.get('round',0));method=r.get('method')
        if B<0 or len(up)!=len(dn) or any(not isinstance(x,int) or x<0 for x in up+dn) or any(u+d>B for u,d in zip(up,dn)):byteok=False
        if method=='independent_local' and any(up+dn):byteok=False
        if round_id>=0 and method!='independent_local' and (not all(up) or not all(dn)):byteok=False
        if round_id>=0 and method=='hybrid':
            for p in range(len(up)):
                if r.get('delta_upload_bytes_per_peer',[0]*len(up))[p]+r.get('summary_upload_bytes_per_peer',[0]*len(up))[p]!=up[p]:byteok=False
                if r.get('delta_download_bytes_per_peer',[0]*len(dn))[p]+r.get('summary_download_bytes_per_peer',[0]*len(dn))[p]!=dn[p]:byteok=False
        if r.get('max_peer_total_bytes')!=max([u+d for u,d in zip(up,dn)] or [0]):byteok=False
    check('check_byte_budgets_jsonl',byteok,f'{len(rows)} records checked including per-peer uplink+downlink')
    reconciled=True
    for r in rows:
        for p in range(len(r.get('upload_bytes_per_peer',[]))):
            for direction,want in (('up',r['upload_bytes_per_peer'][p]),('down',r['download_bytes_per_peer'][p])):
                got=sum(int(x['exact_byte_length']) for x in ars if x.get('round')==r.get('round') and x.get('peer_id')==p and x.get('direction')==direction)
                if got!=want:reconciled=False
    for a in ars:
        if int(a.get('exact_byte_length',-1))<0:reconciled=False
    check('check_byte_audit_manifest_reconciliation',reconciled,f'{len(ars)} raw packet entries reconciled')
    rawok=True
    for a in ars:
        rel=a.get('saved_bin_path')
        if not rel:continue
        p=run/rel
        try:
            raw=p.read_bytes()
            if len(raw)!=int(a['exact_byte_length']) or hashlib.sha256(raw).hexdigest()!=a['packet_sha256'] or not _packet_ok(raw,a,int(dm.get('vocab_size',65536))):rawok=False
        except Exception:rawok=False
    check('check_raw_binary_packets',rawok,f'{sum(bool(x.get("saved_bin_path")) for x in ars)} saved binary packets CRC/header/payload checked')
    local_identity=bool(rm.get('init_weight_sha256') and rm.get('data_manifest_sha256') and rm.get('tokenizer_sha256'))
    try:local_identity=local_identity and hashlib.sha256((run/'data_manifest.json').read_bytes()).hexdigest()==rm.get('data_manifest_sha256')
    except Exception:local_identity=False
    if parity_result is None:parity_result=(local_identity,'run identity fields present and data manifest hash matches')
    else:parity_result=(bool(parity_result[0] and local_identity),parity_result[1]+'; local data manifest hash '+('matches' if local_identity else 'mismatch'))
    check('check_fair_comparison_parity',parity_result[0],parity_result[1])
    globalok=True;numeric=True;monotonic=True;prev_round=-2;prev_tokens=-1;prev_wall=-1;group=[]
    for r in rows:
        method=r.get('method');rd=int(r.get('round',-1));
        if not r.get('evaluated_model_id'):globalok=False
        if method in ('sparse_delta','hybrid') and rd>=0 and len(set(r.get('peer_weight_sha256s',[])))!=1:globalok=False
        if method=='pure_summary' and rd>=0:
            pv=r.get('peer_val_losses',[])
            if r.get('evaluated_model_id')!='pure_summary_peer_mean' or not isinstance(r.get('param_avg_val_loss'),(int,float)) or not isinstance(r.get('best_peer_val_loss'),(int,float)) or not pv or abs(float(r['val_loss'])-sum(pv)/len(pv))>1e-5:globalok=False
        for key in ('val_loss','val_perplexity'):
            v=r.get(key)
            if not isinstance(v,(int,float)) or not math.isfinite(v) or v<0:numeric=False
        if rd>=0 and float(r['val_loss'])<15 and abs(math.exp(float(r['val_loss']))-float(r['val_perplexity']))>1e-2:numeric=False
        if rd<=prev_round or int(r.get('tokens_seen_per_peer',0))<prev_tokens or float(r.get('cumulative_wall_sec',0))<prev_wall or float(r.get('cumulative_wall_sec',0))<=0:monotonic=False
        prev_round=rd;prev_tokens=int(r.get('tokens_seen_per_peer',0));prev_wall=float(r.get('cumulative_wall_sec',0))
        if rd>=0:group.append(float(r.get('val_loss',-1)))
    if len(group)>=3 and len(set(group))==1:numeric=False
    check('check_global_model_consistency',globalok,'canonical evaluation identifiers, pure-summary references, synced hashes')
    check('check_numerical_sanity',numeric,'finite losses/perplexities, consistency, nonconstant trajectories')
    check('check_wall_time_and_monotonic_counters',monotonic,'strict rounds, nondecreasing tokens/time')
    report={'run_dir':str(run),'passed':10-len(fails),'failed':fails,'checks':10}
    with (run/'audit_report.json').open('w') as f:json.dump(report,f,indent=2)
    return fails

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sweep-dir',required=True);a=ap.parse_args();root=pathlib.Path(a.sweep_dir);runs=sorted(p.parent for p in root.rglob('run_manifest.json'))
    if not runs and (root/'run_manifest.json').exists():runs=[root]
    if not runs:print('[FAIL] no run manifests found');return 1
    parity=_cross_run_parity(runs);allfails=[]
    for r in runs:allfails.extend(audit(r,parity_result=parity) )
    if not _print('check_sweep_cross_run_parity',parity[0],parity[1]):allfails.append('check_sweep_cross_run_parity')
    print('ALL PASS' if not allfails else f'FAILURES: {len(allfails)}')
    return 0 if not allfails else 1
if __name__=='__main__':sys.exit(main())
