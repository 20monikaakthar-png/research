from __future__ import annotations
import argparse,copy,hashlib,json,math,os,shutil,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np,torch,yaml
from .model import ForesightGPT,ModelConfig,count_parameters
from .utils import set_seed,sha256_file,sha256_state_dict,atomic_write_json,append_jsonl,get_memory_stats
from .data import build_smoke_dataset,build_tinystories_noniid
from .methods import train_local_steps,evaluate,deterministic_anchor_slots,effective_anchor_seq_count,summary_js_divergence
from . import codec

def _load_tokens(path,seq_len):
    nbytes=Path(path).stat().st_size
    if nbytes%2 or (nbytes//2)%seq_len:raise ValueError(f'bad uint16 cache shape: {path}')
    return np.memmap(path,dtype=np.uint16,mode='r',shape=(nbytes//2//seq_len,seq_len)).astype(np.int64)
def _save_packet(run,manifest_rows,round_id,direction,component,pid,buf,save_raw):
    rel=None
    if save_raw:
        rel=Path('audit_bins')/f'r{round_id}_{direction}_{component}_p{pid}.bin';dest=run/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(buf);rel=str(rel)
    import zlib
    manifest_rows.append({'round':round_id,'direction':direction,'component':component,'peer_id':pid,'exact_byte_length':len(buf),'crc32':zlib.crc32(buf[:28]+buf[32:])&0xffffffff,'packet_sha256':hashlib.sha256(buf).hexdigest(),'saved_bin_path':rel})
def _flat(model):return torch.cat([p.detach().cpu().float().reshape(-1) for p in model.parameters()]).numpy()
def _load_flat(model,flat):
    off=0
    with torch.no_grad():
        for p in model.parameters():
            n=p.numel();p.copy_(torch.as_tensor(flat[off:off+n].reshape(p.shape),dtype=p.dtype,device=p.device));off+=n
    if off!=len(flat):raise ValueError('flat parameter size mismatch')
def _save_ckpt(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent);os.close(fd)
    try:
        torch.save(obj,tmp)
        with open(tmp,'rb') as f:os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def _atomic_jsonl_rows(path,rows):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        for row in rows:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def _read_jsonl(path):
    if not Path(path).exists():return []
    lines=Path(path).read_text().splitlines();rows=[]
    for i,line in enumerate(lines):
        if not line.strip():continue
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i==len(lines)-1:break  # discard only an interrupted trailing record on resume
            raise
    return rows
def _grad_scaler(enabled):
    if not enabled:return None
    try:return torch.amp.GradScaler('cuda')
    except (AttributeError,TypeError):return torch.cuda.amp.GradScaler()

def _get_data(cfg,out_dir,data_dir=None):
    target=Path(data_dir) if data_dir else Path(out_dir)/'data'
    target.mkdir(parents=True,exist_ok=True)
    manifest=target/'data_manifest.json'
    if manifest.exists():
        dm=json.loads(manifest.read_text())
        requested=str(cfg['data'].get('dataset','synthetic_noniid')).lower();actual=str(dm.get('dataset','')).lower()
        cache_ok=actual==requested and dm.get('seq_len')==int(cfg['data']['seq_len']) and int(dm.get('split_seed',-1))==int(cfg.get('seed',42)) and float(dm.get('dirichlet_alpha',-1))==float(cfg['data'].get('dirichlet_alpha',.3))
        cache_ok=cache_ok and (target/'split_hashes.json').is_file()
        if cache_ok:
            for meta in dm.get('splits',{}).values():
                f=target/meta.get('file','')
                if not f.is_file() or sha256_file(f)!=meta.get('chunk_id_list_sha256'):cache_ok=False;break
        if cache_ok:return {'peer_train_shards':[target/f'peer_{i}.bin' for i in range(4)],'public_anchor_pool':target/'anchor.bin','val_holdout':target/'val.bin','data_manifest':manifest,'split_hashes':target/'split_hashes.json'}
    if cfg['data'].get('dataset')=='tinystories':return build_tinystories_noniid(cfg,target)
    return build_smoke_dataset(cfg,target)

def _make_summary(model,anchor,cap,round_id,pid,top_m,seed,anchor_seqs,window_W,method_id):
    anchor_seed=(int(seed)+0x9E3779B9*int(round_id))&0xffffffff
    slots_cap=max(0,(int(cap)-48)//(3*top_m));effective=effective_anchor_seq_count(len(anchor),anchor.shape[1],anchor_seqs,slots_cap,window_W);slots=deterministic_anchor_slots(len(anchor),anchor.shape[1],effective,slots_cap,anchor_seed,window_W)
    ids=[];lps=[];seq_ids=sorted(set(s for s,_,_ in slots));mapidx={s:i for i,s in enumerate(seq_ids)}
    if slots:
        device=next(model.parameters()).device; xs=torch.as_tensor(anchor[seq_ids],dtype=torch.long,device=device);was_training=model.training;model.eval()
        with torch.no_grad(): logits=model(xs[:,:-1]).float().log_softmax(-1)
        if was_training:model.train()
        for s,pos,w in slots:
            pos=min(pos,logits.shape[1]-1); lp,ix=torch.topk(logits[mapidx[s],pos],top_m,sorted=True);ids.append(ix.cpu().numpy());lps.append(lp.cpu().numpy())
    if not ids:ids=np.zeros((0,top_m),np.int64);lps=np.zeros((0,top_m),np.float32)
    buf,meta=codec.encode_summary_packet((np.asarray(ids),np.asarray(lps)),top_m,window_W,anchor_seed,round_id,pid,cap,model.config.vocab_size,method_id=method_id)
    meta.update(anchor_forward_tokens=len(seq_ids)*max(0,anchor.shape[1]-1),effective_anchor_seqs=len(seq_ids),requested_anchor_seqs=int(anchor_seqs),slot_table=slots)
    return buf,meta

def _eval_param_average(peers,mc,val,device):
    avg=ForesightGPT(mc).to(device); states=[m.state_dict() for m in peers];out={}
    for k in states[0]:
        if states[0][k].is_floating_point():out[k]=sum(s[k].float() for s in states)/len(states)
        else:out[k]=states[0][k]
    avg.load_state_dict(out);return evaluate(avg,val,device)

def run_one(cfg,method,budget,out_dir,seed=None,max_steps=None,resume=False,data_dir=None,anchor_seqs=None,alpha=None):
    run=Path(out_dir);run.mkdir(parents=True,exist_ok=True);seed=int(seed if seed is not None else cfg.get('seed',42));set_seed(seed)
    if alpha is not None:cfg['alpha_hybrid']=float(alpha)
    data_cfg=cfg['data'];seq_len=int(data_cfg['seq_len']);data=_get_data(cfg,run,data_dir)
    shards=[_load_tokens(p,seq_len) for p in data['peer_train_shards']];anchor=_load_tokens(data['public_anchor_pool'],seq_len);val=_load_tokens(data['val_holdout'],seq_len)
    dm=json.loads(Path(data['data_manifest']).read_text());mcfg=dict(cfg['model']);mcfg['vocab_size']=int(dm['vocab_size']);mcfg['grad_checkpointing']=bool(cfg.get('grad_checkpointing',False));mc=ModelConfig(**mcfg)
    device=torch.device(cfg.get('device','cpu'));base=ForesightGPT(mc).to(device);init=copy.deepcopy(base.state_dict());init_hash=sha256_state_dict(init);nparams=count_parameters(base)
    init_path=run.parent/f'init_state_seed{seed}.pt'
    if init_path.exists():
        saved=torch.load(init_path,map_location=device,weights_only=False);saved_state=saved.get('state_dict',saved)
        if sha256_state_dict(saved_state)!=init_hash:raise ValueError('shared immutable init_state.pt hash mismatch')
        base.load_state_dict(saved_state);init=copy.deepcopy(base.state_dict())
    else:_save_ckpt(init_path,{'state_dict':{k:v.detach().cpu() for k,v in init.items()},'init_weight_sha256':init_hash})
    peers=[];opts=[]
    for _ in range(4):
        m=ForesightGPT(mc).to(device);m.load_state_dict(init);peers.append(m)
        opts.append(torch.optim.AdamW(m.parameters(),lr=float(cfg['train']['lr']),weight_decay=float(cfg['train'].get('weight_decay',.01)),betas=(.9,.95)))
    train_cfg=cfg['train'];rounds=int(train_cfg['n_rounds']);steps=int(max_steps or train_cfg['local_steps_per_round']);
    if cfg.get('experiment_name','').startswith('smoke'):rounds=min(rounds,4)
    scaler=_grad_scaler(device.type=='cuda' and cfg.get('dtype')=='float16_amp')
    total_elems=sum(p.numel() for p in peers[0].parameters());residual=[np.zeros(total_elems,dtype=np.float32) for _ in range(4)];global_flat=_flat(base);previous_summary=None;start=time.time();tokens_done=0
    metrics=run/'metrics.jsonl';auditpath=run/'byte_audit_manifest.jsonl';auditrows=[]
    ckpt_path=run/'ckpt_latest.pt'; first_round=0
    if resume and ckpt_path.exists():
        state=torch.load(ckpt_path,map_location=device,weights_only=False)
        if state.get('init_weight_sha256')!=init_hash:raise ValueError('checkpoint initialization hash mismatch')
        first_round=int(state['round_id'])+1
        for m,s in zip(peers,state['peer_states']):m.load_state_dict(s)
        for o,s in zip(opts,state['optimizer_states']):o.load_state_dict(s)
        global_flat=state['global_flat'];residual=state['residual'];previous_summary=state.get('previous_summary');tokens_done=state.get('tokens_seen_per_peer',0)
        rows=[x for x in _read_jsonl(metrics) if int(x.get('round',-1))<=first_round-1];_atomic_jsonl_rows(metrics,rows)
        auditrows=[x for x in _read_jsonl(auditpath) if int(x.get('round',-1))<=first_round-1];_atomic_jsonl_rows(auditpath,auditrows)
    elif metrics.exists():
        for p in run.iterdir():
            if p.is_file() and (p.name.startswith('ckpt_') or p.name in ('metrics.jsonl','byte_audit_manifest.jsonl','RUN_COMPLETE.marker')):p.unlink()
    if first_round==0:
        for m in peers:m.load_state_dict(init)
        init_losses=[evaluate(m,val,device) for m in peers]
        initial={'run_id':run.name,'method':method,'seed':seed,'round':-1,'global_local_step':0,'tokens_seen_per_peer':0,'total_tokens_seen_all_peers':0,'budget_bytes':int(budget),'val_loss':float(np.mean(init_losses)),'val_perplexity':math.exp(min(float(np.mean(init_losses)),20)),'evaluated_model_id':{'independent_local':'peer_mean_no_sync','sparse_delta':'global_synced_post_agg','pure_summary':'pure_summary_peer_mean','hybrid':'global_synced_hybrid_post_agg'}[method],'peer_val_losses':init_losses,'peer_val_loss_mean':float(np.mean(init_losses)),'peer_val_loss_std':float(np.std(init_losses)),'param_avg_val_loss':float(np.mean(init_losses)) if method=='pure_summary' else None,'param_avg_tag':'pure_summary_param_avg_ref' if method=='pure_summary' else ('post_hoc_param_avg_diagnostic' if method=='independent_local' else None),'best_peer_val_loss':min(init_losses) if method=='pure_summary' else None,'peer_0_val_loss':init_losses[0] if method=='pure_summary' else None,'peer_weight_sha256s':[sha256_state_dict(m.state_dict()) for m in peers],'upload_bytes_per_peer':[0]*4,'download_bytes_per_peer':[0]*4,'max_peer_total_bytes':0,'mean_peer_total_bytes':0.0,'cumulative_wall_sec':0.001}
        _atomic_jsonl_rows(metrics,[initial]);_atomic_jsonl_rows(auditpath,[])
        _save_ckpt(ckpt_path,{'round_id':-1,'peer_states':[m.state_dict() for m in peers],'optimizer_states':[o.state_dict() for o in opts],'global_flat':global_flat,'residual':residual,'previous_summary':None,'tokens_seen_per_peer':0,'init_weight_sha256':init_hash})
    else:
        rm=run/'run_manifest.json'
        if rm.exists() and json.loads(rm.read_text()).get('init_weight_sha256')!=init_hash:raise ValueError('resume init hash mismatch')
    if (run/'RUN_COMPLETE.marker').exists() and resume:return run
    top_m=int(train_cfg.get('top_m',8));window_W=int(train_cfg.get('window_W',1));n_anchor=int(anchor_seqs or train_cfg.get('anchor_seqs',64));beta=float(train_cfg.get('beta_ef',1));alpha=float(cfg.get('alpha_hybrid',.5));quant=int(train_cfg.get('quant_bits',2));wall0=time.time()
    for r in range(first_round,rounds):
        tick=time.time();anchors_fwd=0;anchors_kd=0
        if method in ('sparse_delta','hybrid'):
            for m in peers:_load_flat(m,global_flat)
        for p in range(4):
            stats=train_local_steps(peers[p],opts[p],shards[p],steps,int(train_cfg['batch_size']),seq_len,device,seed+1000*p+r,
                    summary_packet=previous_summary if method in ('pure_summary','hybrid') and r>=1 else None,
                    anchor_tokens=anchor if r>=1 else None,anchor_seqs=n_anchor,lambda_kd=float(train_cfg.get('lambda_kd',.5)),
                    kd_temperature=float(train_cfg.get('kd_temperature',2.0)),kd_every_steps=int(train_cfg.get('kd_every_steps',1)),window_W=window_W,scaler=scaler,grad_clip=float(train_cfg.get('grad_clip',1.0)))
            anchors_fwd=max(anchors_fwd,stats['anchor_forward_tokens']);anchors_kd=max(anchors_kd,stats['anchor_kd_tokens'])
        peer_pre=[evaluate(m,val,device) for m in peers]
        up=[0]*4;down=[0]*4;du=[0]*4;dd=[0]*4;su=[0]*4;sd=[0]*4;summary_mass=None;jsdiv=None;peer_entropy=None;effective_anchor_count=None;packet_round=[];delta_up_packets=[];delta_down_packet=None
        save_all=bool(cfg.get('save_all_audit_bins',False));sample_rounds={0,max(0,rounds//2),max(0,rounds-1)};save_raw=save_all or r in sample_rounds
        if method in ('sparse_delta','hybrid'):
            cc=codec.hybrid_caps(budget,alpha) if method=='hybrid' else {'delta_up':budget//2,'delta_down':budget-budget//2,'summary_up':0,'summary_down':0}
            upbuf=[]
            for p,m in enumerate(peers):
                delta=_flat(m)-global_flat
                b,residual[p],_=codec.encode_sparse_delta_chunked(delta,cc['delta_up'],quant,r,p,error_feedback=beta*residual[p],method_id=3 if method=='hybrid' else 1)
                upbuf.append(b);delta_up_packets.append(b);du[p]=len(b);up[p]+=len(b);_save_packet(run,packet_round,r,'up','delta',p,b,save_raw)
            downbuf,_=codec.aggregate_sparse_deltas(upbuf,total_elems,cc['delta_down'],quant,r,method_id=3 if method=='hybrid' else 1);delta_down_packet=downbuf
            decoded,_=codec.decode_sparse_delta_chunked(downbuf,total_elems);aggregate=np.zeros(total_elems,dtype=np.float32)
            for cid,x in decoded.items():aggregate[cid*256:min((cid+1)*256,total_elems)]=x[:max(0,min(256,total_elems-cid*256))]
            global_flat=global_flat+float(train_cfg.get('outer_lr',1.0))*aggregate
            for p,m in enumerate(peers):_load_flat(m,global_flat);dd[p]=len(downbuf);down[p]+=len(downbuf);_save_packet(run,packet_round,r,'down','delta',p,downbuf,save_raw)
        if method in ('pure_summary','hybrid'):
            cc=codec.hybrid_caps(budget,alpha) if method=='hybrid' else {'summary_up':budget//2,'summary_down':budget-budget//2}
            sid=4 if method=='hybrid' else 2; sb=[]
            for p,m in enumerate(peers):
                b,meta=_make_summary(m,anchor,cc['summary_up'],r,p,top_m,seed,n_anchor,window_W,sid);sb.append(b);su[p]=len(b);up[p]+=len(b);anchors_fwd=max(anchors_fwd,meta['anchor_forward_tokens']);effective_anchor_count=meta['effective_anchor_seqs'];_save_packet(run,packet_round,r,'up','summary',p,b,save_raw)
            downbuf,sm=codec.aggregate_summary_packets(sb,cc['summary_down'],top_m,window_W,(seed+0x9E3779B9*r)&0xffffffff,r,mc.vocab_size,method_id=sid);previous_summary=downbuf;summary_mass=sm.get('consensus_mass_retained')
            jsdiv,peer_entropy=summary_js_divergence(sb,mc.vocab_size)
            for p in range(4):sd[p]=len(downbuf);down[p]+=len(downbuf);_save_packet(run,packet_round,r,'down','summary',p,downbuf,save_raw)
        if method=='hybrid':
            for p in range(4):codec.decode_hybrid_packet(delta_up_packets[p]+sb[p],total_elems,mc.vocab_size)
            codec.decode_hybrid_packet(delta_down_packet+previous_summary,total_elems,mc.vocab_size)
        if method=='independent_local':
            post=[evaluate(m,val,device) for m in peers];v=float(np.mean(post));ev='peer_mean_no_sync';param_avg=_eval_param_average(peers,mc,val,device);best=None;peer0=None
        elif method=='pure_summary':
            post=[evaluate(m,val,device) for m in peers];v=float(np.mean(post));ev='pure_summary_peer_mean';param_avg=_eval_param_average(peers,mc,val,device);best=min(post);peer0=post[0]
        else:
            post=peer_pre;v=evaluate(peers[0],val,device);ev='global_synced_hybrid_post_agg' if method=='hybrid' else 'global_synced_post_agg';param_avg=None;best=None;peer0=None
        peer_hashes=[sha256_state_dict(m.state_dict()) for m in peers]
        if method in ('sparse_delta','hybrid') and len(set(peer_hashes))!=1:raise AssertionError('synchronized peers diverged')
        totals=[up[i]+down[i] for i in range(4)];assert all(total<=budget for total in totals)
        caps=codec.hybrid_caps(budget,alpha) if method=='hybrid' else {'delta_up':budget//2,'delta_down':budget-budget//2,'summary_up':budget//2,'summary_down':budget-budget//2}
        for p in range(4):
            if method!='independent_local':assert up[p]<=caps['delta_up']+caps['summary_up'] and down[p]<=caps['delta_down']+caps['summary_down']
        # Append all packet audit rows for this round before checkpoint commit; resume truncates uncommitted tails.
        auditrows=_read_jsonl(auditpath)+packet_round;_atomic_jsonl_rows(auditpath,auditrows)
        tokens_done+=(steps*int(train_cfg['batch_size'])*(seq_len-1))
        rec={'run_id':run.name,'method':method,'seed':seed,'round':r,'global_local_step':(r+1)*steps,'tokens_seen_per_peer':tokens_done,'total_tokens_seen_all_peers':tokens_done*4,'anchor_forward_tokens_per_peer':anchors_fwd,'anchor_kd_tokens_per_peer':anchors_kd,'budget_bytes':int(budget),'alpha':alpha if method=='hybrid' else None,'anchor_seqs':n_anchor,'effective_anchor_seqs':effective_anchor_count,'window_W':window_W,'top_m':top_m,'quant_bits':quant,'upload_bytes_per_peer':up,'download_bytes_per_peer':down,'max_peer_total_bytes':max(totals),'mean_peer_total_bytes':float(np.mean(totals)),'delta_upload_bytes_per_peer':du,'delta_download_bytes_per_peer':dd,'summary_upload_bytes_per_peer':su,'summary_download_bytes_per_peer':sd,'coordinator_ingress_bytes':sum(up),'coordinator_egress_bytes':sum(down),'byte_manifest_sha256':hashlib.sha256(''.join(sorted(x['packet_sha256'] for x in packet_round)).encode()).hexdigest(),'val_loss':v,'val_perplexity':math.exp(min(v,20)),'evaluated_model_id':ev,'peer_val_losses':post,'peer_val_loss_mean':float(np.mean(post)),'peer_val_loss_std':float(np.std(post)),'param_avg_val_loss':param_avg,'param_avg_tag':'pure_summary_param_avg_ref' if method=='pure_summary' else ('post_hoc_param_avg_diagnostic' if method=='independent_local' else None),'best_peer_val_loss':best,'best_peer_tag':'pure_summary_best_peer_ref' if method=='pure_summary' else None,'peer_0_val_loss':peer0,'peer_0_tag':'pure_summary_peer0_ref' if method=='pure_summary' else None,'peer_weight_sha256s':peer_hashes,'summary_consensus_mass_retained':summary_mass,'summary_peer_js_divergence':jsdiv,'summary_mean_prediction_entropy':peer_entropy,'round_wall_sec':time.time()-tick,'cumulative_wall_sec':max(.002,time.time()-wall0),**get_memory_stats()}
        metrics_rows=_read_jsonl(metrics)+[rec];_atomic_jsonl_rows(metrics,metrics_rows)
        _save_ckpt(ckpt_path,{'round_id':r,'peer_states':[m.state_dict() for m in peers],'optimizer_states':[o.state_dict() for o in opts],'global_flat':global_flat,'residual':residual,'previous_summary':previous_summary,'tokens_seen_per_peer':tokens_done,'init_weight_sha256':init_hash})
        atomic_write_json(run/'progress.json',{'last_committed_round':r,'tokens_seen_per_peer':tokens_done})
    run_manifest={'run_id':run.name,'method':method,'budget_bytes':int(budget),'seed':seed,'init_weight_sha256':init_hash,'data_manifest_sha256':sha256_file(data['data_manifest']),'tokenizer_sha256':dm['tokenizer_sha256'],'parameter_count':nparams,'steps_per_round':steps,'n_rounds':rounds,'device':str(device),'tokenizer_id':dm['tokenizer_id']}
    atomic_write_json(run/'run_manifest.json',run_manifest)
    for p in ('data_manifest.json','split_hashes.json','tokenizer_fit_hashes.json'):
        src=Path(data['data_manifest']).parent/p
        if src.exists() and src.resolve()!=(run/p).resolve():shutil.copyfile(src,run/p)
    if first_round>=rounds:atomic_write_json(run/'RUN_COMPLETE.marker',{'completed':True,'last_round':rounds-1})
    return run

def _run_with_oom_fallback(cfg,method,budget,run,seed,max_steps,resume,data_dir,n_anchor,alpha):
    try:return run_one(cfg,method,budget,run,seed,max_steps,resume,data_dir,n_anchor,alpha)
    except RuntimeError as exc:
        oom_type=getattr(torch.cuda,'OutOfMemoryError',RuntimeError);is_oom=torch.cuda.is_available() and ('out of memory' in str(exc).lower() or isinstance(exc,oom_type))
        if not is_oom or cfg.get('grad_checkpointing',False):raise
        torch.cuda.empty_cache()
        import gc;gc.collect()
        cfg['grad_checkpointing']=True
        return run_one(cfg,method,budget,run,seed,max_steps,True,data_dir,n_anchor,alpha)

def _run_sweep(cfg,root,args):
    data_dir=Path(args.data_dir) if args.data_dir else root/'shared_data'
    if cfg['data'].get('dataset')=='tinystories':data=_get_data(cfg,root,data_dir)
    else:data=_get_data(cfg,root,data_dir)
    if cfg['data'].get('dataset')=='tinystories':
        cfg['model']['vocab_size']=json.loads(Path(data['data_manifest']).read_text())['vocab_size']
    if args.mode=='smoke':
        cases=[('independent_local',0)] + [(m,int(b)) for m in cfg.get('methods',[]) if m!='independent_local' for b in cfg.get('budgets_bytes',[4096,65536])]
    elif args.mode=='anchor_sweep':cases=[('pure_summary',262144)]
    else:cases=[('independent_local',0)]+[(m,int(b)) for m in ('sparse_delta','pure_summary','hybrid') for b in cfg.get('budgets_bytes',[65536,262144,1048576])]
    for method,budget in cases:
        if args.method and method!=args.method:continue
        if args.budget_bytes is not None and budget!=args.budget_bytes:continue
        seq=[args.anchor_seqs] if args.anchor_seqs else ([16,64,256] if args.mode=='anchor_sweep' else [None])
        for n_anchor in seq:
            suffix=(f'_a{n_anchor}' if n_anchor is not None and args.mode=='anchor_sweep' else (f'_alpha{args.alpha:.2f}' if method=='hybrid' and args.alpha is not None else ''))
            run=root/f'{method}_{budget}_seed{cfg["seed"]}{suffix}'
            if (run/'RUN_COMPLETE.marker').exists():
                audit_script=Path(__file__).resolve().parents[1]/'verify'/'audit_killtest.py'
                audited=subprocess.run([sys.executable,str(audit_script),'--sweep-dir',str(run)],capture_output=True,text=True)
                if audited.returncode==0:continue
                raise RuntimeError(f'Completed run failed independent audit; preserve for inspection: {run}')
            _run_with_oom_fallback(cfg,method,budget,run,cfg['seed'],args.max_steps_override,args.resume,data_dir,n_anchor,args.alpha)
    return root

def _timing_probe(cfg,root):
    if not torch.cuda.is_available():raise SystemExit('Timing probe requires verified CUDA; local CPU-only timing is prohibited.')
    data=_get_data(cfg,root,root/'timing_data');seq=int(cfg['data']['seq_len']);train=_load_tokens(data['peer_train_shards'][0],seq);anchor=_load_tokens(data['public_anchor_pool'],seq)
    dm=json.loads(Path(data['data_manifest']).read_text());mconf=dict(cfg['model']);mconf['vocab_size']=dm['vocab_size'];mconf['grad_checkpointing']=bool(cfg.get('grad_checkpointing',False));mc=ModelConfig(**mconf);model=ForesightGPT(mc).cuda();opt=torch.optim.AdamW(model.parameters(),lr=cfg['train']['lr']);scaler=_grad_scaler(True)
    packet,_=_make_summary(model,anchor,max(64*1024,codec.hybrid_caps(262144,.5)['summary_up']),0,0,int(cfg['train'].get('top_m',8)),cfg['seed'],int(cfg['train'].get('anchor_seqs',64)),int(cfg['train'].get('window_W',1)),2)
    def bench(kd=False):
        # exactly 100 optimizer steps; warm-up included in reported value for conservative ETA.
        t0=time.perf_counter();stats=None
        for i in range(100):
            stats=train_local_steps(model,opt,train,1,int(cfg['train']['batch_size']),seq,'cuda',42+i,
               summary_packet=packet if kd else None,anchor_tokens=anchor if kd else None,anchor_seqs=cfg['train'].get('anchor_seqs',64),lambda_kd=cfg['train'].get('lambda_kd',.5),scaler=scaler)
        torch.cuda.synchronize();return (time.perf_counter()-t0)/100,stats
    torch.cuda.reset_peak_memory_stats();ntp_sec,_=bench(False);kd_sec,kd_stats=bench(True)
    rounds=int(cfg['train']['n_rounds']);steps=int(cfg['train']['local_steps_per_round']);peers=int(cfg.get('n_peers',4));
    # Core matrix: four local-only runs have NTP only; six summary-bearing runs use KD after round zero.
    ntp_steps=10*rounds*steps*peers
    kd_steps=6*max(0,rounds-1)*steps*peers
    projected=(ntp_sec*ntp_steps+kd_sec*kd_steps)/3600
    recommended=rounds if projected<=4 else max(1,int(rounds*4/projected))
    result={'sec_per_step_ntp':ntp_sec,'sec_per_step_kd':kd_sec,'anchor_forward_sec_per_round':kd_sec*steps,'peak_vram_mib':torch.cuda.max_memory_allocated()/2**20,'peak_ram_mib':get_memory_stats()['ram_mib'],'projected_core_gpu_hours':projected,'recommended_n_rounds_if_over_4h':recommended,'proceed_to_sweep':False}
    atomic_write_json(Path(root)/'timing_probe.json',result);print(json.dumps(result,indent=2));return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['smoke','timing','killtest','anchor_sweep','workshop'],required=True);ap.add_argument('--config',required=True);ap.add_argument('--output-dir',required=True);ap.add_argument('--data-dir');ap.add_argument('--resume',action='store_true');ap.add_argument('--seed',type=int);ap.add_argument('--budget-bytes',type=int);ap.add_argument('--method');ap.add_argument('--anchor-seqs',type=int);ap.add_argument('--alpha',type=float);ap.add_argument('--max-steps-override',type=int);a=ap.parse_args()
    cfg=yaml.safe_load(open(a.config));cfg['seed']=a.seed if a.seed is not None else cfg.get('seed',42);root=Path(a.output_dir);root.mkdir(parents=True,exist_ok=True)
    if a.mode=='timing':
        _timing_probe(cfg,root);return
    if a.mode in ('killtest','anchor_sweep','workshop') and not torch.cuda.is_available():raise SystemExit(f'{a.mode} mode requires verified CUDA; no local GPU run launched.')
    _run_sweep(cfg,root,a);print(f'{a.mode} complete: {root}')
if __name__=='__main__':main()
