"""Shared, deterministic training and evaluation primitives for all methods."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch.nn import functional as F
from .codec import decode_summary_packet

def effective_anchor_seq_count(pool_size:int,seq_len:int,requested_anchor_seqs:int,n_slots:int,window_W:int=1):
    """Raise requested anchors only as needed to fill a packet's deterministic slots."""
    positions_per_seq=max(0,int(seq_len)-int(window_W))*int(window_W)
    required=math.ceil(int(n_slots)/positions_per_seq) if positions_per_seq else 0
    return min(int(pool_size),max(int(requested_anchor_seqs),required))

def deterministic_anchor_slots(pool_size:int,seq_len:int,anchor_seqs:int,n_slots:int,anchor_seed:int,window_W:int=1):
    """Regenerate slot indices from public metadata; each offset consumes one slot."""
    if pool_size<=0 or seq_len<2 or window_W<1: return []
    effective=effective_anchor_seq_count(pool_size,seq_len,anchor_seqs,n_slots,window_W)
    rng=np.random.Generator(np.random.PCG64(int(anchor_seed)&0xffffffffffffffff))
    seqs=rng.choice(pool_size,effective,replace=False)
    table=[(int(s),int(pos),int(w)) for s in seqs for pos in range(max(0,seq_len-window_W)) for w in range(1,window_W+1)]
    rng.shuffle(table)
    return table[:min(int(n_slots),len(table))]

def summary_kd_loss(logits, slot_positions, token_ids, consensus_logprobs, temperature=2.0):
    """Sparse-support soft cross entropy in FP32 over full-vocabulary log-softmax."""
    if not len(slot_positions): return logits.float().sum()*0.0
    z=logits.float(); ids=torch.as_tensor(token_ids,dtype=torch.long,device=z.device)
    lp=torch.as_tensor(consensus_logprobs,dtype=torch.float32,device=z.device)
    # Normalize only the communicated Top-m support, then retain full-vocab denominator.
    target=torch.softmax(lp/float(temperature),dim=-1)
    logp=F.log_softmax(z[slot_positions[:,0],slot_positions[:,1]]/float(temperature),dim=-1)
    selected=logp.gather(-1,ids)
    return (-(target*selected).sum(-1).mean())*(float(temperature)**2)

def train_local_steps(model,optimizer,tokens,steps,batch_size,seq_len,device='cpu',seed=0,
                      summary_packet=None,anchor_tokens=None,anchor_seqs=64,lambda_kd=0.5,
                      kd_temperature=2.0,kd_every_steps=2,window_W=1,scaler=None,grad_clip=1.0):
    """Train identical NTP batches; optionally mix previous-round public summary KD.

    Summary exchange is consulted only for r>=1 by the caller. Token counts include
    each actual anchor position evaluated for KD, not the full anchor pool.
    """
    model.train(); g=np.random.default_rng(seed); losses=[]; anchor_forward_tokens=0; kd_tokens=0
    decoded=None; slots=None
    if summary_packet is not None and anchor_tokens is not None:
        vocab=model.config.vocab_size; ids,lps,h=decode_summary_packet(summary_packet,vocab)
        slots=deterministic_anchor_slots(len(anchor_tokens),seq_len,anchor_seqs,h['n_slots'],h['anchor_seed'],window_W)
        decoded=(ids,lps)
    n=len(tokens)
    for step in range(int(steps)):
        inds=g.integers(0,max(1,n),size=batch_size); x=torch.as_tensor(tokens[inds,:seq_len],dtype=torch.long,device=device)
        optimizer.zero_grad(set_to_none=True)
        use_amp=(scaler is not None and torch.device(device).type=='cuda')
        if use_amp:
            ctx=torch.autocast(device_type='cuda',dtype=torch.float16)
        else:
            from contextlib import nullcontext
            ctx=nullcontext()
        with ctx:
            logits=model(x[:,:-1]); ntp=F.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),x[:,1:].reshape(-1))
            loss=ntp
            if decoded is not None and slots and (step % max(1,int(kd_every_steps))==0):
                # Bound the anchor batch and select exactly the deterministic packet slots.
                take=min(len(slots),max(1,int(batch_size)*max(1,seq_len-1)))
                chosen=slots[:take]; seq_ids=sorted(set(s for s,_,_ in chosen)); remap={s:i for i,s in enumerate(seq_ids)}
                ax=torch.as_tensor(anchor_tokens[seq_ids,:seq_len],dtype=torch.long,device=device)
                alogits=model(ax[:,:-1]); pmap={s:i for i,s in enumerate(seq_ids)}
                pos=np.asarray([(pmap[s],pos) for s,pos,_ in chosen],dtype=np.int64)
                k=min(len(chosen),decoded[0].shape[0]); pos=pos[:k]
                kd=summary_kd_loss(alogits,torch.as_tensor(pos,dtype=torch.long,device=device),decoded[0][:k],decoded[1][:k],kd_temperature)
                loss=ntp+float(lambda_kd)*kd
                anchor_forward_tokens+=len(seq_ids)*max(0,seq_len-1);kd_tokens+=k
        if scaler is not None and use_amp:
            scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),grad_clip);scaler.step(optimizer);scaler.update()
        else:
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),grad_clip);optimizer.step()
        losses.append(float(loss.detach().float()))
    return {'loss':float(np.mean(losses)) if losses else float('nan'),'anchor_forward_tokens':anchor_forward_tokens,'anchor_kd_tokens':kd_tokens}

def evaluate(model,tokens,device='cpu',batch_size=8):
    model.eval(); vals=[]
    with torch.no_grad():
        for start in range(0,len(tokens),batch_size):
            x=torch.as_tensor(tokens[start:start+batch_size],dtype=torch.long,device=device)
            logits=model(x[:,:-1]); vals.append(float(F.cross_entropy(logits.float().reshape(-1,logits.size(-1)),x[:,1:].reshape(-1))))
    return float(np.mean(vals))

def summary_js_divergence(peer_packets,vocab_size):
    """Mean pairwise JS over reported Top-m supports and mean prediction entropy."""
    decoded=[decode_summary_packet(b,vocab_size) for b in peer_packets]
    if len(decoded)<2:return 0.0,0.0
    n=min(x[0].shape[0] for x in decoded); js=[]; ents=[]
    for s in range(n):
        dists=[]
        for ids,lps,_ in decoded:
            prob=np.exp(lps[s].astype(np.float64)); prob/=max(prob.sum(),1e-30);d={int(i):float(p) for i,p in zip(ids[s],prob)};dists.append(d)
        ents.append(float(np.mean([-sum(p*math.log(max(p,1e-30)) for p in d.values()) for d in dists])))
        for i in range(len(dists)):
            for j in range(i+1,len(dists)):
                keys=set(dists[i])|set(dists[j]);p=np.array([dists[i].get(k,0) for k in keys]);q=np.array([dists[j].get(k,0) for k in keys]);m=(p+q)/2
                js.append(float(.5*np.sum(p*np.log(np.maximum(p,1e-30)/np.maximum(m,1e-30)))+.5*np.sum(q*np.log(np.maximum(q,1e-30)/np.maximum(m,1e-30)))))
    return float(np.mean(js)) if js else 0.0,float(np.mean(ents)) if ents else 0.0
