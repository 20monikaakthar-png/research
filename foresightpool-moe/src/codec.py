"""Deterministic byte codecs. All capacities include packet headers and CRC."""
import math, struct, zlib
import numpy as np
HEADER=struct.Struct('<4sBBBBIHHIIII')
SUB=struct.Struct('<IIBBeeH')
CHUNK=256
MAGIC=b'FP01'

def _packet(method,quant,flags,round_id,peer_id,n_elements,n_items,payload):
    h0=HEADER.pack(MAGIC,1,method,quant,flags,round_id,peer_id,0,n_elements,n_items,len(payload),0)
    crc=zlib.crc32(h0[:28]+payload)&0xffffffff
    buf=HEADER.pack(MAGIC,1,method,quant,flags,round_id,peer_id,0,n_elements,n_items,len(payload),crc)+payload
    return buf

def _unpack(buf):
    if len(buf)<32: raise ValueError('truncated header')
    h=HEADER.unpack_from(buf)
    if h[0]!=MAGIC or h[1]!=1 or h[7]!=0: raise ValueError('bad header')
    if len(buf)!=32+h[10]: raise ValueError('packet length mismatch')
    payload=buf[32:]
    if zlib.crc32(buf[:28]+payload)&0xffffffff != h[11]: raise ValueError('CRC mismatch')
    return h,payload

def delta_capacity(cap_bytes,quant_bits=2):
    per=70 if quant_bits==2 else 262
    return max(0,(int(cap_bytes)-32)//per)

def _quantize_chunk(x,bits):
    x=np.asarray(x,dtype=np.float32); a=float(np.max(np.abs(x))) if x.size else 0.0
    scale=max(a,1e-7); scale=min(scale,65504.0)
    if bits==2:
        q=np.clip(np.rint((x/scale+1)*1.5),0,3).astype(np.uint8)
        packed=np.zeros(64,dtype=np.uint8)
        for i,v in enumerate(q): packed[i//4]|=(int(v)&3)<<((i%4)*2)
        return struct.pack('<I e',0,scale)+packed.tobytes(),scale
    q=np.clip(np.rint(x/scale*127),-127,127).astype(np.int8)
    return struct.pack('<I e',0,scale)+q.tobytes(),scale

def _encode_chunks(chunks, n_elements, cap_bytes, bits, round_id, peer_id, method=1, flags=0):
    per=70 if bits==2 else 262
    # Exact zero chunks are omitted (the four-level 2-bit codebook has no zero code).
    nonzero={k:v for k,v in chunks.items() if np.any(np.asarray(v,dtype=np.float32)!=0)}
    max_chunks=min(delta_capacity(cap_bytes,bits),len(nonzero))
    selected=sorted(nonzero,key=lambda k:(-float(np.linalg.norm(nonzero[k])),k))[:max_chunks]
    payload=bytearray()
    for cid in selected:
        x=np.asarray(chunks[cid],dtype=np.float32).reshape(-1)
        if x.size<CHUNK:x=np.pad(x,(0,CHUNK-x.size))
        q=bytearray(_quantize_chunk(x[:CHUNK],bits)[0]); struct.pack_into('<I',q,0,int(cid)); payload.extend(q)
    buf=_packet(method,bits,flags,round_id,peer_id,n_elements,len(selected),bytes(payload))
    assert len(buf)<=cap_bytes
    return buf,{'n_chunks':len(selected),'bytes':len(buf),'selected_chunks':selected}

def encode_sparse_delta_chunked(delta_flat,dir_cap_bytes,quant_bits,round_id,peer_id,error_feedback=None,method_id=1):
    arr=np.asarray(delta_flat,dtype=np.float32).reshape(-1).copy()
    if error_feedback is not None: arr+=np.asarray(error_feedback,dtype=np.float32).reshape(-1)
    chunks={i:arr[i*CHUNK:(i+1)*CHUNK] for i in range((len(arr)+CHUNK-1)//CHUNK)}
    buf,meta=_encode_chunks(chunks,len(arr),dir_cap_bytes,quant_bits,round_id,peer_id,method=method_id)
    decoded,_=decode_sparse_delta_chunked(buf,len(arr))
    recon=np.zeros_like(arr)
    for i,x in decoded.items():recon[i*CHUNK:min((i+1)*CHUNK,len(arr))]=x[:max(0,min(CHUNK,len(arr)-i*CHUNK))]
    updated=arr-recon
    return buf,updated,meta

def decode_sparse_delta_chunked(bytes_buf,total_elements):
    h,payload=_unpack(bytes_buf); bits=h[3]
    if bits not in (2,8): raise ValueError('unsupported quantization')
    per=70 if bits==2 else 262
    if len(payload)%per: raise ValueError('malformed delta payload')
    out={}
    for off in range(0,len(payload),per):
        cid,scale=struct.unpack_from('<I e',payload,off)
        if not math.isfinite(scale) or scale<=0: raise ValueError('invalid scale')
        if cid in out: raise ValueError('duplicate chunk')
        if bits==2:
            data=payload[off+6:off+70]; q=np.array([(data[i//4]>>((i%4)*2))&3 for i in range(256)],dtype=np.float32)
            x=(q/1.5-1.0)*scale
        else:x=np.frombuffer(payload[off+6:off+262],dtype=np.int8).astype(np.float32)*(scale/127)
        out[cid]=x
    return out,{'round_id':h[5],'peer_id':h[6],'n_elements':h[8],'n_chunks':h[9],'quant_bits':bits}

def aggregate_sparse_deltas(peer_buffers,total_elements,dir_cap_bytes,quant_bits,round_id,method_id=1):
    P=len(peer_buffers); chunks={}
    for b in peer_buffers:
        decoded,_=decode_sparse_delta_chunked(b,total_elements)
        for cid,x in decoded.items():chunks[cid]=chunks.get(cid,np.zeros(CHUNK,dtype=np.float32))+x/P
    buf,meta=_encode_chunks(chunks,total_elements,dir_cap_bytes,quant_bits,round_id,65535,method=method_id,flags=1)
    meta['union_chunks']=len(chunks)
    return buf,meta

def _summary_pack(values,top_m,window_W,anchor_seed,round_id,peer_id,cap_bytes,vocab_size,method=2,down=False):
    ids=np.asarray(values[0],dtype=np.int64); lp=np.asarray(values[1],dtype=np.float32)
    if ids.ndim!=2 or lp.shape!=ids.shape or ids.shape[1]!=top_m: raise ValueError('summary shape must be slots x top_m')
    idbytes=2 if vocab_size<=65535 else 4; flags=(2 if idbytes==4 else 0)|(1 if down else 0)
    overhead=48; entry=idbytes+1; slot_bytes=entry*top_m
    nslots=min(ids.shape[0],max(0,(cap_bytes-overhead)//slot_bytes))
    ids=ids[:nslots]; lp=lp[:nslots]
    if nslots and (np.any(ids<0) or np.any(ids>=vocab_size)): raise ValueError('token ID outside vocab')
    flat=lp[np.isfinite(lp)]; qmin=float(np.clip(flat.min() if flat.size else -16,-16,0)); qmax=float(np.clip(flat.max() if flat.size else 0,qmin,0))
    sub=SUB.pack(int(anchor_seed)&0xffffffff,nslots,top_m,window_W,qmin,qmax,0)
    payload=bytearray(sub)
    for ix,row in zip(ids,lp):
        if len(set(map(int,ix)))!=top_m: raise ValueError('duplicate token id within slot')
        for token,score in zip(ix,row):
            payload.extend(struct.pack('<H' if idbytes==2 else '<I',int(token)))
            v=0 if qmax<=qmin else int(np.clip(np.rint((float(score)-qmin)/(qmax-qmin)*255),0,255))
            payload.append(v)
    buf=_packet(method,8,flags,round_id,peer_id,nslots,top_m|(window_W<<16),bytes(payload))
    assert len(buf)<=cap_bytes
    return buf,{'n_slots':nslots,'bytes':len(buf),'q_min':qmin,'q_max':qmax}

def encode_summary_packet(slot_probs_or_logprobs,top_m,window_W,anchor_seed,round_id,peer_id,dir_cap_bytes,vocab_size,method_id=2):
    # Input accepts (token_ids, log_probabilities), one row per deterministic slot.
    return _summary_pack(slot_probs_or_logprobs,top_m,window_W,anchor_seed,round_id,peer_id,dir_cap_bytes,vocab_size,method=method_id)

def decode_summary_packet(bytes_buf,vocab_size):
    h,payload=_unpack(bytes_buf)
    if len(payload)<16:raise ValueError('missing summary subheader')
    seed,nslots,m,w,qmin,qmax,res=SUB.unpack_from(payload)
    if res or not (math.isfinite(qmin) and math.isfinite(qmax)) or qmin>qmax:raise ValueError('bad summary subheader')
    idbytes=4 if h[4]&2 else 2; entry=idbytes+1
    if h[10]!=16+nslots*m*entry:raise ValueError('summary payload length mismatch')
    ids=np.empty((nslots,m),dtype=np.int64); logs=np.empty((nslots,m),dtype=np.float32); off=16
    for s in range(nslots):
        for j in range(m):
            ids[s,j]=struct.unpack_from('<I' if idbytes==4 else '<H',payload,off)[0]; off+=idbytes
            if ids[s,j]>=vocab_size:raise ValueError('token id outside vocab')
            q=payload[off];off+=1; logs[s,j]=qmin+(q/255)*(qmax-qmin)
        if len(set(ids[s].tolist()))!=m:raise ValueError('duplicate token id')
    return ids,logs,{'anchor_seed':seed,'n_slots':nslots,'top_m':m,'window_W':w,'round_id':h[5],'peer_id':h[6]}

def aggregate_summary_packets(peer_buffers,dir_cap_bytes,top_m,window_W,anchor_seed,round_id,vocab_size,method_id=2):
    decoded=[decode_summary_packet(b,vocab_size) for b in peer_buffers]
    n=min([d[0].shape[0] for d in decoded] or [0]); P=len(decoded)
    out_ids=np.zeros((n,top_m),dtype=np.int64); out_lp=np.full((n,top_m),-16,dtype=np.float32); retained=[]
    for s in range(n):
        mass={}
        for ids,lps,_ in decoded:
            probs=np.exp(lps[s].astype(np.float64))
            for tok,p in zip(ids[s],probs):mass[int(tok)]=mass.get(int(tok),0.0)+float(p)/P
        best=sorted(mass,key=lambda t:(-mass[t],t))[:top_m]; before=sum(mass.values())
        for token in range(vocab_size):
            if len(best)>=top_m:break
            if token not in mass:best.append(token)
        vals=np.array([mass.get(t,0.0) for t in best],dtype=np.float64); retained.append(float(vals.sum()/before) if before else 0.0)
        total=vals.sum()
        if total>0: vals/=total
        out_ids[s]=best; out_lp[s]=np.log(np.maximum(vals,np.exp(-16)))
    buf,meta=_summary_pack((out_ids,out_lp),top_m,window_W,anchor_seed,round_id,65535,dir_cap_bytes,vocab_size,method=method_id,down=True)
    meta.update(consensus_mass_retained=float(np.mean(retained)) if retained else 0.0)
    return buf,meta

def hybrid_caps(budget_bytes,alpha=0.5):
    bd=math.floor(budget_bytes*alpha); bs=budget_bytes-bd
    return {'delta_up':bd//2,'delta_down':bd-bd//2,'summary_up':bs//2,'summary_down':bs-bs//2}

def encode_hybrid_packet(delta_flat,summary_values,delta_up_cap,summary_up_cap,quant_bits,top_m,window_W,anchor_seed,round_id,peer_id,vocab_size,error_feedback=None):
    """Encode two individually checksummed method-3/method-4 sub-packets."""
    dbuf,resid,dmeta=encode_sparse_delta_chunked(delta_flat,delta_up_cap,quant_bits,round_id,peer_id,error_feedback,method_id=3)
    sbuf,smeta=encode_summary_packet(summary_values,top_m,window_W,anchor_seed,round_id,peer_id,summary_up_cap,vocab_size,method_id=4)
    combined=dbuf+sbuf
    assert len(dbuf)<=delta_up_cap and len(sbuf)<=summary_up_cap
    return combined,resid,{'delta_bytes':len(dbuf),'summary_bytes':len(sbuf),'delta_meta':dmeta,'summary_meta':smeta}

def decode_hybrid_packet(bytes_buf,total_elements,vocab_size):
    """Decode and independently CRC-check method-3 delta and method-4 summary packets."""
    raw=bytes(bytes_buf)
    if len(raw)<64: raise ValueError('truncated hybrid packet sequence')
    h1=HEADER.unpack_from(raw); n1=32+h1[10]
    if h1[2]!=3: raise ValueError('hybrid first component must be method_id=3')
    first=raw[:n1]; h2=HEADER.unpack_from(raw,n1) if len(raw)>=n1+32 else None
    if h2 is None or h2[2]!=4: raise ValueError('hybrid second component must be method_id=4')
    n2=32+h2[10]
    if len(raw)!=n1+n2: raise ValueError('hybrid component length mismatch')
    delta,_=decode_sparse_delta_chunked(first,total_elements)
    summary=decode_summary_packet(raw[n1:],vocab_size)
    return delta,summary,{'delta_bytes':n1,'summary_bytes':n2}
