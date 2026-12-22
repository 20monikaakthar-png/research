import math,sys,struct,zlib
from pathlib import Path
import numpy as np, pytest, torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import codec
from src.model import LowRankMicroExpert,compute_expert_dropout_scale

@pytest.mark.parametrize('B,chunks,db',[ (65536,467,32722),(262144,1872,131072),(1048576,7489,524262)])
def test_delta_exact_capacity(B,chunks,db):
 cap=B//2; assert codec.delta_capacity(cap)==chunks
 x=np.ones(chunks*256,dtype=np.float32);buf,_,_=codec.encode_sparse_delta_chunked(x,cap,2,0,0)
 assert len(buf)==db and len(buf)<=cap
@pytest.mark.parametrize('B,slots,expected',[ (65536,1363,32760),(262144,5459,131064),(1048576,21843,524280)])
def test_summary_exact_capacity(B,slots,expected):
 cap=B//2;m=8;ids=np.tile(np.arange(m),(slots,1));logs=np.tile(np.linspace(-3,-1,m),(slots,1))
 buf,_=codec.encode_summary_packet((ids,logs),m,1,7,0,0,cap,8192)
 assert len(buf)==expected
@pytest.mark.parametrize('B,delta_bytes,sum_bytes',[ (65536,16342,16368),(262144,65482,65520),(1048576,262112,262128)])
def test_hybrid_component_capacity(B,delta_bytes,sum_bytes):
 c=codec.hybrid_caps(B,.5);assert c['delta_up']==c['summary_up']==B//4
 assert 32+codec.delta_capacity(c['delta_up'])*70==delta_bytes
 assert 48+((c['summary_up']-48)//24)*24==sum_bytes and sum(c.values())==B

@pytest.mark.parametrize('budget',[65536,262144,1048576])
def test_hybrid_real_packets_and_four_peer_union_retruncation(budget):
 caps=codec.hybrid_caps(budget,.5);qbits=2;m=8;vocab=8192
 k=codec.delta_capacity(caps['delta_up']);nchunks=max(1,4*k);nelem=nchunks*256;uploads=[];sumups=[];decoded_updates=[]
 slots=max(1,(caps['summary_up']-48)//(3*m));slot_ids=[]
 for p in range(4):
  delta=np.zeros(nelem,dtype=np.float32)
  for cid in range(p*k,min((p+1)*k,nchunks)):delta[cid*256:(cid+1)*256]=p+1
  ids=np.tile(np.arange(p*m,(p+1)*m,dtype=np.int64),(slots,1));lp=np.full((slots,m),-1.0,dtype=np.float32)
  combined,_,meta=codec.encode_hybrid_packet(delta,(ids,lp),caps['delta_up'],caps['summary_up'],qbits,m,1,123,2,p,vocab)
  assert len(combined)==meta['delta_bytes']+meta['summary_bytes']
  du,sm,dm=codec.decode_hybrid_packet(combined,nelem,vocab)
  assert dm['delta_bytes']<=caps['delta_up'] and dm['summary_bytes']<=caps['summary_up']
  assert all(x>=0 for x in du)
  uploads.append(combined)
  # Feed each independently CRC-checked uplink component to the matching coordinator reducer.
  split=dm['delta_bytes']; raw_delta=combined[:split];raw_summary=combined[split:]
  assert codec.HEADER.unpack_from(raw_delta)[2]==3 and codec.HEADER.unpack_from(raw_summary)[2]==4
  decoded_updates.append(raw_delta);sumups.append(raw_summary)
 down_delta,_=codec.aggregate_sparse_deltas(decoded_updates,nelem,caps['delta_down'],qbits,2,method_id=3)
 down_summary,meta=codec.aggregate_summary_packets(sumups,caps['summary_down'],m,1,124,2,vocab,method_id=4)
 assert len(down_delta)<=caps['delta_down'] and len(down_summary)<=caps['summary_down']
 codec.decode_sparse_delta_chunked(down_delta,nelem);ids,lp,_=codec.decode_summary_packet(down_summary,vocab);assert len(ids.shape)==2 and np.isfinite(lp).all()
 for p,upbuf in enumerate(uploads):
  ds=codec.HEADER.unpack_from(upbuf)[10]+32;dlen=ds;slen=len(upbuf)-dlen;up=len(upbuf);down=len(down_delta)+len(down_summary)
  assert up<=caps['delta_up']+caps['summary_up'] and down<=caps['delta_down']+caps['summary_down'] and up+down<=budget
  assert zlib.crc32(upbuf[:28]+upbuf[32:dlen])&0xffffffff==codec.HEADER.unpack_from(upbuf)[11]
  assert zlib.crc32(upbuf[dlen:dlen+28]+upbuf[dlen+32:])&0xffffffff==codec.HEADER.unpack_from(upbuf,dlen)[11]
@pytest.mark.parametrize('B,expected',[ (65536,65444),(262144,262144),(1048576,1048524)])
def test_sparse_exact_up_down_totals(B,expected):
 cap=B//2;n=codec.delta_capacity(cap);x=np.ones(n*256,dtype=np.float32);up,_,_=codec.encode_sparse_delta_chunked(x,cap,2,0,0);down,_=codec.aggregate_sparse_deltas([up]*4,len(x),cap,2,0);assert len(up)+len(down)==expected

def test_crc_and_quant_roundtrip():
 x=np.linspace(-2,2,4096,dtype=np.float32);b,_,_=codec.encode_sparse_delta_chunked(x,2048,2,3,1);d,_=codec.decode_sparse_delta_chunked(b,len(x));assert np.isfinite(np.concatenate(list(d.values()))).all()
 bad=bytearray(b);bad[-1]^=1
 with pytest.raises(ValueError):codec.decode_sparse_delta_chunked(bad,len(x))
def test_summary_vocab_switch_and_duplicates():
 for v in (8192,50257,70000):
  ids=np.tile(np.arange(8),(3,1));b,_=codec.encode_summary_packet((ids,np.full((3,8),-1.0)),8,1,2,0,0,512,v);out,_,_=codec.decode_summary_packet(b,v);assert out.shape==(3,8)
 m=LowRankMicroExpert(32,8);x=torch.randn(2,5,32);assert m.w_down(x).shape==(2,5,8) and m(x).shape==x.shape
 with pytest.raises(ValueError):LowRankMicroExpert(8,8)
def test_rescaling_modes():
 k,a=8,2;assert compute_expert_dropout_scale(k,a,'mean_preserving')==4;assert compute_expert_dropout_scale(k,a,'variance_preserving_uncorrelated')==2;assert compute_expert_dropout_scale(k,0,'mean_preserving')==0
 rng=np.random.default_rng(3);arr=rng.normal(size=(12000,k));surv=arr[:,:a];mean=np.mean((surv*4).sum(1));var=np.var((surv*2).sum(1));assert abs(mean)<.2 and abs(var-k)<1.0
