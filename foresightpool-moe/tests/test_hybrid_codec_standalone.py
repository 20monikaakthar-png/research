"""Torch-free end-to-end codec boundary regression; runnable in the constrained sandbox."""
import sys,zlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import codec

def test_zero_chunk_omission_and_scale_clamps():
    zeros=np.zeros(256,dtype=np.float32);buf,resid,_=codec.encode_sparse_delta_chunked(zeros,1024,2,0,0)
    dec,_=codec.decode_sparse_delta_chunked(buf,256);assert len(buf)==32 and dec=={} and np.array_equal(resid,zeros)
    huge=np.full(256,1e9,dtype=np.float32);buf,_,_=codec.encode_sparse_delta_chunked(huge,1024,2,1,0)
    _,scale=__import__('struct').unpack_from('<I e',buf,32);assert scale==65504.0 and np.isfinite(codec.decode_sparse_delta_chunked(buf,256)[0][0]).all()

def test_hybrid_four_peer_union_exact_bytes(capsys):
    observed=[]
    for budget,expected in ((65536,65420),(262144,262004),(1048576,1048480)):
        c=codec.hybrid_caps(budget,.5);m=8;vocab=8192;k=codec.delta_capacity(c['delta_up']);ne=max(1,4*k)*256
        slots=max(1,(c['summary_up']-48)//(3*m));up_delta=[];up_summary=[];total_upload=0
        for peer in range(4):
            delta=np.zeros(ne,dtype=np.float32);lo=peer*k;hi=min((peer+1)*k,4*k);delta[lo*256:hi*256]=peer+1
            ids=np.tile(np.arange(peer*m,(peer+1)*m,dtype=np.int64),(slots,1));logs=np.full((slots,m),-1.0,dtype=np.float32)
            buf,_,meta=codec.encode_hybrid_packet(delta,(ids,logs),c['delta_up'],c['summary_up'],2,m,1,123,2,peer,vocab)
            d,s,parts=codec.decode_hybrid_packet(buf,ne,vocab);assert parts['delta_bytes']+parts['summary_bytes']==len(buf)
            nd=parts['delta_bytes'];du=buf[:nd];su=buf[nd:];assert codec.HEADER.unpack_from(du)[2]==3 and codec.HEADER.unpack_from(su)[2]==4
            up_delta.append(du);up_summary.append(su);total_upload=len(buf)
            assert len(du)<=c['delta_up'] and len(su)<=c['summary_up']
            assert zlib.crc32(du[:28]+du[32:])&0xffffffff==codec.HEADER.unpack_from(du)[11]
            assert zlib.crc32(su[:28]+su[32:])&0xffffffff==codec.HEADER.unpack_from(su)[11]
        down_delta,_=codec.aggregate_sparse_deltas(up_delta,ne,c['delta_down'],2,3,method_id=3)
        down_summary,sm=codec.aggregate_summary_packets(up_summary,c['summary_down'],m,1,124,3,vocab,method_id=4)
        codec.decode_sparse_delta_chunked(down_delta,ne);ids,lp,_=codec.decode_summary_packet(down_summary,vocab)
        assert len(down_delta)<=c['delta_down'] and len(down_summary)<=c['summary_down'] and np.isfinite(lp).all()
        total_download=len(down_delta)+len(down_summary);assert total_upload<=c['delta_up']+c['summary_up'];assert total_download<=c['delta_down']+c['summary_down'];assert total_upload+total_download<=budget
        assert total_upload+total_download==expected
        observed.append((budget,total_upload,total_download,total_upload+total_download,sm['consensus_mass_retained']))
        print(f'B={budget} upload={total_upload} download={total_download} total={total_upload+total_download}')
    assert len(observed)==3
