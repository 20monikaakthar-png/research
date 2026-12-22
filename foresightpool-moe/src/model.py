from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

@dataclass
class ModelConfig:
    vocab_size:int=512; d_model:int=64; n_layers:int=2; n_heads:int=2; d_ff:int=256; max_seq_len:int=64
    tie_weights:bool=True; dropout:float=0.0; use_moe_microexperts:bool=False; expert_rank:int=16; grad_checkpointing:bool=False

class LowRankMicroExpert(nn.Module):
    def __init__(self,d_model,rank,act='gelu'):
        super().__init__()
        if rank>=d_model: raise ValueError('rank must be less than d_model')
        self.w_down=nn.Linear(d_model,rank,bias=False); self.w_up=nn.Linear(rank,d_model,bias=False)
        self.activation=F.gelu if act=='gelu' else F.silu
    def forward(self,x): return self.w_up(self.activation(self.w_down(x)))

def compute_expert_dropout_scale(k_total,k_alive,mode):
    """Scale survivor sums; mean- and variance-preservation are distinct.

    For uncorrelated equal-variance experts, mean_preserving uses k_total/k_alive
    and inflates variance by that ratio. variance_preserving_uncorrelated uses
    sqrt(k_total/k_alive), preserving variance while shrinking the mean. With
    positive equicorrelation rho, the true variance-preserving factor is
    sqrt(k_total*(1+(k_total-1)*rho)/(k_alive*(1+(k_alive-1)*rho))), between
    1 and sqrt(k_total/k_alive). k_alive=0 returns zero for generalist fallback.
    """
    if k_total<0 or k_alive<0 or k_alive>k_total: raise ValueError('invalid expert counts')
    if k_alive==0:return 0.0
    if mode=='mean_preserving':return k_total/k_alive
    if mode=='variance_preserving_uncorrelated':return math.sqrt(k_total/k_alive)
    raise ValueError('unknown scaling mode')

class Attention(nn.Module):
    def __init__(self,c):
        super().__init__(); self.nh=c.n_heads; self.dk=c.d_model//c.n_heads
        if c.d_model% c.n_heads: raise ValueError('d_model must be divisible by n_heads')
        self.qkv=nn.Linear(c.d_model,3*c.d_model,bias=False); self.proj=nn.Linear(c.d_model,c.d_model,bias=False)
    def forward(self,x):
        b,t,d=x.shape; q,k,v=self.qkv(x).chunk(3,-1)
        def shape(z): return z.view(b,t,self.nh,self.dk).transpose(1,2)
        q,k,v=map(shape,(q,k,v))
        if hasattr(F,'scaled_dot_product_attention'): y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        else:
            mask=torch.triu(torch.ones(t,t,device=x.device,dtype=torch.bool),1); a=(q@k.transpose(-2,-1))/math.sqrt(self.dk); a=a.masked_fill(mask,float('-inf')); y=a.softmax(-1)@v
        return self.proj(y.transpose(1,2).contiguous().view(b,t,d))
class SharedPlusLowRankMoEFFN(nn.Module):
    def __init__(self,c):
        super().__init__(); self.shared=nn.Sequential(nn.Linear(c.d_model,c.d_ff,bias=False),nn.GELU(),nn.Linear(c.d_ff,c.d_model,bias=False))
        self.expert=LowRankMicroExpert(c.d_model,c.expert_rank)
    def forward(self,x):return self.shared(x)+self.expert(x)

class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); self.ln1=nn.LayerNorm(c.d_model); self.attn=Attention(c); self.ln2=nn.LayerNorm(c.d_model)
        self.ff=SharedPlusLowRankMoEFFN(c) if c.use_moe_microexperts else nn.Sequential(nn.Linear(c.d_model,c.d_ff,bias=False),nn.GELU(),nn.Linear(c.d_ff,c.d_model,bias=False))
    def forward(self,x): x=x+self.attn(self.ln1(x)); return x+self.ff(self.ln2(x))
class ForesightGPT(nn.Module):
    def __init__(self,config:ModelConfig):
        super().__init__(); self.config=config
        self.tok_emb=nn.Embedding(config.vocab_size,config.d_model); self.pos_emb=nn.Embedding(config.max_seq_len,config.d_model)
        self.blocks=nn.ModuleList([Block(config) for _ in range(config.n_layers)]); self.ln_f=nn.LayerNorm(config.d_model); self.lm_head=nn.Linear(config.d_model,config.vocab_size,bias=False)
        self.microexpert=None  # Experts, when enabled, are integrated into each block's FFN.
        if config.tie_weights:self.lm_head.weight=self.tok_emb.weight
        self.drop=nn.Dropout(config.dropout)
        # PyTorch's default Embedding initialization has unit-scale variance; tied
        # output logits from it can start tens of nats above the random baseline.
        self._init_parameters()
    def _init_parameters(self):
        initialized=set()
        for module in self.modules():
            weight=getattr(module,'weight',None)
            if isinstance(module,(nn.Embedding,nn.Linear)) and weight is not None and id(weight) not in initialized:
                nn.init.normal_(weight,mean=0.0,std=0.02);initialized.add(id(weight))
                bias=getattr(module,'bias',None)
                if bias is not None:nn.init.zeros_(bias)
        # Scale residual-output projections as in GPT-style decoder initialization.
        residual_std=0.02/math.sqrt(2*max(1,self.config.n_layers))
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight,mean=0.0,std=residual_std)
            last=block.ff.shared[-1] if isinstance(block.ff,SharedPlusLowRankMoEFFN) else block.ff[-1]
            nn.init.normal_(last.weight,mean=0.0,std=residual_std)

    def forward(self,idx):
        b,t=idx.shape
        if t>self.config.max_seq_len: raise ValueError('sequence exceeds max_seq_len')
        x=self.drop(self.tok_emb(idx)+self.pos_emb(torch.arange(t,device=idx.device)))
        for block in self.blocks:
            if self.config.grad_checkpointing and self.training:x=checkpoint(block,x,use_reentrant=False)
            else:x=block(x)
        x=self.ln_f(x)
        return self.lm_head(x)
def count_parameters(model): return sum(p.numel() for p in model.parameters())
