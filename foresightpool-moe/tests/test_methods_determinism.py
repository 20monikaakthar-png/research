import json,math,sys
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.model import ForesightGPT,ModelConfig
from src.methods import summary_kd_loss,effective_anchor_seq_count
from src.utils import set_seed,sha256_state_dict

def test_init_hash_reproducible():
 set_seed(42);a=ForesightGPT(ModelConfig());ha=sha256_state_dict(a.state_dict());set_seed(42);b=ForesightGPT(ModelConfig());assert ha==sha256_state_dict(b.state_dict())
def test_effective_anchor_sequences_fill_one_mib_summary():
 assert effective_anchor_seq_count(1024,256,64,21843,1)==86
 assert effective_anchor_seq_count(1024,256,64,5459,1)==64
 assert effective_anchor_seq_count(1024,256,64,10920,1)==64

def test_step_zero_loss_near_uniform_vocab_baseline():
 vocab=512;set_seed(123);model=ForesightGPT(ModelConfig(vocab_size=vocab,d_model=64,n_layers=2,n_heads=2,d_ff=256,max_seq_len=64,tie_weights=True));model.eval()
 x=torch.randint(0,vocab,(8,64));
 with torch.no_grad():logits=model(x[:,:-1]).float();loss=torch.nn.functional.cross_entropy(logits.reshape(-1,vocab),x[:,1:].reshape(-1))
 expected=math.log(vocab);assert expected-.5<=float(loss)<=expected+1.5,(float(loss),expected)
def test_flatten_restore_shapes():
 m=ForesightGPT(ModelConfig());before=sha256_state_dict(m.state_dict());vals=[p.detach().clone() for p in m.parameters()]
 with torch.no_grad():
  for p in m.parameters():p.add_(1)
 assert sha256_state_dict(m.state_dict())!=before
 with torch.no_grad():
  for p,v in zip(m.parameters(),vals):p.copy_(v)
 assert sha256_state_dict(m.state_dict())==before

def test_sparse_summary_kd_moves_peer_logits_toward_consensus():
 torch.manual_seed(7);z=torch.nn.Parameter(torch.zeros(1,1,8));ids=np.array([[1,2]]);lp=np.log(np.array([[.9,.1]],dtype=np.float32));pos=torch.tensor([[0,0]])
 opt=torch.optim.SGD([z],lr=.4);initial=float(summary_kd_loss(z,pos,ids,lp,1.0).detach())
 for _ in range(30):opt.zero_grad();loss=summary_kd_loss(z,pos,ids,lp,1.0);loss.backward();opt.step()
 final=float(summary_kd_loss(z,pos,ids,lp,1.0).detach())
 assert final<initial and z[0,0,1]>z[0,0,0]

def test_resume_equivalence(tmp_path):
 from src.runner import run_one
 cfg={'experiment_name':'resume_test','device':'cpu','dtype':'float32','seed':42,'data':{'dataset':'synthetic_noniid','vocab_size':64,'seq_len':8,'peer_train_seqs':8,'anchor_pool_seqs':8,'val_seqs':8},'model':{'vocab_size':64,'d_model':16,'n_layers':1,'n_heads':2,'d_ff':32,'max_seq_len':8,'tie_weights':True,'dropout':0.0},'train':{'batch_size':2,'local_steps_per_round':1,'n_rounds':4,'lr':1e-3,'weight_decay':0.0,'outer_lr':1.0,'beta_ef':1.0,'quant_bits':2,'top_m':4,'window_W':1,'anchor_seqs':4,'lambda_kd':.5,'kd_temperature':2.0,'kd_every_steps':1},'alpha_hybrid':.5,'save_all_audit_bins':True}
 straight=tmp_path/'straight';run_one(cfg,'sparse_delta',4096,straight,42)
 split=tmp_path/'split';first=dict(cfg);first['train']=dict(cfg['train']);first['train']['n_rounds']=2;run_one(first,'sparse_delta',4096,split,42);(split/'RUN_COMPLETE.marker').unlink()
 run_one(cfg,'sparse_delta',4096,split,42,resume=True)
 a=torch.load(straight/'ckpt_latest.pt',map_location='cpu',weights_only=False);b=torch.load(split/'ckpt_latest.pt',map_location='cpu',weights_only=False)
 assert a['round_id']==b['round_id']==3
 for x,y in zip(a['peer_states'],b['peer_states']):
  for k in x:assert torch.allclose(x[k],y[k],atol=0,rtol=0)
 assert json.loads((straight/'run_manifest.json').read_text())['init_weight_sha256']==json.loads((split/'run_manifest.json').read_text())['init_weight_sha256']
