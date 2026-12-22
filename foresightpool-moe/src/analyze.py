"""Aggregate only records actually present; never substitutes mock result values."""
import argparse,csv,json
from pathlib import Path

def collect(root):
 rows=[]
 for p in Path(root).rglob('metrics.jsonl'):
  for line in p.read_text().splitlines():
   if line.strip():
    r=json.loads(line)
    if r.get('round',-1)>=0: rows.append(r)
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--sweep-dir',required=True);a=ap.parse_args();rows=collect(a.sweep_dir)
 out=Path(a.sweep_dir);out.mkdir(parents=True,exist_ok=True)
 cols=['method','budget_bytes','round','upload_bytes_per_peer','download_bytes_per_peer','max_peer_total_bytes','val_loss','val_perplexity','evaluated_model_id','param_avg_val_loss','peer_val_loss_std','round_wall_sec']
 with (out/'summary.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)
 print('method,budget_bytes,round,total_bytes_per_peer,val_loss,evaluated_model_id,param_avg_val_loss')
 for r in rows: print(','.join(str(x) for x in (r.get('method'),r.get('budget_bytes'),r.get('round'),r.get('max_peer_total_bytes'),r.get('val_loss'),r.get('evaluated_model_id'),r.get('param_avg_val_loss'))))
if __name__=='__main__':main()
