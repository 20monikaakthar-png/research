import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .analyze import collect

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--sweep-dir',required=True);ap.add_argument('--out-dir',required=True);a=ap.parse_args();out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);rows=collect(a.sweep_dir)
 if not rows: print('No verified run metrics to plot.');return
 fig,ax=plt.subplots(figsize=(7,4.5));groups={}
 for r in rows:
  x=r.get('max_peer_total_bytes',0);y=r['val_loss'];key=r['method']
  groups.setdefault(key,([],[]));groups[key][0].append(x);groups[key][1].append(y)
 for k,(xs,ys) in groups.items(): ax.plot(xs,ys,'o-',label=k)
 ax.set_xlabel('Measured bytes / peer / round (upload + download)');ax.set_ylabel('Held-out validation loss');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/'fig1_pareto_bytes_vs_valloss.png',dpi=300);fig.savefig(out/'fig1_pareto_bytes_vs_valloss.pdf');plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,4.5))
 for k in sorted({r['method'] for r in rows}):
  rr=sorted([r for r in rows if r['method']==k],key=lambda x:x['round']);ax.plot([r['round'] for r in rr],[r['val_loss'] for r in rr],marker='o',label=k)
 ax.set_xlabel('Round');ax.set_ylabel('Held-out validation loss');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/'fig2_learning_curves.png',dpi=300);plt.close(fig)
 print(f'Wrote plots under {out}; these are smoke diagnostics unless sourced from audited real runs.')
if __name__=='__main__':main()
