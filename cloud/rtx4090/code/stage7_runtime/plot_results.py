"""Run with existing Windows Python/matplotlib after statistics complete."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent

def main():
    s=json.loads((ROOT/'results/summary.json').read_text(encoding='utf-8'))
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),constrained_layout=True)
    methods=['B0','B1','B2','Dstar','B1+Dstar','B2+Dstar','Dual-Ensemble']
    colors=['#64748b','#94a3b8','#cbd5e1','#0d9488','#2563eb','#7c3aed','#ea580c']
    for ax,group in zip(axes,['locked','historical','external']):
        rows=[next(r for r in s['macro'] if r['group']==group and r['method']==m) for m in methods]
        vals=np.array([r['mrr'] for r in rows]);low=np.array([r['mrr_ci_low'] for r in rows]);hi=np.array([r['mrr_ci_high'] for r in rows])
        ax.bar(range(len(rows)),vals,color=colors,width=.7)
        ax.errorbar(range(len(rows)),vals,yerr=[vals-low,hi-vals],fmt='none',ecolor='#1e293b',capsize=3)
        ax.set_xticks(range(len(rows)),['B0','B1','B2','D*','B1+D*','B2+D*','RRF'],rotation=45,ha='right')
        ax.set_title(group);ax.set_ylabel('Equal-graph macro MRR');ax.set_ylim(0,max(hi)*1.16)
        for i,v in enumerate(vals):ax.text(i,hi[i]+max(hi)*.025,f'{v:.4f}',ha='center',fontsize=8)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Frozen source-selected calibration and dual-stage fusion (95% fact bootstrap)')
    fig.savefig(ROOT/'results/main_comparison.png',dpi=180);plt.close(fig)
    methods=['D2-legacy','D-Sender-matched','D-Sender-matched-MA','D2-L5-matched','D2-L5-matched-MA','D-Query']
    labels=['D2 legacy','Sender matched','Sender matched MA','D2 L5 matched','D2 L5 matched MA','Query gate']
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),constrained_layout=True)
    for ax,endpoint in zip(axes,['source_endpoint_high','answer_endpoint_high']):
        rows=[next(r for r in s['endpoint'] if r['key']=='macro' and r['group']=='historical' and r['entity_group']==endpoint and r['method']==m) for m in methods]
        vals=np.array([r['delta_mrr'] for r in rows]);low=np.array([r['ci_low'] for r in rows]);hi=np.array([r['ci_high'] for r in rows])
        y=np.arange(len(rows));ax.errorbar(vals,y,xerr=[vals-low,hi-vals],fmt='o',color='#2563eb',capsize=4)
        ax.axvline(0,color='#475569',lw=1);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel('Delta MRR versus current B0 (95% CI)')
        ax.set_title('High source' if endpoint=='source_endpoint_high' else 'High answer');ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Historical six graphs: endpoint roles, matched parameters')
    fig.savefig(ROOT/'results/endpoint_mechanism.png',dpi=180);plt.close(fig)

if __name__=='__main__':main()
