import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
from results_data import *
plt.rcParams.update({'font.size':8,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
# ---- Fig 1: six metrics, three methods
names=['BM25','Dense','RRF(k=60)']; labs=['BM25','Dense','RRF (k=60)']
fig,ax=plt.subplots(figsize=(3.4,2.5)); w=.26; x=np.arange(6)
for i,n in enumerate(names):
    v=T[n][:6]; ax.bar(x+(i-1)*w,v,w,label=labs[i])
    for j in range(6): ax.text(x[j]+(i-1)*w,v[j]+.012,f'{v[j]:.2f}',ha='center',fontsize=4.6)
ax.set_xticks(x); ax.set_xticklabels(['P@5','R@10','F1@10','MRR@10','nDCG\n@10','MAP\n@100'],fontsize=6.5)
ax.set_ylim(0,1.22); ax.set_ylabel('score'); ax.legend(fontsize=6.5,loc='upper center',ncol=3,frameon=False); ax.grid(axis='y',alpha=.3)
plt.tight_layout(); plt.savefig('fig_metrics.pdf'); plt.close()
# ---- Fig 2: fusion sweeps
fig,axs=plt.subplots(1,3,figsize=(7.2,2.3),sharey=True)
bm,de=T['BM25'][4],T['Dense'][4]
def base(a): a.axhline(bm,ls='--',c='gray',lw=.8); a.axhline(de,ls=':',c='k',lw=.8); a.grid(alpha=.3)
a=axs[0]; base(a); ks=[1,10,30,60,100]; a.plot(ks,[T[f'RRF(k={k})'][4] for k in ks],'o-')
a.set_xscale('log'); a.set_xticks([1,10,30,100]); a.set_xticklabels(['1','10','30','100']); a.minorticks_off(); a.set_xlabel('RRF k'); a.set_ylabel('nDCG@10'); a.set_title('(a) RRF, k sweep',fontsize=8)
a=axs[1]; base(a); ws=[.25,.5,1,2,4]; a.plot(ws,[T[f'wRRF(w={w if w!=1 else 1})'][4] for w in ['0.25','0.5','1','2','4']],'o-')
a.set_xscale('log'); a.set_xticks(ws); a.set_xticklabels(['0.25','0.5','1','2','4']); a.minorticks_off(); a.set_xlabel('dense weight w (k=60)'); a.set_title('(b) weighted RRF',fontsize=8)
a=axs[2]; base(a); al=[i/10 for i in range(11)]; a.plot(al,[T[f'Score(a={x:.1f})'][4] for x in al],'o-')
a.set_xlabel('alpha (dense share)'); a.set_title('(c) score fusion',fontsize=8)
a.text(.55,.775,'BM25',fontsize=6.5,color='gray'); a.text(0.02,.925,'Dense',fontsize=6.5)
plt.tight_layout(); plt.savefig('fig_fusion.pdf'); plt.close()
# ---- Fig 3: nDCG by first word of the query
order=sorted(GROUPS,key=lambda g:-GROUPS[g][0])
fig,ax=plt.subplots(figsize=(3.4,2.3)); x=np.arange(len(order)); w=.26
for i,(n,idx) in enumerate([('BM25',1),('Dense',2),('RRF (k=60)',3)]): ax.bar(x+(i-1)*w,[GROUPS[g][idx] for g in order],w,label=n)
ax.set_xticks(x); ax.set_xticklabels([f'{g}\n(n={GROUPS[g][0]})' for g in order],fontsize=6); ax.set_ylim(.5,1.08); ax.set_ylabel('nDCG@10')
ax.legend(fontsize=6.5,loc='upper center',ncol=3,frameon=False); ax.grid(axis='y',alpha=.3)
plt.tight_layout(); plt.savefig('fig_groups.pdf'); plt.close()
print('ok')
