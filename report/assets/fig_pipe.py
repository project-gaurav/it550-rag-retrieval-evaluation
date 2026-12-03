import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.size':7,'figure.facecolor':'white','savefig.facecolor':'white'})
def make(nq, npass, out):
    fig,ax=plt.subplots(figsize=(7.2,1.9)); ax.set_xlim(0,100); ax.set_ylim(0,26); ax.axis('off')
    def box(x,y,w,h,t,fc='#eef3fb'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.2',fc=fc,ec='#33507a',lw=.8)); ax.text(x+w/2,y+h/2,t,ha='center',va='center')
    def arr(x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=7,lw=.8,color='#33507a'))
    box(1,9,13,8,f'{nq} NQ\nqueries')
    box(19,16,20,8,'BM25\n(rank-bm25)\ntop-100 list')
    box(19,2,20,8,f'Dense MiniLM\n({npass:,} vectors)\ntop-100 list')
    box(46,9,22,8,'Fusion\nRRF / weighted RRF /\nscore fusion',fc='#fdf1e3')
    box(74,9,13,8,'Ranked\ntop-10',)
    box(91,9,8.5,8,'Metrics\n+ tests',fc='#e8f5e9')
    arr(14.3,14.5,18.7,19);arr(14.3,11.5,18.7,7);arr(39.3,19,45.7,15);arr(39.3,7,45.7,11);arr(68.3,13,73.7,13);arr(87.3,13,90.7,13)
    ax.text(46,3,'(a RAG system would pass the top passages to a language model; not part of this study)',fontsize=5.8,color='gray',va='center')
    plt.savefig(out,bbox_inches='tight'); plt.close()
