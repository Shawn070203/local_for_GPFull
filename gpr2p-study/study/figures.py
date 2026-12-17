"""Generate all paper figures from the recomputed CSV tables."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]/'results'
def load(stem): return pd.read_csv(ROOT/(stem+'.csv'))
blue='#215D9C'; rust='#B44921'; slate='#516274'; dark='#192734'; teal='#00776B'
light='#DCE3EA'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.4,'axes.titlesize':9.2,
 'axes.labelsize':8.4,'xtick.labelsize':7.9,'ytick.labelsize':7.9,'text.color':dark,
 'axes.labelcolor':dark,'axes.edgecolor':'#94a3af','axes.linewidth':.55,
 'xtick.color':dark,'ytick.color':dark,'xtick.major.size':2.3,'ytick.major.size':0,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'legend.frameon':False,'legend.fontsize':8.2,'pdf.fonttype':42,'mathtext.fontset':'dejavusans'})
def done(fig,stem):
    dest=ROOT/'figures'; dest.mkdir(exist_ok=True)
    fig.savefig(dest/(stem+'.pdf'),bbox_inches='tight',pad_inches=.035,metadata={'CreationDate':None})
    plt.close(fig)
def panel(a,title):
    a.set_title(title,loc='left',weight='bold',color=dark,pad=7)
    a.set_axisbelow(True); a.grid(axis='y',lw=.55,color=light)
def line(c,m,s='-'):
    return dict(color=c,ls=s,lw=1.65,marker=m,ms=4.5,mec='white',mew=.65)
def tick(a,l):
    a.set_xticks(range(len(l)),l);a.set_xlim(-.18,len(l)-.82)
def key(fig,h):
    fig.legend(handles=h,loc='lower center',bbox_to_anchor=(.5,.995),ncol=len(h),columnspacing=2.4,handlelength=2.5)

def draw():
    df=load('width')
    fig,axs=plt.subplots(1,2,figsize=(6.38,1.68),gridspec_kw=dict(wspace=.35))
    for i,(a,env,name) in enumerate(zip(axs,['mountain_car','pendulum'],['(a)  Mountain Car','(b)  Pendulum'])):
        panel(a,name)
        for k,c,m,s in [('gp',blue,'o','-'),('merge',rust,'s','--')]:
            d=df[(df.env==env)&(df.method==k)].sort_values('t')
            x=np.arange(len(d));a.fill_between(x,d.lo.values,d.hi.values,color=c,alpha=.13,lw=0)
            a.plot(x,d['mean'],**line(c,m,s))
        if i==0:
            a.set_ylabel('Cumulative reward');a.axvline(3.5,color=slate,ls=':',lw=.8)
            a.set_yticks([95.1,95.3,95.5,95.7])
        else:a.set_yticks([-460,-430,-400,-370])
        tick(a,d.t.tolist());a.set_xlabel('Parallel trees')
    key(fig,[Line2D([],[],label='Frozen GP',**line(blue,'o')),Line2D([],[],label='Similarity Merge',**line(rust,'s','--'))])
    done(fig,'scaling')
    df=load('replay').set_index(['model','metric'])
    fig,(a,b)=plt.subplots(1,2,figsize=(6.52,1.82),gridspec_kw=dict(wspace=.53,width_ratios=[1.03,1]))
    panel(a,'(a)  Systematic shifts'); panel(b,'(b)  Total error')
    for k,c,m,d,name in [('paper_all',rust,'s',.12,'RBF'),('frozen',blue,'o',-.12,'Matérn')]:
        for j,col in enumerate(['B2_rms','S2_rms','H2_rms']):
            v,l,u=df.loc[(k,col)].values
            a.errorbar(v,2-j+d,xerr=[[v-l],[u-v]],fmt=m,c=c,lw=1.25,ms=4,capsize=2,label=name if j==0 else None)
            a.text(u+.2,2-j+d,f'{v:.2f}',va='center',color=c,fontsize=7.5)
    a.set(yticks=[0,1,2],yticklabels=['Subtree','Selection','Smoothing'],xlim=(0,7.9),ylim=(-.46,2.6),xticks=[0,2,4,6],xlabel='RMS shift (reward units)')
    a.grid(False);a.grid(axis='x',lw=.5,color=light)
    for j,k in enumerate(['paper','paper_all','frozen']):
        x=df.loc[(k,'off_diagonal_bias2'),'mean'];v=df.loc[(k,'variance'),'mean']
        b.barh(2-j,x,height=.48,color=slate);b.barh(2-j,v,left=x,height=.48,color='#8DCDC4')
        b.text(x+v+.65,2-j,f'{x+v:.1f}',va='center',fontsize=7.7)
    b.set(ylim=(-.46,2.6),yticks=[0,1,2],yticklabels=['Matérn','RBF','RBF, N ≥ 5'],xlim=(0,43),xlabel='Mean squared error',xticks=[0,10,20,30,40])
    b.grid(False);b.grid(axis='x',lw=.5,color=light)
    for ax,handles in [(a,[Line2D([],[],color=c,marker=m,ls='',label=t) for c,m,t in [(rust,'s','RBF'),(blue,'o','Matérn')]]),(b,[Patch(color=slate,label='Bias²'),Patch(color='#8DCDC4',label='Variance')])]:
        ax.legend(handles=handles,loc='lower left',ncol=2,bbox_to_anchor=(-.04,1.17),borderaxespad=0,handletextpad=.35,columnspacing=1.1)
    done(fig,'replay')
    df=load('decision')
    fig,(a,b)=plt.subplots(1,2,figsize=(6.45,1.74),gridspec_kw=dict(wspace=.43))
    panel(a,'(a)  Reduction in centered RMSE');panel(b,'(b)  Change in simple regret')
    b.axhline(0,lw=.85,color=dark)
    for k,c,m,s in [('rbf',rust,'s','--'),('matern',blue,'o','-')]:
        d=df[df.model==k].sort_values('trees');q=d[d.method=='direct'];r=d[d.method=='initial']
        x=np.arange(len(q))
        a.plot(x,100*(1-q.centered_rmse.values/r.centered_rmse.values),**line(c,m,s))
        b.fill_between(x,q.low.values,q.high.values,color=c,alpha=.15,lw=0)
        b.plot(x,q.change,**line(c,m,s))
    a.set(ylim=(0,102),yticks=[0,25,50,75,100],ylabel='Reduction (%)')
    b.set(ylabel='After − before',yticks=[-.04,-.02,0,.02])
    for ax in (a,b):tick(ax,q.trees.tolist());ax.set_xlabel('Parallel trees')
    key(fig,[Line2D([],[],label='Original RBF',**line(rust,'s','--')),Line2D([],[],label='Frozen Matérn',**line(blue,'o'))])
    done(fig,'decision')
    df=load('example')
    fig,(a,b)=plt.subplots(1,2,figsize=(6.56,1.7),gridspec_kw=dict(wspace=.43))
    panel(a,'(a)  Predicted value above mean')
    panel(b,'(b)  Value under the reference')
    x=df.action.to_numpy()
    b.plot(x,df.reference,c=teal,lw=1.8)
    for k,c,style,marker in [('deployed',blue,'-','o'),('refit',rust,'--','s')]:
        v=df[k].to_numpy(); v=v-v.mean()
        i=v.argmax()
        a.plot(x,v,c=c,ls=style,lw=1.65)
        for ax,y in [(a,v[i]),(b,df.reference.iloc[i])]:
            ax.vlines(x[i], -10.6 if ax is a else 99.10, y,color=c,lw=.75,linestyle=':',alpha=.85)
            ax.plot(x[i],y,color=c,marker=marker,ms=5.9,mec='white',mew=.75,ls='')
    a.set(ylim=(-10.6,4.3),yticks=[-10,-5,0],ylabel='Centered GP value')
    b.set(ylim=(99.10,99.422),yticks=[99.1,99.2,99.3,99.4],ylabel='Reference value')
    for ax in (a,b):
        ax.set(xlim=(-1.05,1.06),xticks=[-1,-.5,0,.5,1],xlabel='First action')
    key(fig,[Line2D([],[],label='Deployed GP',**line(blue,'o')),Line2D([],[],label='Reference fit',**line(rust,'s','--')),Line2D([],[],label='DP reference',lw=1.65,color=teal)])
    done(fig,'example')
