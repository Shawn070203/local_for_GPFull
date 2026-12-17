"""Prefix-only features for the next block of forced MC visits. One row per root edge."""
import numpy as np

A = np.linspace(-1, 1, 129)

BASE='x velocity h a n q cost abs_v'.split()
CONTEXT='global_q global_sd global_min global_max local_q local_sd residual'.split()
HISTORY='trend first last_min last_max sd recent winrate'.split()
EDGES='gap worst_gap best_action mean_action dispersion action_covariance best_ucb_q best_ucb_action'.split()
COUNTS='entropy share_best share_max depth max_depth'.split()
FEATURES=BASE+CONTEXT+HISTORY+EDGES+COUNTS


def branch(g,b,d):
    """Summarize rows of returns g, second actions b and depths d.

    The first visit starts a rollout. Later entries use 2 as the sentinel
    for a terminal successor. Child contrasts cancel the common root reward.
    """
    m,n=g.shape
    q=g.mean(1)
    trend=q-g[:,:max(1,n//2)].mean(1)
    out=np.zeros((m,len(HISTORY+EDGES+COUNTS)))
    out[:,:len(HISTORY)]=np.column_stack((trend,g[:,0],g.min(1),g.max(1),
        g.std(1),g[:,n//2:].mean(1)-q,(g>0).mean(1)))
    mask=b[:,1:]!=2
    if n==1 or not mask.any():
        return out
    ok=mask.all(1)
    assert np.all(mask[~ok]==False)
    # Deterministic successor. The exact second action identifies the child.
    a=b[ok,1:]
    value=g[ok,1:]
    idx=a.argsort(axis=1)
    a=np.take_along_axis(a,idx,axis=1)
    value=np.take_along_axis(value,idx,axis=1)
    group=np.cumsum(np.diff(a,axis=1,prepend=-2)!=0,axis=1)-1
    row=np.arange(len(a))
    shape=(len(a),group.max()+1)
    count=np.zeros(shape)
    sums=np.zeros(shape)
    act=np.zeros(shape)
    ix=(row[:,None],group)
    np.add.at(count,ix,1)
    np.add.at(sums,ix,value)
    act[ix]=a
    means=np.divide(sums,count,out=np.full(shape,-np.inf),where=count>0)
    best=means.argmax(1)
    ucb=(means+2*np.sqrt(np.log(n-1)/np.maximum(count,1))).argmax(1)
    avg=value.mean(1)
    p=count/(n-1)
    features=(means[row,best]-avg,avg-np.where(count>0,means,np.inf).min(1),
        act[row,best],a.mean(1),a.std(1),(a*(value-avg[:,None])).mean(1),
        means[row,ucb]-avg,act[row,ucb],
        -(p*np.log(np.maximum(p,1e-30))).sum(1),p[row,best],p.max(1),
        d[ok].mean(1),d[ok].max(1))
    out[ok,len(HISTORY):]=np.column_stack(features)
    return out


def context(a,q,n):
    # Root-only local statistics use a Gaussian window of width 0.15 on [-1,1].
    # Bin locations only, to keep work linear in the number of rows.
    w=n/n.sum(1,keepdims=True)
    avg=(q*w).sum(1,keepdims=True)
    var=((q-avg)**2*w).sum(1,keepdims=True)
    ind=np.rint((a+1)*64).astype(int)
    ids=ind+129*np.arange(len(a))[:,None]
    kernel=np.exp(-.5*((A[:,None]-A)/.15)**2)
    def smooth(y):
        m=np.bincount(ids.ravel(),weights=y.ravel(),minlength=len(a)*129)
        return np.take_along_axis(m.reshape(len(a),129)@kernel,ind,axis=1)
    z=smooth(w)
    mu=smooth(w*q)/z
    sd=np.sqrt(np.maximum(0,smooth(w*q*q)/z-mu**2))
    return (avg,np.sqrt(var),q.min(1,keepdims=True),q.max(1,keepdims=True),mu,sd,q-mu)


def pack(state,h,a,q,n,sub):
    cols=(state[:,0,None],state[:,1,None],h[:,None],a,n,q,.1*a*a,
          abs(state[:,1,None]),*context(a,q,n))
    mat=np.empty((a.size,len(FEATURES)))
    for j,col in enumerate(cols):
        mat[:,j]=np.broadcast_to(col,a.shape).ravel()
    mat[:,len(cols):]=sub
    assert np.isfinite(mat).all()
    return mat


