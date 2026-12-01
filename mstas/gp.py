"""Centered exact GP: spatial Matérn times temporal OU, latent variance."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.optimize import minimize


def covariance(a,b,params,nu):
    signal,ls,lt,_=params
    h=cdist(a[:,:2],b[:,:2])/ls
    if nu==.5: spatial=np.exp(-h)
    elif nu==1.5:
        q=np.sqrt(3)*h; spatial=(1+q)*np.exp(-q)
    elif nu==2.5:
        q=np.sqrt(5)*h; spatial=(1+q+q*q/3)*np.exp(-q)
    else: raise ValueError('Supported Matérn nu: 0.5, 1.5, 2.5')
    return signal*spatial*np.exp(-np.abs(a[:,2,None]-b[None,:,2])/lt)


class GP:
    def __init__(self,nu=1.5,params=None,jitter=1e-8):
        self.nu=nu; self.params=np.array(params if params is not None else [1,1,1,.05],float); self.jitter=jitter

    def fit(self,x,y,optimize=True,config=None,rng=None):
        self.x=np.asarray(x,float); y=np.asarray(y,float)
        if not len(y) or not np.isfinite(y).all(): raise ValueError('GP needs finite training data')
        self.mean=float(y.mean()); centered=y-self.mean; self.optimization=[]
        jitter=float(self.jitter)
        def factor(params,nu):
            k=covariance(self.x,self.x,params,nu)
            k.flat[::len(k)+1]+=params[3]+jitter
            return cho_factor(k,lower=True,check_finite=False)
        if optimize:
            cfg=config; rng=rng if rng is not None else np.random.default_rng(0)
            scale=max(float(y.var()),cfg['variance_floor'])
            bounds=np.array([[scale*v for v in cfg['signal_bounds']],cfg['spatial_bounds'],cfg['temporal_bounds'],[scale*v for v in cfg['noise_bounds']]],float)
            logbounds=np.log(bounds)
            initial=np.array([scale,cfg['spatial_initial'],cfg['temporal_initial'],scale*cfg['noise_initial']])
            initial=np.clip(initial,bounds[:,0],bounds[:,1])
            best=None
            for nu in cfg['nu_candidates']:
                def objective(logp):
                    try:
                        f=factor(np.exp(logp),nu); alpha=cho_solve(f,centered,check_finite=False)
                        return float(.5*centered@alpha+np.log(np.diag(f[0])).sum()+len(y)/2*np.log(2*np.pi))
                    except (np.linalg.LinAlgError,ValueError): return 1e100
                starts=[np.log(initial)]
                if hasattr(self,'previous'): starts[0]=np.log(np.clip(self.previous,bounds[:,0],bounds[:,1]))
                starts += [rng.uniform(logbounds[:,0],logbounds[:,1]) for _ in range(cfg['restarts'])]
                for start in starts:
                    result=minimize(objective,start,method='L-BFGS-B',bounds=logbounds,options={'maxiter':cfg['maxiter'],'ftol':cfg['ftol']})
                    # Retain valid initial point if optimizer deteriorates or fails.
                    candidates=[(objective(start),start),(objective(result.x),result.x)]
                    value,lp=min(candidates,key=lambda q:q[0])
                    self.optimization.append(dict(nu=nu,success=bool(result.success),message=str(result.message),nll=float(value)))
                    if value<1e99 and (best is None or value<best[0]): best=(value,np.exp(lp),nu)
            if best is None: raise np.linalg.LinAlgError('All GP likelihood fits failed')
            _,self.params,self.nu=best
        # Retry numerical factorization only, preserving model noise.
        for attempt in range(5):
            try:self.factor=factor(self.params,self.nu);break
            except np.linalg.LinAlgError:
                if attempt==4:raise
                jitter*=10
        self.used_jitter=jitter
        self.alpha=cho_solve(self.factor,centered,check_finite=False)
        return self

    def predict(self,q,batch_size=2048):
        q=np.asarray(q,float); means=[]; variances=[]
        for begin in range(0,len(q),batch_size):
            block=q[begin:begin+batch_size]; cross=covariance(self.x,block,self.params,self.nu)
            means.append(self.mean+cross.T@self.alpha)
            v=solve_triangular(self.factor[0],cross,lower=True,check_finite=False)
            variances.append(np.maximum(self.params[0]-np.sum(v*v,axis=0),0))
        return (np.concatenate(means),np.concatenate(variances)) if len(q) else (np.array([]),np.array([]))
