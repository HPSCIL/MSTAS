"""Randomized CV initialization and manuscript sequential selection."""
import numpy as np
from scipy.spatial.distance import cdist
from .regionalization import cv
from .gp import GP
from .evaluation import metrics,evaluate


def allocation(labels,daily,total,minimum):
    regions=np.unique(labels); result={int(r):minimum for r in regions}
    capacity={int(r):int(sum(labels==r))-1 for r in regions}
    if any(capacity[r]<minimum for r in regions):
        raise ValueError('Each region needs initial sites and at least one unselected validation site')
    if total<minimum*len(regions) or total>sum(capacity.values()):raise ValueError('Initial budget incompatible with regional capacities')
    weights={int(r):cv(daily[labels==r]) for r in regions}
    # Largest remainders, redistributing overflow when a small region is capped.
    while sum(result.values())<total:
        eligible=[r for r in regions if result[r]<capacity[r]]
        remaining=total-sum(result.values()); denom=sum(weights[r] for r in eligible)
        quotas={r:remaining*(weights[r]/denom if denom else 1/len(eligible)) for r in eligible}
        for r in eligible:result[r]+=min(int(quotas[r]),capacity[r]-result[r])
        for r in sorted(eligible,key=lambda r:(-(quotas[r]%1),-weights[r],r)):
            if sum(result.values())==total:break
            if result[r]<capacity[r]:result[r]+=1
    return result


def initialize(xy,labels,daily,total,minimum,delta,rng,config):
    slots=allocation(labels,daily,total,minimum)
    cvs=np.array([cv(row) for row in daily])
    # Positive rank weights preserve every feasible candidate's probability.
    from scipy.stats import rankdata
    weights=np.zeros(len(labels))
    for r in slots:
        ids=np.flatnonzero(labels==r); weights[ids]=(rankdata(cvs[ids],method='average')/len(ids))**config['cv_power']
    distance=cdist(xy,xy)
    for _ in range(config['max_attempts']):
        selected=[]; counts={r:0 for r in slots}
        while len(selected)<total:
            unfinished=[r for r in slots if counts[r]<slots[r]]
            # Randomize region order to avoid systematic cross-boundary priority.
            r=int(rng.choice(unfinished))
            feasible=np.ones(len(labels),bool)
            if selected: feasible=distance[:,selected].min(axis=1)>=delta-1e-8
            feasible[selected]=False
            ids=np.flatnonzero((labels==r)&feasible)
            if not len(ids):break
            w=weights[ids].copy()
            if selected:
                d=distance[np.ix_(ids,selected)].min(axis=1)
                w*=np.maximum(d/d.max(),1e-12)**config['distance_power']
            pid=int(rng.choice(ids,p=w/w.sum())); selected.append(pid); counts[r]+=1
        if len(selected)==total:return selected
    raise ValueError('No feasible initialization found within configured attempts; check spacing and initial budget')


def choose_next(xy,labels,selected,errors,variance,delta):
    feasible=np.ones(len(labels),bool)
    if selected:feasible=cdist(xy,xy[selected]).min(axis=1)>=delta-1e-8
    feasible[selected]=False
    eligible=[r for r,e in errors.items() if e is not None and np.any(feasible&(labels==r))]
    if not eligible:return None
    region=max(eligible,key=lambda r:(errors[r],-r))
    ids=np.flatnonzero(feasible&(labels==region))
    return int(ids[np.argmax(variance[ids])])


def input_tensor(xy,times,grid_spacing,gp_config):
    xy=(xy-xy.mean(axis=0))/grid_spacing
    days=(times-times[0])/np.timedelta64(1,'D')
    t=np.asarray(days,float)/gp_config['time_unit_days']
    return np.concatenate([np.broadcast_to(xy[:,None,:],(len(xy),len(t),2)),np.broadcast_to(t[None,:,None],(len(xy),len(t),1))],axis=2).copy()


def run_one(data,labels,budget,seed,config):
    rng=np.random.default_rng(seed); xy=data['xy']; daily=data['daily']; monthly=data['monthly']
    regions=np.unique(labels); cfg=config['sampling']; gp_cfg=config['gp']
    minimum=cfg['minimum_per_region']; initial=cfg['initial_budget'] or minimum*len(regions)
    if initial>budget:raise ValueError(f'Budget {budget} is below initial budget {initial}')
    if budget>=len(labels):raise ValueError('Budget must leave unselected evaluation locations')
    delta=cfg['spacing_multiplier']*data['grid_spacing']
    selected=initialize(xy,labels,daily,initial,minimum,delta,rng,cfg['initialization'])
    initial_selected=selected.copy()
    x=input_tensor(xy,data['monthly_times'],data['grid_spacing'],gp_cfg)
    models={}; errors={}; r2={}; variance=np.zeros(len(labels)); trace=[]; optimizer_warnings=0
    def refresh(r):
        nonlocal optimizer_warnings
        train=[i for i in selected if labels[i]==r]; unseen=[i for i in np.flatnonzero(labels==r) if i not in selected]
        g=GP(jitter=gp_cfg['jitter'])
        if r in models:g.previous=models[r].params
        g.fit(x[train].reshape(-1,3),monthly[train].ravel(),config=gp_cfg,rng=rng)
        optimizer_warnings+=sum(not a['success'] for a in g.optimization)
        models[r]=g
        pred,var=g.predict(x[unseen].reshape(-1,3))
        m=metrics(monthly[unseen],pred); errors[int(r)]=m['rmse'];r2[int(r)]=m['r2']
        if unseen:variance[unseen]=var.reshape(len(unseen),-1).mean(axis=1)
    def snapshot(pid=None,acquisition=None,nearest=None):
        complete=all(v is not None for v in errors.values())
        return dict(size=len(selected),added=pid,region=int(labels[pid]) if pid is not None else None,
                    acquisition_variance=acquisition,nearest_distance_m=nearest,
                    regional_rmse=errors.copy(),regional_r2=r2.copy(),
                    objective=float(np.mean(list(errors.values()))) if complete else None)
    for r in regions:refresh(r)
    trace.append(snapshot())
    while len(selected)<budget:
        pid=choose_next(xy,labels,selected,errors,variance,delta)
        if pid is None:break
        nearest=float(np.min(np.linalg.norm(xy[selected]-xy[pid],axis=1))); v=float(variance[pid])
        selected.append(pid);refresh(labels[pid]);trace.append(snapshot(pid,v,nearest))
    final=evaluate(x,monthly,selected,config['evaluation'],data.get('monthly_observed'))
    return dict(status='complete' if len(selected)==budget else 'incomplete',
                reason='budget_reached' if len(selected)==budget else 'no_feasible_candidate',
                budget=budget,actual_size=len(selected),seed=int(seed),initial=initial_selected,selected=selected,
                objective=trace[-1]['objective'],evaluation=final,trace=trace,
                optimizer_warnings=optimizer_warnings,
                regional_models={int(r):dict(params=g.params.tolist(),nu=g.nu,jitter=g.used_jitter) for r,g in models.items()})
