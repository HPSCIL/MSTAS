"""Connected Ward hierarchy and manuscript-weighted silhouette selection."""
import heapq
import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.sparse.csgraph import connected_components


def standardize(y):
    y=np.asarray(y,float)
    sd=y.std(axis=1,keepdims=True)
    return np.divide(y-y.mean(axis=1,keepdims=True),sd,out=np.zeros_like(y),where=sd>0)


def cv(y):
    mu=float(np.mean(y))
    if mu==0 and np.all(y==0): return 0.
    if mu<=0: raise ValueError('CV initialization requires nonnegative reference variables with positive mean')
    return float(np.std(y)/mu)


def adjacency(xy, spacing):
    # Actual coordinate differences avoid creating edges across missing grid rows.
    delta=np.abs(np.asarray(xy)[:,None,:]-np.asarray(xy)[None,:,:])
    tol=spacing*1e-5
    return ((np.abs(delta[:,:,0]-spacing)<tol)&(delta[:,:,1]<tol)) | ((np.abs(delta[:,:,1]-spacing)<tol)&(delta[:,:,0]<tol))


def score_partition(labels,distance,raw):
    groups=[np.where(labels==r)[0] for r in np.unique(labels)]
    silhouettes=np.zeros(len(labels))
    for ids in groups:
        if len(ids)==1: continue
        a=distance[np.ix_(ids,ids)].sum(axis=1)/(len(ids)-1)
        b=np.min([distance[np.ix_(ids,j)].mean(axis=1) for j in groups if not np.array_equal(j,ids)],axis=0)
        den=np.maximum(a,b)
        silhouettes[ids]=np.divide(b-a,den,out=np.zeros_like(a),where=den>0)
    weighted=sum(len(ids)*silhouettes[ids].mean()*cv(raw[ids]) for ids in groups)/len(labels)
    sizes=np.array([len(ids) for ids in groups],float)
    return float(weighted),float(sizes.std()/sizes.mean())


def regionalize(xy,raw,spacing,config):
    n=len(xy)
    if n<3: raise ValueError('Regionalization requires at least three candidates')
    z=standardize(raw); a=adjacency(xy,spacing)
    components,_=connected_components(a,directed=False)
    kmin=max(int(config['k_min']),components,2)
    kmax=min(int(config['k_max']),n-1)
    if kmin>kmax: raise ValueError(f'{components} disconnected components leave no valid K in configured range')
    active=set(range(n)); members={i:[i] for i in active}; means={i:z[i].copy() for i in active}
    neighbors={i:set(np.flatnonzero(a[i])) for i in active}; heap=[]
    def push(i,j):
        i,j=sorted((i,j)); ni,nj=len(members[i]),len(members[j])
        cost=ni*nj/(ni+nj)*float(np.sum((means[i]-means[j])**2))
        heapq.heappush(heap,(cost,i,j))
    for i in active:
        for j in neighbors[i]:
            if i<j: push(i,j)
    partitions={}; history=[]; nextid=n
    while heap:
        cost,i,j=heapq.heappop(heap)
        if i not in active or j not in active: continue
        new=nextid; nextid+=1
        ni,nj=len(members[i]),len(members[j])
        means[new]=(ni*means[i]+nj*means[j])/(ni+nj)
        members[new]=members[i]+members[j]
        neighbors[new]=(neighbors[i]|neighbors[j])-{i,j}
        active.difference_update((i,j)); active.add(new)
        for nb in neighbors[new]:
            neighbors[nb].difference_update((i,j)); neighbors[nb].add(new)
            push(new,nb)
        history.append(dict(k=len(active),left=i,right=j,merged=new,cost=cost))
        if kmin<=len(active)<=kmax:
            labels=np.empty(n,int)
            for r,node in enumerate(sorted(active,key=lambda q:min(members[q]))): labels[members[node]]=r
            partitions[len(active)]=labels
    distances=squareform(pdist(z)); scores=[]
    for k,lab in sorted(partitions.items()):
        sc,bp=score_partition(lab,distances,raw)
        val=sc-config['beta_balance']*bp-config['beta_complexity']*abs(k-config['k_prefer'])/kmax
        scores.append(dict(k=k,weighted_silhouette=sc,balance=bp,score=val,balanced=bp<config['balance_threshold'],components=components))
    if not scores: raise ValueError('No connected hierarchical partition available')
    fixed=config.get('fixed_k')
    if fixed is not None:
        if fixed not in partitions: raise ValueError(f'Configured fixed K={fixed} is unavailable')
        best=int(fixed)
    else:
        eligible=[s for s in scores if s['balanced']] or scores
        best=max(eligible,key=lambda s:(s['score'],-s['k']))['k']
    for s in scores:s['selected']=s['k']==best
    return partitions[best],scores,history
