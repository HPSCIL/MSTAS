import numpy as np
import pytest


def test_standardization_and_four_neighbors():
    from mstas.regionalization import standardize, adjacency
    z = standardize(np.array([[1.,2,3],[7,7,7]]))
    assert np.allclose(z[0].mean(), 0)
    assert np.all(z[1] == 0)
    a = adjacency(np.array([[0,0],[1,0],[1,1],[3,0]]), 1)
    assert a[0,1] and a[1,2] and not a[0,2] and not a[1,3]


def test_ward_and_cv_score():
    from mstas.regionalization import regionalize
    xy = np.array([[0,0],[1,0],[2,0],[3,0]], float)
    y = np.array([[1,2,3],[2,4,6],[3,2,1],[6,4,2]],float)
    labels, scores, history = regionalize(xy,y,1,dict(k_min=2,k_max=2,k_prefer=2,beta_balance=.15,beta_complexity=.08,balance_threshold=.5,fixed_k=None))
    assert labels[0] == labels[1] and labels[2] == labels[3]
    assert labels[1] != labels[2]
    assert len(history) == 3
    cv = y[:2].std()/y[:2].mean()
    assert scores[0]['weighted_silhouette'] == pytest.approx(cv)


def test_metrics_empty_and_constant():
    from mstas.evaluation import metrics
    assert metrics([],[]) == {'rmse': None, 'r2': None}
    assert metrics([1,1],[0,0]) == {'rmse': 1., 'r2': None}


def test_separable_gp_matches_conditioning():
    from mstas.gp import GP, covariance
    x = np.array([[0,0,0],[1,0,1]],float); y=np.array([2.,4.])
    pars=[2.,1.,1.,.1]
    g=GP(nu=1.5, params=pars, jitter=1e-10).fit(x,y,optimize=False)
    q=np.array([[.5,0,.5]])
    k=covariance(x,x,pars,1.5)+np.eye(2)*(.1+1e-10)
    v=covariance(x,q,pars,1.5)
    mean,var=g.predict(q)
    assert mean[0] == pytest.approx(3+(v.T@np.linalg.solve(k,y-3))[0])
    assert var[0] == pytest.approx(2-(v.T@np.linalg.solve(k,v))[0,0])
    assert g.predict(np.repeat(q,3,axis=0))[0].shape == (3,)


def test_global_spacing_and_selection_rule():
    from mstas.sampling import choose_next
    xy=np.array([[0,0],[1,0],[6,0],[7,0],[12,0]],float)
    labels=np.array([0,1,0,1,1]); selected=[0]
    # Region 1 has largest error; its high-variance point 1 is globally infeasible.
    result=choose_next(xy,labels,selected,{0:2.,1:4.},np.array([0,100,2,3,2.]),2.5)
    assert result == 3
    assert choose_next(xy,labels,selected,{0:2.,1:4.},np.ones(5),100) is None


def test_random_initialization_reproducible_and_spaced():
    from mstas.sampling import initialize
    xy=np.array([[i*3.,0] for i in range(12)])
    labels=np.repeat([0,1],6); daily=np.array([[1.,2+i,3] for i in range(12)])
    a=initialize(xy,labels,daily,4,2,2.5,np.random.default_rng(1),dict(cv_power=2.,distance_power=.5,max_attempts=50))
    b=initialize(xy,labels,daily,4,2,2.5,np.random.default_rng(1),dict(cv_power=2.,distance_power=.5,max_attempts=50))
    assert a==b and len(set(a))==4
    assert all(sum(labels[a]==r)>=2 for r in [0,1])
