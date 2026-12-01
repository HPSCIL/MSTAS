import copy
import numpy as np
import pytest


def test_disconnected_partition_never_bridges_gap():
    from mstas.regionalization import regionalize
    xy=np.array([[0,0],[1,0],[10,0],[11,0]],float)
    raw=np.array([[1,2,3],[2,4,6],[3,2,1],[6,4,2]],float)
    c=dict(k_min=2,k_max=3,k_prefer=2,beta_balance=.15,beta_complexity=.08,balance_threshold=.5,fixed_k=2)
    labels,scores,history=regionalize(xy,raw,1,c)
    assert len(history)==2 and labels[0]!=labels[2]
    assert all(s['components']==2 for s in scores)


def test_initial_allocation_caps_and_budget():
    from mstas.sampling import allocation
    labels=np.array([0]*3+[1]*10)
    raw=np.array([[1.,2,4]]*13)
    a=allocation(labels,raw,8,2)
    assert a=={0:2,1:6}


def test_infeasible_sampling_stops_without_relaxation():
    from mstas.sampling import choose_next
    xy=np.array([[0.,0],[1,0],[2,0]])
    assert choose_next(xy,np.array([0,1,1]),[0],{0:None,1:1},np.ones(3),3) is None


def test_config_rejects_unsafe_numeric_settings(tmp_path):
    from mstas.config import load_config
    p=tmp_path/'bad.yaml';p.write_text('gp:\n  jitter: -1\n',encoding='utf-8')
    with pytest.raises(ValueError,match='jitter'):load_config(p)


def test_nc_daily_monthly_units_must_match(tmp_path):
    from mstas.data import prepare
    from mstas.config import load_config
    import pandas as pd
    import xarray as xr
    c=load_config('configs/default.yaml');d=c['data']
    grid=tmp_path/'grid.csv';pd.DataFrame(dict(id=[1,2,3],x=[500,2500,4500],y=[500,500,500])).to_csv(grid,index=False)
    d.update(candidates=str(grid),boundary=None,candidate_x='x',candidate_y='y',start='2021-01-01',end='2021-01-01')
    for role,unit in [('daily','mg m-3'),('monthly','ug m-3')]:
        p=tmp_path/(role+'.nc');xr.Dataset({'v':(('time','y','x'),np.ones((1,2,6)),{'units':unit})},coords={'time':pd.to_datetime(['2021-01-01']),'x':np.arange(6)*1000,'y':[0,1000]}).to_netcdf(p)
        d[role].update(path=str(p),variable='v',x='x',y='y',crs='EPSG:32649')
    with pytest.raises(ValueError,match='units'):prepare(c,tmp_path/'out')


def test_nc_units_use_retained_dates_not_mapping_cache(tmp_path):
    from mstas.data import extract_nc
    import pandas as pd
    import xarray as xr
    for year,unit in [(2020,'ug m-3'),(2021,'mg m-3')]:
        xr.Dataset({'v':(('time','y','x'),np.ones((1,2,2)),{'units':unit})},coords={'time':pd.to_datetime([f'{year}-01-01']),'x':[0,1],'y':[0,1]}).to_netcdf(tmp_path/f'{year}.nc')
    c=dict(path=str(tmp_path/'*.nc'),variable='v',x='x',y='y',time='time',crs='EPSG:4326',unit='unknown',date_regex=None,select={})
    _,_,mapping=extract_nc(c,np.array([[.5,.5]]),'EPSG:4326','2021-01-01','2021-01-01','daily')
    assert {m['unit'] for m in mapping}=={'mg m-3'}
