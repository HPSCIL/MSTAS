import numpy as np
import pandas as pd
import xarray as xr
import pytest


def test_nc_four_cell_mean_packed_descending(tmp_path):
    from mstas.data import extract_nc
    a=np.array([[[0.,2.,4.],[6.,8.,10.],[12.,14.,16.]]])
    ds=xr.Dataset({'v':(('time','lat','lon'),a)},coords={'time':pd.to_datetime(['2021-01-01']),'lat':[2.,1.,0.],'lon':[0.,1.,2.]})
    p=tmp_path/'packed.nc'
    ds.to_netcdf(p,encoding={'v':dict(dtype='int16',scale_factor=.1,_FillValue=-9999)})
    cfg=dict(path=str(p),variable='v',x='lon',y='lat',time='time',crs='EPSG:4326',unit='unknown',date_regex=None,select={})
    values,times,mapping=extract_nc(cfg,np.array([[.5,1.5]]),'EPSG:4326','2021-01-01','2021-01-01','daily')
    assert values[0,0]==pytest.approx(4.) # exactly four cells, decoded once
    assert len(mapping)==1


def test_nc_missing_calendar_rejected(tmp_path):
    from mstas.data import extract_nc
    p=tmp_path/'gap.nc'
    xr.Dataset({'v':(('time','y','x'),np.ones((2,2,2)))},coords={'time':pd.to_datetime(['2021-01-01','2021-01-03']),'x':[0,1],'y':[0,1]}).to_netcdf(p)
    cfg=dict(path=str(p),variable='v',x='x',y='y',time='time',crs='EPSG:4326',unit='unknown',date_regex=None,select={})
    with pytest.raises(ValueError,match='Missing'):
        extract_nc(cfg,np.array([[.5,.5]]),'EPSG:4326','2021-01-01','2021-01-03','daily')


def test_fill_temporal_then_spatial_and_unfillable():
    from mstas.data import fill_missing
    y=np.array([[1,np.nan,3],[2,4,6]],float)
    z,mask=fill_missing(y,np.array([[0,0],[1,0]]),np.arange(3),dict(max_temporal_gap=2,spatial_neighbors=2,max_spatial_distance_m=10,idw_power=2,max_missing_fraction=.6))
    assert z[0,1]==2 and not mask[0,1]
    with pytest.raises(ValueError):
        fill_missing(np.full((2,3),np.nan),np.array([[0,0],[1,0]]),np.arange(3),dict(max_temporal_gap=2,spatial_neighbors=2,max_spatial_distance_m=10,idw_power=2,max_missing_fraction=.6))


def test_configuration_defaults(tmp_path):
    from mstas.config import load_config
    p=tmp_path/'override.yaml';p.write_text('experiment: test\n',encoding='utf-8')
    c=load_config(p)
    assert c['execution']['runs']==5000
    assert c['sampling']['spacing_multiplier']==2.5
    assert c['sampling']['minimum_per_region']==2
