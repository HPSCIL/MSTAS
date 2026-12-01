"""Generate small synthetic daily/monthly NC fixtures for an end-to-end check."""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import yaml


def main():
    root=Path(__file__).resolve().parent;out=root/'demo_data';out.mkdir(exist_ok=True)
    # Rectilinear projected source cells, 1 km; candidates every 2 km.
    x=np.arange(500,16500,1000)+300000;y=np.arange(500,16500,1000)+2500000
    xx,yy=np.meshgrid(x,y);pattern=(xx>308000).astype(float)
    for role,t in [('daily',pd.date_range('2021-01-01','2021-12-31')),('monthly',pd.date_range('2021-01-01','2021-12-01',freq='MS'))]:
        phase=2*np.pi*(t.dayofyear.to_numpy()-1)/365
        values=15+(xx-300000)/4000+3*np.sin(phase[:,None,None]+pattern[None,:,:]*np.pi)+.1*np.cos((yy-2500000)/1000)[None,:,:]
        ds=xr.Dataset({'concentration':(('time','y','x'),values,{'units':'ug m-3'})},coords={'time':t,'x':x,'y':y})
        ds.to_netcdf(out/(role+'.nc'),encoding={'concentration':dict(dtype='int16',scale_factor=.001,_FillValue=-32768)})
    cx,cy=np.meshgrid(np.arange(301000,316000,2000),np.arange(2501000,2516000,2000))
    pd.DataFrame(dict(id=np.arange(cx.size),x=cx.ravel(),y=cy.ravel())).to_csv(out/'candidates.csv',index=False)
    c=dict(experiment='demo',data=dict(candidates='../demo_data/candidates.csv',boundary=None,candidate_x='x',candidate_y='y',candidate_crs='EPSG:32649',projection='EPSG:32649',
           daily=dict(path='../demo_data/daily.nc',variable='concentration',x='x',y='y',crs='EPSG:32649',unit='ug m-3'),monthly=dict(path='../demo_data/monthly.nc',variable='concentration',x='x',y='y',crs='EPSG:32649',unit='ug m-3')),
           regionalization=dict(k_min=2,k_max=3,fixed_k=2),sampling=dict(budgets=[5,6]),execution=dict(runs=3,workers=2),gp=dict(nu_candidates=[1.5],restarts=0,maxiter=20))
    (root/'configs/demo.yaml').write_text(yaml.safe_dump(c,sort_keys=False),encoding='utf-8')
    print('Created configs/demo.yaml (synthetic NC; 3 runs per budget).')


if __name__=='__main__':main()
