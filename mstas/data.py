"""Read CF-decoded rectilinear NC products without implicit monthly aggregation."""
from pathlib import Path
import glob,re,json
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer,CRS
from scipy.spatial.distance import cdist


def boundary_geometry(path,target_crs):
    from shapely.geometry import shape
    from shapely.ops import transform,unary_union
    if Path(path).suffix.lower() in ('.json','.geojson'):
        doc=json.loads(Path(path).read_text(encoding='utf-8'))
        geoms=[shape(f['geometry']) for f in doc['features']] if doc['type']=='FeatureCollection' else [shape(doc['geometry'] if doc['type']=='Feature' else doc)]
        source='EPSG:4326'
    else:
        import shapefile
        with shapefile.Reader(path) as reader:geoms=[shape(s.__geo_interface__) for s in reader.shapes()]
        prj=Path(path).with_suffix('.prj')
        if not prj.exists():raise ValueError(f'Boundary CRS missing: {prj}')
        source=CRS.from_wkt(prj.read_text())
    tr=Transformer.from_crs(source,target_crs,always_xy=True)
    return transform(tr.transform,unary_union(geoms))


def load_candidates(c):
    from shapely.geometry import Point
    d=c['data']; df=pd.read_csv(d['candidates'])
    ids=df[d['candidate_id']].astype(str)
    if ids.duplicated().any():raise ValueError('Candidate IDs must be unique')
    tr=Transformer.from_crs(d['candidate_crs'],d['projection'],always_xy=True)
    x,y=tr.transform(df[d['candidate_x']].to_numpy(),df[d['candidate_y']].to_numpy())
    out=pd.DataFrame(dict(point_id=ids,x=x,y=y))
    if not np.isfinite(out[['x','y']]).all().all() or out[['x','y']].duplicated().any():raise ValueError('Invalid/duplicate candidate coordinates')
    xy=out[['x','y']].to_numpy(); spacing=d['grid_spacing_m']
    offsets=(xy-xy.min(axis=0))/spacing
    if not np.allclose(offsets,np.round(offsets),atol=1e-4):raise ValueError('Candidate coordinates do not form the configured regular grid')
    if d['boundary']:
        geom=boundary_geometry(d['boundary'],d['projection']);out=out[[geom.covers(Point(x,y)) for x,y in xy]]
    if d['excluded_boundary']:
        geom=boundary_geometry(d['excluded_boundary'],d['projection']);out=out[[not geom.covers(Point(x,y)) for x,y in out[['x','y']].to_numpy()]]
    if len(out)<3:raise ValueError('Fewer than three candidates after boundary filtering')
    return out.reset_index(drop=True)


def block_indices(axis,locations):
    axis=np.asarray(axis,float)
    if axis.ndim!=1 or len(axis)<2 or not np.isfinite(axis).all():raise ValueError('NC axes must be finite 1D arrays with >=2 coordinates')
    delta=np.diff(axis)
    if not (np.all(delta>0) or np.all(delta<0)):raise ValueError('NC coordinates must be strictly monotonic')
    # Consecutive pair whose center is nearest to each candidate; tie resolves by index.
    centers=(axis[:-1]+axis[1:])/2
    lo=min(axis[0]-delta[0]/2,axis[-1]+delta[-1]/2);hi=max(axis[0]-delta[0]/2,axis[-1]+delta[-1]/2)
    if np.any((locations<lo)|(locations>hi)):raise ValueError('Candidate outside NC coverage')
    i=np.argmin(np.abs(locations[:,None]-centers),axis=1)
    return np.column_stack([i,i+1])


def extract_nc(c,xy,projection,start,end,resolution):
    files=sorted(glob.glob(c['path']))
    if not files:raise FileNotFoundError(f'No {resolution} NC files match: {c["path"]}')
    tr=Transformer.from_crs(projection,c['crs'],always_xy=True); xx,yy=tr.transform(xy[:,0],xy[:,1])
    dates=[];chunks=[];mappings=[]; units=set(); cache={};mapped=set()
    for file in files:
        with xr.open_dataset(file,decode_cf=True,mask_and_scale=True) as ds:
            if c['variable'] not in ds:raise ValueError(f'{file}: variable {c["variable"]} absent; available: {list(ds.data_vars)}')
            var=ds[c['variable']]
            if c['select']:var=var.sel(c['select'])
            for axis in [c['x'],c['y']]:
                if axis not in ds or ds[axis].ndim!=1:raise ValueError('Only rectilinear 1D NC spatial coordinates are supported')
            xv=ds[c['x']].values;yv=ds[c['y']].values
            key=(xv.tobytes(),yv.tobytes())
            if key not in cache:
                cols=block_indices(xv,xx);rows=block_indices(yv,yy)
                cache[key]=(np.repeat(rows,2,axis=1),np.tile(cols,(1,2)))
            rows,cols=cache[key]
            if c['time'] in var.dims:
                ts=pd.DatetimeIndex(ds[c['time']].values)
            else:
                match=re.search(c.get('date_regex') or r'(?P<date>\d{8})',Path(file).name)
                if not match:raise ValueError(f'No time dimension or date in filename: {file}')
                token=match.group('date');ts=pd.DatetimeIndex([pd.to_datetime(token,format='%Y%m%d' if len(token)==8 else '%Y%m')])
                var=var.expand_dims({c['time']:ts})
            if resolution=='monthly':ts=ts.to_period('M').to_timestamp()
            else:ts=ts.normalize()
            begin=pd.Timestamp(start).to_period('M').start_time if resolution=='monthly' else pd.Timestamp(start)
            finish=pd.Timestamp(end).to_period('M').start_time if resolution=='monthly' else pd.Timestamp(end)
            keep=(ts>=begin)&(ts<=finish)
            if not keep.any():continue
            unit=str(var.attrs.get('units','unknown'));units.add(unit)
            if key not in mapped:
                mappings.append(dict(file=file,unit=unit,rows=rows.tolist(),cols=cols.tolist()));mapped.add(key)
            if c.get('unit','unknown')!='unknown' and unit!=c['unit']:raise ValueError(f'Unit mismatch: {unit}, expected {c["unit"]}')
            spatial_dims=[ds[c['y']].dims[0],ds[c['x']].dims[0]]
            if set(var.dims)!=set([c['time']]+spatial_dims):raise ValueError(f'Unexpected NC dimensions {var.dims}; configure data.*.select')
            sampled=var.isel({c['time']:np.flatnonzero(keep),spatial_dims[0]:xr.DataArray(rows,dims=('point','corner')),spatial_dims[1]:xr.DataArray(cols,dims=('point','corner'))})
            values=np.asarray(sampled.transpose('point',c['time'],'corner').values,float)
            values[~np.isfinite(values)]=np.nan
            chunks.append(values.mean(axis=2));dates.extend(ts[keep])
    if not chunks:raise ValueError(f'No {resolution} data within requested period')
    if len(units)>1:raise ValueError(f'Inconsistent NC units: {units}')
    dates=pd.DatetimeIndex(dates);order=np.argsort(dates);dates=dates[order]
    if dates.duplicated().any():raise ValueError(f'Duplicate {resolution} timestamps')
    expected=pd.date_range(pd.Timestamp(start).to_period('M').start_time if resolution=='monthly' else start,
                           pd.Timestamp(end).to_period('M').start_time if resolution=='monthly' else end,freq='MS' if resolution=='monthly' else 'D')
    if not expected.equals(dates):raise ValueError(f'Missing {resolution} timestamps: {list(expected.difference(dates))[:10]}')
    return np.concatenate(chunks,axis=1)[:,order],dates.to_numpy(dtype='datetime64[ns]'),mappings


def fill_missing(y,xy,times,c):
    y=np.array(y,float,copy=True);observed=np.isfinite(y)
    if np.any(np.mean(~observed,axis=1)>c['max_missing_fraction']):raise ValueError('Missing fraction exceeds configured per-site threshold')
    if np.issubdtype(np.asarray(times).dtype,np.datetime64):t=np.asarray((times-times[0])/np.timedelta64(1,'D'),float)
    else:t=np.asarray(times,float)
    for i in range(len(y)):
        missing=np.flatnonzero(~observed[i]); groups=np.split(missing,np.flatnonzero(np.diff(missing)>1)+1)
        for group in groups:
            if not len(group):continue
            left,right=group[0]-1,group[-1]+1
            if len(group)<=c['max_temporal_gap'] and left>=0 and right<y.shape[1] and observed[i,left] and observed[i,right]:
                y[i,group]=np.interp(t[group],t[[left,right]],y[i,[left,right]])
    distance=cdist(xy,xy)
    # Donors frozen after temporal filling; no order-dependent spatial propagation.
    donors=y.copy()
    for i,j in zip(*np.where(~np.isfinite(y))):
        valid=np.flatnonzero(np.isfinite(donors[:,j])&(distance[i]<=c['max_spatial_distance_m'])&(distance[i]>0))
        valid=valid[np.argsort(distance[i,valid])[:c['spatial_neighbors']]]
        if not len(valid):raise ValueError(f'Cannot interpolate candidate {i}, time index {j}')
        w=distance[i,valid]**(-c['idw_power']); y[i,j]=np.average(donors[valid,j],weights=w)
    if np.any(y<0):raise ValueError('This CV-based pipeline requires nonnegative concentrations')
    return y,observed


def prepare(c,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    candidates=load_candidates(c);xy=candidates[['x','y']].to_numpy();d=c['data']; result=dict(xy=xy,grid_spacing=float(d['grid_spacing_m']),point_ids=candidates.point_id.to_numpy(dtype=str))
    summary={}
    for role in ['daily','monthly']:
        raw,t,mapping=extract_nc(d[role],xy,d['projection'],d['start'],d['end'],role)
        values,observed=fill_missing(raw,xy,t,d['missing'][role])
        result[role]=values;result[role+'_times']=t;result[role+'_observed']=observed
        summary[role]=dict(shape=list(values.shape),imputed=int((~observed).sum()),mapping=mapping)
    unit_sets=[{m['unit'] for m in summary[role]['mapping']} for role in ['daily','monthly']]
    if unit_sets[0]!=unit_sets[1]:raise ValueError(f'Daily and monthly units differ: {unit_sets}')
    summary['units']=sorted(unit_sets[0])
    candidates.to_csv(out/'candidates.csv',index=False)
    (out/'data_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    from .runner import atomic_array
    atomic_array(out/'prepared.npz',result)
    return result
