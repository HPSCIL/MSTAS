from pathlib import Path
import copy,os
import yaml
import numpy as np
from pyproj import CRS


def merge(a,b):
    out=copy.deepcopy(a)
    for k,v in b.items():
        if k not in out:raise ValueError(f'Unknown configuration key: {k}')
        out[k]=merge(out[k],v) if isinstance(v,dict) and isinstance(out[k],dict) and k!='select' else v
    return out


def resolve_paths(c,base):
    for parent,key in [(c,'output_dir'),(c['data'],'candidates'),(c['data'],'boundary'),(c['data'],'excluded_boundary'),(c['data']['daily'],'path'),(c['data']['monthly'],'path')]:
        if parent.get(key):
            p=Path(os.path.expandvars(str(parent[key]))).expanduser()
            parent[key]=str((base/p).resolve()) if not p.is_absolute() else str(p)
    return c


def load_config(path):
    path=Path(path).resolve(); default=Path(__file__).resolve().parents[1]/'configs/default.yaml'
    base=yaml.safe_load(default.read_text(encoding='utf-8')); resolve_paths(base,default.parent)
    override=yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    # Resolve override paths at their defining file; inherited defaults keep their origin.
    scratch=copy.deepcopy(base)
    for chain in [('output_dir',),('data','candidates'),('data','boundary'),('data','excluded_boundary'),('data','daily','path'),('data','monthly','path')]:
        node=override
        for key in chain[:-1]:node=node.get(key,{})
        if chain[-1] in node and node[chain[-1]]:
            p=Path(os.path.expandvars(str(node[chain[-1]]))).expanduser()
            node[chain[-1]]=str((path.parent/p).resolve()) if not p.is_absolute() else str(p)
    c=merge(scratch,override);validate(c);return c


def validate(c):
    s=c['sampling'];g=c['gp'];e=c['execution'];r=c['regionalization']
    if not 2<=s['spacing_multiplier']<=3:raise ValueError('spacing_multiplier must be between 2 and 3')
    if s['minimum_per_region']<2:raise ValueError('minimum_per_region must be >=2')
    for key in ['runs','workers','threads_per_worker']:
        if not isinstance(e[key],int) or e[key]<1:raise ValueError(f'{key} must be a positive integer')
    if not s['budgets'] or any(not isinstance(b,int) or b<1 for b in s['budgets']) or len(set(s['budgets']))!=len(s['budgets']):raise ValueError('budgets must be unique positive integers')
    if r['k_min']<2 or r['k_max']<r['k_min']:raise ValueError('Invalid K range')
    if not set(g['nu_candidates'])<=set([.5,1.5,2.5]) or not g['nu_candidates']:raise ValueError('Invalid Matérn smoothness candidates')
    for key in ['signal_bounds','noise_bounds','spatial_bounds','temporal_bounds']:
        lo,hi=g[key]
        if not 0<lo<hi:raise ValueError(f'Invalid {key}')
    if len(c['evaluation']['params'])!=4 or not all(np.isfinite(v) and v>0 for v in c['evaluation']['params']):raise ValueError('Evaluation params must contain four positive values')
    crs=CRS(c['data']['projection'])
    if not crs.is_projected or any(abs(a.unit_conversion_factor-1)>1e-9 for a in crs.axis_info[:2]):raise ValueError('Projection must use meter units')
    if c['data']['grid_spacing_m']<=0:raise ValueError('Grid spacing must be positive')
    for group,keys in [(g,['jitter','variance_floor','time_unit_days','spatial_initial','temporal_initial','noise_initial','ftol']), (c['evaluation'],['jitter'])]:
        for key in keys:
            if not np.isfinite(group[key]) or group[key]<=0:raise ValueError(f'{key} must be positive and finite')
    for group,key,lower in [(g,'restarts',0),(g,'maxiter',1),(s['initialization'],'max_attempts',1),(e,'seed',0)]:
        if not isinstance(group[key],int) or group[key]<lower:raise ValueError(f'{key} must be an integer >= {lower}')
    if s['initial_budget'] is not None and (not isinstance(s['initial_budget'],int) or s['initial_budget']<1):raise ValueError('initial_budget must be null or positive integer')
    for key in ['cv_power','distance_power']:
        if not np.isfinite(s['initialization'][key]) or s['initialization'][key]<0:raise ValueError(f'Invalid {key}')
    if c['evaluation']['nu'] not in [.5,1.5,2.5]:raise ValueError('Invalid evaluation nu')
    if c['evaluation']['tie_tolerance']<0:raise ValueError('Negative tie tolerance')
    for key in ['beta_balance','beta_complexity','balance_threshold']:
        if not np.isfinite(r[key]) or r[key]<0:raise ValueError(f'Invalid {key}')
    if not c['experiment'] or any(ch in c['experiment'] for ch in '/\\:'):raise ValueError('experiment must be a directory name, not a path')
    import pandas as pd
    if pd.Timestamp(c['data']['end'])<pd.Timestamp(c['data']['start']):raise ValueError('Invalid date range')
    for role in ['daily','monthly']:
        m=c['data']['missing'][role]
        if not 0<=m['max_missing_fraction']<=1:raise ValueError('max_missing_fraction must be 0–1')
        if not isinstance(m['max_temporal_gap'],int) or m['max_temporal_gap']<0:raise ValueError('max_temporal_gap must be nonnegative integer')
        if not isinstance(m['spatial_neighbors'],int) or m['spatial_neighbors']<1:raise ValueError('spatial_neighbors must be positive integer')
        if m['max_spatial_distance_m']<=0 or m['idw_power']<=0:raise ValueError('Invalid spatial interpolation parameters')
