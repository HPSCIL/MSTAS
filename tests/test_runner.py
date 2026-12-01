import copy,json
import numpy as np
import pandas as pd


def small_data():
    xy=np.array([[i*1000.,j*1000.] for j in range(8) for i in range(8)])
    labels=(xy[:,0]>=3500).astype(int)
    t=np.arange(6);base=10+xy[:,0,None]/1000+np.sin(t)[None,:]*(1+labels[:,None])
    return dict(xy=xy,daily=base,monthly=base,monthly_observed=np.ones_like(base,bool),grid_spacing=1000.,
                monthly_times=pd.date_range('2021-01-01',periods=6,freq='MS').to_numpy(),point_ids=np.arange(len(xy)).astype(str)),labels


def test_serial_parallel_resume(tmp_path):
    from mstas.runner import run_budget
    from mstas.config import load_config
    cfg=load_config('configs/default.yaml');cfg['execution'].update(runs=3,workers=1)
    cfg['gp'].update(restarts=0,maxiter=10,nu_candidates=[1.5]);cfg['reporting']['make_figures']=False
    data,lab=small_data()
    a=run_budget(data,lab,5,cfg,tmp_path/'a')
    assert len(a)==3 and all(r['status']=='complete' for r in a)
    cfg['execution']['workers']=2
    b=run_budget(data,lab,5,cfg,tmp_path/'b')
    assert [r['selected'] for r in a]==[r['selected'] for r in b]
    assert [r['evaluation']['rmse'] for r in a]==[r['evaluation']['rmse'] for r in b]
    checkpoint=tmp_path/'a'/'runs'/'run_000001.json'; before=checkpoint.stat().st_mtime_ns
    run_budget(data,lab,5,cfg,tmp_path/'a')
    assert checkpoint.stat().st_mtime_ns==before


def test_fingerprint_tracks_data_and_science_not_workers(tmp_path):
    from mstas.runner import fingerprint
    from mstas.config import load_config
    c=load_config('configs/default.yaml');p=tmp_path/'file.nc';p.write_bytes(b'abc')
    first=fingerprint(c,[p]);c['execution']['workers']=7
    assert fingerprint(c,[p])==first
    c['execution']['runs']=5001
    assert fingerprint(c,[p])==first
    p.write_bytes(b'abd'); assert fingerprint(c,[p])!=first
    p.write_bytes(b'abc');c['sampling']['spacing_multiplier']=3
    assert fingerprint(c,[p])!=first


def test_report_best_is_single_run(tmp_path):
    from mstas.reporting import budget_report
    from mstas.config import load_config
    c=load_config('configs/default.yaml');c['reporting']['make_figures']=False
    data,labels=small_data()
    records=[dict(run_id=1,status='complete',actual_size=5,selected=[0,3,7,56,63],initial=[0,3,56,63],objective=4.,evaluation=dict(rmse=2.,r2=.9),elapsed_s=1),
             dict(run_id=2,status='complete',actual_size=5,selected=[0,3,7,56,63],initial=[0,3,56,63],objective=5.,evaluation=dict(rmse=1.,r2=.1),elapsed_s=1)]
    stat=budget_report(records,data,labels,c,tmp_path)
    assert stat['best_run']==2
    best=json.loads((tmp_path/'best_run.json').read_text())
    assert best['evaluation']==dict(rmse=1.,r2=.1)


def test_report_removes_obsolete_best(tmp_path):
    from mstas.reporting import budget_report
    from mstas.config import load_config
    c=load_config('configs/default.yaml');c['reporting']['make_figures']=False
    data,labels=small_data()
    failed=dict(run_id=1,status='failed',elapsed_s=1)
    good=dict(run_id=2,status='complete',actual_size=5,selected=[0,3,7,56,63],initial=[0,3,56,63],objective=5.,evaluation=dict(rmse=1.,r2=.1),elapsed_s=1)
    budget_report([failed,good],data,labels,c,tmp_path)
    budget_report([failed],data,labels,c,tmp_path)
    assert not (tmp_path/'best_run.json').exists()
    assert not (tmp_path/'best_scheme.csv').exists()


def test_atomic_array_write_does_not_expose_incomplete_target(tmp_path,monkeypatch):
    from mstas.runner import atomic_array
    target=tmp_path/'cache.npz'
    def broken(file,**values):
        file.write(b'broken');raise OSError('interrupted')
    with monkeypatch.context() as m:
        m.setattr(np,'savez_compressed',broken)
        import pytest
        with pytest.raises(OSError):atomic_array(target,{'a':np.arange(3)})
    assert not target.exists()
    atomic_array(target,{'a':np.arange(3)})
    with np.load(target) as z:assert np.array_equal(z['a'],np.arange(3))


def test_report_rebuilds_regional_figures_without_nc(tmp_path):
    from mstas.config import load_config
    import yaml,subprocess,sys
    c=load_config('configs/default.yaml');c['sampling']['budgets']=[5]
    (tmp_path/'resolved_config.yaml').write_text(yaml.safe_dump(c),encoding='utf-8')
    data,labels=small_data();np.savez_compressed(tmp_path/'prepared.npz',**data)
    folder=tmp_path/'regionalization';folder.mkdir();np.save(folder/'labels.npy',labels)
    pd.DataFrame([dict(k=2,score=.1,selected=True)]).to_csv(folder/'k_scores.csv',index=False)
    pd.DataFrame([dict(k=2,left=0,right=1,merged=2,cost=.1)]).to_csv(folder/'merge_history.csv',index=False)
    result=subprocess.run([sys.executable,'run_mstas.py','--stage','report','--results',str(tmp_path)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert (folder/'figures'/'partition.png').is_file()
