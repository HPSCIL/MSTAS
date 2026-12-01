from pathlib import Path
import json
import numpy as np
import pandas as pd
from .runner import atomic_json


def pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def savefig(fig,path,c):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    for fmt in c['reporting']['formats']:fig.savefig(path.with_suffix('.'+fmt),dpi=c['reporting']['dpi'],bbox_inches='tight')
    pyplot().close(fig)


def region_report(data,labels,scores,history,c,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(scores).to_csv(out/'k_scores.csv',index=False)
    pd.DataFrame(history).to_csv(out/'merge_history.csv',index=False)
    pd.DataFrame(dict(point_id=data['point_ids'],region=labels+1)).to_csv(out/'selected_partition.csv',index=False)
    if not c['reporting']['make_figures']:return
    plt=pyplot();fig,ax=plt.subplots()
    xy=data['xy']/1000
    for r in np.unique(labels):ax.scatter(*xy[labels==r].T,s=14,label=f'A{r+1}')
    ax.set(xlabel='Easting (km)',ylabel='Northing (km)',title=f'MSTAS regionalization (K={len(np.unique(labels))})');ax.set_aspect('equal')
    ax.legend(loc='upper left',bbox_to_anchor=(1.02,1));savefig(fig,out/'figures/partition',c)
    fig,ax=plt.subplots();df=pd.DataFrame(scores)
    ax.plot(df.k,df.score,'o-',label='Composite score');ax.set(xlabel='Subregion count K',ylabel='Score')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18));savefig(fig,out/'figures/k_scores',c)


def budget_report(records,data,labels,c,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for r in records:
        ev=r.get('evaluation',{});observed=ev.get('observed_only',{})
        rows.append(dict(run_id=r['run_id'],status=r['status'],actual_size=r.get('actual_size'),rmse=ev.get('rmse'),r2=ev.get('r2'),objective=r.get('objective'),observed_rmse=observed.get('rmse'),observed_r2=observed.get('r2'),elapsed_s=r['elapsed_s'],reason=r.get('reason','')))
    df=pd.DataFrame(rows);df.to_csv(out/'summary.csv',index=False)
    valid=[r for r in records if r['status']=='complete' and r.get('evaluation',{}).get('rmse') is not None]
    stat=dict(attempts=len(records),complete=len(valid),incomplete=sum(r['status']=='incomplete' for r in records),failed=sum(r['status']=='failed' for r in records),best_run=None,completion_rate=len(valid)/len(records) if records else 0)
    stat['unique_initializations']=len({tuple(sorted(r['initial'])) for r in records if 'initial' in r})
    stat['unique_schemes']=len({tuple(sorted(r['selected'])) for r in valid})
    for name in ['rmse','r2']:
        values=[r['evaluation'][name] for r in valid if r['evaluation'][name] is not None]
        stat[name]=dict(mean=float(np.mean(values)) if values else None,std=float(np.std(values)) if values else None,count=len(values))
    best=None
    if not valid:
        for name in ['best_run.json','best_scheme.csv','best_trace.csv']:(out/name).unlink(missing_ok=True)
        for stem in ['best_scheme','rmse_distribution']:
            for p in (out/'figures').glob(stem+'.*'):p.unlink()
    if valid:
        low=min(r['evaluation']['rmse'] for r in valid)
        best=min([r for r in valid if r['evaluation']['rmse']<=low+c['evaluation']['tie_tolerance']],key=lambda r:r['run_id'])
        stat['best_run']=best['run_id'];stat['best_rmse']=best['evaluation']['rmse'];stat['best_r2']=best['evaluation']['r2']
        atomic_json(out/'best_run.json',best)
        ids=best['selected'];xy=data['xy'][ids]
        pd.DataFrame(dict(order=np.arange(1,len(ids)+1),point_id=data['point_ids'][ids],region=labels[ids]+1,x=xy[:,0],y=xy[:,1],initial=[i in best['initial'] for i in ids])).to_csv(out/'best_scheme.csv',index=False)
        if 'trace' in best:pd.json_normalize(best['trace']).to_csv(out/'best_trace.csv',index=False)
    atomic_json(out/'statistics.json',stat)
    if c['reporting']['make_figures'] and best:
        plt=pyplot();fig,ax=plt.subplots();xy=data['xy']/1000
        ax.scatter(*xy.T,c='lightgrey',s=12,label='Candidates')
        for r in np.unique(labels):
            ids=[i for i in best['selected'] if labels[i]==r]
            ax.scatter(*xy[ids].T,s=55,marker='*',label=f'Selected A{r+1}')
        ax.set(xlabel='Easting (km)',ylabel='Northing (km)',title=f'Best design ({len(best["selected"])} sensors)');ax.set_aspect('equal')
        ax.legend(loc='upper left',bbox_to_anchor=(1.02,1));savefig(fig,out/'figures/best_scheme',c)
        fig,ax=plt.subplots();ax.hist([r['evaluation']['rmse'] for r in valid],bins=min(30,max(1,len(valid))),label='Completed runs')
        ax.set(xlabel='Global RMSE',ylabel='Run count');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18));savefig(fig,out/'figures/rmse_distribution',c)
    return stat


def comparison_report(stats,c,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[dict(budget=b,complete=s['complete'],attempts=s['attempts'],best_run=s['best_run'],best_rmse=s.get('best_rmse'),best_r2=s.get('best_r2'),mean_rmse=s['rmse']['mean'],std_rmse=s['rmse']['std'],mean_r2=s['r2']['mean'],std_r2=s['r2']['std']) for b,s in sorted(stats.items())]
    df=pd.DataFrame(rows);df.to_csv(out/'budget_summary.csv',index=False)
    if not c['reporting']['make_figures'] or not len(df):return
    plt=pyplot()
    for metric in ['rmse','r2']:
        fig,ax=plt.subplots()
        for col,label in [('best_'+metric,'Best run'),('mean_'+metric,'Mean')]:ax.plot(df.budget,df[col],'o-',label=label)
        mean=pd.to_numeric(df['mean_'+metric]);sd=pd.to_numeric(df['std_'+metric]);ax.fill_between(df.budget,mean-sd,mean+sd,alpha=.2,label='Mean ± σ')
        ax.set(xlabel='Sensor budget',ylabel=metric.upper());ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3)
        savefig(fig,out/('figures/'+metric+'_by_budget'),c)
