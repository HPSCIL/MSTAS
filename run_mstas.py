"""CLI entry point; all heavy work is guarded for Windows multiprocessing."""
import argparse,json,os,sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description='MSTAS: raw NC to reproducible sensor designs')
    parser.add_argument('--config')
    parser.add_argument('--results',help='Existing experiment directory for --stage report, without original NC files')
    parser.add_argument('--stage',choices=['check','prepare','regionalize','sample','report','all'],default='all')
    parser.add_argument('--runs',type=int,help='Explicit run-count override for smoke tests or extensions; default configuration is 5000')
    parser.add_argument('--workers',type=int)
    args=parser.parse_args()
    if not args.config and not (args.results and args.stage=='report'):parser.error('--config is required unless reporting from --results')
    if args.results and args.stage!='report':parser.error('--results is only supported with --stage report')
    from mstas.config import load_config,validate
    from mstas.runner import input_files,fingerprint,atomic_json,atomic_array,run_budget
    from mstas.data import prepare
    from mstas.regionalization import regionalize
    from mstas.reporting import region_report,budget_report,comparison_report
    from mstas import __version__
    import numpy as np
    import yaml
    import importlib.metadata
    c=load_config(Path(args.results)/'resolved_config.yaml' if args.results else args.config)
    if args.runs is not None:c['execution']['runs']=args.runs
    if args.workers is not None:c['execution']['workers']=args.workers
    validate(c)
    if args.results:
        out=Path(args.results).resolve()
        if not (out/'prepared.npz').is_file():raise FileNotFoundError(f'Prepared data missing in {out}')
        inputs=[];identity=None
    else:
        inputs=input_files(c)
        code=list((Path(__file__).parent/'mstas').glob('*.py'))+[Path(__file__)]
        identity=fingerprint(c,inputs+code)
        out=Path(c['output_dir'])/(c['experiment']+'_'+identity[:12])
    print(f'Experiment: {out}\nRuns per budget: {c["execution"]["runs"]}; workers: {c["execution"]["workers"]}',flush=True)
    if args.stage=='check':
        from mstas.data import load_candidates
        points=load_candidates(c)
        print(f'Input files found: {len(inputs)}; valid candidates: {len(points)}. Use --stage prepare to validate NC contents.')
        return
    out.mkdir(parents=True,exist_ok=True)
    lock=out/'.running.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError(f'Experiment already locked: {lock}. If a previous process crashed, verify it is stopped before removing this lock.')
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        if not args.results:(out/'resolved_config.yaml').write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False),encoding='utf-8')
        packages={}
        for name in ['numpy','scipy','pandas','xarray','netCDF4','pyproj','matplotlib']:
            packages[name]=importlib.metadata.version(name)
        if not args.results:atomic_json(out/'manifest.json',dict(fingerprint=identity,inputs=inputs,version=__version__,python=sys.version,packages=packages))
        prepared=out/'prepared.npz'
        if not prepared.exists():
            if args.stage in ['sample','report']:raise FileNotFoundError('Prepare/regionalize this exact configuration first, or use --stage all')
            print('Preparing daily and monthly NC reference fields...',flush=True);data=prepare(c,out)
        else:
            with np.load(prepared,allow_pickle=False) as stored:data={k:stored[k] for k in stored.files}
            data['grid_spacing']=float(data['grid_spacing'])
        if args.stage=='prepare':return
        label_path=out/'regionalization/labels.npy'
        if not label_path.exists():
            if args.stage=='report':raise FileNotFoundError('Regionalization not available')
            print('Computing connected Ward hierarchy and K scores...',flush=True)
            labels,scores,history=regionalize(data['xy'],data['daily'],data['grid_spacing'],c['regionalization'])
            region_report(data,labels,scores,history,c,out/'regionalization');atomic_array(label_path,labels)
        else:
            labels=np.load(label_path)
            if args.stage in ['regionalize','report']:
                import pandas as pd
                scores=pd.read_csv(label_path.parent/'k_scores.csv').to_dict('records')
                history=pd.read_csv(label_path.parent/'merge_history.csv').to_dict('records')
                region_report(data,labels,scores,history,c,out/'regionalization')
        if args.stage=='regionalize':return
        stats={}
        for budget in c['sampling']['budgets']:
            target=out/f'budget_{budget}'
            if args.stage=='report':
                records=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((target/'runs').glob('run_*.json')) if int(p.stem.split('_')[-1])<=c['execution']['runs']]
                if not records:continue
            else:records=run_budget(data,labels,budget,c,target)
            stats[budget]=budget_report(records,data,labels,c,target)
        comparison_report(stats,c,out/'comparison')
        if args.stage!='report' and stats and not any(s['complete'] for s in stats.values()):
            raise RuntimeError('No completed designs. Inspect per-run reasons before running more attempts.')
        print('Saved results:',out,flush=True)
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    try:main()
    except Exception as exc:
        print(f'MSTAS ERROR: {exc}',file=sys.stderr);sys.exit(1)
