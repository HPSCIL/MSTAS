"""Bounded process execution, independent seeds and atomic per-run checkpoints."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import copy,hashlib,json,os,time,traceback,glob
import numpy as np
from threadpoolctl import threadpool_limits
from .sampling import run_one,allocation


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)


def atomic_array(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as f:
        if isinstance(value,dict):np.savez_compressed(f,**value)
        else:np.save(f,value,allow_pickle=False)
    os.replace(temp,path)


def fingerprint(config,files):
    c=copy.deepcopy(config)
    for key in ['runs','workers','threads_per_worker']:c['execution'].pop(key,None)
    c.pop('reporting',None);c.pop('output_dir',None)
    h=hashlib.sha256(json.dumps(c,sort_keys=True).encode())
    for p in sorted(map(Path,files)):
        h.update(str(p.resolve()).encode())
        with p.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def input_files(c):
    d=c['data'];files=[]
    for role in ['daily','monthly']:
        found=glob.glob(d[role]['path'])
        if not found:raise FileNotFoundError(f'No {role} NC input: {d[role]["path"]}; configure data.{role}.path')
        files.extend(found)
    for name in ['candidates','boundary','excluded_boundary']:
        p=d.get(name)
        if not p:continue
        if not Path(p).is_file():raise FileNotFoundError(p)
        files.append(p)
        if Path(p).suffix.lower()=='.shp':
            files.extend(str(q) for q in Path(p).parent.glob(Path(p).stem+'.*') if q.suffix.lower() in ['.dbf','.prj','.shx','.cpg'])
    return sorted(set(files))


def seed_for(base,budget,run_id):
    return int(np.random.SeedSequence([base,budget,run_id]).generate_state(1,dtype=np.uint64)[0])


_context=None
def _init_worker(data,labels,budget,config):
    global _context
    _context=(data,labels,budget,config)


def _work(run_id):
    data,labels,budget,config=_context
    seed=seed_for(config['execution']['seed'],budget,run_id);started=time.perf_counter()
    try:
        with threadpool_limits(limits=config['execution']['threads_per_worker']):
            r=run_one(data,labels,budget,seed,config)
    except Exception as exc:
        r=dict(status='failed',budget=budget,seed=seed,reason=str(exc),error_type=type(exc).__name__,traceback=traceback.format_exc())
    r.update(run_id=run_id,elapsed_s=time.perf_counter()-started)
    return r


def run_budget(data,labels,budget,c,out):
    out=Path(out);runs=out/'runs';runs.mkdir(parents=True,exist_ok=True)
    minimum=c['sampling']['minimum_per_region'];initial=c['sampling']['initial_budget'] or minimum*len(np.unique(labels))
    if budget<initial or budget>=len(labels):raise ValueError(f'Budget {budget} must be >= initial count {initial} and < candidate count {len(labels)}')
    allocation(labels,data['daily'],initial,minimum)
    # Budget-local identity also protects direct library calls outside CLI.
    h=hashlib.sha256(fingerprint(c,[]).encode())
    for name in sorted(data):h.update(name.encode());h.update(np.asarray(data[name]).tobytes())
    h.update(np.asarray(labels).tobytes());h.update(str(budget).encode());identity=h.hexdigest()
    manifest=out/'identity.json'
    if manifest.exists() and json.loads(manifest.read_text())['identity']!=identity:raise ValueError('Run directory contains a different configuration or dataset')
    atomic_json(manifest,dict(identity=identity))
    total=c['execution']['runs'];records={};pending=[]
    for i in range(1,total+1):
        p=runs/f'run_{i:06d}.json'
        if p.exists():
            try:
                r=json.loads(p.read_text(encoding='utf-8'))
                if r['run_id']!=i or r['seed']!=seed_for(c['execution']['seed'],budget,i) or r['status'] not in ['complete','incomplete','failed']:raise ValueError(f'Invalid checkpoint: {p}')
                records[i]=r
            except (json.JSONDecodeError,KeyError) as exc:raise ValueError(f'Corrupt checkpoint: {p}') from exc
        else:pending.append(i)
    def save(r):
        records[r['run_id']]=r;atomic_json(runs/f'run_{r["run_id"]:06d}.json',r)
        if len(records)%max(1,min(50,total//10))==0:print(f'Budget {budget}: {len(records)}/{total} attempts saved',flush=True)
    workers=c['execution']['workers']
    if workers==1:
        _init_worker(data,labels,budget,c)
        for i in pending:save(_work(i))
    elif pending:
        # Limit submitted tasks so large experiments do not enqueue all data repeatedly.
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=_init_worker,initargs=(data,labels,budget,c)) as executor:
            source=iter(pending);futures={}
            def submit():
                try:i=next(source)
                except StopIteration:return
                futures[executor.submit(_work,i)]=i
            for _ in range(workers*2):submit()
            while futures:
                ready,_=wait(futures,return_when=FIRST_COMPLETED)
                for f in ready:
                    futures.pop(f);save(f.result());submit()
    return [records[i] for i in sorted(records)]
