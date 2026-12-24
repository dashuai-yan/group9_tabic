"""E2 / E3 for TabICL v1. Run from the repository root. See slides/C_协作说明.md."""
import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median

import numpy as np
import psutil
import torch
from tabicl import TabICLClassifier
from run_baselines import FIELDS, load_talent, _to_numeric

WEIGHT = 'tabicl-classifier-v1-20250208.ckpt'
SHA = '04c5c1d261c1f782dc9b263990dcfa5152b1949ed8451ad16c010cdafbea07e0'
E2 = ('vehicle', 'segment', 'churn', 'dry_bean_dataset', 'BNG(cmc)')
E3 = E2[:3]
LEVELS = (1, 2, 4, 8, 16, 32)
SWITCH = {'base': {}, 'no_feature': {'feat_shuffle_method':'none'},
          'no_class': {'class_shuffle_method':'none'}, 'no_power': {'norm_methods':['none']}}


def nested(y, seed, cap=32768):
    """Proportional, nested prefixes with at least one example of each class."""
    rng = np.random.default_rng(seed)
    n = min(cap, len(y))
    sizes = sorted({n} | {2**j for j in range(8,16) if 2**j <= n})
    groups = [rng.permutation(np.flatnonzero(y == c)) for c in np.unique(y)]
    counts = np.array([len(g) for g in groups])
    used = np.ones(len(groups), dtype=int)
    if sizes[0] < len(used):
        raise ValueError('too few observations to cover each class')
    order = list(rng.permutation([g[0] for g in groups]))
    for size in sizes:
        target = counts * (size / len(y))
        new = np.maximum(np.floor(target).astype(int), used)
        while new.sum() < size:
            new[np.argmax(np.where(new < counts, target-new, -np.inf))] += 1
        while new.sum() > size:
            new[np.argmax(np.where(new > used, new-target, -np.inf))] -= 1
        add = np.concatenate([g[u:v] for g,u,v in zip(groups,used,new)])
        order.extend(rng.permutation(add))
        used = new
        yield np.array(order, dtype=np.int64)


def jobs(exp, y, seed, cap):
    if exp == 'E2':
        for idx in nested(y, seed, cap):
            yield idx, 32, 'base'
    else:
        idx = np.arange(len(y))
        for e in LEVELS:
            yield idx,e,'base'
        # At E=4, even binary tasks have enough configurations with fixed feature order.
        for e in (4,32):
            for variant in ('no_feature','no_class','no_power'):
                yield idx,e,variant


def shell(*cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure(x, y, xt, yt, seed, e, variant, args):
    cuda = args.device == 'cuda'
    def sync():
        if cuda:
            torch.cuda.synchronize()
    def once():
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = TabICLClassifier(device=args.device, model_path=args.weight,
            checkpoint_version=WEIGHT, allow_auto_download=False, n_estimators=e,
            random_state=seed, batch_size=8, use_amp=cuda, offload_mode='auto',
            **SWITCH[variant])
        sync()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model.fit(x,y)
        sync()
        t1 = time.perf_counter()
        pred = model.predict(xt)
        sync()
        t2 = time.perf_counter()
        mem = torch.cuda.max_memory_allocated()/2**20 if cuda else None
        actual = sum(map(len,model.ensemble_generator_.ensemble_configs_.values()))
        if (variant=='base' or e==4) and actual!=e:
            raise ValueError(f'actual ensemble size {actual} differs from {e}')
        return [round(t1-t0,6),round(t2-t1,6),mem,float(np.mean(pred==yt)),actual]
    if args.timing:
        once()
    raw=[once() for _ in range(3 if args.timing else 1)]
    return dict(fit_time=median(v[0] for v in raw), predict_time=median(v[1] for v in raw),
                peak_mem=median(v[2] for v in raw) if cuda else '',
                accuracy=raw[0][3],status='success'),raw


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--exp',nargs='+',choices=['E2','E3'],default=['E3','E2'])
    ap.add_argument('--datasets',nargs='+',choices=E2)
    ap.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    ap.add_argument('--cap',type=int,choices=[16384,32768],default=32768)
    ap.add_argument('--source',choices=['talent'],default='talent')
    ap.add_argument('--talent-dir',type=Path,default=Path('data/benchmark_dataset'))
    ap.add_argument('--weight',type=Path,default=Path('models')/WEIGHT)
    ap.add_argument('--out',type=Path,default=Path('results/c_local'))
    ap.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    ap.add_argument('--timing',action='store_true',help='one warm-up and three timed repeats per job')
    args=ap.parse_args()
    if version('tabicl')!='2.2.1' or sha(args.weight)!=SHA:
        raise RuntimeError('Use tabicl==2.2.1 and the verified February 2025 v1 checkpoint.')
    cuda=args.device=='cuda'
    if cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. CPU requires explicit --device cpu.')
    torch.set_num_threads(4)
    commit=shell('git','rev-parse','--short','HEAD')
    if shell('git','status','--porcelain','--','scripts/run_c.py','scripts/run_baselines.py'):
        commit+='+worktree'
    machine=platform.node()+'|'+(torch.cuda.get_device_name(0) if cuda else 'cpu')
    meta=dict(machine=machine,system=platform.platform(),cpu=platform.processor(),
              ram_GiB=round(psutil.virtual_memory().total/2**30,1),python=platform.python_version(),
              versions={p:version(p) for p in ('tabicl','torch','numpy','pandas','scipy','scikit-learn','psutil')},
              cuda=torch.version.cuda,driver=shell('nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'),
              mode='warm1_median3' if args.timing else 'single_local',sha256=SHA,cap=args.cap,
              code={p:sha(Path(__file__).with_name(p)) for p in ('run_c.py','run_baselines.py')},
              threads=4,batch_size=8,use_amp=cuda,offload_mode='auto',hash_seed=os.getenv('PYTHONHASHSEED'))
    args.out.mkdir(exist_ok=True,parents=True)
    env=args.out/'environment.json'
    if env.exists() and json.loads(env.read_text('utf-8'))!=meta:
        raise ValueError('Environment or timing mode changed. Select a fresh --out directory.')
    env.write_text(json.dumps(meta,indent=2,ensure_ascii=False),'utf-8')
    for exp in args.exp:
        file=args.out/f'{exp}.csv'
        done=set()
        if file.exists():
            with file.open(encoding='utf-8',newline='') as f:
                done={r['run_id'] for r in csv.DictReader(f) if r['status']=='success'}
        for name in (E2 if exp=='E2' else E3):
            if args.datasets and name not in args.datasets:
                continue
            _,x,_,xt,y,_,yt,cat=load_talent(args.talent_dir,name)
            x,xt=_to_numeric(x,cat),_to_numeric(xt,cat)
            src=hashlib.sha256(b''.join(arr.tobytes() for arr in (x,y,xt,yt))).hexdigest()[:16]
            for seed in args.seeds:
                for idx,e,variant in jobs(exp,y,seed,args.cap):
                    rid=f'{exp}_{name}_s{seed}_n{len(idx)}_e{e}_{variant}'
                    if rid in done:
                        continue
                    note=dict(variant=variant,E=e,timing=meta['mode'],test=len(yt),data=src,
                              subset=hashlib.sha256(idx.tobytes()).hexdigest()[:16],
                              start=datetime.now().astimezone().isoformat(timespec='seconds'))
                    row=dict(run_id=rid,dataset=name,model='TabICL-v1',seed=seed,n_train=len(idx),
                             n_features=x.shape[1],n_classes=len(np.unique(y)),machine=machine,commit=commit)
                    print(note['start'],rid,flush=True)
                    try:
                        metrics,raw=measure(x[idx],y[idx],xt,yt,seed,e,variant,args)
                        row.update(metrics)
                        note.update(actual=raw[0][-1],trials=raw)
                        done.add(rid)
                    except Exception as err:
                        row['status']=('OOM' if isinstance(err,torch.cuda.OutOfMemoryError) or 'out of memory' in str(err).lower()
                                       else 'timeout' if isinstance(err,TimeoutError) else 'failed')
                        note['error']=repr(err)[:800]
                        print(rid,row['status'],note['error'],flush=True)
                    note['end']=datetime.now().astimezone().isoformat(timespec='seconds')
                    row['notes']=json.dumps(note,ensure_ascii=False,separators=(',',':'))
                    with file.open('a',encoding='utf-8',newline='') as f:
                        w=csv.DictWriter(f,fieldnames=FIELDS)
                        if f.tell()==0:
                            w.writeheader()
                        w.writerow(row)
                    if row['status']!='success':
                        gc.collect()
                        if cuda:
                            torch.cuda.empty_cache()
                    print(row['status'],row.get('accuracy'),row.get('predict_time'),flush=True)

if __name__=='__main__':
    main()
