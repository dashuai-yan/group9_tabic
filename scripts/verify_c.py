"""Recompute the two slides from the raw CSV using only the standard library."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

TASKS = ['vehicle', 'segment', 'churn', 'dry_bean_dataset', 'BNG(cmc)']
LIMITS = [540, 1478, 3200, 8710, 35388]
LEVELS = [1, 2, 4, 8, 16, 32]
SEEDS = range(3)
OFF = ['no_feature', 'no_class', 'no_power']


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def same(left, right):
    check(math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-8),
          f'Inconsistent numbers: {left} vs {right}')


def verify(path):
    env = json.loads((path / 'environment.json').read_text(encoding='utf-8'))
    repeats = {'warm1_median3': 3, 'single_local': 1}[env['mode']]
    raw = {}
    for exp in ['E2', 'E3']:
        rows = read(path / f'{exp}.csv')
        good = {r['run_id']: r for r in rows if r['status'] == 'success'}
        for key, r in good.items():
            note = json.loads(r['notes'])
            check(r['machine'] == env['machine'] and note['timing'] == env['mode'], key)
            trials = note['trials']
            check(len(trials) == repeats, key)
            for i, metric in enumerate(('fit_time', 'predict_time', 'peak_mem')):
                if r[metric]:
                    same(median(t[i] for t in trials), r[metric])
            same(trials[0][3], r['accuracy'])
            check(all(t[4] == note['actual'] for t in trials), key)
            raw[key] = (float(r['accuracy']), float(r['predict_time']), note)
        print(f'{exp}  {len(good)} unique successes, {len(rows) - len(good)} other rows')
    used = set()

    def get(exp, dataset, seed, n, e, mode='base'):
        key = f'{exp}_{dataset}_s{seed}_n{n}_e{e}_{mode}'
        used.add(key)
        return raw[key]

    curves = {(r['dataset'], int(r['n_train'])): r for r in read(path / 'E2_summary.csv')}
    print('P6  mean accuracy and median predict time')
    for task, size in zip(TASKS, LIMITS):
        nmax = min(size, env['cap'])
        grid = sorted({nmax} | {2**j for j in range(8, 16) if 2**j <= nmax})
        values = []
        for n in grid:
            triples = [get('E2', task, s, n, 32) for s in SEEDS]
            acc, secs = mean(t[0] for t in triples), median(t[1] for t in triples)
            same(acc, curves[task, n]['accuracy'])
            same(secs, curves[task, n]['predict_s'])
            values.append((acc, secs))
        (a, t), (b, u) = values[0], values[-1]
        print(f'  {task:18} 256 -> {nmax:5}   {a:.2%} -> {b:.2%}   {(b-a)*100:+.2f} pp   {t:.2f}s -> {u:.2f}s')

    groups = list(zip(TASKS[:3], LIMITS[:3]))
    def paired(e):
        return [get('E3', task, s, size, e)[0] for task, size in groups for s in SEEDS]

    scan = {int(r['E']): r for r in read(path / 'E3_ensemble.csv')}
    initial = paired(1)
    print('P7  percentage points (pp) vs relative change (%)')
    for e in LEVELS:
        now = paired(e)
        delta = 100 * (mean(now) - mean(initial))
        relative = 100 * mean(a/b - 1 for a, b in zip(now, initial))
        same(mean(now)*100, scan[e]['accuracy_pct'])
        same(delta, scan[e]['delta_pp'])
        same(relative, scan[e]['relative_pct'])
        print(f'  E={e:2}   {mean(now):.4%}   {delta:+.4f} pp   {relative:+.4f}%')

    table = {(int(r['E']), r['variant'], r['dataset']): r for r in read(path / 'E3_ablation.csv')}
    print('P7  ablation, change in pp and effective ensemble size, in vehicle / segment / churn order')
    for e in (4, 32):
        for mode in OFF:
            line = []
            for task, size in groups:
                changes = []
                for s in SEEDS:
                    a, _, ref = get('E3', task, s, size, e)
                    b, _, note = get('E3', task, s, size, e, mode)
                    check(ref['subset'] == note['subset'] and ref['data'] == note['data'], task)
                    same(note['actual'], table[e, mode, task]['actual_E'])
                    changes.append((b-a)*100)
                same(mean(changes), table[e, mode, task]['delta_pp'])
                line.append(f"{mean(changes):+.2f} ({note['actual']})")
            print(f'  E={e:2}  {mode:12}  ' + '   '.join(line))
    check(used == set(raw), 'Unexpected extra run IDs')
    print(f'PASS  {len(used)} configurations, {len(used) * repeats} measured trials')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=Path('results/c_timed'))
    verify(parser.parse_args().dir)
