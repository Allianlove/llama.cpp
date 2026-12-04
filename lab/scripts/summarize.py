"""把 results/*.csv 聚合成 summary.csv 与 Markdown 表，并对照理论上限。

用法：
    python lab/scripts/summarize.py --results lab/results --bw 36
"""
import argparse
import csv
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def load_rows(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, '*.csv'))):
        if os.path.basename(path) == 'summary.csv':
            continue
        with open(path, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                r['_file'] = os.path.basename(path)
                rows.append(r)
    return rows


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(ROOT, 'lab', 'results'))
    ap.add_argument('--models', default=os.path.join(ROOT, 'lab', 'configs', 'models.json'))
    ap.add_argument('--bw', type=float, default=36.0, help='标定的有效带宽 GB/s')
    args = ap.parse_args()

    reg = {m['id']: m for m in json.load(open(args.models, encoding='utf-8'))['models']}
    rows = load_rows(args.results)
    if not rows:
        print('没有找到结果 CSV，先跑 bench_matrix.py')
        return 1

    for r in rows:
        bits = reg.get(r['model_id'], {}).get('bits_per_weight')
        size = reg.get(r['model_id'], {}).get('size_mb')
        r['weight_gb'] = round(size / 1024.0, 2) if size else ''
        if bits and size:
            r['upper_ts'] = round(args.bw / (size / 1024.0), 1)
        else:
            r['upper_ts'] = ''
        tg = to_float(r.get('tg_ts'))
        if tg and r['upper_ts']:
            r['eta'] = round(tg / r['upper_ts'], 2)
        else:
            r['eta'] = ''

    out = os.path.join(args.results, 'summary.csv')
    fields = ['exp', 'model_id', 'quant', 'weights_gb', 'threads', 'ctx', 'kv',
              'gpu_layers', 'batch', 'pp_ts', 'tg_ts', 'upper_ts', 'eta',
              'peak_rss_mb', 'status']
    with open(out, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({'exp': r.get('exp', ''), 'model_id': r.get('model_id', ''),
                        'quant': r.get('quant', ''), 'weights_gb': r.get('weight_gb', ''),
                        'threads': r.get('threads', ''), 'ctx': r.get('ctx', ''),
                        'kv': r.get('kv', ''), 'gpu_layers': r.get('gpu_layers', ''),
                        'batch': r.get('batch', ''), 'pp_ts': r.get('pp_ts', ''),
                        'tg_ts': r.get('tg_ts', ''), 'upper_ts': r.get('upper_ts', ''),
                        'eta': r.get('eta', ''), 'peak_rss_mb': r.get('peak_rss_mb', ''),
                        'status': r.get('status', '')})
    print('written:', out, '(%d rows)' % len(rows))

    md = os.path.join(args.results, 'summary.md')
    with open(md, 'w', encoding='utf-8') as f:
        f.write('| 实验 | 模型 | 量化 | 线程 | 上下文 | KV | tg/(token·s⁻¹) | 上限 | η | 峰值内存/MiB |\n')
        f.write('|---|---|---|---|---|---|---|---|---|---|\n')
        for r in rows:
            f.write('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n' % (
                r.get('exp', ''), r.get('model_id', ''), r.get('quant', ''),
                r.get('threads', ''), r.get('ctx', ''), r.get('kv', ''),
                r.get('tg_ts', ''), r.get('upper_ts', ''), r.get('eta', ''),
                r.get('peak_rss_mb', '')))
    print('written:', md)
    return 0


if __name__ == '__main__':
    sys.exit(main())
