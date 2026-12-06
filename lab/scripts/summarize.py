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
            reader = csv.DictReader(f)
            if 'model_id' not in (reader.fieldnames or []):
                continue
            for r in reader:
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

    cfg = json.load(open(args.models, encoding='utf-8'))
    reg = {m['id']: m for m in cfg['models']}
    arch = cfg.get('program_arch', {})
    rows = load_rows(args.results)
    if not rows:
        print('没有找到结果 CSV，先跑 bench_matrix.py')
        return 1

    for r in rows:
        meta = reg.get(r.get('model_id'), {})
        bits = meta.get('bits_per_weight')
        size = meta.get('size_mb')
        # 每 token 需搬运的字节：权重全量 + 该上下文长度下的 KV 读取
        w_gb = size / 1024.0 / 1024.0 * 1024 / 1024 if size else None  # size_mb -> GB
        w_gb = (size / 1024.0) if size else None
        a = arch.get('%s-%s' % (meta.get('family', ''), meta.get('params', '')), {})
        kv_bytes = 0
        if a:
            kv_bytes = (2 * a['layers'] * a['kv_heads'] * a['head_dim']
                        * (2 if r.get('kv') == 'f16' else 1))
        ctx = to_float(r.get('depth')) or to_float(r.get('ctx')) or 0
        if w_gb:
            per_token_gb = w_gb + ctx * kv_bytes / 1024.0 ** 3
            r['weight_gb'] = round(w_gb, 3)
            r['per_token_mb'] = round(per_token_gb * 1024, 1)
            r['upper_ts'] = round(args.bw / per_token_gb, 1)
        else:
            r['weight_gb'] = ''
            r['per_token_mb'] = ''
            r['upper_ts'] = ''
        tg = to_float(r.get('tg_ts'))
        is_gpu = r.get('exp') == 'E3' or (to_float(r.get('gpu_layers')) or 0) > 0
        if tg and r.get('upper_ts') and not is_gpu:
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
