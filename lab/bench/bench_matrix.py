"""矩阵评测驱动：按配置调用 llama-bench，采集吞吐与峰值内存。

设计要点
--------
1. 计时与解析分离：llama-bench 负责计时，本脚本只解析其 JSON 输出，
   避免把 Python 侧开销算进吞吐。
2. 峰值内存通过子进程外部采样得到，不依赖被测程序自报。
3. 每条记录带配置哈希，重跑时自动跳过已有组合，长跑可断点续跑。

用法
----
    python lab/bench/bench_matrix.py --exp E1
    python lab/bench/bench_matrix.py --exp E4 --dry-run
    python lab/bench/bench_matrix.py --exp E2 --bench-exe build/bin/llama-bench.exe
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import threading
import time

FIELDS = ['exp', 'config_hash', 'model_id', 'params', 'quant', 'threads', 'ctx',
          'kv', 'gpu_layers', 'batch', 'depth', 'pp_ts', 'tg_ts', 'peak_rss_mb',
          'duration_s', 'status', 'cmd']

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


# ------------------------------------------------------------------ 工具
def find_bench(explicit=None):
    if explicit:
        return explicit
    for root in ('.', 'build', 'build/bin', 'build/bin/Release', 'lab'):
        for exe in ('llama-bench.exe', 'llama-bench'):
            p = os.path.join(root, exe)
            if os.path.isfile(p):
                return p
    raise FileNotFoundError('未找到 llama-bench，请先构建或用 --bench-exe 指定路径')


def model_path(models_dir, entry):
    return os.path.join(models_dir, entry['file'])


def cfg_hash(row):
    key = '|'.join(str(row.get(k, '')) for k in
                   ('model_id', 'threads', 'ctx', 'kv', 'gpu_layers', 'batch', 'depth'))
    return hashlib.sha1(key.encode('utf-8')).hexdigest()[:12]


class RssSampler(threading.Thread):
    """定时采样进程树常驻集峰值。"""

    def __init__(self, pid, interval=0.1):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.peak_mb = 0.0
        self._stop_evt = threading.Event()

    def run(self):
        try:
            import psutil
        except ImportError:
            return
        try:
            proc = psutil.Process(self.pid)
        except Exception:
            return
        while not self._stop_evt.is_set():
            try:
                total = proc.memory_info().rss
                for child in proc.children(recursive=True):
                    try:
                        total += child.memory_info().rss
                    except Exception:
                        pass
                self.peak_mb = max(self.peak_mb, total / 1024 ** 2)
            except Exception:
                break
            self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()


# ------------------------------------------------------------------ 解析
def parse_bench_json(stdout):
    """llama-bench -o json 返回数组；不同版本键名不同，这里做兼容。"""
    try:
        data = json.loads(stdout[stdout.index('['):stdout.rindex(']') + 1])
    except Exception:
        return None

    pp = tg = None
    for rec in data:
        ts = rec.get('avg_ts', rec.get('t_s', rec.get('t/s')))
        if ts is None:
            continue
        name = str(rec.get('test', ''))
        if name:
            is_tg = name.startswith('tg')
        else:
            # 新格式无 test 字段，用 n_gen 判别：有生成长度即 tg
            is_tg = int(rec.get('n_gen') or 0) > 0
        if is_tg:
            tg = float(ts)
        else:
            pp = float(ts)
    if pp is None and tg is None:
        return None
    return {'pp_ts': pp, 'tg_ts': tg}


def parse_bench_text(stdout):
    """兜底：解析表格输出 `| pp512 | 123.45 ± 6.78 |`。"""
    pp = tg = None
    for m in re.finditer(r'\|\s*(pp|tg)\s*(\d+)\s*\|\s*([\d.]+)\s*±', stdout):
        kind, _n, val = m.group(1), m.group(2), float(m.group(3))
        if kind == 'pp':
            pp = val
        else:
            tg = val
    return {'pp_ts': pp, 'tg_ts': tg} if (pp or tg) else None


# ------------------------------------------------------------------ 主流程
def build_argv(bench, cfg, entry, models_dir, combo):
    p = cfg['common']['n_prompt']
    n = cfg['common']['n_gen']
    ctx = combo['ctx']
    if ctx and ctx != p + n:
        # llama-bench 无独立上下文参数，用 提示长度 + 生成长度 逼近目标上下文
        p = max(64, ctx - n)
    argv = [bench,
            '-m', model_path(models_dir, entry),
            '-t', str(combo['threads']),
            '-p', str(p),
            '-n', str(n),
            '-r', str(cfg['common']['repetitions']),
            '-ngl', str(combo['gpu_layers']),
            '-o', 'json']
    if combo['kv'] and combo['kv'] != 'f16':
        argv += ['-ctk', combo['kv'], '-ctv', combo['kv']]
    if combo.get('batch'):
        argv += ['-b', str(combo['batch'])]
    depth = combo.get('depth')
    if depth:
        # -d 让生成测试在指定深度的 KV 上解码，才真正测到 KV 读取开销
        argv += ['-d', str(depth)]
    argv += cfg.get('extra_args', [])
    return argv


def run_one(argv, timeout, interval):
    t0 = time.perf_counter()
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding='utf-8', errors='replace')
    sampler = RssSampler(proc.pid, interval)
    sampler.start()
    try:
        out, err = proc.communicate(timeout=timeout)
        status = 'ok' if proc.returncode == 0 else 'exit_%d' % proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        status = 'timeout'
    sampler.stop()
    sampler.join(timeout=2)
    dur = time.perf_counter() - t0
    return out, err, status, dur, sampler.peak_mb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(ROOT, 'lab', 'configs', 'matrix_qwen3.json'))
    ap.add_argument('--models', default=os.path.join(ROOT, 'lab', 'configs', 'models.json'))
    ap.add_argument('--models-dir', default=os.path.join(ROOT, 'lab', 'models'))
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'lab', 'results'))
    ap.add_argument('--raw-dir', default=os.path.join(ROOT, 'lab', 'results', 'raw'))
    ap.add_argument('--exp', required=True, help='E1..E5')
    ap.add_argument('--bench-exe', default=None)
    ap.add_argument('--timeout', type=int, default=3600)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding='utf-8'))
    reg = {m['id']: m for m in json.load(open(args.models, encoding='utf-8'))['models']}
    exp = cfg['experiments'][args.exp]

    bench = None if args.dry_run else find_bench(args.bench_exe)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.raw_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, exp['out'])

    done = set()
    if os.path.isfile(out_csv):
        with open(out_csv, encoding='utf-8') as f:
            done = {r['config_hash'] for r in csv.DictReader(f)}

    grid = list(itertools.product(exp['models'], exp['threads'], exp['ctx'],
                                 exp['kv'], exp['gpu_layers'],
                                 exp.get('batch', [None]),
                                 exp.get('depth', [0])))

    rows = []
    for mid, threads, ctx, kv, ngl, batch, depth in grid:
        entry = reg[mid]
        if not args.dry_run and not os.path.isfile(model_path(args.models_dir, entry)):
            print('[skip] 缺权重：%s' % entry['file'], flush=True)
            continue
        combo = {'threads': threads, 'ctx': ctx, 'kv': kv,
                 'gpu_layers': ngl, 'batch': batch, 'depth': depth}
        row = {'exp': args.exp, 'config_hash': cfg_hash(dict(combo, model_id=mid)),
               'model_id': mid, 'params': entry['params'], 'quant': entry['quant'],
               **combo}
        if row['config_hash'] in done:
            print('[skip] 已完成 %s' % row['config_hash'], flush=True)
            continue

        argv = build_argv(bench or 'llama-bench', cfg, entry, args.models_dir, combo)
        row['cmd'] = ' '.join(argv)
        if args.dry_run:
            print(row['cmd'])
            continue

        print('[run] %s' % row['cmd'], flush=True)
        stdout, stderr, status, dur, rss = run_one(argv, args.timeout,
                                                   cfg['common']['rss_interval_ms'] / 1000.0)
        parsed = parse_bench_json(stdout) or parse_bench_text(stdout) or {}
        row.update({'pp_ts': parsed.get('pp_ts'), 'tg_ts': parsed.get('tg_ts'),
                    'peak_rss_mb': round(rss, 1), 'duration_s': round(dur, 1),
                    'status': status})
        rows.append(row)
        print('      pp=%s tg=%s rss=%.1fMB %s' %
              (row['pp_ts'], row['tg_ts'], rss, status), flush=True)

        raw = os.path.join(args.raw_dir, '%s_%s.json' % (args.exp, row['config_hash']))
        with open(raw, 'w', encoding='utf-8') as f:
            json.dump({'argv': argv, 'stdout': stdout, 'stderr': stderr[-4000:],
                       'row': row}, f, ensure_ascii=False, indent=2)

    if args.dry_run or not rows:
        return 0

    new_file = not os.path.isfile(out_csv)
    with open(out_csv, 'a', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in FIELDS})
    print('appended %d rows -> %s' % (len(rows), out_csv))
    return 0


if __name__ == '__main__':
    sys.exit(main())
