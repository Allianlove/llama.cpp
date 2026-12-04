"""采集执行环境快照，输出 JSON 供资料仓库归档。

用法：
    python lab/bench/collect_env.py --out lab/results/env.json
"""
import argparse
import json
import os
import platform
import subprocess
import sys


def _run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             encoding='utf-8', errors='replace', timeout=20)
        return out.stdout.strip() or out.stderr.strip()
    except Exception as exc:  # 环境不完整时不影响整体快照
        return 'unavailable: %s' % exc


def cpu_info():
    if sys.platform == 'win32':
        try:
            import psutil
            name = _run(['powershell', '-NoProfile', '-Command',
                         '(Get-CimInstance Win32_Processor).Name'])
            phys = psutil.cpu_count(logical=False)
            logi = psutil.cpu_count(logical=True)
            return {'name': name, 'physical_cores': phys, 'logical_cores': logi}
        except Exception:
            pass
    return {'name': platform.processor(),
            'physical_cores': os.cpu_count(), 'logical_cores': os.cpu_count()}


def memory_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except Exception:
        return None


def gpu_info():
    txt = _run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
                '--format=csv,noheader'])
    rows = []
    for line in txt.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) >= 3:
            rows.append({'name': parts[0], 'memory': parts[1], 'driver': parts[2]})
    return rows


def llamacpp_build():
    for exe in ('llama-bench.exe', 'llama-bench'):
        for root in ('.', 'build', 'build/bin', 'build/bin/Release'):
            p = os.path.join(root, exe)
            if os.path.isfile(p):
                return {'path': p, 'version': _run([p, '--version'])}
    return {'path': None, 'version': None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='lab/results/env.json')
    ap.add_argument('--git-commit', default=None)
    args = ap.parse_args()

    import numpy
    snap = {
        'captured_at': __import__('datetime').datetime.now().isoformat(timespec='seconds'),
        'platform': platform.platform(),
        'machine': platform.machine(),
        'python': sys.version.split()[0],
        'numpy': numpy.__version__,
        'cpu': cpu_info(),
        'memory_gb': memory_gb(),
        'gpu': gpu_info(),
        'llamacpp': llamacpp_build(),
        'git_commit': args.git_commit,
    }
    try:
        import matplotlib
        snap['matplotlib'] = matplotlib.__version__
    except Exception:
        pass

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(snap, f, ensure_ascii=False, indent=2)
    print('written:', args.out)


if __name__ == '__main__':
    main()
