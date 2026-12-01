#!/usr/bin/env python3
"""Run matched native DEME/IPC brick cases, retain failures, plot saved results.

Build first with run_brick_sliding.sh, or use --build. Runs are sequential so
solve timings do not include contention from another comparison simulation.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / 'bazel-bin/lib_bin/ptest/brick_sliding_compare'


def capture(command, path, env, cwd=ROOT):
    with path.open('w') as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end='', flush=True)
        return process.wait()


def config(path):
    return dict(line.strip().split('=', 1) for line in path.read_text().splitlines() if '=' in line)


def rows(path):
    with path.open() as stream:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def ideal_sliding(cfg, t):
    """Ideal rigid block in continuous support; excludes gap/preload transients."""
    alpha, gravity = float(cfg['alpha']), float(cfg['gravity'])
    v0, dt = float(cfg['initial_speed']), float(cfg['dt'])
    a = gravity*(math.sin(alpha)-float(cfg['mu_k'])*math.cos(alpha))
    if v0 == 0 and math.tan(alpha) <= float(cfg['mu_s']):
        a = 0
    n = t/dt
    return v0*t + .5*a*dt*dt*n*(n+1)


def same_initial(a, b, *, match_time_grid=True):
    if not (a/'initial_state.csv').exists() or not (b/'initial_state.csv').exists():
        return False
    ca, cb = config(a/'config.txt'), config(b/'config.txt')
    common = ('slope constraint_type steps dt gap E gravity initial_speed mu_s mu_k '
              'integrator material material_damping nu brick_mass slope_density mass_quadrature').split()
    if not match_time_grid:
        common = [k for k in common if k not in ('steps', 'dt')]
    if any(ca.get(k) != cb.get(k) for k in common):
        return False
    x, y = rows(a/'initial_state.csv'), rows(b/'initial_state.csv')
    return (len(x) == len(y) and (a/'elements.csv').read_bytes() == (b/'elements.csv').read_bytes()
            and all(math.isclose(r[k], s[k], rel_tol=2e-12, abs_tol=2e-13)
                    for r, s in zip(x, y) for k in r))


def summarize(root):
    result = []
    for case in sorted(p for p in root.iterdir() if p.is_dir()):
        pair_ok = same_initial(case/'deme', case/'ipc')
        paired = {}
        for backend in ('deme', 'ipc'):
            path = case/backend/'steps.csv'
            paired[backend] = [r for r in rows(path) if r['accepted'] == 1] if path.exists() else []
        common_index = min(len(r) for r in paired.values())-1
        for backend in ('deme', 'ipc'):
            p = case/backend
            if not (p/'status.json').exists():
                continue
            status = json.loads((p/'status.json').read_text())
            process = json.loads((p/'process.json').read_text()) if (p/'process.json').exists() else {}
            history = rows(p/'steps.csv') if (p/'steps.csv').exists() else []
            accepted = [r for r in history if r['accepted'] == 1]
            final = accepted[-1] if accepted else {}
            result.append(dict(case=case.name, backend=backend, matched_initial_state=pair_ok,
                               **status, displacement_mm=1000*final.get('displacement_down', math.nan),
                               velocity_down=final.get('velocity_down', math.nan),
                               min_plane_gap_um=1e6*min((r['reference_plane_gap'] for r in accepted), default=math.nan),
                               min_J=min((r['min_J'] for r in accepted), default=math.nan),
                               retries=int(sum(r['retries'] for r in history)),
                               recorded_solve_seconds=sum(r['solve_seconds'] for r in history),
                               process_wall_seconds=process.get('wall_seconds')))
            # Report accepted time even for an older/external runner that put
            # the attempted time in its exception status.
            result[-1]['time'] = final.get('time', status['time'])
            common = paired[backend][common_index] if common_index >= 0 else {}
            result[-1]['common_time'] = common.get('time', math.nan)
            result[-1]['common_displacement_mm'] = 1000*common.get('displacement_down', math.nan)
    serializable = [{k: None if isinstance(v, float) and not math.isfinite(v) else v
                     for k, v in r.items()} for r in result]
    (root/'summary.json').write_text(json.dumps(serializable, indent=2, allow_nan=False)+'\n')
    if result:
        with (root/'summary.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(serializable)
    for r in result:
        print(f"{r['case']:18s} {r['backend']:4s} complete={r['complete']} "
              f"steps={r['completed_steps']} t={r['time']:.6g} "
              f"s={r['displacement_mm']:.4f} mm reason={r['reason']}")
    return result


def plot(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    for case in sorted(p for p in root.iterdir() if p.is_dir()):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        panels = [('displacement_down', 1000, 'Downhill displacement (mm)'),
                  ('velocity_down', 1, 'Downhill velocity (m/s)'),
                  ('reference_plane_gap', 1e6, 'Gap to initial slope plane (µm)'),
                  ('contact_normal', 1, 'Normal contact force (N)'),
                  ('contact_down', 1, 'Downhill contact force (N)'),
                  ('mechanical_energy', 1, 'KE + elastic + gravity (J)')]
        any_data = False
        for backend, color in [('deme', '#d65b36'), ('ipc', '#2474b5')]:
            p = case/backend
            if not (p/'steps.csv').exists():
                continue
            history = [r for r in rows(p/'steps.csv') if r['accepted'] == 1]
            status = json.loads((p/'status.json').read_text())
            if not history:
                continue
            any_data = True
            label = backend.upper() + ('' if status['complete'] else ' (stopped)')
            for ax, (key, scale, title) in zip(axes.flat, panels):
                # No contact evaluation is performed for the initial CSV row.
                samples = [r for r in history if r['step'] > 0] if key.startswith('contact_') else history
                ax.plot([1000*r['time'] for r in samples], [scale*r[key] for r in samples],
                        color=color, label=label, marker='.' if len(history)<15 else None)
                ax.set(title=title, xlabel='Time (ms)')
                ax.xaxis.set_major_locator(MaxNLocator(5))
                ax.ticklabel_format(axis='y', style='sci', scilimits=(-3, 4))
                ax.grid(alpha=.25)
                ax.legend()
        if any_data:
            cfg_path = case/'ipc/config.txt'
            if case.name != 'freefall' and cfg_path.exists():
                cfg = config(cfg_path)
                if cfg['constraint_type'] == '0' and float(cfg['initial_speed']) >= 0:
                    available = [rows(case/b/'steps.csv') for b in ('deme','ipc') if (case/b/'steps.csv').exists()]
                    longest = max(available, key=len)
                    t = [r['time'] for r in longest if r['accepted'] == 1]
                    axes[0,0].plot([1000*v for v in t], [1000*ideal_sliding(cfg,v) for v in t],
                                   '--', color='#777777', label='Ideal block (BE)')
                    axes[0,0].legend()
            fig.suptitle(case.name + ' — matched scene, different contact/solver paths')
            fig.text(.5, .01, 'DEME force: start of step; IPC force: end of step. '
                     'Plane gap is not deformed mesh separation. Contact energy excluded.', ha='center', fontsize=8)
            fig.tight_layout(rect=(0,.035,1,.95))
            fig.savefig(case/'comparison.png', dpi=140)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='output/logs/brick_comparison')
    p.add_argument('--cases', default='freefall,normal,sliding,sticking,deformable')
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--dt', type=float, default=5e-4)
    p.add_argument('--export-interval', type=int, default=0)
    p.add_argument('--build', action='store_true')
    p.add_argument('--plot-only', action='store_true')
    args = p.parse_args()
    if args.steps < 1 or not math.isfinite(args.dt) or args.dt <= 0 or args.export_interval < 0:
        p.error('steps and dt must be positive; export interval must be nonnegative')
    root = (ROOT/args.out).resolve()
    if args.plot_only:
        summarize(root)
        plot(root)
        return 0
    if root.exists() and any(root.iterdir()):
        p.error('choose an empty --out; existing results are never overwritten')
    cases = {
        'freefall': dict(slope='04', gap=.01, mu_s=0, mu_k=0),
        'normal': dict(slope='04', gap=2e-6, mu_s=0, mu_k=0),
        'sliding': dict(slope='04', gap=2e-6, mu_s=.2, mu_k=.2),
        'sticking': dict(slope='01', gap=2e-6, mu_s=.25, mu_k=.2),
        'threshold': dict(slope='03', gap=2e-6, mu_s=.25, mu_k=.2),
        'deformable': dict(slope='04', gap=2e-6, mu_s=.2, mu_k=.2, constraint_type=1),
    }
    selected = args.cases.split(',')
    if any(k not in cases for k in selected):
        p.error('unknown case; choose '+','.join(cases))
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault('CUDA_PATH', '/usr/local/cuda-12.8')
    env.setdefault('DEME_DATA_PATH', str(ROOT/'third_party/DEM-Engine/src'))
    env.setdefault('DEME_INCLUDE_PATH', str(ROOT/'third_party/DEM-Engine/src'))
    metadata = dict(revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT,text=True).strip(),
                    deme_revision=subprocess.check_output(['git','-C','third_party/DEM-Engine','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()),
                    dt=args.dt, steps=args.steps, cases=selected,
                    environment={k:v for k,v in env.items() if k.startswith(('DEME_', 'CUDA_', 'OMP_'))})
    (root/'manifest.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (root/'source.diff').write_bytes(subprocess.check_output(['git','diff','HEAD'],cwd=ROOT))
    sources = ['scripts/compare_brick_sliding.py','lib_bin/ptest/brick_sliding_compare.cc','lib_bin/ptest/brick_sliding_scene.cc',
               'lib_bin/ptest/brick_sliding_scene.h','lib_src/solvers/SyncedNewton.cu','lib_src/solvers/SyncedNewton.cuh']
    (root/'source_sha256.json').write_text(json.dumps({s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sources},indent=2)+'\n')
    if args.build:
        rc = capture(['bazel','build','-c','opt','//lib_bin/ptest:brick_sliding_compare',
                      '//lib_bin/ptest:brick_sliding','--jobs=6'],root/'build.log',env)
        if rc:
            return rc
    failures = 0
    for name in selected:
        for backend in ('deme','ipc'):
            dest = root/name/backend
            dest.mkdir(parents=True)
            opts = dict(cases[name], steps=args.steps, dt=args.dt, contact=backend, out=str(dest),
                        cor=1, max_retries=0, export_interval=args.export_interval)
            command = [str(BIN)]+[f'--{k}={v}' for k,v in opts.items()]
            (dest/'command.json').write_text(json.dumps(command,indent=2)+'\n')
            start=time.monotonic()
            rc=capture(command,dest/'run.log',env)
            (dest/'process.json').write_text(json.dumps(dict(returncode=rc,wall_seconds=time.monotonic()-start))+'\n')
            if not (dest/'status.json').exists():
                (dest/'status.json').write_text(json.dumps(dict(complete=False,completed_steps=0,time=0,
                    reason=f'process exit {rc}; no solver status'))+'\n')
            status = json.loads((dest/'status.json').read_text())
            if rc != 0 and status['reason'] in ('running', 'initializing'):
                status['complete'] = False
                status['reason'] = f'process exit {rc}; no final solver status'
                (dest/'status.json').write_text(json.dumps(status)+'\n')
            failures += rc != 0 or not status['complete']
        if not same_initial(root/name/'deme',root/name/'ipc'):
            failures += 1
            print('INITIAL STATE MISMATCH:', name, flush=True)
    summarize(root)
    plot(root)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
