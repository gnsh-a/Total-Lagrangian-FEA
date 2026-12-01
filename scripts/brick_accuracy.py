#!/usr/bin/env python3
"""Sequential DEME parameter isolation and IPC convergence/timing sweep."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

from compare_brick_sliding import ROOT, BIN, capture, rows, same_initial

PHASES = ['elastic', 'contact', 'ccd', 'linear', 'assembly', 'other']


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def run(command, dest, env, cwd=ROOT):
    dump(dest/'command.json', command)
    start = time.monotonic()
    rc = capture(command, dest/'run.log', env, cwd)
    dump(dest/'process.json', dict(returncode=rc, wall_seconds=time.monotonic()-start))
    return rc


def summarize(root):
    report = {'deme': [], 'ipc': []}
    for p in sorted((root/'deme').glob('*')) if (root/'deme').exists() else []:
        status = list(p.glob('output/*/solver_status.csv'))
        trajectory = list(p.glob('output/*/rigid_equiv.csv'))
        if not status or not trajectory:
            report['deme'].append(dict(case=p.name, complete=False, reason='missing solver/trajectory output'))
            continue
        r = rows(status[0])
        with trajectory[0].open() as f:
            motion = list(csv.DictReader(f))
        process = json.loads((p/'process.json').read_text())
        finite = all(math.isfinite(float(x[k])) for x in motion
                     for k in ['com_x','com_y','com_z','vcom_x','vcom_y','vcom_z'])
        accepted = [x for x in r if x['converged'] == 1 and math.isfinite(x['residual'])]
        x0, x1 = motion[0], motion[-1]
        s = -(float(x1['com_x'])-float(x0['com_x']))*math.cos(.25) \
            -(float(x1['com_z'])-float(x0['com_z']))*math.sin(.25)
        report['deme'].append(dict(case=p.name, complete=process['returncode']==0 and finite and len(accepted)==600,
                                  completed_steps=len(accepted), time=float(x1['time']),
                                  displacement_mm=1000*s, finite=finite, **process))
    ipc_root = root/'ipc'
    reference = rows(ipc_root/'strict/steps.csv') if (ipc_root/'strict/steps.csv').exists() else []
    base_phases = rows(ipc_root/'strict/phases.csv') if (ipc_root/'strict/phases.csv').exists() else []
    base_seconds = sum(x['total_seconds'] for x in base_phases)
    for p in sorted(ipc_root.glob('*')) if ipc_root.exists() else []:
        if not (p/'status.json').exists():
            continue
        status = json.loads((p/'status.json').read_text())
        r = rows(p/'steps.csv')
        accepted = [x for x in r if x['accepted']==1]
        phases = rows(p/'phases.csv')
        seconds = sum(x['total_seconds'] for x in phases)
        by_step = {int(x['step']): x for x in reference if x['accepted']==1}
        pairs = [(x,by_step[int(x['step'])]) for x in accepted if int(x['step']) in by_step]
        errors = {k: max((abs(x[k]-y[k]) for x,y in pairs), default=0)
                  for k in ['displacement_down','velocity_down','contact_normal',
                            'contact_down','reference_plane_gap','mechanical_energy']}
        same = same_initial(p, ipc_root/'strict')
        initial, initial_ref = rows(p/'initial_state.csv'), rows(ipc_root/'strict/initial_state.csv')
        initial_delta = {k:max(abs(x[k]-y[k]) for x,y in zip(initial,initial_ref))
                         for k in initial[0]}
        report['ipc'].append(dict(case=p.name, **status, matched_initial_state=same,
            initial_max_abs_delta=initial_delta,
            solver_seconds=seconds, speedup=base_seconds/seconds if seconds else None,
            mean_newton=sum(x['newton'] for x in r[1:])/max(1,len(r)-1),
            mean_outer=sum(x['outer'] for x in r[1:])/max(1,len(r)-1),
            retries=sum(x['retries'] for x in r), min_J=min(x['min_J'] for x in accepted),
            min_gap_um=1e6*min(x['reference_plane_gap'] for x in accepted),
            final_displacement_mm=1000*accepted[-1]['displacement_down'],
            max_errors=errors,
            phase_seconds={k:sum(x[k+'_seconds'] for x in phases) for k in PHASES},
            symbolic_analyses=sum(x['symbolic_analyses'] for x in phases)))
    dump(root/'summary.json', report)
    dump(root/'analysis_source_sha256.json',
         {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
          for name in ['scripts/brick_accuracy.py','scripts/compare_brick_sliding.py']})
    print(json.dumps(report, indent=2), flush=True)
    if report['ipc']:
        plot(root,report['ipc'])
    return report


def plot(root, cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,2,figsize=(12,8))
    labels = [x['case'] for x in cases]
    axes[0,0].bar(labels,[x['speedup'] for x in cases])
    axes[0,0].set(title='Speed relative to strict convergence', ylabel='Speedup')
    bottom = [0.]*len(cases)
    for phase in PHASES:
        vals=[x['phase_seconds'][phase] for x in cases]
        axes[0,1].bar(labels,vals,bottom=bottom,label=phase)
        bottom=[x+y for x,y in zip(bottom,vals)]
    axes[0,1].set(title='Measured solver phases',ylabel='Seconds')
    axes[0,1].legend(fontsize=8)
    ref={int(x['step']):x for x in rows(root/'ipc/strict/steps.csv') if x['accepted']==1}
    for c in cases:
        r=[x for x in rows(root/'ipc'/c['case']/'steps.csv') if x['accepted']==1]
        label=c['case']+('' if c['complete'] else ' (failed)')
        axes[1,0].plot([1e3*x['time'] for x in r],[1e3*x['displacement_down'] for x in r],label=label)
        pairs=[(x,ref[int(x['step'])]) for x in r if int(x['step']) in ref]
        axes[1,1].plot([1e3*x['time'] for x,y in pairs],
                       [1e6*(x['displacement_down']-y['displacement_down']) for x,y in pairs],label=label)
    axes[1,0].set(title='Downhill motion',xlabel='Time (ms)',ylabel='Displacement (mm)')
    axes[1,1].set(title='Difference from strict convergence',xlabel='Time (ms)',ylabel='Displacement difference (µm)')
    for ax in axes[1]:
        ax.legend(fontsize=8)
        ax.grid(alpha=.25)
    for ax in axes[0]:
        ax.tick_params(axis='x',rotation=15)
    fig.suptitle('IPC tolerance pilot — same scene, timestep, CCD and material checks')
    fig.tight_layout()
    fig.savefig(root/'ipc_tolerances.png',dpi=150)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True)
    ap.add_argument('--ipc-steps',type=int,default=20)
    ap.add_argument('--only',choices=['all','deme','ipc'],default='all')
    ap.add_argument('--study',choices=['tolerance','timestep'],default='tolerance')
    ap.add_argument('--duration',type=float,default=.3)
    ap.add_argument('--timesteps',default='5e-3,2e-3,1e-3,5e-4')
    ap.add_argument('--mu-s',type=float,default=.25,help='static friction for timestep study')
    ap.add_argument('--plot-only',action='store_true')
    args=ap.parse_args()
    root=(ROOT/args.out).resolve()
    if args.study == 'timestep':
        from brick_timestep import study
        return study(args,root)
    if args.plot_only:
        report=summarize(root)
        return int(any(not x['complete'] or not x['matched_initial_state'] for x in report['ipc']))
    if args.ipc_steps<1:ap.error('ipc-steps must be positive')
    root.mkdir(parents=True,exist_ok=True)
    # The wrapper may already have written build.log/run.log at this root.
    if any((root/k).exists() for k in ['deme','ipc','manifest.json']):
        ap.error('choose a fresh output directory')
    env=dict(os.environ)
    removed={k:env.pop(k) for k in list(env) if k.startswith('DEME_')}
    env.update(CUDA_PATH=env.get('CUDA_PATH','/usr/local/cuda-12.8'),
               DEME_DATA_PATH=str(ROOT/'third_party/DEM-Engine/src'),
               DEME_INCLUDE_PATH=str(ROOT/'third_party/DEM-Engine/src'))
    files=subprocess.check_output(['git','ls-files','-m','-o','--exclude-standard'],cwd=ROOT,text=True).splitlines()
    dump(root/'manifest.json',dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        dirty=bool(files), ipc_steps=args.ipc_steps, sequential=True, removed_deme_environment=removed,
        environment={k:v for k,v in env.items() if k.startswith(('CUDA_','DEME_','OMP_'))},
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files if (ROOT/p).is_file()}))
    if args.only in ('all','deme'):
        for name,damping,cor,mus in [('original',2e4,0,.25),('no_material_damping',0,0,.25),
             ('cor_one',2e4,1,.25),('mu_static_02',2e4,0,.2),('all_modified',0,1,.2)]:
            dest=root/'deme'/name;dest.mkdir(parents=True)
            (dest/'data').symlink_to(ROOT/'data',target_is_directory=True)
            command=[str(ROOT/'bazel-bin/lib_bin/ptest/brick_sliding'),'--slope=04','--constraint_type=0',
                     '--E=1e7','--steps=600','--export_interval=0','--rigid_equiv_csv=rigid_equiv.csv',
                     '--strict_convergence=true',f'--material_damping={damping}',f'--cor={cor}',
                     f'--mu_s={mus}','--mu_k=.2']
            print('RUN DEME',name,flush=True)
            run(command,dest,env,cwd=dest)
    if args.only in ('all','ipc'):
        for name,atol,friction in [('strict',1e-6,1e-5),('force_relaxed',1e-4,1e-5),
                                  ('friction_relaxed',1e-6,1e-3),('both_relaxed',1e-4,1e-3)]:
            dest=root/'ipc'/name;dest.mkdir(parents=True)
            command=[str(BIN),'--contact=ipc','--slope=04','--mu_s=.2','--mu_k=.2',
                     '--dt=.0005','--constraint_tol=1e-8','--rtol=1e-12','--max_retries=0',
                     f'--steps={args.ipc_steps}',f'--atol={atol}',f'--friction_tol={friction}',f'--out={dest}']
            print('RUN IPC',name,flush=True)
            run(command,dest,env)
    report=summarize(root)
    # Parameter-isolation failures are observations, not harness failures.
    return int(any(not x['complete'] or not x['matched_initial_state'] for x in report['ipc']))


if __name__=='__main__':
    raise SystemExit(main())
