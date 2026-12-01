"""IPC timestep study, invoked by run_brick_accuracy.sh --study=timestep."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from compare_brick_sliding import ROOT, BIN, config, rows, same_initial

PHASES = ('elastic', 'contact', 'ccd', 'linear', 'assembly', 'other')
ERROR_KEYS = ('displacement_down', 'velocity_down', 'contact_normal',
              'contact_down', 'reference_plane_gap', 'mechanical_energy')


def summarize(root):
    from brick_accuracy import dump
    manifest=json.loads((root/'manifest.json').read_text())
    cases=manifest['cases']
    reference=min(cases,key=lambda c:c['dt'])
    refdir=root/'ipc'/reference['name']
    refrows=rows(refdir/'steps.csv') if (refdir/'steps.csv').exists() else []
    accepted_ref={int(r['step']):r for r in refrows if r['accepted']==1}
    refstatus=json.loads((refdir/'status.json').read_text()) if (refdir/'status.json').exists() else {}
    refprocess=json.loads((refdir/'process.json').read_text()) if (refdir/'process.json').exists() else {}
    refcomplete=refstatus.get('complete',False) and refprocess.get('returncode')==0
    report=[]
    for case in cases:
        p=root/'ipc'/case['name']
        if not (p/'process.json').exists():
            continue
        process=json.loads((p/'process.json').read_text())
        status=json.loads((p/'status.json').read_text()) if (p/'status.json').exists() else dict(complete=False,completed_steps=0,time=0,reason='no solver status')
        history=rows(p/'steps.csv') if (p/'steps.csv').exists() else []
        accepted=[r for r in history if r['accepted']==1]
        phases=rows(p/'phases.csv') if (p/'phases.csv').exists() else []
        paired=[]
        for sample in accepted:
            ref=accepted_ref.get(round(sample['time']/reference['dt']))
            if ref and math.isclose(sample['time'],ref['time'],rel_tol=0,abs_tol=1e-11):
                paired.append((sample,ref))
        complete=status['complete'] and process['returncode']==0
        status=dict(status,complete=complete)
        if process['returncode'] and status['reason'] in ('initializing','running','completed'):
            status['reason']=f"process exit {process['returncode']}; no successful final status"
        full=complete and refcomplete and math.isclose(status['time'],manifest['duration'],rel_tol=0,abs_tol=1e-11)
        max_errors={k:max((abs(a[k]-b[k]) for a,b in paired),default=None) for k in ERROR_KEYS}
        rms_errors={k:math.sqrt(sum((a[k]-b[k])**2 for a,b in paired)/len(paired)) if paired else None for k in ERROR_KEYS}
        final=accepted[-1] if accepted else {}
        final_ref=accepted_ref.get(round(final.get('time',0)/reference['dt']))
        final_delta=final.get('displacement_down',0)-final_ref['displacement_down'] if full and final_ref else None
        cfg=config(p/'config.txt') if (p/'config.txt').exists() else {}
        alpha=float(cfg.get('alpha',.25))
        acceleration=9.81*(math.sin(alpha)-.2*math.cos(alpha))
        if math.tan(alpha)<=manifest['mu_s']:
            acceleration=0
        ideal=.5*acceleration*manifest['duration']**2
        same=same_initial(p,refdir,match_time_grid=False) if (refdir/'config.txt').exists() else None
        report.append(dict(name=case['name'],dt=case['dt'],requested_steps=case['steps'],
            **status, process_returncode=process['returncode'],wall_seconds=process['wall_seconds'],
            initial_state_matches_reference=same,
            speedup=refprocess['wall_seconds']/process['wall_seconds'] if full else None,
            solver_seconds=sum(r['total_seconds'] for r in phases),
            displacement_mm=1e3*final['displacement_down'] if final else None,
            final_velocity=final.get('velocity_down'),
            final_displacement_difference_mm=1e3*final_delta if final_delta is not None else None,
            final_displacement_difference_percent=100*final_delta/abs(final_ref['displacement_down']) if final_delta is not None and final_ref['displacement_down'] else None,
            ideal_rigid_displacement_mm=1e3*ideal,
            common_samples=len(paired), common_end_time=paired[-1][0]['time'] if paired else None,
            max_errors=max_errors,rms_errors=rms_errors,
            min_J=min((r['min_J'] for r in accepted),default=None),
            min_gap_um=1e6*min((r['reference_plane_gap'] for r in accepted),default=0) if accepted else None,
            retry_count=sum(r['retries'] for r in history),
            mean_newton=sum(r['newton'] for r in history[1:])/max(1,len(history)-1),
            mean_outer=sum(r['outer'] for r in history[1:])/max(1,len(history)-1),
            phase_seconds={k:sum(r[k+'_seconds'] for r in phases) for k in PHASES}))
    dump(root/'summary.json',report)
    scalar=[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in report]
    if scalar:
        with (root/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(scalar[0]));writer.writeheader();writer.writerows(scalar)
    dump(root/'analysis_source_sha256.json',{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
         for p in ('scripts/brick_timestep.py','scripts/compare_brick_sliding.py')})
    for r in report:
        print(r['name'],'complete',r['complete'],'time',r['time'],'wall',round(r['wall_seconds'],2),
              'displacement_mm',r['displacement_mm'],'error_percent',r['final_displacement_difference_percent'],flush=True)
    plot(root,report,reference,accepted_ref)
    return report


def plot(root,report,reference,accepted_ref):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    panels=[('displacement_down',1e3,'Downhill displacement (mm)'),
            ('velocity_down',1,'Downhill velocity (m/s)'),
            ('reference_plane_gap',1e6,'Gap to initial slope plane (µm)'),
            ('contact_normal',1,'Normal contact force (N)')]
    for case in sorted(report,key=lambda c:c['dt']):
        p=root/'ipc'/case['name']/'steps.csv'
        if not p.exists():continue
        data=[r for r in rows(p) if r['accepted']==1]
        label=f"dt={case['dt']:g}"+('' if case['complete'] else ' (failed)')
        for ax,(key,scale,title) in zip(axes.flat,panels):
            samples=[r for r in data if r['step']>0] if key.startswith('contact_') else data
            ax.plot([r['time'] for r in samples],[scale*r[key] for r in samples],label=label)
            ax.set(title=title,xlabel='Time (s)');ax.grid(alpha=.25);ax.legend(fontsize=8)
        pairs=[(r,accepted_ref[round(r['time']/reference['dt'])]) for r in data
               if round(r['time']/reference['dt']) in accepted_ref]
        axes[1,1].plot([r['time'] for r,b in pairs],
                       [1e3*(r['displacement_down']-b['displacement_down']) for r,b in pairs],label=label)
    axes[1,1].set(title='Difference from smallest timestep (mm)',xlabel='Time (s)')
    axes[1,1].legend(fontsize=8);axes[1,1].grid(alpha=.25)
    ordered=sorted(report,key=lambda c:c['dt'])
    axes[1,2].bar([f"{c['dt']:g}"+('' if c['complete'] else '\nfailed') for c in ordered],
                  [c['wall_seconds']/60 for c in ordered])
    axes[1,2].set(title='Total process time',xlabel='Timestep (s)',ylabel='Minutes')
    fig.suptitle('IPC timestep sweep — 0.3 s target, fixed relaxed tolerances, no retries')
    fig.tight_layout();fig.savefig(root/'timestep_comparison.png',dpi=150);plt.close(fig)


def study(args,root):
    from brick_accuracy import dump,run
    if args.plot_only:
        report=summarize(root)
        return int(any(not r['complete'] or not r['initial_state_matches_reference'] for r in report))
    timesteps=[float(v) for v in args.timesteps.split(',')]
    if not math.isfinite(args.duration) or args.duration<=0 or not timesteps or len(set(timesteps))!=len(timesteps):
        raise ValueError('Require positive duration and unique timesteps')
    if not math.isfinite(args.mu_s) or args.mu_s<.2:
        raise ValueError('Require static friction >= kinetic friction .2')
    cases=[]
    for h in timesteps:
        if not math.isfinite(h) or h<=0:raise ValueError('Timesteps must be positive')
        n=round(args.duration/h)
        if n<1 or not math.isclose(n*h,args.duration,rel_tol=0,abs_tol=1e-12):
            raise ValueError('Duration must be an integer number of steps')
        cases.append(dict(name='dt_'+format(h,'.8g').replace('.','p'),dt=h,steps=n))
    smallest=min(timesteps)
    if any(not math.isclose(h/smallest,round(h/smallest),rel_tol=0,abs_tol=1e-10) for h in timesteps):
        raise ValueError('Use timesteps that are integer multiples of the reference step')
    root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').exists() or (root/'ipc').exists():raise ValueError('Choose a fresh output directory')
    env=dict(os.environ)
    removed={k:env.pop(k) for k in list(env) if k.startswith('DEME_')}
    env['CUDA_PATH']=env.get('CUDA_PATH','/usr/local/cuda-12.8')
    files=subprocess.check_output(['git','ls-files','-m','-o','--exclude-standard'],cwd=ROOT,text=True).splitlines()
    dump(root/'manifest.json',dict(study='timestep',duration=args.duration,cases=cases,mu_s=args.mu_s,mu_k=.2,
        atol=1e-4,friction_tol=1e-3,rtol=1e-12,constraint_tol=1e-8,max_retries=0,sequential=True,
        revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files if (ROOT/p).is_file()},
        removed_deme_environment=removed,
        environment={k:v for k,v in env.items() if k.startswith(('CUDA_','OMP_','TBB_'))}))
    for case in cases:
        dest=root/'ipc'/case['name'];dest.mkdir(parents=True)
        cmd=[str(BIN),'--contact=ipc','--slope=04',f'--mu_s={args.mu_s}','--mu_k=.2',
             '--atol=1e-4','--rtol=1e-12','--friction_tol=1e-3','--constraint_tol=1e-8',
             '--max_retries=0',f"--dt={case['dt']}",f"--steps={case['steps']}",f'--out={dest}']
        print('RUN TIMESTEP',case['dt'],'STEPS',case['steps'],flush=True)
        rc=run(cmd,dest,env)
        if not (dest/'status.json').exists():
            dump(dest/'status.json',dict(complete=False,completed_steps=0,time=0,reason=f'process exit {rc}; no status'))
    report=summarize(root)
    return int(any(not r['complete'] or not r['initial_state_matches_reference'] for r in report))
