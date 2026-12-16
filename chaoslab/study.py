"""Fit normalized equations on 15 recordings; evaluate rolling origins on six others."""
from dataclasses import asdict
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter, savgol_coeffs
from .data import FPS, TRAIN, TEST, angles, load_runs
from .model import Model, circular_error, endpoints, integrate

HORIZONS = np.array([20,40,100,200,400])
DT = 1/FPS
TAIL = 17


def fit_model(records):
    xs, ys = [], []
    for q in records:
        q = np.unwrap(q, axis=0)
        sl = slice(40,-40,8)
        derivatives = [savgol_filter(q,25,4,deriv=d,delta=DT,axis=0)[sl] for d in (0,1,2)]
        xs.append(np.column_stack(derivatives[:2])); ys.append(derivatives[2])
    x,y = np.vstack(xs), np.vstack(ys)

    def unpack(p):
        b,k,g1,g2,c1,c2 = p
        return Model(k+b*b,b,g1,g2,c1,c2)

    def residual(p):
        return ((unpack(p).rhs(x)[:,2:]-y)/20).ravel()

    result = least_squares(residual,[1.,2.,130.,50.,.08,.03],
        bounds=([.02,.05,0.,0.,0.,0.], [8.,20.,900.,400.,5.,5.]),loss='soft_l1',max_nfev=150)
    if not result.success:
        raise RuntimeError(result.message)
    return unpack(result.x)


def initial_states(q, indices):
    # Unwrap each past window independently: no future frame informs the seed.
    chunks = np.unwrap(q[indices[:,None]+np.arange(1-TAIL,1)],axis=1)
    coef = np.stack([savgol_coeffs(TAIL,3,deriv=d,delta=DT,pos=TAIL-1,use='dot') for d in (0,1)])
    return np.einsum('dw,nwa->nda',coef,chunks).reshape(-1,4)


def evaluate(q, model):
    # Origin times are set by the clock, not by measured error or motion.
    idx = np.arange(80,len(q)-HORIZONS[-1],200)
    x = initial_states(q,idx)
    observed = q[idx[None,:]+HORIZONS[:,None]]
    fit = integrate(model,x,HORIZONS,DT)[...,:2]
    predictions = np.stack([np.broadcast_to(q[idx],observed.shape),
        x[None,:,:2]+HORIZONS[:,None,None]*DT*x[None,:,2:],fit],axis=0)
    errors = np.rad2deg(circular_error(predictions,observed))
    return idx,predictions,observed,errors


def run(input_dir, output_dir, download=False):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    runs = load_runs(input_dir,download)
    q = {n:angles(markers) for n,markers in runs.items()}
    fit = fit_model([q[k] for k in TRAIN]); print(fit,flush=True)
    details = []; per_run=[]; preview=None
    models = ('persistence','constant_velocity','rigid_body')
    for k in TEST:
        idx,preds,obs,err = evaluate(q[k],fit)
        for name,block in zip(models,err):
            for h, signed_pair in zip(HORIZONS,block):
                ae = np.abs(signed_pair)
                per_run.append([k,h/FPS,name,len(idx),*np.mean(ae,axis=0),ae.mean()])
                details.extend((k,i/FPS,h/FPS,name,*pair) for i,pair in zip(idx, signed_pair))
        if preview is None:
            preview = {'run':k,'origin_s':idx[0]/FPS,'observed_deg':np.rad2deg(circular_error(obs[:,0],0)).tolist()}
    per_h = []
    for h in HORIZONS/FPS:
        for name in models:
            rows = [r for r in per_run if r[1:3]==[h,name]]
            scope = np.array([r[-1] for r in rows])
            per_h.append([h,name,len(rows),sum(r[3] for r in rows),scope.mean(),*np.quantile(scope,[0,1])])
    for name,header,rows in [
        ('trial_metrics.csv','run,horizon_s,model,origins,upper_mae_deg,lower_mae_deg,mean_mae_deg',per_run),
        ('forecast_metrics.csv','horizon_s,model,heldout_runs,origins,macro_mae_deg,min_run_mae_deg,max_run_mae_deg',per_h),
        ('forecast_errors.csv','run,origin_s,horizon_s,model,upper_error_deg,lower_error_deg',details)]:
        with (output_dir/name).open('w',newline='') as f:
            w=csv.writer(f); w.writerow(header.split(',')); w.writerows(rows)
    meta = dict(frames=sum(map(len,runs.values())),frames_by_run={k:len(v) for k,v in runs.items()},
        fps=FPS,train=TRAIN,test=TEST,parameter_estimates=asdict(fit),example=preview)
    (output_dir/'experiment.json').write_text(json.dumps(meta,indent=2)+'\n')
    return fit


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',default='data'); cli.add_argument('--out',default='results')
    cli.add_argument('--download',action='store_true')
    args=cli.parse_args(); run(args.data,args.out,args.download)
