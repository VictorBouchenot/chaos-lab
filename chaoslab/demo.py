"""Generate illustrative simulations and a small set of held-out replay windows."""
import argparse
import json
from pathlib import Path
import numpy as np
from .data import angles, load_runs, FPS
from .model import Model, endpoints, integrate
from .study import initial_states


def ideal_model():
    g,l1,l2 = 9.81,.25,.1925
    return Model(2*(l1/l2)**2,l1/l2,2*g*l1/l2**2,g/l2)


def first_crossing(distance, t, limit=.1):
    idx = np.flatnonzero(np.asarray(distance)>=limit)
    return float(t[idx[0]]) if len(idx) else None


def build(data, results, output):
    results,output=Path(results),Path(output)
    meta=json.loads((results/'experiment.json').read_text())
    fitted=Model(**meta['parameter_estimates'])
    m=ideal_model(); examples=[]; dt=.00125
    for label, q in [('Grande amplitude',(145,165)),('Petite amplitude',(8,12))]:
        y=np.array([*np.deg2rad(q),0.,0.]); z=y+[np.deg2rad(.1),0,0,0]
        init=np.stack([y,z]); steps=np.arange(0,3201,20); t=steps*dt
        state=integrate(m,init,steps,dt)
        fine=integrate(m,init,steps*2,dt/2)
        tip=endpoints(state[...,:2])[1]
        dist=np.linalg.norm(tip[:,0]-tip[:,1],axis=-1)/1.77
        tip_fine=endpoints(fine[...,:2])[1]
        dist_fine=np.linalg.norm(tip_fine[:,0]-tip_fine[:,1],axis=-1)/1.77
        e=m.energy(state); drift=float(np.max(np.abs((e-e[0])/e[0])))
        examples.append(dict(label=label,initial=q,t=t.tolist(),a=state[:,0,:2].round(7).tolist(),
            b=state[:,1,:2].round(7).tolist(),distance=dist.round(8).tolist(),crossing=first_crossing(dist,t),
            fine_crossing=first_crossing(dist_fine,t),energy_drift=drift,max_tip_step_check=float(np.max(abs(dist-dist_fine)))))
    windows=[]
    runs=load_runs(data)
    for k in meta['test']:
        q=angles(runs[k])
        for seconds in (5,15,30):
            pos=seconds*FPS
            steps=np.arange(0,401,4)
            init=initial_states(q,np.array([pos]))[0]
            observed=q[pos+steps]; predicted=integrate(fitted,init,steps,1/FPS)[:,:2]
            a=endpoints(observed)[1]; b=endpoints(predicted)[1]
            windows.append(dict(label=f'Essai {k} · départ à {seconds} s',run=k,origin=seconds,
                t=(steps/FPS).tolist(),a=observed.round(7).tolist(),b=predicted.round(7).tolist(),
                distance=(np.linalg.norm(a-b,axis=-1)/1.77).round(8).tolist()))
    payload=dict(sensitivity=examples,replay=windows)
    (results/'simulation.json').write_text(json.dumps([{k:v for k,v in x.items() if k not in ('t','a','b','distance')} for x in examples],indent=2)+'\n')
    output.write_text('// Enhanced IBM Double Pendulum Chaotic Dataset (Asseman, Kornuta and Ozcan): selected, downsampled marker windows converted to absolute angles and paired with predictions.\n'
        '// Observed angles in replay[].a are licensed under CDLA-Sharing 1.0; see LICENSE-IBM.pdf and README.md.\n'
        'const DATA='+json.dumps(payload,separators=(',',':'),ensure_ascii=False)+';\n')
    return payload

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',default='data'); parser.add_argument('--results',default='results')
    parser.add_argument('--out',default='docs/data.js'); args=parser.parse_args()
    build(args.data,args.results,args.out)
