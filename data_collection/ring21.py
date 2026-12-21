"""Collect held-out-safe control10 demos in a 10–13 cm square annulus."""
from near_retry import read,write,lines,xy,reserve,DEST as BASE,D
from fill_eval_grid import CELLS,cell_point,cells_for,CUPS,POSITIONS,LIGHT
import os,sys,subprocess,numpy as np
from pathlib import Path
from collections import Counter
R=Path('outputs/ring-20261217')
DEST=D/'cup-stacking-v21-control10-ring-571'
CENTER=np.array([[8.9,6.48],[9.1,6.48]])
def reserved():
    held=reserve()
    for p in (R/'team').rglob('*.jsonl'):
        held.extend(v['factors'] for v in lines(p)[1:])
    return list({xy(f):f for f in held}.values())
def live(p,f,held):
    a=np.array(xy(f)); d=a-CENTER
    j,k,s=p['side']
    return (.10 < s*d[j,k] <=.13 and np.abs(d).max()<=.13 and
            bool((a[:,1]>6.58).any())==p['far'] and np.linalg.norm(a[0]-a[1])>=.11 and
            cells_for(f)['rect_light']==tuple(p['target_cells']['rect_light']) and
            np.linalg.norm(np.array([xy(t) for t in held])-a,axis=2).max(axis=1).min()>.012)
def dataset(b):return D/('cup-stacking-ring21-'+b)
def attempts():
    for path in sorted(R.glob('b*/attempts.jsonl')):
        for v in lines(path)[1:]:yield path.parent.name,v
def plan(batch,n):
    earlier=list(attempts())
    done={r['profile']['priority'] for _,r in earlier if r['accepted']}
    ids=[i for i in range(128) if i not in done][:n]
    if not ids:return False
    held=reserved()
    existing=np.array([xy(f) for f in held]+[xy(r['first_frame_factors']) for _,r in earlier if r['accepted']])
    rng=np.random.default_rng(1217000+int(batch[1:]))
    profiles=[]
    for i in ids:
        q=i//2; far=i%2==0; j=(q%2 if far else 1-q%2)
        axis,sign=(1,1) if far else [(0,-1),(0,1),(1,-1)][q//2%3]
        light=CELLS[(q*5+int(not far)*7)%16]
        tier=(q//2+q%2+int(not far))%3
        for retry in range(1000):
            a=CENTER+rng.uniform(-.091,.091,(2,2))
            a[j,axis]=CENTER[j,axis]+sign*(.105+.009*tier+rng.uniform(-.002,.002))
            if int(batch[1:])>=13 and far:
                # Retain the requested outer Y, but reduce carry distance on late retries.
                a[0,0]=rng.uniform(8.905,8.97)
                a[1,0]=rng.uniform(9.016,9.072)
                a[1-j,1]=rng.uniform(6.427,6.518)
            elif q%4 in [2,3] and retry<50:
                z=1-j
                k=(q//4)%2
                direction=(1 if k==0 and z==1 else -1)
                a[z,k]=CENTER[z,k]+direction*rng.uniform(.107,.122)
            if np.linalg.norm(a[0]-a[1])<.124 or np.linalg.norm(existing-a,axis=2).max(axis=1).min()<=.02:continue
            break
        else:raise ValueError(i)
        existing=np.concatenate((existing,a[None]))
        f={POSITIONS:dict(zip(CUPS,a.round(6).tolist())),LIGHT:{'rect_light':cell_point('rect_light',light,rng.uniform(.1,.9,2))},
           'priority':i,'quota':1,'variant':'ring21','stage':'full_stack','collection_feedback':'pick_and_seat',
           'far':far,'side':[j,axis,sign],'target_cells':{'relative':'ring','rect_light':light}}
        profiles.append(f)
    w=R/(batch+'.json');p=R/(batch+'-profiles.json')
    assert not w.exists() and not (R/batch).exists() and not dataset(batch).exists()
    write(w,dict(profiles=profiles,reserved=held));write(p,profiles)
    env=dict(os.environ,PAI_JOINT_FILL_REPLAY=str(w.resolve()),PAI_VERIFY_CONTROL_HOTFIX='1',
             PAI_HOTFIX_COLLECTION_EXTRA_STEPS='0',PAI_COLLECT_NAME_ONLY='1',PAI_RING21='1')
    print(batch,'start',len(ids),len(held),flush=True)
    subprocess.run(['pwsh','-NoProfile','-File','run-v7-teacher.ps1','-Stage','collect','-PinnedProfiles',str(p),
                    '-RunDirectory',str(R/batch),'-TeacherDataset',dataset(batch).name],env=env,check=True)
    a=lines(R/batch/'attempts.jsonl')[1:]
    print(batch,'saved',sum(r['accepted'] for r in a),'of',len(a),flush=True)
    return True
if __name__=='__main__':
    for b in range(int(sys.argv[1]),int(sys.argv[2])+1):
        if not plan(f'b{b:02}',int(sys.argv[3])):break
