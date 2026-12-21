"""W3 training only. Independent square bounds around the two cup origins."""
from ring21 import read,write,lines,xy,reserved,DEST as BASE,D,CENTER,POSITIONS,CUPS,LIGHT,CELLS
import os,sys,subprocess,numpy as np
from pathlib import Path
from collections import Counter
R=Path('outputs/ring-20261218')
DEST=D/'cup-stacking-v22-control10-ring-731'
def dataset(b):return D/('cup-stacking-ring22-'+b)
def attempts():
    for path in sorted(R.glob('b*/attempts.jsonl')):
        for v in lines(path)[1:]:yield path.parent.name,v
def slots():
    a=['Afar']*20+['Aleft']*16+['Aright']*12+['Anear']*8+['Adiag']*8
    b=['B'+k for k in ['left','right','near','far'] for i in range(12)]
    c=['Cswap']*16+['Cnormal']*16+['Cextra']*16
    pool=a+b+c
    first=['Afar','Bfar','Cswap','Aleft','Bnear','Aright','Cnormal','Adiag','Bright','Cextra']
    for k in first:pool.remove(k)
    np.random.default_rng(888).shuffle(pool)
    return first+pool
def describe(a):
    d=a-CENTER
    outside=np.abs(d)>.13
    j,k=outside.any(axis=1)
    if j and k:return 'Cswap' if a[0,0]>a[1,0] else 'Cnormal'
    if not (j or k):return 'inner'
    c=int(k)
    if outside[c].all():return 'AB'[c]+'diag'
    axis=int(outside[c,1])
    return 'AB'[c]+[['left','right'],['near','far']][axis][int(d[c,axis]>0)]
def lightcell(f):
    v=(np.array(f[LIGHT]['rect_light'])-[1000,2000])/[11000,6000]
    if v.min()<0 or v.max()>1:return None
    return tuple(np.minimum((4*v).astype(int)+1,4).tolist())
def live(p,f,held):
    a=np.array(xy(f));d=a-CENTER
    return (describe(a)==p['kind'].replace('Cextra','Cnormal') and np.abs(d).max()<=.20 and
        np.linalg.norm(a[0]-a[1])>=.11 and lightcell(f)==tuple(p['target_cells']['rect_light']) and
        np.linalg.norm(np.array([xy(t) for t in held])-a,axis=2).max(axis=1).min()>.012)
def plan(batch,n):
    R.mkdir(exist_ok=True,parents=True)
    earlier=list(attempts())
    done={r['profile']['priority'] for _,r in earlier if r['accepted']}
    tries=Counter(r['profile']['priority'] for _,r in earlier)
    ids=sorted((i for i in range(160) if i not in done),key=lambda i:(tries[i],i))[:n]
    if not ids:return False
    held=reserved()
    existing=np.array([xy(f) for f in held]+[xy(r['first_frame_factors']) for _,r in earlier if r['first_frame_factors']])
    rng=np.random.default_rng(1218000+int(batch[1:]))
    profiles=[]
    for i in ids:
        k=slots()[i]; tr=tries[i]
        light=CELLS[(i*7+2)%16]
        for retry in range(2500):
            def outer():
                return rng.uniform(.139,.156) if tr>=3 else rng.uniform(.139,.193) if tr or i%5==2 else rng.uniform(.151,.193)
            d=rng.uniform(-.112,.112,(2,2))
            if k.startswith('C'):
                if k=='Cswap':
                    d[0,0]=outer();d[1,0]=-outer()
                else:
                    u,v=[(1,3),(0,1),(3,2),(2,3),(1,1),(3,3),(0,3),(3,1)][(i+tr+retry)%8]
                    for j,side in enumerate([u,v]):
                        d[j,side//2]=outer()*(1 if side%2 else -1)
                    if k=='Cextra' and tr<2:d[rng.integers(2),1]=outer()
                    if tr>=3:
                        d[:,1]=[-outer(),-outer()]
                        d[:,0]=rng.uniform(-.045,.045,2)
            else:
                j=int(k[0]=='B')
                if k[1:]=='diag':
                    d[j]=[rng.choice([-1,1])*outer(),rng.choice([-1,1])*outer()]
                else:
                    axis,sign={'left':(0,-1),'right':(0,1),'near':(1,-1),'far':(1,1)}[k[1:]]
                    d[j,axis]=sign*outer()
                    if sign==1 and axis==1 and tr:d[j,0]=rng.uniform(.04,.11)*(1 if not j else -1)
                    if k=='Bfar' and tr>=2:
                        d[1]=[-rng.uniform(.062,.105),rng.uniform(.137,.152)]
                        d[0]=[rng.uniform(.011,.09),rng.uniform(-.047,.004)]
                    if k in ('Aright','Bleft') and i%2==0 and retry<60:
                        d[1-j,0]=rng.uniform(.085,.12)*(1 if j else -1)
            a=CENTER+d
            if describe(a)!=k.replace('Cextra','Cnormal') or np.linalg.norm(a[0]-a[1])<.127:continue
            if tr>=2 and retry<150 and np.linalg.norm(a[0]-a[1])>.285:continue
            if np.linalg.norm(existing-a,axis=2).max(axis=1).min()<=.021:continue
            break
        else:raise ValueError(i)
        existing=np.concatenate((existing,a[None]))
        l=np.array([1000,2000])+(np.array(light)-1+rng.uniform(.005,.995,2))*[2750,1500]
        profiles.append({POSITIONS:dict(zip(CUPS,a.round(6).tolist())),LIGHT:{'rect_light':l.tolist()},
           'priority':i,'quota':1,'variant':'ring22','kind':k,'stage':'full_stack','collection_feedback':'pick_and_seat',
           'target_cells':{'relative':k,'rect_light':light}})
    w=R/(batch+'.json');p=R/(batch+'-profiles.json')
    assert not w.exists() and not (R/batch).exists() and not dataset(batch).exists()
    write(w,dict(profiles=profiles,reserved=held));write(p,profiles)
    env=dict(os.environ,PAI_JOINT_FILL_REPLAY=str(w.resolve()),PAI_VERIFY_CONTROL_HOTFIX='1',
             PAI_HOTFIX_COLLECTION_EXTRA_STEPS='0',PAI_COLLECT_NAME_ONLY='1',PAI_RING22='1')
    print(batch,'start',len(ids),len(held),flush=True)
    subprocess.run(['pwsh','-NoProfile','-File','run-v7-teacher.ps1','-Stage','collect','-PinnedProfiles',str(p),
                    '-RunDirectory',str(R/batch),'-TeacherDataset',dataset(batch).name],env=env,check=True)
    a=lines(R/batch/'attempts.jsonl')[1:]
    print(batch,'saved',sum(r['accepted'] for r in a),'of',len(a),flush=True)
    return True
if __name__=='__main__':
    for b in range(int(sys.argv[1]),int(sys.argv[2])+1):
        if not plan(f'b{b:02}',int(sys.argv[3])):break
