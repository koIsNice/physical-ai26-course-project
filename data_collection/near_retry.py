"""Targeted, held-out-safe collection for KO. Run from the portable project root."""
from fill_eval_grid import *
from fill_relative_grid import relative_cell,pair_cell
import numpy as np,json,sys,os,subprocess
from math import sin,cos,pi
R=Path('outputs/near-retry-20261216')
D=Path('datasets/local')
BASE=D/'cup-stacking-v19-control10-far-blue-359'
DEST=D/'cup-stacking-v20-control10-near-retry-443'
logs=R/'team/results/SD411/jsonl'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=1),encoding='utf8')
def lines(p):return list(map(json.loads,p.read_text(encoding='utf-8-sig').splitlines()))
def xy(p):return tuple(tuple(p[POSITIONS][k][:2]) for k in CUPS)
def reserve():
    old=Path('outputs/far-blue-335')
    cases=read(old/'plan.json')['reserved']+[r['factors'] for r in read(old/'heldout-far-cases.json')]
    for path in logs.glob('*.jsonl'):
        cases.extend(t['factors'] for t in lines(path) if t.get('factors',{}).get(POSITIONS,{}).get('blue_cup'))
    return list({xy(t):t for t in cases}.values())
def dataset(batch):return D/('cup-stacking-20261216-'+batch)
def attempts():
    for p in sorted(R.glob('*/attempts.jsonl')):
        for v in lines(p)[1:]:
            yield p.parent.name,v
def slots():
    # first 16 balanced across near X and light. Four high-Y trials target ep112-like geometry.
    for i in range(20):yield 'miss',(1+i%4,1) if i<16 else (4,4)
    for x,n in enumerate([13,9,18,16],1):
        for _ in range(n):yield 'clean',(x,1)
    for c in [(1,3),(1,3),(3,4)]:yield 'clean',c
    for c in [(1,4),(2,4),(1,4),(1,4)]:yield 'place',c
    # Slot 8 settled just across the boundary at y=6.430416. Repeat its light bin on a new near start.
    yield 'miss',(1,1)
def plan(batch,kind,n):
    reserved=reserve()
    held=np.array(list(map(xy,reserved)))
    rng=np.random.default_rng(16122026+sum((j+1)*ord(k) for j,k in enumerate(batch)))
    previous=list(attempts())
    starts=starts_from_dataset(BASE)+[v['first_frame_factors'] for _,v in previous if v['accepted']]
    done={v['profile']['priority'] for _,v in previous if v['accepted']}
    cnt=Counter(pair_cell(s) for s in starts)
    bl=Counter((cells_for(s)['blue_cup'],cells_for(s)['rect_light']) for s in starts)
    ll=Counter(cells_for(s)['rect_light'] for s in starts)
    px=Counter(cells_for(s)['pink_cup'] for s in starts)
    profiles=[]
    for i,(k,b) in enumerate(slots()):
        if i in done or k!=kind: continue
        l=CELLS[(i*5+i//4*4)%16] if i<16 else min(CELLS,key=lambda c:(bl[b,c],ll[c],rng.random()))
        if i<16:l=CELLS[4*(i%4)+(i//4+i%4)%4]
        if i==83:l=(1,3)
        for _ in range(400):
            p=min(CELLS,key=lambda c:(cnt[b,c],px[c],rng.random())) if rng.random()<.35 else CELLS[rng.integers(16)]
            if i<16 and i%4 in (1,3):p=(1+i//8,4)
            if 16<=i<20:p=(2+i%3,1)
            if k=='place':p=(4,4)
            if k=='clean' and px[(1,3)]<7 and b[0]<4:p=(1,3)
            a,z=[cell_point(key,c,rng.uniform(.17,.82,2)) for key,c in zip(CUPS,(b,p))]
            if dist(a,z)<.119 or np.linalg.norm(held-[a,z],axis=2).max(axis=1).min()<=.014:continue
            if any(abs((z[q]-a[q])*10-round((z[q]-a[q])*10))<.018 for q in (0,1)):continue
            break
        else:raise ValueError((i,b,p))
        f={POSITIONS:dict(zip(CUPS,[a,z])),LIGHT:{'rect_light':cell_point('rect_light',l,rng.uniform(.1,.9,2))},
           'priority':i,'quota':1,'variant':kind,'stage':'full_stack','collection_feedback':'pick_and_seat'}
        if k=='miss':
            theta=(i%4*2+i//4)%8*pi/4
            prior=sum(r['profile']['priority']==i for _,r in previous)
            if i>=6 and prior==0:
                theta=[pi*.5,-pi*.5,0,pi][i%4]
                radius,dz=(.075,.008) if i%4<2 else (.081,.038)
            else:
                radius,dz=.060,.064
            f['first_grasp_bias_m']=[radius*cos(theta),radius*sin(theta),dz]
        if k=='place':
            dx,dy=[(-.135,-.025),(-.095,-.09),(-.080,-.105),(-.122,.005)][i-79]
            f['misplace_xy_m']=[z[0]+dx,z[1]+dy]
        f['target_cells']=dict(cells_for(f),relative=relative_cell(f))
        profiles.append(f)
        cnt[b,p]+=1;px[p]+=1;bl[b,l]+=1;ll[l]+=1
        if len(profiles)>=n:break
    if not profiles:return
    work=R/(batch+'.json')
    pinned=R/(batch+'-profiles.json')
    assert not work.exists() and not dataset(batch).exists() and not (R/batch).exists()
    write(work,dict(profiles=profiles,reserved=reserved));write(pinned,profiles)
    print(batch,len(profiles),'reserved',len(reserved),flush=True)
    env=dict(os.environ,PAI_JOINT_FILL_REPLAY=str(work.resolve()),PAI_VERIFY_CONTROL_HOTFIX='1',
             PAI_COLLECT_TABLE_RETRY=str(int(kind=='place')),
             PAI_HOTFIX_COLLECTION_EXTRA_STEPS='360',PAI_COLLECT_NAME_ONLY='1',PAI_EMPTY_GRASP_RECOVERY=str(int(kind=='miss')))
    subprocess.run(['pwsh','-NoProfile','-File','run-v7-teacher.ps1','-Stage','collect','-PinnedProfiles',str(pinned),
                    '-RunDirectory',str(R/batch),'-TeacherDataset',dataset(batch).name],env=env,check=True)
    rows=lines(R/batch/'attempts.jsonl')[1:]
    print(batch,sum(r['accepted'] for r in rows),'of',len(rows),flush=True)
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        batch,k,n=cmd.split(':')
        if k=='wait':
            import time
            for _ in range(180):
                if (R/(batch+'.stdout')).read_text().strip().endswith('of '+n):break
                if (R/(batch+'.stderr')).stat().st_size:raise RuntimeError('Pilot failed')
                time.sleep(8)
            else:raise TimeoutError(batch)
            continue
        plan(batch,k,int(n))
