"""Verify each ring subset and the merged LeRobot data before publication."""
from ring22 import *
from audit_near_retry import (data,LeRobotDataset,check_merged_release,check_act_training_batch,
                              merge_sources,record_training_indices)
import torch,shutil
def ds(d):return LeRobotDataset('local/'+d.name,root=d.resolve(),video_backend='pyav')
def audit(batch):
    p=R/batch
    h,*a=lines(p/'attempts.jsonl')
    assert h['reset_rerenders']==5 and h['collection_deadline_steps']==1200 and len(a)==h['pinned_attempts']
    assert all(r['physx_joint_damping']==[10]*9 for r in a)
    saved=[r for r in a if r['accepted']]
    if not saved:return []
    src=dataset(batch);ld=ds(src);t=data(src)
    assert ld.num_episodes==len(saved) and ld.meta.fps==60
    check_merged_release(t,list(ld.meta.episodes))
    held=reserved();out=[]
    for i,(row,meta) in enumerate(zip(saved,ld.meta.episodes,strict=True)):
        lo,hi=meta['dataset_from_index'],meta['dataset_to_index']
        assert hi-lo==row['steps']-5 and row['steps']<=1200
        tb=t.slice(lo,hi-lo)
        assert tb['frame_index'].to_pylist()==list(range(hi-lo))
        assert set(tb['episode_index'].to_pylist())=={i}
        f={POSITIONS:{c:tb['object_position.'+c][0].as_py() for c in CUPS},LIGHT:{'rect_light':tb['lighting.rect_light'][0].as_py()}}
        assert live(row['profile'],f,held)
        for ref in [row['start'],row['profile']]:
            assert np.linalg.norm(np.array(xy(f))-xy(ref),axis=1).max()<.008
            assert np.allclose(f[LIGHT]['rect_light'],ref[LIGHT]['rect_light'],rtol=0,atol=.003)
        for k in (lo,hi-1):
            sample=ld[k]
            assert sample['task']=='pick up the blue cup and place it on the pink cup.'
            for camera in ('front','wrist'):
                u=sample['observation.images.'+camera]
                assert u.shape==(3,480,640) and float(u.std())>.005
        ac=np.array(tb['action'].to_pylist())
        assert ac.shape==(hi-lo,8) and np.isfinite(ac).all()
        cl=ac[:,7]<0
        assert sum(cl & np.r_[True,~cl[:-1]])==1,(batch,i,'multiple closes')
        assert row['completed'] and row['final_stable_frames']>=30 and row['hand_above_blue_cm']>=12
        axy=np.array(xy(f));delta=axy-CENTER
        out.append(dict(source=batch,source_episode=i,slot=row['profile']['priority'],start=f,
          steps=row['steps'],stable=row['final_stable_frames'],clearance_cm=row['hand_above_blue_cm'],
          kind=row['profile']['kind'],swapped=bool(axy[0,0]>axy[1,0]),far=bool((axy[:,1]>6.61).any()),max_cm=float(np.abs(delta).max()*100),
          outside=[c for j,c in enumerate(CUPS) if np.abs(delta[j]).max()>.13],
          min_heldout_max_distance_mm=float(1000*np.linalg.norm(np.array([xy(v) for v in held])-axy,axis=2).max(axis=1).min())))
    write(p/'verified.json',out)
    print('Verified',batch,len(out),'far',sum(e['far'] for e in out),flush=True)
    return out
def merge():
    paths=[BASE.resolve()];entries=[]
    for p in sorted(R.glob('b*/attempts.jsonl')):
        if not any(r['accepted'] for r in lines(p)[1:]):continue
        q=p.parent/'verified.json'
        rows=read(q) if q.exists() else audit(p.parent.name)
        paths.append(dataset(p.parent.name).resolve())
        for e in rows:
            e['episode']=571+len(entries)
            entries.append(e)
    assert sorted(e['slot'] for e in entries)==list(range(160))
    assert Counter(e['kind'] for e in entries)==Counter(slots()) and len({xy(e['start']) for e in entries})==160
    light=Counter(lightcell(e['start']) for e in entries)
    assert len(light)==16 and set(light.values())=={10}
    d=DEST.resolve()
    if not d.exists():merge_sources(paths,d,link_videos=True)
    ld=ds(d);t=data(d)
    assert ld.num_episodes==731 and ld.meta.fps==60
    check_merged_release(t,list(ld.meta.episodes))
    n=0
    for path in paths:
        src=ds(path);raw=data(path)
        for key in raw.column_names:
            if key not in ['index','task_index','episode_index']:
                part=t[key].slice(n,len(raw))
                assert raw[key].equals(part) or raw[key].to_pylist()==part.to_pylist()
        for meta in src.meta.episodes:
            for j in [meta['dataset_from_index'],meta['dataset_to_index']-1]:
                a,b=src[j],ld[n+j]
                assert a['task']==b['task']
                for camera in ('front','wrist'):
                    k='observation.images.'+camera
                    assert torch.equal(a[k],b[k])
        n+=len(raw)
        print(path.name,n,flush=True)
    assert n==len(t)
    idx=read(BASE/'meta/grasp-training-indices.json')
    check_act_training_batch(d,idx['frames'],60)
    record_training_indices(d,0,idx['witnesses'])
    q=d/'meta/grasp-training-indices.json'
    write(q,dict(read(q),dataset=d.name))
    mask=np.load(d/'meta/grasp-detour-mask.npy')
    assert np.array_equal(mask[:idx['frames']],np.load(BASE/'meta/grasp-detour-mask.npy')) and not mask[idx['frames']:].any()
    shutil.copyfile(BASE/'meta/near-retry-episodes.json',d/'meta/near-retry-episodes.json')
    shutil.copyfile(BASE/'meta/ring-episodes.json',d/'meta/ring-episodes.json')
    write(d/'meta/w3-episodes.json',entries)
    write(R/'merged.json',dict(frames=n,eligible=int((~mask).sum()),masked=int(mask.sum()),episodes=731))
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='merge':merge()
        else:audit(b)
