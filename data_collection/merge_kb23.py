from kb23 import *
from kb23 import PREV as BASE,OUT as DEST,K as R
from audit_ring22 import data,ds,check_merged_release,check_act_training_batch,merge_sources,record_training_indices
from fill_eval_grid import starts_from_dataset
import torch,shutil
def merge():
    paths=[BASE.resolve()]
    records=[read(p) for p in sorted(R.glob('*-verified.json'))]
    assert len(records)==24 and Counter(zone(v['pink_dy_cm']) for v in records)=={0:8,1:8,2:8}
    entries=sorted(records,key=lambda v:v['pink_dy_cm'])
    seen=set(xy(f) for f in starts_from_dataset(BASE))
    for i,v in enumerate(entries):
        path=(D/v['dataset']).resolve()
        paths.append(path)
        v['episode']=731+i
        v['operation']='interactive keyboard commands' if '230320-818' in path.name or '230543-619' in path.name else 'automated keyboard commands with pose feedback'
        f,=starts_from_dataset(path)
        assert xy(f) not in seen
        seen.add(xy(f))
        assert np.allclose(xy(f),np.array([v['blue'],v['pink']])[:,:2],rtol=0,atol=.00001)
        assert v['steps']<=1200 and v['frames']==v['steps']-5 and v['stable']>=30 and v['clearance_cm']>=12
        ac=np.array(data(path)['action'].to_pylist())
        assert np.isfinite(ac).all() and ac.shape==(v['frames'],8)
        c=ac[:,7]<0
        assert (c & np.r_[True,~c[:-1]]).sum()==1
    d=DEST.resolve()
    if not d.exists():merge_sources(paths,d,link_videos=True)
    ld=ds(d);t=data(d)
    assert ld.num_episodes==755 and ld.meta.fps==60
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
    shutil.copyfile(BASE/'meta/w3-episodes.json',d/'meta/w3-episodes.json')
    write(d/'meta/keyboard-far-episodes.json',entries)
    write(R/'merged.json',dict(frames=n,eligible=int((~mask).sum()),masked=int(mask.sum()),episodes=755))

if __name__=='__main__':merge()
