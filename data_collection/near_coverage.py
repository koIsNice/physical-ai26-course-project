"""Recompute coverage from stored frame zero and separate first-anchor availability."""
from near_retry import *
from fill_joint_grid import joint_cell
from math import sqrt
def matrix(count):
    return [[count[x,y] for x in range(1,5)] for y in range(1,5)]
def metrics(starts):
    grid=list(map(cells_for,starts))
    counts={a:Counter(c[a] for c in grid) for a in AXES}
    assert all(None not in freq for freq in counts.values())
    near=[f for f,c in zip(starts,grid) if c['blue_cup'][1]==1]
    return dict(n=len(grid),near=len(near),near_lights=len({cells_for(f)['rect_light'] for f in near}),
                near_x_light=len({(cells_for(f)['blue_cup'][0],cells_for(f)['rect_light']) for f in near}),
                abs_pairs=len(set(map(pair_cell,starts))),joint=len(set(map(joint_cell,starts))),
                abs_pairs_light=len({(pair_cell(f),cells_for(f)['rect_light']) for f in starts}),
                blue_light=len({(c['blue_cup'],c['rect_light']) for c in grid}),
                at_least_five={k:sum(n>=5 for n in v.values()) for k,v in counts.items()},
                **{k:matrix(v) for k,v in counts.items()})
def coverage(d):
    mask=np.load(d/'meta/grasp-detour-mask.npy',allow_pickle=False)
    tasks={r['task_index']:r['__index_level_0__'] for r in pq.read_table(d/'meta/tasks.parquet').to_pylist()}
    rows=pq.read_table(d/'data',filters=[('frame_index','=',0)],columns=['episode_index','index','task_index',
        'object_position.blue_cup','object_position.pink_cup','lighting.rect_light']).sort_by('episode_index').to_pylist()
    starts=[{POSITIONS:{key:r[POSITIONS+'.'+key] for key in CUPS},LIGHT:{'rect_light':r['lighting.rect_light']}} for r in rows]
    active=[f for r,f in zip(rows,starts) if not mask[r['index']]]
    named=[f for r,f in zip(rows,starts) if 'blue cup' in tasks[r['task_index']]]
    frames=pq.read_table(d/'data',columns=['index','episode_index','action']).sort_by('index')
    ep=np.array(frames['episode_index']);cl=np.array(frames['action'].to_pylist())[:,7]<0
    closed=np.flatnonzero(cl & np.r_[True,(~cl[:-1])|(ep[:-1]!=ep[1:])])
    freq=np.bincount(ep[closed],minlength=len(rows))
    return dict(dataset=d.name,frames=len(mask),excluded=int(mask.sum()),eligible=int((~mask).sum()),all=metrics(starts),
                frame_zero_eligible=metrics(active),name_only_subset=metrics(named),close_runs={str(i):int((freq==i).sum()) for i in np.unique(freq)})
def rollouts():
    all_rows=[]; out={}
    for key in ['B120','B121','L105','combined']:
        if key!='combined':
            path=next(logs.glob(key+'*'))
            header,*s=lines(path)
            assert len(s)==150 and header['checkpoint'].endswith('v19c10m-100k')
            all_rows+=s
        else:
            s=all_rows
            assert len(set(xy(r['factors']) for r in s))==450
        def group(q):
            c=Counter();w=Counter()
            for r in q:
                cell=cells_for(r['factors'])['blue_cup']
                c[cell]+=1;w[cell]+=int(r['status']=='succeeded')
            def score(cells):return [sum(w[k] for k in cells),sum(c[k] for k in cells)]
            return dict(near=score([k for k in c if k[1]==1]),other=score([k for k in c if k[1]!=1]),all=score(c),
                        by_row=[score([k for k in c if k[1]==y]) for y in range(1,5)],succeeded=matrix(w),attempted=matrix(c))
        out[key]=dict(source=path.name if key!='combined' else 'B120+B121+L105',seed=header['seed'] if key!='combined' else [2026,7,2027],
                      mixed=group(s),name_subset=group([r for r in s if 'blue cup' in r['instruction']]))
    return out
if __name__=='__main__':
    v=coverage(BASE);r=rollouts()
    write(R/'baseline.json',dict(v19=v,h50=r))
    print(v['all'],v['frame_zero_eligible'],v['close_runs'],r['combined'])
