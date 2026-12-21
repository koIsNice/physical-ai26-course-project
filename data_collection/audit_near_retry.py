"""Read back all new Parquet, check outcomes, and build a masked LeRobot v3 dataset."""
from near_coverage import *
for key, relative in {"HF_HOME":"kit-local/cache/huggingface","HF_DATASETS_CACHE":"hf-ds",
                      "HF_LEROBOT_HOME":"datasets","TORCH_HOME":"kit-local/cache/torch",
                      "TMP":"temp","TEMP":"temp"}.items():
    os.environ[key]=str(Path(relative).resolve())
os.environ["HF_HUB_OFFLINE"]="1"
from verify_eval_collection import verify
from verify_slip_recovery import audit
from assemble_joint_fill import merge_sources,check_merged_release,check_act_training_batch
from assemble_grasp_recovery import record_training_indices
from lerobot.datasets.lerobot_dataset import LeRobotDataset
def data(d):
    return pq.read_table(d/'data',columns=['episode_index','frame_index','index','observation.state','action',
              'object_position.blue_cup','object_position.pink_cup','lighting.rect_light','task_index']).sort_by('index')
def validate(b):
    p=R/b/'attempts.jsonl'
    header,*rows=lines(p)
    assert header['reset_rerenders']==5 and header['pinned_attempts']==len(rows)
    assert all(row['physx_joint_damping']==[10.0]*9 for row in rows)
    saved=[r for r in rows if r['accepted']]
    if not saved:return []
    kind=saved[0]['profile']['variant']
    d=dataset(b).resolve()
    if kind=='miss':
        qa=audit(d,p.resolve());result=qa['quality']
    else:result=verify(d,p.resolve())
    t=data(d)
    entries=[]
    for i,(r,v) in enumerate(zip(saved,result['episodes'],strict=True)):
        assert v['task'] in ('pick up the blue cup and place it on the pink cup.',
                             'pick up the blue object and place it on the pink object.')
        if b=='m02' and r['profile']['priority']==8:
            assert cells_for(v['start'])['blue_cup']==(1,2)
        else:
            assert cells_for(v['start'])==cells_for(r['profile'])
        tab=t.filter(__import__('pyarrow').compute.equal(t['episode_index'],i))
        state,ac,blue,pink=[np.asarray(tab[k].to_pylist()) for k in ('observation.state','action','object_position.blue_cup','object_position.pink_cup')]
        assert r['steps']-len(ac)==5
        gap=state[:,7:9].sum(1); closed=ac[:,7]<0
        closes=np.flatnonzero(closed & np.r_[True,~closed[:-1]])
        opens=np.flatnonzero(~closed & np.r_[False,closed[:-1]])
        assert len(closes)==len(opens)==(1 if kind=='clean' else 2),(b,i,closes,opens)
        entry=dict(kind=kind,source=d.name,source_episode=i,slot=r['profile']['priority'],frames=len(ac),task=v['task'],
                   close_frames=closes.tolist(),open_frames=opens.tolist(),start=v['start'],stable_frames=v['stable_released_frames'],
                   clearance_cm=r['hand_above_blue_cm'],final_offset_cm=v['final_offset_cm'])
        if kind=='miss':
            ev=qa['accepted_regrasps'][i]
            first=ev['first_recovery_frame'];last=ev['events']['lift_after_regrasp']['step']-6
            assert closes[0]<first<closes[1]<last<opens[1]
            assert abs(int(opens[0])-first)<=2,(first,opens)
            entry.update(offset_frame=first,realigned_frame=last,first_grasp_bias_m=r['profile']['first_grasp_bias_m'],
                         reopened_frame=ev['events']['opened_after_empty_grasp']['step']-6,
                         empty_gap_mm=round(1000*ev['events']['empty_grasp']['finger_gap_m'],3))
        if kind=='place':
            ev=r['place_retry'];a,tb,re,lift=[ev[k]-6 for k in ['lift','table','retry','second_lift']]
            assert closes[0]<a<opens[0]<tb<re<closes[1]<lift<opens[1]
            assert min(blue[a,2],blue[lift,2])>1.048 and min(gap[a],gap[lift])>.031
            assert min(gap[tb:re+1])>.070 and np.max(np.abs(blue[tb:re+1,2]-.9666))<.009
            assert min(np.linalg.norm((blue-pink)[tb:re+1,:2],axis=1))>.099
            entry.update(offset_frame=tb+1,realigned_frame=lift,table_frame=tb,second_approach_frame=re,
                         table_xy_offset_cm=round(100*np.linalg.norm((blue-pink)[tb,:2]),2))
        entries.append(entry)
    write(R/b/'checked.json',entries)
    return entries
def combine():
    import torch
    srcs=[BASE.resolve()]; manifest=[]
    idx=read(BASE/'meta/grasp-training-indices.json')
    witnesses=idx['witnesses'].copy()
    for p in sorted(R.glob('*/attempts.jsonl')):
        b=p.parent.name
        if not any(r['accepted'] for r in lines(p)[1:]):continue
        checked=p.parent/'checked.json'
        entries=read(checked) if checked.exists() else validate(b)
        srcs.append(dataset(b).resolve())
        for e in entries:
            e['episode']=359+len(manifest)
            manifest.append(e)
            if 'offset_frame' in e:
                witnesses.append({k:e[k] for k in ['episode','source','offset_frame','realigned_frame']})
    assert len(manifest)==84 and sorted(e['slot'] for e in manifest)==list(range(84))
    assert len(witnesses)==89
    held=np.array(list(map(xy,reserve())))
    for e in manifest:
        e['min_heldout_max_xy_mm']=round(1000*np.linalg.norm(held-xy(e['start']),axis=2).max(axis=1).min(),3)
        assert e['min_heldout_max_xy_mm']>12
    assert len({xy(e['start']) for e in manifest})==84
    d=DEST.resolve()
    if not d.exists():merge_sources(srcs,d,link_videos=True)
    def ds(path):return LeRobotDataset('local/'+path.name,root=path,video_backend='pyav')
    merged=ds(d)
    assert merged.num_episodes==443 and merged.meta.fps==60
    mt=data(d);check_merged_release(mt,list(merged.meta.episodes))
    check_act_training_batch(d,idx['frames'],60)
    n=0
    for src in srcs:
        raw=data(src)
        for key in raw.column_names:
            if key not in ['index','task_index','episode_index']:
                chunk=mt[key].slice(n,len(raw))
                # Aggregate stores fixed_size_list fields as list. Compare all values exactly.
                if not raw[key].equals(chunk):
                    assert raw[key].to_pylist()==chunk.to_pylist(),(src,key)
        source=ds(src)
        for item in source.meta.episodes:
            for j in (item['dataset_from_index'],item['dataset_to_index']-1):
                a,b=source[j],merged[n+j]
                assert a['task']==b['task']
                for cam in ('front','wrist'):
                    k='observation.images.'+cam
                    assert torch.equal(a[k],b[k]),(src,j,k)
        n+=len(raw)
        print('checked',src.name,n,flush=True)
    assert n==len(mt)
    record_training_indices(d,0,witnesses)
    train=d/'meta/grasp-training-indices.json'
    write(train,dict(read(train),dataset=d.name))
    mask=np.load(d/'meta/grasp-detour-mask.npy')
    assert np.array_equal(mask[:idx['frames']],np.load(BASE/'meta/grasp-detour-mask.npy'))
    write(d/'meta/near-retry-episodes.json',manifest)
    report=read(R/'baseline.json')
    report['v20']=coverage(d)
    report['added']=metrics([e['start'] for e in manifest])
    report['attempts']={k:sum(r['profile']['variant']==k for _,r in attempts()) for k in ('clean','miss','place')}
    assert report['v20']['close_runs']=={'1':418,'2':25}
    assert report['v20']['frame_zero_eligible']['at_least_five']=={k:16 for k in AXES}
    write(R/'coverage.json',report)
    print('Verified',report['v20'])
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='merge':combine()
        else:print('Verified',arg,len(validate(arg)),flush=True)
