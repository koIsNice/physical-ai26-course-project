from ring22 import *
from audit_ring22 import data,ds,check_merged_release
import re
for b in sys.argv[1:]:
 p=R/'keyboard'
 log=(p/(b+'.out')).read_text(errors='replace')
 root=Path(log.splitlines()[0].split(': ',1)[1])
 ld=ds(root);t=data(root)
 assert ld.num_episodes==1 and 0<len(t)<=1200
 check_merged_release(t,list(ld.meta.episodes))
 for j in [0,len(t)-1]:
    sample=ld[j]
    for k in ['front','wrist']:
        im=sample['observation.images.'+k]
        assert im.shape==(3,480,640) and float(im.std())>.005
 a,z,f=[np.array(t[k].to_pylist()) for k in ['object_position.blue_cup','object_position.pink_cup','observation.state']]
 d=a-z
 ok=(np.abs(d[:,:2]).max(1)<=.02)&(d[:,2]>=.08)&(d[:,2]<=.1)&(f[:,7:].min(1)>=.035)
 rows=lines(Path(log.splitlines()[1].split(': ',1)[1]))
 last=[v for v in rows if v['stable_released_frames']>=30 and v['settle_remaining']==0][-1]
 assert min(last['damping'])==max(last['damping'])==10
 clearance=last['hand'][2]-last['blue_cup'][2]
 assert clearance>=.12 and 'Strict keyboard save:' in log
 rec=dict(dataset=root.name,source='background FrankaKeyboard',frames=len(t),blue=a[0].tolist(),pink=z[0].tolist(),pink_dy_cm=100*(z[0,1]-6.48),light=t['lighting.rect_light'][0].as_py(),final_offset_mm=(1000*d[-1]).tolist(),stable=int(np.argmax(np.r_[~ok[::-1],True])),clearance_cm=100*clearance,steps=last['step'],keys=re.findall(r'Background key \d+: (\w) \((\d+) steps\)',log))
 write(p/(b+'-verified.json'),rec)
 print({k:v for k,v in rec.items() if k!='keys'})
