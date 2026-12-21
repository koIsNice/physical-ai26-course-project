"""Issue individual finite keyboard pulses through the course FrankaKeyboard inbox."""
from ring22 import *
from ring22 import DEST as PREV
import time,re
K=R/'keyboard'
OUT=D/'cup-stacking-v23-control10-keyboard-755'
def zone(y):
    return 0 if 15<=y<17 else 1 if 17<=y<19 else 2 if 19<=y<=20 else -1
def new_profile(i,t):
    rng=np.random.default_rng(231000+i+100*t)
    z=i%3
    h=[(.152,.1645),(.171,.185),(.190,.195)][z]
    held=np.array([xy(v) for v in reserved()])
    for _ in range(500):
        x=rng.uniform(8.85,8.994) if t<3 else rng.uniform(8.91,8.985)
        y=rng.uniform(6.405,6.533)
        px=rng.uniform(8.993,9.083) if t<2 else rng.uniform(8.995,9.030)
        py=6.48+rng.uniform(*h)
        a=np.array([[x,y],[px,py]])
        if np.linalg.norm(a[1]-a[0])<.137 or np.linalg.norm(held-a,axis=2).max(axis=1).min()<.022:continue
        break
    else:raise RuntimeError('no start')
    cell=CELLS[(i*7+4)%16]
    l=[1000,2000]+(np.array(cell)-1+rng.uniform(.06,.94,2))*[2750,1500]
    return {POSITIONS:dict(zip(CUPS,a.tolist())),LIGHT:{'rect_light':l.tolist()},'variant':'ring22','keyboard23':True,'slot':i,'attempt':t}
class Fail(Exception):pass
def play(b,slot,t):
    if os.getenv("OMNI_KIT_ACCEPT_EULA") != "YES":
        raise RuntimeError("Review the NVIDIA license before running unattended capture.")
    profile=new_profile(slot,t);cfg=K/(b+'.json');write(cfg,profile)
    out=K/(b+'.out')
    with out.open('xb') as log,(K/(b+'.err')).open('xb') as err:
        proc=subprocess.Popen(['pwsh','-NoProfile','-File','run.ps1','-KeyboardGridProfile',str(cfg)],stdout=log,stderr=err)
        for _ in range(500):
            q=out.read_text(errors='replace').splitlines()
            if len(q)>=3 and q[2].startswith('Background keyboard input'):break
            if proc.poll()!=None:raise RuntimeError('startup')
            time.sleep(.2)
        poses,box=[Path(line.split(': ',1)[1]) for line in q[1:3]]
        def key(k,n=1):
            nonlocal r
            ident=time.time_ns()//1000
            tmp=box.with_suffix('.tmp')
            write(tmp,dict(id=ident,key=k,steps=int(n)));tmp.replace(box)
            if k in ['N','STOP']:return
            for _ in range(900):
                time.sleep(.15)
                if proc.poll()!=None:raise RuntimeError('teleop exited')
                try:v=lines(poses)[-1]
                except (OSError,ValueError,IndexError):continue
                if v['command']==ident and v['settle_remaining']==0:
                    r=v
                    print(b,k,n,r['step'],*[np.round(r[name],4).tolist() for name in ('hand','blue_cup','pink_cup')],round(r['gap'],4),r['stable_released_frames'],flush=True)
                    if r['step']>1200:raise Fail('time')
                    return
            raise RuntimeError('no telemetry')
        def pos(name):return np.array(r[name])
        def delta():return pos('blue_cup')-pos('pink_cup')
        def aim(axis,distance):
            mm=abs(distance)*1000
            n=max(1,round(mm/(3.9 if mm<36 else 3.3 if mm<80 else 2.55)))
            key(['DA','SW','KJ'][axis][int(distance>0)],min(n,95))
        def check(ok,msg):
            if not ok:raise Fail(msg)
        r={}
        try:
            key('B',10);key('K',60)
            aim(1,pos('blue_cup')[1]-pos('hand')[1])
            aim(0,pos('blue_cup')[0]-pos('hand')[0])
            for _ in range(2):
                d=pos('blue_cup')-pos('hand');ax=np.argmax(abs(d[:2]))
                if abs(d[ax])<.005:break
                aim(ax,d[ax])
            key('K',72)
            for _ in range(8):
                d=pos('blue_cup')+[0,0,.083]-pos('hand')
                ax=np.argmax(abs(d[:2]))
                if abs(d[ax])>.005:aim(ax,d[ax])
                elif abs(d[2])>.004:aim(2,d[2])
                else:break
            check(max(abs(pos('blue_cup')+[0,0,.083]-pos('hand')))<.007,'pick')
            key('M',15);check(.034<r['gap']<.068,'empty')
            key('J',81);check(pos('blue_cup')[2]>1.09,'lift')
            if abs(delta()[0])>.004:aim(0,-delta()[0])
            if delta()[2]<.136:aim(2,.145-delta()[2])
            aim(1,-delta()[1])
            for _ in range(10):
                d=delta();ax=np.argmax(abs(d[:2]))
                check(.033<r['gap']<.069 and d[2]>.077,'lost')
                if abs(d[ax])>.006:aim(ax,-d[ax])
                elif d[2]>.100:aim(2,.095-d[2])
                elif d[2]<.089:aim(2,.094-d[2])
                else:break
            check(max(abs(delta()[:2]))<.010 and .088<delta()[2]<.104,'align')
            key('C',35);key('J',35)
            check(r['stable_released_frames']>=30 and pos('hand')[2]-pos('blue_cup')[2]>=.12,'release')
            key('N')
        except Fail as e:
            print('SKIP',b,str(e),flush=True);key('STOP');proc.wait(timeout=120);return False
        proc.wait(timeout=150)
        if 'Recorded 1 successful' not in out.read_text(errors='replace'):raise RuntimeError('save failed')
        subprocess.run([sys.executable,'verify_w3_keyboard.py',b],check=True)
        v=read(K/(b+'-verified.json'))
        assert zone(v['pink_dy_cm'])==slot%3
        print('SUCCESS',b,slot,flush=True)
        return True
def main(n):
    for t in range(7):
        for i in range(23):
            if i==0:continue
            if list(K.glob(f'v23-{i:02}-*-verified.json')):continue
            b=f'v23-{i:02}-{t}'
            if (K/(b+'.out')).exists():continue
            play(b,i,t)
            n-=1
            if not n:return
if __name__=='__main__':main(int(sys.argv[1]))
