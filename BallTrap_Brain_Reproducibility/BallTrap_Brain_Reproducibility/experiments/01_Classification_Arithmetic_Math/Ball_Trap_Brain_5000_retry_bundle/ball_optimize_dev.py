import numpy as np,json,time,math
from pathlib import Path
exec(open('/mnt/data/ball_tune_sweep.py').read().split('# Baseline')[0])
N=8192;R=256;rr=np.random.default_rng(11802)
p=json.loads((P/'Ball_Trap_Brain_fitted_5000_parameters.json').read_text())
d=np.array(p['alphabet_directions'],dtype=np.int64);st=np.array(p['alphabet_start_positions'],dtype=np.int64)
major=int(np.bincount(ya.ravel(),minlength=K).argmax())
def evaluate(d,st):
 it=indexes(xa,d,st,N);o=fit(it,ya,N);vi=indexes(xd,d,st,N);v=np.mean(o[vi]==yd);train=np.mean(o[it]==ya)
 return v,train
t0=time.time();best=(-1,None);sc,tr=evaluate(d,st);best=(sc,(d.copy(),st.copy(),tr))
print('start',sc,tr,flush=True)
trials=4500
for step in range(trials):
 d2=d.copy();s2=st.copy();m=int(rr.integers(0,10));c=int(rr.integers(K))
 if m==0:d2[c]=int(rr.integers(-R,R+1))
 if m==1:d2[c]=int(np.clip(d2[c]+rr.integers(-64,65),-R,R))
 if m==2:d2[c]=int(np.clip(d2[c]+rr.integers(-10,11),-R,R))
 if m==3:d2[c]=int(np.clip(d2[c]+rr.choice([-2,-1,1,2]),-R,R))
 if m==4:s2[c]=int(rr.integers(N))
 if m==5:s2[c]=int((s2[c]+rr.integers(-128,129))%N)
 if m==6:s2[c]=int((s2[c]+rr.integers(-16,17))%N)
 if m==7:s2[c]=int((s2[c]+rr.choice([-2,-1,1,2]))%N)
 if m==8:
  c2=int(rr.integers(K));d2[c],d2[c2]=d2[c2],d2[c]
 if m==9:
  c2=int(rr.integers(K));s2[c],s2[c2]=s2[c2],s2[c]
 v,t=evaluate(d2,s2)
 # greedy dev only with very rare escape
 if v>sc+1e-5 or (v==sc and t>tr+1e-5):d,st,sc,tr=d2,s2,v,t
 if v>best[0]+1e-5:best=(v,(d2.copy(),s2.copy(),t))
 if (step+1)%500==0:
  print(step+1,'score',round(sc,6),'best',round(best[0],6),'tr',round(tr,6),'seconds',round(time.time()-t0,1),flush=True)
  (P/'ball_opt_best_dev.json').write_text(json.dumps({'directions':best[1][0].tolist(),'starts':best[1][1].tolist(),'dev':float(best[0]),'train':float(best[1][2]),'iterations':step+1,'N':N,'range':R}))
# external test not involved in search
b=best[1];o=fit(indexes(x,b[0],b[1],N),y,N);pp=o[indexes(x,b[0],b[1],N)];vv=o[indexes(xv,b[0],b[1],N)]
print('BEST train',np.mean(pp==y),'dev',best[0],'external test',np.mean(vv==yv),'train exact',np.mean(np.all(pp==y,axis=1)),'test exact',np.mean(np.all(vv==yv,axis=1)))
