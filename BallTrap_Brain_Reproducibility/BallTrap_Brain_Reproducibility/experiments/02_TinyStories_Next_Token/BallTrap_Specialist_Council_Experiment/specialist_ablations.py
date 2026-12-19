import sys,csv,json,numpy as np
from pathlib import Path
from balltrap_specialist_council import Council,SPECS,vote,examples,fast_predictions,tokenize,split_data
Z=Council(Path(__file__).resolve().parent/'balltrap_specialist_council.npz',build_physical=False)
st=[tokenize(row['text']) for row in csv.DictReader(open(Path(__file__).resolve().parent/'tiny_stories_val_1k.csv'))]
_,dv,te=split_data(st)
X,y,g=examples(st,te,Z.w2i)
P,S,U=fast_predictions(Z.members,X)
masksets={'3 short context peers':[0,1,2],'+ skip syntax specialist':[0,1,2,3],'+ 15-token specialist':[0,1,2,4],'+ both specialists':[0,1,2,3,4]}
row={}
for name,idx in masksets.items():
 v,_,_=vote([P[i] for i in idx],[S[i] for i in idx],[U[i] for i in idx],Z.priors,[SPECS[i] for i in idx]);row[name]={'accuracy':float(np.mean(v==y)),'n_correct':int((v==y).sum()),'predictions':v}
allv=row['+ both specialists']['predictions']
for name in list(row):
 v=row[name].pop('predictions')
 row[name]['difference_vs_3_peers_pp']=100*(row[name]['accuracy']-row['3 short context peers']['accuracy'])
 row[name]['changed_predictions_vs_full']=int((v!=allv).sum())
print(json.dumps(row,indent=2))
(Path(__file__).resolve().parent/'balltrap_specialist_ablations.json').write_text(json.dumps(row,indent=2))
