"""Story-level bootstrap audit of held-out predictions (no retraining)."""
import csv,json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from balltrap_council import tokenize,split_data,build_examples, council_votes, score, CONTEXT_LEN
P=Path(__file__).parent
with open(P/'tiny_stories_val_1k.csv',newline='',encoding='utf8') as f:
    stories=[tokenize(row['text']) for row in csv.DictReader(f)]
tr,dev,te=split_data(stories)
with np.load(P/'balltrap_council.npz',allow_pickle=False) as z:
    vocab=z['vocab'].tolist(); w2i={x:i for i,x in enumerate(vocab)}
    X,y=build_examples(stories,te,w2i)
    Xtr,ytr=build_examples(stories,tr,w2i)
    priors=Counter(dict(zip(z['train_prior_labels'].tolist(),z['train_prior_counts'].tolist())))
    preds, supports=[], []
    for j in range(len(z['orders'])):
        R=CONTEXT_LEN-1
        h=z['starts'][j][X[:,-1]].astype(np.int64)
        for k in range(1,CONTEXT_LEN):
            h += z['directions'][j,R-k,X[:,-1-k]]
        h %= len(z['predictions'][j])
        preds.append(z['predictions'][j][h])
        supports.append(z['supports'][j][h])
    council, agree, voters = council_votes(preds,supports,priors)
    bigram=defaultdict(Counter)
    for x,t in zip(Xtr,ytr):bigram[tuple(x[-2:])][t]+=1
    most=priors.most_common(1)[0][0]
    base=np.asarray([bigram[tuple(x[-2:])].most_common(1)[0][0]
                     if tuple(x[-2:]) in bigram else most for x in X],dtype=object)
    assert abs(score(y,council) - 0.2908125645185076)<1e-10
    # Build per-story correct counts. Need be mindful of uneven story lengths.
    lens=np.array([len(stories[int(i)]) for i in te],dtype=int)
    starts=np.r_[0,np.cumsum(lens)[:-1]]
    systems={'council':council,'best_brain':preds[1],'unhashed_bigram':base}
    good={name:np.add.reduceat((p==y).astype(int),starts) for name,p in systems.items()}
    rng=np.random.default_rng(1923)
    sampled=rng.integers(0,len(te),size=(4000,len(te)))
    den=lens[sampled].sum(axis=1)
    ci={}
    for other in ('best_brain','unhashed_bigram'):
        dif=good['council']-good[other]
        boots=dif[sampled].sum(axis=1)/den
        ci[other]={'point_difference_pp': float(100*dif.sum()/len(y)),
                   'story_bootstrap_95_percent_CI_pp': [float(100*x) for x in np.quantile(boots,[.025,.975])],
                   'bootstrap_probability_difference_positive':float(np.mean(boots>0))}
    metrics_path=P/'balltrap_council_metrics.json'
    result=json.loads(metrics_path.read_text())
    result['story_level_bootstrap_4000_draws']=ci
    result['audit']={'test_tokens_missing_from_train_output':int(sum(priors[t]==0 for t in y)),
                     'test_target_out_of_training_vocabulary_rate':float(np.mean([priors[t]==0 for t in y])),
                     'test_story_count':int(len(te)),
                     'verifications':'saved tables re-evaluated; exact native output previously checked against 60 random individual examples'}
    metrics_path.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({'bootstrap':ci,'audit':result['audit']},indent=2))
