"""Train branch-by-token gains shared across context positions."""
import json, random, sys, time
from pathlib import Path
import numpy as np
import joint_branch_train as common

WORK=Path(__file__).resolve().parent
WIDTH=common.WIDTH

def token_gains_init(ctx, branches, vocab_size=513):
    """Initialize one gain per (branch, token), tied across hash-radius bands.

    Average the old round-robin position assignment over each token's observed
    context occurrences. The returned table has no position dimension.
    """
    assignment=np.arange(10)%branches
    assignment=np.insert(assignment,5,-1)[:5]
    counts=np.zeros((branches,vocab_size),dtype=np.float64)
    totals=np.zeros(vocab_size,dtype=np.float64)
    for j in range(ctx.shape[1]):
        np.add.at(counts[assignment[j]],ctx[:,j],1.0)
        np.add.at(totals,ctx[:,j],1.0)
    shares=np.divide(counts,totals[None,:],out=np.full_like(counts,1.0/branches),
                     where=totals[None,:]>0)
    return 1.0+shares

def route_signals(ctx, directions, gains):
    # ctx: (N, 5); directions: (5, vocab); gains: (branches, vocab)
    n=len(ctx); b=gains.shape[0]
    signals=np.zeros((n,b),dtype=np.float64)
    for j in range(5):
        d=directions[j,ctx[:,j]]
        signals += (gains[:,ctx[:,j]].T * d[:,None])
    return signals

def hard_routes(cases, nodes, ctx, directions, gains, offsets):
    # Directions stay discrete/frozen; learned gains and node offsets remain
    # continuous. Only the final branch decision is hard argmax.
    signals=route_signals(ctx,directions,gains)
    winners=(signals+offsets[nodes]).argmax(axis=1)
    return winners

def output_table(nodes, winners, labels, branches, nclass):
    keys=(nodes*branches+winners)*nclass+labels
    counts=np.bincount(keys,minlength=WIDTH*branches*nclass).reshape(WIDTH,branches,nclass)
    node_counts=counts.sum(axis=1)
    table=np.zeros((WIDTH,branches),dtype=np.int64)
    node_mode=node_counts.argmax(axis=1)
    for b in range(branches):
        occupied=counts[:,b,:].sum(axis=1)>0
        table[:,b]=node_mode
        table[occupied,b]=counts[occupied,b,:].argmax(axis=1)
    return table

def eval_hard(cases, nodes, ctx, targets, directions, gains, offsets,
              train_nodes, train_ctx, train_y, branches, class_words):
    winners=hard_routes(cases,nodes,ctx,directions,gains,offsets)
    train_win=hard_routes(None,train_nodes,train_ctx,directions,gains,offsets)
    table=output_table(train_nodes,train_win,train_y,branches,len(class_words))
    pred_ids=table[nodes,winners]
    predictions=np.asarray(class_words,dtype=object)[pred_ids]
    return float(np.mean(predictions==np.asarray(targets,dtype=object))),predictions

def compile_token_model(base, train, train_y, train_nodes, train_ctx,
                        class_words, gains, offsets, branches):
    """Compile the learned scores into the notebook's native deflector walk."""
    train_winners=hard_routes(train,train_nodes,train_ctx,base.weights.reshape(
        base.brain.hash_directions.shape),gains,offsets)
    table=output_table(train_nodes,train_winners,train_y,branches,len(class_words))
    fragment_to_id={tuple(fragment):i for i,fragment in enumerate(base.classes)}
    word_to_native=np.asarray([
        fragment_to_id[tuple(base.brain.output_symbols(word))] for word in class_words
    ],dtype=np.int64)
    native_table=word_to_native[table]
    class NativeTrainer: pass
    native=NativeTrainer()
    native.trainer=base
    native.branch_count=branches
    native.branch_weights=np.asarray(offsets,dtype=np.float64)
    native.branch_table=native_table
    native.context_multipliers=(1,)*(2*base.radius+1)
    native.branch_context_weights=None
    compiled=common.BranchTrainer.compile(native)

    # A token's branch gain is shared across every relative position in the
    # complete hash-radius window. The center band is ignored by input_routes.
    compiled.branch_token_context_weights=gains.copy()
    compiled.branch_context_weights=None
    return compiled

def audit_compiled_routes(compiled, cases):
    """Check the native notebook router at every ball in every prompt."""
    checked=0
    assignment=np.insert(np.arange(2*compiled.hash_radius,dtype=np.int64) % compiled.branch_count,
                         compiled.hash_radius,-1)
    for prompt,_ in cases:
        ids=compiled.input_indices(prompt)
        actual=list(compiled.input_routes(prompt))
        position_gains=getattr(compiled,'branch_position_token_context_weights',None)
        token_gains=getattr(compiled,'branch_token_context_weights',None)
        for i,tok_i in enumerate(ids):
            expected_node=int(compiled.hash_start_positions[tok_i])
            expected_signals=np.zeros(compiled.branch_count,dtype=np.float64)
            for delta in range(-compiled.hash_radius,compiled.hash_radius+1):
                if delta==0: continue
                j=i+delta
                if 0<=j<len(ids):
                    band=delta+compiled.hash_radius
                    direction=int(compiled.hash_directions[band,ids[j]])
                    expected_node+=direction
                    if position_gains is not None:
                        expected_signals+=position_gains[:,band,ids[j]]*direction
                    elif token_gains is not None:
                        expected_signals+=token_gains[:,ids[j]]*direction
                    elif getattr(compiled,'branch_context_weights',None) is not None:
                        expected_signals+=np.asarray(compiled.branch_context_weights)[:,band]*direction
                    else:
                        if assignment[band] >= 0:
                            expected_signals[assignment[band]]+=compiled.context_multipliers[band]*direction
            actual_node,actual_signals=actual[i]
            if actual_node != expected_node%compiled.D or not np.allclose(actual_signals,expected_signals):
                raise RuntimeError(f'Native router failed at prompt ball {i}.')
            checked+=1
    return checked

class TokenGainTrainer:
    def __init__(self, directions, nodes, ctx, labels, branches, init_offsets):
        self.D=directions[:5].astype(np.float64,copy=True)
        self.nodes=nodes.astype(np.int64,copy=False)
        self.ctx=ctx.astype(np.int64,copy=False)
        self.y=labels.astype(np.int64,copy=False)
        self.N=len(labels); self.B=branches; self.C=int(labels.max())+1
        self.G0=token_gains_init(ctx,branches,vocab_size=directions.shape[1])
        self.G=self.G0.copy()
        self.A=init_offsets.astype(np.float64,copy=True)
        self.A-=self.A.mean(axis=1,keepdims=True)
        self.mG=np.zeros_like(self.G); self.vG=np.zeros_like(self.G)
        self.mA=np.zeros_like(self.A); self.vA=np.zeros_like(self.A)
        self.step_n=0

    def objective_gradient(self,temp,reg=0.003):
        signals=route_signals(self.ctx,self.D,self.G)
        logits=(signals+self.A[self.nodes])/temp
        logits-=logits.max(axis=1,keepdims=True)
        q=np.exp(logits); q/=q.sum(axis=1,keepdims=True)
        b_ids=np.arange(self.B)[None,:]
        keys=(self.nodes[:,None]*self.B+b_ids)*self.C+self.y[:,None]
        counts=np.bincount(keys.ravel(),weights=q.ravel(),minlength=WIDTH*self.B*self.C).reshape(WIDTH,self.B,self.C)
        totals=counts.sum(axis=2,keepdims=True)
        eps=1e-9
        loss=(np.sum(totals*np.log(totals+eps))-np.sum(counts*np.log(counts+eps)))/self.N
        dcounts=np.log((totals+eps)/(counts+eps))/self.N
        h=dcounts[self.nodes[:,None],b_ids,self.y[:,None]]
        dlogits=q*(h-(q*h).sum(axis=1,keepdims=True))/temp
        dsignals=dlogits
        gA=np.zeros_like(self.A)
        np.add.at(gA,self.nodes,dlogits)
        gG=np.zeros_like(self.G)
        for j in range(5):
            contribution=dsignals.T * self.D[j,self.ctx[:,j]][None,:]
            for b in range(self.B):
                np.add.at(gG[b],self.ctx[:,j],contribution[b])
        delta=self.G-self.G0
        loss+=reg*np.sum(delta*delta)
        gG+=2*reg*delta
        return float(loss),gG,gA

    @staticmethod
    def adam(param,grad,m,v,step,lr,low=None,high=None):
        m*=0.9; m+=0.1*grad
        v*=0.999; v+=0.001*grad*grad
        mh=m/(1-0.9**step); vh=v/(1-0.999**step)
        param-=lr*mh/(np.sqrt(vh)+1e-8)
        if low is not None: np.maximum(param,low,out=param)
        if high is not None: np.minimum(param,high,out=param)

    def step(self,step,total):
        p=step/max(1,total-1); temp=8*(1-p)+2*p
        loss,gG,gA=self.objective_gradient(temp)
        self.step_n+=1
        f=(step-1)/max(1,total-1)
        lrscale=0.2+0.8*(1+np.cos(np.pi*f))/2
        self.adam(self.G,gG,self.mG,self.vG,self.step_n,0.06*lrscale,0,3)
        self.adam(self.A,gA,self.mA,self.vA,self.step_n,0.08*lrscale,-256,256)
        self.A-=self.A.mean(axis=1,keepdims=True)
        return loss

def run(seed,branches=2,steps=300):
    random.seed(seed); np.random.seed(seed)
    words,tok,train,val,test=common.prepare()
    # Match fragment_array's native tie order: output token ID, not word spelling.
    class_words=sorted(set(y for _,y in train),key=lambda w:tok.ids[w]); class_id={w:i for i,w in enumerate(class_words)}
    train_y=np.asarray([class_id[y] for _,y in train],dtype=np.int64)
    train_ctx=np.asarray([p[:5] for p,_ in train],dtype=np.int64)
    train_center=np.asarray([p[-1] for p,_ in train],dtype=np.int64)
    brain=common.BallTrapBrain(range(len(words)+1),range(1,len(words)+1),D=WIDTH,
      max_input_len=common.CONTEXT,hash_radius=common.CONTEXT-1,cap=1,direction_range=16,tokenizer=tok)
    base=common.ContinuousBallTrainer(brain,train)
    val_matrix=common.CaseMatrix(brain,val,encode_targets=False)
    base.fit(warmup=100,hard_steps=200,check_every=20,validation=val_matrix,verbose=False)
    layout=base.weights.reshape(brain.hash_directions.shape).astype(np.float64)
    frozen_directions=np.rint(layout).astype(np.int64)
    train_nodes=(frozen_directions[5,train_center]+frozen_directions[np.arange(5)[None,:],train_ctx].sum(axis=1))%WIDTH
    # Use the original round-robin position gains only to initialize the learned token table.
    init_matrix=1+(np.arange(branches)[:,None]==np.insert(np.arange(10)%branches,5,-1)[None,:]).astype(np.int64)
    init_matrix[:,5]=0
    frozen_start=common.BranchTrainer(base,branch_count=branches,branch_context_weights=init_matrix)
    model=TokenGainTrainer(layout,train_nodes,train_ctx,train_y,branches,frozen_start.branch_weights)
    split_values=[]
    prepared={}
    for name,cases in [('validation',val),('test',test)]:
        ctx=np.asarray([p[:5] for p,_ in cases],dtype=np.int64)
        center=np.asarray([p[-1] for p,_ in cases],dtype=np.int64)
        nodes=(frozen_directions[5,center]+frozen_directions[np.arange(5)[None,:],ctx].sum(axis=1))%WIDTH
        prepared[name]=(ctx,nodes,[y for _,y in cases])
    best=None; start=time.perf_counter()
    for step in range(steps+1):
        if step: loss=model.step(step,steps)
        if step%20==0 or step==steps:
            valctx,valnodes,valtargets=prepared['validation']
            valacc,valpred=eval_hard(val,valnodes,valctx,valtargets,frozen_directions,model.G,model.A,
              train_nodes,train_ctx,train_y,branches,class_words)
            trainctx=train_ctx
            trainacc,_=eval_hard(train,train_nodes,trainctx,[y for _,y in train],frozen_directions,model.G,model.A,
              train_nodes,train_ctx,train_y,branches,class_words)
            score=(valacc,trainacc)
            if best is None or score>best['score']:
                best=dict(score=score,valacc=valacc,trainacc=trainacc,step=step,
                          G=model.G.copy(),A=model.A.copy(),loss=float(loss) if step else None)
            gain_change=np.abs(model.G-model.G0)
            print(json.dumps(dict(seed=seed,branches=branches,step=step,loss=float(loss) if step else None,
              train_hard=trainacc,val_hard=valacc,gain_min=float(model.G.min()),gain_max=float(model.G.max()),
              gain_std=float(model.G.std()),mean_abs_gain_change=float(gain_change.mean()),
              fraction_changed=float(np.mean(gain_change>1e-6)))),flush=True)
    elapsed=time.perf_counter()-start
    testctx,testnodes,testtargets=prepared['test']
    testacc,testpred=eval_hard(test,testnodes,testctx,testtargets,frozen_directions,best['G'],best['A'],
      train_nodes,train_ctx,train_y,branches,class_words)
    compiled=compile_token_model(base,train,train_y,train_nodes,train_ctx,class_words,
                                 best['G'],best['A'],branches)
    compiled_route_checks=audit_compiled_routes(compiled,test)
    compiled_pred=[]
    for prompt,_ in test:
        node,signals=list(compiled.input_routes(prompt))[-1]
        compiled_pred.append(compiled.walk(node,signals=signals))
    compiled_pred=np.asarray(compiled_pred,dtype=object)
    compiled_acc=float(np.mean(compiled_pred==np.asarray([y for _,y in test],dtype=object)))
    helper_matches=int(np.sum(compiled_pred==testpred))
    if helper_matches!=len(test):
        raise RuntimeError(f'Compiled deflector walk disagrees with score helper on {len(test)-helper_matches} test cases.')
    gq=np.clip(np.rint(best['G']),0,3).astype(int)
    out=dict(seed=seed,branches=branches,steps=steps,selected_step=best['step'],
      train_hard=best['trainacc'],validation_hard=best['valacc'],test_hard=testacc,
      native_compiled_test_hard=compiled_acc,compiled_helper_matches=helper_matches,
      compiled_route_all_balls_matches=compiled_route_checks,
      joint_seconds=elapsed,direction_update='frozen',gain_parameter_shape=list(best['G'].shape),
      mean_abs_gain_change=float(np.abs(best['G']-model.G0).mean()),
      gains_continuous_branch_token_offset=best['G'].tolist(),
      offsets_continuous=best['A'].tolist(),test_predictions=testpred.tolist())
    (WORK/f'token_branch_seed_{seed}_b{branches}_steps{steps}.json').write_text(json.dumps(out))
    print('RESULT '+json.dumps({k:v for k,v in out.items()
      if k not in ('test_predictions','gains_continuous_branch_token_offset','offsets_continuous')}),flush=True)

if __name__=='__main__':
    s=int(sys.argv[1]) if len(sys.argv)>1 else 66
    b=int(sys.argv[2]) if len(sys.argv)>2 else 2
    n=int(sys.argv[3]) if len(sys.argv)>3 else 300
    run(s,b,n)
