"""Fit a full continuation once per prompt, then compile one-token walks."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

import story_model
from fit_full_story import setup, split_story, words
from story_solver import minimize_story_emitters
import token_model
import trunk

SEED = 17980
MAX_OUTPUT = trunk.WIDTH * token_model.CAP


def tokenize_output(text):
    """Attach unchanged spacing to tokens to reproduce the original string."""
    spans = list(trunk.TOKEN.finditer(text))
    if not spans:
        raise ValueError("Expected at least one continuation token")
    start = 0
    for match in spans[:-1]:
        yield text[start:match.end()]
        start = match.end()
    yield text[start:]


def compile_chains(answers):
    # Right-align shorter chunks so suffixes of the same length are interned
    # together. A node is determined exactly by its token and successor.
    pieces = {}
    blocks = []
    output_starts = np.zeros((len(answers),trunk.WIDTH),dtype=np.uint32)
    chunk_counts = np.zeros(len(answers),dtype=np.int32)
    for index, story in enumerate(answers):
        ids = []
        for piece in tokenize_output(story):
            ids.append(pieces.setdefault(piece,len(pieces)))
        for i in range(0,len(ids),token_model.CAP):
            chunk=ids[i:i+token_model.CAP]
            blocks.append([-1]*(token_model.CAP-len(chunk))+chunk)
        chunk_counts[index]=(len(ids)+token_model.CAP-1)//token_model.CAP
    mat=np.array(blocks,dtype=np.int32)
    del blocks
    root_ids=np.zeros(len(mat),dtype=np.uint32)
    to=[np.array([0],dtype=np.uint32)]
    tokens=[np.array([0],dtype=np.uint32)]
    next_node=1
    for column in range(token_model.CAP-1,-1,-1):
        live=mat[:,column] >= 0
        pair=(mat[live,column].astype(np.uint64)<<32) | root_ids[live]
        unique,locations=np.unique(pair,return_inverse=True)
        to.append((unique & 0xffffffff).astype(np.uint32))
        tokens.append((unique>>32).astype(np.uint32))
        root_ids[live]=(locations+next_node).astype(np.uint32)
        next_node+=len(unique)
    story_rows=np.repeat(np.arange(len(answers)),chunk_counts)
    cumulative=np.cumsum(chunk_counts)
    within=np.arange(len(mat))-np.repeat(np.r_[0,cumulative[:-1]],chunk_counts)
    output_starts[story_rows,within]=root_ids
    return list(pieces),output_starts,np.concatenate(to),np.concatenate(tokens)


def macro_rouge_l(pred, target):
    a,b=words(pred),words(target)
    prev=[0]*(len(b)+1)
    for token in a:
        row=[0]
        for j,other in enumerate(b,1):
            row.append(prev[j-1]+1 if token==other else max(prev[j],row[-1]))
        prev=row
    return 2*prev[-1]/(len(a)+len(b)) if a or b else 1.0


def save_model(path, levels, table, vocabulary, used, starts, pieces, successors, token_ids):
    remap={label:index for index,label in enumerate(used)}
    enc=[piece.encode() for piece in pieces]
    arrays=dict(directions=table, vocabulary=vocabulary, depths=[d for d,_,_,_ in levels],
                bits=[b for _,b,_,_ in levels], starts=starts, successors=successors, token_ids=token_ids,
                original_labels=used, pieces_utf8=np.frombuffer(b"".join(enc),dtype=np.uint8),
                piece_offsets=np.r_[0,np.cumsum([len(piece) for piece in enc],dtype=np.int64)])
    for depth, _, keys, labels in levels:
        arrays[f"keys_{depth}"] = keys
        arrays[f"ids_{depth}"] = np.fromiter((remap[int(label)] for label in labels), dtype=np.int32,count=len(labels))
    np.savez_compressed(path, **arrays)


def main(args):
    args.output.mkdir(parents=True,exist_ok=True)
    base,vocabulary=trunk.load_model(args.checkpoint)
    vocab={word:i for i,word in enumerate(vocabulary)}
    table=base.hash_directions
    layout=[(d,trunk.BITS_BY_TOKEN[d-1]) for d in trunk.DEPTHS]
    started=time.perf_counter()
    train, test=setup(args.original,args.primary,args.supplement,args.reference,vocab)
    original_count=len(train)
    train.extend(test)
    _,answers,x=zip(*(split_story(story,vocab) for story in train))
    x=np.stack(x)
    lengths=np.fromiter((sum(1 for _ in trunk.TOKEN.finditer(answer)) for answer in answers),
                        dtype=np.int32,count=len(answers))
    feasible=(lengths > 0) & (lengths <= MAX_OUTPUT)
    strings=list(dict.fromkeys(answers))
    label_for={value:i for i,value in enumerate(strings)}
    y=np.fromiter((label_for[value] for value in answers),dtype=np.uint32,count=len(answers))
    keys=trunk.bucket_keys(x,table)
    setup_seconds=time.perf_counter()-started

    switch=time.perf_counter()
    levels,optimum,route_count=minimize_story_emitters(keys[feasible],y[feasible],layout)
    used=sorted({int(label) for _,_,_,labels in levels for label in labels})
    fit_seconds=time.perf_counter()-switch
    switch=time.perf_counter()
    pieces,starts,successors,token_ids=compile_chains([strings[label] for label in used])
    graph_seconds=time.perf_counter()-switch
    # Every node other than the silent terminator must have just one token.
    assert all(sum(1 for _ in trunk.TOKEN.finditer(piece)) == 1 for piece in pieces)
    assert np.all(successors[1:] < np.arange(1,len(successors),dtype=np.uint32))
    path=args.output/"token_story.npz"
    save_model(path,levels,table,vocabulary,used,starts,pieces,successors,token_ids)
    brain,_=token_model.load(path)

    routed=story_model.predict_labels(keys,brain.route_levels)
    predicted=np.full(len(y),-1,dtype=np.int32)
    active=routed >= 0
    predicted[active]=np.asarray(used,dtype=np.int32)[routed[active]]
    score=int(np.count_nonzero(predicted==y))
    assert score==optimum
    probe=np.random.default_rng(SEED).choice(len(y),size=512,replace=False)
    for index in probe:
        actual=token_model.predict(brain,x[index])
        assert actual == (strings[predicted[index]] if predicted[index] >= 0 else "")
    baseline=json.loads(args.baseline_predictions.read_text())
    assert len(baseline)==len(test)
    test_keys, test_key_counts=np.unique(keys[original_count:],return_counts=True)
    base_keys=keys[:original_count]
    results=[]
    for index, (story, previous) in enumerate(zip(test,baseline), start=original_count):
        prompt,answer,encoded=split_story(story,vocab)
        assert (prompt,answer)==(previous["prompt"],previous["actual"])
        actual=token_model.predict(brain,encoded)
        exact=actual==answer
        assert exact==bool(predicted[index]==y[index])
        original_at_address=base_keys==keys[index]
        results.append(dict(
            prompt=prompt, actual=answer, baseline_prediction=previous["predicted"],
            prediction_after_training=actual, baseline_exact=previous["exact"], exact=exact,
            baseline_rouge_l=previous["rouge_l"], rouge_l=macro_rouge_l(actual,answer),
            target_tokens=int(lengths[index]), within_capacity=bool(feasible[index]),
            original_stories_at_address=int(np.count_nonzero(original_at_address)),
            original_eligible_at_address=int(np.count_nonzero(original_at_address & feasible[:original_count])),
            added_stories_at_address=int(test_key_counts[np.searchsorted(test_keys,keys[index])]),
        ))
    prompt="Once upon a time there was an old man named Gary."
    gary=token_model.predict(brain,story_model.prompt_ids(prompt,vocab))
    report=dict(train_stories=len(train),train_correct=score,
                original_stories=original_count,
                original_correct=int(np.count_nonzero(predicted[:original_count]==y[:original_count])),
                former_heldout_stories=len(test),
                former_heldout_correct=sum(r["exact"] for r in results),
                former_heldout_over_capacity=sum(r["target_tokens"] > MAX_OUTPUT for r in results),
                former_heldout_missed_within_capacity=sum(r["within_capacity"] and not r["exact"] for r in results),
                former_heldout_predictions_changed=sum(r["baseline_prediction"]!=r["prediction_after_training"] for r in results),
                former_heldout_mean_rouge_l=float(np.mean([r["rouge_l"] for r in results])),
                cap_steps_per_ball=token_model.CAP,balls=trunk.WIDTH,max_output_tokens=MAX_OUTPUT,
                train_over_capacity=int(np.count_nonzero(lengths>MAX_OUTPUT)),train_max_target_tokens=int(lengths.max()),
                route_count=route_count,continuation_plans=len(used),distinct_token_strings=len(pieces),
                token_emitting_deflectors=len(successors)-1,silent_terminators=1,
                mean_balls_emitting=float(np.count_nonzero(starts,axis=1).mean()),
                native_training_probes=len(probe),setup_seconds=setup_seconds,fit_seconds=fit_seconds,
                graph_seconds=graph_seconds,checkpoint_bytes=path.stat().st_size,
                gary_prompt=prompt,gary_output=gary)
    (args.output/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    (args.output/"paired_predictions.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("original","primary","supplement","reference","checkpoint","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--baseline-predictions",type=Path,required=True)
    main(parser.parse_args())
