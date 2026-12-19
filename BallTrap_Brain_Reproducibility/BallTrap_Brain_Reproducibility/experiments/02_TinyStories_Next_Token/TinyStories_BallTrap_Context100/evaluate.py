import argparse
import json
from pathlib import Path
import time

import numpy as np

from story import StoryBrain, POWERS

HERE = Path(__file__).resolve().parent


def mix_array(x):
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def evaluate(brain, raw, control_depth=50):
    start = time.perf_counter()
    eos = brain.encoder.eot_token
    total, known_correct, unknown = 0, 0, 0
    selected = {order: 0 for order in brain.orders}
    full_histories, full_hits = 0, 0
    longer_targets, longer_correct, short_correct_on_long = 0, 0, 0
    radius_edge_check = False
    lag_matched_count = {distance:0 for distance in brain.lag_banks}
    lag_eligible = dict.fromkeys(brain.lag_banks,0)
    lag_edge_check = dict.fromkeys(brain.lag_banks,False)
    samples = np.sort(np.random.default_rng(23).choice(len(raw), 1000, replace=False))
    for low in range(0, len(raw), 250_000):
        high = min(low + 250_000, len(raw))
        positions = np.arange(low, high)
        truth = brain.to_model[raw[positions]]
        mode = np.zeros(len(positions), dtype=np.uint16)
        bank_used = np.zeros(len(positions), dtype=np.uint8)
        key = np.zeros(len(positions), dtype=np.uint64)
        valid = np.ones(len(positions), dtype=bool)
        short_pred = None
        lag_near_key = None
        for age in range(1, brain.depth + 1):
            prior_pos = positions-age
            prior = raw[np.maximum(prior_pos,0)]
            valid &= (prior_pos >= 0) & (prior != eos)
            values = np.where(valid,brain.to_model[prior],brain.bos).astype(np.uint64)
            key += (values + np.uint64(1)) * np.uint64(POWERS[age - 1])
            if age == 2:
                lag_near_key = key.copy()
            if age in brain.lag_banks:
                lag = brain.lag_banks[age]
                lag_key = lag_near_key + (values + np.uint64(1)) * np.uint64(POWERS[2])
                lag_rows = mix_array(lag_key) & np.uint64(len(lag.keys)-1)
                lag_matches = valid & (lag.keys[lag_rows] == lag_key) & (lag.starts[lag_rows] < lag.starts[lag_rows+1])
                lag_matched_count[age] += int(lag_matches.sum())
                lag_eligible[age] += int(valid.sum())
                if not lag_edge_check[age] and lag_matches.any():
                    i = low + int(np.flatnonzero(lag_matches)[0])
                    prefix = brain.to_model[raw[i-age:i]].astype(np.int64).tolist()
                    assert len(brain.lagged_candidates(prefix,age)[0]) > 0
                    assert brain.lagged_key([0]+prefix,age) == brain.lagged_key([1]+prefix,age)
                    changed = prefix.copy()
                    changed[0] = (changed[0]+5) % brain.bos
                    assert brain.lagged_key(changed,age) != brain.lagged_key(prefix,age)
                    lag_edge_check[age] = True
            if age not in brain.banks:
                continue
            bank = brain.banks[age]
            row = key-1 if age==1 else mix_array(key) & np.uint64(len(bank.keys)-1)
            starts, ends = bank.starts[row],bank.starts[row+1]
            chosen = (key == bank.keys[row]) & (starts < ends)
            mode[chosen] = bank.tokens[starts[chosen]]
            bank_used[chosen] = age
            if age == control_depth:
                short_pred = mode.copy()
        longer = bank_used > control_depth
        longer_targets += int(longer.sum())
        longer_correct += int((longer & (truth != 1) & (mode == truth)).sum())
        if short_pred is not None:
            short_correct_on_long += int((longer & (truth != 1) & (short_pred == truth)).sum())
        full_histories += int(valid.sum())
        full_hits += int((valid & (bank_used == brain.depth)).sum())
        if not radius_edge_check:
            for offset in np.flatnonzero(valid & (bank_used == brain.depth))[:20]:
                i = low + int(offset)
                prefix = raw[i-brain.depth:i].tolist()
                model_prefix = [int(brain.to_model[t]) for t in prefix]
                assert brain.available(model_prefix)[0][0] == brain.depth
                assert brain.predict_id([0]+prefix) == brain.predict_id([1]+prefix)
                changed = model_prefix.copy()
                changed[0] = (changed[0] + 5) % brain.bos
                choices = brain.available(changed)
                if not choices or choices[0][0] < brain.depth:
                    radius_edge_check = True
                    break
        unknown += int((truth == 1).sum())
        known_correct += int(((truth != 1) & (mode == truth)).sum())
        total += len(truth)
        for age in selected:
            selected[age] += int((bank_used == age).sum())
        for i in samples[(samples >= low) & (samples < high)]:
            prefix = raw[max(0,i-brain.depth):i].tolist()
            boundaries = [j for j, token in enumerate(prefix) if token==eos]
            if boundaries:
                prefix = prefix[boundaries[-1]+1:]
            assert brain.predict_id(prefix) == int(brain.to_gpt2[mode[i-low]])
    return {"stories": int((raw==eos).sum()), "targets": total, "top1_correct":known_correct,
            "unknown_targets":unknown, "top1_accuracy":known_correct/total,
            "longest_context_used":selected,
            "targets_matched_beyond_control":longer_targets,
            "correct_on_beyond_control":longer_correct,
            "short_control_correct_on_beyond_control":short_correct_on_long,
            "targets_with_full_window":full_histories,
            "matches_with_full_window":full_hits,
            "edge_of_radius_check":radius_edge_check,
            "lagged_context_matches":lag_matched_count,
            "lagged_context_eligible":lag_eligible,
            "lagged_radius_edge_check":lag_edge_check,
            "seconds":time.perf_counter()-start}


PROMPTS = [
    "Once upon a time there was an old man named Gary.",
    "One day, a little girl found a shiny key under a tree.",
    "Once upon a time, a small fox lived in the forest.",
    "A little girl named Lily wanted to build a kite.",
    "One morning, Tom heard a strange sound in his garden.",
    "Once there was a cat who was afraid of water.",
    "Mia and her brother went to the park.",
    "A little boy found a red ball on his way home.",
    "Once upon a time, there was a bird who wanted to fly.",
    "Sam had a small boat that he loved very much.",
]


def generate_samples(brain):
    examples = []
    for index,prompt in enumerate(PROMPTS):
        seed = 415200+index
        raw = brain.generate(prompt,seed=seed)
        result = brain.generate_story(prompt,seed=seed,drafts=12)
        examples.append(dict(prompt=prompt, seed=seed, story=prompt+result.continuation,
                             generated_tokens=result.new_tokens, finish=result.finish_reason,
                             first_draft_finish=raw.finish_reason,
                             longest_context=max(result.context_matches,default=0),
                             matches_by_context=result.context_matches,
                             lagged_hash_matches=result.lagged_hash_matches))
    return examples


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--validation",type=Path)
    parser.add_argument("--dir",type=Path,default=HERE)
    args=parser.parse_args()
    brain=StoryBrain(args.dir/"story_brain.npz")
    control=StoryBrain(args.dir/"story_brain.npz",context_window=50,hash_radius=50)
    report_path=args.dir/"report.json"
    report=json.loads(report_path.read_text())
    if args.validation:
        raw=np.memmap(args.validation,dtype="<u2",mode="r")
        report["validation"]=evaluate(brain,raw)
        report["validation_50_token_control"]=evaluate(control,raw)
        print(json.dumps(report["validation"],indent=2),flush=True)
    examples=generate_samples(brain)
    control_examples=generate_samples(control)
    (args.dir/"control_stories_50.json").write_text(json.dumps(control_examples,indent=2,ensure_ascii=False)+"\n")
    context_counts={}
    distance_counts={}
    for sample in examples:
        for context, count in sample["matches_by_context"].items():
            context_counts[context]=context_counts.get(context,0)+count
        for distance, count in sample["lagged_hash_matches"].items():
            distance_counts[distance]=distance_counts.get(distance,0)+count
    report["generation"]={"prompts":len(examples), "model_ended":sum(e["finish"]=="end_of_story" for e in examples),
                          "first_draft_ended":sum(e["first_draft_finish"]=="end_of_story" for e in examples),
                          "matches_by_context":context_counts,
                          "lagged_hash_matches":distance_counts,
                          "samples_with_lagged_match":{distance:sum(e["lagged_hash_matches"].get(distance,0)>0 for e in examples) for distance in brain.lag_banks},
                          "control_model_ended":sum(e["finish"]=="end_of_story" for e in control_examples),
                          "control_first_draft_ended":sum(e["first_draft_finish"]=="end_of_story" for e in control_examples),
                          "different_selected_stories":sum(a["story"]!=b["story"] for a,b in zip(examples,control_examples)),
                          "drafts_per_prompt":12, "minimum_new_tokens":80, "maximum_new_tokens":360}
    (args.dir/"sample_stories.json").write_text(json.dumps(examples,indent=2,ensure_ascii=False)+"\n")
    report_path.write_text(json.dumps(report,indent=2)+"\n")
    print(report["generation"],flush=True)
