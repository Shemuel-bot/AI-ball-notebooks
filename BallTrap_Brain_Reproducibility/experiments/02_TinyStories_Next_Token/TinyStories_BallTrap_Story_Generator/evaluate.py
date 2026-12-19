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


def evaluate(brain, raw):
    start = time.perf_counter()
    eos = brain.encoder.eot_token
    total, known_correct, unknown = 0, 0, 0
    selected = {order: 0 for order in brain.orders}
    samples = np.sort(np.random.default_rng(23).choice(len(raw), 1000, replace=False))
    for low in range(0, len(raw), 250_000):
        high = min(low + 250_000, len(raw))
        positions = np.arange(low, high)
        truth = brain.to_model[raw[positions]]
        mode = np.zeros(len(positions), dtype=np.uint16)
        bank_used = np.zeros(len(positions), dtype=np.uint8)
        key = np.zeros(len(positions), dtype=np.uint64)
        valid = np.ones(len(positions), dtype=bool)
        for age in range(1, brain.depth + 1):
            prior_pos = positions-age
            prior = raw[np.maximum(prior_pos,0)]
            valid &= (prior_pos >= 0) & (prior != eos)
            values = np.where(valid,brain.to_model[prior],brain.bos).astype(np.uint64)
            key += (values + np.uint64(1)) * np.uint64(POWERS[age - 1])
            if age not in brain.banks:
                continue
            bank = brain.banks[age]
            row = key-1 if age==1 else mix_array(key) & np.uint64(len(bank.keys)-1)
            starts, ends = bank.starts[row],bank.starts[row+1]
            chosen = (key == bank.keys[row]) & (starts < ends)
            mode[chosen] = bank.tokens[starts[chosen]]
            bank_used[chosen] = age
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
            "longest_context_used":selected,"seconds":time.perf_counter()-start}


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
                             first_draft_finish=raw.finish_reason))
    return examples


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--validation",type=Path)
    parser.add_argument("--dir",type=Path,default=HERE)
    args=parser.parse_args()
    brain=StoryBrain(args.dir/"story_brain.npz")
    report_path=args.dir/"report.json"
    report=json.loads(report_path.read_text())
    if args.validation:
        report["validation"]=evaluate(brain,np.memmap(args.validation,dtype="<u2",mode="r"))
        print(json.dumps(report["validation"],indent=2),flush=True)
    examples=generate_samples(brain)
    report["generation"]={"prompts":len(examples), "model_ended":sum(e["finish"]=="end_of_story" for e in examples),
                          "first_draft_ended":sum(e["first_draft_finish"]=="end_of_story" for e in examples),
                          "drafts_per_prompt":12, "minimum_new_tokens":80, "maximum_new_tokens":360}
    (args.dir/"sample_stories.json").write_text(json.dumps(examples,indent=2,ensure_ascii=False)+"\n")
    report_path.write_text(json.dumps(report,indent=2)+"\n")
    print(report["generation"],flush=True)
