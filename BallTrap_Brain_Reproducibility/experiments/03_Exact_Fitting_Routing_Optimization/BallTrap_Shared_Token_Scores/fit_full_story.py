"""Fit the minimum-emitter exact BallTrap on one full continuation per story."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

import story_model
from story_solver import minimize_story_emitters
import trunk

SEED = 7421
ORIGINAL_OPENING = 32
STORIES = 100_000


def csv_text(path):
    with path.open(encoding="utf-8-sig",newline="") as file:
        for row in csv.DictReader(file):
            yield row["text"].strip()


def words(text):
    return trunk.TOKEN.findall(text.casefold())


def signature(tokens):
    return sha256(" ".join(tokens).encode()).digest()


def setup(original, primary, supplement, reference, vocab):
    with np.load(reference, allow_pickle=False) as data:
        expected, lengths, test_labels = data["train_tokens"], data["train_lens"], data["test_y"]
    by_tokens = {}
    for story in csv_text(original):
        tokens = tuple(words(story))
        if len(tokens) > ORIGINAL_OPENING:
            by_tokens.setdefault(tokens,story)
    original_records = list(by_tokens.items())
    order = np.random.default_rng(SEED).permutation(len(original_records))
    split = len(order)*9//10
    train = [original_records[i][1] for i in order[:split]]
    heldout = [original_records[i][1] for i in order[split:]]
    seen = {signature(tokens) for tokens in by_tokens}
    for source in (primary,supplement):
        if len(train) == STORIES:
            break
        for story in csv_text(source):
            tokens = words(story)
            identity = signature(tokens)
            if len(tokens) <= ORIGINAL_OPENING or identity in seen:
                continue
            seen.add(identity)
            train.append(story)
            if len(train) == STORIES:
                break
    assert len(train) == len(lengths) == STORIES
    actual = np.fromiter((vocab.get(token,trunk.UNKNOWN) for story in train for token in words(story)),
                         dtype=np.uint16,count=len(expected))
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(np.array([len(words(story)) for story in train]),lengths)
    reconstructed = np.concatenate([
        np.r_[[vocab.get(token,trunk.UNKNOWN) for token in words(story)],trunk.EOS][ORIGINAL_OPENING:]
        for story in heldout])
    np.testing.assert_array_equal(reconstructed,test_labels)
    return train, heldout


def split_story(story, vocab):
    spans = list(trunk.TOKEN.finditer(story))
    end = spans[trunk.WIDTH-1].end()
    prompt, answer = story[:end], story[end:]
    encoded = story_model.prompt_ids(prompt,vocab)
    return prompt, answer, encoded


def prefix_words(prediction, target):
    matches = 0
    for predicted, actual in zip(words(prediction),words(target)):
        if predicted != actual:
            break
        matches += 1
    return matches


def main(args):
    args.output.mkdir(parents=True,exist_ok=True)
    base, vocabulary = trunk.load_model(args.checkpoint)
    vocab = {word:i for i,word in enumerate(vocabulary)}
    directions = base.hash_directions
    layout = [(depth,trunk.BITS_BY_TOKEN[depth-1]) for depth in trunk.DEPTHS]
    started = time.perf_counter()
    train, heldout = setup(args.original,args.primary,args.supplement,args.reference,vocab)
    prompts, answers, x = zip(*(split_story(story,vocab) for story in train))
    x = np.stack(x)
    distinct_answers = list(dict.fromkeys(answers))
    label_for = {answer:i for i,answer in enumerate(distinct_answers)}
    y = np.asarray([label_for[answer] for answer in answers],dtype=np.uint32)
    keys = trunk.bucket_keys(x,directions)
    setup_seconds = time.perf_counter()-started

    started = time.perf_counter()
    levels, optimum, count = minimize_story_emitters(keys,y,layout)
    fit_seconds = time.perf_counter()-started
    model_path = args.output/"whole_story.npz"
    story_model.save(model_path,directions,levels,vocabulary,distinct_answers)
    brain,_ = story_model.load(model_path)
    with np.load(model_path,allow_pickle=False) as checkpoint:
        original_labels=checkpoint["original_labels"]

    ids = story_model.predict_labels(keys,brain.deflectors_list.levels)
    mapped = np.full(len(ids),-1,dtype=np.int32)
    valid = ids >= 0
    mapped[valid] = original_labels[ids[valid]]
    train_correct = int(np.count_nonzero(mapped==y))
    assert train_correct==optimum
    assert sum(len(level.buckets) for level in brain.deflectors_list.levels)==count
    probe = np.random.default_rng(SEED).choice(len(y),size=512,replace=False)
    for index in probe:
        label = mapped[index]
        predicted = story_model.native_output(brain,x[index])
        assert predicted == (distinct_answers[label] if label >= 0 else "")

    group_sizes = np.unique(keys,return_counts=True)[1]
    raw_prompt_count = len(set(prompts))
    encoded_prompt_count = len(np.unique(x,axis=0))
    examples=[]
    for story in heldout:
        prompt, target, window = split_story(story,vocab)
        prediction = story_model.native_output(brain,window)
        examples.append(dict(prompt=prompt,actual=target,predicted=prediction,
                             exact=target==prediction,matching_prefix_tokens=prefix_words(prediction,target)))
    sample_prompt = "Once upon a time there was an old man named Gary."
    sample=story_model.native_output(brain,story_model.prompt_ids(sample_prompt,vocab))
    report=dict(training_stories=len(train), heldout_stories=len(heldout),opening_tokens=trunk.WIDTH,
                training_exact=train_correct, heldout_exact=sum(case["exact"] for case in examples),
                heldout_nonempty=sum(bool(case["predicted"]) for case in examples),
                minimum_emitting_deflectors=count,
                raw_distinct_training_openings=raw_prompt_count, encoded_distinct_training_openings=encoded_prompt_count,
                occupied_full_depth_addresses=len(group_sizes),
                multiply_occupied_addresses=int(np.count_nonzero(group_sizes>1)),
                distinct_target_continuations=len(distinct_answers),setup_seconds=setup_seconds,fit_seconds=fit_seconds,
                heldout_mean_matching_prefix=float(np.mean([c["matching_prefix_tokens"] for c in examples])),
                heldout_generated_tokens_median=float(np.median([len(words(c["predicted"])) for c in examples])),
                native_training_probes=len(probe),checkpoint_bytes=model_path.stat().st_size,
                sample_prompt=sample_prompt,sample_continuation=sample)
    (args.output/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    (args.output/"heldout_stories.json").write_text(json.dumps(examples,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("original","primary","supplement","reference","checkpoint","output"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
