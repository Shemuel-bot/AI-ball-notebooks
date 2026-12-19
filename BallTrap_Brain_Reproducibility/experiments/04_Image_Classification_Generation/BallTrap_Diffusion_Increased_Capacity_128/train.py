import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

path = Path(__file__).resolve().parent
package_path = path / "package"
from ball_trap import BallTrapBrain, CaseMatrix, ContinuousBallTrainer, save_brain
from package.diffuse import (
    alphabet_for, token_ids, LOCAL_BUCKETS, NEIGHBORS, RETENTION, STEPS,
)

DOG_STYLES = ("floppy", "pointed", "rounded")


def dataset(kind):
    if kind == "digits":
        digits = load_digits()
        values = digits.images >= 8
        unique = {}
        ambiguous = set()
        for i,(image,label) in enumerate(zip(values,digits.target,strict=True)):
            key = image.tobytes()
            if key in unique and digits.target[unique[key]] != label:
                ambiguous.add(key)
            unique.setdefault(key,i)
        keep = [i for key,i in unique.items() if key not in ambiguous]
        values, labels = values[keep], digits.target[keep]
        train, rest = train_test_split(np.arange(len(values)), test_size=0.3,
                                       random_state=66, stratify=labels)
        val, test = train_test_split(rest, test_size=0.5, random_state=66,
                                     stratify=labels[rest])
        return tuple((values[idx], labels[idx]) for idx in (train, val, test))
    # Render line-art training targets with translations and withheld combinations.
    sys.path.append(str(path.parent / "dog_gen"))
    from targets import combined

    side = 24
    def render(ears, face, dx, dy, size):
        image = Image.fromarray(np.isin(combined(ears, face), [1, 5, 10]).astype(np.uint8))
        canvas = Image.new("L", (side, side), 0)
        image = image.resize((size, size), Image.Resampling.NEAREST)
        canvas.paste(image, ((side - size) // 2 + dx, (side - size) // 2 + dy))
        return np.asarray(canvas, dtype=bool)

    partitions = [([], []), ([], []), ([], [])]
    for label, ears in enumerate(DOG_STYLES):
        for expression_index, expression in enumerate(("happy", "sleepy", "curious")):
            for dx in range(-4, 5):
                for dy in range(-4, 5):
                    for size in (14, 16, 18, 20, 22, 24, 26, 28, 30):
                        key = (dx + 7 * dy + size + 3 * expression_index + label) % 13
                        partition = partitions[1 if key == 0 else 2 if key == 1 else 0]
                        partition[0].append(render(ears, expression, dx, dy, size))
                        partition[1].append(label)
    return tuple((np.array(images), np.array(labels)) for images, labels in partitions)


def make_queries(data, n, groups, seed, augment=False):
    images, labels = data
    rng = np.random.default_rng(seed)
    side = images.shape[-1]
    ii = rng.integers(len(images), size=n)
    x = rng.integers(side, size=n)
    y = rng.integers(side, size=n)
    t = rng.integers(1, STEPS + 1, size=n)
    selected = images[ii]
    if augment:
        # Translate each selected 8x8 digit by at most two pixels. Augmentation
        # happens only after the image split, so held-out images stay unseen.
        shifts_y = rng.integers(-2, 3, size=n)
        shifts_x = rng.integers(-2, 3, size=n)
        rows = np.arange(side)[None, :, None] - shifts_y[:, None, None]
        cols = np.arange(side)[None, None, :] - shifts_x[:, None, None]
        valid = (rows >= 0) & (rows < side) & (cols >= 0) & (cols < side)
        source = images[ii]
        selected = source[np.arange(n)[:, None, None],
                          np.clip(rows, 0, side - 1),
                          np.clip(cols, 0, side - 1)] & valid
    native = selected[np.arange(n), y, x]
    group = labels[ii] * side**2 + y * side + x
    flip = (1 - RETENTION[t]) / 2
    noisy_center = native ^ (rng.random(n) < flip)
    yy = y[:, None] + np.array([dy for dy, _ in NEIGHBORS])
    xx = x[:, None] + np.array([dx for _, dx in NEIGHBORS])
    mask = (yy >= 0) & (yy < side) & (xx >= 0) & (xx < side)
    nearby = selected[np.arange(n)[:, None], yy.clip(0, side - 1), xx.clip(0, side - 1)]
    nearby = ((nearby ^ (rng.random(nearby.shape) < flip[:, None])) & mask).astype(np.int64)
    return token_ids(group, t, nearby, noisy_center.astype(np.int64), groups), native, noisy_center


def prompts(ids, targets, alphabet):
    return [("".join(alphabet[idx] for idx in row), "1" if v else "0")
            for row, v in zip(ids, targets, strict=True)]


def make_brain(groups, alphabet):
    random.seed(66)
    np.random.seed(66)
    width = LOCAL_BUCKETS * groups
    brain = BallTrapBrain(alphabet, "01", local_D=width, max_input_len=8, hash_radius=7,
                          cap=1, direction_range=width)
    brain.hash_directions[:] = 0
    brain.hash_directions[0, :groups] = np.arange(groups) * LOCAL_BUCKETS
    brain.hash_directions[1, groups:groups + 4] = np.arange(4) * 8
    brain.hash_directions[2, groups + 4:groups + 8] = np.arange(4)
    brain.hash_start_positions[:] = 0
    brain.hash_start_positions[groups + 9] = 4
    return brain


def addresses(ids, weights, brain):
    w = weights.reshape(brain.hash_directions.shape)
    return (w[np.arange(ids.shape[1] - 1)[None, :], ids[:, :-1]].sum(1) +
            w[brain.hash_radius, ids[:, -1]]) % brain.local_D


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind",choices=("digits","dogs"))
    args=p.parse_args()
    kind=args.kind
    train,val,test=dataset(kind)
    side=train[0].shape[-1]
    classes=int(train[1].max())+1
    groups=classes*side**2
    alphabet=alphabet_for(groups)
    ntrain = 320000 if kind=="digits" else 360000
    ti, ty, _=make_queries(train,ntrain,groups,66,augment=(kind=="digits"))
    vi, vy, _=make_queries(val,12000,groups,67)
    xi, xy, noisy=make_queries(test,16000,groups,68)
    train_cases=prompts(ti,ty,alphabet)
    val_cases=prompts(vi,vy,alphabet)
    test_cases=prompts(xi,xy,alphabet)
    print(kind,"images",[len(d[0]) for d in (train,val,test)],"pixel train",ntrain,flush=True)
    trainer=ContinuousBallTrainer(make_brain(groups,alphabet),train_cases)
    valid=CaseMatrix(trainer.brain,val_cases,encode_targets=False)
    trainer.fit(warmup=105,hard_steps=135,check_every=10,learning_rate=0.22,validation=valid,verbose=True)
    compiled=trainer.compile()
    testing=CaseMatrix(trainer.brain,test_cases,encode_targets=False)
    forecast=trainer.hard_predict(testing)
    assert forecast[:100] == [compiled.compute_input(x) for x,y in test_cases[:100]]

    # Fit posterior probabilities from the same training data sent through learned hard routing.
    p=np.vstack([train[0][train[1]==i].mean(axis=0).ravel() for i in range(classes)])
    prior=np.clip(p.ravel(),0.005,0.995)
    seen=addresses(ti,trainer.weights,trainer.brain)
    width=trainer.brain.local_D
    table=np.bincount(seen,minlength=width)
    ones=np.bincount(seen,weights=ty.astype(float),minlength=width)
    np.savez_compressed(package_path/f"{kind}.npz",ones=ones,counts=table,prior=prior,side=side)
    save_brain(compiled,package_path/f"{kind}.json.gz")
    hold=addresses(xi,trainer.weights,trainer.brain)
    pred=np.array([x=="1" for x in forecast])
    b=prior[xi[:,0]]
    v=(ones[hold]+6*b)/(table[hold]+6)
    initial=trainer.quantize(trainer.initial)
    init_table,_=trainer.hard_table(initial)
    init=trainer.hard_predict(testing,initial,init_table)
    report=dict(kind=kind,total_test_queries=len(xy),hard_accuracy=float((pred==xy).mean()),
                hard_initial_accuracy=float((np.array([c=="1" for c in init])==xy).mean()),
                prob_accuracy=float(((v>=.5)==xy).mean()),
                prior_accuracy=float(((b>=.5)==xy).mean()),noisy_accuracy=float((noisy==xy).mean()),
                foreground_recall=float(pred[xy].mean()),checkpoint=trainer.best_step,
                train_images=len(train[0]),val_images=len(val[0]),test_images=len(test[0]),
                train_queries=ntrain, digit_shift_augmentation=(kind=="digits"))
    (path/f"{kind}_training.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
