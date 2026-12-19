import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.linear_model import LogisticRegression

from package.diffuse import Diffusion, NEIGHBORS, STEPS, token_ids
from train import dataset, DOG_STYLES

path = Path(__file__).resolve().parent
delivery = Path("deliver")


def images_iou(generated, conditioning, reference, reference_labels):
    iou = np.empty(len(conditioning), dtype=float)
    for label in np.unique(conditioning):
        pick = conditioning == label
        a = generated[pick].reshape(pick.sum(), -1).astype(np.float32)
        b = reference[reference_labels == label].reshape((reference_labels == label).sum(), -1).astype(np.float32)
        intersect = a @ b.T
        union = a.sum(axis=1, keepdims=True) + b.sum(axis=1)[None, :] - intersect
        iou[pick] = (intersect / np.maximum(union, 1)).max(axis=1)
    return float(iou.mean())


def one_pass(model, labels, seed):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 2, size=(len(labels), model.side, model.side), dtype=np.uint8).astype(bool)
    groups = (labels[:, None, None] * model.side**2 + np.arange(model.side**2).reshape(model.side, model.side)).ravel()
    padded = np.pad(noise, ((0, 0), (1, 1), (1, 1)))
    patch = np.column_stack([
        padded[:, 1 + dy:1 + dy + model.side, 1 + dx:1 + dx + model.side].ravel()
        for dy, dx in NEIGHBORS
    ]).astype(np.int64)
    ids = token_ids(groups,np.full(len(groups),STEPS),patch,noise.ravel().astype(np.int64),model.groups)
    a = model.addresses(ids)
    p = (model.ones[a] + 6*model.prior[groups]) / (model.counts[a] + 6)
    return (rng.random(len(p)) < p).reshape(noise.shape)


def score(kind):
    train, _, test = dataset(kind)
    model = Diffusion(kind)
    categories = np.arange(train[1].max() + 1)
    n_per_class = 60 if kind == "digits" else 80
    labels = np.repeat(categories,n_per_class)
    if kind == "digits":
        judge = LogisticRegression(C=2,max_iter=600).fit(train[0].reshape(len(train[0]),-1),train[1])
        clean_accuracy = float(judge.score(test[0].reshape(len(test[0]),-1),test[1]))
    else:
        judge = None
        clean_accuracy = None
    raw_train = {sample.tobytes() for sample in train[0]}
    heldout_collision = sum(sample.tobytes() in raw_train for sample in test[0])
    results = {}
    for mode in ("single_pass","prior","hard","posterior"):
        images = one_pass(model,labels,408) if mode == "single_pass" else model.sample(labels,408,mode=mode)
        avg_iou = images_iou(images,labels,test[0],test[1])
        recognition = None if judge is None else int((judge.predict(images.reshape(len(images),-1))==labels).sum())
        results[mode] = dict(n=len(images),recognized=recognition,avg_best_iou=avg_iou,
                             distinct=len({i.tobytes() for i in images}),
                             exact_training_copies=sum(i.tobytes() in raw_train for i in images))
    return dict(test_identical_to_train=heldout_collision,reference_recognizer_accuracy=clean_accuracy,
                results=results)


def tile(image, scale):
    colors=np.where(image[:,:,None],[20,35,54],[239,243,251]).astype(np.uint8)
    return Image.fromarray(colors).resize((image.shape[1]*scale,image.shape[0]*scale),Image.Resampling.NEAREST)


def preview():
    fontfile="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    boldfile="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    title=ImageFont.truetype(boldfile,26)
    medium=ImageFont.truetype(boldfile,18)
    caption=ImageFont.truetype(fontfile,15)
    canvas=Image.new("RGB",(1000,574),"#fbfcfe")
    draw=ImageDraw.Draw(canvas)
    draw.text((27,16),"Ball Trap discrete diffusion",font=title,fill="#102842")
    draw.text((28,54),"12 reverse steps · each image starts as independent random bits",font=caption,fill="#48617a")
    draw.text((27,94),"Handwritten digits",font=medium,fill="#102842")
    generated=Diffusion("digits").sample(np.arange(10),144)
    for k,img in enumerate(generated):
        x=28+95*k
        canvas.paste(tile(img,10),(x,124))
        draw.text((x,208),f"Label {k}",font=caption,fill="#48617a")
    draw.text((27,258),"Dog line art",font=medium,fill="#102842")
    model=Diffusion("dogs")
    _, states=model.sample([0],144,return_steps=True)
    for i,t in enumerate((12,8,4,0)):
        x=28+188*i
        canvas.paste(tile(states[STEPS-t][0],7),(x,295))
        draw.text((x,470),f"Noise step {t}",font=caption,fill="#48617a")
    train,val,test=dataset("dogs")
    reference=next(im for im,label in zip(*test) if label==0)
    canvas.paste(tile(reference,7),(782,295))
    draw.text((782,470),"Held-out reference",font=caption,fill="#48617a")
    draw.text((28,521),"Samples shown at their native 8×8 and 24×24 resolution, enlarged for viewing.",font=caption,fill="#48617a")
    draw.text((28,547),"The dog reference was used for comparison after generation.",font=caption,fill="#48617a")
    canvas.save(delivery/"BallTrap_Diffusion_Results.png")


if __name__ == "__main__":
    report={kind:score(kind) for kind in ("digits","dogs")}
    (path/"generation.json").write_text(json.dumps(report,indent=2)+"\n")
    preview()
    print(json.dumps(report,indent=2),flush=True)
