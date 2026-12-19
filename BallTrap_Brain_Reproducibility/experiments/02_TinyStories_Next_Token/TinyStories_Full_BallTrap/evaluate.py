import json
from pathlib import Path
import time

import numpy as np

from brain import BallTrap

ROOT = Path(__file__).resolve().parent
started = time.perf_counter()
brain = BallTrap(ROOT / "brain.npz")
raw = np.memmap(ROOT / "validation-0000.u16", dtype="<u2", mode="r")
assert len(raw) > 3 and raw[-1] == brain.encoder.eot_token
true = brain.to_model[raw]
bos_pad = np.full(3, brain.bos, dtype=np.int64)
padded = np.concatenate((bos_pad, true))
size = len(true)
last, prior, older = (padded[2:2+size].copy(),
                      padded[1:1+size].copy(), padded[:size].copy())
last[last == 0] = brain.bos
prior[(last == brain.bos) | (prior == 0)] = brain.bos
older[(prior == brain.bos) | (older == 0)] = brain.bos

base = last * brain.buckets
second_address = brain.offsets[1] + base + brain.directions[0, prior]
third_address = (brain.offsets[2] + base +
                 (brain.directions[1, prior] + brain.directions[2, older]) % brain.buckets)
all_addresses = (last, second_address, third_address)
all_emissions = [brain.emissions[address] for address in all_addresses]
assert np.all(brain.destinations == brain.sink)
unigram_prediction = np.maximum(all_emissions[0], 0)  # No emission defaults to EOS.
pred = unigram_prediction.copy()
use_2 = all_emissions[1] >= 0
use_3 = all_emissions[2] >= 0
pred[use_2] = all_emissions[1][use_2]
pred[use_3] = all_emissions[2][use_3]
use_counts = {
    '1':int((~use_2 & ~use_3).sum()),
    '2':int((use_2 & ~use_3).sum()),
    '3':int(use_3.sum())
}
# Cross-check the vectorized evaluation against the public walk-based predictor.
rng = np.random.default_rng(22)
for sample in rng.choice(size, size=2000, replace=False):
    p = raw[max(0, sample-3):sample].tolist()
    boundaries = [index for index, token in enumerate(p) if token == brain.encoder.eot_token]
    if boundaries:
        p = p[boundaries[-1] + 1:]
    assert brain.predict_id(p) == brain.to_gpt2[pred[sample]]

match = pred == true
known = true != 1
known_match = match & known
report_path = ROOT / "training_report.json"
report = json.loads(report_path.read_text())
report["validation"] = {
    "stories": int((true == 0).sum()), "targets": size,
    "correct": int(known_match.sum()), "top1_accuracy": float(known_match.mean()),
    "known_token_accuracy": float(known_match.sum() / known.sum()),
    "out_of_vocabulary": int((~known).sum()),
    "context_bank_chosen": use_counts,
    "one_token_only_accuracy": float(((unigram_prediction == true) & known).mean()),
    "evaluation_seconds": time.perf_counter() - started,
}
report_path.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report["validation"], indent=2))
