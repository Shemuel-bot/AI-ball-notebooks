import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

data_dir = Path("/workspace/scratch/08fc63100fc7/work/cats_dogs")
with np.load(data_dir/"data.npz", allow_pickle=False) as data, \
     np.load(data_dir/"embedded.npz", allow_pickle=False) as embedded, \
     np.load(data_dir/"additional_embedded.npz", allow_pickle=False) as extra:
    train_ids, val_ids = data["train_ids"], data["val_ids"]
    source_labels = data["train_labels"]
    test_labels = data["test_labels"]
    additional_x, additional_y = extra["features"], extra["labels"]

    train_x = np.concatenate((embedded["train"][train_ids], additional_x))
    train_y = np.concatenate((source_labels[train_ids], additional_y))
    val_x, val_y = embedded["train"][val_ids], source_labels[val_ids]
    test_x = embedded["test"]
    assert len(train_x) == 15999
    assert len(val_x) == 2000 and len(test_x) == 2000
    assert np.count_nonzero(test_labels == 3) == np.count_nonzero(test_labels == 5) == 1000

# CIFAR labels 3 and 5 denote cats and dogs. Use [cat, dog] as classes [0, 1].
train_y = (train_y == 5).astype(np.int64)
val_y = (val_y == 5).astype(np.int64)
test_y = (test_labels == 5).astype(np.int64)

# Choose regularization with validation accuracy only.
candidates = (0.001, 0.01, 0.1, 1, 10, 100)
validation_rows = []
models = {}
for c in candidates:
    scaler = StandardScaler()
    train_z = scaler.fit_transform(train_x)
    val_z = scaler.transform(val_x)
    model = LogisticRegression(C=c, max_iter=2000, solver="lbfgs", random_state=66)
    model.fit(train_z, train_y)
    models[c] = (scaler, model)
    pred = model.predict(val_z)
    validation_rows.append({
        "C": c,
        "correct": int((pred == val_y).sum()),
        "n": len(val_y),
        "accuracy": float(accuracy_score(val_y, pred)),
    })
    print(json.dumps(validation_rows[-1]), flush=True)

best = max(validation_rows, key=lambda row: (row["accuracy"], -row["C"]))
# Evaluate the model using exactly the same 15,999 training images used by BallTrap.
scaler, model = models[best["C"]]
test_z = scaler.transform(test_x)
prediction = model.predict(test_z)
matrix = confusion_matrix(test_y, prediction, labels=[0,1])
result = {
    "classifier": "StandardScaler + LogisticRegression",
    "selected_C": best["C"],
    "training_images_before_validation_refit": len(train_x),
    "validation_images": len(val_x),
    "final_fit_images": len(train_x),
    "test_images": len(test_y),
    "validation_sweep": validation_rows,
    "test_accuracy": float(accuracy_score(test_y, prediction)),
    "test_balanced_accuracy": float(balanced_accuracy_score(test_y, prediction)),
    "test_confusion_matrix_rows_true_cat_dog_cols_pred_cat_dog": matrix.tolist(),
    "test_cat_recall": float(matrix[0,0] / matrix[0].sum()),
    "test_dog_recall": float(matrix[1,1] / matrix[1].sum()),
}
Path(__file__).with_name("standard_classifier_metrics.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result, indent=2), flush=True)
