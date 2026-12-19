# Public data and exact historical inputs

Bulk public datasets, binary preprocessed fixtures and trained checkpoints are deliberately not included. The original artifacts are available through the original source links in MANIFEST.json (each entry names the member and the exact target path). The public sources below are for obtaining upstream data; they are not a promise of identical historical subsets.

## Public upstream datasets and pretrained encoder

| Dataset | Public source | Usage |
|---|---|---|
| TinyStories | https://huggingface.co/datasets/roneneldan/TinyStories | Full-corpus and sampled story experiments. Some bundles already have download.py, verify_sources.py and tokenize_corpus.py; those are preserved. The dataset card identifies CDLA-Sharing-1.0. |
| Hendrycks MATH | https://github.com/hendrycks/math and https://huggingface.co/datasets/qwedsacf/competition_math | The authors link this public mirror; its combined split has 12,500 items. The original studies used separately supplied files with a different split, so use archived inputs for the exact historical experiment. |
| CIFAR-10 | https://www.cs.toronto.edu/~kriz/cifar.html | Original CIFAR cat/dog classes 3 and 5; the expanded classification studies additionally used separately prepared features. |
| Handwritten digits | https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html | The denoising trainers call sklearn.datasets.load_digits directly. |
| MobileNetV3-Small | https://pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html | Public ImageNet V1 encoder weights. The saved classification script expects mobilenet_v3_small-047dcff4.pth alongside itself. The downloader obtains the torchvision enum's original weight file. |
| Cats and dogs supplemental image data | https://www.microsoft.com/en-us/download/details.aspx?id=54765 | A public alternative source of cat/dog photos. **Not verified as the historical additional-image source.** Do not substitute it and claim reproduction of the original metrics. |

## Download examples

From the collection root, after installing the applicable dependencies:

```sh
python tools/download_public_datasets.py tinystories --split train --limit 100000 --format csv
python tools/download_public_datasets.py tinystories --split validation --format csv
python tools/download_public_datasets.py math --split train --format jsonl
python tools/download_public_datasets.py cifar10
python tools/download_public_datasets.py digits
python tools/download_public_datasets.py mobilenet
```

Output goes to data_cache/ (ignored by Git). For Hugging Face datasets the script records the resolved upstream revision and the number of exported rows. The archived full-corpus TinyStories download and verification scripts remain the preferred path when repeating those specific runs, since they contain their own preparation logic and checks.

## Recreating the historical samples and models

- The exact 40,000-story CSV is available separately: [tiny_stories_next_40k.csv](https://chatgpt.com/library?file_id=libfile_9ea8e5095ca08191b9356649d39f1968&account_id=a3f2237d-5d9b-4203-8a6f-59e8a8382a0d). This file is not embedded.
- The original specialist council bundle contained tiny_stories_val_1k.csv. It can be restored using the original archive and the helper below; its identity with other similarly named validation uploads has not been established.
- Original MATH parquet and JSONL inputs, along with prepared TinyStories NPZ inputs and model states, were omitted. To recover the exact files rather than approximate them with a new upstream download, use the original source links in MANIFEST.json and restore only the required members.
- The following were referenced by code but not found as exact named inputs in the 106 original sources: short_prompt_responses_20000(4).csv, tiny_stories_next_100k.csv, certain tiny_stories_val_1k(1).csv copies, cats_dogs/data.npz, embedded.npz and additional_embedded.npz for the expanded image experiment, and dog_gen/targets.py for several dog-rendering experiments. Some scripts also use previous-machine absolute paths. You will need the original source file or explicitly adapt the pipeline and report that change. No public replacement is represented as identical.
- Hand-created/deterministic synthetic fixtures, small held-out evaluation fixtures, raw results, seed logs and output examples were kept where present. They are not large public dataset dumps. Some JSON configs also include fitted parameters, retained to avoid losing original configuration or results.
- The 30-token compiled predictor package shipped the predictor and model arrays but not a standalone compilation program for that exact artifact. Its arrays remain recoverable from the original bundle; the lean copy does not guarantee rebuilding that exact model from code alone.
- The earlier source packages contain archived code and dependencies, not a verified complete runnable environment for every experiment. Use the original README in each folder and cross-check file names in MANIFEST.json.

## Recover an omitted artifact without committing it

Example (download the original BallTrap_Exact_100000_Stories.zip using its manifest link, or extract that original ZIP from the full category collection):

```sh
python tools/restore_artifacts.py --source BallTrap_Exact_100000_Stories.zip --list
python tools/restore_artifacts.py --source BallTrap_Exact_100000_Stories.zip --archive /path/to/BallTrap_Exact_100000_Stories.zip --pattern data_100000.npz
```

The restore tool checks original file size and member CRC, preserves the original archive-relative path under its experiment folder, and refuses to overwrite existing files unless explicitly requested. It will not download model checkpoints by itself. An explicit --pattern is required for restoration; use --list to review available members first.
