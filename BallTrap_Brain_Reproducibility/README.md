# BallTrap Brain — lean reproducibility collection

This is the repository-sized version of the 106 files cited by the November 26, 2026 BallTrap Brain experiment catalogue. **All of the Python, Jupyter and C++ source members are preserved byte-for-byte**, including original notebook outputs. The seven categories are under experiments/, then the original package name; within each package the original relative paths are retained.

## What is included

- 1,031 original members from the 106 cited source files, including code, notebooks, raw results, reports, JSON configurations, CSV/TXT/log files and small tokenizer or synthetic-data fixtures.
- 13 additional saved supporting source/log files for the manual character, whole-sequence, trainer and five-context experiments; these are clearly distinguished in MANIFEST.json. The supplementary optimized HashTrainer notebook is a similarly named saved version, not a verified match to the benchmark's original notebook hash.
- Existing requirements.txt files (including six identical pinned specifications and three unpinned specifications), plus a consolidated pinned requirements.txt at the root.
- Public dataset links/download helper (DATASETS.md and tools/download_public_datasets.py), exact-artifact recovery helper (tools/restore_artifacts.py), integrity checker (tools/verify_collection.py) and Git ignore rules.
- Original experiment catalogue and a machine-readable inventory of every original member, including deliberately omitted artifacts.

## What was removed

389 original members: 361 binary/checkpoint artifacts, 26 public/processed data inputs, and two result PNGs. Large public corpus dumps, trained binary model weights, and deflector tables are not embedded. Their original package links and member locations are recorded in MANIFEST.json. The tiny even/odd hand-set JSON configuration and one small vocabulary NPZ are retained, as are tokenizer assets and small text fixtures. Existing mixed JSON result/configuration files are not edited simply because they contain some parameters.

## Start

Use Python 3.12. The root requirements file pins the four dependencies recorded in six original experiments; remaining pins are inferred direct dependency versions from imports, available environment versions, and compatible releases. **They are not an exact lock of each experiment's historical environment and the full combined installation has not been tested.** For a particular experiment, prefer its original requirements first. For CPU-only PyTorch on Windows or Linux, see https://pytorch.org/get-started/previous-versions/ for the matching torch 2.9.1 / torchvision 0.24.1 CPU wheels. C++ programs need an appropriate compiler; Jupyter notebooks need a local notebook environment.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/verify_collection.py
```

Read DATASETS.md before running an experiment. Then change into the appropriate original package folder and follow its README. Several archived programs reference historical scratch paths or compiled models; those scripts are preserved rather than silently patched, and the exact-artifact helper or the original saved environment may be needed. Code-only or model-only artifacts do not turn into complete, runnable training experiments merely by being packaged.

## Verification scope

The retained original and supplementary files were compared against their original bytes by SHA-256, and the ZIP was checked for integrity. All retained Python source files passed Python 3.12 AST parsing, and all notebook JSON files parsed. The restoration helper was tested against the original root_checkpoint.npz and returned identical bytes; the digits exporter produced 1,797 rows. Remote downloads and the complete dependency installation were not tested. This verifies preservation, not whether the experiments were rerun or whether their results can be regenerated from the lean collection alone. Consult DATASETS.md for known missing inputs and MANIFEST.json for exact source links, original member paths and restoration information.
