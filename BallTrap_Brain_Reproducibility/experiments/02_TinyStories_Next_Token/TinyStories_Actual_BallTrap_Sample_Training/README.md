# TinyStories next-token fit using the BallTrap notebook trainer

This experiment runs the original `BudgetedTrainer` and deflector compiler from the included `BallTrap_Trainer_and_Compiler.ipynb` with a 100-token input window and hash radius of 100. GPT-2 token IDs are mapped to the same 4,096-entry vocabulary as the earlier Context100 run. A private-use character represents each token ID so the trainer can use its normal character interface. Each example contains a padded 100-token history and a single next-token target.

The two runs draw fixed, uniform training samples from all four TinyStories training shards. A separate sample of 4,096 targets comes from the official validation split. Reported sample accuracy includes examples with conflicting inputs and targets outside the vocabulary. The training process may discard these rows, but the score still counts them.

The compiled checkpoint is from the 1,024-example run. Inference follows the compiled deflectors. The runner reports that there is no prediction if the brain produces an empty output or an invalid token.

```sh
python -m pip install numpy tiktoken
python predict_sample.py "Once upon a time there was an old man named Gary."
```

The JSON reports include both runs and their held-out scores. The full training split of 473,992,236 targets was not fitted by the notebook trainer. Its implementation allocates an occurrence index for every input position and every applicable relative offset. A 100-position encoding of this split would require about 37 TB for those indices alone, before the count table and Python objects. These results measure fit to the stated samples.

To rerun the 1,024-example experiment, use the four `train-*.u16` shards and `validation-0000.u16` from the Context100 training data. The notebook uses a C++ compiler available as `g++` to score candidates.

```sh
python fit_notebook.py --notebook BallTrap_Trainer_and_Compiler.ipynb --data /path/to/tokenized --vocab vocab.npz --examples 1024 --buckets 8192 --sweeps 1 --report reproduced.json --save-brain reproduced_brain.json.gz
```
