# Ball Trap chess move prediction prototype

This experiment trains the relaxed Ball Trap trainer, compiles it to a hard brain, then predicts one UCI move from a chess position.

The dataset contains 160 generated legal games and 10,990 positions. Each target move follows a simple heuristic that prefers captures, promotions, checks, and central squares, with seeded random tie-breaking. Games are split into training, validation, and test sets.

The test set contains 2,206 positions from 32 held-out games. The hard model achieved 14.6% exact move accuracy. It produced a syntactically valid UCI move on 65.0% of positions and a legal move on 19.7% of positions.

This measures imitation of the synthetic move-selection policy. It does not measure playing strength against humans or chess engines. The low legal-move rate means this first model is not yet a usable chess player.

## Run

Install dependencies with `python -m pip install numpy scikit-learn python-chess`, then run `python train_chess_model.py`.
