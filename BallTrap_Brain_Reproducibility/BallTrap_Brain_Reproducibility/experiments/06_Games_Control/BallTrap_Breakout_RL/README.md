# Ball Trap Breakout reinforcement learning

This package extends the relaxed hash router with a three-action actor head and a value table. It initializes the router from expert demonstrations, then applies actor-critic policy-gradient updates through the cubic-spline routing weights. Each update collects fresh games from the current policy, so training includes the states the model visits itself. The action distribution always selects left, stay, or right.

The environment is a custom 12-by-16 grid Breakout simulator with 40 bricks and three lives. This is not the Atari Breakout game.

## Test results

The final relaxed policy averaged 6.95 bricks on 100 held-out seeds, compared with 4.38 for random actions and 15.0 for the heuristic teacher. The compiled hard brain averaged 6.38 bricks. Neither learned policy won a game. This is a modest improvement over random play and remains well below the teacher.

Training used 81,600 expert demonstration states for initialization, then 15 actor-critic iterations with 32 on-policy games per iteration. Rewards were +1 per brick, +20 for clearing the board, -5 per lost life, -0.002 per frame, plus a small paddle-position shaping term.

## Run

Install dependencies with `python -m pip install numpy scipy scikit-learn`, then run `python train_rl.py` from this directory. The script saves a relaxed parameter checkpoint, compiled Ball Trap brain, and JSON metrics.
