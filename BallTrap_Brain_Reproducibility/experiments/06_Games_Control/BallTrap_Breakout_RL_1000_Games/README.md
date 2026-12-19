# Ball Trap Breakout reinforcement learning

This package extends the relaxed hash router with a three-action actor head and value table. It initializes the router from expert demonstrations, then applies actor-critic policy-gradient updates through cubic-spline routing. Each update collects games from the current policy, so training includes states it visits itself. The action distribution always selects left, stay, or right.

The environment is a custom 12-by-16 grid Breakout simulator with 40 bricks and three lives. This is not Atari Breakout.

## Latest test results

The relaxed policy averaged 7.00 bricks on 100 held-out seeds, compared with 4.38 for random actions and 15.0 for the heuristic teacher. After compiling to hard routing, the brain averaged 5.72 bricks. Neither learned version won a game.

Training used 1,000 on-policy games over 20 iterations, with 50 games per iteration, after initialization from 81,600 expert demonstration states. The reward adds +1 per brick, +20 for clearing the board, -5 per lost life, -0.002 per frame, +0.3 per paddle hit, and a small paddle-position shaping term.

## Run

Install dependencies with `python -m pip install numpy scipy scikit-learn`, then run `python train_rl.py` from this directory. The script saves relaxed parameters, a compiled Ball Trap brain, and JSON metrics.
