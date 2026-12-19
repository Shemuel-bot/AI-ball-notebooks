# Ball Trap Breakout reinforcement learning

This package trains a relaxed Ball Trap policy with an actor head and value table. It first learns from expert demonstrations, then runs on-policy A2C-style actor-critic updates through cubic-spline soft hash routing. The policy chooses left, stay, or right. The compiled hard Ball Trap brain and relaxed parameters are both included.

The environment is a custom 12-by-16 grid Breakout simulator with 40 bricks and three lives. This is not Atari Breakout.

## 10,000-game results

On 100 held-out seeds, the relaxed policy averaged **7.34 bricks per game** with a **0% win rate**. The compiled hard brain averaged **4.47 bricks**. Random actions averaged **4.38 bricks**, while the heuristic teacher averaged **15.00**.

The RL phase used **10,000 games**, in batches of 50 games over 200 policy updates, initialized from 81,600 expert demonstration states. The reward was +1 per brick, +20 for clearing the board, -5 per lost life, -0.002 per frame, **+0.3 per paddle hit**, plus a small paddle-position shaping term. The demonstration validation split was held out by game episode.

The relaxed policy did better than random play but did not clear a board. Hard compilation reduced its score further, indicating a meaningful relaxation-to-hard gap remains.

## Run

Install dependencies with `python -m pip install numpy scipy scikit-learn`, then run `python train_rl.py` from this directory. The script saves relaxed parameters, a compiled Ball Trap brain, and JSON metrics. The included checkpoint files are the results of the 10,000-game run.
