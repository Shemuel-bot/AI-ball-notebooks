# Ball Trap Breakout prototype

This project trains a Ball Trap brain to imitate a simple paddle controller in a custom grid Breakout simulator. The controller moves toward the predicted ball intercept while the ball is falling and tracks the ball while it rises. It is supervised imitation of that controller, not reinforcement learning.

The experiment generated 160 expert episodes. The held-out action accuracy was 93.1% over 19,200 states. In 100 new game seeds, the compiled model cleared an average of 3.25 of 40 bricks. A random left/stay/right policy cleared 4.23. The expert controller cleared 15.0 on the same seeds. The model returned an empty output on 77.0% of actions during its own game rollouts, and the simulator used stay as a fallback for those outputs. It did not win any games.

The model therefore learned to imitate expert actions on held-out demonstration states but did not yet play effectively in closed-loop games. The mismatch is consistent with the model encountering states that differ from its teacher-generated training data.

## Run

Install dependencies with `python -m pip install numpy scipy scikit-learn`, then run `python train_breakout.py`.
