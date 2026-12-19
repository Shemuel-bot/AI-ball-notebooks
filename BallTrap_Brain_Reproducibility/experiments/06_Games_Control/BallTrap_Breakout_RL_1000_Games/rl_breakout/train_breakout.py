import json
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).parent))
from ball_trap import BallTrapBrain, CaseMatrix, ContinuousBallTrainer, save_brain

W, H = 12, 16
ROWS, COLS = 5, 8
MAX_FRAMES = 600
SEED = 4026
RADIUS = 15
LOCAL_D = 4096

# Create a distinct one-character token for every discrete feature value.
categories = []
def add_category(name, n):
    start = len(categories)
    categories.extend((name, i) for i in range(n))
    return lambda value: chr(0xE000 + start + int(value))
brick_token = add_category("brick", 2)
x_token = add_category("ball_x", W)
y_token = add_category("ball_y", H)
vx_token = add_category("ball_vx", 5)
vy_token = add_category("ball_vy", 2)
paddle_token = add_category("paddle_x", W)
target_token = add_category("target_x", W)
alphabet = [chr(0xE000 + i) for i in range(len(categories))]

class Game:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.bricks = np.ones((ROWS, COLS), dtype=np.uint8)
        self.score = 0
        self.lives = 3
        self.paddle = W / 2
        self.ball_x = W / 2
        self.ball_y = H - 3
        self.vx = self.rng.choice((-0.24, 0.24))
        self.vy = -0.30
        self.done = False

    def target(self):
        if self.vy < 0:
            return self.ball_x
        t = (H - 1.5 - self.ball_y) / self.vy
        projected = self.ball_x + self.vx * max(0, t)
        period = 2 * (W - 1)
        folded = projected % period
        return folded if folded <= W - 1 else period - folded

    def observe(self):
        b = self.target()
        tokens = [brick_token(v) for v in self.bricks.ravel()]
        tokens += [x_token(min(W-1, int(self.ball_x))),
                   y_token(min(H-1, int(self.ball_y))),
                   vx_token(int(np.clip(round(self.vx / .12) + 2, 0, 4))),
                   vy_token(int(self.vy > 0)),
                   paddle_token(min(W-1, int(self.paddle))),
                   target_token(min(W-1, int(b)))]
        return "".join(tokens)

    def step(self, action):
        # L/S/R move the paddle one small increment per frame.
        self.paddle = float(np.clip(self.paddle + {"L": -.38, "S": 0, "R": .38}[action], 1.3, W-1.3))
        old_y = self.ball_y
        self.ball_x += self.vx
        self.ball_y += self.vy
        if self.ball_x < .2 or self.ball_x > W-.2:
            self.ball_x = float(np.clip(self.ball_x, .2, W-.2))
            self.vx *= -1
        if self.ball_y < .2:
            self.ball_y = .2
            self.vy = abs(self.vy)
        if self.vy < 0:
            col = int(np.clip(self.ball_x / (W / COLS), 0, COLS-1))
            row = int(np.clip((self.ball_y - .7) / .82, 0, ROWS-1))
            if self.bricks[row, col]:
                self.bricks[row, col] = 0
                self.score += 1
                self.vy = abs(self.vy)
                if self.score == ROWS * COLS:
                    self.done = True
        paddle_y = H - 1.5
        if self.vy > 0 and old_y < paddle_y <= self.ball_y:
            if abs(self.ball_x - self.paddle) <= 1.55:
                offset = (self.ball_x - self.paddle) / 1.55
                self.vx = float(np.clip(self.vx + .20 * offset, -.48, .48))
                self.vy = -max(.26, abs(self.vy))
            else:
                self.lives -= 1
                if self.lives <= 0:
                    self.done = True
                else:
                    self.ball_x, self.ball_y = self.paddle, H-3
                    self.vx = self.rng.choice((-.24, .24))
                    self.vy = -.30


def teacher_action(game):
    target = game.target()
    if target < game.paddle - .20: return "L"
    if target > game.paddle + .20: return "R"
    return "S"

def rollout(seed, policy, collect=False):
    game = Game(seed)
    examples = []
    for _ in range(MAX_FRAMES):
        if game.done: break
        obs = game.observe()
        action = teacher_action(game) if policy is None else policy(obs)
        if collect: examples.append((obs, action))
        game.step(action)
    return examples, game.score, game.lives

def main():
    episodes = 160
    episode_data = []
    for i in range(episodes):
        examples, _, _ = rollout(SEED + i, None, collect=True)
        episode_data.append(examples)
    ids = np.arange(episodes)
    train_ids, test_ids = train_test_split(ids, test_size=.2, random_state=SEED)
    train_ids, val_ids = train_test_split(train_ids, test_size=.2, random_state=SEED)
    flatten = lambda ix: [row for i in ix for row in episode_data[i]]
    train, val, test = flatten(train_ids), flatten(val_ids), flatten(test_ids)
    random.seed(SEED)
    np.random.seed(SEED)
    brain = BallTrapBrain(alphabet, list("LSR"), local_D=LOCAL_D, max_input_len=len(train[0][0]),
                          hash_radius=RADIUS, cap=1, direction_range=LOCAL_D)
    trainer = ContinuousBallTrainer(brain, train)
    validation = CaseMatrix(trainer.brain, val, encode_targets=False)
    trainer.fit(warmup=35, hard_steps=45, check_every=5, learning_rate=.22,
                validation=validation, verbose=True)
    compiled = trainer.compile()
    save_brain(compiled, Path(__file__).parent / "breakout_brain.json.gz")
    test_matrix = CaseMatrix(trainer.brain, test, encode_targets=False)
    pred = trainer.hard_predict(test_matrix)
    exact = float(np.mean(np.array(pred) == np.array([a for _,a in test])))
    compiled_preds = [compiled.compute_input(prompt) for prompt, _ in test]
    print("compiled_match", float(np.mean(np.array(compiled_preds) == np.array(pred))),
          "compiled_examples", [repr(x) for x in compiled_preds[:12]], flush=True)

    invalid_actions = [0, 0, []]
    def model_policy(obs):
        invalid_actions[1] += 1
        action = compiled.compute_input(obs)
        if action not in {"L", "S", "R"}:
            invalid_actions[0] += 1
            if len(invalid_actions[2]) < 10:
                invalid_actions[2].append(repr(action))
            return "S"
        return action
    outcomes = [rollout(90000+i, model_policy)[1:] for i in range(100)]
    teacher = [rollout(90000+i, None)[1:] for i in range(100)]
    rng = random.Random(77)
    random_outcomes = [rollout(90000+i, lambda _obs: rng.choice("LSR"))[1:] for i in range(100)]
    report = {
        "game": "custom grid Breakout with 40 destructible bricks, paddle, walls, and three lives",
        "training_policy": "move toward predicted ball intercept, or track the ball while it travels upward",
        "episodes": episodes, "train_states": len(train), "validation_states": len(val), "test_states": len(test),
        "radius": RADIUS, "local_D": LOCAL_D, "best_step": trainer.best_step,
        "action_accuracy": exact,
        "teacher_mean_bricks": float(np.mean([x[0] for x in teacher])),
        "model_mean_bricks": float(np.mean([x[0] for x in outcomes])),
        "random_mean_bricks": float(np.mean([x[0] for x in random_outcomes])),
        "teacher_win_rate": float(np.mean([x[0] == ROWS*COLS for x in teacher])),
        "model_win_rate": float(np.mean([x[0] == ROWS*COLS for x in outcomes])),
        "random_win_rate": float(np.mean([x[0] == ROWS*COLS for x in random_outcomes])),
        "model_mean_lives": float(np.mean([x[1] for x in outcomes])),
        "model_invalid_action_rate": invalid_actions[0] / max(1, invalid_actions[1]),
        "invalid_action_examples": invalid_actions[2],
    }
    Path(__file__).parent.joinpath("breakout_results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__": main()
