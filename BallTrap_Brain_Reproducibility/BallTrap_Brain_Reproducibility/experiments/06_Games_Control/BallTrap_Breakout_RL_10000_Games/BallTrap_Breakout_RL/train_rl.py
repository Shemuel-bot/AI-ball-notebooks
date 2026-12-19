"""Reward-train a continuous Ball Trap policy on the custom Breakout simulator."""
import json
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent / "rl_breakout"))
import train_breakout as game
from ball_trap import BallTrapBrain, CaseMatrix, ContinuousBallTrainer, save_brain

ACTIONS = ("L", "S", "R")
GAMMA = 0.99
LAMBDA = 0.95
PADDLE_HIT_REWARD = 0.3
RL_TRAINING_GAMES = 10000
RL_ITERATIONS = 200
GAMES_PER_ITERATION = RL_TRAINING_GAMES // RL_ITERATIONS
EVALUATION_INTERVAL = 10


def softmax(values):
    shifted = values - np.max(values)
    exponents = np.exp(shifted)
    return exponents / exponents.sum()


def route_features(prompt, brain):
    ids = brain.input_indices(prompt)
    position = len(ids) - 1
    vocab = len(brain.alphabet)
    cols = [band * vocab + ids[j]
            for band, delta in enumerate(range(-brain.hash_radius, brain.hash_radius + 1))
            if 0 <= (j := position + delta) < len(ids)]
    return np.asarray(cols, dtype=np.int64)


class RelaxedPolicy:
    def __init__(self, trainer, initial_counts):
        self.trainer = trainer
        self.width = trainer.width
        self.weights = trainer.shadow.copy()
        self.route_shape = self.weights.shape
        self.neighbor_count = 4
        self.actions = ACTIONS
        self.actor = np.full((self.width, len(ACTIONS)), -0.1, dtype=np.float64)
        self.actor[:, 1] = 0.1
        classes = list(trainer.classes)
        counts = initial_counts.reshape(-1, trainer.n_classes)[:self.width]
        for action_index, action in enumerate(ACTIONS):
            if action in classes:
                class_index = classes.index(action)
                self.actor[:, action_index] += np.log1p(counts[:, class_index])
        self.critic = np.zeros(self.width, dtype=np.float64)
        self.optimizer = {
            "actor": self._adam_state(self.actor.shape),
            "critic": self._adam_state(self.critic.shape),
            "weights": self._adam_state(self.weights.shape),
        }
        self.update_count = 0

    @staticmethod
    def _adam_state(shape):
        return [np.zeros(shape), np.zeros(shape)]

    def evaluate(self, prompt):
        cols = route_features(prompt, self.trainer.brain)
        phase = float(self.weights[cols].sum())
        near, mass, derivative = self.trainer.spline(np.array([phase]), self.width)
        buckets = near[0]
        mix = mass[0]
        logits = mix @ self.actor[buckets]
        probabilities = softmax(logits)
        value = float(mix @ self.critic[buckets])
        return probabilities, value, (cols, buckets, mix, derivative[0])

    def act(self, prompt, rng):
        probabilities, value, cache = self.evaluate(prompt)
        action_index = int(rng.choice(len(ACTIONS), p=probabilities))
        return action_index, value, probabilities, cache

    def adam_step(self, name, parameter, gradient, rate):
        first, second = self.optimizer[name]
        self.update_count += 1
        first *= 0.9
        first += 0.1 * gradient
        second *= 0.999
        second += 0.001 * gradient**2
        t = self.update_count
        first_hat = first / (1 - 0.9**t)
        second_hat = second / (1 - 0.999**t)
        parameter += rate * first_hat / (np.sqrt(second_hat) + 1e-8)

    def update(self, observations, actions, returns, advantages, rate=0.003, entropy_bonus=0.01,
               epochs=4, batch_size=128, seed=12):
        rng = np.random.default_rng(seed)
        features = [route_features(obs, self.trainer.brain) for obs in observations]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        n = len(observations)
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                batch = order[start:start + batch_size]
                grad_actor = np.zeros_like(self.actor)
                grad_critic = np.zeros_like(self.critic)
                grad_weights = np.zeros_like(self.weights)
                scale = 1 / max(1, len(batch))
                for row in batch:
                    cols = features[row]
                    phase = float(self.weights[cols].sum())
                    near, mass, derivative = self.trainer.spline(np.array([phase]), self.width)
                    buckets, mix, deriv = near[0], mass[0], derivative[0]
                    probs = softmax(mix @ self.actor[buckets])
                    action_grad = advantages[row] * (np.eye(len(ACTIONS))[actions[row]] - probs)
                    action_grad += entropy_bonus * (-probs * (np.log(probs + 1e-12) +
                                                                  float(-(probs * np.log(probs + 1e-12)).sum())))
                    grad_actor[buckets] += scale * mix[:, None] * action_grad[None, :]
                    d_mix = self.actor[buckets] @ action_grad
                    grad_phase = float(d_mix @ deriv)
                    grad_weights[cols] += scale * grad_phase
                    prediction = float(mix @ self.critic[buckets])
                    value_error = returns[row] - prediction
                    grad_critic[buckets] += scale * 2 * value_error * mix
                self.adam_step("actor", self.actor, grad_actor, rate)
                self.adam_step("critic", self.critic, grad_critic, rate * 0.5)
                self.adam_step("weights", self.weights, grad_weights, rate * 0.25)
        return self

    def compile(self):
        trainer = self.trainer
        discrete = trainer.quantize(self.weights)
        table = trainer.template.copy()
        action_classes = [list(trainer.classes).index(action) for action in ACTIONS]
        chosen = np.argmax(self.actor, axis=1)
        table[trainer.active_slots[0]] = np.asarray(action_classes)[chosen]
        trainer.weights = discrete
        trainer.table = table
        return trainer.compile()


def potential(state):
    if state.vy <= 0:
        return 0.0
    return -abs(state.target() - state.paddle) / game.W


def collect_episode(seed, policy, use_teacher=False):
    rng = np.random.default_rng(seed)
    env = game.Game(seed)
    trajectory = []
    for _ in range(game.MAX_FRAMES):
        if env.done:
            break
        obs = env.observe()
        if use_teacher:
            action_index = ACTIONS.index(game.teacher_action(env))
            value = 0.0
        else:
            action_index, value, _, _ = policy.act(obs, rng)
        before_score = env.score
        before_lives = env.lives
        before_y, before_vy = env.ball_y, env.vy
        before_potential = potential(env)
        env.step(ACTIONS[action_index])
        reward = (env.score - before_score) - 5 * (before_lives - env.lives) - 0.002
        paddle_y = game.H - 1.5
        paddle_hit = before_vy > 0 and before_y < paddle_y <= env.ball_y and env.lives == before_lives
        if paddle_hit:
            reward += PADDLE_HIT_REWARD
        reward += 0.2 * (GAMMA * potential(env) - before_potential)
        if env.done and env.score == game.ROWS * game.COLS:
            reward += 20
        trajectory.append([obs, action_index, reward, value])
    return trajectory, env.score, env.lives


def advantages_for(episodes):
    observations, actions, returns, advantages = [], [], [], []
    for episode in episodes:
        advantage = 0.0
        episode_advantages = [0.0] * len(episode)
        episode_returns = [0.0] * len(episode)
        for i in range(len(episode) - 1, -1, -1):
            obs, action, reward, value = episode[i]
            next_value = episode[i + 1][3] if i + 1 < len(episode) else 0.0
            delta = reward + GAMMA * next_value - value
            advantage = delta + GAMMA * LAMBDA * advantage
            episode_advantages[i] = advantage
            episode_returns[i] = advantage + value
        for row, ret, adv in zip(episode, episode_returns, episode_advantages):
            observations.append(row[0])
            actions.append(row[1])
            returns.append(ret)
            advantages.append(adv)
    return observations, np.asarray(actions), np.asarray(returns), np.asarray(advantages)


def score_policy(policy, seeds):
    scores, lives = [], []
    for seed in seeds:
        _, score, remaining = collect_episode(seed, policy, use_teacher=policy is None)
        scores.append(score)
        lives.append(remaining)
    return float(np.mean(scores)), float(np.mean(lives)), float(np.mean(np.array(scores) == game.ROWS * game.COLS))


def main():
    rng = np.random.default_rng(game.SEED)
    demonstration_episodes = []
    for episode_id in range(160):
        trajectory, _, _ = collect_episode(game.SEED + episode_id, None, use_teacher=True)
        demonstration_episodes.append(trajectory)
    episode_ids = np.arange(len(demonstration_episodes))
    train_ids, validation_ids = train_test_split(
        episode_ids, test_size=0.15, random_state=game.SEED
    )
    demonstrations = [
        (row[0], ACTIONS[row[1]])
        for episode_id in train_ids
        for row in demonstration_episodes[episode_id]
    ]
    validation_examples = [
        (row[0], ACTIONS[row[1]])
        for episode_id in validation_ids
        for row in demonstration_episodes[episode_id]
    ]
    random.seed(game.SEED)
    np.random.seed(game.SEED)
    brain = BallTrapBrain(game.alphabet, list(ACTIONS), local_D=game.LOCAL_D,
                          max_input_len=len(demonstrations[0][0]), hash_radius=game.RADIUS,
                          cap=1, direction_range=game.LOCAL_D)
    imitation = ContinuousBallTrainer(brain, demonstrations)
    imitation.fit(warmup=35, hard_steps=45, check_every=5, learning_rate=0.22,
                  validation=CaseMatrix(imitation.brain, validation_examples, encode_targets=False),
                  verbose=False)
    _, counts, _ = imitation.soft_profile(imitation.shadow)
    policy = RelaxedPolicy(imitation, counts)

    test_seeds = list(range(100000, 100100))
    teacher_score = score_policy(None, test_seeds)
    random_scores = []
    for seed in test_seeds:
        env = game.Game(seed)
        random_gen = random.Random(seed)
        for _ in range(game.MAX_FRAMES):
            if env.done: break
            env.step(random_gen.choice(ACTIONS))
        random_scores.append(env.score)
    logs = []
    training_seeds = 200000
    for iteration in range(1, RL_ITERATIONS + 1):
        episodes = [collect_episode(training_seeds + iteration * 100 + j, policy)[0]
                    for j in range(GAMES_PER_ITERATION)]
        obs, actions, returns, advantages = advantages_for(episodes)
        policy.update(obs, actions, returns, advantages, rate=0.003,
                      entropy_bonus=0.01, epochs=4, batch_size=128,
                      seed=game.SEED + iteration)
        if iteration % EVALUATION_INTERVAL == 0 or iteration == RL_ITERATIONS:
            evaluation_seeds = test_seeds if iteration == RL_ITERATIONS else test_seeds[:25]
            score, mean_lives, win_rate = score_policy(policy, evaluation_seeds)
        else:
            score = mean_lives = win_rate = None
        log = {"iteration": iteration, "rollout_states": len(obs), "mean_return": float(np.mean(returns)),
               "evaluation_games": len(evaluation_seeds) if score is not None else 0,
               "test_mean_bricks": score, "test_mean_lives": mean_lives, "test_win_rate": win_rate}
        logs.append(log)
        print(json.dumps(log), flush=True)

    compiled = policy.compile()
    save_brain(compiled, Path(__file__).parent / "breakout_rl_brain.json.gz")
    np.savez_compressed(
        Path(__file__).parent / "breakout_rl_relaxed.npz",
        hash_weights=policy.weights,
        action_logits=policy.actor,
        value_table=policy.critic,
    )
    compiled_scores = []
    for seed in test_seeds:
        env = game.Game(seed)
        for _ in range(game.MAX_FRAMES):
            if env.done: break
            action = compiled.compute_input(env.observe())
            env.step(action if action in ACTIONS else "S")
        compiled_scores.append(env.score)
    report = {
        "training": "A2C policy-gradient updates through cubic-spline soft hash routing",
        "reward": f"+1 brick, +20 win, -5 lost life, -0.002/frame, +{PADDLE_HIT_REWARD} paddle hit, plus 0.2 scaled potential difference",
        "demonstration_states": len(demonstrations), "rl_training_games": RL_TRAINING_GAMES,
        "games_per_iteration": GAMES_PER_ITERATION, "rl_iterations": len(logs),
        "demonstration_validation_states": len(validation_examples),
        "test_seeds": len(test_seeds), "teacher_mean_bricks": teacher_score[0],
        "random_mean_bricks": float(np.mean(random_scores)),
        "final_relaxed_mean_bricks": logs[-1]["test_mean_bricks"],
        "final_relaxed_win_rate": logs[-1]["test_win_rate"],
        "compiled_mean_bricks": float(np.mean(compiled_scores)),
        "iterations": logs,
    }
    Path(__file__).parent.joinpath("breakout_rl_results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
