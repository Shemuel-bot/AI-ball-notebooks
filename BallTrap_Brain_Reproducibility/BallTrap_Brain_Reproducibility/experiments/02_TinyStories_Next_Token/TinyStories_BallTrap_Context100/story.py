"""Generate a story with the trained TinyStories BallTrap."""
import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
import random
import re

import numpy as np
import tiktoken

BASE = 1315423911
MASK = (1 << 64) - 1


def mix(key):
    key = ((key ^ (key >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    key = ((key ^ (key >> 27)) * 0x94D049BB133111EB) & MASK
    return key ^ (key >> 31)


@dataclass(frozen=True)
class StoryResult:
    continuation: str
    new_tokens: int
    finish_reason: str
    context_matches: dict
    lagged_hash_matches: dict[int, int]


class Bank:
    def __init__(self, order, data):
        self.order = order
        self.keys = data[f"{order}_keys"]
        self.starts = data[f"{order}_starts"]
        self.tokens = data[f"{order}_tokens"]
        self.weights = data[f"{order}_weights"]

    def walk(self, address):
        # The deflectors for a context form a contiguous walk. Each emits a
        # candidate token and its weight. The endpoint stops the walk.
        begin, end = self.starts[address:address+2]
        return self.tokens[begin:end], self.weights[begin:end]

    def candidates(self, key):
        row = (key - 1) if self.order == 1 else mix(key) & (len(self.keys)-1)
        if int(self.keys[row]) != key:
            return (), ()
        return self.walk(row)


class StoryBrain:
    def __init__(self, path, *, context_window=None, hash_radius=None):
        with np.load(path, allow_pickle=False) as model:
            orders = model["orders"].tolist()
            trained_window = int(model["context_window"]) if "context_window" in model else orders[-1]
            trained_radius = int(model["hash_radius"]) if "hash_radius" in model else orders[-1]
            self.context_window = trained_window if context_window is None else context_window
            self.hash_radius = trained_radius if hash_radius is None else hash_radius
            if not 1 <= self.context_window <= trained_window:
                raise ValueError(f"Choose a context window of 1 to {trained_window} tokens.")
            if not 1 <= self.hash_radius <= trained_radius:
                raise ValueError(f"Choose a hash radius of 1 to {trained_radius} tokens.")
            self.depth = min(self.context_window, self.hash_radius)
            self.orders = [order for order in orders if order <= self.depth]
            self.banks = {order: Bank(order, model) for order in self.orders}
            self.to_model = model["gpt2_to_model"]
            self.to_gpt2 = model["model_to_gpt2"]
            self.hazard = model["hazard"]
            self.hazard_width = int(model["hazard_width"])
        self.bos = len(self.to_gpt2)
        self.encoder = tiktoken.get_encoding("gpt2")
        self.lag_banks = {}
        for distance in (50, 100):
            lag_path = Path(path).with_name(f"lag{distance}.npz")
            if self.depth >= distance and lag_path.is_file():
                with np.load(lag_path,allow_pickle=False) as lag:
                    self.lag_banks[distance] = Bank(100+distance,lag)
        guidance_path = Path(path).with_name("guidance.npz")
        self.topic_lift = None
        self.cue_ids = set()
        self.cast_tokens = set()
        if guidance_path.is_file():
            with np.load(guidance_path, allow_pickle=False) as guidance:
                self.topic_lift = guidance["lift"]
                self.cue_ids = set(np.flatnonzero(guidance["cues"]).tolist())
                self.cast_tokens = set(guidance["names"].tolist())
        self.end_word_token = self.single_token(" end")
        self.he_tokens = {self.single_token(word) for word in (" he", " He", "He", "his", " his", " His", " him")}
        self.she_tokens = {self.single_token(word) for word in (" she", " She", "She", " her", " Her", " herself")}

    def single_token(self, text):
        tokens = self.encoder.encode_ordinary(text)
        return tokens[0] if len(tokens) == 1 else None

    def story_guidance(self, prompt, history):
        anchors = list(dict.fromkeys(token for token in history if token in self.cue_ids))
        anchors.sort(reverse=True)
        if anchors and self.topic_lift is not None:
            topical = np.exp(self.topic_lift[anchors[:6]].mean(axis=0) * 0.06)
        else:
            topical = np.ones(len(self.to_gpt2))
        cast = set(history).intersection(self.cast_tokens)
        for name in re.findall(r"(?i:named|called) ([A-Z][a-z]+)", prompt):
            raw = self.single_token(" " + name)
            if raw is not None and self.to_model[raw] >= 2:
                cast.add(int(self.to_model[raw]))
        # Use words from the prompt as an optional cue for a single protagonist.
        words = set(re.findall(r"[a-z]+", prompt.lower()))
        male = bool(words & {"man","boy","brother","father","grandpa","he","his"})
        female = bool(words & {"woman","girl","sister","mother","grandma","she","her"})
        unlikely_pronouns = set()
        if male and not female:
            unlikely_pronouns = self.she_tokens
        elif female and not male:
            unlikely_pronouns = self.he_tokens
        return topical, cast, unlikely_pronouns


    def available(self, history):
        padded = [self.bos] * (self.depth - len(history)) + list(history[-self.depth:])
        key = 0
        choices = []
        for age, item in enumerate(reversed(padded), 1):
            key = (key + (item + 1) * POWERS[age-1]) & MASK
            if age in self.banks:
                tokens, weights = self.banks[age].candidates(key)
                if len(tokens):
                    choices.append((age, tokens, weights))
        return choices[::-1]

    def lagged_key(self, history, distance):
        return ((history[-distance] + 1) * POWERS[2] +
                (history[-2] + 1) * POWERS[1] + history[-1] + 1) & MASK

    def lagged_candidates(self, history, distance):
        bank = self.lag_banks.get(distance)
        if bank is None or len(history) < distance:
            return (), ()
        return bank.candidates(self.lagged_key(history,distance))

    def predict_id(self, raw_ids):
        history = [int(self.to_model[token]) for token in raw_ids[-self.depth:]]
        choices = self.available(history)
        return int(self.to_gpt2[choices[0][1][0]]) if choices else self.encoder.eot_token

    def generate(self, prompt, *, seed=42, max_new_tokens=360, min_new_tokens=80,
                 temperature=0.88, top_p=0.93):
        if not 0 <= min_new_tokens <= max_new_tokens:
            raise ValueError("Minimum new tokens must be between zero and the token limit.")
        if not temperature > 0 or not 0 < top_p <= 1:
            raise ValueError("Temperature must be positive and top_p must be in (0, 1].")
        rng = random.Random(seed)
        prompt_ids = self.encoder.encode_ordinary(prompt)
        ids = prompt_ids[:]
        history = [int(self.to_model[token]) for token in ids]
        output = []
        context_matches = Counter()
        lagged_matches = Counter()

        def result(reason):
            return StoryResult(self.encoder.decode(output), len(output), reason, dict(context_matches), dict(lagged_matches))

        seen7 = {tuple(ids[i:i+7]) for i in range(len(ids)-6)}
        seen5 = {tuple(ids[i:i+5]) for i in range(len(ids)-4)}
        recent = deque(ids[-64:], maxlen=64)
        prompt_content = Counter(
            model_id for model_id in history
            if model_id >= 75 and self.content_word(model_id)
        )
        topical, cast, unlikely_pronouns = self.story_guidance(prompt, history)
        original_cast = cast.copy()
        for index in range(max_new_tokens):
            choices = self.available(history[-self.depth:])
            if not choices:
                return result("no_emission")
            probabilities = defaultdict(float)
            for mass, (_, tokens, weights) in zip((0.82, 0.14, 0.04), choices):
                total = int(weights.sum(dtype=np.uint64))
                for token, weight in zip(tokens, weights):
                    probabilities[int(token)] += mass * int(weight)/total

            matched_distances = []
            for distance in self.lag_banks:
                lag_tokens, lag_weights = self.lagged_candidates(history,distance)
                if not len(lag_tokens):
                    continue
                matched_distances.append(distance)
                # Keep the primary weight on the most specific contiguous prediction.
                total = int(lag_weights.sum(dtype=np.uint64))
                for token, weight in zip(lag_tokens, lag_weights):
                    probabilities[int(token)] += 0.10 * int(weight)/total

            text_tail = self.encoder.decode(ids[-8:]).rstrip()
            tail = text_tail.rstrip('"\'”’')
            at_sentence_end = bool(tail) and tail[-1] in ".!?"
            hazard = self.hazard[min(len(ids)//self.hazard_width, len(self.hazard)-1)]
            ending_scale = min(10.0, max(0.07, hazard / 0.0045))
            if index < min_new_tokens or not at_sentence_end:
                probabilities.pop(0, None)
            elif 0 in probabilities:
                probabilities[0] *= ending_scale

            weighted = []
            for token, p in probabilities.items():
                if token == 1:
                    continue
                raw = int(self.to_gpt2[token])
                if len(ids) >= 6 and (*ids[-6:], raw) in seen7:
                    continue
                if len(ids) >= 4 and (*ids[-4:], raw) in seen5:
                    p *= 0.5
                if index < min_new_tokens and raw == self.end_word_token and re.search(r"(?:^|[.!?\n]\s*)The$", text_tail):
                    continue
                p *= topical[token]
                if token in cast:
                    p *= 1.65
                elif cast and token in self.cast_tokens and not text_tail.endswith(("named", "called")):
                    p *= 0.08 if len(cast) >= 2 else 0.24
                if raw in unlikely_pronouns and cast == original_cast:
                    p *= 0.35
                if token in prompt_content:
                    p *= 1.2 if recent.count(raw) >= 2 else 1.65
                weighted.append((token, p ** (1.0/temperature)))
            if not weighted:
                return result("no_emission")
            weighted.sort(key=lambda item: (-item[1], item[0]))
            cutoff = top_p * sum(weight for _, weight in weighted)
            retained = []
            subtotal = 0.0
            for token, weight in weighted:
                retained.append((token, weight))
                subtotal += weight
                if subtotal >= cutoff:
                    break
            draw = rng.random() * subtotal
            token = retained[-1][0]
            for candidate, weight in retained:
                draw -= weight
                if draw <= 0.0:
                    token = candidate
                    break
            if token == 0:
                return result("end_of_story")
            raw = int(self.to_gpt2[token])
            ids.append(raw)
            output.append(raw)
            context_matches[choices[0][0]] += 1
            lagged_matches.update(matched_distances)
            history.append(token)
            if token in self.cast_tokens:
                cast.add(token)
            recent.append(raw)
            if len(ids) >= 5:
                seen5.add(tuple(ids[-5:]))
            if len(ids) >= 7:
                seen7.add(tuple(ids[-7:]))
        return result("token_limit")

    def generate_story(self, prompt, *, seed=42, drafts=12, **options):
        """Sample independent drafts and return the best complete continuation."""
        if drafts < 1:
            raise ValueError("Choose at least one draft.")
        if drafts == 1:
            return self.generate(prompt,seed=seed,**options)
        rng = random.Random(seed)
        raw_prompt = self.encoder.encode_ordinary(prompt)
        mapped = [int(self.to_model[token]) for token in raw_prompt]
        _, cast, pronouns = self.story_guidance(prompt, mapped)
        cue_words = {
            self.encoder.decode([int(self.to_gpt2[token])]).strip().lower()
            for token in mapped if token in self.cue_ids
        }
        endings = re.compile(r"the end[.!]|the moral of the story|happily ever after",re.I)
        def score(result):
            text = result.continuation
            words = re.findall(r"[a-z]+",text.lower())
            total = max(len(words),1)
            words_set = set(words)
            raw = self.encoder.encode_ordinary(text)
            ids = [int(self.to_model[token]) for token in raw]
            new_cast = set(ids).intersection(self.cast_tokens) - cast
            used_cast = set(ids).intersection(cast)
            paragraphs = [part for part in re.split(r"\n+|(?<=[.!?]) +",text) if part.strip()]
            middle = text[:int(0.6 * len(text))]
            starts_over = text.lower().count("once upon a time")
            repeated4 = total - 3 - len(set(zip(words, words[1:], words[2:], words[3:])))
            value = 5.0 if result.finish_reason == "end_of_story" else 0.0
            value += 1.6 * len(cue_words & words_set) / max(len(cue_words),1)
            if cast:
                value += 1.5 * len(used_cast) / len(cast)
                value -= 0.7 * len(new_cast)
            elif len(new_cast) > 2:
                value -= 0.5 * (len(new_cast) - 2)
            if pronouns:
                value -= 3.5 * sum(token in pronouns for token in raw) / max(1,len(raw))
            value -= 1.5 * (text.count('"') % 2)
            value -= 1.4 * starts_over + 1.8 * len(endings.findall(middle))
            value -= 5.0 * max(0,repeated4) / total
            value += 0.07 * min(len(paragraphs),10)
            value -= 0.004 * max(0,result.new_tokens-220)
            return value

        result = self.generate(prompt,seed=seed,**options)
        best = score(result)
        for _ in range(drafts-1):
            candidate = self.generate(prompt,seed=rng.randrange(2**63),**options)
            candidate_score = score(candidate)
            if candidate_score > best:
                result,best = candidate,candidate_score
        return result

    def content_word(self, model_id):
        text = self.encoder.decode([int(self.to_gpt2[model_id])])
        return text.startswith(" ") and len(text) > 3 and text[1:].isalpha()


POWERS = [pow(BASE, i, 1 << 64) for i in range(100)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default="Once upon a time")
    parser.add_argument("--context-window", type=int, help="maximum preceding GPT-2 tokens to read")
    parser.add_argument("--hash-radius", type=int, help="maximum backward lookback in the hash")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drafts", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=360)
    parser.add_argument("--min-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.88)
    parser.add_argument("--top-p", type=float, default=0.93)
    parser.add_argument("--brain", type=Path, default=Path(__file__).with_name("story_brain.npz"))
    args = parser.parse_args()
    brain = StoryBrain(args.brain, context_window=args.context_window, hash_radius=args.hash_radius)
    result = brain.generate_story(args.prompt, seed=args.seed, drafts=args.drafts, max_new_tokens=args.max_tokens,
                            min_new_tokens=args.min_tokens, temperature=args.temperature, top_p=args.top_p)
    print(args.prompt + result.continuation)
    longest = max(result.context_matches, default=0)
    print(f"\n[{result.new_tokens} new tokens · {result.finish_reason} · longest exact context: {longest} · distance matches: {result.lagged_hash_matches}]")
