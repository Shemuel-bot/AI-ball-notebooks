import random
import math
import copy

def TokenizeInput(input, alphabet):
    input_str = str(input)
    matches = []

    for order, item in enumerate(alphabet):
        item_str = str(item)
        if not item_str:
            continue

        # Loop to find ALL occurrences of the item instead of just the first
        start_pos = 0
        while True:
            index = input_str.find(item_str, start_pos)
            if index == -1:
                break

            matches.append((index, -len(item_str), order, item))

            # Move start position forward by 1 to continue searching the rest of the string
            # (Adding 1 instead of len(item_str) allows it to safely catch overlapping patterns)
            start_pos = index + 1

    # Sorts by starting index, then by longest string, then by original order
    matches.sort(key=lambda match: (match[0], match[1], match[2]))

    non_overlapping_items = []
    last_end_index = 0

    for match in matches:
        start_index = match[0]
        length = -match[1]  # The length was stored as a negative number
        item = match[3]

        # Only add the token if it doesn't overlap with the previously added token
        if start_index >= last_end_index:
            non_overlapping_items.append(item)
            last_end_index = start_index + length
    #print(non_overlapping_items)
    return non_overlapping_items

class Ball_Trap_Brain:
    def __init__(self, deflectors, bounce, alphabet, output, holes_multiplier=1, direction_range=10):
        self.output = output
        self.holes_multiplier = holes_multiplier
        self.ball_energy = bounce*2
        self.alphabet = alphabet
        # Each alphabet token gets its own integer direction in
        # [-direction_range, direction_range] instead of only +-1. A wider range
        # gives travel()'s leave-one-out, position-weighted sum far more
        # resolution to separate tokens by -- with only +-1, two different tokens
        # were indistinguishable to the sum beyond their single bit of sign, which
        # was a capacity bottleneck independent of (and compounding) the
        # order-invariance one that position weighting alone fixes.
        self.direction_range = direction_range
        self.alphabet_directions = self.choose_alphabet_direction(len(alphabet))
        self.alphabet_start_positions = self.start_positions(len(alphabet), deflectors)
        self.deflectors_list = [[random.randint(0, deflectors-1), bounce] for i in range(deflectors)]
        self.set_holes(output, deflectors, self.holes_multiplier)

    def set_holes (self, output, deflectors, holes_multiplier):
        for i in range(len(output)):
          for j in range(holes_multiplier):
            self.deflectors_list[random.randint(0, deflectors-1)][1] = output[i]

    def choose_alphabet_direction(self, alphabet):
        return [random.randint(-self.direction_range, self.direction_range) for _ in range(alphabet)]

    def start_positions(self, alphabet, deflectors):
        return [random.randint(0, deflectors-1) for i in range(alphabet)]


    def compute_input(self, input):
        directions = []
        positions = []
        travel = []
        input_arr = TokenizeInput(input, self.alphabet)

        for i in input_arr:
            if i in self.alphabet:
                index = self.alphabet.index(i)
                directions.append(self.alphabet_directions[index])
                positions.append(self.alphabet_start_positions[index])

        for i in range(len(directions)):
            travel.append(self.travel(copy.copy(directions), positions[i], i))


        return self.ricochet(travel, 10, self.ball_energy)

    def ricochet(self, travel, cap, ball_energy):
        output = []
        dl = self.deflectors_list
        n = len(dl)

        for t in travel:
            # normalize index using modulo (handles large or negative values)
            new_idx = t % n
            cap_idx = 0
            be = ball_energy

            while be > 0 and cap_idx < cap:
                dest, val = dl[new_idx]
                distance = abs(dest - new_idx)

                if not isinstance(val, int):
                    output.append(val)
                    be += 1
                    be -= distance
                    new_idx = dest
                    cap_idx += 1
                    continue

                be += val
                be -= distance
                new_idx = dest
                cap_idx += 1

        return output

    def compute_deflectors(self, input):
        """
        Processes input exactly like compute_input but returns an array
        of all deflectors hit during the ball's travel.
        """
        directions = []
        positions = []
        travel = []
        input_arr = TokenizeInput(input, self.alphabet)

        for i in input_arr:
            if i in self.alphabet:
                index = self.alphabet.index(i)
                directions.append(self.alphabet_directions[index])
                positions.append(self.alphabet_start_positions[index])

        for i in range(len(directions)):
            travel.append(self.travel(copy.copy(directions), positions[i], i))

        # Passes the standard cap of 10 and the current ball_energy
        return self.ricochet_deflectors(travel, 10, self.ball_energy)

    def ricochet_deflectors(self, travel, cap, ball_energy):
        """
        Modified ricochet logic that records and returns the deflectors
        hit instead of the output values.
        """
        deflectors_hit = []
        dl = self.deflectors_list
        n = len(dl)

        for t in travel:
            # normalize index using modulo (handles large or negative values)
            new_idx = t % n
            cap_idx = 0
            be = ball_energy

            while be > 0 and cap_idx < cap:
                dest, val = dl[new_idx]

                # Append the deflector's details to our tracking array
                deflectors_hit.append(new_idx)

                distance = abs(dest - new_idx)

                if not isinstance(val, int):
                    be += 1
                    be -= distance
                    new_idx = dest
                    cap_idx += 1
                    continue

                be += val
                be -= distance
                new_idx = dest
                cap_idx += 1

        return deflectors_hit

    def travel(self, directions, position, index):
        # Linear position weighting: weight token j's direction by (j+1) instead of
        # a flat, order-invariant sum. This means swapping two positions changes the
        # total (unless their directions happen to be equal), breaking the old
        # collision where every anagram of the same characters produced the exact
        # same travel value -- and therefore the exact same output -- regardless of
        # order. Skip index-in-place rather than pop()+re-sum, so the weights (j+1)
        # still refer to true sequence positions rather than shifted ones.

        # Normalized by the sum of weights actually used (i.e. excluding `index`)
        # instead of left as a raw sum. With a raw sum, the weight (j+1) grows with
        # sequence length, so `total`'s typical magnitude grows roughly quadratically
        # with the number of tokens (worst case exactly quadratic, when directions are
        # all the same sign) -- for long inputs this blows `total` up to many multiples
        # of len(deflectors_list), so the `% n` in ricochet() effectively randomizes the
        # starting deflector regardless of actual token content, and the raw, un-wrapped
        # `distance` hop at that near-random start can drain most of ball_energy on the
        # very first step. Both effects make long sequences increasingly likely to never
        # reach a hole at all, collapsing the output down to only the few trajectories
        # that get lucky -- often just one. Dividing by the weight sum keeps `total`'s
        # magnitude bounded to roughly [-direction_range, direction_range] regardless of
        # sequence length (it's a weighted *average*, not a weighted *sum*), while still
        # preserving order-sensitivity: swapping two positions still changes the result
        # whenever their directions differ.
        total = 0
        weight_sum = 0
        for j, d in enumerate(directions):
            if j == index:
                continue
            weight = j + 1
            total += d * weight
            weight_sum += weight
        if weight_sum > 0:
            # Round back to an int: `position` (and the value this function returns)
            # is used directly as a deflector index downstream (`t % n` in ricochet()),
            # which requires an int -- the normalization above only needs to keep the
            # *magnitude* bounded, not switch the representation to floats.
            total = round(total / weight_sum)
        position += total
        return position

    def display_deflectors(self):
        for i, deflect in enumerate(self.deflectors_list):
            print(f"Deflector {i}: {deflect}")

    def clone(self):
      # Create a lightweight dummy instance
      new_brain = Ball_Trap_Brain(1, self.ball_energy // 2, self.alphabet, self.output,
                                   self.holes_multiplier, self.direction_range)

      # Fast shallow copy of the 10,000 elements
      new_brain.deflectors_list = [[d, v] for d, v in self.deflectors_list]
      new_brain.alphabet_directions = self.alphabet_directions[:]
      new_brain.alphabet_start_positions = self.alphabet_start_positions[:]

      return new_brain

    def shift_alphabet(self):
        random.shuffle(self.alphabet)
        for i in range(len(self.deflectors_list)):
          if self.deflectors_list[i][1] in self.output:
            idx = self.output.index(self.deflectors_list[i][1])
            self.deflectors_list[i][1] = self.alphabet[idx]

    def Mutate(self, individual_probability=0.1, probability=0.05):
        if random.random() < individual_probability:
            for i in range(len(self.deflectors_list)):
                  if random.random() < probability:
                      self.deflectors_list[i][0] = random.randint(0, len(self.deflectors_list)-1)

            for i in range(len(self.deflectors_list)):
                 if random.random() < probability:
                     self.deflectors_list[random.randint(0, len(self.deflectors_list)-1)][1] = random.choice(self.output)

            for i in range(len(self.alphabet_directions)):
                 if random.random() < probability:
                     self.alphabet_directions[i] = random.randint(-self.direction_range, self.direction_range)

            for i in range(len(self.alphabet_start_positions)):
                  if random.random() < probability:
                      self.alphabet_start_positions[i] = random.randint(0, len(self.deflectors_list)-1)

            if random.random() < probability:
                  self.set_holes(self.output, len(self.deflectors_list), self.holes_multiplier)

        return self

import math
import random
from collections import Counter


class WholeSequenceTrajectoryTrainer:
    """Train an unmodified Ball_Trap_Brain with complete input->output pairs.

    Learns a (possibly context-specific) output string for each input-ball start
    position, then compiles those strings into the existing deflector graph.
    A ball emits at most 10 characters, matching the notebook's ricochet cap.
    """

    def __init__(self, brain, seed=0):
        self.brain = brain
        self.rng = random.Random(seed)
        self.routes = {}
        self.solution_mode = None
        self.solver_nodes = 0
        self.restarts = 0

    def _tokens(self, text):
        tokens = TokenizeInput(text, self.brain.alphabet)
        if ''.join(tokens) != text or any(len(t) != 1 for t in tokens):
            raise ValueError('Input has characters not in the alphabet, or alphabet is not character-level')
        if not tokens:
            raise ValueError('Empty input cannot emit anything in this architecture')
        return tokens

    def roots(self, text):
        arr = self._tokens(text)
        indexes = [self.brain.alphabet.index(c) for c in arr]
        directions = [self.brain.alphabet_directions[i] for i in indexes]
        positions = [self.brain.alphabet_start_positions[i] for i in indexes]
        n = len(self.brain.deflectors_list)
        return tuple(self.brain.travel(directions, positions[j], j) % n
                     for j in range(len(indexes)))

    def _solve_chunks(self, pairs, node_budget=100000):
        samples = [(self.roots(x), y) for x, y in pairs]
        # For a repeated ball root, every occurrence emits the exact same chunk.
        # Solve the most constrained examples first.
        samples.sort(key=lambda xy: (
            -(len(xy[0]) - len(set(xy[0]))), len(xy[1]), len(xy[0])))
        assn = {}
        self.solver_nodes = 0

        def solve_example(k):
            if k == len(samples):
                return True
            roots, target = samples[k]
            if len(target) > 10 * len(roots):
                return False

            def solve_pos(j, offset):
                self.solver_nodes += 1
                if self.solver_nodes > node_budget:
                    raise RuntimeError('Search budget exceeded; use more constrained pairs or a larger budget')
                if j == len(roots):
                    return offset == len(target) and solve_example(k + 1)
                root = roots[j]
                if root in assn:
                    piece = assn[root]
                    if target.startswith(piece, offset):
                        return solve_pos(j + 1, offset + len(piece))
                    return False

                remain = len(target) - offset
                slots = len(roots) - j
                preferred = remain / slots
                lengths = sorted(range(min(10, remain) + 1),
                                 key=lambda L: (abs(L - preferred), L == 0, L))
                for L in lengths:
                    assn[root] = target[offset:offset + L]
                    if solve_pos(j + 1, offset + L):
                        return True
                del assn[root]
                return False

            return solve_pos(0, 0)

        try:
            success = solve_example(0)
        except RuntimeError:
            return None
        return assn.copy() if success else None

    def _spread_start_positions(self):
        n = len(self.brain.deflectors_list)
        m = len(self.brain.alphabet)
        if n < m * (2 * self.brain.direction_range + 1):
            raise ValueError('Use more deflectors to separate character start neighborhoods')
        # Each character gets its own neighborhood. This is a parameter
        # initialization, not a change to the architecture.
        self.brain.alphabet_start_positions = [
            ((j + 1) * n // (m + 1)) for j in range(m)]

    def _compile(self, assignment):
        brain = self.brain
        n = len(brain.deflectors_list)
        bounce = brain.ball_energy // 2
        required_cells = len(assignment) + sum(max(0, len(chunk) - 1) for chunk in assignment.values()) + 1
        if required_cells > n:
            raise ValueError(f'Need at least {required_cells} deflectors; got {n}')
        brain.deflectors_list = [[i, bounce] for i in range(n)]
        reserved = set(assignment)
        unused = set(range(n)) - reserved
        sink = min(unused)
        unused.remove(sink)
        # The sink loops without emitting until the 10-step cap expires.
        brain.deflectors_list[sink] = [sink, bounce]

        def near(position):
            # Prefer local hops to avoid exhausting energy.
            for dist in range(1, n):
                for idx in (position + dist, position - dist):
                    if idx in unused:
                        unused.remove(idx)
                        return idx
            raise ValueError('Not enough deflector cells')

        for root, chunk in assignment.items():
            if not chunk:
                brain.deflectors_list[root] = [root, bounce]
                continue
            if len(chunk) > 10:
                raise ValueError('A ball cannot emit more than 10 characters')
            idx = root
            for j, char in enumerate(chunk):
                if j == len(chunk) - 1:
                    next_idx = sink
                else:
                    next_idx = near(idx)
                brain.deflectors_list[idx] = [next_idx, char]
                idx = next_idx

        self.routes = assignment.copy()

    def fit(self, pairs, mode='auto', max_restarts=300,
            solver_budget=100000, verify=True):
        """Fit complete strings using only the brain's mutable parameters.

        mode='compositional': seek character-root routes shared across contexts.
        mode='contextual': randomize directions to separate input contexts.
        mode='auto': favor compositional routes, then fall back to contextual.
        """
        if not pairs:
            raise ValueError('Pass at least one (input, target) pair')
        pairs = [(str(x), str(y)) for x, y in pairs]
        if any(len(y) > 10*len(x) for x,y in pairs):
            raise ValueError('Target is longer than the 10*input_length architecture limit')
        if any(c not in self.brain.output for _, y in pairs for c in y):
            raise ValueError('The brain.output list must contain every target character')
        for x, y in pairs:
            self._tokens(x)

        self._spread_start_positions()
        m = len(self.brain.alphabet)
        attempts = []
        if mode in ('auto', 'compositional'):
            attempts.append(('compositional', [0] * m))
        if mode in ('auto', 'contextual'):
            for _ in range(max_restarts):
                r = self.brain.direction_range
                attempts.append(('contextual', [self.rng.randint(-r,r) for _ in range(m)]))
        for attempt_idx, (kind, directions) in enumerate(attempts):
            self.brain.alphabet_directions = directions
            solution = self._solve_chunks(pairs, solver_budget)
            if solution is None:
                continue
            self._compile(solution)
            if verify and any(''.join(self.brain.compute_input(x)) != y for x,y in pairs):
                continue
            self.solution_mode = kind
            self.restarts = attempt_idx
            return self
        raise ValueError('No compatible routing found within search limits; '
                         'try more deflectors, better supervision, or a larger search budget')

    def predict(self, text):
        self._tokens(text)
        return ''.join(self.brain.compute_input(text))

    def accuracy(self, pairs):
        return sum(self.predict(x) == y for x,y in pairs) / len(pairs)

    def report(self, pairs):
        for x,y in pairs:
            observed = self.predict(x)
            print(f'{x!r} -> {observed!r}  expected={y!r}  correct={observed == y}')
