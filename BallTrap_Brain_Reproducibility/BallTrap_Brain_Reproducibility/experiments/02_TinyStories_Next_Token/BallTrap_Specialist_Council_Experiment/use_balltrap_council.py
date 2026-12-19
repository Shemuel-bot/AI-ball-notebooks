#!/usr/bin/env python3
"""Load a trained council once; vote or generate successive TinyStories tokens.

Requires balltrap_council.py and balltrap_council.npz beside this script.
Examples:
  python use_balltrap_council.py --prompt "Once upon a time there was a"
  python use_balltrap_council.py --prompt "One day Lily saw a" --generate 20
  python use_balltrap_council.py --interactive
"""
from collections import Counter
import argparse
from pathlib import Path
import numpy as np
from balltrap_council import make_brain, encode_context, native_predict, council_votes, CONTEXT_LEN


class Council:
    def __init__(self, path):
        self.brains = []
        self.vocab = None
        self.priors = None
        self.support_tables = []
        with np.load(path, allow_pickle=False) as z:
            self.vocab = z['vocab'].tolist()
            self.w2i = {w: i for i, w in enumerate(self.vocab)}
            self.priors = Counter(dict(zip(z['train_prior_labels'].tolist(),z['train_prior_counts'].tolist())))
            output = z['out_labels'].tolist()
            for j in range(len(z['orders'])):
                tab = z['predictions'][j]
                brain = make_brain(self.vocab, int(z['orders'][j]), int(z['seeds'][j]), output, len(tab))
                brain.hash_directions[:] = z['directions'][j]
                brain.hash_start_positions[:] = z['starts'][j]
                for idx, val in enumerate(tab):
                    if val:
                        brain.deflectors_list[(CONTEXT_LEN - 1)*brain.local_D + idx] = [0, str(val)]
                self.brains.append(brain)
                self.support_tables.append(z['supports'][j].copy())

    def vote(self, prompt):
        x = encode_context(prompt, self.w2i)[0]
        inp = ''.join(chr(0xE000 + int(t)) for t in x)
        preds, support, individual = [], [], []
        for b, supports in zip(self.brains, self.support_tables):
            prediction = b.compute_input(inp)
            final_node = b.start_nodes(inp)[-1]
            bucket = final_node - (CONTEXT_LEN - 1)*b.local_D
            preds.append(np.array([prediction],dtype=object))
            support.append(np.array([supports[bucket]],dtype=np.int32))
            individual.append(prediction if prediction else '(abstain)')
        winner, agreement, voters = council_votes(preds, support, self.priors)
        return winner[0], individual, int(agreement[0]), int(voters[0])

    def generate(self, prompt, n=20):
        text = prompt
        events=[]
        for _ in range(n):
            pred, members, agreement, voters = self.vote(text)
            events.append((pred,members,agreement,voters))
            # Append space; our tokenizer splits punctuation and words in next invocation.
            if pred in ('.', ',', '!', '?', ':', ';'):
                text = text.rstrip() + pred
            elif pred in ('"',"'"):
                text = text + pred
            else:
                text = text + ' ' + pred
        return text,events


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model', type=Path, default=Path(__file__).with_name('balltrap_council.npz'))
    p.add_argument('--prompt', default='Once upon a time there was a')
    p.add_argument('--generate',type=int,default=0,help='Generate this many additional words/punctuation tokens (greedy, voted).')
    p.add_argument('--interactive',action='store_true')
    args=p.parse_args()
    c=Council(args.model)
    if args.interactive:
        while True:
            try: ptxt=input('Prompt (empty line exits)> ').strip()
            except EOFError: break
            if not ptxt: break
            pred,members,yes,total=c.vote(ptxt)
            print(f'Council: {pred!r} ({yes}/{total} votes); members: {members}')
        return
    pred,members,yes,total=c.vote(args.prompt)
    print(f'Next token: {pred!r} ({yes}/{total} votes)')
    print('Members:', ' | '.join(f'{i+1}: {m}' for i,m in enumerate(members)))
    if args.generate > 0:
        story, events = c.generate(args.prompt,args.generate)
        print('\nGenerated continuation:\n'+story)
        print('\nVote details:')
        for j,(tok,ind,agree,voters) in enumerate(events,1):
            print(f'{j:2}. {tok!r:20} {agree}/{voters} voters; individuals: {ind}')


if __name__=='__main__':
    main()
