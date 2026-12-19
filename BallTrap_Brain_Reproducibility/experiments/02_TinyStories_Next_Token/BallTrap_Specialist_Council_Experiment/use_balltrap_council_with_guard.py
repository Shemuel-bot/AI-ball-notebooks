#!/usr/bin/env python3
"""Original 5-brain BallTrap council with OPTIONAL repetition-aware decoding.

This does not retrain or modify any BallTrapBrain instance. It only changes
plurality tie/next-choice decoding when a predicted token would repeat a
previously generated 4-token phrase and another brain suggests a nonrepeating
alternative. It cannot guarantee grammatical or narrative coherence.

Usage:
  python use_balltrap_council_with_guard.py --prompt 'Once upon a time there was an old man named Gary.' --generate 20
  python use_balltrap_council_with_guard.py --prompt '...' --generate 50 --no-guard
"""
import argparse
from pathlib import Path
from collections import Counter,defaultdict
from use_balltrap_council import Council
from balltrap_council import CONTEXT_LEN,encode_context


def run(council,prompt,n=20,guard=True):
    text=prompt;generated=[];events=[]
    for step in range(n):
        tok, members, agreement,total=council.vote(text)
        original=tok;replaced=False
        def repeats4(candidate):
            if len(generated)<4:return False
            four=tuple((generated+[candidate])[-4:])
            return any(four==tuple(generated[j:j+4]) for j in range(len(generated)-3))
        if guard and repeats4(tok):
            x=encode_context(text,council.w2i)[0]
            encoded=''.join(chr(0xE000+int(t)) for t in x)
            alternatives=Counter();supports=defaultdict(int)
            for b,m,table in zip(council.brains,members,council.support_tables):
                if m=='(abstain)' or repeats4(m):continue
                bucket=b.start_nodes(encoded)[-1]-(CONTEXT_LEN-1)*b.local_D
                alternatives[m]+=1;supports[m]+=int(table[bucket])
            if alternatives:
                tok=min(alternatives, key=lambda w:(-alternatives[w],-supports[w],-council.priors[w],w))
                replaced=(tok!=original)
        events.append({'step':step+1,'token':tok,'original_vote':original,
                       'replaced_by_guard':replaced,'original_winner_votes':agreement,
                       'original_voters':total,'individuals':members})
        generated.append(tok)
        if tok in ('.',',','!','?',':',';'):text=text.rstrip()+tok
        elif tok in ('"',"'"):text+=tok
        else:text+=' '+tok
    return text,events

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=Path(__file__).with_name('balltrap_council.npz'))
    p.add_argument('--prompt',default='Once upon a time there was an old man named Gary.')
    p.add_argument('--generate',type=int,default=20)
    p.add_argument('--no-guard',action='store_true')
    p.add_argument('--show-votes',action='store_true')
    args=p.parse_args()
    c=Council(args.model)
    text,events=run(c,args.prompt,args.generate,guard=not args.no_guard)
    print('Prompt:',args.prompt)
    print('Generated continuation:',text[len(args.prompt):].strip())
    print('Full text:',text)
    print('Guard replacements:',sum(x['replaced_by_guard'] for x in events))
    if args.show_votes:
        for e in events:
            print(f"{e['step']:2d}: {e['token']!r} {e['original_winner_votes']}/{e['original_voters']} "
                  f"members={e['individuals']} guarded={e['replaced_by_guard']}")

if __name__=='__main__':main()
