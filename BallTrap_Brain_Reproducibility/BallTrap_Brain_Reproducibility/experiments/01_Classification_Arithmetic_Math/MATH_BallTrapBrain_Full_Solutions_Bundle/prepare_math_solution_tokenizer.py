"""Train a SentencePiece BPE tokenizer on TRAINING problems + full worked solutions only."""
from pathlib import Path
import sentencepiece as spm
import numpy as np
from math_data import read_parquet
ROOT=Path(__file__).resolve().parent
train=read_parquet(str(ROOT/'train-00000-of-00001(1).parquet'),['problem','solution'])
test=read_parquet(str(ROOT/'test-00000-of-00001(1).parquet'),['problem','solution'])
corpus=ROOT/'math_solution_train_corpus.txt'
with corpus.open('w',encoding='utf-8') as f:
 for q,s in zip(train['problem'],train['solution']):
  f.write(q.replace('\n',' ')+'\n')
  f.write(s.replace('\n',' ')+'\n')
spm.SentencePieceTrainer.train(input=str(corpus),model_prefix=str(ROOT/'math_solution_sentencepiece'),vocab_size=2048,model_type='bpe',character_coverage=1.0,normalization_rule_name='identity',add_dummy_prefix=False,remove_extra_whitespaces=False,split_by_whitespace=False,byte_fallback=True,hard_vocab_limit=False,max_sentence_length=20000,num_threads=4)
sp=spm.SentencePieceProcessor(model_file=str(ROOT/'math_solution_sentencepiece.model'))
print('Vocabulary:',sp.vocab_size(),flush=True)
for d,name in [(train,'train'),(test,'test')]:
 lengths={}
 for c in ['problem','solution']:
  ss=d[c];t=[len(sp.encode(s)) for s in ss]
  errors=[i for i,s in enumerate(ss) if sp.decode(sp.encode(s))!=s]
  print(name,c,'token percentiles:',np.percentile(t,[0,50,95,99,100]),'roundtrip errors:',len(errors),flush=True)
  lengths[c]=np.asarray(t)
  if errors:raise AssertionError((name,c,errors[:5]))
 ratios=lengths['solution']/lengths['problem']
 print(name,'total tokens:',sum(lengths['solution']),'largest sol/problem:',max(ratios),'need cap80 count:',sum(lengths['solution']>80*lengths['problem']),flush=True)
