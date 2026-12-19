# Ball Trap Brain Experiment Catalog

**Catalog date:** November 26, 2026  
**Scope:** Ball Trap Brain experiment files saved in the Library. Related notebooks, checkpoints, images, and repeated exports were consolidated into experiment families. The catalog distinguishes runs with recorded results from artifacts that contain only a model or configuration.

## How to read the results

- **Teacher-forced next-token accuracy** gives the model the correct prior tokens at each scored position. It does not measure the quality of a complete generated story.
- **Free-running generation** feeds the model its own outputs. Exact match and ROUGE-L are reported separately where available.
- **Training fit** is not held-out generalization. “Exact optimum” means optimal for the stated finite routing table, vocabulary, and training sample; it does not mean the model learned a general rule.
- Some experiments changed the model into a count table, score-combining model, recurrent hybrid, or stateful program synthesizer. Those are labeled as variants rather than treated as the original physical BallTrap walk.

## 1. Toy classification, rules, arithmetic, and math

### Even/odd classification

- **Experiment:** A small digit-to-class setup with outputs E/O.
- **Trainer:** The saved JSON contains hand-set BallTrap parameters; it contains no trainer log.
- **Results:** The saved artifact has no accuracy or train/test report, so the score is unknown.
- **Source:** `BallTrap_Even_Odd.json.gz`.

### Hand-configured character and next-token rules

- **Experiment:** Character-level training-set recall, copy behavior, and small next-token rule tests.
- **Trainer:** Manually specified directions and deflectors; no HashTrainer, gradient optimizer, or learned token table.
- **Results:** One character model matched its 20,000 training examples exactly and applied an engineered copy rule to 2,000 unseen strings (100%). It scored 0/10 on unseen arithmetic. In a separate hand-trained next-token test, it returned 36/36 specified tokens and 216/216 held-out prefixes that reused the programmed subject/verb rules. When associations were withheld, it scored 0/4; inserted-adverb stress cases scored 0/12. These are demonstrations of programmed rule reuse, not discovery of new rules.
- **Sources:** `Ball_Trap_Brain_character_report.json`, `Ball_Trap_Brain_manual_report.json`, `Hand_Trained_Next_Token_Ball_Brain.zip`, `Ball_Brain_Generalization_Test.zip`.

### 20,000-prompt character-level full-answer fit

- **Experiment:** Map each complete prompt to a complete response using single-character input and output tokens.
- **Trainer:** Sparse associative fit on the original slot-conditioned hash and physical character-emitting deflector walk; it fits full responses, rather than predicting one next character at a time.
- **Results:** It reproduced 20,000/20,000 training responses exactly. In a separate 18,000-train/2,000-held-out evaluation, it reproduced 0/2,000 unseen responses exactly. This is a high-capacity lookup fit, not evidence of language generalization.
- **Sources:** `BallTrapBrain_20k_char_level_package.zip`, `BallTrapBrain_20k_STRICT_character_tokens.zip`, `BallTrapBrain_20k_RESTORED_TokenizeInput.zip`. The strict-token and restored-tokenizer bundles are packaging/API variants of the same underlying run, not additional independent experiments.

### Character-level continuation and whole-sequence experiments

- **Experiment:** Predict next characters, emit a 48-character target in one call, or continue small synthetic stories.
- **Trainer:** The 5,000-example whole-sequence run used a dedicated Ball_Trap_Whole_Sequence_Trainer that searched BallTrap parameters against normalized Levenshtein loss. A separate 10,000-story synthetic set used a character-level BallTrap fit; the saved package includes the fit script and parameters.
- **Results:** The 5,000-example run reached 21.17% training and 20.63% held-out character accuracy, versus a 19.20% majority-character baseline; it generated 0 exact held-out strings. An exact-fit control reached 100% training exact match but only 7/1,000 held-out exact strings. On 10,000 locally generated template stories, next-character accuracy was 53.24% versus an 18.72% majority baseline. This is a patterned synthetic corpus and does not establish open-ended story generation.
- **Sources:** Ball_Trap_Brain_5000_retry_bundle.zip, Ball_Trap_Brain_whole_sequence_bundle.zip, ball_trap_generated_stories_10k_bundle.zip.

### Arithmetic and MATH

- **Experiment:** Two-digit addition/subtraction, arithmetic prompts, and Hendrycks MATH answer prediction.
- **Trainer:** The arithmetic variant solves a six-coefficient least-squares system over existing hash features, then compiles a finite numeric answer table into character deflectors. The MATH models use the original sparse BallTrap fitting pipeline and token/character output variants.
- **Results:** For synthetic two-digit arithmetic, the operation specialist and combined arithmetic model each scored 3,000/3,000 unseen operand pairs. The specialist also scored 3,000/3,000 across varied natural-language templates; the combined model did not generalize as broadly to those templates. On a fresh 500-problem MATH sample, the arithmetic-only and combined variants scored 1/500 (0.2%) and 20/500 (4%). A MATH fit scored 12,000/12,000 on training and 0/500 held out. A separate train-only fit scored 7,499/7,499 train and 6/4,501 held out (0.133%). The high fit scores are memorization, not general math ability.
- **Sources:** `BallTrapBrain_Arithmetic_README.md`, `BallTrapBrain_Arithmetic_Generalization_Package.zip`, `README_MATH_BallTrapBrain.md`, `MATH_character_brain_results.ipynb`, `hendrycks_math_ALL_TRAINED_BALL_BRAINS.zip`.

### Full-solution MATH generation

- **Experiment:** Predict complete worked solutions for Hendrycks MATH problems, rather than only the final answer; a second run tested a shared-hash feature variant.
- **Trainer:** The first used the original BallTrapBrain/HashTrainer pipeline with BPE vocabulary 2,048, cap 80, and hash radius 40. The shared-hash run added shared trigram feature hashes plus sparse corrective features and allocated one private ball per training example.
- **Results:** The first model exactly reproduced all 11,999 distinct training questions (one conflicting duplicate made the raw row count 12,000), but scored 0/500 exact complete solutions on held-out problems; it occupied 2,325,583 deflectors. The shared-hash variant also reached 11,999/11,999 distinct training solutions and 0/500 exact held-out solutions; 104/500 outputs were nonempty, mean bag-of-words F1 was 0.0881, and only 5 outputs matched the final boxed string. These are memorization fits and weak solution-generation results.
- **Sources:** `MATH_BallTrapBrain_Full_Solutions_Bundle.zip`, `MATH_BallTrapBrain_SharedHash_Generalization_Bundle.zip`.

### Synthetic algebra and branch-count comparisons

- **Experiment:** Predict solutions to generated linear equations while varying one, two, three, or fifteen branches.
- **Trainer:** Frozen directions with analytically optimized branch gains; fair comparisons used identical data, equal initialization, and shared directions. A later run doubled the number of deflectors to 2,048.
- **Results:** The first three-branch study averaged 5.05% / 4.47% on IID / coefficient-OOD cases for one branch, 5.75% / 5.05% for two, and 5.77% / 4.63% for three. In the corrected fair comparison, combined accuracy was 4.76%, 4.98%, 4.74%, and 4.74% for 1/2/3/15 branches. With 2,048 deflectors it was 4.94%, 5.49%, 5.02%, and 5.09%. Results stayed near the majority baseline; higher training scores did not translate to held-out algebra solving.
- **Sources:** `BallTrap_Algebra_3_Branch_Experiment.zip`, `BallTrap_Algebra_Fair_Branch_Comparison.zip`, `BallTrap_Algebra_Fair_2048_Deflectors.zip`, `BallTrap_Algebra_15_Branch_Experiment.zip`.

## 2. TinyStories next-token prediction

### Continuous next-character training

- **Experiment:** Predict the next character from the last 24 recognized characters on TinyStories, testing 100, 4,000, and 35,993 training examples.
- **Trainer:** Continuous differentiable routing with cubic B-spline bucket weights; training used entropy gradients plus an integer-rounding penalty. A hard table was compiled into the original BallTrap walk and checked against the selected checkpoint.
- **Results:** The 100-example run reached 100% training exact match but only 1.45% test exact match. With 4,000 examples, final test exact match was 34.8%. With 35,993 examples, final test exact match was 44.9% (the separate rounded-warmup checkpoint scored 41.8%). The exported hard model matched the selected hard table exactly; this checks compilation fidelity, not generalization.
- **Source:** Continuous_Ball_Trap.zip.

### Hand-configured TinyStories next-character pilot

- **Experiment:** Predict the next character from the preceding 16 characters, first with hand-written character mappings and then with hand-written multi-character fragment mappings.
- **Trainer:** Human-authored guesses and fixed BallTrap parameters; no search, gradient descent, mutation, or learned frequency table. Evaluation used 100 later stories from the same source subset, not the official validation split.
- **Results:** The first model scored 541/2,000 (27.05%) on sampled held-out character positions, versus 19.7% for the always-space baseline. The follow-up fragment model scored 32.15% on those former holdouts, now used as development data, and 28.6% on 2,000 positions from 100 fresh held-out stories; the original model scored 24.7% on that fresh set, versus 17.7% for the space baseline. Both generated highly repetitive text, so the next-character score did not translate to useful story generation.
- **Sources:** `Hand_Configured_Ball_Trap_TinyStories.ipynb`, `Hand_Configured_Ball_Trap_TinyStories_Continued.ipynb`.

### Small next-token benchmarks and direct count trainers

- **Experiment:** TinyStories prediction at 1,000-story scale, then direct hashed count models with longer contexts and larger deflector budgets.
- **Trainer:** The first benchmark compares a decision-tree router, frozen and trained hash variants, an MLP, and a 4-gram baseline. Later direct models assign the most frequent target to hashed contexts and compile those labels into BallTrap deflectors. These count trainers are separate from the older learned HashTrainer.
- **Results:** In the small benchmark, the decision tree and MLP reached 21.5% and 25.8% next-token accuracy; the 4-gram baseline reached 26.3%; the trained-hash run reached 4.1% and frozen hash 4.2%. Story-level exact continuation was 0 for every method. In the 4,900-story direct-count run, a five-token context scored 28.52% (4,373/15,332). With 50,000 emitters it scored 30.98%. A ten-token, 50,000-emitter variant scored 30.94%; a 30-token variant scored 28.41%, and no held-out target used the full 30-token depth. With 40,838 training stories, a ten-token/100,000-emitter model scored 34.81%, versus 33.84% for the 50,000-emitter comparison.
- **Sources:** `BallTrap_TinyStories_Benchmark.zip`, `Direct_BallTrap_Next_Token.zip`, `Direct_BallTrap_50000_Deflectors.zip`, `Direct_BallTrap_10_Token_50000_Deflectors.zip`, `Direct_BallTrap_10_Token_100000_Deflectors.zip`, `Direct_BallTrap_10_Token_Expanded_Training.zip`, `Direct_BallTrap_30_Token.zip`.

### Direct-count models at 100,000 training stories

- **Experiment:** Compare 10-token and 30-token contexts at 100,000 emitters, then double the 30-token model to 200,000 emitters. All runs used the same 100,000-story training corpus and 15,332-target held-out split.
- **Trainer:** Direct hashed-context count trainer. The larger 30-token model ranked candidate deflectors by support and improvement over shorter-context predictions, with split/context fallback.
- **Results:** The 10-token/100,000-emitter model scored 5,416/15,332 (35.32%). The 30-token/100,000-emitter model scored 5,244/15,332 (34.20%). Raising the 30-token budget to 200,000 produced 5,261/15,332 (34.32%), a small improvement over its 100,000-emitter version but still below the 10-token model.
- **Sources:** `Direct_BallTrap_10_Token_100000_Stories.zip`, `Direct_BallTrap_30_Token_100000_Stories.zip`, `Direct_BallTrap_30_Token_200000_Deflectors.zip`.

### Count/direction training: 800 to 10,900 stories

- **Experiment:** Compare context depth, smoothing, training-set growth, and compiling count-based directions into the original walk.
- **Trainer:** Direct context counts with validation-selected continuation discounts; direction-count trainer sets routes from ranked counts and compiles the resulting table.
- **Results:** At 800 stories, the five-token calibrated model scored 26.63% held out (perplexity 30.13), versus 26.38% for the original smoothing settings. At 900 stories, calibration reached 26.79% (perplexity 29.29). Adding data raised accuracy to 30.68% at 5,900 stories and 31.76% at 10,900 stories; paired story resampling for 5,900→10,900 gave +1.08 percentage points (95% interval +0.67 to +1.52). A 30-token count diagnostic on the 10,900-story set reached 32.10% (4,922/15,332), compared with 31.76% for the compiled five-token model. The runs still generated 0 exact held-out stories; the 5,900 model ended with EOS on 52/100 sampled stories, and the 10,900 five-token snapshot on 16/100.
- **Sources:** `BallTrap_Direction_Count_Trainer.zip`, `BallTrap_Extended_Direction_Training.zip`, `BallTrap_TinyStories_5900_Training.zip`, `BallTrap_TinyStories_10900_Training.zip`.

### Compiled 30-token direct-count model

- **Experiment:** Compile the 30-token count diagnostic trained on 10,900 stories into explicit BallTrap deflector paths.
- **Trainer:** Direct 30-token count model followed by a route-compilation step.
- **Results:** The compiled artifact retained the diagnostic’s top-1 held-out accuracy, 4,922/15,332 (32.10%), and scored 2,047,785/2,270,384 training targets (90.20%). It used 191,614,302 deflectors and carried very large ball energy. Compilation preserves the selected top-1 labels, not the count model’s probability distribution or perplexity.
- **Source:** `BallTrap_30Token_Compiled.zip`.

### Long-context actual BallTrap sample fitting

- **Experiment:** Test whether a high-capacity budgeted trainer could fit TinyStories samples and generalize.
- **Trainer:** `BudgetedTrainer` from `BallTrap_Trainer_and_Compiler.ipynb`, using a 100-token input window and compiled sparse deflectors.
- **Results:** With 512 examples it fit 504/512 (98.44%) but scored 54/4,096 (1.32%) on validation. With 1,024 it fit 994/1,024 (97.07%) and scored 84/4,096 (2.05%). This is a strong training/validation gap.
- **Source:** `TinyStories_Actual_BallTrap_Sample_Training.zip`.

### Council of context specialists

- **Experiment:** Five physical BallTrap brains with different context lengths vote or are selectively gated for next-token prediction.
- **Trainer:** Direct supervised count assignment into each brain’s deflectors; no gradient-based council training. Additional gated versions route among specialists using a learned/selected gate.
- **Results:** On the 27,124-target split, the original five-brain council scored 29.08%, versus 26.99% for its best member and 28.84% for a raw bigram baseline. The gain over the best member was +2.09 points, but not clearly above the bigram baseline. A selectively gated council reached 29.37%; the no-gate version reached 28.90%. A syntax-skip version reached 29.38%. The 15-token specialist did not reliably help. A repetition guard reduced repeated 4-gram output from 62.5% to 1.06% on the original council sample, but this is a decoding fix, not improved language learning.
- **Sources:** `BallTrap_Council_README.md`, `BallTrap_Long_Context_Experiment.md`, `BallTrap_Council_Trained.zip`, `BallTrap_Specialist_Council_Experiment.zip`.

### Full TinyStories count fit

- **Experiment:** Fit the complete 2,119,719-story corpus with 1–3-token context count banks.
- **Trainer:** Count-based majority prediction for each active context; this is a sparse language model rather than a physical BallTrap deflector walk.
- **Results:** The package reports 33.79% top-1 accuracy on 4,765,918 official validation targets and 35.40% on known-vocabulary targets. The one-token model scored 26.13%.
- **Source:** `TinyStories_Full_BallTrap.zip`.

### Full-corpus story generator and 50-/100-token context-bank variants

- **Experiment:** Train count-bank next-token predictors and sample complete TinyStories-style stories using topic prompts. The story-generator package uses context lengths 1–12; the long-context variants extend the bank through 50 or 100 tokens and include lag-based banks.
- **Trainer:** Count-based majority prediction in exact-context banks, with an autoregressive sampler that drafts and ranks 12 candidates for a prompt. These are sparse count models, not learned physical deflector walks.
- **Results:** The 1–12-token story-generator scored 1,948,596/4,765,918 official validation targets (40.886%). Its prompt demo produced 12 drafts per prompt; the selected draft ended for all 10 prompts, while the first draft ended for 8/10. The 50-token model scored 1,949,090/4,765,918 (40.896%); its 12-token control scored 1,948,596, a gain of 494 correct targets. The 100-token model had the same 40.896% score as the 50-token model; exact 64-, 80-, and 100-token context banks had no validation matches. In the 50-/100-token prompt demos, selected drafts ended on all 10 prompts and first drafts ended on 9/10. No human story-quality or standard text-generation metric was recorded.
- **Sources:** `TinyStories_BallTrap_Story_Generator.zip`, `TinyStories_BallTrap_Context50.zip`, `TinyStories_BallTrap_Context100.zip`.

### TinyStories memorization-bank model

- **Experiment:** Add a majority-token memorization bank to the 100-token context-bank predictor and compare it with the base model.
- **Trainer:** Count-bank next-token trainer plus a large lookup/memorization bank; this is a count-and-retrieval model rather than a standard physical BallTrap run.
- **Results:** It fit 459,681,104/473,992,236 training targets (96.98%), including known overfit, context collisions, and 5,887,160 out-of-vocabulary targets. On a 20,000-target validation sample, the base model scored 8,138 (40.69%) and the memorization-bank model 11,877 (59.385%). The bank occupied 5.85 GB, so the gain comes with substantial storage and lookup cost; the validation result is from a sample, not the full official validation set.
- **Source:** `TinyStories_BallTrap_Memorization_Trainer.zip`.

## 3. Exact next-token fitting, score models, and routing optimization

### Exact fixed-direction next-token fits at scale

- **Experiment:** Find the maximum attainable training score under fixed 30-token routes, a fixed vocabulary, and a frozen one-token fallback; scale from 10,000 to 1,000,000 stories.
- **Trainer:** Exact address/majority-label solver, followed by minimum-emitter reconstruction where reported. These runs optimize a finite fit objective, not neural weights.
- **Results:** The 10,000-story fit reached its exact training optimum and scored 3,194/15,332 held-out targets (20.83%). At 100,000 stories, the exact training optimum was 18,516,738/20,706,000 targets; the compiled model scored 3,197/15,332 held out. A minimum-emitter reconstruction retained the same training score with 9,880,697 additional emitters (down from 13,351,292) and scored 4,490/15,332 held out (29.28%). At 1,000,000 stories, the exact training score was 186,920,084/210,128,027 with 96,288,185 additional emitters; held out it scored 4,840/15,332 (31.57%). The one-million result remains constrained by the fixed vocabulary and address layout.
- **Sources:** `BallTrap_Exact_10000_Stories.zip`, `BallTrap_Exact_100000_Stories.zip`, `BallTrap_Minimum_Deflectors_100000_Stories.zip`, `BallTrap_Minimum_Deflectors_1M_Stories.zip`.

### Held-out next-token and continuation evaluation at 100,000 stories

- **Experiment:** Evaluate a train-only exact next-token fit on fresh TinyStories holdout data, both with teacher forcing and free-running continuation.
- **Trainer:** Fixed-directions next-token fitting; a separate whole-continuation comparator was included in the evaluation package.
- **Results:** On 93,960 lexical targets from 500 held-out stories, teacher-forced accuracy was 28,914/93,960 (30.77%); the first continuation token was correct for 171/500 stories (34.2%). Greedy generation achieved 0/500 exact continuations, mean ROUGE-L 16.09%, and emitted EOS on 485/500. The whole-continuation comparator also achieved 0/500 exact continuations and mean ROUGE-L 20.24%. These free-running results are not interchangeable with teacher-forced token accuracy.
- **Source:** `BallTrap_Next_Token_Generalization.zip`.

### Exact direction search and joint direction/deflector optimization

- **Experiment:** Search direction mappings, and jointly choose directions and emissions in small exact-solver pilots.
- **Trainer:** Exhaustive enumeration of 64 direction tables plus exact fitting/minimum-emitter solving; separate CP-SAT joint optimization for directions and deflectors.
- **Results:** On the 10,000-story direction pilot, the best of 64 tables improved training score from 1,858,565 to 1,858,851 and held-out score from 4,115 to 4,185/15,332. Re-fitting that direction choice on one million stories raised training correct by 19,285, but held-out performance was 4,828/15,332, slightly below the previous million-story checkpoint’s 4,840. In the joint CP-SAT five-token pilot, allowing 12 direction bits raised the exact training score from 494/720 to 497/720, but held-out accuracy moved from 3,239 to 3,208/15,332. The fixed-score certificate found 8 extra emitters sufficient and necessary for the 494 training score. A larger 2,400-target run found a feasible result but did not prove optimality before its time limit.
- **Sources:** `BallTrap_Exact_Direction_Search.zip`, `BallTrap_Joint_Direction_Deflector_Solve.zip`.

### Shared token scores and polynomial feature models

- **Experiment:** Replace one-label-per-address prediction with additive token-position and phrase scores, then add/refit pair features and test trigrams and a larger radius.
- **Trainer:** Smoothed count-derived shared scores; sequential coefficient refit for phrase terms; expanded two-token feature trainer; count-derived trigram log-lift; exact dynamic-programming deflector solver for budgeted pilots.
- **Results:**
  - On the 100,000-story, 500-story comparison, token-only scores reached 30.90% and token-plus-final-pair 32.03% teacher-forced accuracy. Greedy continuation ROUGE-L was 11.48% and 11.23%; neither generated an exact full continuation.
  - With 139,126 stories, the pair version reached 32.06%; greedy ROUGE-L fell to 10.14%, with 227/500 repeated-context loops. Three restricted coefficient-refit passes raised held-out accuracy to 35.99% and ROUGE-L to 13.18%, with 230/500 loops.
  - Adding pair features at lags 1, 2, 3, and 5 reached 37.52% held-out next-token accuracy and 16.04% ROUGE-L; training accuracy was 47.94%. Trigram terms increased learned emitters to 1.70 million but scored 33.16% held out, below the pair model’s 35.95% reference.
  - Extending the context from 30 to 51 tokens scored 35.60% on the same 83,460 targets, slightly below the 30-token model’s 35.71%.
  - In the exact emitter-budget pilot, a 256-emitter exact solve reached 1,600/5,000 training targets and 3,371/15,332 held out, versus 1,598 and 3,343 for the greedy baseline. With only 64 emitters, exact and greedy had the same training score (1,348); exact was one held-out prediction lower.
- **Sources:** `BallTrap_Shared_Token_Scores.zip`, `BallTrap_Shared_Token_Scores_139126_Stories.zip`, `BallTrap_Polynomial_Trainer_Fit.zip`, `BallTrap_Polynomial_Full_Training_Fit.zip`, `BallTrap_Polynomial_3Pass_Expanded_Pairs.zip`, `BallTrap_Polynomial_Expanded_Deflectors.zip`, `BallTrap_Polynomial_Radius50_51Token.zip`, `BallTrap_Polynomial_Solve.zip`, `BallTrap_Polynomial_Coefficient_Refit.zip`.

### Exact whole-story recall and token-chain emission

- **Experiment:** Emit complete story continuations from a 30-token opening, either as a single stored string or as multiple one-token deflector chains.
- **Trainer:** Exact fixed-route solver; token-chain variant interns shared (token, successor) chains and schedules up to 30 balls × 12 token steps.
- **Results:** The separate single-string exact-output run matched 96,405/100,000 training continuations and 0/100 held out; the package does not report a comparable held-out ROUGE-L score. In the token-chain experiment, the whole-string baseline matched 90,193 training continuations, 0/100 held out, and had 20.78% mean ROUGE-L. The one-token-per-deflector chain model also matched 90,193 training stories and 0/100 held out, used 10,298,564 token emitters, and had 20.78% ROUGE-L. Adding the 100 former holdouts to training produced 91/100 exact matches on those now-in-training stories (93.10% ROUGE-L); this is recall, not generalization. The remaining nine misses came from output-cap limits or address collisions.
- **Sources:** BallTrap_Exact_Whole_Story_Output.zip, BallTrap_Token_By_Token_Whole_Story_Walk.zip, BallTrap_Full_Story_Recall_Comparison.zip.

### Token-specific branch gains for next-token prediction

- **Experiment:** Learn token-specific gains for a two-branch BallTrap router over six-token contexts.
- **Trainer:** NumPy analytic-gradient optimization of per-token branch gains and node offsets, with the direction map frozen.
- **Results:** The 1,000-step run averaged 11.93% test accuracy, a small increase from the equal positional-gain baseline at 11.64%, but below the tuned positional-gain baseline at 12.52%. A 300-step run averaged 11.77%. The longer schedule added only 98 correct predictions across 60,000 tested targets.
- **Source:** Token_Specific_Branch_Weights_Experiment.zip.

### Attention route selector

- **Experiment:** Use an attention head to select among a shared trunk and four specialized BallTrap routes, each under a fixed total budget of 200,000 emitters.
- **Trainer:** Routes were fitted separately; one PyTorch scaled-dot-product attention head was trained to choose among available routes. A uniform-weight route selector was the control.
- **Results:** The 200,000-emitter trunk baseline scored 5,261/15,332 held out (34.32%). The learned 10-token and 30-token attention selectors scored 5,431 and 5,441 (35.42% and 35.50%); the uniform 30-token control scored 5,445 (35.53%). The candidate-route oracle ceiling was 5,807 (37.89%). Attention improved modestly over the trunk but did not beat the uniform control.
- **Source:** `BallTrap_Attention_Benchmark.zip`.

## 4. Image classification, diffusion, and visual generation

### Cats-versus-dogs classification

- **Experiment:** Classify cats and dogs from MobileNetV3 image features compressed to tokens.
- **Trainer:** A two-branch BallTrap router used frozen directions with token-specific branch gains optimized against bucket entropy. Logistic regression was used as a baseline.
- **Results:** The corrected 2,048-deflector run averaged 63.07% test accuracy across three seeds. Logistic regression reached 74.8% on the same 24 one-hot features and 83.5% on the full embedding. A smaller 1,536-deflector run had single-seed scores of 71.45%, 64.15%, and 66.25%. Earlier `BallTrap_Cats_Dogs.zip` and `BallTrap_Cats_Dogs_Expanded.zip` contain models but no comparable evaluation report. The digit-image prototype in `BallTrap_Image_Classification.zip` also has no saved accuracy report.
- **Sources:** `Image_Classification_Token_Branch_Weights.zip`, `Token_Specific_Branch_Weights_Experiment.zip`, `BallTrap_Cats_Dogs.zip`, `BallTrap_Cats_Dogs_Expanded.zip`, `BallTrap_Image_Classification.zip`.

### Diffusion denoising and image generation

- **Experiment:** Train BallTrap-based denoisers on digit and dog-image data, varying data size, training steps, and capacity.
- **Trainer:** Diffusion denoising target prediction with BallTrap model components; evaluation reports denoising-label accuracy and sample images.
- **Results:** Saved runs report digit denoising accuracy around 77.6–86.3% depending on configuration; dog runs around 78.7–80.8%. These are denoising-target scores, not perceptual image-quality metrics. The saved digit and dog samples are coarse; no standardized image-quality score was recorded.
- **Sources:** `BallTrap_Diffusion.zip`, `BallTrap_Diffusion_Expanded_Data.zip`, `BallTrap_Diffusion_MoreSteps_Capacity.zip`, `BallTrap_Diffusion_More_Data.zip`, `BallTrap_Diffusion_Increased_Capacity_128.zip`.

### Dog and shape generators

- **Experiment:** Generate small dog and shape images.
- **Trainer:** Saved BallTrap generator/model packages; the archives do not provide a comparable quantitative evaluation or an explicit trainer benchmark.
- **Results:** Generated sample images were saved, but no test accuracy, diversity, or image-quality measure was recorded.
- **Sources:** `BallTrap_Dog_Generator.zip`, `BallTrap_Shape_Generator.zip`, `BallTrap_Generated_Dogs.png`, `BallTrap_Generated_Shapes.png`.

## 5. Song and lyric generation

### Line selection and word-by-word lyric models

- **Experiment:** Select lyric lines, predict the next word, and generate cat/dog songs.
- **Trainer:** Early line-level runs used continuous BallTrap scoring and hard compilation. Word-level runs used a continuous relaxed BallTrap predictor; later runs added a 64-unit recurrent state. Separate experiments jointly trained directions and then tested a global shared-D architecture.
- **Results:** Line selection scored 16.35% soft and 18.23% compiled hard next-line accuracy (2.60% majority baseline). The small-cats line version scored 13.64% soft and 15.72% hard (3.87% baseline). Word-level cat/dog prediction reached 44.04% soft and 56.24% hard versus 12.66% baseline; generated continuations were constrained to phrases from training songs. The recurrent hybrid reached 89.99% next-word test accuracy; a radius/direction variant reached 90.06%. Joint direction training changed 721 directions and reduced hard accuracy from 90.02% soft to 89.32%. The global-D version reached 90.13% soft and 88.24% after discretization. These are next-token metrics; the free-running lyrics remained repetitive or incoherent and were not human-rated.
- **Sources:** `BallTrap_Songwriter.zip`, `BallTrap_Songwriter_Small_Cats.zip`, `BallTrap_Cat_Dog_Word_Songwriter.zip`, `BallTrap_Cat_Dog_Word_Songwriter_Expanded.zip`, `BallTrap_Cat_Dog_Songwriter_Radius10_Direction1.zip`, `BallTrap_Cat_Dog_Songwriter_Joint_Direction_Training.zip`, `BallTrap_Global_D_Joint_Direction_Song_Model.zip`.

## 6. Games and control

### Breakout

- **Experiment:** Imitate a heuristic expert, then use on-policy reinforcement learning in a custom 12×16 grid Breakout game.
- **Trainer:** First, supervised imitation through the original BallTrap/HashTrainer setup. Later runs used a soft hash router with an actor/value head and A2C-style updates; compilation converted the relaxed model to a hard BallTrap.
- **Results:** The imitation model reached 93.1% held-out action accuracy, but cleared only 3.25/40 bricks in closed-loop play, below random at 4.23 and far below the teacher at 15. In RL, 480 games yielded 6.95 bricks soft and 6.38 compiled; adding a paddle-hit reward gave 6.91/5.94. At 1,000 games the model reached 7.00/5.72; at 10,000 games, 7.34/4.47. No RL run won a game, and the relaxed-to-compiled gap remained.
- **Sources:** `BallTrap_Breakout_Prototype.zip`, `BallTrap_Breakout_RL.zip`, `BallTrap_Breakout_RL_Paddle_Reward.zip`, `BallTrap_Breakout_RL_1000_Games.zip`, `BallTrap_Breakout_RL_10000_Games.zip`.

### Chess move imitation

- **Experiment:** Imitate a synthetic chess heuristic favoring captures, checks, promotions, and central moves.
- **Trainer:** Relaxed BallTrap supervised imitation followed by hard compilation; the target policy was heuristic-generated, not expert human play.
- **Results:** On held-out positions, exact move accuracy was 14.55%, UCI formatting was valid 65.0% of the time, and only 19.7% of moves were legal. It did not function as a chess player.
- **Source:** `BallTrap_Chess_Prototype.zip`.

## 7. Architecture and general-language experiments

### Hash, context-view, and memory architecture pilots

- **Experiment:** Compare local hashing with context summaries, ball memory, and shared deflector memory on synthetic tasks and code repair.
- **Trainer:** Search over bounded candidate configurations using profile cross-entropy and random-coordinate/search updates; physical predictions were audited after compilation.
- **Results:** Context views reached 100% exact on prefix-parity tasks, compared with 94.5% for the wider-context control and 2.1% for a local baseline. Local-XOR tasks were 100%; a distant-cue task stayed around 3.4%. Ball memory reached 3.6% on a gated-copy task; shared deflector memory did not help. Python code repair reached 0% exact despite about 70% string similarity.
- **Source:** `Ball_Trap_Architecture_Experiments.zip`.

### Five context designs: synthetic rule transfer and language prompts

- **Experiment:** Compare the original weighted-average brain and five context modifications on (a) a synthetic character rule that duplicates each character and conditionally capitalizes the second copy based on the previous input character, and (b) complete natural-language response generation for 32 train and 19 held-out prompts.
- **Trainer:** Five-seed controlled notebook. Context designs A–C use fixed context methods; D adds trained relative-attention parameters; E adds an input-conditioned branch/transition. A constructive compiler fits complete training responses where possible. Capacities and training procedures differ, so this is diagnostic rather than a matched-capacity ranking.
- **Results:** On the synthetic held-out rule, the original model scored 9.11% exact; A scored 2%; B 0%; C 100%; D 99.44%; and E 100%. On held-out natural-language prompts, every method scored 0% exact, despite 100% training fit for the context variants. The strongest transfer is specific to the deliberately constructed local rule and does not establish language generalization.
- **Source:** `Ball_Trap_Five_Context_Solutions_Experiment.ipynb`.

### Structured synthetic code and command generation benchmark

- **Experiment:** Compare next-token and complete-output generation for bounded Python programs assembled from threshold comparisons, value transformations, ordering rules, and return types; test both familiar wording and rephrased prompts.
- **Trainer:** A decision-tree router and a 96-unit neural MLP were trained on structured features. A frozen-hash BallTrap assigned majority emissions to visited addresses and compiled them into the original walk. Results are medians across three seeds and 128, 512, or 1,024 training prompts.
- **Results:** At 1,024 prompts, the frozen hash scored 81.18% on primary next-token accuracy and 3.91% complete-output exact match; on rephrased prompts it scored 63.92% and 0%, respectively. The tree and MLP reached about 100% on the primary next-token and complete-output tests, but their complete-output exact match fell to 3.12% on rephrased prompts. This is a bounded synthetic task, not a general Python-generation benchmark.
- **Source:** `BallTrap_Training_Benchmark.zip`.

### Stateful primitive synthesis

- **Experiment:** Add registers, counters, stacks, and output buffers to a multi-scale BallTrap controller and synthesize programs for bounded string transformations.
- **Trainer:** Counterexample-guided enumerative program synthesis (CEGIS) over finite candidate graphs, not next-token gradient training.
- **Results:** The primary package reports 100% held-out exact match on seven supported synthetic tasks, including copy, reverse, duplicate, conditional uppercase, counting, and run-length encoding; sorting was about 1%. A separate guide reports 10 supported tasks at 100% in its bounded tests. With two and four examples, OOD-style synthesis averaged 85.8% and 99.8%; by eight examples it reached 100%. Ablations fell to 56.7% without equality tests, 0% on second-pass copy-plus-reverse, and 0% on accumulator counting. These results apply only to the supported finite task grammar.
- **Sources:** `Stateful_Ball_Trap_Experiments_Package.zip`, `Stateful_Ball_Trap_Training_Process.md`, `Primitive_Ball_Trap_Synthesis_Package.zip`, `Primitive_Ball_Trap_Training_Guide.md`.

### Open-ended language and command generalization

- **Experiment:** Test open-ended question answering, paraphrased commands, and exact command routing with the stateful/primitive variant.
- **Trainer:** Same bounded program-synthesis system, plus an explicit command router for the command-routing test.
- **Results:** Open-ended Q&A scored 0 exact answers on 32 training questions, 10 paraphrases, and 9 novel questions. Exact command strings routed to four supported transformations at 100%, but paraphrased commands scored 0%. Supported text transformations could generalize when they matched the finite program grammar; unsupported language tasks did not.
- **Source:** `Ball_Trap_General_Language_V2_Package.zip`, `Ball_Trap_General_Language_V2_Report.md`.

## 8. Trainer families used

| Trainer family | What it did in these experiments |
|---|---|
| Original HashTrainer and sparse variants | Search hash directions, start positions, or deflector assignments; later notebooks added sparse, parallel, memory-optimized, and compile paths. |
| Manual parameter setup | Set directions/deflectors by hand to demonstrate pre-specified rules. |
| Direct count/direction trainer | Count labels at contexts or hashed addresses, then assign majority outputs and compile. |
| Count-bank and memorization trainer | Store majority predictions by exact token-context banks and optionally add a large lookup bank; results depend on context coverage and storage size. |
| Exact fixed-route solvers | Maximize finite training accuracy or minimize emitters under fixed routes, budgets, vocabulary, and fallback rules. |
| Shared-score / polynomial trainer | Build additive token-position, pair, or trigram scores from counts and refit selected coefficients. |
| Branch-gain optimizer | Optimize branch-token gains while keeping direction maps frozen. |
| Attention route head | Train a PyTorch attention classifier to select among pre-fitted routes. |
| Decision-tree router | Fit a bounded tree to structured task features, then compile its class decisions into BallTrap deflector paths for comparison. |
| Continuous BallTrap trainer | Train a relaxed differentiable routing model, then round or compile it into a hard model. Some lyric experiments added a recurrent state or jointly learned directions. |
| Actor-critic RL | Update a soft action policy using rewards, then evaluate the compiled hard policy. |
| CEGIS program synthesis | Enumerate stateful candidate programs and refine them using counterexamples. |

## 9. Adjacent files and unreported outcomes

- The **composite-wave** TinyStories experiments used separate wave encodings and transformer/custom-model comparisons, so they are not counted as BallTrap Brain runs here.
- Several files are model snapshots, trainer notebooks, image outputs, or duplicate checkpoint bundles rather than independent evaluated runs. Where a package had no saved evaluation report, this catalog says so instead of inferring a score.
- Sentiment classification appears in the experiment requests, but the Library audit found no saved BallTrap sentiment run or result package. It is therefore an unverified request, not a completed experiment in this catalog.
- A one-prompt council generation demo (the “old man named Gary” prompt) is recorded in the conversation history, but it has no separate benchmark result and is covered under the council artifacts rather than counted as an independent experiment.
- `TinyStories_10000_Parameter_Edited_BallTrapBrain.ipynb` contains a planned 10,000-story, whole-sequence parameter-editing experiment, but its saved notebook has no execution outputs or metrics. It is recorded as an unverified run artifact, not as a completed result.
- Additional trainer and architecture notebooks exist for full-radius contexts, global-D branches, and joint direction training. Unless a notebook has an independent saved evaluation result, it is treated as an implementation/prototype artifact rather than a distinct scored experiment.
- Results across experiments are not directly comparable unless they use the same dataset, split, context, vocabulary, and metric. The most reliable comparisons are the paired variants explicitly reported together in the cited bundles.
