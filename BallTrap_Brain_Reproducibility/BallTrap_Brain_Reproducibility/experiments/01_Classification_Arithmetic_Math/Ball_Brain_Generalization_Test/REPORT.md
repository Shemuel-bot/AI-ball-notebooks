# Generalization test of the hand-trained ball brain

The original saved brain was loaded and frozen. No hash trainer, parameter search,
or additional training was used. Its file and in-memory parameters were verified
unchanged after all tests.

| Test | Exact next-token accuracy |
|---|---:|
| Original brain: new prefixes, object prediction | 1,476/1,476 (100%) |
| Original brain: subsequent period | 1,476/1,476 (100%) |
| Original brain: subsequent end token | 1,476/1,476 (100%) |
| Original brain: maximum supported context | 12/12 (100%) |
| Separate control: eight retained object rules | 8/8 (100%) |
| Separate control: four omitted object rules | 0/4 (0%) |
| Separate controls: omit each of 12 rules in turn | 0/12 (0%) |
| Stress extension: insert an adverb before the verb | 0/12 (0%) |

## What the positive result means

123 new prefixes were formed by permuting zero to four known modifier words and
appending `the` or `a`. The seven prefixes previously checked were excluded.
Each new prefix was paired with all 12 object rules. There was no exact-context
overlap with the earlier 36 specification cases or 216 validation cases.
Some modifier permutations are awkward English; this is a synthetic test.

The brain also generated the full object -> period -> end sequence correctly
on all 1,476 new starting contexts. Period and end-token checks are reported
separately so they do not inflate the object-prediction result.

These contexts have new prefixes but the same final subject/verb combinations.
Those combinations were all explicitly programmed into the original brain.
The result shows correct reuse of the stored suffix rules across different
contexts and lengths. It does not show discovery of a new continuation rule.

## Testing unseen associations honestly

No subject/verb combination is held out from the original model: its original
hand construction fills every one of the 12 combinations. To probe this issue,
a separate copy had four rules removed in every slot region:

| Omitted rule | Expected token | Control prediction |
|---|---|---|
| cat drinks | water | empty |
| dog likes | bones | empty |
| boy likes | fish | empty |
| girl likes | apples | empty |

Each subject, verb, and expected object still appears in the eight retained
object rules. Hash coefficients, start positions, vocabulary, and all other
deflectors were unchanged. The original brain was never altered. The copy got
all eight retained rules right and none of the four omitted rules right.
Repeating the procedure with each individual rule omitted also gave 0/12.

This is a rule-removal control, not an independently trained held-out model.
It confirms that this hand parameterization stores separate pair associations
and supplies no mechanism to fill an unassigned pair bucket. The invented
preferences are also arbitrary: the retained rules alone do not uniquely imply
the omitted answers. These results do not establish that every possible
BallTrapBrain configuration must fail to generalize.

## Additional boundaries

At the supported maximum of 11 context words plus the query marker, all 12
object predictions remain correct. The input helper rejects all 12 tests
beyond that capacity, and all 12 tests containing unknown subject words.
These rejections describe input coverage, not prediction accuracy.

Inserting the known word `quietly` between subject and verb causes all 12
object predictions to become empty. This is explicitly an extension of the
original suffix grammar: it asks for tolerance to an intervening adverb.
The marker sees only the two preceding words, so it cannot use the now more
distant subject in this configuration. Reversing the subject and verb also
produces an empty output on all 12 probes; no accuracy label is assigned to
those malformed inputs.

## Reproduce

Run `python test_ball_generalization.py` after extracting this archive. NumPy
is the only external dependency. The archive includes the unchanged model and
module needed to reproduce the test, all scored predictions, coverage probes,
and machine-readable summary results.
