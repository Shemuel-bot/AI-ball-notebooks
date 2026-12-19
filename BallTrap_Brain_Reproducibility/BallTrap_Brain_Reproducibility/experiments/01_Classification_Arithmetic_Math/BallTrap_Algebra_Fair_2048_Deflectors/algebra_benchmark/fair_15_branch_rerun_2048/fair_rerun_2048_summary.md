# Fair algebra branch comparison with 2,048 deflectors

This run doubles the deflector count from 1,024 to 2,048. It repeats the fair 1-, 2-, 3-, and 15-branch comparison with the same equation splits, seeds (66, 123, 456), direction range (−16 to +16), frozen directions during branch training, and 1,000-update schedule. Each seed trains one direction map at 2,048 deflectors; all branch counts for that seed share the map.

The corrected initialization is the same as in the 1,024-deflector fair run: every branch gets a distinct, equal-sum signature over the six active prior-token positions; every observed position-token pair gets unique signed branch gains, centered across branches and scaled to match the previous initializer's aggregate energy; unobserved pairs and inactive future positions remain zero. The one-branch model remains the original single-path BallTrap brain.

## Results

Mean exact-answer accuracy across three seeds:

| Branches | Validation | In-range test | Held-out coefficients | Combined test |
|---:|---:|---:|---:|---:|
| 1 | 6.18% | 5.62% (337/6,000) | 4.27% (256/6,000) | 4.94% (593/12,000) |
| 2 | **6.48%** | **6.40% (384/6,000)** | **4.58% (275/6,000)** | **5.49% (659/12,000)** |
| 3 | 6.28% | 5.67% (340/6,000) | 4.37% (262/6,000) | 5.02% (602/12,000) |
| 15 | 6.35% | 5.75% (345/6,000) | 4.43% (266/6,000) | 5.09% (611/12,000) |

The test majority-answer baselines are 4.65% in-range and 4.85% on held-out coefficients. Two branches again lead on combined accuracy. Doubling deflectors improved combined test accuracy over the 1,024-deflector fair run for every branch count: 1 branch 4.76% → 4.94%, 2 branches 4.98% → 5.49%, 3 branches 4.74% → 5.02%, and 15 branches 4.74% → 5.09%. The improvement is mainly on in-range coefficients; all models remain below the majority baseline on held-out coefficients.

The 15-branch model selected step 0 in two of three seeds and step 900 in the other. Its mean training accuracy was 50.92%, versus 6.35% validation accuracy, so the larger model still shows a substantial memorization gap. Fifteen branches did not outperform two branches.

## Checks

For every seed and branch count, native compiled predictions matched the scoring helper. Route audits covered 28,000 ball positions per model. Each 15-branch checkpoint contains 15 distinct active gain rows and 15 distinct per-deflector offset columns; the earlier tied-branch issue is absent.
