# Reviewer’s guide

[Standard Attention as a Small-Angle Limit of Rotation-Based Transformers](docs/tex/rgat_paper.tex)
introduces the Riemannian Geometric Algebra Transformer (RGAT) through a
mathematical question. Under which conditions does a geometric law of
attention yield a standard dot-product row? The evidence consists of
derivations, formal proofs, symbolic calculations and illustrative numerical
experiments. The experiments concern the operator and its scaling. They
do not measure a trained model’s quality.

## Choose a claim and its edition

| Material | Manuscript | Lean project |
| --- | --- | --- |
| Revised article and SI, release v0.2.0 | [Main](docs/tex/rgat_paper.tex) · [SI](docs/tex/si_rgat_paper.tex) | [Claim index](revision2/RGAT.lean) · [Comparison](revision2/README.md) |
| First edition, historical proof release v0.1.2 | [Main](docs/tex/old_revisions/rgat/2026-02-06/rgat_v1.tex) · [SI](docs/tex/old_revisions/si_rgat/2026-02-06/si_rgat_v1.tex) | [Root project](RgatPaperProofs.lean) · [SI mapping](docs/si_lean_guide.md) |

Read the main proof sketch with its SI derivation. Compare the hypotheses,
conclusion and order of quantifiers with the declarations in the relevant
project. A successful build checks the formal statements. Matching those
statements to the argument in print requires a separate comparison.
The [short review path](docs/review_path.md) gives a worked example.

## Scientific checks

| Question | Where to look |
| --- | --- |
| Which angular convention yields the small-angle coefficient? | Main Appendix A.1, SI S2–S4 and the first [logit expansion](RgatPaperProofs/Attention/Logits.lean). Check the factor four in the squared distance before comparing temperatures. |
| What does equality at finite angles cost? | Main Appendix A.5 and the proofs on [row equality](revision2/RGAT/Theory/Foundations/Bridge.lean) and [minimum correction width](revision2/RGAT/Theory/Foundations/Width.lean). Distinguish a row-constant logit shift from a key-dependent correction. |
| When does the rotation quotient determine the alignment flow? | Main Appendix A.2, SI S10–S11 and [Alignment](revision2/RGAT/Theory/Foundations/Alignment.lean). Check which lift is chosen and where the branch is smooth. |
| Does the curvature estimate hold uniformly over paths? | Main Appendix A.3, SI S12–S13 and the [analytic generator](revision2/RGAT/Theory/Foundations/Depth/Analytic.lean). Check that the radius and constant are fixed before the sequence of increments. |
| How do local errors propagate? | Main Appendix A.4, SI S4 and S14, and the [comparison corollaries](revision2/RGAT/Comparison.lean). Check the order of composition and the gain applied to each injected error. |

The [four witness families](revision2/README.md#check-a-claim) test two
printed identities and two proposed inferences from layerwise bounds.
The earlier Lean theorems remain valid under their stated hypotheses.

## Reproduce the checks

- [Build both projects separately](docs/review_path.md#build-the-selected-project).
  The revised project also supports [kernel replay](revision2/README.md#check-a-claim).
- [Build both manuscripts](README.md#review-the-two-editions) from the supplied figure PDFs.
- [Inspect the Python checks and recover the figures](validation/README.md).
  Figure 1 tests an exact finite-angle conversion. Figure 2 and SI Figure S1
  retain the historical numerical and schematic panels.

For a reproducible review, record the release or commit, toolchain, exact
declaration and any assumptions needed to apply it. Distinguish an observed
numerical slope from a uniform bound proved over a specified domain.
