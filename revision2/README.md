# Formal comparison of the two editions

The [article](../docs/tex/rgat_paper.tex) and [supplement](../docs/tex/si_rgat_paper.tex)
introduce the Riemannian Geometric Algebra Transformer (RGAT) as a theory
of geometric operators for machine learning. The [v0.1.2 archive](https://doi.org/10.5281/zenodo.18511210)
contains the first Lean formalization and Python experiments.
The revised sources accompany software v0.2.0 in the same
[Zenodo series](https://doi.org/10.5281/zenodo.18475945). Article
Appendix A compares the original printed argument, the proposition actually proved and the v2 result.

## Check a claim

Run from this directory with Elan. The first command downloads precompiled
mathlib artifacts and may be omitted for a source build.

~~~sh
lake exe cache get
lake build
~~~

For an optional separate kernel replay, run the following after the build
completes. The checker imports compiled dependencies for each module and
can require substantial memory. Limit concurrency on a workstation.

~~~sh
LEAN_NUM_THREADS=1 lake env leanchecker RGAT
~~~

[RGAT.lean](RGAT.lean) indexes the Lean declarations for the
14 main and 18 supplementary statements and the four witness families.
Each `#check` exposes the type of a result. The build checks the proofs,
and `leanchecker RGAT` replays the declarations under the `RGAT` module prefix.
The last two checks cover the comparisons in article Appendix A.3 and A.4.

The four counterexamples have different targets. The bracket and logit
examples contradict printed identities under the original angular convention.
The translation and expanding examples disprove inferences from layer gains
alone. They concern general Lipschitz maps and do not establish a failure
of any particular attention model. None contradicts the first-edition Lean
theorems under their formal hypotheses.

| Question | First edition | Counterexample and revised guarantee |
| --- | --- | --- |
| S2–S4, which Gaussian? | [logits_approx and bridge_theorem_head](../RgatPaperProofs/Attention/Logits.lean) already keep the physical factor four. The printed substitution drops it. | [factorMismatch and noQuarticRepair](RGAT/Theory/Foundations/Bridge/Counterexamples.lean) exclude the unscaled quartic remainder. [Exact transfer](RGAT/Theory/Foundations/Bridge.lean), [least correction width](RGAT/Theory/Foundations/Width.lean) and [read bounds](RGAT/Theory/Foundations/ReadTransfer.lean) separate exact and approximate claims. |
| S4, how many injections? | [BridgeTheoremStackStatement](../RgatPaperProofs/Gradients/Statements.lean) includes the depth factor and assumes gains at least one. | [stackMismatch](RGAT/Theory/Foundations/Bridge/Counterexamples.lean) refutes the printed product by itself. [recover_stack_bound](RGAT/Comparison.lean) recovers the older numerical estimate from the new suffix bound. |
| S10–S13, which lift and which bracket? | [energy_f](../RgatPaperProofs/Gradients/Statements.lean) selects a representative. The old quaternion bracket is correct. The S12 premises force zero increments, and [TheoremS13](../RgatPaperProofs/Gradients/Proofs.lean) permits a residual constant chosen after the product. | [Alignment](RGAT/Theory/Foundations/Alignment.lean) fixes the nearer lift in an open hemisphere. [ij_witness](RGAT/Theory/Foundations/Depth/Counterexamples.lean) excludes the printed unscaled bracket. [quaternion_generator](RGAT/Theory/Foundations/Depth/Analytic.lean) fixes the radius and constant before the path. [separated_orders](RGAT/Comparison.lean) compares the scalar intervals given those uniform errors. |
| S14, uniform in depth? | For a fixed stack the old bound allows the gain product to depend on depth. | [expanding_stack](RGAT/Theory/Foundations/Depth/Counterexamples.lean) defeats a uniform linear estimate from individual bounds alone. [gain_iff](RGAT/Theory/Foundations/Sharp.lean) characterizes the least bound under the scalar recurrence. |

## Scope and source correspondence

The revised project is self-contained apart from Lean and the mathlib
dependencies pinned in this directory. The review boundary is the
[article](../docs/tex/rgat_paper.tex), its
[supplement](../docs/tex/si_rgat_paper.tex) and the comparison of editions
in article Appendix A. Include a result only if it establishes a manuscript
claim, a counterexample, an edition comparison or a prerequisite for one of
these proofs. Keep both the witness and the corrected result.

The `Paper` annotations use repository-relative paths and manuscript labels.
A `Ledger` identifier names a local declaration with the leading `RGAT.`
omitted. The two comparison corollaries in [Comparison.lean](RGAT/Comparison.lean)
address sections A.3 and A.4 of the article.

| Prerequisite | Role in the supplement |
| --- | --- |
| [Gibbs](RGAT/Theory/Foundations/Prerequisites/Gibbs.lean) | S3–S5 use a finite normalizer, positive masses and the derivative of a log probability. |
| [Retained support](RGAT/Theory/Foundations/Prerequisites/RetainedSupport.lean) | S7–S8 express the truncation error through the omitted mass and conditional means. |
| [Spherical geometry](RGAT/Theory/Foundations/Prerequisites/SphericalGeometry.lean) | S10–S11 differentiate the alignment energy on the chosen hemisphere, including coincidence. |
| [Composition](RGAT/Theory/Foundations/Prerequisites/Composition.lean) | S12–S13 recover the ordered commutator sum and count its pairs. |

The [original article](../docs/tex/old_revisions/rgat/2026-02-06/rgat_v1.tex)
and [original SI](../docs/tex/old_revisions/si_rgat/2026-02-06/si_rgat_v1.tex)
preserve the source in review commit b391045. The original project at
the repository root retains Lean 4.24.0 and its own mathlib pin. Run
the original build from the root. The two environments are independent.
