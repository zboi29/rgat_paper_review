# A short review path

## Follow the bridge theorem across editions

1. Read Appendix A.1 of the [article](tex/rgat_paper.tex) with
   [SI S2–S4](tex/si_rgat_paper.tex). Compare the exponential coordinates
   with the angle used in the squared distance.
2. Open the [first head proof](../RgatPaperProofs/Attention/Logits.lean).
   Search for `logits_approx`, `logits_expansion` and
   `bridge_theorem_head`. The factor four in the expansion is consistent
   with an order-two estimate even where the printed leading coefficient
   differs.
3. Compare [factorMismatch and noQuarticRepair](../revision2/RGAT/Theory/Foundations/Bridge/Counterexamples.lean)
   with [correctedExpansion and exactBridge](../revision2/RGAT/Theory/Foundations/Bridge.lean).
   The witness rules out absorbing the coefficient error into a fourth-order
   remainder. The exact identity keeps the full defect.
4. Find `thm:bridge` in the [v2 index](../revision2/RGAT.lean).
   Each `#check` prints a declaration type. Follow the imports to inspect
   its proof. Use the [edition comparison](../revision2/README.md) to
   repeat the exercise for stack propagation and ordered products.

## Build the selected project

With [Elan](https://lean-lang.org/install/) installed, start at the repository
root. Each command builds only its indicated edition.

~~~sh
# Revised article and SI
(cd revision2 && lake exe cache get && lake build)

# First edition
lake exe cache get && lake build
~~~

The cache commands retrieve precompiled dependencies. A fresh installation
may need substantial disk space for each Lean and mathlib version. Run one
build at a time. For a separate replay of v2, follow the
[checker instructions](../revision2/README.md#check-a-claim).

For other claims, use the [SI statement map](si_lean_guide.md) and
[reviewer’s guide](../REVIEWERS.md).
