# Supplementary Information and Lean

## Revised manuscript

The [v2 declaration index](../revision2/RGAT.lean) groups results by their
LaTeX labels in the [article](tex/rgat_paper.tex) and [SI](tex/si_rgat_paper.tex).
Search for `-- supplement:` to locate S1–S14 and the four additional
propositions. The [comparison](../revision2/README.md) relates the witnesses
to the first edition and explains which hypotheses changed.

## First-edition formal statements

Read the [original SI](tex/old_revisions/si_rgat/2026-02-06/si_rgat_v1.tex)
alongside the declarations below. Names are stable search anchors within
the linked modules. The root project uses Lean 4.24.0.

| SI | Statement | Proof | Scope |
| --- | --- | --- | --- |
| S1 | [Basic] | `sign_invariance` | Rotor representatives |
| S2 | [SmallAngle] · `LemmaS2Statement` | `LemmaS2` in [SmallAngle] | Small-angle expansion |
| S3 | [Statements] · `LemmaS3Statement` | `LemmaS3` in [Proofs] | Maximum-norm softmax estimate |
| S4 head | [Logits] · `BridgeTheoremHeadStatement` | `bridge_theorem_head` in [Logits] | Order-two bound with positive temperature floor |
| S4 stack | [Statements] · `BridgeTheoremStackStatement` | `BridgeTheoremStack` in [Proofs] | Depth times the product of gains, each at least one |
| S5 | [Logits] · `TheoremS5Statement` | `TheoremS5` in [Proofs] | Markov averaging |
| S6 | [Logits] · `CorollaryS6Statement` | `CorollaryS6` in [Proofs] | Nonexpansion |
| S7 | [Logits] · `LemmaS7Statement` | `LemmaS7` in [Proofs] | Truncation identity |
| S8 | [Logits] · `CorollaryS8Statement` | `CorollaryS8` in [Proofs] | Truncation bound |
| S9 | [Transformers] · `TheoremS9Statement` | `TheoremS9` in [Proofs] | Common left multiplication and linear value transformation |
| S10 | [Statements] · `TheoremS10Statement` | `TheoremS10` in [Proofs] | Gradient for a selected representative |
| S11 | [Proofs] · `CorollaryS11Statement` | `CorollaryS11` in [Proofs] | Negative gradient direction |
| S12 | [Statements] · `LemmaS12Statement` | `LemmaS12` in [Proofs] | Joint premises force zero increments |
| S13 | [Statements] · `TheoremS13Statement` | `TheoremS13` in [Proofs] | Residual constant chosen after the product |
| S14 | [Statements] · `CorollaryS14Statement` | `CorollaryS14` in [Proofs] | Stack and generator estimates for the given depth |

[Basic]: ../RgatPaperProofs/Geometry/Basic.lean
[SmallAngle]: ../RgatPaperProofs/Geometry/SmallAngle.lean
[Logits]: ../RgatPaperProofs/Attention/Logits.lean
[Statements]: ../RgatPaperProofs/Gradients/Statements.lean
[Proofs]: ../RgatPaperProofs/Gradients/Proofs.lean
[Transformers]: ../RgatPaperProofs/Transformers/Statements.lean

See the [review path](review_path.md) for build instructions and the
[module map](structure/file_summaries.md) for dependencies.
