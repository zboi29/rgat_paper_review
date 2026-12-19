# Lean file summaries

Use the [dependency graph](dependency_graph.md) for import order and the
[SI guide](../si_lean_guide.md) for statement names.

## Revised edition

[RGAT.lean](../../revision2/RGAT.lean) indexes manuscript claims and witnesses.
[Comparison.lean](../../revision2/RGAT/Comparison.lean) proves the interval
separation and stack-bound implications in Appendix A.3–A.4.
Within [Foundations](../../revision2/RGAT/Theory/Foundations/), the following
modules group related arguments.

| Modules | Mathematical scope |
| --- | --- |
| Bridge, Spin, Width | Softmax stability, small-angle coefficients, exact transfer and minimum correction width |
| Diffusion, ReadTransfer, Extremizers | Normalized reads, truncation, stability and sharp examples |
| Spectral | Stationarity, contraction and spectral bounds |
| Alignment | Gradient and flow on the chosen lift |
| Depth, Depth.Analytic | Ordered products, commutators and a uniform local remainder |
| Bridge.Counterexamples, Depth.Counterexamples, Sharp | Four witnesses, uniqueness of the bracket scale and the sharp gain criterion |
| Prerequisites | Shared facts on Gibbs laws, spherical geometry, retained support and composition |

## First edition

- `RgatPaperProofs/Main.lean` — Main entrypoint importing umbrella modules.
- `RgatPaperProofs/Geometry.lean` — Umbrella for geometry-related submodules.
- `RgatPaperProofs/Geometry/Basic.lean` — Core geometry defs (`s_sim`, `d_geo`) and sign invariance.
- `RgatPaperProofs/Geometry/ExpApprox.lean` — exp/approximation lemmas (cos/sinc bounds, inner expansion).
- `RgatPaperProofs/Geometry/SmallAngle.lean` — arccos/inner bounds, small‑angle expansion, and Lemma S2 alias.
- `RgatPaperProofs/Attention.lean` — Umbrella for attention submodules.
- `RgatPaperProofs/Attention/Softmax.lean` — softmax definition, derivatives, Jacobian bounds, norm lemmas.
- `RgatPaperProofs/Attention/Logits.lean` — pure‑quaternion embedding, logits, S4 bridge theorem and S5–S8 statements.
- `RgatPaperProofs/Transformers.lean` — Umbrella for transformer statements.
- `RgatPaperProofs/Transformers/Statements.lean` — Theorem S9 statement.
- `RgatPaperProofs/Gradients.lean` — Umbrella for gradients.
- `RgatPaperProofs/Gradients/Statements.lean` — Statements for S3, the S4 stack clause, S10 and S12–S14.
- `RgatPaperProofs/Gradients/Proofs.lean` — Proofs for S3, the S4 stack clause and S5–S14, including the S11 statement.
