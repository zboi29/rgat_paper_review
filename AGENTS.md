# RGAT paper proofs

## Scope

Use **Riemannian Geometric Algebra Transformer (RGAT)** for the theory
introduced in the paper. “Rotation-based” describes the geometry in the
title. The central question is how standard attention arises from an
operator on rotations and when the two normalized rows agree exactly.

## Preserve both editions

- The [revised manuscript](docs/tex/rgat_paper.tex) and
  [SI](docs/tex/si_rgat_paper.tex) correspond to
  [revision2/](revision2/README.md), Lean 4.28.0. Cite a manuscript label
  and the matching declaration in [RGAT.lean](revision2/RGAT.lean).
  Keep helper proofs with their mathematical dependencies. Retain each
  counterexample alongside the corrected result.
- The [archived manuscript](docs/tex/old_revisions/rgat/2026-02-06/rgat_v1.tex),
  [original SI](docs/tex/old_revisions/si_rgat/2026-02-06/si_rgat_v1.tex) and
  root Lean 4.24.0 project preserve the first edition. Cite its equation or
  theorem number and check the [historical declaration](docs/si_lean_guide.md).
  Preserve these sources, the original numerical generator and its two panels.
- When comparing editions, distinguish the printed argument, the statement
  proved and the new claim. Check generator units, choice of lift, order of
  quantifiers and dependence on depth. Keep release numbers separate from
  manuscript versions and Lake package versions.

## Verify changes

1. Follow the [review path](docs/review_path.md) and the
   [module map](docs/structure/file_summaries.md). Compare hypotheses with
   the paper before relying on a proof.
2. Use the [local Python environment](README.md#python-setup) for validation
   scripts. Follow the [figure guide](validation/README.md). Preserve the
   distinction between illustrative sweeps, symbolic checks and formal proofs.
3. Build from the directory containing the relevant Lake project. Run
   `lake build` from the root for the first edition and
   `(cd revision2 && lake build)` for v2. Open that same project directory
   when using the Lean extension. Record which checks actually ran.
4. After a manuscript change rebuild both articles from the supplied assets
   using the [TeX instructions](README.md). Check references and figure labels.
