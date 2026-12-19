# Riemannian Geometric Algebra Transformer (RGAT)

[![DOI](https://zenodo.org/badge/1145602390.svg)](https://doi.org/10.5281/zenodo.18475945)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Lean v2](https://img.shields.io/badge/Edition%202%20Lean-4.28.0-5e6ad2.svg)](revision2/lean-toolchain)
[![Lean v1](https://img.shields.io/badge/Edition%201%20Lean-4.24.0-5e6ad2.svg)](lean-toolchain)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Tests](https://github.com/zboi29/rgat_paper_review/actions/workflows/lean_action_ci.yml/badge.svg?branch=master&event=push)](https://github.com/zboi29/rgat_paper_review/actions/workflows/lean_action_ci.yml?query=branch%3Amaster+event%3Apush)

[Standard Attention as a Small-Angle Limit of Rotation-Based Transformers](docs/tex/rgat_paper.tex)
and the [supplement](docs/tex/si_rgat_paper.tex) introduce the **Riemannian
Geometric Algebra Transformer (RGAT)** as a Riemannian operator theory for machine
learning. The paper derives standard attention as a small-angle limit and
characterizes when a dot-product row reproduces the geometric law exactly at
finite angles. It also studies how approximation errors and ordered rotations
accumulate through depth. Cite the [Zenodo v0.1.2 release](https://doi.org/10.5281/zenodo.18511210)
for the first-edition proof project and numerical experiments.
Release **v0.2.0** includes the revised proofs, counterexamples and figure code. The [Zenodo series DOI](https://doi.org/10.5281/zenodo.18475945)
identifies the software across releases.

Download the [article PDF](https://github.com/zboi29/rgat_paper_review/releases/download/v0.2.0/rgat_paper.pdf)
and [supplementary PDF](https://github.com/zboi29/rgat_paper_review/releases/download/v0.2.0/si_rgat_paper.pdf)
from the tagged release. CI checks the two proof projects on separate runners.

## Review the two editions

| Edition | Lean project | Scope |
| --- | --- | --- |
| [First preprint](https://doi.org/10.21203/rs.3.rs-8811263/v1) | [Repository root](RgatPaperProofs.lean), 4.24.0 | Historical S1–S14 formal statements and original proofs |
| [Revised manuscript](docs/tex/rgat_paper.tex) | [revision2](revision2/README.md), 4.28.0 | Exact finite-angle transfer, sharp stability, uniform quaternion estimates, four counterexamples and their replacements |

Read Appendix A of the revised article alongside the [proof comparison](revision2/README.md).
The two builds are independent. The original proofs remain available under
their actual assumptions. The new witnesses distinguish the printed claims
from the claims already established in Lean.

~~~sh
(cd revision2 && lake exe cache get && lake build)
~~~

For a separate replay of the compiled declarations, see the
[formal review instructions](revision2/README.md#check-a-claim).

Build the manuscripts from their asset directory with a current TeX Live installation.

~~~sh
(cd docs/tex || exit 1
for paper in rgat_paper si_rgat_paper; do
  for pass in 1 2 3; do
    pdflatex -halt-on-error -interaction=nonstopmode "$paper.tex" || exit 1
  done
done)
~~~

## Review and reproduction

- [Reviewer’s guide](REVIEWERS.md) and [short review path](docs/review_path.md)
- [SI statement index](docs/si_lean_guide.md) and [v2 declaration index](revision2/RGAT.lean)
- [Module dependencies](docs/structure/dependency_graph.md) and [file summaries](docs/structure/file_summaries.md)
- [Python checks and figure commands](validation/README.md)

### Python setup

From the repository root, use Python 3.10 or newer.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

The manuscripts use the three supplied figure PDFs. Rebuilding the articles
does not require running the simulations.

### First-edition proof project

Install [Lean with Elan](https://lean-lang.org/install/) for either edition.
From the repository root, build the historical project separately.

~~~sh
lake exe cache get
lake build
~~~

Each project has its own toolchain and mathlib pin. The cache command
downloads precompiled dependencies and is optional for a source build.
On a resource-constrained machine, build one edition at a time.
