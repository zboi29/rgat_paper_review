# Symbolic checks and figures

Run these commands at the repository root after the [Python setup](../README.md#python-setup).
The [revised manuscript](../docs/tex/rgat_paper.tex) combines a new finite-angle
example with two historical panels. The Python scripts illustrate individual
identities or measurements. See the [v2 proof guide](../revision2/README.md)
for the assumptions behind the uniform guarantees.

## First-edition symbolic checks

The scripts in [symbolic/](symbolic/) use the **first-edition** numbering.
Their references to `si_rgat_paper.tex` refer to the
[archived SI](../docs/tex/old_revisions/si_rgat/2026-02-06/si_rgat_v1.tex).
Observe the angular convention in each calculation. S2 exponentiates
the full generator and recovers a factor of four in the squared distance.
S4 **assumes** half-angle coordinates in its quadratic input and then
checks the remaining key-norm term. For the revised coefficient, see
[the formal comparison](../revision2/README.md).

| Script in `validation/symbolic/` | Scope |
| --- | --- |
| `validation_s1_sign_invariance.py` | Rotor sign invariance |
| `validation_s2_small_angle.py` | Leading term in the squared-distance expansion |
| `validation_s3_softmax_stability.py` | Softmax Jacobian entries, row-sum estimate and numerical check |
| `validation_s4_bridge_theorem.py` | Quadratic logit difference after a query-only shift |
| `validation_s5_markov_diffusion.py` | Positive kernel, normalization and S6 averaging bound |
| `validation_s7_s8_truncation.py` | Lemma S7 truncation identity and Corollary S8 bound |
| `validation_s9_gauge_equivariance.py` | Invariance under a common left unit rotation |
| `validation_s10_geodesic_gradient.py` | Coefficient of the projected gradient for a chosen lift |
| `validation_s12_bch_accumulation.py` | Pair terms through three factors in the second-order expansion |
| `validation_s13_depth_curvature.py` | Pair count times an assumed quadratic scale per commutator |
| `validation_s14_rotor_flow_approx.py` | Per-layer recurrence with unit gain |

For S11 consult the [Lean statement and proof](../docs/si_lean_guide.md).
Run a script directly or use the loop below. Leave Python assertions enabled.

~~~sh
python validation/symbolic/validation_s1_sign_invariance.py
~~~

~~~sh
for script in validation/symbolic/*.py; do
  python "$script" || exit 1
done
~~~

## Reproducing the figures

~~~sh
export MPLBACKEND=Agg
python -m unittest discover -s validation/plotting
python validation/plotting/figure1_conceptual_bridge.py --output_dir results/figures
OMP_NUM_THREADS=1 python validation/plotting/figure2_3_bridge_theorem.py \
  --output_dir results/figures --seed 42 --tau 1 --depth_epsilon 0.1
~~~

| File prefix | Position in v2 | Interpretation |
| --- | --- | --- |
| figure_1 | Main Figure 1 | Orthographic view of the rotor section and its planar generators. The plotted example uses T = 4τ and equal key norms. The defect correction recovers the geometric law. The deterministic calculation checks unrounded log odds. |
| figure_2 | SI Figure S1 | The angle label is the physical angle. The kernel curves match through second order, and the fixed-depth constants illustrate slopes only. |
| figure_3 | Main Figure 2 | The fitted slope is 1.988 for the original Gaussian sampling protocol. The depth sweep sums independent local discrepancies. The inset uses cross products, half the quaternion commutators in v2. |

Compare against the PDFs in [the manuscript assets](../docs/tex/figures).
The two historical plots use the original generator, including its labels.
Timestamps, fonts and numerical libraries can change the rendered bytes.
To reproduce the old conceptual figure use the generator in commit b391045.
