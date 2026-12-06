"""Independently check the worked-example samples against the small model in each lesson."""

import json
from fractions import Fraction
from math import comb, copysign, cos, floor, hypot, isclose, log2, pi, sin, sqrt
from pathlib import Path


def fibonacci(index):
    previous, current = 0, 1
    for _ in range(index):
        previous, current = current, previous + current
    return previous


# Lessons with the same numerical benchmark may illustrate different concepts.
BENCHMARKS = [
    (lambda x: 3 - x, [
        "propositions-implications",
        "regression-residuals-diagnostics",
    ]),
    (lambda x: int(x == 0), ["quantifiers-counterexamples"]),
    (lambda x: min(x, 2), ["sets-functions"]),
    (lambda x: x, [
        "relations-orders",
        "inner-products",
        "compactness-extreme-values",
        "line-surface-volume-integrals",
        "gauss-stokes-theorems",
        "complex-contour-integrals",
        "wirtinger-gradients",
        "tensor-networks-contraction",
        "high-dimensional-geometry",
        "lie-brackets-commutators",
        "rigid-rotation-translation",
        "local-gauge-transport",
        "linear-nullspace-implicit-bias",
        "typed-lambda-proof-search",
        "repeated-game-regret-comparators",
        "buckingham-groups-law-identification",
        "stochastic-processes",
        "regular-perturbation-residual-certificates",
        "euclidean-quantum-kernels-and-time-slicing",
        "spacetime-observation-and-redshift",
        "weak-field-orbital-clock-approximation",
        "landauer-erasure-and-its-assumptions",
    ]),
    (lambda x: x * (x + 1) % 2, ["proof-strategies"]),
    (lambda x: x * (x + 1) / 2, ["mathematical-induction"]),
    (lambda x: 60 * x, ["numbers-ratios-units"]),
    (lambda x: 4 + x * x, ["real-complex-numbers"]),
    (lambda x: 9 - 3 * x, ["equations-inequalities"]),
    (lambda x: 1 / x, [
        "polynomial-rational-functions",
        "laplace-posterior-approximation",
        "concentration-finite-averages",
        "bounded-compact-operators",
        "random-feature-kernel-approximation",
        "ill-posedness-and-singular-modes",
    ]),
    (lambda x: log2(x), [
        "exponentials-logarithms",
        "information-theory",
        "finite-posterior-pac-bayes",
        "classical-quantum-ensembles-holevo-information",
        "finite-field-measure-and-thermal-free-energy",
    ]),
    (lambda x: cos(pi * x), [
        "trigonometry-coordinates",
        "graph-u1-local-frames-wilson-loops",
    ]),
    (lambda x: (x - 3) / 2, ["composition-inverse-functions"]),
    (lambda x: 1 - 2 ** (-x), ["sequences-series"]),
    (lambda x: 1 + 10 / x, ["asymptotic-growth"]),
    (lambda x: 8 - x, [
        "binomial-inclusion-exclusion",
        "ablations-and-randomized-negative-controls",
    ]),
    (lambda x: fibonacci(int(x) + 1), ["recurrences-generating-functions"]),
    (lambda x: x - 1, [
        "graphs-trees-dags",
        "gauge-orbits-tree-fixing-boundary-anchors",
    ]),
    (lambda x: 1 + x, [
        "paths-cycles-connectivity",
        "bias-variance-consistency",
        "accelerated-coordinates-and-invariant-readings",
    ]),
    (lambda x: x % 2, [
        "boolean-algebra",
        "automata-formal-languages",
        "homomorphisms-isomorphisms",
    ]),
    (lambda x: 2 ** (3 - x), ["posets-lattices"]),
    (lambda x: 2 ** (-x), [
        "finite-state-transitions",
        "series-convergence-tests",
        "pointwise-uniform-convergence",
        "spatial-spectra-decay-and-correlation-length",
        "scale-separation-memory-and-adiabatic-elimination",
        "seeds-uncertainty-and-paired-sign-tests",
    ]),
    (lambda x: 2 ** x, [
        "eigenvalues",
        "bayesian-inference",
        "variable-elimination-orders",
        "budgeted-description-search",
        "discrete-adjoint-sensitivity",
        "sequential-off-policy-weights",
        "differential-equations",
        "discrete-adjoint-for-terminal-control",
    ]),
    (lambda x: 8 * x, [
        "chain-rule",
        "hamming-linear-codes",
    ]),
    (lambda x: 1 + (x != 0), [
        "vector-spaces-rank",
        "parameter-identifiability-and-sensor-design",
    ]),
    (lambda x: 2 * x, [
        "determinants-traces",
        "kronecker-products",
        "vector-fields-divergence-curl",
        "bayesian-model-comparison",
        "fano-error-bounds",
        "gaussian-width-geometry",
        "tree-belief-propagation",
        "integral-kernel-operators",
        "differential-forms-stokes",
        "markov-transitions-generators",
        "initial-data-temporal-order",
        "inverse-problems",
        "teleportation-superdense-coding-resources",
        "finite-gaussian-field-sources-connected-correlations",
        "geodesics-straight-lines-and-great-circles",
        "photodiode-noise-and-equivalent-bandwidth",
        "generators-twist-exponentials",
        "ideal-gas-two-path-heat-work",
    ]),
    (lambda x: x * x, [
        "positive-semidefinite-matrices",
        "integration-fundamental-theorem",
        "algebraic-symmetries",
        "expectation-variance",
        "jensen-information-inequalities",
        "distributions-test-functions",
        "manufactured-convergence-verification",
        "si-dimension-algebra",
        "no-cloning-bb84-information-disturbance",
        "dimensions-limits-and-convergence-checks",
    ]),
    (lambda x: x - 3, [
        "quadratic-forms-orders",
        "observation-and-dynamics-residuals",
    ]),
    (lambda x: x + 1, ["limits-continuity-completeness"]),
    (lambda x: abs(x) / x, ["differentiability-mean-value"]),
    (lambda x: (1 + x) ** 2 - (1 + 2 * x), ["taylor-remainders"]),
    (lambda x: (x - 1) ** 2, ["convexity-first-order"]),
    (lambda x: 1 / (2 * sqrt(x)), ["implicit-inverse-functions"]),
    (lambda x: (1j ** int(x)).imag, ["complex-polar-maps"]),
    (lambda x: abs(1 / x), ["analytic-functions-singularities"]),
    (lambda x: (-1) ** int(x), ["analytic-continuation-branches"]),
    (lambda x: 1 + x * x, [
        "complex-linear-algebra",
        "relativistic-kinematics-four-momentum",
    ]),
    (lambda x: 2 + 2 * cos(pi * x), [
        "complex-signals-phase",
        "real-time-phase-and-classical-limit",
    ]),
    (lambda x: 6 * x, [
        "tensor-order-shapes",
        "autodiff-jvp-vjp",
    ]),
    (lambda x: 2 + 3 * x, [
        "tensor-indices-contractions",
        "kalman-position-velocity",
    ]),
    (lambda x: 6 * x ** 2, ["multilinear-maps"]),
    (lambda x: 4 + 2 * x, ["broadcasting-semantics"]),
    (lambda x: 3 * x, [
        "tensor-cp-tucker",
        "fubini-tonelli-series",
        "sat-independent-set-reduction",
    ]),
    (lambda x: x ** 3, ["tensor-storage-cost"]),
    (lambda x: (x + 3) % 5, ["groups-rings-fields"]),
    (lambda x: 2 * x % 6, ["subgroups-quotients"]),
    (lambda x: x * x % 5, ["polynomials-finite-fields"]),
    (lambda x: 2 * x % 4, ["modules-linear-actions"]),
    (lambda x: (x - 1) * (x - 3), ["polynomial-systems"]),
    (lambda x: x / 6, ["probability-spaces-events"]),
    (lambda x: floor(x / 2) / 3, ["conditional-probability-independence"]),
    (lambda x: comb(2, int(x)) / 4, ["probability-distributions"]),
    (lambda x: x / 2, [
        "mass-density-cdf",
        "lebesgue-simple-functions",
        "hoeffding-bernstein-bounds",
        "bayesian-markov-factorization",
        "random-cuts-matching-approximation",
        "poisson-boundary-existence-gauge",
        "energy-bounds-and-system-measurements",
        "gaussian-bayesian-inversion",
        "godunov-burgers-conservative-shock-entropy",
    ]),
    (lambda x: Fraction(1, 2) if x in (1, 2) else 0, ["joint-marginal-conditional"]),
    (lambda x: 1 + 2 * x, [
        "reparameterization-gradients",
        "rkhs-mercer-features",
    ]),
    (lambda x: x / 4, [
        "sigma-algebras-measures",
        "likelihood-mle-map",
        "seeded-bandit-regret-policies",
        "effective-theory-heavy-mode-matching",
    ]),
    (lambda x: 0, [
        "almost-sure-null-sets",
        "gyroscopic-force-energy-momentum",
    ]),
    (lambda x: 4 * x, ["probability-measures-expectations"]),
    (lambda x: 1 - x, [
        "interchanging-probability-integrals",
        "binary-channel-capacity",
        "qubit-channel-kraus-choi-verification",
        "system-environment-stinespring-reference",
    ]),
    (lambda x: (4 + x) / 2, ["samples-parameters-estimators"]),
    (lambda x: 2 / sqrt(x), ["statistical-estimation"]),
    (lambda x: Fraction(2, 3) ** x * Fraction(1, 3) ** (3 - x), ["exponential-families-sufficiency"]),
    (lambda x: x / 20, ["power-multiple-comparisons"]),
    (lambda x: (1 + x) / (2 + x), ["conjugate-posterior-predictive"]),
    (lambda x: x / (1 + x), [
        "latent-mixtures-em",
        "factor-graphs-products",
        "hmm-forward-backward",
        "gaussian-process-posteriors",
        "sinkhorn-entropic-couplings",
    ]),
    (lambda x: (x - 3) / 4, ["predictive-uncertainty-calibration"]),
    (lambda x: 2 - log2(x), ["conditional-entropy-mutual-information"]),
    (lambda x: -log2(x), ["cross-entropy-kl"]),
    (lambda x: x / 8, ["information-units-normalization"]),
    (lambda x: 4 / (1 + x), ["regularization"]),
    (lambda x: x * x / 2, [
        "sub-gaussian-tail-bounds",
        "local-global-discretization-error",
        "scalar-field-action-boundary-variation",
        "connected-generators-and-legendre-effective-actions",
        "circle-position-velocity-acceleration",
    ]),
    (lambda x: 4 ** x, ["curse-effective-dimension"]),
    (lambda x: int(x >= 2), ["repetition-error-correction"]),
    (lambda x: copysign(1, x), ["weak-derivatives-sobolev"]),
    (lambda x: x * (1 - x), [
        "polynomial-spline-approximation",
        "brownian-bridge-time-slicing-measure",
    ]),
    (lambda x: 6 / (1 + x), ["kernel-ridge-regression"]),
    (lambda x: (x + 1) / 2, ["convolution-boundary-theorem"]),
    (lambda x: cos(2 * pi * x), ["sampling-aliasing"]),
    (lambda x: (1 + cos(pi * x)) / 2, [
        "fir-frequency-response",
        "photonic-interferometers-and-matrix-products",
    ]),
    (lambda x: Fraction(1, 2) / (Fraction(1, 4) + x), ["inverse-filtering-regularization"]),
    (lambda x: min(x, 8 - x), ["circle-metrics-geodesics"]),
    (lambda x: x % (2 * pi), [
        "sphere-connection-holonomy",
        "curvature-covariant-derivatives-and-holonomy",
    ]),
    (lambda x: 3 - int(x >= 1) - int(x >= 2), ["rips-homology-persistence"]),
    (lambda x: 1 / (x * x), ["coordinate-invariant-metrics"]),
    (lambda x: abs(x), [
        "invariance-equivariance-maps",
        "heat-boundary-corner-compatibility",
    ]),
    (lambda x: 2, [
        "reynolds-symmetry-constraints",
        "stable-exponentials-logsumexp",
        "poisson-difference-volume-element",
    ]),
    (lambda x: max(0, x), ["constrained-first-order-optimality"]),
    (lambda x: max(3 - x, 0), ["lasso-ridge-regularization"]),
    (lambda x: 2 * x - 1, ["stochastic-optimization"]),
    (lambda x: 1 - 2 * x, ["smoothness-learning-rate"]),
    (lambda x: 2 * x + 1, ["momentum-adaptive-updates"]),
    (lambda x: -x * x, ["saddles-flat-plateaus"]),
    (lambda x: 2 * abs(x), ["distributed-local-drift"]),
    (lambda x: 1 / (2 * x), [
        "implicit-solution-sensitivity",
        "inverse-square-effective-potential",
    ]),
    (lambda x: (x - 1) ** 2 / 2, ["bregman-generator-geometry"]),
    (lambda x: -x, [
        "linear-nonlinear-ode-flows",
        "fokker-planck-gaussian-flux",
        "reverse-time-score-conditions",
    ]),
    (lambda x: 4 + x, ["stochastic-lqg-bellman"]),
    (lambda x: 10 * x, ["matrix-chain-dynamic-programming"]),
    (lambda x: (1 + x) / 2, [
        "observational-equivalence-causal-bounds",
        "correlation-in-measurement-uncertainty",
    ]),
    (lambda x: x * x + Fraction(1, 4), [
        "lyapunov-nonnormal-metric",
        "phase-portraits-fixed-points",
    ]),
    (lambda x: 8 / 2 ** x, ["linear-drag-time-regimes"]),
    (lambda x: sqrt(x), ["oscillator-nondimensional-similarity"]),
    (lambda x: (3 - x) ** 2, ["galilean-observers-frame-energy"]),
    (lambda x: 4 * cos(pi * x / 2) ** 2 + sin(pi * x / 2) ** 2, ["rotational-covariance-material-symmetry"]),
    (lambda x: 5 - x, ["research-methods"]),
    (lambda x: 1, ["quantum-instruments-records-feedforward"]),
    (lambda x: 3 * x * x * (1 - x) + x ** 3, ["quantum-error-correction-syndrome-knill-laflamme"]),
    (lambda x: x - 2, [
        "graph-gauss-constraints-physical-phase-space",
        "regime-dependent-model-discrepancy",
    ]),
    (lambda x: x ** 4 / 4, ["finite-quartic-scalar-gibbs-fields"]),
    (lambda x: Fraction(1, 2), ["criticality-universality-and-finite-size-scaling"]),
    (lambda x: comb(2, (int(x) + 2) // 2), ["renormalization-and-real-space-coarse-graining"]),
    (lambda x: 1 / sqrt(1 - x * x), ["special-relativity-lorentz-boosts"]),
    (lambda x: sqrt(25 - x * x), ["minkowski-metric-and-proper-time"]),
    (lambda x: 4 - x * x, ["light-cones-and-causal-order"]),
    (lambda x: 3 - 3 * x, ["einstein-equations-trace-and-sources"]),
    (lambda x: sin(pi * x / 2) ** 2, ["lattice-vibrations-and-phonon-dispersion"]),
    (lambda x: 2 * abs(1 - x), ["electronic-bands-in-a-dimerized-chain"]),
    (lambda x: 1 / (1 + x * x), [
        "photodiode-circuits-and-sensor-bandwidth",
        "function-space-gradient-metrics",
    ]),
    (lambda x: min(8, 2 * x), ["memory-traffic-and-the-roofline"]),
    (lambda x: 12 / x, ["energy-per-task-and-thermal-cost"]),
    (lambda x: (x - 2) ** 2, ["physical-computing-validation-by-ablation"]),
    (lambda x: log2(8 / x), ["forward-and-inverse-maps-for-cooling"]),
    (lambda x: 1 / (1 + x), ["tikhonov-regularization-and-noise-gain"]),
    (lambda x: x / (x + 1), ["scalar-kalman-data-assimilation"]),
    (lambda x: 4 / x, ["optimal-sensor-allocation"]),
    (lambda x: max(0, x - 3), ["hypotheses-and-testable-research-questions"]),
    (lambda x: (x - 2) / 4, ["related-work-and-contribution-evidence"]),
    (lambda x: (x - 1) / (x + 1), ["assumptions-and-aggregation-counterexamples"]),
    (lambda x: floor(12 / x), ["baselines-and-matched-compute-budgets"]),
    (lambda x: int(x <= 5), ["availability-leakage-and-reproducible-evaluation"]),
    (lambda x: (3 - x) / 3, ["theorems-evidence-and-working-hypotheses"]),
    (lambda x: sum([1, 2, 3, 6][:int(x)]) / x, ["negative-results-and-research-records"]),
    (lambda x: hypot(3, x), ["vectors-and-forces"]),
    (lambda x: 1 / x + x / 16, ["finite-infinite-approximations"]),
    (lambda x: int(1 <= x < 2), ["persistence-stability-conditions"]),
    (lambda x: x * x + (2 - x) ** 2, ["minimum-norm-interpolation-risk"]),
    (lambda x: 1 / (1 + 2 ** x), ["entropy-softmin-discrete-choice"]),
    (lambda x: 1 / x + 1 / (8 - x), ["measurement-calibration-identifiability"]),
    (lambda x: Fraction(1, 2) ** x, ["physical-states-observation-information"]),
    (lambda x: x / 50, ["pendulum-small-angle-validity"]),
    (lambda x: 2 / x, ["force-mass-calibration-identifiability"]),
    (lambda x: -2 * x, ["accelerating-observer-inertial-force"]),
    (lambda x: 2 * x - 2, ["coupled-chain-continuum-wave-limit"]),
    (lambda x: 1 - x / 400, ["carnot-cycle-engine-refrigerator"]),
]


def main():
    root = Path(__file__).resolve().parents[2]
    cases = json.loads((root / "src/data/learning-worked-cases.json").read_text())
    checked = set()
    points = 0
    for calculate, units in BENCHMARKS:
        for unit in units:
            assert unit not in checked, unit
            checked.add(unit)
            for input_value, output_value in cases[unit]["points"]:
                expected = calculate(Fraction(input_value))
                actual = Fraction(output_value)
                # Trigonometric and square-root benchmarks use floating-point arithmetic.
                matches = (isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
                           if isinstance(expected, float) else actual == expected)
                assert matches, f"{unit}, x={input_value}: expected {expected}, found {actual}"
                points += 1
    assert checked == cases.keys(), "Missing unit benchmark"
    print(f"{len(checked)} worked examples, {points} independently verified outputs")


if __name__ == "__main__":
    main()
