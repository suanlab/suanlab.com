<!-- unit: special-relativity-lorentz-boosts -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Speed fraction** and the target is **Coordinate time**. At $0$ the recorded value is $1$. At $\frac{4}{5}$ it is $\frac{5}{3}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{3}{5}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{2}.
> $$
>
> Uncover the recorded value, $\frac{5}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5}{4}-\left(\frac{3}{2}\right)=-\frac{1}{4}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Speed fraction | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $3/5$ | $3/2$ | $5/4$ |
> | $4/5$ | $5/3$ | $5/3$ |

[Original equation and plot](#worked-example)

<!-- unit: minkowski-metric-and-proper-time -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Displacement** and the target is **Proper time**. At $0$ the recorded value is $5$. At $4$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{2}.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(\frac{7}{2}\right)=\frac{1}{2}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Displacement | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $5$ | $5$ |
> | $3$ | $7/2$ | $4$ |
> | $4$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: light-cones-and-causal-order -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Spatial distance** and the target is **Interval squared**. At $0$ the recorded value is $4$. At $3$ it is $-5$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $3$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=3-\left(1\right)=2.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Spatial distance | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $4$ | $4$ |
> | $1$ | $1$ | $3$ |
> | $3$ | $-5$ | $-5$ |

[Original equation and plot](#worked-example)

<!-- unit: relativistic-kinematics-four-momentum -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Momentum** and the target is **Energy squared**. At $0$ the recorded value is $1$. At $3$ it is $10$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=4.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(4\right)=-2.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Momentum | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $4$ | $2$ |
> | $3$ | $10$ | $10$ |

[Original equation and plot](#worked-example)

<!-- unit: curvature-covariant-derivatives-and-holonomy -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Enclosed area** and the target is **Rotation (rad)**. At $\frac{1}{4}$ the recorded value is $\frac{1}{4}$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{2}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{1}{2}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Enclosed area | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $1/4$ | $1/4$ |
> | $1/2$ | $1/2$ | $1/2$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: geodesics-straight-lines-and-great-circles -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Central angle (rad)** and the target is **Arc length**. At $0$ the recorded value is $0$. At $2$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(1\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Central angle (rad) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/2$ | $1$ | $1$ |
> | $2$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: einstein-equations-trace-and-sources -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Isotropic pressure** and the target is **Trace**. At $0$ the recorded value is $3$. At $2$ it is $-3$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{2}.
> $$
>
> Uncover the recorded value, $\frac{3}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{2}-\left(\frac{3}{2}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Isotropic pressure | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $3$ | $3$ |
> | $1/2$ | $3/2$ | $3/2$ |
> | $2$ | $-3$ | $-3$ |

[Original equation and plot](#worked-example)

<!-- unit: spacetime-observation-and-redshift -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Emitter lapse** and the target is **Received-to-emitted frequency**. At $\frac{1}{4}$ the recorded value is $\frac{1}{4}$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{2}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{1}{2}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Emitter lapse | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $1/4$ | $1/4$ |
> | $1/2$ | $1/2$ | $1/2$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: accelerated-coordinates-and-invariant-readings -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Dimensionless height** and the target is **Relative clock rate**. At $-\frac{1}{2}$ the recorded value is $\frac{1}{2}$. At $\frac{1}{2}$ it is $\frac{3}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(1\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Dimensionless height | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1/2$ | $1/2$ | $1/2$ |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $3/2$ | $3/2$ |

[Original equation and plot](#worked-example)

<!-- unit: weak-field-orbital-clock-approximation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Height difference (m)** and the target is **First-order shift in units of $g\,\mathrm{m}/c^2$**. At $-1$ the recorded value is $-1$. At $2$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(0\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Height difference (m) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-1$ | $-1$ |
> | $0$ | $0$ | $0$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: complex-state-rays-basis-amplitudes -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Probability +x** for two cases of **State representative**. The row “(1,1)/√2” records $1$, and “(1,i)/√2” records $\frac{1}{2}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(1\right)=1,\qquad \operatorname{sgn}\!\left(\frac{1}{2}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | State representative | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (1,1)/√2 | $1$ | $1$ |
> | (1,i)/√2 | $1/2$ | $1$ |

[Original table and conditions](#8-use-the-bloch-sphere-only-for-this-dimension)

<!-- unit: wavefunction-l2-projection-completeness -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **TV bound**. At $2$ the recorded value is $\frac{1}{2}$. At $16$ it is $\frac{1}{16}$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{16}.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(\frac{7}{16}\right)=-\frac{3}{16}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1/2$ | $1/2$ |
> | $4$ | $7/16$ | $1/4$ |
> | $16$ | $1/16$ | $1/16$ |

[Original table and conditions](#research-extension-a-probability-certificate-is-not-an-energy-certificate)

<!-- unit: hermitian-spectrum-born-expectation -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **epsilon** and the target is **purity**. At $0$ the recorded value is $1$. At $1$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{16}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{16},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{31}{32}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{31}{32}\right)=-\frac{15}{32}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | epsilon | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/16$ | $31/32$ | $1/2$ |
> | $1$ | $1/2$ | $1/2$ |

[Original table and conditions](#research-extension-stable-values-and-a-discontinuous-ideal-measurement)

<!-- unit: degenerate-projectors-sequential-observation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t** and the target is **p\_B**. At $0$ the recorded value is $1$. At $2$ it is $\frac{1}{5}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{4}{5}.
> $$
>
> Uncover the recorded value, $\frac{4}{5}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{4}{5}-\left(\frac{4}{5}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $4/5$ | $4/5$ |
> | $2$ | $1/5$ | $1/5$ |

[Original table and conditions](#research-extension-nondisturbance-needs-all-preparations-and-a-specified-update)

<!-- unit: two-level-spectral-schrodinger-evolution -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **step**. At $1$ the recorded value is $1$. At $16$ it is $\frac{1}{16}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{15},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{15}{16}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{15}{16}\right)=-\frac{7}{16}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $15/16$ | $1/2$ |
> | $16$ | $1/16$ | $1/16$ |

[Original table and conditions](#research-extension-ray-speed-orthogonality-and-actual-repeated-measurements)

<!-- unit: piecewise-hamiltonian-pulse-time-ordering -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **Lie error**. At $1$ the recorded value is $0.799214$. At $8$ it is $0.087513$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{4882797}{7000000}.
> $$
>
> Uncover the recorded value, $0.36241$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{36241}{100000}-\left(\frac{4882797}{7000000}\right)=-\frac{2345927}{7000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $0.799214$ | $0.799214$ |
> | $2$ | $4882797/7000000$ | $0.36241$ |
> | $8$ | $0.087513$ | $0.087513$ |

[Original table and conditions](#research-extension-repeated-splitting-at-fixed-total-exposure)

<!-- unit: spin-half-measurement-su2-rotation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t** and the target is **FI loss**. At $0$ the recorded value is $\frac{16}{25}$. At $2$ it is $\frac{400}{481}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{8272}{12025}.
> $$
>
> Uncover the recorded value, $\frac{400}{481}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{400}{481}-\left(\frac{8272}{12025}\right)=\frac{1728}{12025}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $16/25$ | $16/25$ |
> | $1/2$ | $8272/12025$ | $400/481$ |
> | $2$ | $400/481$ | $400/481$ |

[Original table and conditions](#research-extension-a-rotating-state-and-an-informative-readout-are-different)

<!-- unit: finite-ensemble-density-gram-tomography -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N\_x/N\_y** and the target is **likelihood gain**. At $1$ the recorded value is $0$. At $10$ it is $0.71155$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{14231}{180000}.
> $$
>
> Uncover the recorded value, $0.032957$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{32957}{1000000}-\left(\frac{14231}{180000}\right)=-\frac{414937}{9000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | N\_x/N\_y | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $0$ | $0$ |
> | $2$ | $14231/180000$ | $0.032957$ |
> | $10$ | $0.71155$ | $0.71155$ |

[Original table and conditions](#research-extension-finite-counts-physical-estimates-and-the-loss-being-minimized)

<!-- unit: finite-spin-ladders-casimir-metric -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Mean** for two cases of **Component**. The row “Jx” records $\frac{4}{5}$, and “Jy” records $0$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{4}{5}\right)=1,\qquad \operatorname{sgn}\!\left(0\right)=0.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Component | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Jx | $4/5$ | $1$ |
> | Jy | $0$ | $0$ |

[Original table and conditions](#7-work-through-unequal-weights-in-spin-one)

<!-- unit: qubit-density-spectrum-entropy-dephasing -->
<!-- holdout 4,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **η** and the target is **Purity**. At $-1$ the recorded value is $1$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(1\right)=-\frac{1}{2}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | η | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $1$ | $1$ |
> | $0$ | $1$ | $1/2$ |
> | $1$ | $1$ | $1$ |

[Original table and conditions](#10-a-signed-parameter-path-is-not-a-physical-clock)

<!-- unit: finite-state-covariance-uncertainty -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **s** and the target is **purity**. At $0$ the recorded value is $\frac{1}{2}$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{8}.
> $$
>
> Uncover the recorded value, $\frac{17}{32}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{17}{32}-\left(\frac{5}{8}\right)=-\frac{3}{32}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | s | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/2$ | $1/2$ |
> | $1/4$ | $5/8$ | $17/32$ |
> | $1$ | $1$ | $1$ |

[Original table and conditions](#research-extension-several-fluctuations-and-a-calibrated-qubit-purity-identity)

<!-- unit: bipartite-pure-schmidt-partial-trace -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **u** and the target is **success probability**. At $0$ the recorded value is $0$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{3}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{3}.
> $$
>
> Uncover the recorded value, $\frac{1}{5}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{5}-\left(\frac{1}{3}\right)=-\frac{2}{15}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | u | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/3$ | $1/3$ | $1/5$ |
> | $1$ | $1$ | $1$ |

[Original table and conditions](#research-extension-closest-products-witness-margins-and-heralded-filtering)

<!-- unit: finite-qubit-circuit-order-interference -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t** and the target is **variance, M=200**. At $0$ the recorded value is $0.005$. At $1$ it is $0.0032$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{3}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{11}{2500}.
> $$
>
> Uncover the recorded value, $0.004352$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{68}{15625}-\left(\frac{11}{2500}\right)=-\frac{3}{62500}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0.005$ | $0.005$ |
> | $1/3$ | $0.0044$ | $0.004352$ |
> | $1$ | $0.0032$ | $0.0032$ |

[Original table and conditions](#research-extension-differentiate-a-circuit-without-confusing-gates-and-parameters)

<!-- unit: qubit-povm-instrument-backaction -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Readout variance** for two cases of **κ=3/5, input +Z, A=Z**. The row “Ideal sharp measurement” records $0$, and “Raw unsharp meter” records $\frac{16}{25}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(0\right)=0,\qquad \operatorname{sgn}\!\left(\frac{16}{25}\right)=1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | κ=3/5, input +Z, A=Z | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Ideal sharp measurement | $0$ | $0$ |
> | Raw unsharp meter | $16/25$ | $1$ |

[Original table and conditions](#7-distinguish-readout-spread-intrinsic-noise-and-rms-error)

<!-- unit: quantum-entropy-compression-conditional-information -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **String** and the target is **Probability**. At $0$ the recorded value is $\frac{16}{25}$. At $11$ it is $\frac{1}{25}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{161}{275}.
> $$
>
> Uncover the recorded value, $\frac{4}{25}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{4}{25}-\left(\frac{161}{275}\right)=-\frac{117}{275}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | String | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $16/25$ | $16/25$ |
> | $1$ | $161/275$ | $4/25$ |
> | $11$ | $1/25$ | $1/25$ |

[Original table and conditions](#7-a-small-block-is-not-the-asymptotic-limit)

<!-- unit: two-qubit-ppt-correlations-chsh -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Joint purity** for two cases of **Source**. The row “Bell pair” records $1$, and “Classical correlated mixture” records $\frac{1}{2}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(1\right)=1,\qquad \operatorname{sgn}\!\left(\frac{1}{2}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Source | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Bell pair | $1$ | $1$ |
> | Classical correlated mixture | $1/2$ | $1$ |

[Original table and conditions](#1-local-randomness-does-not-identify-its-origin)

<!-- unit: qubit-channel-kraus-choi-verification -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Decay probability** and the target is **Excited probability**. At $0$ the recorded value is $1$. At $1$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{4}.
> $$
>
> Uncover the recorded value, $\frac{3}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{4}-\left(\frac{3}{4}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Decay probability | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/4$ | $3/4$ | $3/4$ |
> | $1$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: binary-qubit-state-discrimination -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Outcome one** for two cases of **Prepared state**. The row “$\rho_0$” records $\frac{1}{10}$, and “$\rho_1$” records $\frac{9}{10}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{10}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{9}{10}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Prepared state | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | $\rho_0$ | $1/10$ | $1$ |
> | $\rho_1$ | $9/10$ | $1$ |

[Original table and conditions](#4-work-through-a-nonorthogonal-pair)

<!-- unit: pure-state-entanglement-majorization-resources -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$k$** and the target is **Prefix of $\mu$**. At $1$ the recorded value is $\frac{2}{5}$. At $3$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{10}.
> $$
>
> Uncover the recorded value, $\frac{4}{5}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{4}{5}-\left(\frac{7}{10}\right)=\frac{1}{10}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | $k$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2/5$ | $2/5$ |
> | $2$ | $7/10$ | $4/5$ |
> | $3$ | $1$ | $1$ |

[Original table and conditions](#4-inspect-every-prefix-not-just-the-largest-weight)

<!-- unit: system-environment-stinespring-reference -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Transfer probability** and the target is **Retained probability**. At $0$ the recorded value is $1$. At $1$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{4}.
> $$
>
> Uncover the recorded value, $\frac{3}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{4}-\left(\frac{3}{4}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Transfer probability | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/4$ | $3/4$ | $3/4$ |
> | $1$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: classical-quantum-ensembles-holevo-information -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Orthogonal states** and the target is **Holevo information (bits)**. At $2$ the recorded value is $1$. At $8$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{3}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{5}{3}\right)=\frac{1}{3}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Orthogonal states | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1$ | $1$ |
> | $4$ | $5/3$ | $2$ |
> | $8$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: quantum-relative-entropy-data-processing -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **After $Z$ dephasing** for two cases of **Pair**. The row “Noncommuting pair in Section 5” records $0.2780719051$, and “$\lvert0\rangle$ versus $\lvert+\rangle$” records $1$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{2780719051}{10000000000}\right)=1,\qquad \operatorname{sgn}\!\left(1\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Pair | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Noncommuting pair in Section 5 | $0.2780719051$ | $1$ |
> | $\lvert0\rangle$ versus $\lvert+\rangle$ | $1$ | $1$ |

[Original table and conditions](#7-compute-the-loss-instead-of-just-drawing-a-descending-bar)

<!-- unit: no-cloning-bb84-information-disturbance -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Original overlap** and the target is **Two-copy overlap**. At $0$ the recorded value is $0$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{2}.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(\frac{1}{2}\right)=-\frac{1}{4}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Original overlap | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/2$ | $1/2$ | $1/4$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: quantum-instruments-records-feedforward -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Probability of record one** and the target is **Final zero probability**. At $0$ the recorded value is $1$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(1\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Probability of record one | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $1$ | $1$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: regular-perturbation-residual-certificates -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Nonlinear coefficient** and the target is **Residual**. At $0$ the recorded value is $0$. At $\frac{1}{2}$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{8}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{8}.
> $$
>
> Uncover the recorded value, $\frac{1}{8}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{8}-\left(\frac{1}{8}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Nonlinear coefficient | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/8$ | $1/8$ | $1/8$ |
> | $1/2$ | $1/2$ | $1/2$ |

[Original equation and plot](#worked-example)

<!-- unit: finite-state-rayleigh-energy-variance -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Mean energy** for two cases of **Normalized state**. The row “(1,0)” records $0$, and “(0,1)” records $2$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(0\right)=0,\qquad \operatorname{sgn}\!\left(2\right)=1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Normalized state | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (1,0) | $0$ | $0$ |
> | (0,1) | $2$ | $1$ |

[Original table and conditions](#7-a-two-level-example-separates-three-questions)

<!-- unit: teleportation-superdense-coding-resources -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Teleports** and the target is **Classical bits**. At $1$ the recorded value is $2$. At $3$ it is $6$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=4.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(4\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Teleports | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2$ | $2$ |
> | $2$ | $4$ | $4$ |
> | $3$ | $6$ | $6$ |

[Original equation and plot](#worked-example)

<!-- unit: quantum-error-correction-syndrome-knill-laflamme -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Individual flip probability** and the target is **Logical error probability**. At $0$ the recorded value is $0$. At $\frac{1}{2}$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{4}.
> $$
>
> Uncover the recorded value, $\frac{5}{32}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5}{32}-\left(\frac{1}{4}\right)=-\frac{3}{32}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Individual flip probability | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/4$ | $1/4$ | $5/32$ |
> | $1/2$ | $1/2$ | $1/2$ |

[Original equation and plot](#worked-example)

<!-- unit: quartic-integral-asymptotic-truncation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Retained order** and the target is **Partial sum**. At $0$ the recorded value is $1$. At $3$ it is $0.9307421875$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{25009}{25600}.
> $$
>
> Uncover the recorded value, $\frac{37}{40}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{37}{40}-\left(\frac{25009}{25600}\right)=-\frac{1329}{25600}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Retained order | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $0.9769140625$ | $37/40$ |
> | $3$ | $0.9307421875$ | $0.9307421875$ |

[Original table and conditions](#12-work-through-g110-by-hand)

<!-- unit: singular-perturbation-boundary-layer-matching -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **x** and the target is **Composite**. At $\frac{1}{20}$ the recorded value is $0.3934693403$. At $\frac{1}{2}$ it is $0.993262053$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{20705083877}{45000000000}.
> $$
>
> Uncover the recorded value, $0.6321205588$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1580301397}{2500000000}-\left(\frac{20705083877}{45000000000}\right)=\frac{7740341269}{45000000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | x | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/20$ | $0.3934693403$ | $0.3934693403$ |
> | $1/10$ | $20705083877/45000000000$ | $0.6321205588$ |
> | $1/2$ | $0.993262053$ | $0.993262053$ |

[Original table and conditions](#5-derive-the-exact-solution-first)

<!-- unit: nonorthogonal-ritz-subspace-certificates -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **u** and the target is **exact energy error**. At $0$ the recorded value is $0$. At $\frac{3}{4}$ it is $\frac{9}{7}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{3}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{4}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{4}{7}.
> $$
>
> Uncover the recorded value, $\frac{1}{8}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{8}-\left(\frac{4}{7}\right)=-\frac{25}{56}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | u | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/3$ | $4/7$ | $1/8$ |
> | $3/4$ | $9/7$ | $9/7$ |

[Original table and conditions](#research-extension-the-missing-space-block-schur-correction-and-residual-enrichment)

<!-- unit: finite-spin-chain-local-hamiltonians -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **u** and the target is **local X mean**. At $\frac{1}{10}$ the recorded value is $\frac{20}{101}$. At $\frac{3}{4}$ it is $\frac{24}{25}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{3}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{14}{39},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3572}{7575}.
> $$
>
> Uncover the recorded value, $\frac{3}{5}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{5}-\left(\frac{3572}{7575}\right)=\frac{973}{7575}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | u | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $20/101$ | $20/101$ |
> | $1/3$ | $3572/7575$ | $3/5$ |
> | $3/4$ | $24/25$ | $24/25$ |

[Original table and conditions](#research-extension-a-finite-avoided-crossing-and-a-large-static-response)

<!-- unit: quantum-channel-capacities-coding-limits -->
<!-- holdout 0,2,4 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$p$** and the target is **$C$**. At $0$ the recorded value is $1$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(1\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | $p$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $1$ | $1$ |
> | $1$ | $1$ | $1$ |

[Original table and conditions](#7-inspect-the-endpoints-before-trusting-a-plot)

<!-- unit: fermion-fock-parity-operator-algebra -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Minimum energy** for two cases of **Comparison space**. The row “Full Fock space” records $-1$, and “Even sector” records $0$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(-1\right)=-1,\qquad \operatorname{sgn}\!\left(0\right)=0.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Comparison space | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Full Fock space | $-1$ | $-1$ |
> | Even sector | $0$ | $0$ |

[Original table and conditions](#13-distinguish-a-full-fock-minimum-from-a-sector-minimum)

<!-- unit: boson-fock-cutoff-boundary-algebra -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **v** and the target is **finite top probability**. At $0$ the recorded value is $0$. At $1$ it is $\frac{4}{5}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{5}.
> $$
>
> Uncover the recorded value, $\frac{256}{1445}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{256}{1445}-\left(\frac{1}{5}\right)=-\frac{33}{1445}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | v | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/4$ | $1/5$ | $256/1445$ |
> | $1$ | $4/5$ | $4/5$ |

[Original table and conditions](#research-extension-boundary-history-controls-a-dynamical-cutoff-error)

<!-- unit: matrix-product-state-contraction-gauge -->
<!-- holdout 0,2,1 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Bit string** and the target is **Raw amplitude**. At $0$ the recorded value is $1$. At $111$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{111},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(1\right)=-1.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Bit string | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $1$ | $0$ |
> | $111$ | $1$ | $1$ |

[Original table and conditions](#3-product-states-and-a-ghz-path-diagram)

<!-- unit: schmidt-cuts-bond-rank-truncation -->
<!-- holdout 0,2,4 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Rank budget** and the target is **Discarded error**. At $0$ the recorded value is $1$. At $4$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{2}.
> $$
>
> Uncover the recorded value, $\frac{5}{18}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5}{18}-\left(\frac{1}{2}\right)=-\frac{2}{9}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Rank budget | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $2$ | $1/2$ | $5/18$ |
> | $4$ | $0$ | $0$ |

[Original table and conditions](#11-degeneracy-inside-a-retained-block-is-harmless)

<!-- unit: duffing-secular-frequency-long-time -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Naive clock** for two cases of **H**. The row “$100$” records $-0.374184$, and “10,000” records $-37.4184$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(-\frac{46773}{125000}\right)=-1,\qquad \operatorname{sgn}\!\left(-\frac{46773}{1250}\right)=-1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | H | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | $100$ | $-0.374184$ | $-1$ |
> | 10,000 | $-37.4184$ | $-1$ |

[Original table and conditions](#11-define-the-phase-diagnostic-before-comparing-it)

<!-- unit: scalar-field-action-boundary-variation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Endpoint difference** and the target is **Gradient energy**. At $-1$ the recorded value is $\frac{1}{2}$. At $2$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(1\right)=-1.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Endpoint difference | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $1/2$ | $1/2$ |
> | $0$ | $1$ | $0$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: field-noether-current-boundary-balance -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Site or edge 0** for two cases of **Quantity**. The row “Site energy $\mathcal E_i$” records $\frac{7}{4}$, and “Oriented energy current $J_{01},J_{12},J_{20}$” records $\frac{1}{2}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{7}{4}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{1}{2}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Quantity | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Site energy $\mathcal E_i$ | $7/4$ | $1$ |
> | Oriented energy current $J_{01},J_{12},J_{20}$ | $1/2$ | $1$ |

[Original table and conditions](#8-work-through-three-sites)

<!-- unit: field-fourier-modes-lattice-continuum -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Kinetic contribution** for two cases of **Component**. The row “Constant” records $\frac{1}{8}$, and “Cosine, $m=1$” records $\frac{1}{4}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{8}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{1}{4}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Component | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Constant | $1/8$ | $1$ |
> | Cosine, $m=1$ | $1/4$ | $1$ |

[Original table and conditions](#9-work-through-a-four-site-state-by-hand)

<!-- unit: graph-u1-local-frames-wilson-loops -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Net half turns** and the target is **Real loop value**. At $0$ the recorded value is $1$. At $2$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(1\right)=-1.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Net half turns | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $1$ | $0$ |
> | $2$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: gauge-orbits-tree-fixing-boundary-anchors -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Vertices** and the target is **Tree links to fix**. At $2$ the recorded value is $1$. At $4$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=2.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(2\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Vertices | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1$ | $1$ |
> | $3$ | $2$ | $2$ |
> | $4$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: finite-gaussian-field-sources-connected-correlations -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Source** and the target is **Tilted mean**. At $-1$ the recorded value is $-2$. At $1$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(0\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Source | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-2$ | $-2$ |
> | $0$ | $0$ | $0$ |
> | $1$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: lattice-vibrations-and-phonon-dispersion -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Wave number (units of $\pi/a$)** and the target is **Normalized squared frequency**. At $0$ the recorded value is $0$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{2}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{1}{2}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Wave number (units of $\pi/a$) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/2$ | $1/2$ | $1/2$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: interacting-nongaussian-connected-correlations -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Exact value** for two cases of **Quantity**. The row “Variance” records $\frac{16}{25}$, and “Raw fourth moment” records $1$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{16}{25}\right)=1,\qquad \operatorname{sgn}\!\left(1\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Quantity | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Variance | $16/25$ | $1$ |
> | Raw fourth moment | $1$ | $1$ |

[Original table and conditions](#12-a-biased-spin-exposes-raw-subtraction-errors)

<!-- unit: electronic-bands-in-a-dimerized-chain -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Second hopping** and the target is **Band gap**. At $\frac{1}{2}$ the recorded value is $1$. At $2$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{4}{3}.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(\frac{4}{3}\right)=-\frac{4}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Second hopping | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $1$ | $1$ |
> | $1$ | $4/3$ | $0$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: spatial-spectra-decay-and-correlation-length -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Site separation** and the target is **Normalized correlation**. At $0$ the recorded value is $1$. At $3$ it is $\frac{1}{8}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{17}{24}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{17}{24}\right)=-\frac{5}{24}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Site separation | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $17/24$ | $1/2$ |
> | $3$ | $1/8$ | $1/8$ |

[Original equation and plot](#worked-example)

<!-- unit: photodiode-circuits-and-sensor-bandwidth -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Frequency ratio** and the target is **Squared gain**. At $0$ the recorded value is $1$. At $3$ it is $\frac{1}{10}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{10}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{7}{10}\right)=-\frac{1}{5}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Frequency ratio | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $7/10$ | $1/2$ |
> | $3$ | $1/10$ | $1/10$ |

[Original equation and plot](#worked-example)

<!-- unit: brownian-bridge-time-slicing-measure -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Time** and the target is **Position variance**. At $0$ the recorded value is $0$. At $1$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
> $$
>
> Uncover the recorded value, $\frac{3}{16}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{16}-\left(0\right)=\frac{3}{16}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Time | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/4$ | $0$ | $3/16$ |
> | $1$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: finite-field-measure-and-thermal-free-energy -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **States** and the target is **Free-energy drop (units of $\ln 2$)**. At $1$ the recorded value is $0$. At $8$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{7}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{3}{7}\right)=\frac{4}{7}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | States | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $0$ | $0$ |
> | $2$ | $3/7$ | $1$ |
> | $8$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: photonic-interferometers-and-matrix-products -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Phase difference (half turns)** and the target is **Port power fraction**. At $0$ the recorded value is $1$. At $1$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{2}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{1}{2}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Phase difference (half turns) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $1/2$ | $1/2$ |
> | $1$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: photodiode-noise-and-equivalent-bandwidth -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Equivalent bandwidth** and the target is **Variance at density two**. At $1$ the recorded value is $2$. At $4$ it is $8$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=4.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(4\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Equivalent bandwidth | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2$ | $2$ |
> | $2$ | $4$ | $4$ |
> | $4$ | $8$ | $8$ |

[Original equation and plot](#worked-example)

<!-- unit: euclidean-quantum-kernels-and-time-slicing -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Euclidean time** and the target is **Kernel variance**. At $\frac{1}{2}$ the recorded value is $\frac{1}{2}$. At $2$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(1\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Euclidean time | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $1/2$ | $1/2$ |
> | $1$ | $1$ | $1$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: microscopic-blocks-and-local-order-parameters -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Probability given k** for two cases of **Spins from left to right**. The row “+ − + −” records $\frac{1}{6}$, and “+ − − +” records $\frac{1}{3}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{6}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{1}{3}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Spins from left to right | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | + − + − | $1/6$ | $1$ |
> | + − − + | $1/3$ | $1$ |

[Original table and conditions](#6-worked-example-two-blocks-four-spins)

<!-- unit: memory-traffic-and-the-roofline -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Operational intensity** and the target is **Throughput ceiling**. At $1$ the recorded value is $2$. At $8$ it is $8$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{20}{7}.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(\frac{20}{7}\right)=\frac{8}{7}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Operational intensity | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2$ | $2$ |
> | $2$ | $20/7$ | $4$ |
> | $8$ | $8$ | $8$ |

[Original equation and plot](#worked-example)

<!-- unit: graph-gauss-constraints-physical-phase-space -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Outgoing flux** and the target is **Required charge**. At $1$ the recorded value is $-1$. At $3$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(0\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Outgoing flux | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $-1$ | $-1$ |
> | $2$ | $0$ | $0$ |
> | $3$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: saddle-fluctuation-and-nongaussian-approximation -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **b** and the target is **H**. At $0$ the recorded value is $\frac{9}{2}$. At $\frac{13}{2}$ it is $\frac{21}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{37}{32}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{37}{208},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{579}{104}.
> $$
>
> Uncover the recorded value, $\frac{39}{8}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{39}{8}-\left(\frac{579}{104}\right)=-\frac{9}{13}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | b | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $9/2$ | $9/2$ |
> | $37/32$ | $579/104$ | $39/8$ |
> | $13/2$ | $21/2$ | $21/2$ |

[Original table and conditions](#14-work-through-three-one-coordinate-stationary-points)

<!-- unit: finite-quartic-scalar-gibbs-fields -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Field amplitude** and the target is **Quartic energy**. At $-1$ the recorded value is $\frac{1}{4}$. At $2$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{2}.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(\frac{3}{2}\right)=-\frac{3}{2}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Field amplitude | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $1/4$ | $1/4$ |
> | $0$ | $3/2$ | $0$ |
> | $2$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: energy-per-task-and-thermal-cost -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Tasks completed** and the target is **Joules per task**. At $1$ the recorded value is $12$. At $4$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=9.
> $$
>
> Uncover the recorded value, $6$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=6-\left(9\right)=-3.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Tasks completed | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $12$ | $12$ |
> | $2$ | $9$ | $6$ |
> | $4$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: real-time-phase-and-classical-limit -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Phase difference (half turns)** and the target is **Squared resultant**. At $0$ the recorded value is $4$. At $1$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=2.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(2\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Phase difference (half turns) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $4$ | $4$ |
> | $1/2$ | $2$ | $2$ |
> | $1$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: connected-generators-and-legendre-effective-actions -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Mean field** and the target is **Effective action**. At $-1$ the recorded value is $\frac{1}{2}$. At $2$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(1\right)=-1.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Mean field | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $1/2$ | $1/2$ |
> | $0$ | $1$ | $0$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: landauer-erasure-and-its-assumptions -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Erased bits** and the target is **Heat bound (units of $k_B T\ln 2$)**. At $1$ the recorded value is $1$. At $3$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=2.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(2\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Erased bits | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $2$ | $2$ |
> | $3$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: criticality-universality-and-finite-size-scaling -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **System size** and the target is **Correlation-length ratio**. At $4$ the recorded value is $\frac{1}{2}$. At $16$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $8$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{2}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{1}{2}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | System size | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $4$ | $1/2$ | $1/2$ |
> | $8$ | $1/2$ | $1/2$ |
> | $16$ | $1/2$ | $1/2$ |

[Original equation and plot](#worked-example)

<!-- unit: energy-bounds-and-system-measurements -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Measured energy** and the target is **Multiple of bound**. At $2$ the recorded value is $1$. At $8$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=2.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(2\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Measured energy | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1$ | $1$ |
> | $4$ | $2$ | $2$ |
> | $8$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: renormalization-and-real-space-coarse-graining -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Block magnetization** and the target is **Multiplicity**. At $-2$ the recorded value is $1$. At $2$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(1\right)=1.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Block magnetization | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $1$ | $1$ |
> | $0$ | $1$ | $2$ |
> | $2$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: physical-computing-validation-by-ablation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Measured output** and the target is **Squared error**. At $1$ the recorded value is $1$. At $4$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=2.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(2\right)=-2.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Measured output | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $2$ | $0$ |
> | $4$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: effective-theory-heavy-mode-matching -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Light coordinate** and the target is **Minimizing heavy coordinate**. At $-2$ the recorded value is $-\frac{1}{2}$. At $4$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(0\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Light coordinate | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $-1/2$ | $-1/2$ |
> | $0$ | $0$ | $0$ |
> | $4$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: scale-separation-memory-and-adiabatic-elimination -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Fast half-lives** and the target is **Memory fraction**. At $0$ the recorded value is $1$. At $4$ it is $\frac{1}{16}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{49}{64}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{49}{64}\right)=-\frac{17}{64}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Fast half-lives | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $49/64$ | $1/2$ |
> | $4$ | $1/16$ | $1/16$ |

[Original equation and plot](#worked-example)
