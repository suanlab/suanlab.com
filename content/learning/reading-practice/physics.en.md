<!-- unit: si-dimension-algebra -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Length conversion factor** and the target is **Area conversion factor**. At $1$ the recorded value is $1$. At $100$ it is $10000$.

Draw a straight line between the two observations. What would it predict at the held-out input $10$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=910.
> $$
>
> Uncover the recorded value, $100$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=100-\left(910\right)=-810.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Length conversion factor | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $10$ | $910$ | $100$ |
> | $100$ | $10000$ | $10000$ |

[Original equation and plot](#worked-example)

<!-- unit: mechanics-energy -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **h (s)** and the target is **z**. At $\frac{1}{10}$ the recorded value is $\frac{1}{5}$. At $1$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{4}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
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
> | h (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $1/5$ | $1/5$ |
> | $1/2$ | $1$ | $1$ |
> | $1$ | $2$ | $2$ |

[Original table and conditions](#research-extension-a-conserved-quadratic-form-can-fail-to-control-motion)

<!-- unit: hopf-amplitude-critical-relaxation -->
<!-- holdout 3,0,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **κ** and the target is **Bound**. At $-\frac{1}{2}$ the recorded value is $0.353553$. At $\frac{1}{2}$ it is $0.353553$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{100}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{51}{100},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{353553}{1000000}.
> $$
>
> Uncover the recorded value, $0.000071$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{71}{1000000}-\left(\frac{353553}{1000000}\right)=-\frac{176741}{500000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | κ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1/2$ | $0.353553$ | $0.353553$ |
> | $1/100$ | $0.353553$ | $0.000071$ |
> | $1/2$ | $0.353553$ | $0.353553$ |

[Original table and conditions](#research-extension-the-phase-that-survives-amplitude-recovery)

<!-- unit: thermodynamics -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **x = Δ/T** and the target is **Excited probability p**. At $\frac{1}{5}$ the recorded value is $0.450166$. At $8$ it is $0.00033535$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{4}{39},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{26261919}{65000000}.
> $$
>
> Uncover the recorded value, $0.26894142$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{13447071}{50000000}-\left(\frac{26261919}{65000000}\right)=-\frac{87807267}{650000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | x = Δ/T | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/5$ | $0.450166$ | $0.450166$ |
> | $1$ | $26261919/65000000$ | $0.26894142$ |
> | $8$ | $0.00033535$ | $0.00033535$ |

[Original table and conditions](#research-extension-can-occupancy-be-a-thermometer)

<!-- unit: two-oscillator-locking-phase-slips -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **K** and the target is **Mean sine**. At $0$ the recorded value is $0$. At $\frac{24}{25}$ it is $\frac{3}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{3}{5}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{5}{8},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{15}{32}.
> $$
>
> Uncover the recorded value, $0.333333$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{333333}{1000000}-\left(\frac{15}{32}\right)=-\frac{135417}{1000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | K | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $3/5$ | $15/32$ | $0.333333$ |
> | $24/25$ | $3/4$ | $3/4$ |

[Original table and conditions](#research-extension-what-a-long-phase-record-actually-samples)

<!-- unit: finite-kuramoto-collective-order -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **K** and the target is **μ**. At $1$ the recorded value is $-\frac{1}{2}$. At $3$ it is $\frac{1}{2}$.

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
> | K | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $-1/2$ | $-1/2$ |
> | $2$ | $0$ | $0$ |
> | $3$ | $1/2$ | $1/2$ |

[Original table and conditions](#12-deriving-onset-and-relaxation-times)

<!-- unit: unit-covariant-predictions -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Optimum** for two cases of **Residual coordinates**. The row “Original normalized pair” records $2$, and “Length multiplied by 100, unchanged weights” records $\frac{10003}{10001}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(2\right)=1,\qquad \operatorname{sgn}\!\left(\frac{10003}{10001}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Residual coordinates | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Original normalized pair | $2$ | $1$ |
> | Length multiplied by 100, unchanged weights | $10003/10001$ | $1$ |

[Original table and conditions](#research-extension-transform-the-metric-of-a-physics-informed-loss)

<!-- unit: measurement-calibration-identifiability -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Calibration readings** and the target is **Variance of difference**. At $1$ the recorded value is $\frac{8}{7}$. At $6$ it is $\frac{2}{3}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{22}{21}.
> $$
>
> Uncover the recorded value, $\frac{2}{3}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{2}{3}-\left(\frac{22}{21}\right)=-\frac{8}{21}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Calibration readings | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $8/7$ | $8/7$ |
> | $2$ | $22/21$ | $2/3$ |
> | $6$ | $2/3$ | $2/3$ |

[Original equation and plot](#worked-example)

<!-- unit: system-boundary-mass-balances -->
<!-- holdout 0,2,4 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Exchange fraction** and the target is **Contrast eigenvalue**. At $0$ the recorded value is $1$. At $1$ it is $-1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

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
> | Exchange fraction | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $0$ | $0$ |
> | $1$ | $-1$ | $-1$ |

[Original table and conditions](#research-extension-when-a-valid-batch-map-has-no-continuous-exchange-generator)

<!-- unit: correlated-uncertainty-propagation -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Product mean** for two cases of **Centered input model**. The row “Joint Gaussian, unit variances” records $\frac{1}{2}$, and “First-order propagation at zero means” records $0$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{2}\right)=1,\qquad \operatorname{sgn}\!\left(0\right)=0.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Centered input model | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Joint Gaussian, unit variances | $1/2$ | $1$ |
> | First-order propagation at zero means | $0$ | $0$ |

[Original table and conditions](#research-extension-exact-gaussian-quadratic-propagation-and-a-same-covariance-counterexample)

<!-- unit: physical-states-observation-information -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Exchange steps** and the target is **Remaining mass difference**. At $0$ the recorded value is $1$. At $3$ it is $\frac{1}{8}$.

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
> | Exchange steps | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $17/24$ | $1/2$ |
> | $3$ | $1/8$ | $1/8$ |

[Original equation and plot](#worked-example)

<!-- unit: finite-body-thermal-contact-heat-entropy -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **s** and the target is **K (W/K)**. At $\frac{1}{2}$ the recorded value is $\frac{1}{5}$. At $5$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2}{5}.
> $$
>
> Uncover the recorded value, $\frac{2}{5}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{2}{5}-\left(\frac{2}{5}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | s | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $1/5$ | $1/5$ |
> | $1$ | $2/5$ | $2/5$ |
> | $5$ | $2$ | $2$ |

[Original table and conditions](#research-extension-which-thermal-parameters-do-temperatures-identify)

<!-- unit: initial-data-temporal-order -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Initial velocity (m/s)** and the target is **Position after 2 s (m)**. At $-1$ the recorded value is $-2$. At $2$ it is $4$.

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
> | Initial velocity (m/s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-2$ | $-2$ |
> | $0$ | $0$ | $0$ |
> | $2$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: ideal-gas-two-path-heat-work -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Volume change** and the target is **Work by the gas**. At $-1$ the recorded value is $-2$. At $2$ it is $4$.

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
> | Volume change | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-2$ | $-2$ |
> | $0$ | $0$ | $0$ |
> | $2$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: heat-boundary-corner-compatibility -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Constant initial temperature** and the target is **Endpoint mismatch magnitude**. At $-2$ the recorded value is $2$. At $2$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=2.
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
> | Constant initial temperature | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $2$ | $2$ |
> | $0$ | $2$ | $0$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: pendulum-small-angle-validity -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Completed periods** and the target is **Time lead (s)**. At $1$ the recorded value is $\frac{1}{50}$. At $50$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $5$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{4}{49},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{10}.
> $$
>
> Uncover the recorded value, $\frac{1}{10}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{10}-\left(\frac{1}{10}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Completed periods | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/50$ | $1/50$ |
> | $5$ | $1/10$ | $1/10$ |
> | $50$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: carnot-cycle-engine-refrigerator -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Cold reservoir temperature (K)** and the target is **Ideal efficiency**. At $100$ the recorded value is $\frac{3}{4}$. At $400$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $200$? Check whether that input is actually halfway between the endpoints.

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
> | Cold reservoir temperature (K) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $100$ | $3/4$ | $3/4$ |
> | $200$ | $1/2$ | $1/2$ |
> | $400$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: ideal-gas-helmholtz-gibbs-volume-availability -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **τ** and the target is **x**. At $0$ the recorded value is $1$. At $3$ it is $1.42541791$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{6},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{214180597}{200000000}.
> $$
>
> Uncover the recorded value, $1.34988601$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{134988601}{100000000}-\left(\frac{214180597}{200000000}\right)=\frac{11159321}{40000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | τ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $1.070902985$ | $1.34988601$ |
> | $3$ | $1.42541791$ | $1.42541791$ |

[Original table and conditions](#research-extension-an-inertial-piston-can-pass-through-the-potential-minimum)

<!-- unit: poisson-boundary-existence-gauge -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Right boundary** and the target is **Midpoint value**. At $0$ the recorded value is $0$. At $4$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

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
> | Right boundary | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $2$ | $1$ | $1$ |
> | $4$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: linear-drag-time-regimes -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Half-lives** and the target is **Speed**. At $0$ the recorded value is $8$. At $3$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{17}{3}.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(\frac{17}{3}\right)=-\frac{5}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Half-lives | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $8$ | $8$ |
> | $1$ | $17/3$ | $4$ |
> | $3$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: two-reservoir-cycle-entropy-admissibility -->
<!-- holdout 3,0,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **σ** and the target is **W (J)**. At $-\frac{1}{2}$ the recorded value is $750$. At $2$ it is $-500$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=500.
> $$
>
> Uncover the recorded value, $500$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=500-\left(500\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | σ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1/2$ | $750$ | $750$ |
> | $0$ | $500$ | $500$ |
> | $2$ | $-500$ | $-500$ |

[Original table and conditions](#compare-four-budgets)

<!-- unit: oscillator-nondimensional-similarity -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Mass ratio** and the target is **Period ratio**. At $1$ the recorded value is $1$. At $9$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{8},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{4}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{7}{4}\right)=\frac{1}{4}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Mass ratio | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $4$ | $7/4$ | $2$ |
> | $9$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: gapped-spectrum-low-temperature-entropy -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **Mean excited count**. At $10$ the recorded value is $0.90909091$. At $10000$ it is $0.99990001$.

Draw a straight line between the two observations. What would it predict at the held-out input $100$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{111},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{90990901}{100000000}.
> $$
>
> Uncover the recorded value, $0.99009901$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{99009901}{100000000}-\left(\frac{90990901}{100000000}\right)=\frac{8019}{100000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $10$ | $0.90909091$ | $0.90909091$ |
> | $100$ | $0.90990901$ | $0.99009901$ |
> | $10000$ | $0.99990001$ | $0.99990001$ |

[Original table and conditions](#research-extension-cooling-a-growing-number-of-independent-copies)

<!-- unit: buckingham-groups-law-identification -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Length ratio** and the target is **Reynolds ratio**. At $\frac{1}{2}$ the recorded value is $\frac{1}{2}$. At $2$ it is $2$.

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
> | Length ratio | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $1/2$ | $1/2$ |
> | $1$ | $1$ | $1$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: momentum-kinetic-invariant-constraints -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Restitution** and the target is **Kinetic energy (J)**. At $0$ the recorded value is $\frac{1}{10}$. At $1$ it is $\frac{11}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{14}{5}.
> $$
>
> Uncover the recorded value, $\frac{29}{20}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{29}{20}-\left(\frac{14}{5}\right)=-\frac{27}{20}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Restitution | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/10$ | $1/10$ |
> | $1/2$ | $14/5$ | $29/20$ |
> | $1$ | $11/2$ | $11/2$ |

[Original table and conditions](#research-extension-a-restitution-law-selects-a-collision-branch)

<!-- unit: finite-spectrum-helmholtz-kl-variational -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t (s)** and the target is **Σ/kB**. At $0$ the recorded value is $0$. At $3$ it is $0.09202828$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{6},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2300707}{150000000}.
> $$
>
> Uncover the recorded value, $0.05498621$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5498621}{100000000}-\left(\frac{2300707}{150000000}\right)=\frac{11894449}{300000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | t (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/2$ | $2300707/150000000$ | $0.05498621$ |
> | $3$ | $0.09202828$ | $0.09202828$ |

[Original table and conditions](#research-extension-a-quench-a-new-target-and-thermal-relaxation)

<!-- unit: circle-position-velocity-acceleration -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Speed (m/s)** and the target is **Centripetal acceleration (m/s²)**. At $1$ the recorded value is $\frac{1}{2}$. At $4$ it is $8$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=3.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(3\right)=-1.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Speed (m/s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1/2$ |
> | $2$ | $3$ | $2$ |
> | $4$ | $8$ | $8$ |

[Original equation and plot](#worked-example)

<!-- unit: galilean-observers-frame-energy -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Observer velocity** and the target is **Kinetic energy**. At $0$ the recorded value is $9$. At $3$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=6.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(6\right)=-2.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Observer velocity | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $9$ | $9$ |
> | $1$ | $6$ | $4$ |
> | $3$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: binary-shell-multiplicity-block-counts -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Attempt t** and the target is **Count H**. At $0$ the recorded value is $1.60943791$. At $10$ it is $1.14198895$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{10},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{781346507}{500000000}.
> $$
>
> Uncover the recorded value, $1.52970116$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{38242529}{25000000}-\left(\frac{781346507}{500000000}\right)=-\frac{16495927}{500000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Attempt t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1.60943791$ | $1.60943791$ |
> | $1$ | $1.562693014$ | $1.52970116$ |
> | $10$ | $1.14198895$ | $1.14198895$ |

[Original table and conditions](#research-extension-give-the-shell-an-exchange-rule)

<!-- unit: rotational-covariance-material-symmetry -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Quarter turns** and the target is **Directional conductivity**. At $0$ the recorded value is $4$. At $3$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=3.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(3\right)=-2.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Quarter turns | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $4$ | $4$ |
> | $1$ | $3$ | $1$ |
> | $3$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: force-mass-calibration-identifiability -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Acceleration increase (m/s²)** and the target is **Inferred mass (kg)**. At $\frac{1}{4}$ the recorded value is $8$. At $2$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=7.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(7\right)=-3.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Acceleration increase (m/s²) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $8$ | $8$ |
> | $1/2$ | $7$ | $4$ |
> | $2$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: finite-macro-partition-conditional-entropy -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **State** and the target is **Preparation probability**. At $0$ the recorded value is $\frac{3}{5}$. At $3$ it is $\frac{1}{10}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{13}{30}.
> $$
>
> Uncover the recorded value, $\frac{1}{5}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{5}-\left(\frac{13}{30}\right)=-\frac{7}{30}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | State | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $3/5$ | $3/5$ |
> | $1$ | $13/30$ | $1/5$ |
> | $3$ | $1/10$ | $1/10$ |

[Original table and conditions](#follow-ten-units-of-probability-mass-through-four-boxes)

<!-- unit: finite-binary-reservoir-canonical-comparison -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **Covariance**. At $4$ the recorded value is $-0.08333333$. At $100$ it is $-0.00252525$.

Draw a straight line between the two observations. What would it predict at the held-out input $8$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{24},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{11994949}{150000000}.
> $$
>
> Uncover the recorded value, $-0.03571429$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-\frac{3571429}{100000000}-\left(-\frac{11994949}{150000000}\right)=\frac{13275611}{300000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $4$ | $-0.08333333$ | $-0.08333333$ |
> | $8$ | $-11994949/150000000$ | $-0.03571429$ |
> | $100$ | $-0.00252525$ | $-0.00252525$ |

[Original table and conditions](#research-extension-identify-a-finite-budget-from-two-readings)

<!-- unit: oscillator-probe-excitation-identifiability -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Worst variance divided by sigma²** for two cases of **Second unit row**. The row “(0,1)” records $1$, and “(3/5,4/5)” records $\frac{5}{2}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(1\right)=1,\qquad \operatorname{sgn}\!\left(\frac{5}{2}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Second unit row | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (0,1) | $1$ | $1$ |
> | (3/5,4/5) | $5/2$ | $1$ |

[Original table and conditions](#research-extension-design-excitation-under-a-fixed-normalized-budget)

<!-- unit: vector-force-superposition-dynamics -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t (s)** and the target is **position error norm (m)**. At $0$ the recorded value is $0$. At $2$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{4}.
> $$
>
> Uncover the recorded value, $\frac{1}{16}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{16}-\left(\frac{1}{4}\right)=-\frac{3}{16}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | t (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/2$ | $1/4$ | $1/16$ |
> | $2$ | $1$ | $1$ |

[Original table and conditions](#research-extension-turn-a-force-residual-into-a-trajectory-bound)

<!-- unit: polar-generalized-velocity-force-metric -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Ordinary angular curvature / s$^{-2}$** for two cases of **$\theta$**. The row “$0$” records $1$, and “$\pi/2$” records $0$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(1\right)=1,\qquad \operatorname{sgn}\!\left(0\right)=0.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | $\theta$ | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $\pi/2$ | $0$ | $0$ |

[Original table and conditions](#research-extension-potential-curvature-depends-on-how-a-probe-moves)

<!-- unit: finite-noisy-macro-observation-channel -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Readings n** and the target is **Independent MAP error**. At $1$ the recorded value is $\frac{1}{10}$. At $5$ it is $0.00856$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3857}{50000}.
> $$
>
> Uncover the recorded value, $\frac{1}{10}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{10}-\left(\frac{3857}{50000}\right)=\frac{1143}{50000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Readings n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/10$ | $1/10$ |
> | $2$ | $0.07714$ | $1/10$ |
> | $5$ | $0.00856$ | $0.00856$ |

[Original table and conditions](#research-extension-repeated-readings-can-share-the-same-error)

<!-- unit: canonical-binary-energy-fluctuations -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **x** and the target is **Amplitude**. At $0$ the recorded value is $0.5898358$. At $2$ it is $0.26378259$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{203328999}{400000000}.
> $$
>
> Uncover the recorded value, $0.52756518$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{26378259}{50000000}-\left(\frac{203328999}{400000000}\right)=\frac{7697073}{400000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | x | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0.5898358$ | $0.5898358$ |
> | $1/2$ | $0.5083224975$ | $0.52756518$ |
> | $2$ | $0.26378259$ | $0.26378259$ |

[Original table and conditions](#research-extension-equilibrium-spread-does-not-set-a-response-speed)

<!-- unit: markov-partition-lumpability-memory -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Next B probability** for two cases of **History**. The row “AA” records $\frac{3}{8}$, and “BA” records $\frac{5}{8}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{3}{8}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{5}{8}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | History | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | AA | $3/8$ | $1$ |
> | BA | $5/8$ | $1$ |

[Original table and conditions](#research-extension-a-predictive-state-can-depend-on-observation-history)

<!-- unit: position-sensor-affine-observability -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **S\_tt in s²** for two cases of **Four observation times in seconds**. The row “0,0,2,2” records $4$, and “0,2/3,4/3,2” records $\frac{20}{9}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(4\right)=1,\qquad \operatorname{sgn}\!\left(\frac{20}{9}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Four observation times in seconds | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | 0,0,2,2 | $4$ | $1$ |
> | 0,2/3,4/3,2 | $20/9$ | $1$ |

[Original table and conditions](#research-extension-choose-observation-times-and-retain-the-calibration-floor)

<!-- unit: accelerating-observer-inertial-force -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Frame acceleration (m/s²)** and the target is **Upward inertial force (N)**. At $-2$ the recorded value is $4$. At $2$ it is $-4$.

Draw a straight line between the two observations. What would it predict at the held-out input $-1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=2.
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
> | Frame acceleration (m/s²) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $4$ | $4$ |
> | $-1$ | $2$ | $2$ |
> | $2$ | $-4$ | $-4$ |

[Original equation and plot](#worked-example)

<!-- unit: finite-force-pulse-impulse-histories -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **minimum effort (N²s)** for two cases of **V (m/s)**. The row “$1$” records $\frac{1}{2}$, and “$0$” records $\frac{3}{2}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{2}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{3}{2}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | V (m/s) | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1$ |
> | $0$ | $3/2$ | $1$ |

[Original table and conditions](#research-extension-endpoint-data-invisible-force-histories-and-a-minimum-effort-choice)

<!-- unit: grand-canonical-finite-occupancy-fluctuations -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Occupancy pattern** and the target is **Particle count**. At $0$ the recorded value is $0$. At $11$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2}{11}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{2}{11}\right)=\frac{9}{11}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Occupancy pattern | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $2/11$ | $1$ |
> | $11$ | $2$ | $2$ |

[Original table and conditions](#resolve-a-count-into-conditional-patterns)

<!-- unit: finite-spectrum-partition-cumulant-generators -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **K** and the target is **Probability**. At $0$ the recorded value is $\frac{4}{7}$. At $2$ it is $\frac{1}{7}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{14}.
> $$
>
> Uncover the recorded value, $\frac{2}{7}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{2}{7}-\left(\frac{5}{14}\right)=-\frac{1}{14}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | K | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $4/7$ | $4/7$ |
> | $1$ | $5/14$ | $2/7$ |
> | $2$ | $1/7$ | $1/7$ |

[Original table and conditions](#work-through-a-three-level-example)

<!-- unit: linear-hidden-memory-markov-limit -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **ε** and the target is **Error ratio**. At $\frac{1}{32}$ the recorded value is $\frac{4593}{100}$. At $\frac{1}{4}$ it is $\frac{541}{100}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{16}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{28099}{700}.
> $$
>
> Uncover the recorded value, $\frac{2257}{100}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{2257}{100}-\left(\frac{28099}{700}\right)=-\frac{123}{7}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | ε | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/32$ | $4593/100$ | $4593/100$ |
> | $1/16$ | $28099/700$ | $2257/100$ |
> | $1/4$ | $541/100$ | $541/100$ |

[Original table and conditions](#research-extension-retain-the-initial-layer-while-correcting-the-slow-mode)

<!-- unit: two-particle-momentum-center-of-mass -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **f (N)** and the target is **E1 (N)**. At $-1$ the recorded value is $2$. At $3$ it is $-2$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | f (N) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $2$ | $2$ |
> | $1$ | $0$ | $0$ |
> | $3$ | $-2$ | $-2$ |

[Original table and conditions](#research-extension-separate-observable-motion-from-an-unknown-force-assignment)

<!-- unit: coupled-binary-sites-partition-factorization -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Spin covariance** for two cases of **Preparation at J=h=0**. The row “Full product” records $0$, and “Fixed zero sum” records $-1$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(0\right)=0,\qquad \operatorname{sgn}\!\left(-1\right)=-1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Preparation at J=h=0 | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Full product | $0$ | $0$ |
> | Fixed zero sum | $-1$ | $-1$ |

[Original table and conditions](#a-constraint-can-create-dependence-without-coupling)

<!-- unit: infinite-energy-ladder-normalization-cutoff -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t** and the target is **2t minus s**. At $\frac{1}{4}$ the recorded value is $-\frac{1}{2}$. At $\frac{3}{4}$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{2}{5}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{10},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{1}{5}.
> $$
>
> Uncover the recorded value, $-\frac{1}{5}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-\frac{1}{5}-\left(-\frac{1}{5}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $-1/2$ | $-1/2$ |
> | $2/5$ | $-1/5$ | $-1/5$ |
> | $3/4$ | $1/2$ | $1/2$ |

[Original table and conditions](#research-extension-full-support-can-coexist-with-infinite-weight-variance)

<!-- unit: reference-measure-boltzmann-softmax-identifiability -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Second b** and the target is **Second probability**. At $\frac{1}{2}$ the recorded value is $0.54813724$. At $4$ it is $0.03533684$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{11872001}{25000000}.
> $$
>
> Uncover the recorded value, $0.42388312$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5298539}{12500000}-\left(\frac{11872001}{25000000}\right)=-\frac{1274923}{25000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Second b | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $0.54813724$ | $0.54813724$ |
> | $1$ | $0.47488004$ | $0.42388312$ |
> | $4$ | $0.03533684$ | $0.03533684$ |

[Original table and conditions](#research-extension-separate-reference-odds-from-energy-using-two-temperatures)

<!-- unit: quartic-potential-work-allowed-states -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **delta (m)** and the target is **approach time, m=1 kg (s)**. At $0.001$ the recorded value is $5.864779$. At $\frac{1}{10}$ it is $2.607989$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{100}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{61255779}{11000000}.
> $$
>
> Uncover the recorded value, $4.236601$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{4236601}{1000000}-\left(\frac{61255779}{11000000}\right)=-\frac{915823}{687500}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | delta (m) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0.001$ | $5.864779$ | $5.864779$ |
> | $1/100$ | $61255779/11000000$ | $4.236601$ |
> | $1/10$ | $2.607989$ | $2.607989$ |

[Original table and conditions](#research-extension-solve-the-separatrix-and-measure-the-approach-clock)

<!-- unit: finite-gibbs-conditionals-scan-support -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **a** and the target is **Corrected mean at 10**. At $\frac{1}{2}$ the recorded value is $0.49951172$. At $\frac{99}{100}$ it is $0.04780896$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{7}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{20}{49},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{386050477}{1225000000}.
> $$
>
> Uncover the recorded value, $0.48587624$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{6073453}{12500000}-\left(\frac{386050477}{1225000000}\right)=\frac{209147917}{1225000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | a | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $0.49951172$ | $0.49951172$ |
> | $7/10$ | $386050477/1225000000$ | $0.48587624$ |
> | $99/100$ | $0.04780896$ | $0.04780896$ |

[Original table and conditions](#research-extension-a-state-dependent-coordinate-choice-can-bias-gibbs-sampling)

<!-- unit: quadratic-gaussian-gibbs-normalizability -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Step eta** and the target is **Spectral radius**. At $\frac{1}{20}$ the recorded value is $\frac{19}{20}$. At $\frac{1}{2}$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{5}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{29}{30}.
> $$
>
> Uncover the recorded value, $\frac{4}{5}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{4}{5}-\left(\frac{29}{30}\right)=-\frac{1}{6}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Step eta | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/20$ | $19/20$ | $19/20$ |
> | $1/5$ | $29/30$ | $4/5$ |
> | $1/2$ | $1$ | $1$ |

[Original table and conditions](#research-extension-a-stable-gaussian-sampler-can-have-the-wrong-covariance)

<!-- unit: finite-curie-weiss-magnetization-symmetry -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **U\_N**. At $32$ the recorded value is $0.333612$. At $2048$ it is $0.278115$.

Draw a straight line between the two observations. What would it predict at the held-out input $128$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{21},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{463357}{1400000}.
> $$
>
> Uncover the recorded value, $0.301425$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{12057}{40000}-\left(\frac{463357}{1400000}\right)=-\frac{20681}{700000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $32$ | $0.333612$ | $0.333612$ |
> | $128$ | $463357/1400000$ | $0.301425$ |
> | $2048$ | $0.278115$ | $0.278115$ |

[Original table and conditions](#research-extension-a-finite-symmetric-system-can-have-critical-fluctuations)

<!-- unit: binary-connected-correlations-field-hessian -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Case** and the target is **h₁ variance ratio**. At $1$ the recorded value is $1$. At $4$ it is $1.024242$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1512121}{1500000}.
> $$
>
> Uncover the recorded value, $\frac{9}{8}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{9}{8}-\left(\frac{1512121}{1500000}\right)=\frac{175379}{1500000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Case | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $1512121/1500000$ | $9/8$ |
> | $4$ | $1.024242$ | $1.024242$ |

[Original table and conditions](#research-extension-estimating-an-interaction-changes-the-information-question)

<!-- unit: damped-oscillator-work-power-heat -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **c (kg/s)** and the target is **energy prefactor**. At $1$ the recorded value is $2.618034$. At $10$ it is $101.990195$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{122934467}{9000000}.
> $$
>
> Uncover the recorded value, $5.828427$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5828427}{1000000}-\left(\frac{122934467}{9000000}\right)=-\frac{2202457}{281250}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | c (kg/s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2.618034$ | $2.618034$ |
> | $2$ | $122934467/9000000$ | $5.828427$ |
> | $10$ | $101.990195$ | $101.990195$ |

[Original table and conditions](#research-extension-build-an-exponential-decay-certificate-and-a-force-error-bound)

<!-- unit: charge-superposition-test-field -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **eta** and the target is **stable s**. At $0.005$ the recorded value is $0.00505089421$. At $\frac{7}{50}$ it is $0.246737798$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{40}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{4}{27},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{110312175883}{2700000000000}.
> $$
>
> Uncover the recorded value, $0.0263726954$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{131863477}{5000000000}-\left(\frac{110312175883}{2700000000000}\right)=-\frac{39105898303}{2700000000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | eta | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0.005$ | $0.00505089421$ | $0.00505089421$ |
> | $1/40$ | $110312175883/2700000000000$ | $0.0263726954$ |
> | $7/50$ | $0.246737798$ | $0.246737798$ |

[Original table and conditions](#research-extension-a-finite-probe-can-change-the-field-it-measures)

<!-- unit: curie-weiss-variational-stability-limits -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **Finite mean**. At $32$ the recorded value is $0.554374$. At $2048$ it is $0.560199$.

Draw a straight line between the two observations. What would it predict at the held-out input $128$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{21},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{11647679}{21000000}.
> $$
>
> Uncover the recorded value, $0.558951$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{558951}{1000000}-\left(\frac{11647679}{21000000}\right)=\frac{22573}{5250000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $32$ | $0.554374$ | $0.554374$ |
> | $128$ | $11647679/21000000$ | $0.558951$ |
> | $2048$ | $0.560199$ | $0.560199$ |

[Original table and conditions](#research-extension-valley-depth-and-valley-width-both-affect-finite-probabilities)

<!-- unit: periodic-ising-ring-correlation-length -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **ξ/N**. At $7$ the recorded value is $0.785205$. At $16$ it is $0.343527$.

Draw a straight line between the two observations. What would it predict at the held-out input $8$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2208389}{3000000}.
> $$
>
> Uncover the recorded value, $0.687054$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{343527}{500000}-\left(\frac{2208389}{3000000}\right)=-\frac{147227}{3000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $7$ | $0.785205$ | $0.785205$ |
> | $8$ | $2208389/3000000$ | $0.687054$ |
> | $16$ | $0.343527$ | $0.343527$ |

[Original table and conditions](#research-extension-resolve-the-rings-response-into-spatial-modes)

<!-- unit: stationary-flux-three-state-cycle -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t** and the target is **Probability of 0**. At $0$ the recorded value is $1$. At $3$ it is $\frac{11}{32}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{25}{32}.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(\frac{25}{32}\right)=-\frac{17}{32}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $25/32$ | $1/4$ |
> | $3$ | $11/32$ | $11/32$ |

[Original table and conditions](#evolve-a-distribution-not-a-sampled-trajectory)

<!-- unit: boundary-growth-extensivity-additivity -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Joined energy** for two cases of **Interaction**. The row “Nearest neighbor” records $-11$, and “Complete, unscaled” records $6$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(-11\right)=-1,\qquad \operatorname{sgn}\!\left(6\right)=1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Interaction | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Nearest neighbor | $-11$ | $-1$ |
> | Complete, unscaled | $6$ | $1$ |

[Original table and conditions](#work-through-the-finite-ledger-and-the-growth-paths)

<!-- unit: fixed-origin-angular-momentum-torque -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t (s)** and the target is **L\_lab (kg m²/s)**. At $0$ the recorded value is $1$. At $2$ it is $-1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{2}.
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
> | t (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $1/2$ | $1/2$ |
> | $2$ | $-1$ | $-1$ |

[Original table and conditions](#research-extension-choose-the-momentum-when-the-reference-point-moves)

<!-- unit: sinusoidal-forcing-transient-response -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **beta (1/s)** and the target is **t (s)**. At $\frac{1}{100}$ the recorded value is $100$. At $\frac{1}{5}$ it is $5$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{20}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{4}{19},\qquad \widehat y_m=(1-w)y_a+wy_b=80.
> $$
>
> Uncover the recorded value, $20$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=20-\left(80\right)=-60.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | beta (1/s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/100$ | $100$ | $100$ |
> | $1/20$ | $80$ | $20$ |
> | $1/5$ | $5$ | $5$ |

[Original table and conditions](#research-extension-the-order-of-weak-damping-and-long-observation)

<!-- unit: charge-continuity-surface-current -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **alpha \[A\]** and the target is **norm squared \[A2\]**. At $-\frac{3}{4}$ the recorded value is $\frac{3}{4}$. At $1$ it is $13$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=6.
> $$
>
> Uncover the recorded value, $3$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=3-\left(6\right)=-3.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | alpha \[A\] | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-3/4$ | $3/4$ | $3/4$ |
> | $0$ | $6$ | $3$ |
> | $1$ | $13$ | $13$ |

[Original table and conditions](#research-extension-conserved-charge-histories-do-not-identify-loop-currents)

<!-- unit: gauss-symmetry-electrostatic-sphere -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **alpha** and the target is **E(R/2) / E\_R**. At $-1$ the recorded value is $\frac{29}{40}$. At $1$ it is $\frac{11}{40}$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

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
> | alpha | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $29/40$ | $29/40$ |
> | $0$ | $1/2$ | $1/2$ |
> | $1$ | $11/40$ | $11/40$ |

[Original table and conditions](#research-extension-exterior-observations-can-hide-an-interior-density)

<!-- unit: landau-sixth-order-coexistence-stability -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Δf** and the target is **R\_c**. At $0.0005$ the recorded value is $1000$. At $0.005$ it is $100$.

Draw a straight line between the two observations. What would it predict at the held-out input $0.001$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=900.
> $$
>
> Uncover the recorded value, $500$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=500-\left(900\right)=-400.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Δf | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0.0005$ | $1000$ | $1000$ |
> | $0.001$ | $900$ | $500$ |
> | $0.005$ | $100$ | $100$ |

[Original table and conditions](#research-extension-give-the-scalar-landscape-a-spatial-interface)

<!-- unit: finite-correlated-average-ar1-uncertainty -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **V\_mean**. At $3$ the recorded value is $\frac{3}{25}$. At $16$ it is $0.410648$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{13},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{231331}{1625000}.
> $$
>
> Uncover the recorded value, $0.046$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{23}{500}-\left(\frac{231331}{1625000}\right)=-\frac{156581}{1625000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $3$ | $3/25$ | $3/25$ |
> | $4$ | $231331/1625000$ | $0.046$ |
> | $16$ | $0.410648$ | $0.410648$ |

[Original table and conditions](#research-extension-use-known-correlation-to-choose-the-means-weights)

<!-- unit: metropolis-hastings-proposal-balance -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **s** and the target is **σ²\_M**. At $0$ the recorded value is $0.274885$. At $20$ it is $3.740108$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{20},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{8962923}{20000000}.
> $$
>
> Uncover the recorded value, $0.448147$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{448147}{1000000}-\left(\frac{8962923}{20000000}\right)=\frac{17}{20000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | s | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0.274885$ | $0.274885$ |
> | $1$ | $0.44814615$ | $0.448147$ |
> | $20$ | $3.740108$ | $3.740108$ |

[Original table and conditions](#research-extension-compare-acceptance-rules-through-estimator-variance)

<!-- unit: central-harmonic-angular-momentum-area -->
<!-- sign 0,3 -->

### Can a simpler observation distinguish two cases?

Read **E (J)** for two cases of **case**. The row “A” records $\frac{5}{2}$, and “D” records $2$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{5}{2}\right)=1,\qquad \operatorname{sgn}\!\left(2\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | case | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | A | $5/2$ | $1$ |
> | D | $2$ | $1$ |

[Original table and conditions](#research-extension-reconstruct-ellipse-sizes-from-energy-and-center-angular-momentum)

<!-- unit: oscillator-frequency-response-power-resonance -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **c (N s/m)** and the target is **fraction in 0–8 rad/s**. At $\frac{1}{20}$ the recorded value is $0.995979$. At $4$ it is $0.702273$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{5}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{79},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{77801223}{79000000}.
> $$
>
> Uncover the recorded value, $0.98392$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{12299}{12500}-\left(\frac{77801223}{79000000}\right)=-\frac{71543}{79000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | c (N s/m) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/20$ | $0.995979$ | $0.995979$ |
> | $1/5$ | $77801223/79000000$ | $0.98392$ |
> | $4$ | $0.702273$ | $0.702273$ |

[Original table and conditions](#research-extension-positive-absorption-has-a-conserved-spectral-area)

<!-- unit: ampere-symmetry-steady-current-cylinder -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Omega** and the target is **Re Z / Rdc**. At $\frac{1}{10}$ the recorded value is $1.00005208$. At $32$ it is $2.27380107$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{9}{319},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{33048035443}{31900000000}.
> $$
>
> Uncover the recorded value, $1.00518673$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{100518673}{100000000}-\left(\frac{33048035443}{31900000000}\right)=-\frac{245644689}{7975000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Omega | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $1.00005208$ | $1.00005208$ |
> | $1$ | $33048035443/31900000000$ | $1.00518673$ |
> | $32$ | $2.27380107$ | $2.27380107$ |

[Original table and conditions](#research-extension-skin-effect-separates-uniform-dc-current-from-an-ohmic-response)

<!-- unit: electrostatic-potential-reference-path-work -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **v3 / s0 squared** and the target is **fitted d1 \[V\]**. At $\frac{1}{4}$ the recorded value is $1.05555556$. At $16$ it is $1.09444444$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{21},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{185046297}{175000000}.
> $$
>
> Uncover the recorded value, $1.06666667$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{106666667}{100000000}-\left(\frac{185046297}{175000000}\right)=\frac{6481481}{700000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | v3 / s0 squared | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $1.05555556$ | $1.05555556$ |
> | $1$ | $185046297/175000000$ | $1.06666667$ |
> | $16$ | $1.09444444$ | $1.09444444$ |

[Original table and conditions](#research-extension-reconstructing-potential-differences-with-unequal-uncertainty)

<!-- unit: moving-control-volume-mass-transport -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t (s)** and the target is **mass change (kg)**. At $0$ the recorded value is $0$. At $\frac{3}{4}$ it is $-1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{1}{3}.
> $$
>
> Uncover the recorded value, $-\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-\frac{1}{2}-\left(-\frac{1}{3}\right)=-\frac{1}{6}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | t (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/4$ | $-1/3$ | $-1/2$ |
> | $3/4$ | $-1$ | $-1$ |

[Original table and conditions](#research-extension-moving-window-balances-across-a-discontinuity)

<!-- unit: reversible-two-state-periodicity-mixing -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t** and the target is **xt**. At $0$ the recorded value is $0$. At $3$ it is $\frac{21}{64}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{64}.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(\frac{7}{64}\right)=\frac{9}{64}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $7/64$ | $1/4$ |
> | $3$ | $21/64$ | $21/64$ |

[Original table and conditions](#reduce-the-distribution-update-to-an-affine-recurrence)

<!-- unit: spatial-density-self-averaging-correlations -->
<!-- holdout 0,2,4 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **k** and the target is **IID probability**. At $0$ the recorded value is $\frac{1}{16}$. At $4$ it is $\frac{1}{16}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{16}.
> $$
>
> Uncover the recorded value, $\frac{3}{8}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{8}-\left(\frac{1}{16}\right)=\frac{5}{16}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | k | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/16$ | $1/16$ |
> | $2$ | $1/16$ | $3/8$ |
> | $4$ | $1/16$ | $1/16$ |

[Original table and conditions](#recover-the-whole-finite-count-law)

<!-- unit: isolated-central-pair-conservation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **cycle n** and the target is **z\_x (m)**. At $0$ the recorded value is $1$. At $3$ it is $-8$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=-2.
> $$
>
> Uncover the recorded value, $-2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-2-\left(-2\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | cycle n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $-2$ | $-2$ |
> | $3$ | $-8$ | $-8$ |

[Original table and conditions](#research-extension-budget-externally-modulated-stiffness-before-testing-energy-conservation)

<!-- unit: mass-weighted-coupled-normal-modes -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **epsilon** and the target is **matrix difference / omega0²**. At $\frac{1}{32}$ the recorded value is $0.044194$. At $\frac{1}{4}$ it is $0.353553$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{16}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{618717}{7000000}.
> $$
>
> Uncover the recorded value, $0.088388$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{22097}{250000}-\left(\frac{618717}{7000000}\right)=-\frac{1}{7000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | epsilon | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/32$ | $0.044194$ | $0.044194$ |
> | $1/16$ | $618717/7000000$ | $0.088388$ |
> | $1/4$ | $0.353553$ | $0.353553$ |

[Original table and conditions](#research-extension-a-small-frequency-gap-destabilizes-mode-labels)

<!-- unit: magnetic-vector-potential-curl-gauge -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **B0 / B\_ref** and the target is **A\_y jump ratio**. At $-1$ the recorded value is $-\frac{1}{2}$. At $1$ it is $\frac{1}{2}$.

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
> | B0 / B\_ref | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-1/2$ | $-1/2$ |
> | $0$ | $0$ | $0$ |
> | $1$ | $1/2$ | $1/2$ |

[Original table and conditions](#research-extension-periodic-potentials-cannot-carry-a-mean-magnetic-flux)

<!-- unit: particle-kernel-continuum-fields -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **a** and the target is **negative-velocity mass fraction**. At $\frac{1}{2}$ the recorded value is $\frac{4}{5}$. At $4$ it is $0.05882353$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{485882353}{700000000}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{485882353}{700000000}\right)=-\frac{135882353}{700000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | a | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $4/5$ | $4/5$ |
> | $1$ | $485882353/700000000$ | $1/2$ |
> | $4$ | $0.05882353$ | $0.05882353$ |

[Original table and conditions](#research-extension-energy-moments-and-an-unobserved-flux)

<!-- unit: two-phase-partition-zeros-rounding -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **z** and the target is **ZN**. At $\frac{1}{2}$ the recorded value is $\frac{17}{16}$. At $2$ it is $17$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{51}{8}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{51}{8}\right)=-\frac{35}{8}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | z | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $17/16$ | $17/16$ |
> | $1$ | $51/8$ | $2$ |
> | $2$ | $17$ | $17$ |

[Original table and conditions](#separate-density-fluctuation-from-total-count-fluctuation)

<!-- unit: two-state-continuous-time-generator-euler -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **T (s)** and the target is **Iβ/Iα**. At $\frac{1}{20}$ the recorded value is $0.024985$. At $4$ it is $0.785715$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{5}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{79},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{851201}{15800000}.
> $$
>
> Uncover the recorded value, $0.099051$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{99051}{1000000}-\left(\frac{851201}{15800000}\right)=\frac{55766}{1234375}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | T (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/20$ | $0.024985$ | $0.024985$ |
> | $1/5$ | $851201/15800000$ | $0.099051$ |
> | $4$ | $0.785715$ | $0.785715$ |

[Original table and conditions](#research-extension-how-much-can-an-observed-path-reveal-about-departure-rates)

<!-- unit: gyroscopic-force-energy-momentum -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Perpendicular force (N)** and the target is **Instantaneous power (W)**. At $-2$ the recorded value is $0$. At $4$ it is $0$.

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
> | Perpendicular force (N) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $0$ | $0$ |
> | $0$ | $0$ | $0$ |
> | $4$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: coupled-mode-beating-energy-transfer -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **epsilon** and the target is **state error / A**. At $\frac{1}{32}$ the recorded value is $0.659496$. At $\frac{1}{4}$ it is $0.55265$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{16}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2254813}{3500000}.
> $$
>
> Uncover the recorded value, $0.642326$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{321163}{500000}-\left(\frac{2254813}{3500000}\right)=-\frac{417}{218750}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | epsilon | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/32$ | $0.659496$ | $0.659496$ |
> | $1/16$ | $2254813/3500000$ | $0.642326$ |
> | $1/4$ | $0.55265$ | $0.55265$ |

[Original table and conditions](#research-extension-a-nearby-spring-model-can-hide-a-long-time-state-error)

<!-- unit: maxwell-plane-wave-local-integral-laws -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **theta** and the target is **a after 8 steps**. At $\frac{1}{2}$ the recorded value is $-0.4181366$. At $2$ it is $17$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{40409317}{7500000}.
> $$
>
> Uncover the recorded value, $-1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-1-\left(\frac{40409317}{7500000}\right)=-\frac{47909317}{7500000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | theta | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $-0.4181366$ | $-0.4181366$ |
> | $1$ | $40409317/7500000$ | $-1$ |
> | $2$ | $17$ | $17$ |

[Original table and conditions](#research-extension-staggered-waves-dispersion-and-a-critical-endpoint)

<!-- unit: continuum-scale-separation-counting -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **ell / a\_ref** and the target is **expected count**. At $\frac{1}{2}$ the recorded value is $\frac{1}{2}$. At $4$ it is $256$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=37.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(37\right)=-33.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | ell / a\_ref | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $1/2$ | $1/2$ |
> | $1$ | $37$ | $4$ |
> | $4$ | $256$ | $256$ |

[Original table and conditions](#research-extension-paired-counts-and-correlated-observation-windows)

<!-- unit: poisson-uniformization-potential-events -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t (s)** and the target is **K⁺(0,1)**. At $\frac{1}{2}$ the recorded value is $0.371834$. At $2$ it is $0.33416$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{89819}{250000}.
> $$
>
> Uncover the recorded value, $0.362078$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{181039}{500000}-\left(\frac{89819}{250000}\right)=\frac{1401}{500000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | t (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $0.371834$ | $0.371834$ |
> | $1$ | $0.359276$ | $0.362078$ |
> | $2$ | $0.33416$ | $0.33416$ |

[Original table and conditions](#research-extension-opposite-probability-currents-can-share-every-regularly-sampled-observation)

<!-- unit: ornstein-uhlenbeck-density-euler-moments -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Delta \[s\]** and the target is **a**. At $\frac{1}{10}$ the recorded value is $0.904837$. At $2$ it is $0.135335$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{4}{19},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2822779}{3800000}.
> $$
>
> Uncover the recorded value, $0.606531$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{606531}{1000000}-\left(\frac{2822779}{3800000}\right)=-\frac{1294903}{9500000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Delta \[s\] | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $0.904837$ | $0.904837$ |
> | $1/2$ | $2822779/3800000$ | $0.606531$ |
> | $2$ | $0.135335$ | $0.135335$ |

[Original table and conditions](#research-extension-infer-a-relaxation-law-from-sampled-positions)

<!-- unit: dry-friction-stopping-release -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **mu\_k** for two cases of **case**. The row “A” records $\frac{1}{10}$, and “B” records $\frac{1}{5}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{10}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{1}{5}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | case | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | A | $1/10$ | $1$ |
> | B | $1/5$ | $1$ |

[Original table and conditions](#research-extension-identify-friction-with-an-experiment-that-changes-direction)

<!-- unit: coupled-chain-continuum-wave-limit -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Neighbour displacement** and the target is **Force on central site**. At $0$ the recorded value is $-2$. At $2$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=-1.
> $$
>
> Uncover the recorded value, $-1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-1-\left(-1\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Neighbour displacement | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $-2$ | $-2$ |
> | $1/2$ | $-1$ | $-1$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: maxwell-charge-displacement-continuity -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **alpha** and the target is **corrected U / U∗**. At $0$ the recorded value is $0$. At $2$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(1\right)=-\frac{3}{4}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | alpha | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/2$ | $1$ | $1/4$ |
> | $2$ | $4$ | $4$ |

[Original table and conditions](#research-extension-continuity-defects-and-the-cost-of-gauss-correction)

<!-- unit: state-dependent-holding-time-jump-occupation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **c** and the target is **Mean jump rate (s⁻¹)**. At $\frac{1}{4}$ the recorded value is $0.428571$. At $2$ it is $3.428571$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5999997}{7000000}.
> $$
>
> Uncover the recorded value, $0.857143$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{857143}{1000000}-\left(\frac{5999997}{7000000}\right)=\frac{1}{1750000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | c | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $0.428571$ | $0.428571$ |
> | $1/2$ | $5999997/7000000$ | $0.857143$ |
> | $2$ | $3.428571$ | $3.428571$ |

[Original table and conditions](#research-extension-quantify-the-uncertainty-of-residence-time-averages)

<!-- unit: fokker-planck-cell-mass-boundaries -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **K** and the target is **u\_R,0**. At $2$ the recorded value is $\frac{1}{4}$. At $16$ it is $\frac{1}{32}$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{32}.
> $$
>
> Uncover the recorded value, $\frac{1}{8}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{8}-\left(\frac{7}{32}\right)=-\frac{3}{32}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | K | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1/4$ | $1/4$ |
> | $4$ | $7/32$ | $1/8$ |
> | $16$ | $1/32$ | $1/32$ |

[Original table and conditions](#research-extension-where-and-when-does-probability-escape)

<!-- unit: circular-guide-reaction-work -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t (s)** and the target is **R (m)**. At $0$ the recorded value is $2$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{2}.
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
> | t (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $2$ | $2$ |
> | $1/2$ | $3/2$ | $3/2$ |
> | $1$ | $1$ | $1$ |

[Original table and conditions](#research-extension-distinguish-virtual-work-from-power-on-a-moving-guide)

<!-- unit: wave-initial-data-reflection-energy-flux -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **b (N s/m)** and the target is **Y(T) (m)**. At $0$ the recorded value is $-0.0710926056$. At $2$ it is $-0.0146481885$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{2279260053}{40000000000}.
> $$
>
> Uncover the recorded value, $-0.0427660489$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-\frac{427660489}{10000000000}-\left(-\frac{2279260053}{40000000000}\right)=\frac{568618097}{40000000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | b (N s/m) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $-0.0710926056$ | $-0.0710926056$ |
> | $1/2$ | $-0.056981501325$ | $-0.0427660489$ |
> | $2$ | $-0.0146481885$ | $-0.0146481885$ |

[Original table and conditions](#research-extension-a-passive-endpoint-can-store-and-release-wave-energy)

<!-- unit: faraday-induction-fixed-moving-loop -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **zeta** and the target is **remaining energy / U0**. At $0$ the recorded value is $1$. At $2$ it is $0.72187425$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{14887497}{16000000}.
> $$
>
> Uncover the recorded value, $0.71983422$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{35991711}{50000000}-\left(\frac{14887497}{16000000}\right)=-\frac{84253737}{400000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | zeta | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $0.9304685625$ | $0.71983422$ |
> | $2$ | $0.72187425$ | $0.72187425$ |

[Original table and conditions](#research-extension-close-the-induction-loop-with-mechanics-and-energy)

<!-- unit: stationary-gaussian-circulating-current -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Delta \[s\]** and the target is **a**. At $\frac{1}{4}$ the recorded value is $0.778801$. At $4$ it is $0.018316$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{39169}{62500}.
> $$
>
> Uncover the recorded value, $0.367879$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{367879}{1000000}-\left(\frac{39169}{62500}\right)=-\frac{10353}{40000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Delta \[s\] | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $0.778801$ | $0.778801$ |
> | $1$ | $0.626704$ | $0.367879$ |
> | $4$ | $0.018316$ | $0.018316$ |

[Original table and conditions](#research-extension-how-much-time-direction-information-does-sampling-retain)

<!-- unit: inverse-square-effective-potential -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Absolute specific energy** and the target is **Semimajor axis**. At $\frac{1}{8}$ the recorded value is $4$. At $1$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{2}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{7}{2}\right)=-\frac{3}{2}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Absolute specific energy | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/8$ | $4$ | $4$ |
> | $1/4$ | $7/2$ | $2$ |
> | $1$ | $1/2$ | $1/2$ |

[Original equation and plot](#worked-example)

<!-- unit: double-pendulum-generalized-mass-metric -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Absolute angles** for two cases of **Quantity**. The row “$\mathrm{tr}(M)$ / (kg m²)” records $4$, and “$\omega_-^2$ / s$^{-2}$” records $0.633975$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(4\right)=1,\qquad \operatorname{sgn}\!\left(\frac{25359}{40000}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Quantity | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | $\mathrm{tr}(M)$ / (kg m²) | $4$ | $1$ |
> | $\omega_-^2$ / s$^{-2}$ | $0.633975$ | $1$ |

[Original table and conditions](#research-extension-normal-frequencies-use-both-mass-and-stiffness)

<!-- unit: coherent-superposition-detector-averages -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **psi (rad)** and the target is **variance A**. At $0$ the recorded value is $4$. At $2.356194$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $0.785398$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{10}{3}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{10}{3}\right)=-\frac{4}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | psi (rad) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $4$ | $4$ |
> | $0.785398$ | $10/3$ | $2$ |
> | $2.356194$ | $2$ | $2$ |

[Original table and conditions](#research-extension-the-same-mean-fringe-can-hide-different-fluctuations)

<!-- unit: electromagnetic-wave-equation-transverse-initial-data -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **phase / pi** and the target is **absolute sine**. At $0$ the recorded value is $0$. At $1$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $0.16666667$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{16666667}{100000000},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(0\right)=\frac{1}{2}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | phase / pi | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $0.16666667$ | $0$ | $1/2$ |
> | $1$ | $0$ | $0$ |

[Original table and conditions](#research-extension-infer-initial-magnetic-fields-from-electric-snapshots)

<!-- unit: poynting-source-work-local-balance -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Power in W** for two cases of **Channel**. The row “Magnetic storage change” records $3.518584$, and “Electric storage change” records $0.0549779$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{439823}{125000}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{549779}{10000000}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Channel | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Magnetic storage change | $3.518584$ | $1$ |
> | Electric storage change | $0.0549779$ | $1$ |

[Original table and conditions](#read-a-storage-and-flow-diagram)

<!-- unit: continuous-cycle-path-reversal -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **T \[s\]** and the target is **E\[R\]**. At $\frac{1}{10}$ the recorded value is $0.219722$. At $2$ it is $4.394449$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{4}{19},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{10436813}{9500000}.
> $$
>
> Uncover the recorded value, $1.098612$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{274653}{250000}-\left(\frac{10436813}{9500000}\right)=\frac{1}{9500000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | T \[s\] | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $0.219722$ | $0.219722$ |
> | $1/2$ | $10436813/9500000$ | $1.098612$ |
> | $2$ | $4.394449$ | $4.394449$ |

[Original table and conditions](#research-extension-finite-time-fluctuation-identities-and-rare-path-averages)

<!-- unit: elliptic-kepler-time-area -->
<!-- holdout 4,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **delta** and the target is **passage to 2 m (s, approximate)**. At $0.000001$ the recorded value is $1.333334133$. At $\frac{1}{2}$ it is $2.141592654$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{100}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{9999}{499999},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{337373755058673}{249999500000000}.
> $$
>
> Uncover the recorded value, $1.341407313$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1341407313}{1000000000}-\left(\frac{337373755058673}{249999500000000}\right)=-\frac{4045195024659}{499999000000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | delta | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0.000001$ | $1.333334133$ | $1.333334133$ |
> | $1/100$ | $337373755058673/249999500000000$ | $1.341407313$ |
> | $1/2$ | $2.141592654$ | $2.141592654$ |

[Original table and conditions](#research-extension-a-finite-periapsis-passage-can-coexist-with-a-diverging-orbital-period)

<!-- unit: free-particle-action-boundary-gauge -->
<!-- holdout 0,2,4 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$\gamma$ / (kg/s)** and the target is **$h_\gamma$ / (kg/s)**. At $-3$ the recorded value is $-1$. At $1$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $-1$? Check whether that input is actually halfway between the endpoints.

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
> | $\gamma$ / (kg/s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-3$ | $-1$ | $-1$ |
> | $-1$ | $1$ | $1$ |
> | $1$ | $3$ | $3$ |

[Original table and conditions](#research-extension-transform-terminal-costs-with-the-action-gauge)

<!-- unit: finite-aperture-fresnel-fraunhofer -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **F** and the target is **reduced-intensity error**. At $0.00390625$ the recorded value is $0.0511439685$. At $\frac{1}{4}$ it is $2.38153573$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{64}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{21},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{34044151}{210000000}.
> $$
>
> Uncover the recorded value, $0.201485253$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{201485253}{1000000000}-\left(\frac{34044151}{210000000}\right)=\frac{826775213}{21000000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | F | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0.00390625$ | $0.0511439685$ | $0.0511439685$ |
> | $1/64$ | $34044151/210000000$ | $0.201485253$ |
> | $1/4$ | $2.38153573$ | $2.38153573$ |

[Original table and conditions](#research-extension-bound-the-far-field-error-and-keep-its-phase-meaning)

<!-- unit: transverse-pulse-energy-flux-balance -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **lab S / (c0 u)** for two cases of **r = g/f**. The row “$0$” records $1$, and “1e-06” records $0.999999999998$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(1\right)=1,\qquad \operatorname{sgn}\!\left(\frac{499999999999}{500000000000}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | r = g/f | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | 1e-06 | $0.999999999998$ | $1$ |

[Original table and conditions](#research-extension-local-zero-flux-observers-in-vacuum)

<!-- unit: dielectric-interface-free-bound-charge -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **ell / ell\_ref** and the target is **fixed-moment energy / U\_ref**. At $\frac{1}{64}$ the recorded value is $64$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{16}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{21},\qquad \widehat y_m=(1-w)y_a+wy_b=61.
> $$
>
> Uncover the recorded value, $16$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=16-\left(61\right)=-45.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | ell / ell\_ref | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/64$ | $64$ | $64$ |
> | $1/16$ | $61$ | $16$ |
> | $1$ | $1$ | $1$ |

[Original table and conditions](#research-extension-resolve-a-dipole-sheet-before-taking-its-limit)

<!-- unit: thermal-ou-fluctuation-response -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Coordinate variance v** for two cases of **Preparation**. The row “mu=kappa=theta=1” records $1$, and “kappa=2, mu=theta=1” records $\frac{1}{2}$.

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
> | Preparation | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | mu=kappa=theta=1 | $1$ | $1$ |
> | kappa=2, mu=theta=1 | $1/2$ | $1$ |

[Original table and conditions](#change-one-physical-control-at-a-time)

<!-- unit: stationary-jump-path-entropy-production -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **C** for two cases of **case**. The row “uniform” records $2.197225$, and “unequal” records $2.239527$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{87889}{40000}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{2239527}{1000000}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | case | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | uniform | $2.197225$ | $1$ |
> | unequal | $2.239527$ | $1$ |

[Original table and conditions](#research-extension-entropy-production-and-current-precision)

<!-- unit: point-mass-inertia-tensor -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Energy (J)** for two cases of **Spin direction**. The row “e₁” records $13$, and “e₂” records $\frac{41}{4}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(13\right)=1,\qquad \operatorname{sgn}\!\left(\frac{41}{4}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Spin direction | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | e₁ | $13$ | $1$ |
> | e₂ | $41/4$ | $1$ |

[Original table and conditions](#research-extension-identify-the-tensor-without-claiming-to-identify-the-object)

<!-- unit: harmonic-action-stationary-saddle -->
<!-- holdout 0,2,5 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$R$** and the target is **Kernel dimension**. At $\frac{1}{2}$ the recorded value is $0$. At $3$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{3}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{2}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2}{5}.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(\frac{2}{5}\right)=-\frac{2}{5}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | $R$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $0$ | $0$ |
> | $3/2$ | $2/5$ | $0$ |
> | $3$ | $1$ | $1$ |

[Original table and conditions](#research-extension-count-all-negative-directions-and-resolve-conjugate-endpoints)

<!-- unit: dispersive-wave-packets-phase-group-velocity -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **h** and the target is **L2 upper bound**. At $\frac{1}{4}$ the recorded value is $0.0570544331$. At $2$ it is $0.456435465$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1996905159}{17500000000}.
> $$
>
> Uncover the recorded value, $0.114108866$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{57054433}{500000000}-\left(\frac{1996905159}{17500000000}\right)=-\frac{1}{4375000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | h | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $0.0570544331$ | $0.0570544331$ |
> | $1/2$ | $1996905159/17500000000$ | $0.114108866$ |
> | $2$ | $0.456435465$ | $0.456435465$ |

[Original table and conditions](#research-extension-quantify-omitted-cubic-dispersion)

<!-- unit: normal-incidence-impedance-interface -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **phase / pi** and the target is **absorbed / input**. At $0$ the recorded value is $1$. At $\frac{3}{2}$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{6}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{5}{6}\right)=-\frac{1}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | phase / pi | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $5/6$ | $1/2$ |
> | $3/2$ | $1/2$ | $1/2$ |

[Original table and conditions](#research-extension-passive-sheets-and-coherent-absorption)

<!-- unit: markov-perturbation-linear-response -->
<!-- holdout 0,2,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **eta** and the target is **I/T \[1/s\]**. At $-1$ the recorded value is $\frac{7}{8}$. At $1$ it is $\frac{317}{152}$.

Draw a straight line between the two observations. What would it predict at the held-out input $-\frac{23}{90}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{67}{180},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{9067}{6840}.
> $$
>
> Uncover the recorded value, $\frac{187}{855}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{187}{855}-\left(\frac{9067}{6840}\right)=-\frac{7571}{6840}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | eta | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $7/8$ | $7/8$ |
> | $-23/90$ | $9067/6840$ | $187/855$ |
> | $1$ | $317/152$ | $317/152$ |

[Original table and conditions](#research-extension-path-scores-information-and-control-sensitivity)

<!-- unit: driven-two-state-heat-work -->
<!-- holdout 0,3,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **p(state 1)** and the target is **E\[Y\]**. At $\frac{1}{5}$ the recorded value is $1.263212$. At $\frac{4}{5}$ it is $0.736788$.

Draw a straight line between the two observations. What would it predict at the held-out input $0.281684$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{6807}{50000},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7447153979}{6250000000}.
> $$
>
> Uncover the recorded value, $1.191545$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{238309}{200000}-\left(\frac{7447153979}{6250000000}\right)=\frac{2271}{6250000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | p(state 1) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/5$ | $1.263212$ | $1.263212$ |
> | $0.281684$ | $1.19154463664$ | $1.191545$ |
> | $4/5$ | $0.736788$ | $0.736788$ |

[Original table and conditions](#research-extension-changing-the-preparation-of-an-exponential-work-estimate)

<!-- unit: torque-free-euler-body-lab -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Maximum component error (rad/s)** for two cases of **Time t (s)**. The row “$0$” records $0$, and “√15” records $0.03978$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(0\right)=0,\qquad \operatorname{sgn}\!\left(\frac{1989}{50000}\right)=1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Time t (s) | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | √15 | $0.03978$ | $1$ |

[Original table and conditions](#research-extension-conserved-quantities-do-not-certify-the-rotation-clock)

<!-- unit: polar-lagrange-newton-equivalence -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$\lambda$ / (kg s²/m²)** and the target is **$E_\lambda$ / J**. At $0$ the recorded value is $1$. At $1$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{2}.
> $$
>
> Uncover the recorded value, $\frac{5}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5}{2}-\left(\frac{5}{2}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | $\lambda$ / (kg s²/m²) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $5/2$ | $5/2$ |
> | $1$ | $4$ | $4$ |

[Original table and conditions](#research-extension-a-trajectory-does-not-identify-its-lagrangian)

<!-- unit: lattice-wave-packet-transport-dispersion -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **omega t** and the target is **speed, alpha=0**. At $0$ the recorded value is $0$. At $1.178097$ it is $0.270598$.

Draw a straight line between the two observations. What would it predict at the held-out input $0.392699$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{135299}{1500000}.
> $$
>
> Uncover the recorded value, $0.270598$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{135299}{500000}-\left(\frac{135299}{1500000}\right)=\frac{135299}{750000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | omega t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $0.392699$ | $135299/1500000$ | $0.270598$ |
> | $1.178097$ | $0.270598$ | $0.270598$ |

[Original table and conditions](#research-extension-separate-energy-allocation-from-transport)

<!-- unit: time-dependent-gauge-field-invariance -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **lambda** and the target is **raw weighted error**. At $0$ the recorded value is $8$. At $100$ it is $808408$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{100},\qquad \widehat y_m=(1-w)y_a+wy_b=8092.
> $$
>
> Uncover the recorded value, $73$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=73-\left(8092\right)=-8019.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | lambda | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $8$ | $8$ |
> | $1$ | $8092$ | $73$ |
> | $100$ | $808408$ | $808408$ |

[Original table and conditions](#research-extension-space-time-links-and-gauge-quotient-errors)

<!-- unit: reservoir-resolved-two-state-heat-flow -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Conditional probability** for two cases of **Bath order**. The row “AA” records $\frac{25}{77}$, and “AB” records $\frac{30}{77}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{25}{77}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{30}{77}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Bath order | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | AA | $25/77$ | $1$ |
> | AB | $30/77$ | $1$ |

[Original table and conditions](#12-four-bath-words-for-the-same-state-path)

<!-- unit: frictionless-rod-contact-impulse -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Closing speed δ (m/s)** and the target is **Speed error ζ (m/s)**. At $0.001$ the recorded value is $0.001$. At $\frac{1}{10}$ it is $0.001$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{100}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{1000}.
> $$
>
> Uncover the recorded value, $0.001$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{1000}-\left(\frac{1}{1000}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Closing speed δ (m/s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0.001$ | $0.001$ | $0.001$ |
> | $1/100$ | $0.001$ | $0.001$ |
> | $1/10$ | $0.001$ | $0.001$ |

[Original table and conditions](#research-extension-project-the-velocity-then-ask-whether-restitution-is-identifiable)

<!-- unit: inverted-spring-initial-state-sensitivity -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Gap Δ (s)** and the target is **Initial velocity error bound (m/s)**. At $\frac{1}{10}$ the recorded value is $0.020016664$. At $2$ it is $0.001313035$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{9}{19},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{42396791}{3800000000}.
> $$
>
> Uncover the recorded value, $0.002163953$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{2163953}{1000000000}-\left(\frac{42396791}{3800000000}\right)=-\frac{10679303}{1187500000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Gap Δ (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $0.020016664$ | $0.020016664$ |
> | $1$ | $42396791/3800000000$ | $0.002163953$ |
> | $2$ | $0.001313035$ | $0.001313035$ |

[Original table and conditions](#research-extension-observe-the-missing-velocity-without-overlooking-prediction-error)

<!-- unit: double-pendulum-lagrange-dynamics -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$\sigma$** and the target is **Initial energy / J**. At $\frac{1}{2}$ the recorded value is $\frac{43}{4}$. At $2$ it is $43$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{43}{2}.
> $$
>
> Uncover the recorded value, $\frac{43}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{43}{2}-\left(\frac{43}{2}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | $\sigma$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $43/4$ | $43/4$ |
> | $1$ | $43/2$ | $43/2$ |
> | $2$ | $43$ | $43$ |

[Original table and conditions](#research-extension-identify-the-mass-scale-with-physical-observations)

<!-- unit: polar-hamiltonian-legendre-map -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$\lambda$ / (kg s²/m²)** and the target is **$u(P)$ / (m/s)**. At $0$ the recorded value is $4.242641$. At $1$ it is $1.414214$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1131371}{400000}.
> $$
>
> Uncover the recorded value, $1.716023$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1716023}{1000000}-\left(\frac{1131371}{400000}\right)=-\frac{2224809}{2000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | $\lambda$ / (kg s²/m²) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $4.242641$ | $4.242641$ |
> | $1/2$ | $2.8284275$ | $1.716023$ |
> | $1$ | $1.414214$ | $1.414214$ |

[Original table and conditions](#research-extension-invert-the-nonlinear-momentum-before-differentiating)

<!-- unit: jones-polarization-waveplates-analyzers -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **s** and the target is **I\_C+**. At $\frac{1}{4}$ the recorded value is $0.984616617$. At $2$ it is $0.567667642$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{404710459}{437500000}.
> $$
>
> Uncover the recorded value, $0.941248451$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{941248451}{1000000000}-\left(\frac{404710459}{437500000}\right)=\frac{113371813}{7000000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | s | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $0.984616617$ | $0.984616617$ |
> | $1/2$ | $404710459/437500000$ | $0.941248451$ |
> | $2$ | $0.567667642$ | $0.567667642$ |

[Original table and conditions](#research-extension-unresolved-color-can-hide-pure-polarization)

<!-- unit: lorenz-gauge-source-initial-compatibility -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **tau** and the target is **front constraint energy**. At $0$ the recorded value is $0$. At $1$ it is $\frac{9}{5}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{9}{20}.
> $$
>
> Uncover the recorded value, $0.00175781$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{175781}{100000000}-\left(\frac{9}{20}\right)=-\frac{44824219}{100000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | tau | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/4$ | $9/20$ | $0.00175781$ |
> | $1$ | $9/5$ | $9/5$ |

[Original table and conditions](#research-extension-constraint-energy-and-boundary-influx)

<!-- unit: driven-wheel-rolling-sliding -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **μk** and the target is **Q (J) at t=1 s**. At $0$ the recorded value is $0$. At $\frac{1}{2}$ it is $\frac{1}{6}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{30}.
> $$
>
> Uncover the recorded value, $\frac{1}{6}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{6}-\left(\frac{1}{30}\right)=\frac{2}{15}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | μk | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/10$ | $1/30$ | $1/6$ |
> | $1/2$ | $1/6$ | $1/6$ |

[Original table and conditions](#research-extension-separate-the-slipping-mode-from-the-waiting-time-limit)

<!-- unit: nonlipschitz-newton-delayed-release -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **ε (√m)** and the target is **Analytic B upper bound (m)**. At $0.0001$ the recorded value is $1.050946$. At $\frac{1}{10}$ it is $3.790106$.

Draw a straight line between the two observations. What would it predict at the held-out input $0.001$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{111},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{59697083}{55500000}.
> $$
>
> Uncover the recorded value, $1.167739$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1167739}{1000000}-\left(\frac{59697083}{55500000}\right)=\frac{10224863}{111000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | ε (√m) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0.0001$ | $1.050946$ | $1.050946$ |
> | $0.001$ | $59697083/55500000$ | $1.167739$ |
> | $1/10$ | $3.790106$ | $3.790106$ |

[Original table and conditions](#research-extension-a-regularization-can-select-a-future-rather-than-reveal-one)

<!-- unit: time-gauge-hamiltonian-energy -->
<!-- holdout 0,2,4 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Winding $n$** and the target is **$E_n/\mathrm{J}$**. At $-2$ the recorded value is $2$. At $2$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=2.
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
> | Winding $n$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $2$ | $2$ |
> | $0$ | $2$ | $0$ |
> | $2$ | $2$ | $2$ |

[Original table and conditions](#research-extension-circle-winding-and-global-boundary-terms)

<!-- unit: stokes-coherency-polarization-tomography -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **delta (degrees)** and the target is **S3 standard-error gain / sigmaN**. At $1$ the recorded value is $114.58865$. At $90$ it is $1.41421356$.

Draw a straight line between the two observations. What would it predict at the held-out input $10$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{9}{89},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{229495498051}{2225000000}.
> $$
>
> Uncover the recorded value, $11.4303871$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{114303871}{10000000}-\left(\frac{229495498051}{2225000000}\right)=-\frac{408125773507}{4450000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | delta (degrees) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $114.58865$ | $114.58865$ |
> | $10$ | $229495498051/2225000000$ | $11.4303871$ |
> | $90$ | $1.41421356$ | $1.41421356$ |

[Original table and conditions](#research-extension-identifiable-does-not-mean-well-conditioned)

<!-- unit: rc-circuit-field-closure-approximation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t (s)** and the target is **V (V)**. At $0$ the recorded value is $1$. At $4$ it is $0.05999745$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{16},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{301199949}{320000000}.
> $$
>
> Uncover the recorded value, $0.62727759$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{62727759}{100000000}-\left(\frac{301199949}{320000000}\right)=-\frac{502355601}{1600000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | t (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/4$ | $0.941249840625$ | $0.62727759$ |
> | $4$ | $0.05999745$ | $0.05999745$ |

[Original table and conditions](#research-extension-passive-polarization-memory-and-initial-layers)

<!-- unit: poisson-observable-canonical-flow -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Time / s** and the target is **Naive $Q$ / m**. At $0$ the recorded value is $0$. At $2$ it is $1.098612$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{274653}{1000000}.
> $$
>
> Uncover the recorded value, $0.405465$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{81093}{200000}-\left(\frac{274653}{1000000}\right)=\frac{32703}{250000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Time / s | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/2$ | $0.274653$ | $0.405465$ |
> | $2$ | $1.098612$ | $1.098612$ |

[Original table and conditions](#research-extension-a-nonlinear-chart-can-preserve-energy-with-the-wrong-clock)

<!-- unit: paraxial-ray-matrices-thin-lens-imaging -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **cutoff R (m)** and the target is **omitted probability**. At $20$ the recorded value is $\frac{1}{2}$. At $160$ it is $\frac{1}{16}$.

Draw a straight line between the two observations. What would it predict at the held-out input $40$? Check whether that input is actually halfway between the endpoints.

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
> | cutoff R (m) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $20$ | $1/2$ | $1/2$ |
> | $40$ | $7/16$ | $1/4$ |
> | $160$ | $1/16$ | $1/16$ |

[Original table and conditions](#research-extension-finite-sensor-data-can-coexist-with-divergent-image-uncertainty)

<!-- unit: finite-area-coil-sensor-observability -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **q** and the target is **one-coil gain**. At $0$ the recorded value is $1$. At $4$ it is $0.03302166$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{151651083}{200000000}.
> $$
>
> Uncover the recorded value, $0.88010117$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{88010117}{100000000}-\left(\frac{151651083}{200000000}\right)=\frac{24369151}{200000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | q | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $0.758255415$ | $0.88010117$ |
> | $4$ | $0.03302166$ | $0.03302166$ |

[Original table and conditions](#research-extension-aperture-transfer-and-invisible-spatial-modes)

<!-- unit: transmission-line-lumped-limit-energy -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **bound on e\_B**. At $0$ the recorded value is $0.68147693$. At $4$ it is $0.00025346$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{8178737}{16000000}.
> $$
>
> Uncover the recorded value, $0.00893262$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{446631}{50000000}-\left(\frac{8178737}{16000000}\right)=-\frac{200895377}{400000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0.68147693$ | $0.68147693$ |
> | $1$ | $0.5111710625$ | $0.00893262$ |
> | $4$ | $0.00025346$ | $0.00025346$ |

[Original table and conditions](#research-extension-positive-modal-circuits-and-omitted-energy-bounds)

<!-- unit: compressible-flow-momentum-energy-balance -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Mach** and the target is **entropy change / cv**. At $1$ the recorded value is $0$. At $3$ it is $0.44547751$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{5}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{8},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{44547751}{800000000}.
> $$
>
> Uncover the recorded value, $0.00521109$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{521109}{100000000}-\left(\frac{44547751}{800000000}\right)=-\frac{40378879}{800000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Mach | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $0$ | $0$ |
> | $5/4$ | $0.05568468875$ | $0.00521109$ |
> | $3$ | $0.44547751$ | $0.44547751$ |

[Original table and conditions](#research-extension-conservative-jumps-and-entropy-admissibility)

<!-- unit: angular-momentum-poisson-algebra -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **$\dot L_z$ / (N m)** for two cases of **State**. The row “A” records $-1$, and “B” records $\frac{1}{7}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(-1\right)=-1,\qquad \operatorname{sgn}\!\left(\frac{1}{7}\right)=1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | State | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | A | $-1$ | $-1$ |
> | B | $1/7$ | $1$ |

[Original table and conditions](#research-extension-a-reduced-casimir-does-not-determine-full-dynamics)

<!-- unit: gaussian-beam-focusing-ray-wave-limit -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **epsilon / a** and the target is **relative L2 field distance**. At $\frac{1}{20}$ the recorded value is $0.129099445$. At $\frac{1}{2}$ it is $0.40824829$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{9606959}{60000000}.
> $$
>
> Uncover the recorded value, $0.182574186$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{91287093}{500000000}-\left(\frac{9606959}{60000000}\right)=\frac{4210913}{187500000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | epsilon / a | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/20$ | $0.129099445$ | $0.129099445$ |
> | $1/10$ | $9606959/60000000$ | $0.182574186$ |
> | $1/2$ | $0.40824829$ | $0.40824829$ |

[Original table and conditions](#research-extension-sharp-edges-change-which-beam-moments-exist)

<!-- unit: layered-medium-bloch-effective-limit -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Omega** and the target is **reflection amplitude contrast**. At $\frac{1}{20}$ the recorded value is $0.00330248$. At $\frac{2}{5}$ it is $0.1441147$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{8196479}{350000000}.
> $$
>
> Uncover the recorded value, $0.01285954$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{642977}{50000000}-\left(\frac{8196479}{350000000}\right)=-\frac{92391}{8750000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Omega | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/20$ | $0.00330248$ | $0.00330248$ |
> | $1/10$ | $8196479/350000000$ | $0.01285954$ |
> | $2/5$ | $0.1441147$ | $0.1441147$ |

[Original table and conditions](#research-extension-bulk-similarity-and-boundary-phase)

<!-- unit: cauchy-traction-stress-balance -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **delta (degrees)** and the target is **worst variance / nu squared**. At $5$ the recorded value is $12867.20641698$. At $60$ it is $0.66666667$.

Draw a straight line between the two observations. What would it predict at the held-out input $15$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{2}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1447577388577}{137500000}.
> $$
>
> Uncover the recorded value, $153.02820107$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{15302820107}{100000000}-\left(\frac{1447577388577}{137500000}\right)=-\frac{11412288087439}{1100000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | delta (degrees) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $5$ | $12867.20641698$ | $12867.20641698$ |
> | $15$ | $1447577388577/137500000$ | $153.02820107$ |
> | $60$ | $0.66666667$ | $0.66666667$ |

[Original table and conditions](#research-extension-stress-identification-from-directional-observations)

<!-- unit: linearized-euler-acoustic-characteristics -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **M** and the target is **Tc/L**. At $\frac{1}{10}$ the recorded value is $2.02020202$. At $\frac{9}{10}$ it is $10.52631579$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{3}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{331738437}{80000000}.
> $$
>
> Uncover the recorded value, $2.1978022$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{10989011}{5000000}-\left(\frac{331738437}{80000000}\right)=-\frac{155914261}{80000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | M | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $2.02020202$ | $2.02020202$ |
> | $3/10$ | $4.1467304625$ | $2.1978022$ |
> | $9/10$ | $10.52631579$ | $10.52631579$ |

[Original table and conditions](#research-extension-incoming-boundaries-and-a-norm-that-sees-contact)

<!-- unit: four-dimensional-symplectic-maps -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **f** for two cases of **Q1/ell**. The row “−log(2)” records $\frac{1}{2}$, and “$0$” records $1$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{2}\right)=1,\qquad \operatorname{sgn}\!\left(1\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Q1/ell | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | −log(2) | $1/2$ | $1$ |
> | $0$ | $1$ | $1$ |

[Original table and conditions](#research-extension-energy-and-volume-do-not-certify-a-poisson-tensor)

<!-- unit: coherent-fourier-pupil-spatial-filtering -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **reference phase (rad)** and the target is **intensity**. At $0$ the recorded value is $1.1798862$. At $4.71238898$ it is $0.144368731$.

Draw a straight line between the two observations. What would it predict at the held-out input $1.57079633$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{157079633}{471238898},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{393349568657798723}{471238898000000000}.
> $$
>
> Uncover the recorded value, $1.63563127$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{163563127}{100000000}-\left(\frac{393349568657798723}{471238898000000000}\right)=\frac{377423508551341737}{471238898000000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | reference phase (rad) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1.1798862$ | $1.1798862$ |
> | $1.57079633$ | $393349568657798723/471238898000000000$ | $1.63563127$ |
> | $4.71238898$ | $0.144368731$ | $0.144368731$ |

[Original table and conditions](#research-extension-recover-a-relative-pupil-phase-with-controlled-reference-probes)

<!-- unit: finite-deformation-small-strain-rotation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **alpha** and the target is **corner C11**. At $-\frac{1}{5}$ the recorded value is $0.67032005$. At $\frac{3}{10}$ it is $1.8221188$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{2}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{22620791}{20000000}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{22620791}{20000000}\right)=-\frac{2620791}{20000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | alpha | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1/5$ | $0.67032005$ | $0.67032005$ |
> | $0$ | $1.13103955$ | $1$ |
> | $3/10$ | $1.8221188$ | $1.8221188$ |

[Original table and conditions](#research-extension-compatible-metrics-and-global-map-checks)

<!-- unit: lagrangian-momentum-graphs -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Encircling radius** and the target is **Contractible loop / (J s)**. At $\frac{1}{2}$ the recorded value is $0$. At $2$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | Encircling radius | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $0$ | $0$ |
> | $1$ | $0$ | $0$ |
> | $2$ | $0$ | $0$ |

[Original table and conditions](#research-extension-a-closed-momentum-field-without-a-global-action)

<!-- unit: incoherent-psf-otf-image-formation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t=nu/fc** and the target is **second H\_3**. At $\frac{1}{4}$ the recorded value is $0.644551038$. At $1$ it is $0.0235200013$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{13126220773}{30000000000}.
> $$
>
> Uncover the recorded value, $0.259357732$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{64839433}{250000000}-\left(\frac{13126220773}{30000000000}\right)=-\frac{5345488813}{30000000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | t=nu/fc | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $0.644551038$ | $0.644551038$ |
> | $1/2$ | $13126220773/30000000000$ | $0.259357732$ |
> | $1$ | $0.0235200013$ | $0.0235200013$ |

[Original table and conditions](#research-extension-identical-incoherent-images-can-hide-opposite-pupil-phases)

<!-- unit: taylor-green-navier-stokes-viscous-decay -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **R** and the target is **bound rate**. At $\frac{1}{2}$ the recorded value is $-1$. At $20$ it is $38$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{39},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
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
> | R | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $-1$ | $-1$ |
> | $1$ | $0$ | $0$ |
> | $20$ | $38$ | $38$ |

[Original table and conditions](#research-extension-base-flow-decay-and-prediction-error-growth)

<!-- unit: noether-point-symmetry-defects -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **x/ell** and the target is **rank of B**. At $0$ the recorded value is $1$. At $1$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{100}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{100},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{101}{100}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{101}{100}\right)=\frac{99}{100}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | x/ell | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/100$ | $101/100$ | $2$ |
> | $1$ | $2$ | $2$ |

[Original table and conditions](#research-extension-which-residual-directions-do-conserved-charges-observe)

<!-- unit: pixel-aperture-sampling-aliasing -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **shift / pitch** and the target is **Re b\_shift**. At $\frac{1}{20}$ the recorded value is $0.333061166$. At $\frac{1}{2}$ it is $0.107359211$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{307983171}{1000000000}.
> $$
>
> Uncover the recorded value, $0.282756336$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{17672271}{62500000}-\left(\frac{307983171}{1000000000}\right)=-\frac{5045367}{200000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | shift / pitch | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/20$ | $0.333061166$ | $0.333061166$ |
> | $1/10$ | $0.307983171$ | $0.282756336$ |
> | $1/2$ | $0.107359211$ | $0.107359211$ |

[Original table and conditions](#research-extension-two-shifted-grids-resolve-only-a-declared-alias-family)

<!-- unit: fourier-heat-diffusion-mode-budget -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **z** and the target is **a**. At $0$ the recorded value is $\frac{1}{5}$. At $2$ it is $0.02706706$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{31353353}{200000000}.
> $$
>
> Uncover the recorded value, $0.12130613$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{12130613}{100000000}-\left(\frac{31353353}{200000000}\right)=-\frac{7092127}{200000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | z | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/5$ | $1/5$ |
> | $1/2$ | $0.156766765$ | $0.12130613$ |
> | $2$ | $0.02706706$ | $0.02706706$ |

[Original table and conditions](#research-extension-conserved-heat-and-increasing-entropy)

<!-- unit: noether-boost-time-boundaries -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t (s)** and the target is **ordinary Qb (Js)**. At $0$ the recorded value is $-1$. At $2$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{1}{2}.
> $$
>
> Uncover the recorded value, $-\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-\frac{1}{2}-\left(-\frac{1}{2}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | t (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $-1$ | $-1$ |
> | $1/2$ | $-1/2$ | $-1/2$ |
> | $2$ | $1$ | $1$ |

[Original table and conditions](#research-extension-the-same-free-equations-can-have-different-boost-charges)

<!-- unit: routh-cyclic-momentum-reduction -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t (s)** and the target is **py (kg m/s)**. At $0$ the recorded value is $1$. At $2$ it is $0.447214$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1723607}{2000000}.
> $$
>
> Uncover the recorded value, $0.894427$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{894427}{1000000}-\left(\frac{1723607}{2000000}\right)=\frac{65247}{2000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | t (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $0.8618035$ | $0.894427$ |
> | $2$ | $0.447214$ | $0.447214$ |

[Original table and conditions](#research-extension-cyclic-coordinates-can-exchange-momentum-through-a-velocity-constraint)

<!-- unit: photon-counting-exposure-sensor-noise -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **mean lambda** and the target is **upper-rail probability**. At $\frac{1}{2}$ the recorded value is $0.014387678$. At $10$ it is $0.997230604$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{19},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{161094733}{950000000}.
> $$
>
> Uncover the recorded value, $0.323323584$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5051931}{15625000}-\left(\frac{161094733}{950000000}\right)=\frac{730313359}{4750000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | mean lambda | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $0.014387678$ | $0.014387678$ |
> | $2$ | $161094733/950000000$ | $0.323323584$ |
> | $10$ | $0.997230604$ | $0.997230604$ |

[Original table and conditions](#research-extension-saturation-reduces-information-even-when-variance-shrinks)

<!-- unit: gaussian-fick-diffusion-spreading -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t** and the target is **variance**. At $0$ the recorded value is $1$. At $9$ it is $10$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=2.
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
> | t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $2$ | $2$ |
> | $9$ | $10$ | $10$ |

[Original table and conditions](#research-extension-diffusion-can-hide-a-persistent-spatial-error)

<!-- unit: circle-dirac-constraint-geometry -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t (s)** and the target is **R (m)**. At $0$ the recorded value is $1$. At $2$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{4}.
> $$
>
> Uncover the recorded value, $\frac{5}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5}{4}-\left(\frac{5}{4}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | t (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $5/4$ | $5/4$ |
> | $2$ | $2$ | $2$ |

[Original table and conditions](#research-extension-a-moving-constraint-changes-the-total-time-derivative)

<!-- unit: uniform-force-hamilton-jacobi-family -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **PDE residual (J)**. At $0$ the recorded value is $0.405285$. At $16$ it is $0.000096$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{16},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{6079371}{16000000}.
> $$
>
> Uncover the recorded value, $0.016211$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{16211}{1000000}-\left(\frac{6079371}{16000000}\right)=-\frac{1163999}{3200000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0.405285$ | $0.405285$ |
> | $1$ | $0.3799606875$ | $0.016211$ |
> | $16$ | $0.000096$ | $0.000096$ |

[Original table and conditions](#research-extension-a-small-pde-residual-need-not-give-a-small-force-residual)

<!-- unit: reversible-reaction-advection-diffusion-budget -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t** and the target is **A at -1**. At $0$ the recorded value is $0.99966465$. At $1$ it is $0.56170352$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{10},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{955868537}{1000000000}.
> $$
>
> Uncover the recorded value, $0.90853826$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{45426913}{50000000}-\left(\frac{955868537}{1000000000}\right)=-\frac{47330277}{1000000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0.99966465$ | $0.99966465$ |
> | $1/10$ | $0.955868537$ | $0.90853826$ |
> | $1$ | $0.56170352$ | $0.56170352$ |

[Original table and conditions](#research-extension-spatial-composition-and-conditional-information)

<!-- unit: oscillator-hamilton-jacobi-caustic-atlas -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t (s)** and the target is **V(0,t) (Js)**. At $\frac{1}{2}$ the recorded value is $0$. At $2$ it is $-\frac{1}{16}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{1}{48}.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(-\frac{1}{48}\right)=\frac{1}{48}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | t (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $0$ | $0$ |
> | $1$ | $-1/48$ | $0$ |
> | $2$ | $-1/16$ | $-1/16$ |

[Original table and conditions](#research-extension-a-folded-phase-graph-and-a-selected-value-function-are-different-objects)

<!-- unit: fisher-kpp-reaction-diffusion-front -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **relative speed** and the target is **L**. At $0$ the recorded value is $2.22144147$. At $\frac{9}{5}$ it is $5.09633625$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{5}{18},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{453003503}{150000000}.
> $$
>
> Uncover the recorded value, $2.29429488$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{14339343}{6250000}-\left(\frac{453003503}{150000000}\right)=-\frac{108859271}{150000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | relative speed | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $2.22144147$ | $2.22144147$ |
> | $1/2$ | $453003503/150000000$ | $2.29429488$ |
> | $9/5$ | $5.09633625$ | $5.09633625$ |

[Original table and conditions](#research-extension-upper-and-lower-comparisons-for-spreading)

<!-- unit: kelvin-voigt-maxwell-memory-dissipation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **frequency ratio** and the target is **KV loss**. At $\frac{1}{4}$ the recorded value is $\frac{1}{4}$. At $2$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{2}.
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
> | frequency ratio | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $1/4$ | $1/4$ |
> | $1/2$ | $1/2$ | $1/2$ |
> | $2$ | $2$ | $2$ |

[Original table and conditions](#research-extension-identical-frequency-data-and-different-internal-laws)

<!-- unit: quartic-discrete-action-splitting -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **h (s)** and the target is **energy-error bound (J)**. At $\frac{1}{40}$ the recorded value is $0.000078125$. At $\frac{1}{5}$ it is $0.005$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{20}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{1280}.
> $$
>
> Uncover the recorded value, $0.0003125$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{3200}-\left(\frac{1}{1280}\right)=-\frac{3}{6400}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | h (s) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/40$ | $0.000078125$ | $0.000078125$ |
> | $1/20$ | $0.00078125$ | $0.0003125$ |
> | $1/5$ | $0.005$ | $0.005$ |

[Original table and conditions](#research-extension-an-exact-invariant-does-not-give-uniform-phase-accuracy)

<!-- unit: neo-hookean-uniaxial-constitutive-objectivity -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **gamma** and the target is **base W/mu**. At $\frac{1}{4}$ the recorded value is $\frac{1}{32}$. At $\frac{3}{2}$ it is $\frac{9}{8}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{4}.
> $$
>
> Uncover the recorded value, $\frac{1}{8}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{8}-\left(\frac{1}{4}\right)=-\frac{1}{8}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | gamma | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $1/32$ | $1/32$ |
> | $1/2$ | $1/4$ | $1/8$ |
> | $3/2$ | $9/8$ | $9/8$ |

[Original table and conditions](#research-extension-an-energy-term-invisible-to-all-uniaxial-data)

<!-- unit: advection-diffusion-peclet-boundary-layer -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **x/L** and the target is **exact**. At $\frac{1}{4}$ the recorded value is $0.00050771$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{50050771}{150000000}.
> $$
>
> Uncover the recorded value, $0.00669285$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{133857}{20000000}-\left(\frac{50050771}{150000000}\right)=-\frac{98093687}{300000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | x/L | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $0.00050771$ | $0.00050771$ |
> | $1/2$ | $50050771/150000000$ | $0.00669285$ |
> | $1$ | $1$ | $1$ |

[Original table and conditions](#research-extension-physical-and-grid-peclet-numbers)

<!-- unit: circle-rattle-projection-phase -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **initial angle (rad)** and the target is **elapsed h (s)**. At $1.645811$ the recorded value is $4.495782$. At $4.637374$ it is $1.504218$.

Draw a straight line between the two observations. What would it predict at the held-out input $3.141593$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1495782}{2991563},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{4487343752109}{1495781500000}.
> $$
>
> Uncover the recorded value, $3$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=3-\left(\frac{4487343752109}{1495781500000}\right)=\frac{747891}{1495781500000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | initial angle (rad) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1.645811$ | $4.495782$ | $4.495782$ |
> | $3.141593$ | $4487343752109/1495781500000$ | $3$ |
> | $4.637374$ | $1.504218$ | $1.504218$ |

[Original table and conditions](#research-extension-state-dependent-observation-times-change-the-phase-map-test)

<!-- unit: reaction-diffusion-damkohler-penetration -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Bi** and the target is **rate**. At $\frac{1}{10}$ the recorded value is $0.09506917$. At $100$ it is $1.89158437$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{111},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{411639769}{3700000000}.
> $$
>
> Uncover the recorded value, $0.65847638$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{32923819}{50000000}-\left(\frac{411639769}{3700000000}\right)=\frac{2024722837}{3700000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Bi | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $0.09506917$ | $0.09506917$ |
> | $1$ | $411639769/3700000000$ | $0.65847638$ |
> | $100$ | $1.89158437$ | $1.89158437$ |

[Original table and conditions](#research-extension-external-supply-and-an-additional-biot-number)

<!-- unit: thermoelastic-mode-reciprocal-energy-exchange -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t** and the target is **y1/Ystar**. At $0$ the recorded value is $0$. At $2$ it is $0.97568156$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{24392039}{100000000}.
> $$
>
> Uncover the recorded value, $0.1198777$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1198777}{10000000}-\left(\frac{24392039}{100000000}\right)=-\frac{12404269}{100000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/2$ | $0.24392039$ | $0.1198777$ |
> | $2$ | $0.97568156$ | $0.97568156$ |

[Original table and conditions](#research-extension-dissipation-invariant-motions-and-relaxation)

<!-- unit: thermoelectric-bar-seebeck-peltier-joule-balance -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **m** and the target is **I**. At $\frac{1}{2}$ the recorded value is $20$. At $10$ it is $2.72727273$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{19},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{36272727273}{1900000000}.
> $$
>
> Uncover the recorded value, $15$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=15-\left(\frac{36272727273}{1900000000}\right)=-\frac{7772727273}{1900000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | m | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $20$ | $20$ |
> | $1$ | $36272727273/1900000000$ | $15$ |
> | $10$ | $2.72727273$ | $2.72727273$ |

[Original table and conditions](#research-extension-load-matching-and-the-objective-of-a-generator)

<!-- unit: reynolds-ensemble-stress-closure-defect -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **mu** and the target is **Dmean**. At $0$ the recorded value is $0$. At $\frac{1}{10}$ it is $1.66881402$.

Draw a straight line between the two observations. What would it predict at the held-out input $0.001$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{100},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{83440701}{5000000000}.
> $$
>
> Uncover the recorded value, $0.01668814$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{834407}{50000000}-\left(\frac{83440701}{5000000000}\right)=-\frac{1}{5000000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | mu | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $0.001$ | $0.0166881402$ | $0.01668814$ |
> | $1/10$ | $1.66881402$ | $1.66881402$ |

[Original table and conditions](#research-extension-close-the-actual-fluctuation-forcing-work-budget)

<!-- unit: gaussian-filtered-burgers-subgrid-transfer -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **q** and the target is **coarse mean**. At $\frac{1}{4}$ the recorded value is $0.00439434$. At $1$ it is $0.05779839$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2219569}{100000000}.
> $$
>
> Uncover the recorded value, $0.01752924$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{438231}{25000000}-\left(\frac{2219569}{100000000}\right)=-\frac{93329}{20000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | q | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $0.00439434$ | $0.00439434$ |
> | $1/2$ | $0.02219569$ | $0.01752924$ |
> | $1$ | $0.05779839$ | $0.05779839$ |

[Original table and conditions](#research-extension-nested-gaussian-filters-and-a-transfer-counterexample)

<!-- unit: nonuniform-volume-shared-flux-mass-norm -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **dt** and the target is **minimum**. At $\frac{1}{10}$ the recorded value is $\frac{1}{10}$. At $0.66666667$ it is $-0.33333333$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{40000000}{56666667},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{23333333}{113333334}.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(-\frac{23333333}{113333334}\right)=\frac{23333333}{113333334}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | dt | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $1/10$ | $1/10$ |
> | $1/2$ | $-23333333/113333334$ | $0$ |
> | $0.66666667$ | $-0.33333333$ | $-0.33333333$ |

[Original table and conditions](#research-extension-physical-volumes-stochastic-averaging-and-convex-entropy)

<!-- unit: godunov-burgers-conservative-shock-entropy -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Left state** and the target is **Shock speed**. At $1$ the recorded value is $\frac{1}{2}$. At $4$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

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
> | Left state | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1/2$ |
> | $2$ | $1$ | $1$ |
> | $4$ | $2$ | $2$ |

[Original equation and plot](#worked-example)
