<!-- unit: regularization -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Penalty** and the target is **Optimal coefficient**. At $0$ the recorded value is $4$. At $3$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | Penalty | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $4$ | $4$ |
> | $1$ | $3$ | $2$ |
> | $3$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: differential-equations -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Doubling periods** and the target is **Amount relative to initial**. At $0$ the recorded value is $1$. At $3$ it is $8$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | Doubling periods | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $10/3$ | $2$ |
> | $3$ | $8$ | $8$ |

[Original equation and plot](#worked-example)

<!-- unit: sat-independent-set-reduction -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Clauses** and the target is **Vertices**. At $1$ the recorded value is $3$. At $3$ it is $9$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=6.
> $$
>
> Uncover the recorded value, $6$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=6-\left(6\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Clauses | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $3$ | $3$ |
> | $2$ | $6$ | $6$ |
> | $3$ | $9$ | $9$ |

[Original equation and plot](#worked-example)

<!-- unit: stochastic-optimization -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Positive fraction** and the target is **Batch gradient**. At $0$ the recorded value is $-1$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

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
> | Positive fraction | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $-1$ | $-1$ |
> | $1/4$ | $-1/2$ | $-1/2$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: comparison-sorting-lower-bounds -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **Insertion mean comparisons under uniform permutations**. At $3$ the recorded value is $\frac{8}{3}$. At $5$ it is $\frac{463}{60}$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{623}{120}.
> $$
>
> Uncover the recorded value, $\frac{59}{12}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{59}{12}-\left(\frac{623}{120}\right)=-\frac{11}{40}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $3$ | $8/3$ | $8/3$ |
> | $4$ | $623/120$ | $59/12$ |
> | $5$ | $463/60$ | $463/60$ |

[Original table and conditions](#average-lower-bounds-and-the-order-of-quantifiers)

<!-- unit: convex-sets-jensen -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **(p−q)·(x−q)** for two cases of **Triangle vertex x**. The row “(0,0)” records $-1$, and “(0,1)” records $-\frac{1}{2}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(-1\right)=-1,\qquad \operatorname{sgn}\!\left(-\frac{1}{2}\right)=-1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Triangle vertex x | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (0,0) | $-1$ | $-1$ |
> | (0,1) | $-1/2$ | $-1$ |

[Original table and conditions](#epigraphs-and-separation-turn-pictures-into-certificates)

<!-- unit: random-cuts-matching-approximation -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Edges** and the target is **Expected cut size**. At $2$ the recorded value is $1$. At $6$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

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
> | Edges | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1$ | $1$ |
> | $4$ | $2$ | $2$ |
> | $6$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: subgradient-support-lines -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **Query x**. At $1$ the recorded value is $1$. At $16$ it is $0.00390625$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{205}{256}.
> $$
>
> Uncover the recorded value, $\frac{1}{16}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{16}-\left(\frac{205}{256}\right)=-\frac{189}{256}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $4$ | $0.80078125$ | $1/16$ |
> | $16$ | $0.00390625$ | $0.00390625$ |

[Original table and conditions](#fenchel-equality-and-the-qualification-behind-a-sum-rule)

<!-- unit: constrained-first-order-optimality -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Target** and the target is **Optimum**. At $-2$ the recorded value is $0$. At $2$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $-1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{2}.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(\frac{1}{2}\right)=-\frac{1}{2}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Target | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $0$ | $0$ |
> | $-1$ | $1/2$ | $0$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: lagrangian-kkt-multipliers -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **b, with a=2** and the target is **λ\***. At $1$ the recorded value is $1$. At $3$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{2}.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(\frac{1}{2}\right)=-\frac{1}{2}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | b, with a=2 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $1/2$ | $0$ |
> | $3$ | $0$ | $0$ |

[Original table and conditions](#multipliers-describe-a-value-function-slope-with-units)

<!-- unit: proximal-operators-moreau -->
<!-- holdout 0,2,4 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **y, with λ=4/5 and η=3/4** and the target is **Primal prox p**. At $-2$ the recorded value is $-\frac{7}{5}$. At $2$ it is $\frac{7}{5}$.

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
> | y, with λ=4/5 and η=3/4 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $-7/5$ | $-7/5$ |
> | $0$ | $0$ | $0$ |
> | $2$ | $7/5$ | $7/5$ |

[Original table and conditions](#moreau-decomposition-connects-a-primal-step-and-a-dual-projection)

<!-- unit: distributed-gossip-communication -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Directed messages per round** for two cases of **Topology**. The row “Ring” records $12$, and “Complete” records $30$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(12\right)=1,\qquad \operatorname{sgn}\!\left(30\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Topology | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Ring | $12$ | $1$ |
> | Complete | $30$ | $1$ |

[Original table and conditions](#spectral-contraction-requires-the-right-invariant-average)

<!-- unit: duality-slater-counterexamples -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Value at zero** for two cases of **Perturbation model**. The row “x²≤u, minimize x” records $0$, and “x²/y≤u, minimize exp(−x)” records $1$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(0\right)=0,\qquad \operatorname{sgn}\!\left(1\right)=1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Perturbation model | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | x²≤u, minimize x | $0$ | $0$ |
> | x²/y≤u, minimize exp(−x) | $1$ | $1$ |

[Original table and conditions](#perturbation-geometry-explains-both-failures)

<!-- unit: lasso-ridge-regularization -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Threshold** and the target is **Coefficient**. At $0$ the recorded value is $3$. At $4$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{9}{4}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{9}{4}\right)=-\frac{1}{4}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Threshold | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $3$ | $3$ |
> | $1$ | $9/4$ | $2$ |
> | $4$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: fourier-spectral-differentiation -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **E′** for two cases of **Semidiscrete right-hand side**. The row “−uDu” records $9$, and “−D(u²)/2” records $-\frac{9}{2}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(9\right)=1,\qquad \operatorname{sgn}\!\left(-\frac{9}{2}\right)=-1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Semidiscrete right-hand side | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | −uDu | $9$ | $1$ |
> | −D(u²)/2 | $-9/2$ | $-1$ |

[Original table and conditions](#skew-differentiation-does-not-supply-a-discrete-chain-rule)

<!-- unit: linear-quadratic-semidefinite-programs -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Objective minus dual value** for two cases of **Query (a,b)**. The row “(0,0)” records $2$, and “(-3/5,-4/5)” records $0$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(2\right)=1,\qquad \operatorname{sgn}\!\left(0\right)=0.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Query (a,b) | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (0,0) | $2$ | $1$ |
> | (-3/5,-4/5) | $0$ | $0$ |

[Original table and conditions](#derive-a-conic-dual-and-its-complementarity-certificate)

<!-- unit: primal-dual-gap-certificates -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Inner point z** and the target is **L(z,1)**. At $0$ the recorded value is $1$. At $2$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | Inner point z | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $1$ | $1/2$ |
> | $2$ | $1$ | $1$ |

[Original table and conditions](#an-approximate-lagrangian-minimizer-is-not-itself-a-lower-bound)

<!-- unit: bernoulli-fisher-coordinates -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **Variance**. At $1$ the recorded value is $\frac{4}{25}$. At $10$ it is $0.016$.

Draw a straight line between the two observations. What would it predict at the held-out input $5$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{4}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{12}{125}.
> $$
>
> Uncover the recorded value, $0.032$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{4}{125}-\left(\frac{12}{125}\right)=-\frac{8}{125}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $4/25$ | $4/25$ |
> | $5$ | $0.096$ | $0.032$ |
> | $10$ | $0.016$ | $0.016$ |

[Original table and conditions](#from-model-information-to-an-estimation-lower-bound)

<!-- unit: residual-flow-cut-certificates -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Gap** for two cases of **Stage**. The row “Initial” records $2$, and “First forced path” records $1$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(2\right)=1,\qquad \operatorname{sgn}\!\left(1\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Stage | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Initial | $2$ | $1$ |
> | First forced path | $1$ | $1$ |

[Original table and conditions](#a-primaldual-gap-remains-useful-before-the-algorithm-finishes)

<!-- unit: barrier-central-path-newton -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Newton decrement δN** and the target is **Damping α**. At $\frac{1}{10}$ the recorded value is $\frac{10}{11}$. At $10$ it is $\frac{1}{11}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{101}{121}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{101}{121}\right)=-\frac{81}{242}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Newton decrement δN | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $10/11$ | $10/11$ |
> | $1$ | $101/121$ | $1/2$ |
> | $10$ | $1/11$ | $1/11$ |

[Original table and conditions](#why-the-central-gap-is-mt-and-a-newton-step-can-be-damped)

<!-- unit: finite-sum-gd-sgd -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Update count k, σ=1** and the target is **MSE with ηₖ=1/k**. At $1$ the recorded value is $\frac{5}{2}$. At $64$ it is $0.0390625$.

Draw a straight line between the two observations. What would it predict at the held-out input $16$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{5}{21},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{245}{128}.
> $$
>
> Uncover the recorded value, $\frac{5}{32}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5}{32}-\left(\frac{245}{128}\right)=-\frac{225}{128}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Update count k, σ=1 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $5/2$ | $5/2$ |
> | $16$ | $1.9140625$ | $5/32$ |
> | $64$ | $0.0390625$ | $0.0390625$ |

[Original table and conditions](#a-decreasing-schedule-changes-the-stochastic-limit)

<!-- unit: natural-gradient-coordinate-steps -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **d** and the target is **Probability velocity**. At $0$ the recorded value is $\frac{3}{5}$. At $1$ it is $\frac{15}{29}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{10},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{429}{725}.
> $$
>
> Uncover the recorded value, $\frac{75}{127}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{75}{127}-\left(\frac{429}{725}\right)=-\frac{108}{92075}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | d | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $3/5$ | $3/5$ |
> | $1/10$ | $429/725$ | $75/127$ |
> | $1$ | $15/29$ | $15/29$ |

[Original table and conditions](#why-adding-the-same-identity-damping-breaks-tangent-invariance)

<!-- unit: smoothness-learning-rate -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Learning rate** and the target is **New position**. At $0$ the recorded value is $1$. At $1$ it is $-1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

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
> | Learning rate | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/4$ | $1/2$ | $1/2$ |
> | $1$ | $-1$ | $-1$ |

[Original equation and plot](#worked-example)

<!-- unit: minibatch-gradient-noise -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Two-step variance** for two cases of **Scheme, η=1/5 and σ=1**. The row “One reshuffled epoch” records $\frac{1}{375}$, and “Independent size-two batches” records $\frac{41}{375}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{375}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{41}{375}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Scheme, η=1/5 and σ=1 | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | One reshuffled epoch | $1/375$ | $1$ |
> | Independent size-two batches | $41/375$ | $1$ |

[Original table and conditions](#an-epoch-couples-batches-even-when-each-marginal-is-unbiased)

<!-- unit: entropic-mirror-simplex -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **T** and the target is **Average regret bound**. At $4$ the recorded value is $0.448531$. At $64$ it is $0.112133$.

Draw a straight line between the two observations. What would it predict at the held-out input $16$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1906257}{5000000}.
> $$
>
> Uncover the recorded value, $0.224265$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{44853}{200000}-\left(\frac{1906257}{5000000}\right)=-\frac{196233}{1250000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | T | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $4$ | $0.448531$ | $0.448531$ |
> | $16$ | $0.3812514$ | $0.224265$ |
> | $64$ | $0.112133$ | $0.112133$ |

[Original table and conditions](#a-finite-time-guarantee-for-changing-bounded-costs)

<!-- unit: binary-floating-rounding -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **d** and the target is **Absolute error**. At $0.0078125$ the recorded value is $0.0078125$. At $\frac{1}{8}$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{32}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{160}.
> $$
>
> Uncover the recorded value, $\frac{1}{32}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{32}-\left(\frac{1}{160}\right)=\frac{1}{40}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | d | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0.0078125$ | $0.0078125$ | $0.0078125$ |
> | $1/32$ | $0.00625$ | $1/32$ |
> | $1/8$ | $0$ | $0$ |

[Original table and conditions](#from-one-rounding-to-a-sums-condition-number)

<!-- unit: momentum-adaptive-updates -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Retention** and the target is **Accumulator**. At $0$ the recorded value is $1$. At $\frac{3}{4}$ it is $\frac{5}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{2}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=2.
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
> | Retention | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $2$ | $2$ |
> | $3/4$ | $5/2$ | $5/2$ |

[Original equation and plot](#worked-example)

<!-- unit: saddles-flat-plateaus -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Displacement** and the target is **Objective**. At $-2$ the recorded value is $-4$. At $1$ it is $-1$.

Draw a straight line between the two observations. What would it predict at the held-out input $-1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=-3.
> $$
>
> Uncover the recorded value, $-1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-1-\left(-3\right)=2.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Displacement | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $-4$ | $-4$ |
> | $-1$ | $-3$ | $-1$ |
> | $1$ | $-1$ | $-1$ |

[Original equation and plot](#worked-example)

<!-- unit: variance-reduced-gradients -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Inner steps m, with these constants** and the target is **Bound ρ**. At $16$ the recorded value is $\frac{7}{5}$. At $64$ it is $\frac{3}{5}$.

Draw a straight line between the two observations. What would it predict at the held-out input $32$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{17}{15}.
> $$
>
> Uncover the recorded value, $\frac{13}{15}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{13}{15}-\left(\frac{17}{15}\right)=-\frac{4}{15}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Inner steps m, with these constants | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $16$ | $7/5$ | $7/5$ |
> | $32$ | $17/15$ | $13/15$ |
> | $64$ | $3/5$ | $3/5$ |

[Original table and conditions](#from-a-control-variate-to-an-epoch-contraction-bound)

<!-- unit: bregman-generator-geometry -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Comparison point** and the target is **Divergence**. At $0$ the recorded value is $\frac{1}{2}$. At $3$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | Comparison point | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/2$ | $1/2$ |
> | $1$ | $1$ | $0$ |
> | $3$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: autodiff-jvp-vjp -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Tangent direction** and the target is **JVP**. At $-1$ the recorded value is $-6$. At $2$ it is $12$.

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
> | Tangent direction | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-6$ | $-6$ |
> | $0$ | $0$ | $0$ |
> | $2$ | $12$ | $12$ |

[Original equation and plot](#worked-example)

<!-- unit: search-asymptotic-costs -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **Charged sort bound B**. At $8$ the recorded value is $17$. At $1024$ it is $9217$.

Draw a straight line between the two observations. What would it predict at the held-out input $64$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{7}{127},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{66559}{127}.
> $$
>
> Uncover the recorded value, $321$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=321-\left(\frac{66559}{127}\right)=-\frac{25792}{127}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $8$ | $17$ | $17$ |
> | $64$ | $66559/127$ | $321$ |
> | $1024$ | $9217$ | $9217$ |

[Original table and conditions](#include-preprocessing-and-state-which-lower-bound-applies)

<!-- unit: distributed-local-drift -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Local steps** and the target is **Worker separation**. At $0$ the recorded value is $0$. At $3$ it is $6$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | Local steps | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $2$ | $2$ |
> | $3$ | $6$ | $6$ |

[Original equation and plot](#worked-example)

<!-- unit: bilevel-unrolled-hypergradients -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **K at λ=1,η=1/2** and the target is **State wK**. At $0$ the recorded value is $0$. At $2$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{2}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{1}{2}\right)=\frac{1}{2}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | K at λ=1,η=1/2 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $1/2$ | $1$ |
> | $2$ | $1$ | $1$ |

[Original table and conditions](#state-agreement-does-not-imply-derivative-agreement)

<!-- unit: circle-riemannian-descent -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Gradient norm** for two cases of **θ**. The row “$0$” records $0$, and “π/2” records $1$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(0\right)=0,\qquad \operatorname{sgn}\!\left(1\right)=1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | θ | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | π/2 | $1$ | $1$ |

[Original table and conditions](#prove-decrease-for-a-finite-geometric-step)

<!-- unit: finite-difference-gradient-check -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Wrong dot v** for two cases of **v**. The row “(1,0)” records $1$, and “(0,1)” records $3$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(1\right)=1,\qquad \operatorname{sgn}\!\left(3\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | v | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (1,0) | $1$ | $1$ |
> | (0,1) | $3$ | $1$ |

[Original table and conditions](#bound-the-checker-and-test-more-than-one-direction)

<!-- unit: computation-memory-checkpointing -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **L** and the target is **Stored vectors**. At $4$ the recorded value is $6$. At $32$ it is $14$.

Draw a straight line between the two observations. What would it predict at the held-out input $16$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{66}{7}.
> $$
>
> Uncover the recorded value, $10$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=10-\left(\frac{66}{7}\right)=\frac{4}{7}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | L | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $4$ | $6$ | $6$ |
> | $16$ | $66/7$ | $10$ |
> | $32$ | $14$ | $14$ |

[Original table and conditions](#optimize-a-schedule-without-changing-the-function-being-differentiated)

<!-- unit: matrix-chain-dynamic-programming -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Inner size** and the target is **Multiplications**. At $1$ the recorded value is $10$. At $3$ it is $30$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=20.
> $$
>
> Uncover the recorded value, $20$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=20-\left(20\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Inner size | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $10$ | $10$ |
> | $2$ | $20$ | $20$ |
> | $3$ | $30$ | $30$ |

[Original equation and plot](#worked-example)

<!-- unit: implicit-solution-sensitivity -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Equilibrium** and the target is **Input sensitivity**. At $\frac{1}{2}$ the recorded value is $1$. At $2$ it is $\frac{1}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{4}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{3}{4}\right)=-\frac{1}{4}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Equilibrium | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $1$ | $1$ |
> | $1$ | $3/4$ | $1/2$ |
> | $2$ | $1/4$ | $1/4$ |

[Original equation and plot](#worked-example)

<!-- unit: binary-knapsack-integer-relaxation -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Capacity** and the target is **Integer optimum**. At $1$ the recorded value is $0$. At $4$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{2}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{8}{3}.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(\frac{8}{3}\right)=\frac{4}{3}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Capacity | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $0$ | $0$ |
> | $3$ | $8/3$ | $4$ |
> | $4$ | $4$ | $4$ |

[Original table and conditions](#research-extension-certify-the-relaxation-without-trusting-its-solver)

<!-- unit: convergence-stationarity-limits -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Objective error** for two cases of **c at physical x=1**. The row “$1$” records $\frac{1}{2}$, and “1,000” records $\frac{1}{2}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{2}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{1}{2}\right)=1.
> $$
>
> Even the original readings coincide. Distinguishing these conditions requires another observable or feature.
>
> | c at physical x=1 | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1$ |
> | 1,000 | $1/2$ | $1$ |

[Original table and conditions](#a-gradient-tolerance-depends-on-coordinates-and-units)

<!-- unit: implicit-adjoint-objectives -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **ε** and the target is **Bound**. At $0$ the recorded value is $0$. At $\frac{1}{10}$ it is $0.305$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{100}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{10},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{61}{2000}.
> $$
>
> Uncover the recorded value, $0.0278$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{139}{5000}-\left(\frac{61}{2000}\right)=-\frac{27}{10000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | ε | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/100$ | $0.0305$ | $0.0278$ |
> | $1/10$ | $0.305$ | $0.305$ |

[Original table and conditions](#include-state-error-in-the-hypergradient-certificate)

<!-- unit: conditioning-backward-error -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **τ** and the target is **Bound**. At $\frac{1}{10}$ the recorded value is $\frac{1}{9}$. At $\frac{9}{10}$ it is $9$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{41}{9}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{41}{9}\right)=-\frac{32}{9}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | τ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $1/9$ | $1/9$ |
> | $1/2$ | $41/9$ | $1$ |
> | $9/10$ | $9$ | $9$ |

[Original table and conditions](#include-matrix-perturbations-before-applying-a-forward-bound)

<!-- unit: bipartite-matching-cover-flow -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Maximum deficit** for two cases of **Neighbor masks**. The row “(7,7,7)” records $0$, and “(1,1,2)” records $1$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(0\right)=0,\qquad \operatorname{sgn}\!\left(1\right)=1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Neighbor masks | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (7,7,7) | $0$ | $0$ |
> | (1,1,2) | $1$ | $1$ |

[Original table and conditions](#research-extension-a-hall-deficit-explains-every-unmatched-task)

<!-- unit: coverage-submodularity-greedy -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Uniform error $\eta$** and the target is **Conservative guaranteed value**. At $0$ the recorded value is $3$. At $\frac{1}{2}$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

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
> | Uniform error $\eta$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $3$ | $3$ |
> | $1/4$ | $2$ | $2$ |
> | $1/2$ | $1$ | $1$ |

[Original table and conditions](#research-extension-quantify-an-inaccurate-marginal-oracle)

<!-- unit: sat-smt-integer-difference -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Sum** for two cases of **$(a,b,c)$, all atoms true**. The row “(0,0,-1)” records $-1$, and “(0,0,0)” records $0$.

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
> | $(a,b,c)$, all atoms true | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (0,0,-1) | $-1$ | $-1$ |
> | (0,0,0) | $0$ | $0$ |

[Original table and conditions](#research-extension-when-real-feasibility-also-gives-an-integer-witness)

<!-- unit: entropy-softmin-discrete-choice -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Scaled cost gap** and the target is **First option probability**. At $-1$ the recorded value is $\frac{2}{3}$. At $2$ it is $\frac{1}{5}$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{23}{45}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{23}{45}\right)=-\frac{1}{90}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Scaled cost gap | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $2/3$ | $2/3$ |
> | $0$ | $23/45$ | $1/2$ |
> | $2$ | $1/5$ | $1/5$ |

[Original equation and plot](#worked-example)

<!-- unit: functional-directional-variations -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **$\|h_n\|_2^2$**. At $1$ the recorded value is $\frac{1}{2}$. At $100$ it is $0.00005$.

Draw a straight line between the two observations. What would it predict at the held-out input $10$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{9091}{20000}.
> $$
>
> Uncover the recorded value, $0.005$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{200}-\left(\frac{9091}{20000}\right)=-\frac{8991}{20000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1/2$ |
> | $10$ | $0.45455$ | $0.005$ |
> | $100$ | $0.00005$ | $0.00005$ |

[Original table and conditions](#why-the-function-space-norm-changes-the-theorem)

<!-- unit: function-space-gradient-metrics -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Mode frequency** and the target is **Gradient response factor**. At $0$ the recorded value is $1$. At $3$ it is $\frac{1}{10}$.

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
> | Mode frequency | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $7/10$ | $1/2$ |
> | $3$ | $1/10$ | $1/10$ |

[Original equation and plot](#worked-example)

<!-- unit: linear-nonlinear-solvers -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Start x₀, a=2** and the target is **First upper**. At $\frac{1}{4}$ the recorded value is $\frac{33}{8}$. At $4$ it is $\frac{9}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{15}{4}.
> $$
>
> Uncover the recorded value, $\frac{3}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{2}-\left(\frac{15}{4}\right)=-\frac{9}{4}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Start x₀, a=2 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $33/8$ | $33/8$ |
> | $1$ | $15/4$ | $3/2$ |
> | $4$ | $9/4$ | $9/4$ |

[Original table and conditions](#a-global-proof-for-this-positive-square-root-iteration)

<!-- unit: branch-bound-knapsack-certificates -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Processed prefix** and the target is **$L$**. At $0$ the recorded value is $3$. At $4$ it is $5$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{2}.
> $$
>
> Uncover the recorded value, $3$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=3-\left(\frac{7}{2}\right)=-\frac{1}{2}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Processed prefix | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $3$ | $3$ |
> | $1$ | $7/2$ | $3$ |
> | $4$ | $5$ | $5$ |

[Original table and conditions](#research-extension-exploit-the-objective-lattice-before-the-gap-is-zero)

<!-- unit: typed-lambda-proof-search -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Available variables** and the target is **Immediate variable terms**. At $1$ the recorded value is $1$. At $3$ it is $3$.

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
> | Available variables | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $2$ | $2$ |
> | $3$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: euler-lagrange-boundaries -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Bound** for two cases of **(a,c)**. The row “(1/2,0)” records $\frac{1}{8}$, and “(0,1/2)” records $2$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{8}\right)=1,\qquad \operatorname{sgn}\!\left(2\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | (a,c) | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (1/2,0) | $1/8$ | $1$ |
> | (0,1/2) | $2$ | $1$ |

[Original table and conditions](#an-exactly-zero-interior-residual-can-still-give-the-wrong-solution)

<!-- unit: monge-kantorovich-mass -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **e** and the target is **Squared cost**. At $\frac{1}{8}$ the recorded value is $\frac{349}{192}$. At $\frac{1}{2}$ it is $\frac{4}{3}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{53}{32}.
> $$
>
> Uncover the recorded value, $\frac{79}{48}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{79}{48}-\left(\frac{53}{32}\right)=-\frac{1}{96}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | e | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/8$ | $349/192$ | $349/192$ |
> | $1/4$ | $53/32$ | $79/48$ |
> | $1/2$ | $4/3$ | $4/3$ |

[Original table and conditions](#existence-of-a-plan-and-loss-of-determinism-in-a-limit)

<!-- unit: sparse-iterative-residuals -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **k** and the target is **Guaranteed squared-error factor**. At $1$ the recorded value is $1$. At $3$ it is $\frac{1}{16}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{17}{32}.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(\frac{17}{32}\right)=-\frac{9}{32}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | k | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $17/32$ | $1/4$ |
> | $3$ | $1/16$ | $1/16$ |

[Original table and conditions](#from-krylov-optimality-to-a-condition-dependent-cg-bound)

<!-- unit: interpolation-quadrature-errors -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **Simpson error**. At $2$ the recorded value is $\frac{1}{120}$. At $8$ it is $\frac{1}{30720}$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{57}{10240}.
> $$
>
> Uncover the recorded value, $\frac{1}{1920}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{1920}-\left(\frac{57}{10240}\right)=-\frac{31}{6144}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1/120$ | $1/120$ |
> | $4$ | $0.00556640625$ | $1/1920$ |
> | $8$ | $1/30720$ | $1/30720$ |

[Original table and conditions](#derive-extrapolation-and-distinguish-an-estimate-from-a-certificate)

<!-- unit: mixed-precision-refinement -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **E, A=1** and the target is **Signed factor**. At $-\frac{3}{4}$ the recorded value is $-3$. At $\frac{1}{4}$ it is $\frac{1}{5}$.

Draw a straight line between the two observations. What would it predict at the held-out input $-\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{7}{5}.
> $$
>
> Uncover the recorded value, $-\frac{1}{3}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-\frac{1}{3}-\left(-\frac{7}{5}\right)=\frac{16}{15}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | E, A=1 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-3/4$ | $-3$ | $-3$ |
> | $-1/4$ | $-7/5$ | $-1/3$ |
> | $1/4$ | $1/5$ | $1/5$ |

[Original table and conditions](#derive-a-contraction-criterion-and-its-failure-case)

<!-- unit: initial-boundary-state-data -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Constant residual r** and the target is **Zero-boundary error at x=1/2**. At $\frac{1}{10}$ the recorded value is $\frac{1}{80}$. At $2$ it is $\frac{1}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{9}{19},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{8}.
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
> | Constant residual r | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $1/80$ | $1/80$ |
> | $1$ | $1/8$ | $1/8$ |
> | $2$ | $1/4$ | $1/4$ |

[Original table and conditions](#residuals-become-error-bounds-only-through-the-boundary-problem)

<!-- unit: knapsack-value-scaling-fptas -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Uniform item error $\delta$** and the target is **Conservative true-value bound**. At $0$ the recorded value is $9$. At $1$ it is $\frac{11}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{29}{4}.
> $$
>
> Uncover the recorded value, $\frac{29}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{29}{4}-\left(\frac{29}{4}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Uniform item error $\delta$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $9$ | $9$ |
> | $1/2$ | $29/4$ | $29/4$ |
> | $1$ | $11/2$ | $11/2$ |

[Original table and conditions](#research-extension-a-guarantee-on-learned-values-is-not-the-true-value-guarantee)

<!-- unit: counterexample-guided-polynomial-synthesis -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Probe $x$** and the target is **Worst-case amplification**. At $0$ the recorded value is $1$. At $3$ it is $17$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{2}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{35}{3}.
> $$
>
> Uncover the recorded value, $7$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=7-\left(\frac{35}{3}\right)=-\frac{14}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Probe $x$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $2$ | $35/3$ | $7$ |
> | $3$ | $17$ | $17$ |

[Original table and conditions](#research-extension-exact-identification-is-different-from-stable-identification)

<!-- unit: isoperimetric-constrained-variations -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **A** and the target is **λ\***. At $-\frac{1}{2}$ the recorded value is $6$. At $\frac{1}{2}$ it is $-6$.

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
> | A | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1/2$ | $6$ | $6$ |
> | $0$ | $0$ | $0$ |
> | $1/2$ | $-6$ | $-6$ |

[Original table and conditions](#why-a-multiplier-exists-here-and-when-it-can-fail)

<!-- unit: transport-plans-dual-certificates -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **d** and the target is **Gap**. At $0$ the recorded value is $\frac{4}{5}$. At $1$ it is $\frac{7}{5}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{10},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{43}{50}.
> $$
>
> Uncover the recorded value, $\frac{43}{50}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{43}{50}-\left(\frac{43}{50}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | d | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $4/5$ | $4/5$ |
> | $1/10$ | $43/50$ | $43/50$ |
> | $1$ | $7/5$ | $7/5$ |

[Original table and conditions](#repair-dual-feasibility-and-quantify-mass-on-slack-edges)

<!-- unit: existence-uniqueness-waiting -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **L=1, interval h** and the target is **Picard distance factor Lh**. At $\frac{1}{4}$ the recorded value is $\frac{1}{4}$. At $1$ it is $1$.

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
> | L=1, interval h | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $1/4$ | $1/4$ |
> | $1/2$ | $1/2$ | $1/2$ |
> | $1$ | $1$ | $1$ |

[Original table and conditions](#a-local-theorem-a-quantitative-bound-and-finite-time-escape)

<!-- unit: sparse-work-span-scheduling -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **P for N=8, bandwidth 1** and the target is **Integer lower bound**. At $1$ the recorded value is $36$. At $16$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{147}{5}.
> $$
>
> Uncover the recorded value, $9$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=9-\left(\frac{147}{5}\right)=-\frac{102}{5}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | P for N=8, bandwidth 1 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $36$ | $36$ |
> | $4$ | $147/5$ | $9$ |
> | $16$ | $3$ | $3$ |

[Original table and conditions](#a-work-conserving-schedule-has-an-upper-bound-too)

<!-- unit: wasserstein-quantile-metrics -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **Tail mass**. At $2$ the recorded value is $\frac{1}{4}$. At $8$ it is $\frac{1}{64}$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{11}{64}.
> $$
>
> Uncover the recorded value, $\frac{1}{16}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{16}-\left(\frac{11}{64}\right)=-\frac{7}{64}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1/4$ | $1/4$ |
> | $4$ | $11/64$ | $1/16$ |
> | $8$ | $1/64$ | $1/64$ |

[Original table and conditions](#prove-the-metric-inequality-and-identify-a-missing-moment-condition)

<!-- unit: linear-nonlinear-ode-flows -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Time** and the target is **Superposition defect**. At $0$ the recorded value is $0$. At $3$ it is $-3$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=-1.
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
> | Time | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $-1$ | $-1$ |
> | $3$ | $-3$ | $-3$ |

[Original equation and plot](#worked-example)

<!-- unit: cache-traffic-blocked-transpose -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Tile at N=8,L=4,C=8** and the target is **Misses**. At $1$ the recorded value is $80$. At $8$ it is $80$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=80.
> $$
>
> Uncover the recorded value, $32$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=32-\left(80\right)=-48.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Tile at N=8,L=4,C=8 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $80$ | $80$ |
> | $4$ | $80$ | $32$ |
> | $8$ | $80$ | $80$ |

[Original table and conditions](#a-cold-cache-traffic-lower-bound-and-a-nonmonotone-tile-choice)

<!-- unit: sinkhorn-entropic-couplings -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Second weight** and the target is **Second mass**. At $\frac{1}{3}$ the recorded value is $\frac{1}{4}$. At $3$ it is $\frac{3}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{8}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{3}{8}\right)=\frac{1}{8}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Second weight | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/3$ | $1/4$ | $1/4$ |
> | $1$ | $3/8$ | $1/2$ |
> | $3$ | $3/4$ | $3/4$ |

[Original equation and plot](#worked-example)

<!-- unit: phase-portraits-fixed-points -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Coupling** and the target is **Squared length after one step**. At $0$ the recorded value is $\frac{1}{4}$. At $2$ it is $\frac{17}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{4}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{5}{4}\right)=-\frac{3}{4}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Coupling | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/4$ | $1/4$ |
> | $1/2$ | $5/4$ | $1/2$ |
> | $2$ | $17/4$ | $17/4$ |

[Original equation and plot](#worked-example)

<!-- unit: explicit-implicit-runge-kutta -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N at T=λ=1** and the target is **Residual budget ρ**. At $4$ the recorded value is $\frac{1}{16}$. At $16$ it is $0.00390625$.

Draw a straight line between the two observations. What would it predict at the held-out input $8$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{11}{256}.
> $$
>
> Uncover the recorded value, $\frac{1}{64}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{64}-\left(\frac{11}{256}\right)=-\frac{7}{256}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | N at T=λ=1 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $4$ | $1/16$ | $1/16$ |
> | $8$ | $0.04296875$ | $1/64$ |
> | $16$ | $0.00390625$ | $0.00390625$ |

[Original table and conditions](#an-implicit-solve-has-its-own-error-budget)

<!-- unit: operation-counts-wall-time -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Result** for two cases of **Statistic on the synthetic data**. The row “Median linear batch” records $100$, and “Median binary batch” records $1$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(100\right)=1,\qquad \operatorname{sgn}\!\left(1\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Statistic on the synthetic data | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Median linear batch | $100$ | $1$ |
> | Median binary batch | $1$ | $1$ |

[Original table and conditions](#keep-paired-timing-samples-and-their-measured-settings)

<!-- unit: dynamic-transport-continuity -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **α** and the target is **Action / D²**. At $-1$ the recorded value is $\frac{4}{3}$. At $1$ it is $\frac{4}{3}$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{4}{3}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{4}{3}\right)=-\frac{1}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | α | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $4/3$ | $4/3$ |
> | $0$ | $4/3$ | $1$ |
> | $1$ | $4/3$ | $4/3$ |

[Original table and conditions](#prove-the-action-lower-bound-using-moments-and-the-clock)

<!-- unit: stable-exponentials-logsumexp -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Common logit** and the target is **Shifted exponential sum**. At $0$ the recorded value is $2$. At $1000$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $10$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{100},\qquad \widehat y_m=(1-w)y_a+wy_b=2.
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
> | Common logit | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $2$ | $2$ |
> | $10$ | $2$ | $2$ |
> | $1000$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: stability-bifurcation-chaos -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **μ** and the target is **Origin linearization**. At $-1$ the recorded value is $-1$. At $1$ it is $1$.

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
> | μ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-1$ | $-1$ |
> | $0$ | $0$ | $0$ |
> | $1$ | $1$ | $1$ |

[Original table and conditions](#a-potential-proves-what-linearization-misses-at-criticality)

<!-- unit: pde-principal-symbol-types -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **ε** and the target is **Best Euclidean lower constant**. At $\frac{1}{100}$ the recorded value is $\frac{1}{100}$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{10}.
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
> | ε | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/100$ | $1/100$ | $1/100$ |
> | $1/10$ | $1/10$ | $1/10$ |
> | $1$ | $1$ | $1$ |

[Original table and conditions](#coordinate-invariance-and-quantitative-ellipticity)

<!-- unit: local-global-discretization-error -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Step width** and the target is **One-step distance error**. At $\frac{1}{4}$ the recorded value is $\frac{1}{32}$. At $1$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{16}.
> $$
>
> Uncover the recorded value, $\frac{1}{8}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{8}-\left(\frac{3}{16}\right)=-\frac{1}{16}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Step width | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $1/32$ | $1/32$ |
> | $1/2$ | $3/16$ | $1/8$ |
> | $1$ | $1/2$ | $1/2$ |

[Original equation and plot](#worked-example)

<!-- unit: discrete-adjoint-sensitivity -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Backward steps** and the target is **Adjoint**. At $0$ the recorded value is $1$. At $3$ it is $8$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | Backward steps | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $10/3$ | $2$ |
> | $3$ | $8$ | $8$ |

[Original equation and plot](#worked-example)

<!-- unit: wasserstein-displacement-paths -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t** and the target is **Product variance**. At $\frac{1}{4}$ the recorded value is $\frac{5}{8}$. At $\frac{3}{4}$ it is $\frac{5}{8}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{8}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{5}{8}\right)=-\frac{1}{8}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $5/8$ | $5/8$ |
> | $1/2$ | $5/8$ | $1/2$ |
> | $3/4$ | $5/8$ | $5/8$ |

[Original table and conditions](#prove-the-full-constant-speed-geodesic-identity)

<!-- unit: diffusion-wave-advection-modes -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **k** and the target is **log of backward amplification at νT=1**. At $1$ the recorded value is $1$. At $4$ it is $16$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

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
> | k | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $6$ | $4$ |
> | $4$ | $16$ | $16$ |

[Original table and conditions](#energy-estimates-and-why-backward-heat-is-ill-posed)

<!-- unit: stiff-fast-slow-modes -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **z** and the target is **Trapezoidal**. At $-100$ the recorded value is $-\frac{49}{51}$. At $-1$ it is $\frac{1}{3}$.

Draw a straight line between the two observations. What would it predict at the held-out input $-10$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{10}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{11}{51}.
> $$
>
> Uncover the recorded value, $-\frac{2}{3}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-\frac{2}{3}-\left(\frac{11}{51}\right)=-\frac{15}{17}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | z | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-100$ | $-49/51$ | $-49/51$ |
> | $-10$ | $11/51$ | $-2/3$ |
> | $-1$ | $1/3$ | $1/3$ |

[Original table and conditions](#a-stability-does-not-imply-decay-of-unresolved-fast-modes)

<!-- unit: symplectic-oscillator-integrators -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **h with ω=1** and the target is **Phase-rate excess, approximately**. At $\frac{1}{8}$ the recorded value is $0.000652189$. At $\frac{1}{2}$ it is $0.010721$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{6012689}{1500000000}.
> $$
>
> Uncover the recorded value, $0.00262265$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{52453}{20000000}-\left(\frac{6012689}{1500000000}\right)=-\frac{1039357}{750000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | h with ω=1 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/8$ | $0.000652189$ | $0.000652189$ |
> | $1/4$ | $6012689/1500000000$ | $0.00262265$ |
> | $1/2$ | $0.010721$ | $0.010721$ |

[Original table and conditions](#phase-error-grows-even-when-the-energy-stays-bounded)

<!-- unit: wasserstein-gradient-flow-jko -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **h** and the target is **n, t=1**. At $\frac{1}{8}$ the recorded value is $8$. At $\frac{1}{2}$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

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
> | h | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/8$ | $8$ | $8$ |
> | $1/4$ | $6$ | $4$ |
> | $1/2$ | $2$ | $2$ |

[Original table and conditions](#justify-the-gaussian-reduction-and-bound-a-time-error)

<!-- unit: characteristics-gradient-breakdown -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t at the tanh center** and the target is **Jacobian**. At $\frac{1}{2}$ the recorded value is $\frac{1}{2}$. At $\frac{99}{100}$ it is $\frac{1}{100}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{9}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{40}{49},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{10}.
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
> | t at the tanh center | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $1/2$ | $1/2$ |
> | $9/10$ | $1/10$ | $1/10$ |
> | $99/100$ | $1/100$ | $1/100$ |

[Original table and conditions](#invertibility-slope-blow-up-and-inverse-sensitivity)

<!-- unit: cfl-heat-upwind-stability -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Coefficient multiplying squared neighbor differences** for two cases of **Scheme and r**. The row “Heat, r=1/4, upper bound” records $-\frac{1}{4}$, and “Upwind, r=1, identity” records $0$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(-\frac{1}{4}\right)=-1,\qquad \operatorname{sgn}\!\left(0\right)=0.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Scheme and r | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Heat, r=1/4, upper bound | $-1/4$ | $-1$ |
> | Upwind, r=1, identity | $0$ | $0$ |

[Original table and conditions](#energy-estimates-explain-the-fourier-bounds-in-physical-space)

<!-- unit: transport-regularization-grid-errors -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **τ** and the target is **N**. At $\frac{1}{8}$ the recorded value is $16$. At $\frac{1}{2}$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=12.
> $$
>
> Uncover the recorded value, $8$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=8-\left(12\right)=-4.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | τ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/8$ | $16$ | $16$ |
> | $1/4$ | $12$ | $8$ |
> | $1/2$ | $4$ | $4$ |

[Original table and conditions](#derive-a-distance-budget-from-squared-cost-certificates)

<!-- unit: weak-entropy-riemann-solutions -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **ε for L=1,R=0** and the target is **Center slope**. At $\frac{1}{8}$ the recorded value is $-1$. At $\frac{1}{2}$ it is $-\frac{1}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{3}{4}.
> $$
>
> Uncover the recorded value, $-\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-\frac{1}{2}-\left(-\frac{3}{4}\right)=\frac{1}{4}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | ε for L=1,R=0 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/8$ | $-1$ | $-1$ |
> | $1/4$ | $-3/4$ | $-1/2$ |
> | $1/2$ | $-1/4$ | $-1/4$ |

[Original table and conditions](#vanishing-viscosity-selects-the-compressive-jump)

<!-- unit: finite-volume-boundary-conservation -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n, CFL=1/2** and the target is **Mean cell shift**. At $4$ the recorded value is $2$. At $16$ it is $8$.

Draw a straight line between the two observations. What would it predict at the held-out input $8$? Check whether that input is actually halfway between the endpoints.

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
> | n, CFL=1/2 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $4$ | $2$ | $2$ |
> | $8$ | $4$ | $4$ |
> | $16$ | $8$ | $8$ |

[Original table and conditions](#l1-contraction-and-the-random-walk-origin-of-numerical-diffusion)

<!-- unit: poisson-difference-volume-element -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Grid spacing** and the target is **Discrete curvature**. At $\frac{1}{4}$ the recorded value is $2$. At $1$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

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
> | Grid spacing | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $2$ | $2$ |
> | $1/2$ | $2$ | $2$ |
> | $1$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: nonuniform-mesh-boundary-data -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Node** and the target is **Constant-source load weight**. At $0$ the recorded value is $\frac{1}{8}$. At $1$ it is $\frac{3}{8}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{16}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{3}{16}\right)=\frac{5}{16}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Node | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/8$ | $1/8$ |
> | $1/4$ | $3/16$ | $1/2$ |
> | $1$ | $3/8$ | $3/8$ |

[Original table and conditions](#a-gauge-cannot-turn-incompatible-loads-into-a-solution)

<!-- unit: two-grid-smoothing-correction -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **ω** and the target is **Worst factor on the stated high band**. At $\frac{1}{2}$ the recorded value is $\frac{1}{2}$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{2}{3}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2}{3}.
> $$
>
> Uncover the recorded value, $\frac{1}{3}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{3}-\left(\frac{2}{3}\right)=-\frac{1}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | ω | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $1/2$ | $1/2$ |
> | $2/3$ | $2/3$ | $1/3$ |
> | $1$ | $1$ | $1$ |

[Original table and conditions](#coarse-correction-is-an-energy-projection)

<!-- unit: manufactured-convergence-verification -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Grid spacing** and the target is **Absolute error**. At $\frac{1}{4}$ the recorded value is $\frac{1}{16}$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{8}.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(\frac{3}{8}\right)=-\frac{1}{8}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Grid spacing | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $1/16$ | $1/16$ |
> | $1/2$ | $3/8$ | $1/4$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)
