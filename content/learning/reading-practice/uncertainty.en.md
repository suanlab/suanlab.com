<!-- unit: probability-distributions -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Heads** and the target is **Probability mass**. At $0$ the recorded value is $\frac{1}{4}$. At $2$ it is $\frac{1}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{4}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{1}{4}\right)=\frac{1}{4}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Heads | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/4$ | $1/4$ |
> | $1$ | $1/4$ | $1/2$ |
> | $2$ | $1/4$ | $1/4$ |

[Original equation and plot](#worked-example)

<!-- unit: mass-density-cdf -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Position** and the target is **Cumulative probability**. At $0$ the recorded value is $0$. At $2$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{4}.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(\frac{1}{4}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Position | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/2$ | $1/4$ | $1/4$ |
> | $2$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: expectation-variance -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Magnitude** and the target is **Variance**. At $1$ the recorded value is $1$. At $3$ it is $9$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=5.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(5\right)=-1.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Magnitude | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $5$ | $4$ |
> | $3$ | $9$ | $9$ |

[Original equation and plot](#worked-example)

<!-- unit: laws-large-numbers-clt -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **Actual CDF at −1/2**. At $5$ the recorded value is $0.32768$. At $100$ it is $0.366032$.

Draw a straight line between the two observations. What would it predict at the held-out input $20$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{19},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{396311}{1187500}.
> $$
>
> Uncover the recorded value, $0.358486$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{179243}{500000}-\left(\frac{396311}{1187500}\right)=\frac{235129}{9500000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $5$ | $0.32768$ | $0.32768$ |
> | $20$ | $396311/1187500$ | $0.358486$ |
> | $100$ | $0.366032$ | $0.366032$ |

[Original table and conditions](#a-rare-event-sequence-that-does-not-become-normal)

<!-- unit: information-theory -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Candidates** and the target is **Bits**. At $2$ the recorded value is $1$. At $16$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{10}{7}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{10}{7}\right)=\frac{4}{7}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Candidates | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1$ | $1$ |
> | $4$ | $10/7$ | $2$ |
> | $16$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: samples-parameters-estimators -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Second reading** and the target is **Sample mean**. At $2$ the recorded value is $3$. At $6$ it is $5$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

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
> | Second reading | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $3$ | $3$ |
> | $4$ | $4$ | $4$ |
> | $6$ | $5$ | $5$ |

[Original equation and plot](#worked-example)

<!-- unit: statistical-estimation -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Sample size** and the target is **Standard error**. At $1$ the recorded value is $2$. At $16$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{17}{10}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{17}{10}\right)=-\frac{7}{10}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Sample size | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2$ | $2$ |
> | $4$ | $17/10$ | $1$ |
> | $16$ | $1/2$ | $1/2$ |

[Original equation and plot](#worked-example)

<!-- unit: regression-residuals-diagnostics -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Prediction** and the target is **Residual**. At $1$ the recorded value is $2$. At $4$ it is $-1$.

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
> | Prediction | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2$ | $2$ |
> | $2$ | $1$ | $1$ |
> | $4$ | $-1$ | $-1$ |

[Original equation and plot](#worked-example)

<!-- unit: concentration-finite-averages -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Sample size** and the target is **Variance of mean**. At $1$ the recorded value is $1$. At $8$ it is $\frac{1}{8}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{8}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{7}{8}\right)=-\frac{3}{8}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Sample size | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $7/8$ | $1/2$ |
> | $8$ | $1/8$ | $1/8$ |

[Original equation and plot](#worked-example)

<!-- unit: random-variable-transformations -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **y** and the target is **Point mass at y**. At $-\frac{1}{2}$ the recorded value is $0$. At $1$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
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
> | y | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1/2$ | $0$ | $0$ |
> | $0$ | $0$ | $1/2$ |
> | $1$ | $0$ | $0$ |

[Original table and conditions](#relu-turns-continuous-input-into-a-mixed-law)

<!-- unit: bias-variance-consistency -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Variance** and the target is **Mean squared error**. At $0$ the recorded value is $1$. At $2$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | Variance | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $2$ | $2$ |
> | $2$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: likelihood-mle-map -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Heads** and the target is **MLE**. At $0$ the recorded value is $0$. At $4$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{4}.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(\frac{1}{4}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Heads | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $1/4$ | $1/4$ |
> | $4$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: bayesian-inference -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Observations** and the target is **Posterior odds**. At $0$ the recorded value is $1$. At $3$ it is $8$.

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
> | Observations | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $10/3$ | $2$ |
> | $3$ | $8$ | $8$ |

[Original equation and plot](#worked-example)

<!-- unit: reparameterization-gradients -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Scale** and the target is **Sample**. At $0$ the recorded value is $1$. At $2$ it is $5$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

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
> | Scale | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $2$ | $2$ |
> | $2$ | $5$ | $5$ |

[Original equation and plot](#worked-example)

<!-- unit: bayesian-markov-factorization -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Conditional probability** and the target is **Joint probability**. At $\frac{1}{4}$ the recorded value is $\frac{1}{8}$. At $1$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{4}.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(\frac{1}{4}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Conditional probability | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $1/8$ | $1/8$ |
> | $1/2$ | $1/4$ | $1/4$ |
> | $1$ | $1/2$ | $1/2$ |

[Original equation and plot](#worked-example)

<!-- unit: stochastic-processes -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Steps** and the target is **Mean squared displacement**. At $0$ the recorded value is $0$. At $4$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | Steps | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $1$ | $1$ |
> | $4$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: probability-spaces-events -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Threshold** and the target is **Event probability**. At $1$ the recorded value is $\frac{1}{6}$. At $6$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{3}.
> $$
>
> Uncover the recorded value, $\frac{1}{3}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{3}-\left(\frac{1}{3}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Threshold | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/6$ | $1/6$ |
> | $2$ | $1/3$ | $1/3$ |
> | $6$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: factor-graphs-products -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Second weight** and the target is **Second-state probability**. At $1$ the recorded value is $\frac{1}{2}$. At $3$ it is $\frac{3}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{8}.
> $$
>
> Uncover the recorded value, $\frac{2}{3}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{2}{3}-\left(\frac{5}{8}\right)=\frac{1}{24}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Second weight | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1/2$ |
> | $2$ | $5/8$ | $2/3$ |
> | $3$ | $3/4$ | $3/4$ |

[Original equation and plot](#worked-example)

<!-- unit: conditional-probability-independence -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Threshold** and the target is **Conditional probability**. At $1$ the recorded value is $0$. At $6$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{5}.
> $$
>
> Uncover the recorded value, $\frac{1}{3}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{3}-\left(\frac{1}{5}\right)=\frac{2}{15}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Threshold | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $0$ | $0$ |
> | $2$ | $1/5$ | $1/3$ |
> | $6$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: sigma-algebras-measures -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Included boxes** and the target is **Measure**. At $0$ the recorded value is $0$. At $4$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{4}.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(\frac{1}{4}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Included boxes | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $1/4$ | $1/4$ |
> | $4$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: self-information-entropy -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Probability** for two cases of **Outcome**. The row “Failure zero” records $\frac{3}{4}$, and “Success one” records $\frac{1}{4}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{3}{4}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{1}{4}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Outcome | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Failure zero | $3/4$ | $1$ |
> | Success one | $1/4$ | $1$ |

[Original table and conditions](#work-through-success-probability-one-quarter)

<!-- unit: joint-marginal-conditional -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Total heads** and the target is **Conditional mass**. At $0$ the recorded value is $0$. At $2$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{4}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{1}{4}\right)=\frac{1}{4}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Total heads | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $1/4$ | $1/2$ |
> | $2$ | $1/2$ | $1/2$ |

[Original equation and plot](#worked-example)

<!-- unit: lebesgue-simple-functions -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Height** and the target is **Integral**. At $0$ the recorded value is $0$. At $3$ it is $\frac{3}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | Height | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $1/2$ | $1/2$ |
> | $3$ | $3/2$ | $3/2$ |

[Original equation and plot](#worked-example)

<!-- unit: exponential-families-sufficiency -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Heads** and the target is **Probability of that record**. At $0$ the recorded value is $\frac{1}{27}$. At $3$ it is $\frac{8}{27}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{10}{81}.
> $$
>
> Uncover the recorded value, $\frac{2}{27}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{2}{27}-\left(\frac{10}{81}\right)=-\frac{4}{81}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Heads | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/27$ | $1/27$ |
> | $1$ | $10/81$ | $2/27$ |
> | $3$ | $8/27$ | $8/27$ |

[Original equation and plot](#worked-example)

<!-- unit: finite-bayes-updates -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **θ** and the target is **Likelihood**. At $\frac{1}{5}$ the recorded value is $0.0064$. At $\frac{4}{5}$ it is $0.1024$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{34}{625}.
> $$
>
> Uncover the recorded value, $\frac{1}{16}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{16}-\left(\frac{34}{625}\right)=\frac{81}{10000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | θ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/5$ | $0.0064$ | $0.0064$ |
> | $1/2$ | $0.0544$ | $1/16$ |
> | $4/5$ | $0.1024$ | $0.1024$ |

[Original table and conditions](#work-through-one-ordered-observation)

<!-- unit: coding-compression-mdl -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **m** and the target is **Gap**. At $1$ the recorded value is $0.20752$. At $4$ it is $0.12939$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{54443}{300000}.
> $$
>
> Uncover the recorded value, $0.20752$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1297}{6250}-\left(\frac{54443}{300000}\right)=\frac{7813}{300000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | m | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $0.20752$ | $0.20752$ |
> | $2$ | $54443/300000$ | $0.20752$ |
> | $4$ | $0.12939$ | $0.12939$ |

[Original table and conditions](#blocking-reduces-per-symbol-integer-overhead)

<!-- unit: multivariate-gaussians -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **X** and the target is **Y**. At $-1$ the recorded value is $\frac{1}{3}$. At $1$ it is $\frac{1}{3}$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{3}.
> $$
>
> Uncover the recorded value, $-\frac{2}{3}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-\frac{2}{3}-\left(\frac{1}{3}\right)=-1.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | X | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $1/3$ | $1/3$ |
> | $0$ | $1/3$ | $-2/3$ |
> | $1$ | $1/3$ | $1/3$ |

[Original table and conditions](#match-the-covariance-and-change-the-conditional-law)

<!-- unit: almost-sure-null-sets -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Value at one point** and the target is **Mean**. At $0$ the recorded value is $0$. At $10$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{10},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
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
> | Value at one point | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $0$ | $0$ |
> | $10$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: probability-measures-expectations -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Success probability** and the target is **Expected reward**. At $\frac{1}{4}$ the recorded value is $1$. At $\frac{3}{4}$ it is $3$.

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
> | Success probability | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $1$ | $1$ |
> | $1/2$ | $2$ | $2$ |
> | $3/4$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: bootstrap-resampling -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **Bootstrap**. At $3$ the recorded value is $0.703704$. At $100$ it is $0.633968$.

Draw a straight line between the two observations. What would it predict at the held-out input $10$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{7}{97},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1058924}{1515625}.
> $$
>
> Uncover the recorded value, $0.651322$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{325661}{500000}-\left(\frac{1058924}{1515625}\right)=-\frac{2296451}{48500000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $3$ | $0.703704$ | $0.703704$ |
> | $10$ | $1058924/1515625$ | $0.651322$ |
> | $100$ | $0.633968$ | $0.633968$ |

[Original table and conditions](#locate-the-nonvanishing-atom-in-empirical-resampling)

<!-- unit: conjugate-posterior-predictive -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Observed heads** and the target is **Predictive probability**. At $0$ the recorded value is $\frac{1}{2}$. At $3$ it is $\frac{4}{5}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{5}.
> $$
>
> Uncover the recorded value, $\frac{2}{3}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{2}{3}-\left(\frac{3}{5}\right)=\frac{1}{15}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Observed heads | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/2$ | $1/2$ |
> | $1$ | $3/5$ | $2/3$ |
> | $3$ | $4/5$ | $4/5$ |

[Original equation and plot](#worked-example)

<!-- unit: conditional-entropy-mutual-information -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Survivors per answer** and the target is **Information gained (bits)**. At $1$ the recorded value is $2$. At $4$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{4}{3}.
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
> | Survivors per answer | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2$ | $2$ |
> | $2$ | $4/3$ | $1$ |
> | $4$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: sub-gaussian-tail-bounds -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Threshold** and the target is **Decay exponent**. At $1$ the recorded value is $\frac{1}{2}$. At $3$ it is $\frac{9}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{2}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{5}{2}\right)=-\frac{1}{2}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Threshold | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1/2$ |
> | $2$ | $5/2$ | $2$ |
> | $3$ | $9/2$ | $9/2$ |

[Original equation and plot](#worked-example)

<!-- unit: covering-packing-nets -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **Q**. At $8$ the recorded value is $2$. At $64$ it is $2.30277$.

Draw a straight line between the two observations. What would it predict at the held-out input $16$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1430277}{700000}.
> $$
>
> Uncover the recorded value, $2.26777$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{226777}{100000}-\left(\frac{1430277}{700000}\right)=\frac{78581}{350000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $8$ | $2$ | $2$ |
> | $16$ | $1430277/700000$ | $2.26777$ |
> | $64$ | $2.30277$ | $2.30277$ |

[Original table and conditions](#check-an-explicit-continuous-circle-net)

<!-- unit: convergence-dominated-integration -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **Mass**. At $2$ the recorded value is $\frac{1}{4}$. At $8$ it is $0.00390625$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{43}{256}.
> $$
>
> Uncover the recorded value, $\frac{1}{16}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{16}-\left(\frac{43}{256}\right)=-\frac{27}{256}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1/4$ | $1/4$ |
> | $4$ | $0.16796875$ | $1/16$ |
> | $8$ | $0.00390625$ | $0.00390625$ |

[Original table and conditions](#l1-convergence-can-hold-without-one-integrable-dominator)

<!-- unit: conditional-expectation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$\omega$** and the target is **X**. At $0$ the recorded value is $0$. At $3$ it is $4$.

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
> | $\omega$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $4/3$ | $0$ |
> | $3$ | $4$ | $4$ |

[Original table and conditions](#two-nonnested-information-sets-can-give-a-different-answer)

<!-- unit: radon-nikodym-derivatives -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$P(0)$** and the target is **$P(1)$**. At $\frac{1}{10}$ the recorded value is $\frac{9}{10}$. At $\frac{1}{2}$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{8},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{4}.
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
> | $P(0)$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $9/10$ | $9/10$ |
> | $1/4$ | $3/4$ | $3/4$ |
> | $1/2$ | $1/2$ | $1/2$ |

[Original table and conditions](#derive-an-optimal-proposal-under-explicit-assumptions)

<!-- unit: confidence-intervals-tests -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Coverage** for two cases of **Rule**. The row “Wald” records $0.400235$, and “Score” records $0.913862$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{80047}{200000}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{456931}{500000}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Rule | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Wald | $0.400235$ | $1$ |
> | Score | $0.913862$ | $1$ |

[Original table and conditions](#invert-exact-discrete-tails-and-prove-a-coverage-bound)

<!-- unit: hierarchical-partial-pooling -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Fixed** for two cases of **Quantity**. The row “First mean” records $\frac{8}{5}$, and “Each variance” records $\frac{1}{5}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{8}{5}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{1}{5}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Quantity | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | First mean | $8/5$ | $1$ |
> | Each variance | $1/5$ | $1$ |

[Original table and conditions](#two-groups-and-an-unobserved-new-group)

<!-- unit: marginal-likelihood-evidence -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **Mean**. At $1$ the recorded value is $2$. At $10000$ it is $\frac{1}{50}$.

Draw a straight line between the two observations. What would it predict at the held-out input $100$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{101},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{10001}{5050}.
> $$
>
> Uncover the recorded value, $\frac{1}{5}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{5}-\left(\frac{10001}{5050}\right)=-\frac{8991}{5050}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2$ | $2$ |
> | $100$ | $10001/5050$ | $1/5$ |
> | $10000$ | $1/50$ | $1/50$ |

[Original table and conditions](#distinguish-fixed-statistic-and-fixed-effect-limits)

<!-- unit: rate-distortion-binary -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **D\***. At $2$ the recorded value is $\frac{1}{4}$. At $4$ it is $\frac{5}{16}$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{9}{32}.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(\frac{9}{32}\right)=-\frac{1}{32}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1/4$ | $1/4$ |
> | $3$ | $9/32$ | $1/4$ |
> | $4$ | $5/16$ | $5/16$ |

[Original table and conditions](#find-actual-reconstruction-blocks-for-a-one-bit-message)

<!-- unit: hoeffding-bernstein-bounds -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Sample size** and the target is **Decay exponent**. At $2$ the recorded value is $1$. At $8$ it is $4$.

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
> | Sample size | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1$ | $1$ |
> | $4$ | $2$ | $2$ |
> | $8$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: high-dimensional-geometry -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Dimension** and the target is **Squared diagonal**. At $1$ the recorded value is $1$. At $4$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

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
> | Dimension | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $2$ | $2$ |
> | $4$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: d-separation-colliders -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **q** and the target is **Δ**. At $\frac{1}{2}$ the recorded value is $0$. At $1$ it is $-\frac{9}{98}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{4}{5}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{27}{490}.
> $$
>
> Uncover the recorded value, $-\frac{111}{1922}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-\frac{111}{1922}-\left(-\frac{27}{490}\right)=-\frac{624}{235445}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | q | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $0$ | $0$ |
> | $4/5$ | $-27/490$ | $-111/1922$ |
> | $1$ | $-9/98$ | $-9/98$ |

[Original table and conditions](#observing-only-a-descendant-can-open-the-path)

<!-- unit: weak-probability-convergence -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **TV**. At $2$ the recorded value is $\frac{1}{2}$. At $16$ it is $\frac{1}{16}$.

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

[Original table and conditions](#compare-weak-total-variation-and-transport-distances)

<!-- unit: asymptotic-delta-method -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **c** and the target is **Exact**. At $0$ the recorded value is $2$. At $2$ it is $18$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=6.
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
> | c | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $2$ | $2$ |
> | $1/2$ | $6$ | $3$ |
> | $2$ | $18$ | $18$ |

[Original table and conditions](#study-a-shrinking-neighborhood-of-the-stationary-point)

<!-- unit: power-multiple-comparisons -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Tests** and the target is **Expected false positives**. At $1$ the recorded value is $\frac{1}{20}$. At $20$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $10$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{9}{19},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{2}.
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
> | Tests | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/20$ | $1/20$ |
> | $10$ | $1/2$ | $1/2$ |
> | $20$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: experimental-design-error -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **m** and the target is **Cost**. At $1$ the recorded value is $120$. At $6$ it is $120$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{2}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=120.
> $$
>
> Uncover the recorded value, $120$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=120-\left(120\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | m | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $120$ | $120$ |
> | $3$ | $120$ | $120$ |
> | $6$ | $120$ | $120$ |

[Original table and conditions](#integer-budgets-can-change-the-best-allocation)

<!-- unit: latent-mixtures-em -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Likelihood ratio** and the target is **Responsibility**. At $1$ the recorded value is $\frac{1}{2}$. At $3$ it is $\frac{3}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{8}.
> $$
>
> Uncover the recorded value, $\frac{2}{3}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{2}{3}-\left(\frac{5}{8}\right)=\frac{1}{24}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Likelihood ratio | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1/2$ |
> | $2$ | $5/8$ | $2/3$ |
> | $3$ | $3/4$ | $3/4$ |

[Original equation and plot](#worked-example)

<!-- unit: laplace-posterior-approximation -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Curvature** and the target is **Approximate variance**. At $1$ the recorded value is $1$. At $4$ it is $\frac{1}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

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
> | Curvature | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $3/4$ | $1/2$ |
> | $4$ | $1/4$ | $1/4$ |

[Original equation and plot](#worked-example)

<!-- unit: bayesian-model-comparison -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Bayes factor** and the target is **Posterior odds**. At $\frac{1}{4}$ the recorded value is $\frac{1}{2}$. At $2$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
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
> | Bayes factor | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $1/2$ | $1/2$ |
> | $1/2$ | $1$ | $1$ |
> | $2$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: fano-error-bounds -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Error probability** and the target is **Choice term (bits)**. At $0$ the recorded value is $0$. At $1$ it is $2$.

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
> | Error probability | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/4$ | $1/2$ | $1/2$ |
> | $1$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: johnson-lindenstrauss-projections -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **ε** and the target is **Coarse**. At $\frac{1}{4}$ the recorded value is $421$. At $\frac{4}{5}$ it is $74$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{5}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2896}{11}.
> $$
>
> Uncover the recorded value, $132$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=132-\left(\frac{2896}{11}\right)=-\frac{1444}{11}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | ε | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $421$ | $421$ |
> | $1/2$ | $2896/11$ | $132$ |
> | $4/5$ | $74$ | $74$ |

[Original table and conditions](#pairwise-dependence-does-not-prevent-a-union-bound)

<!-- unit: variable-elimination-orders -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Remaining variables** and the target is **Table entries**. At $1$ the recorded value is $2$. At $4$ it is $16$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{20}{3}.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(\frac{20}{3}\right)=-\frac{8}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Remaining variables | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2$ | $2$ |
> | $2$ | $20/3$ | $4$ |
> | $4$ | $16$ | $16$ |

[Original equation and plot](#worked-example)

<!-- unit: markov-transitions-generators -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **First-state probability** and the target is **Outflow rate**. At $0$ the recorded value is $0$. At $1$ it is $2$.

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
> | First-state probability | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/4$ | $1/2$ | $1/2$ |
> | $1$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: binary-structural-causal-model -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Mean Y** for two cases of **Assignment in the auxiliary chain**. The row “do(X=0)” records $\frac{1}{5}$, and “do(X=1)” records $\frac{7}{10}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{5}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{7}{10}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Assignment in the auxiliary chain | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | do(X=0) | $1/5$ | $1$ |
> | do(X=1) | $7/10$ | $1$ |

[Original table and conditions](#why-truncated-factorization-normalizes)

<!-- unit: fubini-tonelli-series -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Rows** and the target is **Total**. At $1$ the recorded value is $3$. At $3$ it is $9$.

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
> | Rows | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $3$ | $3$ |
> | $2$ | $6$ | $6$ |
> | $3$ | $9$ | $9$ |

[Original equation and plot](#worked-example)

<!-- unit: variational-elbo -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **ρ** and the target is **KL**. At $0$ the recorded value is $0$. At $\frac{9}{10}$ it is $0.83037$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{5}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{27679}{60000}.
> $$
>
> Uncover the recorded value, $0.14384$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{899}{6250}-\left(\frac{27679}{60000}\right)=-\frac{95243}{300000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | ρ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/2$ | $27679/60000$ | $0.14384$ |
> | $9/10$ | $0.83037$ | $0.83037$ |

[Original table and conditions](#picture-a-tilted-ellipse-and-a-smaller-circle)

<!-- unit: predictive-uncertainty-calibration -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Successes** and the target is **Frequency minus forecast**. At $1$ the recorded value is $-\frac{1}{2}$. At $4$ it is $\frac{1}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{1}{4}.
> $$
>
> Uncover the recorded value, $-\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-\frac{1}{4}-\left(-\frac{1}{4}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Successes | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $-1/2$ | $-1/2$ |
> | $2$ | $-1/4$ | $-1/4$ |
> | $4$ | $1/4$ | $1/4$ |

[Original equation and plot](#worked-example)

<!-- unit: random-matrix-spectra -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Variance** for two cases of **(d,m)**. The row “(2,1)” records $1$, and “(2,2)” records $\frac{1}{2}$.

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
> | (d,m) | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (2,1) | $1$ | $1$ |
> | (2,2) | $1/2$ | $1$ |

[Original table and conditions](#trace-concentration-does-not-control-the-whole-spectrum)

<!-- unit: junction-tree-calibration -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Z** for two cases of **Construction**. The row “Original joint” records $2$, and “AB−BC−AC” records $4$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(2\right)=1,\qquad \operatorname{sgn}\!\left(4\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Construction | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Original joint | $2$ | $1$ |
> | AB−BC−AC | $4$ | $1$ |

[Original table and conditions](#a-small-separator-residual-does-not-certify-the-structure)

<!-- unit: binary-channel-capacity -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Erasure probability** and the target is **Capacity (bits per use)**. At $0$ the recorded value is $1$. At $1$ it is $0$.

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
> | Erasure probability | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/4$ | $3/4$ | $3/4$ |
> | $1$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: poisson-arrivals-counts -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **k** and the target is **Conditional probability**. At $0$ the recorded value is $0.31640625$. At $2$ it is $0.2109375$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{135}{512}.
> $$
>
> Uncover the recorded value, $\frac{27}{64}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{27}{64}-\left(\frac{135}{512}\right)=\frac{81}{512}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | k | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0.31640625$ | $0.31640625$ |
> | $1$ | $0.263671875$ | $27/64$ |
> | $2$ | $0.2109375$ | $0.2109375$ |

[Original table and conditions](#conditioning-on-a-total-count-changes-the-dependence-structure)

<!-- unit: confounding-selection-reversal -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Augmented ATE** for two cases of **Candidate nuisance functions**. The row “Correct outcome, wrong propensity” records $-\frac{1}{10}$, and “Both wrong” records $\frac{3}{10}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(-\frac{1}{10}\right)=-1,\qquad \operatorname{sgn}\!\left(\frac{3}{10}\right)=1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Candidate nuisance functions | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Correct outcome, wrong propensity | $-1/10$ | $-1$ |
> | Both wrong | $3/10$ | $1$ |

[Original table and conditions](#double-robustness-has-an-algebraic-remainder-not-two-chances-to-ignore-confounding)

<!-- unit: interchanging-probability-integrals -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Threshold** and the target is **Tail probability**. At $0$ the recorded value is $1$. At $1$ it is $0$.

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
> | Threshold | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/4$ | $3/4$ | $3/4$ |
> | $1$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: importance-sampling -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **V** for two cases of **Proposal**. The row “Uniform” records $\frac{79}{50}$, and “Target” records $\frac{61}{100}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{79}{50}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{61}{100}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Proposal | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Uniform | $79/50$ | $1$ |
> | Target | $61/100$ | $1$ |

[Original table and conditions](#solve-the-two-objectives-with-cauchyschwarz)

<!-- unit: cross-entropy-kl -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Assigned probability** and the target is **Cross entropy (bits)**. At $\frac{1}{8}$ the recorded value is $3$. At $1$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{18}{7}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{18}{7}\right)=-\frac{4}{7}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Assigned probability | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/8$ | $3$ | $3$ |
> | $1/4$ | $18/7$ | $2$ |
> | $1$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: gaussian-width-geometry -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Interval radius** and the target is **Sample supremum**. At $0$ the recorded value is $0$. At $3$ it is $6$.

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
> | Interval radius | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $2$ | $2$ |
> | $3$ | $6$ | $6$ |

[Original equation and plot](#worked-example)

<!-- unit: tree-belief-propagation -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Second message ratio** and the target is **Root odds**. At $\frac{1}{2}$ the recorded value is $1$. At $2$ it is $4$.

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
> | Second message ratio | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $1$ | $1$ |
> | $1$ | $2$ | $2$ |
> | $2$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: repetition-error-correction -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Flipped copies** and the target is **Error indicator**. At $0$ the recorded value is $0$. At $3$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{3}.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(\frac{1}{3}\right)=-\frac{1}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Flipped copies | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $1/3$ | $0$ |
> | $3$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: lossless-compression-reconstruction -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Uniform mean length** for two cases of **N**. The row “$8$” records $8.914062$, and “$16$” records $16.986847$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{4457031}{500000}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{16986847}{1000000}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | N | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | $8$ | $8.914062$ | $1$ |
> | $16$ | $16.986847$ | $1$ |

[Original table and conditions](#count-how-often-uniform-sources-actually-shrink)

<!-- unit: martingale-stopping-compensation -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **B** and the target is **Upper-exit probability**. At $1$ the recorded value is $\frac{1}{2}$. At $9$ it is $\frac{9}{10}$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{5}.
> $$
>
> Uncover the recorded value, $\frac{3}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{4}-\left(\frac{3}{5}\right)=\frac{3}{20}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | B | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1/2$ |
> | $3$ | $3/5$ | $3/4$ |
> | $9$ | $9/10$ | $9/10$ |

[Original table and conditions](#why-an-almost-surely-finite-stopping-time-may-still-fail)

<!-- unit: jensen-information-inequalities -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Distance from mean** and the target is **Jensen gap**. At $0$ the recorded value is $0$. At $3$ it is $9$.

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
> | Distance from mean | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $3$ | $1$ |
> | $3$ | $9$ | $9$ |

[Original equation and plot](#worked-example)

<!-- unit: renyi-information -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **d** and the target is **D₂ bits**. At $1$ the recorded value is $0.44361$. At $20$ it is $8.87213$.

Draw a straight line between the two observations. What would it predict at the held-out input $10$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{9}{19},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{8428527}{1900000}.
> $$
>
> Uncover the recorded value, $4.43607$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{443607}{100000}-\left(\frac{8428527}{1900000}\right)=\frac{3}{950000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | d | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $0.44361$ | $0.44361$ |
> | $10$ | $8428527/1900000$ | $4.43607$ |
> | $20$ | $8.87213$ | $8.87213$ |

[Original table and conditions](#repeated-coordinate-mismatch-accumulates)

<!-- unit: random-fourier-features -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **m** and the target is **Entry**. At $2$ the recorded value is $0.49891$. At $32$ it is $0.1252$.

Draw a straight line between the two observations. What would it predict at the held-out input $8$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{53021}{125000}.
> $$
>
> Uncover the recorded value, $0.33936$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{2121}{6250}-\left(\frac{53021}{125000}\right)=-\frac{10601}{125000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | m | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $0.49891$ | $0.49891$ |
> | $8$ | $0.424168$ | $0.33936$ |
> | $32$ | $0.1252$ | $0.1252$ |

[Original table and conditions](#compare-both-errors-in-a-small-fixed-example)

<!-- unit: hmm-forward-backward -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Backward ratio** and the target is **Smoothed first-state probability**. At $\frac{1}{3}$ the recorded value is $\frac{1}{4}$. At $3$ it is $\frac{3}{4}$.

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
> | Backward ratio | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/3$ | $1/4$ | $1/4$ |
> | $1$ | $3/8$ | $1/2$ |
> | $3$ | $3/4$ | $3/4$ |

[Original equation and plot](#worked-example)

<!-- unit: hamming-linear-codes -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Included codewords** and the target is **Correctable received words**. At $1$ the recorded value is $8$. At $16$ it is $128$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{15},\qquad \widehat y_m=(1-w)y_a+wy_b=16.
> $$
>
> Uncover the recorded value, $16$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=16-\left(16\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Included codewords | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $8$ | $8$ |
> | $2$ | $16$ | $16$ |
> | $16$ | $128$ | $128$ |

[Original equation and plot](#worked-example)

<!-- unit: finite-description-length -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Byte** and the target is **K\_D**. At $0$ the recorded value is $3$. At $173$ it is $9$.

Draw a straight line between the two observations. What would it predict at the held-out input $85$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{85}{173},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1029}{173}.
> $$
>
> Uncover the recorded value, $5$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=5-\left(\frac{1029}{173}\right)=-\frac{164}{173}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Byte | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $3$ | $3$ |
> | $85$ | $1029/173$ | $5$ |
> | $173$ | $9$ | $9$ |

[Original table and conditions](#shortest-programs-and-summed-program-mass)

<!-- unit: brownian-covariance-variation -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N, T=1** and the target is **Exact QV mean-square error**. At $16$ the recorded value is $\frac{1}{8}$. At $256$ it is $0.0078125$.

Draw a straight line between the two observations. What would it predict at the held-out input $64$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{13}{128}.
> $$
>
> Uncover the recorded value, $\frac{1}{32}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{32}-\left(\frac{13}{128}\right)=-\frac{9}{128}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | N, T=1 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $16$ | $1/8$ | $1/8$ |
> | $64$ | $0.1015625$ | $1/32$ |
> | $256$ | $0.0078125$ | $0.0078125$ |

[Original table and conditions](#from-a-finite-chi-square-law-to-a-pathwise-conclusion)

<!-- unit: ergodic-mixing-time-averages -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **λ** and the target is **Limiting variance factor τ**. At $-\frac{1}{2}$ the recorded value is $\frac{1}{3}$. At $\frac{1}{2}$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{3}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{5}{3}\right)=-\frac{2}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | λ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1/2$ | $1/3$ | $1/3$ |
> | $0$ | $5/3$ | $1$ |
> | $1/2$ | $3$ | $3$ |

[Original table and conditions](#correlation-changes-the-effective-information-in-an-average)

<!-- unit: stochastic-lqg-bellman -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Noise variance** and the target is **Expected terminal cost**. At $0$ the recorded value is $4$. At $4$ it is $8$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=5.
> $$
>
> Uncover the recorded value, $5$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=5-\left(5\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Noise variance | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $4$ | $4$ |
> | $1$ | $5$ | $5$ |
> | $4$ | $8$ | $8$ |

[Original equation and plot](#worked-example)

<!-- unit: data-processing-information -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Loss** for two cases of **Map**. The row “Y” records $0$, and “a,c” records $0.18677$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(0\right)=0,\qquad \operatorname{sgn}\!\left(\frac{18677}{100000}\right)=1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Map | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Y | $0$ | $0$ |
> | a,c | $0.18677$ | $1$ |

[Original table and conditions](#merge-observations-with-identical-posteriors)

<!-- unit: information-units-normalization -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Bits** and the target is **Bytes**. At $4$ the recorded value is $\frac{1}{2}$. At $32$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $8$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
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
> | Bits | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $4$ | $1/2$ | $1/2$ |
> | $8$ | $1$ | $1$ |
> | $32$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: curse-effective-dimension -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Axes** and the target is **Grid points**. At $1$ the recorded value is $4$. At $3$ it is $64$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=34.
> $$
>
> Uncover the recorded value, $16$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=16-\left(34\right)=-18.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Axes | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $4$ | $4$ |
> | $2$ | $34$ | $16$ |
> | $3$ | $64$ | $64$ |

[Original equation and plot](#worked-example)

<!-- unit: graph-structure-parameter-learning -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N, proportions (5,3,3,5)** and the target is **BIC₁−BIC₀**. At $16$ the recorded value is $1.761903$. At $128$ it is $-3.233459$.

Draw a straight line between the two observations. What would it predict at the held-out input $32$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7337959}{7000000}.
> $$
>
> Uncover the recorded value, $1.444364$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{361091}{250000}-\left(\frac{7337959}{7000000}\right)=\frac{2772589}{7000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | N, proportions (5,3,3,5) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $16$ | $1.761903$ | $1.761903$ |
> | $32$ | $7337959/7000000$ | $1.444364$ |
> | $128$ | $-3.233459$ | $-3.233459$ |

[Original table and conditions](#likelihood-gain-is-empirical-mutual-information)

<!-- unit: kolmogorov-uncomputability -->
<!-- holdout 0,2,4 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **n** and the target is **Gamma length**. At $1$ the recorded value is $1$. At $4096$ it is $25$.

Draw a straight line between the two observations. What would it predict at the held-out input $8$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{585},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{203}{195}.
> $$
>
> Uncover the recorded value, $7$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=7-\left(\frac{203}{195}\right)=\frac{1162}{195}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $8$ | $203/195$ | $7$ |
> | $4096$ | $25$ | $25$ |

[Original table and conditions](#construct-the-olog-n-prefix-description-explicitly)

<!-- unit: two-part-mdl-selection -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **C\_N**. At $4$ the recorded value is $\frac{103}{32}$. At $16$ it is $5.704258$.

Draw a straight line between the two observations. What would it predict at the held-out input $8$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{6070879}{1500000}.
> $$
>
> Uncover the recorded value, $4.245018$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{2122509}{500000}-\left(\frac{6070879}{1500000}\right)=\frac{37081}{187500}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $4$ | $103/32$ | $103/32$ |
> | $8$ | $6070879/1500000$ | $4.245018$ |
> | $16$ | $5.704258$ | $5.704258$ |

[Original table and conditions](#exact-bernoulli-nml-normalization-and-regret)

<!-- unit: communication-fingerprints -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Rank** and the target is **Matrix count**. At $0$ the recorded value is $1$. At $2$ it is $6$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{2}.
> $$
>
> Uncover the recorded value, $9$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=9-\left(\frac{7}{2}\right)=\frac{11}{2}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Rank | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $7/2$ | $9$ |
> | $2$ | $6$ | $6$ |

[Original table and conditions](#enumerate-all-sixteen-22-matrices)

<!-- unit: ito-stratonovich-sums -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **E\[left sum squared\]**. At $2$ the recorded value is $\frac{1}{4}$. At $8$ it is $\frac{7}{16}$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{16}.
> $$
>
> Uncover the recorded value, $\frac{3}{8}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{8}-\left(\frac{5}{16}\right)=\frac{1}{16}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1/4$ | $1/4$ |
> | $4$ | $5/16$ | $3/8$ |
> | $8$ | $7/16$ | $7/16$ |

[Original table and conditions](#adaptedness-is-what-makes-the-isometry-work)

<!-- unit: energy-partition-functions -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **T** and the target is **Field curvature Var(M)/T²**. At $\frac{1}{2}$ the recorded value is $35.967828$. At $2$ it is $1.672469$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{117773}{4800}.
> $$
>
> Uncover the recorded value, $8.58332$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{214583}{25000}-\left(\frac{117773}{4800}\right)=-\frac{9571633}{600000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | T | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $35.967828$ | $35.967828$ |
> | $1$ | $117773/4800$ | $8.58332$ |
> | $2$ | $1.672469$ | $1.672469$ |

[Original table and conditions](#verify-the-identities-in-the-triangle)

<!-- unit: budgeted-description-search -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Description length** and the target is **Candidates**. At $1$ the recorded value is $2$. At $4$ it is $16$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{20}{3}.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(\frac{20}{3}\right)=-\frac{8}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Description length | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2$ | $2$ |
> | $2$ | $20/3$ | $4$ |
> | $4$ | $16$ | $16$ |

[Original equation and plot](#worked-example)

<!-- unit: exact-approximate-inference -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **J** and the target is **Product of node means**. At $\frac{1}{5}$ the recorded value is $0$. At $\frac{13}{10}$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{7}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{5}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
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
> | J | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/5$ | $0$ | $0$ |
> | $7/10$ | $0$ | $0$ |
> | $13/10$ | $0$ | $0$ |

[Original table and conditions](#check-pair-beliefs-with-an-exact-loop-formula)

<!-- unit: observation-intervention-policy -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Odds multiplier** and the target is **Policy outcome mean**. At $\frac{1}{2}$ the recorded value is $\frac{509}{1045}$. At $2$ it is $\frac{536}{1045}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{518}{1045}.
> $$
>
> Uncover the recorded value, $\frac{1}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{2}-\left(\frac{518}{1045}\right)=\frac{9}{2090}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Odds multiplier | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $509/1045$ | $509/1045$ |
> | $1$ | $518/1045$ | $1/2$ |
> | $2$ | $536/1045$ | $536/1045$ |

[Original table and conditions](#a-stochastic-intervention-can-respect-existing-support)

<!-- unit: coupled-ou-sde-discretization -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **h, θ=σ=1** and the target is **Euler stationary variance**. At $\frac{1}{8}$ the recorded value is $\frac{8}{15}$. At $\frac{1}{2}$ it is $\frac{2}{3}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{26}{45}.
> $$
>
> Uncover the recorded value, $\frac{4}{7}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{4}{7}-\left(\frac{26}{45}\right)=-\frac{2}{315}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | h, θ=σ=1 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/8$ | $8/15$ | $8/15$ |
> | $1/4$ | $26/45$ | $4/7$ |
> | $1/2$ | $2/3$ | $2/3$ |

[Original table and conditions](#why-additive-noise-improves-eulers-strong-order-here)

<!-- unit: do-calculus-graph-conditions -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Observed mean or contrast** for two cases of **Query**. The row “X=0” records $\frac{21}{100}$, and “X=1” records $\frac{69}{100}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{21}{100}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{69}{100}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Query | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | X=0 | $21/100$ | $1$ |
> | X=1 | $69/100$ | $1$ |

[Original table and conditions](#compose-local-graphical-licenses-into-a-front-door-functional)

<!-- unit: abduction-action-counterfactual -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Cross-world t** and the target is **Benefit probability**. At $0$ the recorded value is $\frac{3}{5}$. At $\frac{3}{10}$ it is $\frac{3}{10}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{3}{20}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{9}{20}.
> $$
>
> Uncover the recorded value, $\frac{9}{20}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{9}{20}-\left(\frac{9}{20}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Cross-world t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $3/5$ | $3/5$ |
> | $3/20$ | $9/20$ | $9/20$ |
> | $3/10$ | $3/10$ | $3/10$ |

[Original table and conditions](#randomization-identifies-marginals-not-every-cross-world-coupling)

<!-- unit: mcmc-langevin-hamiltonian -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **ε** and the target is **Modified q² coefficient**. At $\frac{1}{2}$ the recorded value is $\frac{15}{16}$. At $\frac{3}{2}$ it is $\frac{7}{16}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{11}{16}.
> $$
>
> Uncover the recorded value, $\frac{3}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{4}-\left(\frac{11}{16}\right)=\frac{1}{16}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | ε | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $15/16$ | $15/16$ |
> | $1$ | $11/16$ | $3/4$ |
> | $3/2$ | $7/16$ | $7/16$ |

[Original table and conditions](#leapfrog-preserves-a-modified-quadratic-not-the-target-energy)

<!-- unit: observational-equivalence-causal-bounds -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Unobserved rate** and the target is **Mean treated potential outcome**. At $0$ the recorded value is $\frac{1}{2}$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{4}.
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
> | Unobserved rate | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/2$ | $1/2$ |
> | $1/2$ | $3/4$ | $3/4$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: gaussian-markov-discovery -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Fixed A value** and the target is **Chain mean C under do(A)**. At $-1$ the recorded value is $-1$. At $1$ it is $1$.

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
> | Fixed A value | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-1$ | $-1$ |
> | $0$ | $0$ | $0$ |
> | $1$ | $1$ | $1$ |

[Original table and conditions](#matching-a-covariance-before-comparing-interventions)

<!-- unit: invariant-mechanism-transport -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Target t** and the target is **Transported effect**. At $0$ the recorded value is $\frac{1}{10}$. At $1$ it is $\frac{3}{10}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{5}.
> $$
>
> Uncover the recorded value, $\frac{1}{5}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{5}-\left(\frac{1}{5}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Target t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/10$ | $1/10$ |
> | $1/2$ | $1/5$ | $1/5$ |
> | $1$ | $3/10$ | $3/10$ |

[Original table and conditions](#unlabeled-target-data-cannot-verify-outcome-invariance)

<!-- unit: instrumental-moment-assumptions -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Mass** for two cases of **Principal stratum in the auxiliary population**. The row “Never-takers” records $\frac{3}{10}$, and “Compliers” records $\frac{1}{2}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{3}{10}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{1}{2}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Principal stratum in the auxiliary population | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Never-takers | $3/10$ | $1$ |
> | Compliers | $1/2$ | $1$ |

[Original table and conditions](#a-heterogeneous-binary-instrument-identifies-a-local-effect)

<!-- unit: hidden-confounding-off-policy -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **External r** and the target is **Known-model oracle**. At $0$ the recorded value is $\frac{2}{5}$. At $1$ it is $\frac{3}{5}$.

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
> | External r | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $2/5$ | $2/5$ |
> | $1/2$ | $1/2$ | $1/2$ |
> | $1$ | $3/5$ | $3/5$ |

[Original table and conditions](#bound-a-policy-value-before-claiming-improvement)

<!-- unit: natural-controlled-mediation -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Value** for two cases of **Quantity from the common law or completion**. The row “Observational mediation functional” records $0$, and “Nested mean in world A” records $1$.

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
> | Quantity from the common law or completion | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Observational mediation functional | $0$ | $0$ |
> | Nested mean in world A | $1$ | $1$ |

[Original table and conditions](#the-mediation-formula-needs-more-than-randomized-treatment)

<!-- unit: fokker-planck-gaussian-flux -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Density slope** and the target is **Probability current**. At $-2$ the recorded value is $2$. At $1$ it is $-1$.

Draw a straight line between the two observations. What would it predict at the held-out input $-1$? Check whether that input is actually halfway between the endpoints.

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
> | Density slope | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $2$ | $2$ |
> | $-1$ | $1$ | $1$ |
> | $1$ | $-1$ | $-1$ |

[Original equation and plot](#worked-example)

<!-- unit: reverse-time-score-conditions -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Position** and the target is **Score**. At $-2$ the recorded value is $2$. At $2$ it is $-2$.

Draw a straight line between the two observations. What would it predict at the held-out input $-1$? Check whether that input is actually halfway between the endpoints.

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
> | Position | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $2$ | $2$ |
> | $-1$ | $1$ | $1$ |
> | $2$ | $-2$ | $-2$ |

[Original equation and plot](#worked-example)
