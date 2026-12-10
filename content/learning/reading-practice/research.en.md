<!-- unit: replacement-contamination-location -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Population contamination** and the target is **Squared-error floor**. At $\frac{1}{10}$ the recorded value is $\frac{1}{81}$. At $\frac{1}{3}$ it is $\frac{1}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{5}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{37}{324}.
> $$
>
> Uncover the recorded value, $\frac{1}{16}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{16}-\left(\frac{37}{324}\right)=-\frac{67}{1296}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Population contamination | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/10$ | $1/81$ | $1/81$ |
> | $1/5$ | $37/324$ | $1/16$ |
> | $1/3$ | $1/4$ | $1/4$ |

[Original table and conditions](#research-extension-contamination-can-make-two-clean-targets-indistinguishable)

<!-- unit: inverse-problems -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Measurement error** and the target is **Recovery error**. At $-1$ the recorded value is $-2$. At $1$ it is $2$.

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
> | Measurement error | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-2$ | $-2$ |
> | $0$ | $0$ | $0$ |
> | $1$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: research-methods -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Experimental error** and the target is **Improvement**. At $3$ the recorded value is $2$. At $7$ it is $-2$.

Draw a straight line between the two observations. What would it predict at the held-out input $5$? Check whether that input is actually halfway between the endpoints.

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
> | Experimental error | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $3$ | $2$ | $2$ |
> | $5$ | $0$ | $0$ |
> | $7$ | $-2$ | $-2$ |

[Original equation and plot](#worked-example)

<!-- unit: finite-events-differential-privacy -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Additive slack $\delta$** and the target is **Best balanced error**. At $0$ the recorded value is $\frac{1}{4}$. At $\frac{1}{2}$ it is $\frac{1}{8}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{9}{40}.
> $$
>
> Uncover the recorded value, $\frac{9}{40}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{9}{40}-\left(\frac{9}{40}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Additive slack $\delta$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/4$ | $1/4$ |
> | $1/10$ | $9/40$ | $9/40$ |
> | $1/2$ | $1/8$ | $1/8$ |

[Original table and conditions](#research-extension-privacy-as-a-region-of-statistical-tests)

<!-- unit: normal-form-mixed-strategies -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Original utility sum** for two cases of **Profile $(p,q)$**. The row “(1,1)” records $4$, and “(1/3,1/3)” records $\frac{4}{3}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(4\right)=1,\qquad \operatorname{sgn}\!\left(\frac{4}{3}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Profile $(p,q)$ | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (1,1) | $4$ | $1$ |
> | (1/3,1/3) | $4/3$ | $1$ |

[Original table and conditions](#research-extension-strategic-equivalence-does-not-preserve-welfare-rankings)

<!-- unit: fresh-copy-privacy-composition -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Fresh responses $k$** and the target is **Converted epsilon, approximately**. At $1$ the recorded value is $3.149883$. At $12$ it is $12.470159$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{62609541}{11000000}.
> $$
>
> Uncover the recorded value, $5.691777$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5691777}{1000000}-\left(\frac{62609541}{11000000}\right)=\frac{3}{5500000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Fresh responses $k$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $3.149883$ | $3.149883$ |
> | $4$ | $62609541/11000000$ | $5.691777$ |
> | $12$ | $12.470159$ | $12.470159$ |

[Original table and conditions](#research-extension-moment-accounting-before-choosing-epsilon-and-delta)

<!-- unit: bounded-sensitivity-laplace -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Total epsilon** and the target is **Optimal total MSE**. At $\frac{1}{2}$ the recorded value is $1000$. At $2$ it is $\frac{125}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1375}{2}.
> $$
>
> Uncover the recorded value, $250$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=250-\left(\frac{1375}{2}\right)=-\frac{875}{2}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Total epsilon | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $1000$ | $1000$ |
> | $1$ | $1375/2$ | $250$ |
> | $2$ | $125/2$ | $125/2$ |

[Original table and conditions](#research-extension-allocate-a-joint-vector-privacy-budget)

<!-- unit: posterior-odds-privacy-inference -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Output flip probability $r$** and the target is **Bayes error**. At $0$ the recorded value is $\frac{1}{4}$. At $\frac{1}{2}$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{8}.
> $$
>
> Uncover the recorded value, $\frac{3}{8}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{8}-\left(\frac{3}{8}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Output flip probability $r$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/4$ | $1/4$ |
> | $1/4$ | $3/8$ | $3/8$ |
> | $1/2$ | $1/2$ | $1/2$ |

[Original table and conditions](#research-extension-a-posterior-after-postprocessing-is-a-conditional-average)

<!-- unit: nash-best-response-sets -->
<!-- holdout 0,2,1 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Entry error bound** and the target is **True unilateral gain**. At $0$ the recorded value is $0$. At $\frac{1}{100}$ it is $\frac{1}{50}$.

Draw a straight line between the two observations. What would it predict at the held-out input $0.0001$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{100},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{5000}.
> $$
>
> Uncover the recorded value, $0.0002$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{5000}-\left(\frac{1}{5000}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Entry error bound | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $0.0001$ | $0.0002$ | $0.0002$ |
> | $1/100$ | $1/50$ | $1/50$ |

[Original table and conditions](#research-extension-payoff-uncertainty-certifies-incentives-not-nearby-equilibria)

<!-- unit: gaussian-sensitivity-calibration -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Correlation** and the target is **$d=(1,1)$: $h^2$**. At $-\frac{1}{2}$ the recorded value is $4$. At $\frac{1}{2}$ it is $\frac{4}{3}$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{8}{3}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{8}{3}\right)=-\frac{2}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Correlation | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1/2$ | $4$ | $4$ |
> | $0$ | $8/3$ | $2$ |
> | $1/2$ | $4/3$ | $4/3$ |

[Original table and conditions](#research-extension-whiten-a-correlated-gaussian-release)

<!-- unit: fairness-metrics-selection-identification -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Relative error bound $\eta$** and the target is **Largest corrected TPR**. At $0$ the recorded value is $\frac{1}{2}$. At $\frac{1}{4}$ it is $\frac{5}{8}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{2}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{11}{20}.
> $$
>
> Uncover the recorded value, $\frac{11}{20}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{11}{20}-\left(\frac{11}{20}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Relative error bound $\eta$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1/2$ | $1/2$ |
> | $1/10$ | $11/20$ | $11/20$ |
> | $1/4$ | $5/8$ | $5/8$ |

[Original table and conditions](#research-extension-propagate-uncertainty-in-inclusion-probabilities)

<!-- unit: coalition-shapley-core -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Scale s** and the target is **Grand worth**. At $1$ the recorded value is $6$. At $3$ it is $18$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=12.
> $$
>
> Uncover the recorded value, $12$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=12-\left(12\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Scale s | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $6$ | $6$ |
> | $2$ | $12$ | $12$ |
> | $3$ | $18$ | $18$ |

[Original table and conditions](#research-extension-balanced-collections-certify-the-core)

<!-- unit: binary-parity-compatibility -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Error-rate discrepancy $\eta$** and the target is **Decision-rate discrepancy $d_s$**. At $0$ the recorded value is $\frac{6}{25}$. At $\frac{1}{5}$ it is $\frac{1}{25}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{50}.
> $$
>
> Uncover the recorded value, $\frac{7}{50}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{7}{50}-\left(\frac{7}{50}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Error-rate discrepancy $\eta$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $6/25$ | $6/25$ |
> | $1/10$ | $7/50$ | $7/50$ |
> | $1/5$ | $1/25$ | $1/25$ |

[Original table and conditions](#research-extension-quantify-an-approximate-compatibility-constraint)

<!-- unit: influence-and-breakdown -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Contamination** and the target is **Remainder**. At $\frac{1}{100}$ the recorded value is $\frac{1}{9900}$. At $\frac{1}{4}$ it is $\frac{1}{12}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{8},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{31}{990}.
> $$
>
> Uncover the recorded value, $\frac{1}{90}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{90}-\left(\frac{31}{990}\right)=-\frac{2}{99}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Contamination | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/100$ | $1/9900$ | $1/9900$ |
> | $1/10$ | $31/990$ | $1/90$ |
> | $1/4$ | $1/12$ | $1/12$ |

[Original table and conditions](#research-extension-turn-score-conditioning-into-a-finite-bias-and-solver-bound)

<!-- unit: linear-norm-adversarial-margins -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Shape parameter $s$** and the target is **Squared support term**. At $-\frac{1}{2}$ the recorded value is $4$. At $1$ it is $13$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=7.
> $$
>
> Uncover the recorded value, $5$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=5-\left(7\right)=-2.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Shape parameter $s$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1/2$ | $4$ | $4$ |
> | $0$ | $7$ | $5$ |
> | $1$ | $13$ | $13$ |

[Original table and conditions](#research-extension-transform-the-threat-set-together-with-the-coordinates)

<!-- unit: calibration-class-balance -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Informative fraction $\rho$** and the target is **Both class-mean gaps**. At $0$ the recorded value is $\frac{2}{5}$. At $\frac{9}{10}$ it is $\frac{1}{25}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{5}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{5}.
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
> | Informative fraction $\rho$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $2/5$ | $2/5$ |
> | $1/2$ | $1/5$ | $1/5$ |
> | $9/10$ | $1/25$ | $1/25$ |

[Original table and conditions](#research-extension-approximate-class-balance-with-exact-calibration)

<!-- unit: relu-attacks-and-certificates -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Strips $N$** and the target is **Covering lower bound**. At $1$ the recorded value is $-3$. At $8$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{5}{2}.
> $$
>
> Uncover the recorded value, $-1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-1-\left(-\frac{5}{2}\right)=\frac{3}{2}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Strips $N$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $-3$ | $-3$ |
> | $2$ | $-5/2$ | $-1$ |
> | $8$ | $1/2$ | $1/2$ |

[Original table and conditions](#research-extension-make-a-covering-certificate-converge-by-subdivision)

<!-- unit: kl-ambiguity-risk-envelope -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **KL radius** and the target is **Including skewness**. At $0.000001$ the recorded value is $1.801766255$. At $\frac{1}{100}$ it is $1.975660858$.

Draw a straight line between the two observations. What would it predict at the held-out input $0.0001$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{101},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{91076143179}{50500000000}.
> $$
>
> Uncover the recorded value, $1.817653778$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{908826889}{500000000}-\left(\frac{91076143179}{50500000000}\right)=\frac{71537261}{5050000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | KL radius | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0.000001$ | $1.801766255$ | $1.801766255$ |
> | $0.0001$ | $91076143179/50500000000$ | $1.817653778$ |
> | $1/100$ | $1.975660858$ | $1.975660858$ |

[Original table and conditions](#research-extension-resolve-the-small-radius-variance-and-skewness-terms)

<!-- unit: zero-sum-minimax-bounds -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$\delta$** and the target is **True gap**. At $0$ the recorded value is $0$. At $\frac{1}{4}$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{100}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{25},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{50}.
> $$
>
> Uncover the recorded value, $\frac{1}{50}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{50}-\left(\frac{1}{50}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | $\delta$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/100$ | $1/50$ | $1/50$ |
> | $1/4$ | $1/2$ | $1/2$ |

[Original table and conditions](#research-extension-make-a-minimax-certificate-robust-to-model-error)

<!-- unit: direct-mechanisms-truth-payments -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Threshold** and the target is **Payment**. At $0$ the recorded value is $0$. At $7$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
> $$
>
> Uncover the recorded value, $3$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=3-\left(0\right)=3.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Threshold | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $3$ | $0$ | $3$ |
> | $7$ | $0$ | $0$ |

[Original table and conditions](#research-extension-derive-payments-from-monotone-allocation)

<!-- unit: finite-risk-empirical-minimization -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N in the auxiliary world** and the target is **Probability ERM has positive excess**. At $1$ the recorded value is $\frac{1}{2}$. At $4$ it is $\frac{1}{16}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{17}{48}.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(\frac{17}{48}\right)=-\frac{5}{48}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | N in the auxiliary world | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1/2$ |
> | $2$ | $17/48$ | $1/4$ |
> | $4$ | $1/16$ | $1/16$ |

[Original table and conditions](#from-uniform-control-to-an-oracle-inequality)

<!-- unit: approximation-estimation-optimization-risk -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Expected excess above Bayes** for two cases of **Iteration**. The row “$0$” records $\frac{1}{32}$, and “$1$” records $\frac{1}{40}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{32}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{1}{40}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Iteration | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | $0$ | $1/32$ | $1$ |
> | $1$ | $1/40$ | $1$ |

[Original table and conditions](#early-stopping-is-a-spectral-filter-with-a-bias-cost)

<!-- unit: vc-threshold-rademacher -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Distinct ordered points n** and the target is **Exact classifier complexity**. At $1$ the recorded value is $1$. At $4$ it is $\frac{19}{32}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{83}{96}.
> $$
>
> Uncover the recorded value, $\frac{3}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{4}-\left(\frac{83}{96}\right)=-\frac{11}{96}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Distinct ordered points n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $83/96$ | $3/4$ |
> | $4$ | $19/32$ | $19/32$ |

[Original table and conditions](#random-walk-maxima-connect-label-geometry-to-loss-complexity)

<!-- unit: finite-posterior-pac-bayes -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Hypotheses** and the target is **KL cost (bits)**. At $2$ the recorded value is $1$. At $8$ it is $3$.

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
> | Hypotheses | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1$ | $1$ |
> | $4$ | $5/3$ | $2$ |
> | $8$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: replace-one-ridge-stability -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N with lambda=1** and the target is **Existing uniform upper bound**. At $1$ the recorded value is $2$. At $4$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{2}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{3}{2}\right)=-\frac{1}{2}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | N with lambda=1 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2$ | $2$ |
> | $2$ | $3/2$ | $1$ |
> | $4$ | $1/2$ | $1/2$ |

[Original table and conditions](#prove-the-expected-gap-with-a-ghost-observation)

<!-- unit: calibration-brier-bin-uncertainty -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Diagnostic ECE** for two cases of **Procedure in the reversed example**. The row “Original, separate bins” records $\frac{7}{15}$, and “Same scores, merged diagnostic” records $0$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{7}{15}\right)=1,\qquad \operatorname{sgn}\!\left(0\right)=0.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Procedure in the reversed example | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Original, separate bins | $7/15$ | $1$ |
> | Same scores, merged diagnostic | $0$ | $0$ |

[Original table and conditions](#recalibration-is-an-orthogonal-projection-while-merging-is-a-diagnostic)

<!-- unit: binomial-sample-complexity -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **epsilon, delta=1/20** and the target is **Hoeffding sufficient count**. At $\frac{1}{64}$ the recorded value is $7555$. At $\frac{1}{16}$ it is $473$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{32}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{15583}{3}.
> $$
>
> Uncover the recorded value, $1889$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1889-\left(\frac{15583}{3}\right)=-\frac{9916}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | epsilon, delta=1/20 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/64$ | $7555$ | $7555$ |
> | $1/32$ | $15583/3$ | $1889$ |
> | $1/16$ | $473$ | $473$ |

[Original table and conditions](#a-lower-bound-asks-what-every-estimator-must-face)

<!-- unit: finite-window-learning-scaling -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Exact covariance** for two cases of **Nested sizes (n,m), one repetition**. The row “(2,4)” records $\frac{1}{16}$, and “(2,8)” records $\frac{1}{64}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{16}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{1}{64}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Nested sizes (n,m), one repetition | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (2,4) | $1/16$ | $1$ |
> | (2,8) | $1/64$ | $1$ |

[Original table and conditions](#nested-prefixes-carry-an-exactly-computable-covariance)

<!-- unit: group-shift-total-variation-dro -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Worst risk** for two cases of **Allowed group-one interval**. The row “\[1/10,2/5\]” records $\frac{2}{5}$, and “\[1/10,9/10\]” records $\frac{1}{2}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{2}{5}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{1}{2}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Allowed group-one interval | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | \[1/10,2/5\] | $2/5$ | $1$ |
> | \[1/10,9/10\] | $1/2$ | $1$ |

[Original table and conditions](#turn-a-declared-shift-radius-into-a-statistical-guarantee)

<!-- unit: linear-nullspace-implicit-bias -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Initial second coordinate** and the target is **Final second coordinate**. At $-1$ the recorded value is $-1$. At $2$ it is $2$.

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
> | Initial second coordinate | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-1$ | $-1$ |
> | $0$ | $0$ | $0$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: finite-wasserstein-risk-certificates -->
<!-- holdout 3,2,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Uniform grid spacing $h$** and the target is **Rounding distance $e=h/2$**. At $\frac{1}{8}$ the recorded value is $\frac{1}{16}$. At $1$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{8}.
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
> | Uniform grid spacing $h$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/8$ | $1/16$ | $1/16$ |
> | $1/4$ | $1/8$ | $1/8$ |
> | $1$ | $1/2$ | $1/2$ |

[Original table and conditions](#research-extension-account-for-a-finite-destination-grid)

<!-- unit: minimum-norm-interpolation-risk -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **First weight** and the target is **Squared weight norm**. At $0$ the recorded value is $4$. At $2$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=4.
> $$
>
> Uncover the recorded value, $\frac{5}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5}{2}-\left(4\right)=-\frac{3}{2}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | First weight | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $4$ | $4$ |
> | $1/2$ | $4$ | $5/2$ |
> | $2$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: stratified-evaluation-shift-bounds -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Horizon $T$** and the target is **Summable-budget procedure**. At $100$ the recorded value is $0$. At $400$ it is $0.000003769$.

Draw a straight line between the two observations. What would it predict at the held-out input $200$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3769}{3000000000}.
> $$
>
> Uncover the recorded value, $0.000002488$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{311}{125000000}-\left(\frac{3769}{3000000000}\right)=\frac{739}{600000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Horizon $T$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $100$ | $0$ | $0$ |
> | $200$ | $3769/3000000000$ | $0.000002488$ |
> | $400$ | $0.000003769$ | $0.000003769$ |

[Original table and conditions](#research-extension-protect-every-sample-size-before-adaptive-stopping)

<!-- unit: state-space-coordinate-realizations -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$k$** and the target is **$CA^kB$**. At $0$ the recorded value is $0$. At $2$ it is $\frac{13}{50}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{13}{100}.
> $$
>
> Uncover the recorded value, $\frac{1}{5}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{5}-\left(\frac{13}{100}\right)=\frac{7}{100}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | $k$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $13/100$ | $1/5$ |
> | $2$ | $13/50$ | $13/50$ |

[Original table and conditions](#research-extension-certify-the-smallest-hidden-state)

<!-- unit: selection-aware-benchmark-coverage -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Research round $j$** and the target is **Largest conditional miss probability in this risk set**. At $1$ the recorded value is $0.008$. At $10$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{8}{1125}.
> $$
>
> Uncover the recorded value, $0.008$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{125}-\left(\frac{8}{1125}\right)=\frac{1}{1125}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Research round $j$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $0.008$ | $0.008$ |
> | $2$ | $8/1125$ | $0.008$ |
> | $10$ | $0$ | $0$ |

[Original table and conditions](#research-extension-adapt-models-while-keeping-each-new-evaluation-conditional)

<!-- unit: reachability-observability-gramians -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$s$** and the target is **Product of Hankel singular values**. At $\frac{1}{100}$ the recorded value is $\frac{1}{720000}$. At $1$ it is $\frac{1}{72}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{91}{72000}.
> $$
>
> Uncover the recorded value, $\frac{1}{7200}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{7200}-\left(\frac{91}{72000}\right)=-\frac{9}{8000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | $s$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/100$ | $1/720000$ | $1/720000$ |
> | $1/10$ | $91/72000$ | $1/7200$ |
> | $1$ | $1/72$ | $1/72$ |

[Original table and conditions](#research-extension-separate-coordinates-from-weak-dynamics)

<!-- unit: kalman-position-velocity -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Time interval** and the target is **Predicted position**. At $0$ the recorded value is $2$. At $2$ it is $8$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=5.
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
> | Time interval | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $2$ | $2$ |
> | $1$ | $5$ | $5$ |
> | $2$ | $8$ | $8$ |

[Original equation and plot](#worked-example)

<!-- unit: lyapunov-nonnormal-metric -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Coupling** and the target is **Squared output length**. At $0$ the recorded value is $\frac{1}{4}$. At $2$ it is $\frac{17}{4}$.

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

<!-- unit: finite-horizon-lqr-box-mpc -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Initial state** and the target is **Terminal state**. At $1$ the recorded value is $0$. At $2$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{3}{2}$? Check whether that input is actually halfway between the endpoints.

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
> | Initial state | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $0$ | $0$ |
> | $3/2$ | $1/2$ | $1/2$ |
> | $2$ | $1$ | $1$ |

[Original table and conditions](#research-extension-why-mpc-needs-a-terminal-certificate)

<!-- unit: bilinear-adversarial-gradient-dynamics -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **mu** and the target is **Global gap**. At $\frac{1}{100}$ the recorded value is $50.005$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{911}{20}.
> $$
>
> Uncover the recorded value, $\frac{101}{20}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{101}{20}-\left(\frac{911}{20}\right)=-\frac{81}{2}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | mu | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/100$ | $50.005$ | $50.005$ |
> | $1/10$ | $911/20$ | $101/20$ |
> | $1$ | $1$ | $1$ |

[Original table and conditions](#research-extension-convert-residuals-to-the-correct-saddle-gap)

<!-- unit: discounted-bellman-policy-values -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$\gamma$** and the target is **Value-error multiplier of $r$**. At $0$ the recorded value is $1$. At $\frac{9}{10}$ it is $10$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{5}{9},\qquad \widehat y_m=(1-w)y_a+wy_b=6.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(6\right)=-4.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | $\gamma$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $6$ | $2$ |
> | $9/10$ | $10$ | $10$ |

[Original table and conditions](#research-extension-a-value-bound-is-not-a-policy-loss-bound)

<!-- unit: one-step-constrained-robust-control -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Safe radius** for two cases of **Horizon**. The row “$1$” records $\frac{7}{10}$, and “$2$” records $\frac{11}{20}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{7}{10}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{11}{20}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Horizon | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | $1$ | $7/10$ | $1$ |
> | $2$ | $11/20$ | $1$ |

[Original table and conditions](#research-extension-compute-the-set-that-stays-safe-forever)

<!-- unit: fixed-point-existence-versus-iteration -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Inferior mass r** and the target is **Gain g**. At $0.001$ the recorded value is $0.001$. At $\frac{1}{10}$ it is $\frac{1}{10}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{100}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{11},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{100}.
> $$
>
> Uncover the recorded value, $\frac{1}{100}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{100}-\left(\frac{1}{100}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Inferior mass r | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0.001$ | $0.001$ | $0.001$ |
> | $1/100$ | $1/100$ | $1/100$ |
> | $1/10$ | $1/10$ | $1/10$ |

[Original table and conditions](#research-extension-turn-a-nash-map-displacement-into-an-incentive-bound)

<!-- unit: continuous-hjb-pontryagin -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **$x$, with $\tau=1$** and the target is **Value**. At $-\frac{3}{2}$ the recorded value is $\frac{1}{2}$. At $\frac{3}{2}$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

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
> | $x$, with $\tau=1$ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-3/2$ | $1/2$ | $1/2$ |
> | $0$ | $1/2$ | $0$ |
> | $3/2$ | $1/2$ | $1/2$ |

[Original table and conditions](#research-extension-when-the-value-has-a-corner)

<!-- unit: belief-mdp-sensing-pomdp -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Prior $b$, accuracy 4/5** and the target is **Error without observation**. At $\frac{1}{2}$ the recorded value is $\frac{1}{2}$. At $\frac{99}{100}$ it is $\frac{1}{100}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{4}{5}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{30}{49},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{5}.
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
> | Prior $b$, accuracy 4/5 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $1/2$ | $1/2$ |
> | $4/5$ | $1/5$ | $1/5$ |
> | $99/100$ | $1/100$ | $1/100$ |

[Original table and conditions](#research-extension-better-information-need-not-justify-its-price)

<!-- unit: finite-policy-gradient-baselines -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Exact value** for two cases of **Quantity**. The row “Old expected reward” records $0.008$, and “Old-occupancy advantage surrogate” records $0.376$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{1}{125}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{47}{125}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Quantity | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Old expected reward | $0.008$ | $1$ |
> | Old-occupancy advantage surrogate | $0.376$ | $1$ |

[Original table and conditions](#research-extension-an-unbiased-gradient-does-not-certify-a-finite-update)

<!-- unit: repeated-game-regret-comparators -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Rounds** and the target is **Cumulative gap**. At $1$ the recorded value is $1$. At $3$ it is $3$.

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
> | Rounds | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $2$ | $2$ |
> | $3$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: finite-markov-team-values -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Potential** for two cases of **Update rule**. The row “Row responds alone” records $4$, and “Column responds alone” records $6$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(4\right)=1,\qquad \operatorname{sgn}\!\left(6\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Update rule | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Row responds alone | $4$ | $1$ |
> | Column responds alone | $6$ | $1$ |

[Original table and conditions](#research-extension-strict-asynchronous-improvement-has-a-finite-potential)

<!-- unit: finite-bayes-bandit-exploration -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Horizon** and the target is **Commitment lower bound**. At $1$ the recorded value is $\frac{1}{2}$. At $3$ it is $\frac{3}{2}$.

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
> | Horizon | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1/2$ |
> | $2$ | $1$ | $1$ |
> | $3$ | $3/2$ | $3/2$ |

[Original table and conditions](#research-extension-bound-exploration-with-perfect-information)

<!-- unit: sequential-off-policy-weights -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Steps** and the target is **Trajectory weight**. At $0$ the recorded value is $1$. At $3$ it is $8$.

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
> | Steps | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $10/3$ | $2$ |
> | $3$ | $8$ | $8$ |

[Original equation and plot](#worked-example)

<!-- unit: hedge-no-regret-learning -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Even horizon** and the target is **Each signed regret**. At $2$ the recorded value is $-1$. At $8$ it is $-4$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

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
> | Even horizon | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $-1$ | $-1$ |
> | $4$ | $-2$ | $-2$ |
> | $8$ | $-4$ | $-4$ |

[Original table and conditions](#research-extension-regret-controls-a-joint-distribution-not-its-independent-marginals)

<!-- unit: mean-field-forward-backward-consistency -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **Generic bound**. At $4$ the recorded value is $\frac{3}{4}$. At $64$ it is $\frac{9}{64}$.

Draw a straight line between the two observations. What would it predict at the held-out input $16$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{201}{320}.
> $$
>
> Uncover the recorded value, $\frac{5}{16}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5}{16}-\left(\frac{201}{320}\right)=-\frac{101}{320}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $4$ | $3/4$ | $3/4$ |
> | $16$ | $0.628125$ | $5/16$ |
> | $64$ | $9/64$ | $9/64$ |

[Original table and conditions](#research-extension-quantify-a-finite-players-neglected-influence)

<!-- unit: seeded-bandit-regret-policies -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Inferior pulls** and the target is **Pseudo-regret**. At $0$ the recorded value is $0$. At $4$ it is $1$.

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
> | Inferior pulls | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $1/4$ | $1/4$ |
> | $4$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: forward-and-inverse-maps-for-cooling -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Remaining excess** and the target is **Half-lives elapsed**. At $1$ the recorded value is $3$. At $8$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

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
> | Remaining excess | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $3$ | $3$ |
> | $2$ | $18/7$ | $2$ |
> | $8$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: ill-posedness-and-singular-modes -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Singular value** and the target is **Recovery error**. At $\frac{1}{8}$ the recorded value is $8$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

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
> | Singular value | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/8$ | $8$ | $8$ |
> | $1/4$ | $7$ | $4$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: observation-and-dynamics-residuals -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Candidate state** and the target is **Dynamics residual**. At $1$ the recorded value is $-2$. At $5$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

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
> | Candidate state | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $-2$ | $-2$ |
> | $3$ | $0$ | $0$ |
> | $5$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: parameter-identifiability-and-sensor-design -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Second-direction sensitivity** and the target is **Sensitivity rank**. At $-1$ the recorded value is $2$. At $1$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=2.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(2\right)=-1.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Second-direction sensitivity | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $2$ | $2$ |
> | $0$ | $2$ | $1$ |
> | $1$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: regime-dependent-model-discrepancy -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Regime mean observation** and the target is **Mean residual**. At $1$ the recorded value is $-1$. At $4$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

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
> | Regime mean observation | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $-1$ | $-1$ |
> | $2$ | $0$ | $0$ |
> | $4$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: tikhonov-regularization-and-noise-gain -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Penalty coefficient** and the target is **Recovery gain**. At $0$ the recorded value is $1$. At $3$ it is $\frac{1}{4}$.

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
> | Penalty coefficient | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $3/4$ | $1/2$ |
> | $3$ | $1/4$ | $1/4$ |

[Original equation and plot](#worked-example)

<!-- unit: optimal-sensor-allocation -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Allocated sensors** and the target is **Variance of mean**. At $1$ the recorded value is $4$. At $4$ it is $1$.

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
> | Allocated sensors | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $4$ | $4$ |
> | $2$ | $3$ | $2$ |
> | $4$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: hypotheses-and-testable-research-questions -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Observed error** and the target is **Excess above limit**. At $1$ the recorded value is $0$. At $6$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{2}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{6}{5}.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(\frac{6}{5}\right)=-\frac{6}{5}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Observed error | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $0$ | $0$ |
> | $3$ | $6/5$ | $0$ |
> | $6$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: gaussian-bayesian-inversion -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Observation** and the target is **Posterior mean**. At $-2$ the recorded value is $-1$. At $4$ it is $2$.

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
> | Observation | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $-1$ | $-1$ |
> | $0$ | $0$ | $0$ |
> | $4$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: correlation-in-measurement-uncertainty -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Correlation** and the target is **Variance of average**. At $-1$ the recorded value is $0$. At $1$ it is $1$.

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
> | Correlation | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $0$ | $0$ |
> | $0$ | $1/2$ | $1/2$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: related-work-and-contribution-evidence -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **New successes** and the target is **Rate difference**. At $1$ the recorded value is $-\frac{1}{4}$. At $4$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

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
> | New successes | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $-1/4$ | $-1/4$ |
> | $2$ | $0$ | $0$ |
> | $4$ | $1/2$ | $1/2$ |

[Original equation and plot](#worked-example)

<!-- unit: discrete-adjoint-for-terminal-control -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Subsequent doublings** and the target is **Terminal sensitivity**. At $0$ the recorded value is $1$. At $3$ it is $8$.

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
> | Subsequent doublings | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $10/3$ | $2$ |
> | $3$ | $8$ | $8$ |

[Original equation and plot](#worked-example)

<!-- unit: assumptions-and-aggregation-counterexamples -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **First group size** and the target is **Case-weighted improvement**. At $1$ the recorded value is $0$. At $3$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{4}.
> $$
>
> Uncover the recorded value, $\frac{1}{3}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{3}-\left(\frac{1}{4}\right)=\frac{1}{12}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | First group size | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $0$ | $0$ |
> | $2$ | $1/4$ | $1/3$ |
> | $3$ | $1/2$ | $1/2$ |

[Original equation and plot](#worked-example)

<!-- unit: scalar-kalman-data-assimilation -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Prior variance** and the target is **Kalman gain**. At $0$ the recorded value is $0$. At $3$ it is $\frac{3}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{4}.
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
> | Prior variance | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $1/4$ | $1/2$ |
> | $3$ | $3/4$ | $3/4$ |

[Original equation and plot](#worked-example)

<!-- unit: baselines-and-matched-compute-budgets -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Cost per run** and the target is **Completed runs**. At $2$ the recorded value is $6$. At $5$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{14}{3}.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(\frac{14}{3}\right)=-\frac{2}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Cost per run | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $6$ | $6$ |
> | $3$ | $14/3$ | $4$ |
> | $5$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: ablations-and-randomized-negative-controls -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Ablated score** and the target is **Score drop**. At $6$ the recorded value is $2$. At $9$ it is $-1$.

Draw a straight line between the two observations. What would it predict at the held-out input $8$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{2}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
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
> | Ablated score | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $6$ | $2$ | $2$ |
> | $8$ | $0$ | $0$ |
> | $9$ | $-1$ | $-1$ |

[Original equation and plot](#worked-example)

<!-- unit: seeds-uncertainty-and-paired-sign-tests -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Pairs** and the target is **All-positive probability**. At $2$ the recorded value is $\frac{1}{4}$. At $5$ it is $\frac{1}{32}$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{17}{96}.
> $$
>
> Uncover the recorded value, $\frac{1}{8}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{8}-\left(\frac{17}{96}\right)=-\frac{5}{96}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Pairs | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $1/4$ | $1/4$ |
> | $3$ | $17/96$ | $1/8$ |
> | $5$ | $1/32$ | $1/32$ |

[Original equation and plot](#worked-example)

<!-- unit: availability-leakage-and-reproducible-evaluation -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Arrival time** and the target is **Availability indicator**. At $3$ the recorded value is $1$. At $6$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $5$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{2}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{3}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{1}{3}\right)=\frac{2}{3}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Arrival time | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $3$ | $1$ | $1$ |
> | $5$ | $1/3$ | $1$ |
> | $6$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: dimensions-limits-and-convergence-checks -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Relative step size** and the target is **Relative error**. At $\frac{1}{4}$ the recorded value is $\frac{1}{16}$. At $1$ it is $1$.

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
> | Relative step size | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $1/16$ | $1/16$ |
> | $1/2$ | $3/8$ | $1/4$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: theorems-evidence-and-working-hypotheses -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Failed checks** and the target is **Observed pass rate**. At $0$ the recorded value is $1$. At $3$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2}{3}.
> $$
>
> Uncover the recorded value, $\frac{2}{3}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{2}{3}-\left(\frac{2}{3}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Failed checks | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $2/3$ | $2/3$ |
> | $3$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: negative-results-and-research-records -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Reported runs** and the target is **Reported mean**. At $1$ the recorded value is $1$. At $4$ it is $3$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{5}{3}.
> $$
>
> Uncover the recorded value, $\frac{3}{2}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{2}-\left(\frac{5}{3}\right)=-\frac{1}{6}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Reported runs | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $5/3$ | $3/2$ |
> | $4$ | $3$ | $3$ |

[Original equation and plot](#worked-example)
