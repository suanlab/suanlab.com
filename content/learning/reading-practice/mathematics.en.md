<!-- unit: vectors-and-forces -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Vertical force (N)** and the target is **Resultant magnitude (N)**. At $-4$ the recorded value is $5$. At $4$ it is $5$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=5.
> $$
>
> Uncover the recorded value, $3$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=3-\left(5\right)=-2.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Vertical force (N) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-4$ | $5$ | $5$ |
> | $0$ | $5$ | $3$ |
> | $4$ | $5$ | $5$ |

[Original equation and plot](#worked-example)

<!-- unit: inner-products -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Horizontal component** and the target is **Dot product**. At $-1$ the recorded value is $-1$. At $2$ it is $2$.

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
> | Horizontal component | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-1$ | $-1$ |
> | $0$ | $0$ | $0$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: linear-transforms -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Result** for two cases of **Output component**. The row “First” records $2$, and “Second” records $1$.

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
> | Output component | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | First | $2$ | $1$ |
> | Second | $1$ | $1$ |

[Original table and conditions](#calculate-by-row-and-check-by-column)

<!-- unit: least-squares -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Input xᵢ** and the target is **Squared residual**. At $1$ the recorded value is $\frac{1}{4}$. At $3$ it is $\frac{1}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{4}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{1}{4}\right)=\frac{3}{4}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Input xᵢ | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/4$ | $1/4$ |
> | $2$ | $1/4$ | $1$ |
> | $3$ | $1/4$ | $1/4$ |

[Original table and conditions](#check-the-starting-slope-05)

<!-- unit: eigenvalues -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Applications** and the target is **Length**. At $0$ the recorded value is $1$. At $3$ it is $8$.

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
> | Applications | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $10/3$ | $2$ |
> | $3$ | $8$ | $8$ |

[Original equation and plot](#worked-example)

<!-- unit: vector-spaces-rank -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Vertical component** and the target is **Rank**. At $-1$ the recorded value is $2$. At $1$ it is $2$.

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
> | Vertical component | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $2$ | $2$ |
> | $0$ | $2$ | $1$ |
> | $1$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: gradients -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Step k** and the target is **Loss L**. At $0$ the recorded value is $6$. At $3$ it is $0.41845703125$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{25433}{6144}.
> $$
>
> Uncover the recorded value, $\frac{17}{8}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{17}{8}-\left(\frac{25433}{6144}\right)=-\frac{12377}{6144}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Step k | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $6$ | $6$ |
> | $1$ | $25433/6144$ | $17/8$ |
> | $3$ | $0.41845703125$ | $0.41845703125$ |

[Original table and conditions](#the-second-step-and-the-loss-history)

<!-- unit: svd -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Squared matrix error** for two cases of **Rank-one map B**. The row “diag(3,0), ordinary SVD” records $1$, and “diag(0,1), task-weighted SVD” records $9$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(1\right)=1,\qquad \operatorname{sgn}\!\left(9\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Rank-one map B | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | diag(3,0), ordinary SVD | $1$ | $1$ |
> | diag(0,1), task-weighted SVD | $9$ | $1$ |

[Original table and conditions](#calculate-a-reversal-of-the-preferred-direction)

<!-- unit: determinants-traces -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Vertical scale** and the target is **Signed area factor**. At $-1$ the recorded value is $-2$. At $2$ it is $4$.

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
> | Vertical scale | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-2$ | $-2$ |
> | $0$ | $0$ | $0$ |
> | $2$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: positive-semidefinite-matrices -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **First coordinate** and the target is **Quadratic form**. At $-2$ the recorded value is $4$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $-1$? Check whether that input is actually halfway between the endpoints.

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
> | First coordinate | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $4$ | $4$ |
> | $-1$ | $3$ | $1$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: chain-rule -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Input** and the target is **Composite slope**. At $0$ the recorded value is $0$. At $2$ it is $16$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=8.
> $$
>
> Uncover the recorded value, $8$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=8-\left(8\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Input | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $8$ | $8$ |
> | $2$ | $16$ | $16$ |

[Original equation and plot](#worked-example)

<!-- unit: quadratic-forms-orders -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Proposed bound** and the target is **Minimum slack**. At $2$ the recorded value is $-1$. At $4$ it is $1$.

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
> | Proposed bound | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $-1$ | $-1$ |
> | $3$ | $0$ | $0$ |
> | $4$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: kronecker-products -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Second dimension** and the target is **Output dimension**. At $1$ the recorded value is $2$. At $3$ it is $6$.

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
> | Second dimension | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2$ | $2$ |
> | $2$ | $4$ | $4$ |
> | $3$ | $6$ | $6$ |

[Original equation and plot](#worked-example)

<!-- unit: jacobians -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Positive t** and the target is **f(t,t)/t on a fixed ray**. At $\frac{1}{32}$ the recorded value is $\frac{32}{1025}$. At $\frac{1}{2}$ it is $\frac{2}{5}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{8}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{538}{5125}.
> $$
>
> Uncover the recorded value, $\frac{8}{65}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{8}{65}-\left(\frac{538}{5125}\right)=\frac{1206}{66625}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Positive t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/32$ | $32/1025$ | $32/1025$ |
> | $1/8$ | $538/5125$ | $8/65$ |
> | $1/2$ | $2/5$ | $2/5$ |

[Original table and conditions](#a-continuous-function-with-every-directional-derivative-but-no-total-derivative)

<!-- unit: matrix-trace-logdet-derivatives -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Derivative of logdet** for two cases of **Free parameter**. The row “L₁₁” records $1$, and “L₂₂” records $\frac{2}{3}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(1\right)=1,\qquad \operatorname{sgn}\!\left(\frac{2}{3}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Free parameter | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | L₁₁ | $1$ | $1$ |
> | L₂₂ | $2/3$ | $1$ |

[Original table and conditions](#identify-the-actual-free-cholesky-parameters)

<!-- unit: groups-rings-fields -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Input residue** and the target is **Output residue**. At $0$ the recorded value is $3$. At $3$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{3}.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(\frac{7}{3}\right)=\frac{5}{3}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Input residue | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $3$ | $3$ |
> | $1$ | $7/3$ | $4$ |
> | $3$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: backpropagation -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Reference value** for two cases of **Quantity**. The row “$z$” records $\frac{1}{2}$, and “$\hat y$” records $1$.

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
> | Quantity | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | $z$ | $1/2$ | $1$ |
> | $\hat y$ | $1$ | $1$ |

[Original table and conditions](#forward-pass-record-values-before-differentiating)

<!-- unit: vector-fields-divergence-curl -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Rate per axis** and the target is **Divergence**. At $-1$ the recorded value is $-2$. At $2$ it is $4$.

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
> | Rate per axis | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-2$ | $-2$ |
> | $0$ | $0$ | $0$ |
> | $2$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: tensor-order-shapes -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Channels** and the target is **Entries**. At $1$ the recorded value is $6$. At $3$ it is $18$.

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
> | Channels | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $6$ | $6$ |
> | $2$ | $12$ | $12$ |
> | $3$ | $18$ | $18$ |

[Original equation and plot](#worked-example)

<!-- unit: homomorphisms-isomorphisms -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Integer** and the target is **Image**. At $1$ the recorded value is $1$. At $4$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2}{3}.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(\frac{2}{3}\right)=-\frac{2}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Integer | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $2/3$ | $0$ |
> | $4$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: modules-linear-actions -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Integer scalar** and the target is **Result residue**. At $0$ the recorded value is $0$. At $3$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2}{3}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{2}{3}\right)=\frac{4}{3}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Integer scalar | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $2/3$ | $2$ |
> | $3$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: algebraic-symmetries -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Coordinate** and the target is **Invariant feature**. At $-2$ the recorded value is $4$. At $2$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $-1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=4.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(4\right)=-3.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Coordinate | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $4$ | $4$ |
> | $-1$ | $4$ | $1$ |
> | $2$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: rips-homology-persistence -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Distance threshold** and the target is **Components**. At $0$ the recorded value is $3$. At $3$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{7}{3}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{7}{3}\right)=-\frac{1}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Distance threshold | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $3$ | $3$ |
> | $1$ | $7/3$ | $2$ |
> | $3$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: complex-polar-maps -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Quarter turns** and the target is **Imaginary part**. At $0$ the recorded value is $0$. At $3$ it is $-1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{1}{3}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(-\frac{1}{3}\right)=\frac{4}{3}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Quarter turns | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $-1/3$ | $1$ |
> | $3$ | $-1$ | $-1$ |

[Original equation and plot](#worked-example)

<!-- unit: tensor-indices-contractions -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Second weight** and the target is **Contraction**. At $0$ the recorded value is $2$. At $2$ it is $8$.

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
> | Second weight | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $2$ | $2$ |
> | $1$ | $5$ | $5$ |
> | $2$ | $8$ | $8$ |

[Original equation and plot](#worked-example)

<!-- unit: broadcasting-semantics -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Bias** and the target is **Row total**. At $0$ the recorded value is $4$. At $2$ it is $8$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | Bias | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $4$ | $4$ |
> | $1$ | $6$ | $6$ |
> | $2$ | $8$ | $8$ |

[Original equation and plot](#worked-example)

<!-- unit: tensor-symmetry-antisymmetry -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **X** for two cases of **Coordinate**. The row “(0,0,1)” records $1$, and “(0,1,0)” records $0$.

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
> | Coordinate | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (0,0,1) | $1$ | $1$ |
> | (0,1,0) | $0$ | $0$ |

[Original table and conditions](#exhibit-a-component-outside-the-two-full-symmetries)

<!-- unit: subgroups-quotients -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Additions** and the target is **Residue**. At $0$ the recorded value is $0$. At $3$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(0\right)=2.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Additions | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $0$ | $2$ |
> | $3$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: invariant-constructions -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Average of x²** for two cases of **Input**. The row “(1,2)” records $\frac{5}{2}$, and “(2,1)” records $\frac{5}{2}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{5}{2}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{5}{2}\right)=1.
> $$
>
> Even the original readings coincide. Distinguishing these conditions requires another observable or feature.
>
> | Input | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (1,2) | $5/2$ | $1$ |
> | (2,1) | $5/2$ | $1$ |

[Original table and conditions](#construct-a-feature-that-separates-every-c4-orbit)

<!-- unit: dihedral-group-actions -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Number of elements** for two cases of **Symmetry type**. The row “Identity” records $1$, and “Quarter turns” records $2$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(1\right)=1,\qquad \operatorname{sgn}\!\left(2\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Symmetry type | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Identity | $1$ | $1$ |
> | Quarter turns | $2$ | $1$ |

[Original table and conditions](#count-configurations-with-burnsides-lemma)

<!-- unit: limits-continuity-completeness -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Input** and the target is **Function value**. At $\frac{9}{10}$ the recorded value is $\frac{19}{10}$. At $\frac{11}{10}$ it is $\frac{21}{10}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{99}{100}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{9}{20},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{199}{100}.
> $$
>
> Uncover the recorded value, $\frac{199}{100}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{199}{100}-\left(\frac{199}{100}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Input | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $9/10$ | $19/10$ | $19/10$ |
> | $99/100$ | $199/100$ | $199/100$ |
> | $11/10$ | $21/10$ | $21/10$ |

[Original equation and plot](#worked-example)

<!-- unit: complex-linear-algebra -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Imaginary coefficient** and the target is **Squared norm**. At $0$ the recorded value is $1$. At $2$ it is $5$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=3.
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
> | Imaginary coefficient | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $3$ | $2$ |
> | $2$ | $5$ | $5$ |

[Original equation and plot](#worked-example)

<!-- unit: complex-signals-phase -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Phase (half turns)** and the target is **Combined intensity**. At $0$ the recorded value is $4$. At $\frac{3}{2}$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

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
> | Phase (half turns) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $4$ | $4$ |
> | $1/2$ | $10/3$ | $2$ |
> | $3/2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: multilinear-maps -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Common scale** and the target is **Product**. At $0$ the recorded value is $0$. At $2$ it is $24$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=12.
> $$
>
> Uncover the recorded value, $6$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=6-\left(12\right)=-6.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Common scale | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $12$ | $6$ |
> | $2$ | $24$ | $24$ |

[Original equation and plot](#worked-example)

<!-- unit: polynomials-finite-fields -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Residue** and the target is **Squared residue**. At $1$ the recorded value is $1$. At $4$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(1\right)=3.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Residue | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $1$ | $4$ |
> | $4$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: algebraic-representations-scope -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Squared distance from M** for two cases of **Required group**. The row “C4” records $1$, and “D4” records $\frac{3}{2}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(1\right)=1,\qquad \operatorname{sgn}\!\left(\frac{3}{2}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Required group | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | C4 | $1$ | $1$ |
> | D4 | $3/2$ | $1$ |

[Original table and conditions](#why-this-average-is-the-nearest-equivariant-matrix)

<!-- unit: invariance-equivariance-maps -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Input** and the target is **Feature**. At $-2$ the recorded value is $2$. At $2$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $-1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=2.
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
> | Input | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $2$ | $2$ |
> | $-1$ | $2$ | $1$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: differentiability-mean-value -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Displacement** and the target is **Secant slope**. At $-1$ the recorded value is $-1$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $-\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{9}{20},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{1}{10}.
> $$
>
> Uncover the recorded value, $-1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-1-\left(-\frac{1}{10}\right)=-\frac{9}{10}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Displacement | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-1$ | $-1$ |
> | $-1/10$ | $-1/10$ | $-1$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: compactness-extreme-values -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Right endpoint** and the target is **Maximum**. At $1$ the recorded value is $1$. At $3$ it is $3$.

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
> | Right endpoint | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $2$ | $2$ |
> | $3$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: tensor-cp-tucker -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Axis length** and the target is **Stored coefficients**. At $2$ the recorded value is $6$. At $4$ it is $12$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=9.
> $$
>
> Uncover the recorded value, $9$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=9-\left(9\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Axis length | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $6$ | $6$ |
> | $3$ | $9$ | $9$ |
> | $4$ | $12$ | $12$ |

[Original equation and plot](#worked-example)

<!-- unit: polynomial-systems -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Candidate** and the target is **Residual**. At $0$ the recorded value is $3$. At $3$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | Candidate | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $3$ | $3$ |
> | $1$ | $2$ | $0$ |
> | $3$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: integration-fundamental-theorem -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Time** and the target is **Distance**. At $0$ the recorded value is $0$. At $3$ it is $9$.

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
> | Time | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $3$ | $1$ |
> | $3$ | $9$ | $9$ |

[Original equation and plot](#worked-example)

<!-- unit: series-convergence-tests -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Terms included** and the target is **Tail sum**. At $1$ the recorded value is $\frac{1}{2}$. At $4$ it is $\frac{1}{16}$.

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
> | Terms included | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1/2$ |
> | $2$ | $17/48$ | $1/4$ |
> | $4$ | $1/16$ | $1/16$ |

[Original equation and plot](#worked-example)

<!-- unit: convexity-first-order -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Input** and the target is **Height above tangent**. At $0$ the recorded value is $1$. At $3$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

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
> | Input | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $2$ | $0$ |
> | $3$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: implicit-inverse-functions -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Squared input** and the target is **Inverse slope**. At $1$ the recorded value is $\frac{1}{2}$. At $9$ it is $\frac{1}{6}$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{8},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{3}{8}.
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
> | Squared input | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1/2$ |
> | $4$ | $3/8$ | $1/4$ |
> | $9$ | $1/6$ | $1/6$ |

[Original equation and plot](#worked-example)

<!-- unit: cauchy-riemann-holomorphic -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Limit** for two cases of **Approach h**. The row “t, real t→0” records $0$, and “t+it², real t→0” records $\frac{1}{2}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(0\right)=0,\qquad \operatorname{sgn}\!\left(\frac{1}{2}\right)=1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | Approach h | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | t, real t→0 | $0$ | $0$ |
> | t+it², real t→0 | $1/2$ | $1$ |

[Original table and conditions](#a-continuous-counterexample-with-cr-at-one-point)

<!-- unit: tensor-trains -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Stored core scalars** for two cases of **Physical-axis order**. The row “(i,j,k,l)” records $40$, and “(i,k,j,l)” records $16$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(40\right)=1,\qquad \operatorname{sgn}\!\left(16\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Physical-axis order | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (i,j,k,l) | $40$ | $1$ |
> | (i,k,j,l) | $16$ | $1$ |

[Original table and conditions](#change-the-ordering-and-calculate-the-ranks)

<!-- unit: tensor-low-rank-approximation -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **ε** and the target is **Norm of the second CP term**. At $\frac{1}{32}$ the recorded value is $32$. At $\frac{1}{2}$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{8}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=26.
> $$
>
> Uncover the recorded value, $8$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=8-\left(26\right)=-18.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | ε | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/32$ | $32$ | $32$ |
> | $1/8$ | $26$ | $8$ |
> | $1/2$ | $2$ | $2$ |

[Original table and conditions](#observe-growing-terms-despite-a-bounded-answer)

<!-- unit: finite-topology-continuity -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Continuous maps to discrete Y** for two cases of **Source topology**. The row “Indiscrete” records $2$, and “Discrete” records $8$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(2\right)=1,\qquad \operatorname{sgn}\!\left(8\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Source topology | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Indiscrete | $2$ | $1$ |
> | Discrete | $8$ | $1$ |

[Original table and conditions](#why-the-finite-component-algorithm-works)

<!-- unit: taylor-remainders -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Displacement** and the target is **Approximation error**. At $0$ the recorded value is $0$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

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
> | Displacement | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/4$ | $1/4$ | $1/16$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: pointwise-uniform-convergence -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Exponent** and the target is **Error at one half**. At $1$ the recorded value is $\frac{1}{2}$. At $4$ it is $\frac{1}{16}$.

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
> | Exponent | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1/2$ |
> | $2$ | $17/48$ | $1/4$ |
> | $4$ | $1/16$ | $1/16$ |

[Original equation and plot](#worked-example)

<!-- unit: line-surface-volume-integrals -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Width** and the target is **Surface integral**. At $1$ the recorded value is $1$. At $3$ it is $3$.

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
> | Width | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $2$ | $2$ |
> | $3$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: wirtinger-gradients -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Real position** and the target is **Conjugate derivative**. At $-1$ the recorded value is $-1$. At $1$ it is $1$.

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
> | Real position | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-1$ | $-1$ |
> | $0$ | $0$ | $0$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: tensor-networks-contraction -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Bond dimension** and the target is **Products per entry**. At $2$ the recorded value is $2$. At $4$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=3.
> $$
>
> Uncover the recorded value, $3$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=3-\left(3\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Bond dimension | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $2$ | $2$ |
> | $3$ | $3$ | $3$ |
> | $4$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: normed-banach-hilbert -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **ℓ¹ norm**. At $4$ the recorded value is $2$. At $64$ it is $8$.

Draw a straight line between the two observations. What would it predict at the held-out input $16$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{16}{5}.
> $$
>
> Uncover the recorded value, $4$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=4-\left(\frac{16}{5}\right)=\frac{4}{5}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $4$ | $2$ | $2$ |
> | $16$ | $16/5$ | $4$ |
> | $64$ | $8$ | $8$ |

[Original table and conditions](#inspect-constants-in-finite-dimensional-norm-equivalence)

<!-- unit: fourier-series-transform -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Odd terms M** and the target is **First maximum**. At $1$ the recorded value is $1.27323954$. At $64$ it is $1.17900009$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{21},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{888126363}{700000000}.
> $$
>
> Uncover the recorded value, $1.18422513$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{118422513}{100000000}-\left(\frac{888126363}{700000000}\right)=-\frac{14792193}{175000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Odd terms M | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1.27323954$ | $1.27323954$ |
> | $4$ | $888126363/700000000$ | $1.18422513$ |
> | $64$ | $1.17900009$ | $1.17900009$ |

[Original table and conditions](#derive-the-nonvanishing-gibbs-overshoot-on-a-shrinking-scale)

<!-- unit: circle-manifold-charts -->
<!-- holdout 2,0,1 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **t** and the target is **u**. At $-2$ the recorded value is $-\frac{1}{2}$. At $2$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{4}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{1}{4}\right)=\frac{3}{4}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $-1/2$ | $-1/2$ |
> | $1$ | $1/4$ | $1$ |
> | $2$ | $1/2$ | $1/2$ |

[Original table and conditions](#derive-a-metric-instead-of-measuring-coordinate-size)

<!-- unit: limits-integration-interchange -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Index n** and the target is **Variance of the sample mean**. At $4$ the recorded value is $\frac{5}{24}$. At $64$ it is $\frac{125}{24}$.

Draw a straight line between the two observations. What would it predict at the held-out input $16$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{29}{24}.
> $$
>
> Uncover the recorded value, $\frac{29}{24}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{29}{24}-\left(\frac{29}{24}\right)=0.
> $$
>
> The straight line matches this recorded observation. One match does not establish a linear law at other inputs or under different experimental conditions.
>
> | Index n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $4$ | $5/24$ | $5/24$ |
> | $16$ | $29/24$ | $29/24$ |
> | $64$ | $125/24$ | $125/24$ |

[Original table and conditions](#estimate-the-same-area-from-random-inputs)

<!-- unit: gauss-stokes-theorems -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Constant divergence** and the target is **Net outward flux**. At $-1$ the recorded value is $-1$. At $2$ it is $2$.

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
> | Constant divergence | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-1$ | $-1$ |
> | $0$ | $0$ | $0$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: higher-order-autodiff -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **vᵀHv** for two cases of **v**. The row “(1,1)” records $2$, and “(1,−1)” records $-2$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(2\right)=1,\qquad \operatorname{sgn}\!\left(-2\right)=-1.
> $$
>
> These cases produce different symbols. That distinguishes this pair, while other rows sharing a sign could still be indistinguishable.
>
> | v | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (1,1) | $2$ | $1$ |
> | (1,−1) | $-2$ | $-1$ |

[Original table and conditions](#enumerate-the-reference-and-interpret-its-curvature)

<!-- unit: complex-contour-integrals -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Turns** and the target is **Normalized integral**. At $1$ the recorded value is $1$. At $3$ it is $3$.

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
> | Turns | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $2$ | $2$ |
> | $3$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: tensor-storage-cost -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Axis length** and the target is **Stored entries**. At $1$ the recorded value is $1$. At $4$ it is $64$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=22.
> $$
>
> Uncover the recorded value, $8$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=8-\left(22\right)=-14.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Axis length | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $22$ | $8$ |
> | $4$ | $64$ | $64$ |

[Original equation and plot](#worked-example)

<!-- unit: bounded-compact-operators -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Basis index** and the target is **Output norm**. At $1$ the recorded value is $1$. At $8$ it is $\frac{1}{8}$.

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
> | Basis index | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $7/8$ | $1/2$ |
> | $8$ | $1/8$ | $1/8$ |

[Original equation and plot](#worked-example)

<!-- unit: dual-functionals-evaluation -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **m** and the target is **Spike H¹ norm**. At $1$ the recorded value is $1.154701$. At $16$ it is $4.002603$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{8621407}{5000000}.
> $$
>
> Uncover the recorded value, $2.020726$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1010363}{500000}-\left(\frac{8621407}{5000000}\right)=\frac{1482223}{5000000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | m | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1.154701$ | $1.154701$ |
> | $4$ | $1.7242814$ | $2.020726$ |
> | $16$ | $4.002603$ | $4.002603$ |

[Original table and conditions](#narrower-sensors-have-larger-measurement-norms)

<!-- unit: convolution-boundary-theorem -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Padding value** and the target is **First output**. At $-1$ the recorded value is $0$. At $1$ it is $1$.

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
> | Padding value | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $0$ | $0$ |
> | $0$ | $1/2$ | $1/2$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: sampling-aliasing -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Frequency (cycles per sample)** and the target is **Value at time one**. At $0$ the recorded value is $1$. At $\frac{3}{2}$ it is $-1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{3}.
> $$
>
> Uncover the recorded value, $-1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-1-\left(\frac{1}{3}\right)=-\frac{4}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Frequency (cycles per sample) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $1/3$ | $-1$ |
> | $3/2$ | $-1$ | $-1$ |

[Original equation and plot](#worked-example)

<!-- unit: circle-metrics-geodesics -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Forward distance** and the target is **Geodesic distance**. At $0$ the recorded value is $0$. At $6$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2}{3}.
> $$
>
> Uncover the recorded value, $2$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=2-\left(\frac{2}{3}\right)=\frac{4}{3}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Forward distance | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $2$ | $2/3$ | $2$ |
> | $6$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: embeddings-immersions-cusps -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **p/q** and the target is **Distance to f(0), approximately**. At $\frac{99}{70}$ the recorded value is $0.032$. At $\frac{3}{2}$ it is $1.027$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{17}{12}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{36},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2147}{36000}.
> $$
>
> Uncover the recorded value, $0.185$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{37}{200}-\left(\frac{2147}{36000}\right)=\frac{4513}{36000}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | p/q | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $99/70$ | $0.032$ | $0.032$ |
> | $17/12$ | $2147/36000$ | $0.185$ |
> | $3/2$ | $1.027$ | $1.027$ |

[Original table and conditions](#why-global-hypotheses-cannot-be-replaced-by-rank)

<!-- unit: persistence-stability-conditions -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Observation scale** and the target is **Live loops**. At $\frac{1}{2}$ the recorded value is $0$. At $2$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=0.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(0\right)=1.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Observation scale | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $0$ | $0$ |
> | $1$ | $0$ | $1$ |
> | $2$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: residues-winding -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **Inside normalized error**. At $32$ the recorded value is $0.420283$. At $512$ it is $0.00579$.

Draw a straight line between the two observations. What would it predict at the held-out input $128$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{843461}{2500000}.
> $$
>
> Uncover the recorded value, $0.216455$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{43291}{200000}-\left(\frac{843461}{2500000}\right)=-\frac{604647}{5000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $32$ | $0.420283$ | $0.420283$ |
> | $128$ | $0.3373844$ | $0.216455$ |
> | $512$ | $0.00579$ | $0.00579$ |

[Original table and conditions](#quantify-the-midpoint-error-near-a-pole)

<!-- unit: orthogonal-hilbert-projections -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Squared L² residual** for two cases of **Method, a=1**. The row “Orthogonal {1,x}” records $\frac{8}{45}$, and “Nonorthogonal, use b directly” records $\frac{784}{135}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{8}{45}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{784}{135}\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Method, a=1 | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Orthogonal {1,x} | $8/45$ | $1$ |
> | Nonorthogonal, use b directly | $784/135$ | $1$ |

[Original table and conditions](#changing-basis-preserves-the-optimal-function)

<!-- unit: distributions-test-functions -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Point-mass location** and the target is **Action on test function**. At $-1$ the recorded value is $1$. At $2$ it is $4$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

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
> | Point-mass location | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $1$ | $1$ |
> | $0$ | $2$ | $0$ |
> | $2$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: integral-kernel-operators -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Input height** and the target is **Output value**. At $0$ the recorded value is $0$. At $2$ it is $4$.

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
> | Input height | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $2$ | $2$ |
> | $2$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: dft-fft-algorithms -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Padded transform length L** and the target is **Strongest sampled frequency, Hz**. At $8$ the recorded value is $1$. At $128$ it is $\frac{5}{4}$.

Draw a straight line between the two observations. What would it predict at the held-out input $32$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{21}{20}.
> $$
>
> Uncover the recorded value, $\frac{5}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5}{4}-\left(\frac{21}{20}\right)=\frac{1}{5}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Padded transform length L | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $8$ | $1$ | $1$ |
> | $32$ | $21/20$ | $5/4$ |
> | $128$ | $5/4$ | $5/4$ |

[Original table and conditions](#zero-padding-changes-where-the-spectrum-is-sampled)

<!-- unit: fir-frequency-response -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Frequency (units of $\pi$)** and the target is **Squared gain**. At $0$ the recorded value is $1$. At $1$ it is $0$.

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
> | Frequency (units of $\pi$) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $1/2$ | $1/2$ |
> | $1$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: tangent-cotangent-pairing -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **J** and the target is **Metric**. At $\frac{1}{2}$ the recorded value is $4$. At $\frac{3}{2}$ it is $\frac{4}{9}$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{2},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{20}{9}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{20}{9}\right)=-\frac{11}{9}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | J | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/2$ | $4$ | $4$ |
> | $1$ | $20/9$ | $1$ |
> | $3/2$ | $4/9$ | $4/9$ |

[Original table and conditions](#the-chain-rule-explains-reciprocal-transformation)

<!-- unit: differential-forms-stokes -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Area** and the target is **Circulation**. At $1$ the recorded value is $2$. At $3$ it is $6$.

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
> | Area | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $2$ | $2$ |
> | $2$ | $4$ | $4$ |
> | $3$ | $6$ | $6$ |

[Original equation and plot](#worked-example)

<!-- unit: analytic-functions-singularities -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Distance to pole** and the target is **Magnitude**. At $\frac{1}{4}$ the recorded value is $4$. At $1$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{2}$? Check whether that input is actually halfway between the endpoints.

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
> | Distance to pole | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $4$ | $4$ |
> | $1/2$ | $3$ | $2$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: spectral-theorem-conditions -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **h** and the target is **Height**. At $\frac{1}{64}$ the recorded value is $5.656854$. At $\frac{1}{4}$ it is $1.414214$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{16}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{2404163}{500000}.
> $$
>
> Uncover the recorded value, $2.828427$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{2828427}{1000000}-\left(\frac{2404163}{500000}\right)=-\frac{1979899}{1000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | h | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/64$ | $5.656854$ | $5.656854$ |
> | $1/16$ | $4.808326$ | $2.828427$ |
> | $1/4$ | $1.414214$ | $1.414214$ |

[Original table and conditions](#unit-norm-functions-concentrating-near-one-point)

<!-- unit: weak-derivatives-sobolev -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Position** and the target is **Slope**. At $-2$ the recorded value is $-1$. At $2$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $-1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=-\frac{1}{2}.
> $$
>
> Uncover the recorded value, $-1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-1-\left(-\frac{1}{2}\right)=-\frac{1}{2}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Position | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $-1$ | $-1$ |
> | $-1$ | $-1/2$ | $-1$ |
> | $2$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: finite-infinite-approximations -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Retained modes** and the target is **Total error bound**. At $1$ the recorded value is $\frac{17}{16}$. At $8$ it is $\frac{5}{8}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=1.
> $$
>
> Uncover the recorded value, $\frac{5}{8}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{5}{8}-\left(1\right)=-\frac{3}{8}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Retained modes | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $17/16$ | $17/16$ |
> | $2$ | $1$ | $5/8$ |
> | $8$ | $5/8$ | $5/8$ |

[Original equation and plot](#worked-example)

<!-- unit: stft-haar-localization -->
<!-- sign 0,3 -->

### Can a simpler observation distinguish two cases?

Read **Hop R** for two cases of **Window applied at analysis and synthesis**. The row “Periodic Hann, denominator L” records $4$, and “Periodic Hann without overlap” records $8$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(4\right)=1,\qquad \operatorname{sgn}\!\left(8\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Window applied at analysis and synthesis | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Periodic Hann, denominator L | $4$ | $1$ |
> | Periodic Hann without overlap | $8$ | $1$ |

[Original table and conditions](#derive-an-inverse-window-condition-instead-of-assuming-it)

<!-- unit: parseval-normalization -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **N** and the target is **Time energy**. At $4$ the recorded value is $6$. At $16$ it is $24$.

Draw a straight line between the two observations. What would it predict at the held-out input $8$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=12.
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
> | N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $4$ | $6$ | $6$ |
> | $8$ | $12$ | $12$ |
> | $16$ | $24$ | $24$ |

[Original table and conditions](#weight-the-missing-real-spectrum-conjugate-bins)

<!-- unit: sphere-connection-holonomy -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Area (steradians)** and the target is **Angle (radians)**. At $\frac{1}{4}$ the recorded value is $\frac{1}{4}$. At $1$ it is $1$.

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
> | Area (steradians) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1/4$ | $1/4$ | $1/4$ |
> | $1/2$ | $1/2$ | $1/2$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: coordinate-invariant-metrics -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Coordinate scale** and the target is **Metric component**. At $1$ the recorded value is $1$. At $4$ it is $\frac{1}{16}$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{11}{16}.
> $$
>
> Uncover the recorded value, $\frac{1}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{1}{4}-\left(\frac{11}{16}\right)=-\frac{7}{16}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Coordinate scale | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $11/16$ | $1/4$ |
> | $4$ | $1/16$ | $1/16$ |

[Original equation and plot](#worked-example)

<!-- unit: cyclic-real-irreducibles -->
<!-- sign 0,2 -->

### Can a simpler observation distinguish two cases?

Read **Rank** for two cases of **Projector**. The row “E₀” records $1$, and “Ecs” records $2$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(1\right)=1,\qquad \operatorname{sgn}\!\left(2\right)=1.
> $$
>
> Distinct readings collapse to the same symbol. A model given only the sign cannot recover the difference between these cases.
>
> | Projector | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | E₀ | $1$ | $1$ |
> | Ecs | $2$ | $1$ |

[Original table and conditions](#construct-invariant-complements-and-projectors)

<!-- unit: lie-brackets-commutators -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Vertical-field slope** and the target is **Vertical bracket component**. At $-1$ the recorded value is $-1$. At $2$ it is $2$.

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
> | Vertical-field slope | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-1$ | $-1$ |
> | $0$ | $0$ | $0$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: analytic-continuation-branches -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Windings** and the target is **Continued value**. At $0$ the recorded value is $1$. At $3$ it is $-1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{3},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{3}.
> $$
>
> Uncover the recorded value, $-1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=-1-\left(\frac{1}{3}\right)=-\frac{4}{3}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Windings | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1$ | $1/3$ | $-1$ |
> | $3$ | $-1$ | $-1$ |

[Original equation and plot](#worked-example)

<!-- unit: polynomial-spline-approximation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Position** and the target is **Interpolant minus truth**. At $0$ the recorded value is $0$. At $1$ it is $0$.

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
> | Position | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/4$ | $0$ | $3/16$ |
> | $1$ | $0$ | $0$ |

[Original equation and plot](#worked-example)

<!-- unit: rkhs-mercer-features -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Second input** and the target is **Kernel value**. At $-1$ the recorded value is $-1$. At $2$ it is $5$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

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
> | Second input | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-1$ | $-1$ |
> | $0$ | $1$ | $1$ |
> | $2$ | $5$ | $5$ |

[Original equation and plot](#worked-example)

<!-- unit: gaussian-time-frequency-localization -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **κ at σ=1** and the target is **Time standard deviation**. At $0$ the recorded value is $1$. At $2$ it is $1$.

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
> | κ at σ=1 | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $1$ | $1$ |
> | $1/2$ | $1$ | $1$ |
> | $2$ | $1$ | $1$ |

[Original table and conditions](#a-chirp-keeps-the-time-width-but-broadens-frequency)

<!-- unit: inverse-filtering-regularization -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Penalty** and the target is **Recovery gain**. At $0$ the recorded value is $2$. At $\frac{3}{4}$ it is $\frac{1}{2}$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{4}$? Check whether that input is actually halfway between the endpoints.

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
> | Penalty | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $2$ | $2$ |
> | $1/4$ | $3/2$ | $1$ |
> | $3/4$ | $1/2$ | $1/2$ |

[Original equation and plot](#worked-example)

<!-- unit: rigid-rotation-translation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Translation length** and the target is **Final height**. At $0$ the recorded value is $0$. At $3$ it is $3$.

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
> | Translation length | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $1$ | $1$ |
> | $3$ | $3$ | $3$ |

[Original equation and plot](#worked-example)

<!-- unit: local-gauge-transport -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Frame difference (radians)** and the target is **Coordinate angle**. At $-1$ the recorded value is $-1$. At $1$ it is $1$.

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
> | Frame difference (radians) | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-1$ | $-1$ | $-1$ |
> | $0$ | $0$ | $0$ |
> | $1$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: reynolds-symmetry-constraints -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Input** and the target is **Symmetrized output**. At $-2$ the recorded value is $2$. At $2$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $0$? Check whether that input is actually halfway between the endpoints.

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
> | Input | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $-2$ | $2$ | $2$ |
> | $0$ | $2$ | $2$ |
> | $2$ | $2$ | $2$ |

[Original equation and plot](#worked-example)

<!-- unit: symmetric-tensor-representations -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Dimension** for two cases of **Three-dimensional block**. The row “Scalar identity” records $1$, and “Antisymmetric” records $3$.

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
> | Three-dimensional block | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | Scalar identity | $1$ | $1$ |
> | Antisymmetric | $3$ | $1$ |

[Original table and conditions](#from-two-index-products-to-scalar-vector-and-higher-order-blocks)

<!-- unit: universal-approximation-conditions -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Intervals n** and the target is **Exact uniform-grid error**. At $2$ the recorded value is $\frac{2}{9}$. At $6$ it is $0$.

Draw a straight line between the two observations. What would it predict at the held-out input $3$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{6}.
> $$
>
> Uncover the recorded value, $0$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=0-\left(\frac{1}{6}\right)=-\frac{1}{6}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Intervals n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $2$ | $2/9$ | $2/9$ |
> | $3$ | $1/6$ | $0$ |
> | $6$ | $0$ | $0$ |

[Original table and conditions](#knot-placement-can-matter-more-than-a-larger-uniform-width)

<!-- unit: representer-span-penalty -->
<!-- sign 0,1 -->

### Can a simpler observation distinguish two cases?

Read **Objective** for two cases of **Coefficients (α₁,α₂)**. The row “(4/5,0)” records $\frac{2}{5}$, and “(0,4/5)” records $\frac{2}{5}$.

Suppose a sensor discards the value and records just one of three symbols: negative, zero or positive. Could you recover the row from that symbol alone?

> [!solution]
> Encode negative as −1, zero as 0 and positive as +1.
>
> $$
> \operatorname{sgn}\!\left(\frac{2}{5}\right)=1,\qquad \operatorname{sgn}\!\left(\frac{2}{5}\right)=1.
> $$
>
> Even the original readings coincide. Distinguishing these conditions requires another observable or feature.
>
> | Coefficients (α₁,α₂) | Recorded value | Logged sign |
> | --- | ---: | ---: |
> | (4/5,0) | $2/5$ | $1$ |
> | (0,4/5) | $2/5$ | $1$ |

[Original table and conditions](#a-unique-function-may-still-have-several-coefficient-vectors)

<!-- unit: random-feature-kernel-approximation -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Feature samples** and the target is **Variance of mean**. At $1$ the recorded value is $1$. At $8$ it is $\frac{1}{8}$.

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
> | Feature samples | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1$ | $1$ |
> | $2$ | $7/8$ | $1/2$ |
> | $8$ | $1/8$ | $1/8$ |

[Original equation and plot](#worked-example)

<!-- unit: expressiveness-sample-efficiency -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **iid observations n** and the target is **Exact expected classification error**. At $1$ the recorded value is $\frac{3}{8}$. At $6$ it is $0.0889892578125$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{13017}{40960}.
> $$
>
> Uncover the recorded value, $\frac{9}{32}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{9}{32}-\left(\frac{13017}{40960}\right)=-\frac{1497}{40960}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | iid observations n | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $3/8$ | $3/8$ |
> | $2$ | $0.3177978515625$ | $9/32$ |
> | $6$ | $0.0889892578125$ | $0.0889892578125$ |

[Original table and conditions](#enumerate-a-fixed-finite-classification-problem)

<!-- unit: laplace-z-convergence -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Symmetric tail cutoff N** and the target is **Partial DC sum**. At $1$ the recorded value is $\frac{1}{2}$. At $8$ it is $0.99609375$.

Draw a straight line between the two observations. What would it predict at the held-out input $2$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{7},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1023}{1792}.
> $$
>
> Uncover the recorded value, $\frac{3}{4}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{3}{4}-\left(\frac{1023}{1792}\right)=\frac{321}{1792}.
> $$
>
> The positive residual means the line underpredicted. Fitting both endpoints exactly still leaves an error at the held-out condition.
>
> | Symmetric tail cutoff N | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/2$ | $1/2$ |
> | $2$ | $1023/1792$ | $3/4$ |
> | $8$ | $0.99609375$ | $0.99609375$ |

[Original table and conditions](#derive-a-two-sided-stable-response-from-an-annular-roc)

<!-- unit: generators-twist-exponentials -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Turns** and the target is **Axial displacement (cm)**. At $0$ the recorded value is $0$. At $2$ it is $4$.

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
> | Turns | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1/2$ | $1$ | $1$ |
> | $2$ | $4$ | $4$ |

[Original equation and plot](#worked-example)

<!-- unit: gram-invariants-chirality -->
<!-- holdout 2,1,0 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **h** and the target is **Mirror displacement**. At $0.001$ the recorded value is $0.002$. At $1$ it is $2$.

Draw a straight line between the two observations. What would it predict at the held-out input $\frac{1}{10}$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{11}{111},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{1}{5}.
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
> | h | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0.001$ | $0.002$ | $0.002$ |
> | $1/10$ | $1/5$ | $1/5$ |
> | $1$ | $2$ | $2$ |

[Original table and conditions](#rank-determines-when-a-reflection-ambiguity-is-real)

<!-- unit: kernel-ridge-regression -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Penalty** and the target is **Fitted response**. At $0$ the recorded value is $6$. At $5$ it is $1$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{5},\qquad \widehat y_m=(1-w)y_a+wy_b=5.
> $$
>
> Uncover the recorded value, $3$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=3-\left(5\right)=-2.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Penalty | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $6$ | $6$ |
> | $1$ | $5$ | $3$ |
> | $5$ | $1$ | $1$ |

[Original equation and plot](#worked-example)

<!-- unit: gaussian-process-posteriors -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Noise variance** and the target is **Posterior variance**. At $0$ the recorded value is $0$. At $3$ it is $\frac{3}{4}$.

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
> | Noise variance | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $0$ | $0$ |
> | $1$ | $1/4$ | $1/2$ |
> | $3$ | $3/4$ | $3/4$ |

[Original equation and plot](#worked-example)

<!-- unit: ntk-linearized-training -->
<!-- holdout 0,1,2 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **η** and the target is **First residual after 4 steps**. At $1$ the recorded value is $\frac{1}{16}$. At $5$ it is $\frac{81}{16}$.

Draw a straight line between the two observations. What would it predict at the held-out input $4$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{3}{4},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{61}{16}.
> $$
>
> Uncover the recorded value, $1$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=1-\left(\frac{61}{16}\right)=-\frac{45}{16}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | η | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $1$ | $1/16$ | $1/16$ |
> | $4$ | $61/16$ | $1$ |
> | $5$ | $81/16$ | $81/16$ |

[Original table and conditions](#derive-the-spectral-stability-condition-and-its-nullspace-limit)

<!-- unit: approximation-estimation-optimization-errors -->
<!-- holdout 0,1,3 -->

### Hold out an observation and predict it

Test a small predictive model on this chapter’s example. The input is **Steps t** and the target is **Expected population risk**. At $0$ the recorded value is $2$. At $16$ it is $1.062498$.

Draw a straight line between the two observations. What would it predict at the held-out input $1$? Check whether that input is actually halfway between the endpoints.

> [!solution]
> Find the fraction of the horizontal interval covered. Use that fraction to weight the endpoint values.
>
> $$
> w=\frac{x_m-x_a}{x_b-x_a}=\frac{1}{16},\qquad \widehat y_m=(1-w)y_a+wy_b=\frac{15531249}{8000000}.
> $$
>
> Uncover the recorded value, $\frac{81}{64}$. Subtract the prediction from that observation to get the residual.
>
> $$
> r=y_m-\widehat y_m=\frac{81}{64}-\left(\frac{15531249}{8000000}\right)=-\frac{5406249}{8000000}.
> $$
>
> The negative residual means the line overpredicted. A model that fits both endpoints still needs a separate check at an intermediate observation.
>
> | Steps t | Linear prediction | Recorded value |
> | --- | ---: | ---: |
> | $0$ | $2$ | $2$ |
> | $1$ | $1.941406125$ | $81/64$ |
> | $16$ | $1.062498$ | $1.062498$ |

[Original table and conditions](#average-the-optimization-path-over-all-training-datasets)
