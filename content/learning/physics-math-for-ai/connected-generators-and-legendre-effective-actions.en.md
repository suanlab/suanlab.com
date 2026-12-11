## 1. Ask what a small field changes

Picture a token with a score on each side. One side scores $+1$ and the other $-1$. Four readings of $+1,+1,+1,-1$ add up to two. The average is $\tfrac24=\tfrac12$. You can average half a point even though no individual reading ever scored half a point.

Now imagine a tiny physical system with these same two possible readings, a **spin**. A dial at its centre makes the two readings equally likely. Turning it to the right favours the positive reading. In this model we call the dial setting the **field** $h$, and write $m$ for the expected average. If the positive reading has probability $\tfrac34$, the expected score is $(+1)\tfrac34+(-1)\tfrac14=\tfrac12$. Any particular batch of four can still give a different mix.

**Turn the question around.** Where would you set the dial for an average of zero? At the centre, where the two readings are equally likely. For a mean of $\tfrac12$, turn it right until the positive and negative outcomes have odds of $3:1$. The same question arises when adjusting a model with two possible outputs to produce a chosen proportion of each.

To put a number on the dial, this model gives the two outcomes a weight ratio of $e^{2h}$. Odds of $3:1$ therefore need $h=\tfrac12\log 3$. In the next section the slope of a function $W$ gives the mean. The Legendre transform goes a step further and builds a new function $\Gamma$ of the mean. Reading its slope gives back the required field.

## 2. The connected generating function

Let $A_0(x)$ be the dimensionless zero-source action on a finite lattice. With $h$ coupled as $h\cdot x$, define

$$
Z(h)=\int e^{-A_0(x)+h\cdot x}\,dx,\qquad W(h)=\log Z(h)-\log Z(0).
$$

Thus $e^{W(h)}$ is the moment generating function of the zero-source Gibbs measure. For the positive quartic model, a quartic envelope bounds the integrand and its polynomial derivatives uniformly for sources in compact sets. This justifies differentiation under the integral. [Tong, Statistical Field Theory §2.2](https://davidtong.org/teaching/statistical-field-theory/sfthtml/S2).

## 3. Curvature measures response

Differentiating $W$ once inserts $x_i$. Differentiating the resulting ratio again also differentiates its denominator.

$$
\partial_i W=m_i=\mathbb E_h[x_i],\qquad
\partial_jm_i=\partial_{ij} W
 =\mathbb E_h[x_i x_j]-m_i m_j=\chi_{ij}.
$$

The subtraction removes the contribution from the means. For any direction $v$, $v^\mathsf T\chi v=\operatorname{Var}_h(v\cdot x)$. This proves convexity. Positive density throughout a finite-dimensional Euclidean space makes that variance positive for $v\ne 0$, because the linear observable varies across the support. The fourth derivative in a single direction is the fourth central moment minus three times the variance squared.

## 4. Trade source coordinates for mean coordinates

We started by finding the dial setting for a given mean. The Legendre transform goes further: it assigns a **new function value** to each slope. To calculate one, switch to a simpler model with the curve $W(h)=h^2/2$. Its slope $m$ equals $h$. Here $m$ is the slope of this new curve, so the range of means for the earlier two-state spin does not apply.

Choose a slope of $m=2$. The vertical gap between the straight line $2h$ through the origin and the curve $W(h)$ is $2h-h^2/2$. At $h=1$ the gap is $2-1/2=1.5$. At $h=2$ it is $4-2=2$, and at $h=3$ it falls back to $6-9/2=1.5$. Could another point give a larger gap? Rewrite it as $2-(h-2)^2/2$. A square is always nonnegative, so the largest gap is exactly two. Record that number as $\Gamma(2)=2$. Repeat for other slopes to build the function $\Gamma$. The symbol $\sup$ below denotes the least upper bound of the possible gaps.

Define the Legendre–Fenchel transform

$$
\Gamma(m)=\sup_h\{h\cdot m-W(h)\}.
$$

At an interior mean in the range of $\nabla W$, stationarity gives $m=\nabla W(h)$. Strict convexity makes the corresponding source unique. The tangent plane of $W$ at that source supports its graph, and the value of the transform is the negative intercept of that plane. [Berges, Tetradis and Wetterich, Eqs. 1.9–1.12](https://arxiv.org/html/hep-ph/0005122)

Differentiate $\Gamma=h(m)\cdot m-W(h(m))$. Terms containing $dh$ cancel since $\nabla W(h)=m$. Differentiating again and using the inverse function theorem gives

$$
\nabla_m\Gamma=h,\qquad
\nabla_m^2\Gamma=\chi(h)^{-1}.
$$

The inverse appears in the space of means. The microscopic Hessian $\nabla_x^2 A_0$ acts in configuration space and can have negative eigenvalues even when this effective curvature is positive.

## 5. Work through two exact examples

A centered Gaussian with positive definite precision $K$ gives $W(h)=h^\mathsf T K^{-1}h/2$ and $\Gamma(m)=m^\mathsf T K m/2$. Its inverse response is constant.

For one unbiased spin $s\in\{-1,1\}$, $W(h)=\log\cosh h$, $m=\tanh h$, and $\chi=1-m^2$. Inside $(-1,1)$, $h=\operatorname{artanh}m$ and

$$
\Gamma(m)=\tfrac{1+m}{2}\log(1+m)+\tfrac{1-m}{2}\log(1-m).
$$

The transform reaches $\log 2$ at either endpoint by continuity. A finite source reaches only interior means. Approaching saturation makes $\chi$ tend to zero and the effective curvature diverge. Outside $[-1,1]$ the transform is infinite.

## 6. A numerical quartic example

This Python exercise takes the mean as input. A bracketed solve searches for the source that produces it. Gauss–Legendre quadrature on a finite interval supplies numerical estimates. Compare different intervals and resolutions as in the preceding chapter.

```python
import numpy as np

def response(radius, panels):
    nodes, weights = np.polynomial.legendre.leggauss(panels)
    x, w = radius * nodes, radius * weights
    base = np.log(w) - 0.25*x**4 + 0.5*x**2

    def observe(h):
        logw = base + h*x
        offset = np.max(logw)
        p = np.exp(logw - offset)
        total = p.sum()
        p /= total
        mean = p @ x
        return offset + np.log(total), mean, p @ (x-mean)**2

    return observe

def invert(target, observe):
    lo, hi = -2.0, 2.0
    assert observe(lo)[1] <= target <= observe(hi)[1]
    for _ in range(50):
        mid = (lo + hi)/2
        if observe(mid)[1] < target:
            lo = mid
        else:
            hi = mid
    h = (lo + hi)/2
    logz, mean, chi = observe(h)
    return h, h*mean - logz + observe(0)[0], 1/chi

observe = response(6, 96)
target, step = 0.6, 1e-3
h, gamma, curvature = invert(target, observe)
slope = (invert(target+step, observe)[1] - invert(target-step, observe)[1])/(2*step)
np.testing.assert_allclose(slope, h, atol=2e-7, rtol=0)
np.testing.assert_allclose(
    [h, gamma, curvature], invert(target, response(7, 128)), atol=2e-8, rtol=0
)
print(h, gamma, curvature)
```

## 7. Constrained free energy and convex effective action

In the block chapter, fixing the block magnetization selected only microstates compatible with that value. The associated free energy is a negative logarithm of a restricted weight. For continuous coordinates it depends on the reference measure used for the resulting density. A finite-system constrained free energy can have two wells.

The Legendre transform first tilts the entire measure, then fixes its **expected** value by varying the source. It is convex because it is the supremum of affine functions of the mean. For the one-site quartic model, the negative log density up to a constant is $A_0(x)$, which has negative curvature at the origin. Its Legendre effective action has positive curvature there. The two operations answer different questions. If a physical field $H$ enters energy as $-H x$, our dimensionless source is $h=H/T$. At fixed $T$, the physical response $\partial m/\partial H$ is $\chi/T$.

## 8. When a saddle approximation is controlled

Consider $\int e^{-t(A_0(x)-h\cdot x)}\,dx$ with a large scale parameter $t$. If the tilted action has a unique, isolated, nondegenerate global minimum $x_*$, a leading saddle estimate retains the value at that minimum. The Gaussian fluctuation correction multiplies its weight by $(2\pi/t)^{n/2}/\sqrt{\det H_*}$, where $n$ is the dimension and $H_*$ is the Hessian there. Taking the logarithm introduces a determinant correction. A normalized generator also subtracts the zero-source logarithm.

If separated wells have comparable weights, include their contributions before taking the logarithm. If an eigenvalue of $H_*$ is small, check that neglected terms remain small over the fluctuation width. The finite quartic experiment evaluates the Gibbs integral directly and includes both wells.

## 9. What to check

- At zero source the even quartic model has zero mean and positive susceptibility. Explain the different symmetry of $x$ and $x^2$.
- At fixed target mean, read the source from the slope of $\Gamma$. For two targets, predict the ordering of their sources before calculating.
- Compare the quartic bare curvature $A_0''(0)=-1$ with $\Gamma''(0)>0$. The first is local in configuration space. The second includes fluctuations across both wells.
- In an energy-based model with a fixed reference measure, a source parameter likewise tilts the distribution. The mean gives the gradient of the log normalizer. The covariance gives its response matrix.
