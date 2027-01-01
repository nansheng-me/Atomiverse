# Paired QMC ratio errors

Use `ratio_error(x, y)` on two columns from the same independent, equally
weighted blocks. Entry `i` in each column must refer to the same block.
The CPU function returns the ratio of sums and its jackknife standard error,
both in units of the numerator divided by the denominator.

Run from the worktree root with the local research interpreter.

```bash
source <(grep '^py=' qc_research/check.sh)
d=qc_research/r98-qmc-ratio-errors
PYTHONPATH="$d" "$py" -B - <<'PY'
from ratio import ratio_error

x = (2, 4, 5, 9)
y = (1, 2, 3, 4)
print(ratio_error(x, y))        # (2.0, 0.18982403237026158)
print(ratio_error(x, y[::-1]))  # (2.0, 1.1176546310427846)
PY
"$py" -B "$d/pin.py"
bash qc_research/check.sh r98-qmc-ratio-errors
```

## Estimator and limits

Let $X=\sum_i x_i$ and $Y=\sum_i y_i$. Delete both entries of block $i$
together. With $n\ge 2$ blocks, the reported quantities are

$$
R=X/Y,\qquad r_i=(X-x_i)/(Y-y_i),\qquad
\bar r=\frac{1}{n}\sum_i r_i,\qquad
\mathrm{SE}=\sqrt{\frac{n-1}{n}\sum_i(r_i-\bar r)^2}.
$$

Supply equal-length iterables of finite real numbers. For the full sample
first, then for each retained set $S$, the function raises `ValueError` if

$$
\left|\sum_{i\in S}y_i\right| \le 10^{-12}\sum_{i\in S}|y_i|.
$$

This relative cutoff detects cancellation and all-zero denominators.
Negative totals are valid. A refusal identifies the full sample or the
zero-based deleted index. No replicate is dropped or denominator clipped.
The cutoff controls division only. An accepted estimate can still have
large uncertainty. Choose independent blocks before calling the function.
It does not estimate autocorrelation times or correct unequal weights.

Inputs and results must fit binary64. A nonfinite ratio raises
`ValueError`. The CPU converts each binary64 input to an exact fraction,
then subtracts each block from the totals to obtain the retained sums.
Comparing $10^{12}|Y-y_i|$ with $\sum_j|y_j|-|y_i|$ in exact arithmetic
keeps equality on the refusal side of the cutoff.

The CPU forms $d_i=r_i-r_0$ exactly. Since $d_i-\bar d=r_i-\bar r$,
this preserves the spread even when the ratios would round to the same
float. For example, with $x=(2^{52},2^{52},2^{52}+1)$ and $y=(1,1,1)$,
the offsets are $(0,0,-1/2)$ and the standard error is $1/3$.
The calculation scales the offsets by a common power of two before
converting to binary64, centering and squaring, then restores the scale
on the standard error.

Rounding the offsets can either hide or cause an overflow. When the
estimated standard error reaches $2^{1023}$ or higher, the CPU computes
the exact variance $V=(n-1)\operatorname{Var}_{\rm pop}(r_i)$ before
rescaling. At this size every binary64 rounding midpoint is an integer.
For $m=\lfloor\sqrt{\lfloor V\rfloor}\rfloor$, the CPU converts $m$ to
binary64 if $m^2=V$ and $m+1/2$ otherwise. The latter lies between the
same consecutive integers as the exact root, so both round identically.
At or above the midpoint between the largest finite float and $2^{1024}$,
the conversion raises `OverflowError`.

Storage and the number of arithmetic operations are linear in $n$.
The cost of exact operations depends on operand size.

## Independent check

[The pin script](pin.py) enumerates every subset of size $n-1$ with
`itertools.combinations` and sums it directly with `fractions.Fraction`.
In both columns it converts fixed-width integers to Python integers and
floating-point values, including NumPy `float32`, to exact fractions via
`as_integer_ratio()`. The cutoff and moments use unbounded arithmetic.
It uses `statistics.variance` on $p_i=nR-(n-1)r_i$. Since
$p_i-\bar p=-(n-1)(r_i-\bar r)$, the sample variance of these pseudovalues
divided by $n$ equals $\mathrm{SE}^2$. This quadratic reference is for
small samples. It prints one JSON object with exact rational strings.

The pin also centers fractions to compute sample covariance and reports
the first-order variance
$(s_x^2-2R s_{xy}+R^2 s_y^2)/(n\bar y^2)$.
For the first example this gives $2/75$, while the exact jackknife
variance is $113/3136$. Reversing only the denominator changes the sample
covariance from $11/3$ to $-11/3$ and the jackknife variance to
$564097/451584$. With $x=2y$, the error vanishes. Omitting covariance
would instead predict variance $8/15$. The regression checks ratio and
standard error at absolute and relative tolerances of $10^{-12}$.
