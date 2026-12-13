# Honour Thesis | Fixed-calibration numerical bracket

This check holds the observed type counts, model order, shift and bootstrap critical value fixed. It targets the minimum of the **adjusted sample objective**. The derivation gives inequalities in real arithmetic. The code uses binary64 with a small guard and no directed rounding. Report numerical gaps and any unresolved signs. These results do not establish machine-verified enclosures, population coverage, correctness of bootstrap calibration or performance on unrelated samples.

## Interface and controls

Compile with `g++ -O3 -std=c++17 bracket.cpp -o bracket` without fast-math. Pass one problem on standard input. The first line gives the number of present types $M$ (1–8), number of supported classes $K$ (1–19), shift $\Lambda$ (2 or 5), nonnegative critical value $c$, positive point tolerance and nonnegative cap on expanded parent boxes. Each of the next $M$ lines gives a positive integer multiplicity followed by four vectors of length $K$ in order $T_0,U_0,T_1,U_1$. These are counts for **one** copy of the type. Each model and class must have strictly positive pooled union. Standard output gives the lower end, the upper end, the number of expanded parents and the $M$ type totals attaining the upper end.

Run `python3 -I -B test_bracket.py` to compile in a temporary directory and check small synthetic cases. The checks include a non-corner optimum with known value, reconstruction of individual weights, direct evaluation of residuals, feasible grids, nested numerical brackets as the cap increases, constant objectives and a missing-class rejection. None requires benchmark data.

## Reduction to the type totals

Write $a_j=\sum_{i\in j}q_i$ and let $n_j$ be the multiplicity of type $j$. The lead in points is
$$
D(a)=\frac{100}{K}\sum_k\left(
 \frac{a^\top T_{0k}}{a^\top U_{0k}}-
 \frac{a^\top T_{1k}}{a^\top U_{1k}}\right).
$$
With $g=\nabla D$, the residual contributed by copy $i$ of type $j$ is $q_i g_j$. Thus the squared spread is $\sum_j g_j^2\sum_{i\in j}q_i^2$. At fixed totals, moving mass from the smaller of two interior weights to the larger until one reaches an endpoint increases their sum of squares. Iteration leaves at most one interior weight per type. For $h=\Lambda-1,\ e=a_j-n_j,\ r=e-h\lfloor e/h\rfloor$, the maximum is
$$
R_j(a_j)=n_j+(\Lambda+1)e-r(h-r).
$$
This gives $\lfloor e/h\rfloor$ weights of $\Lambda$, one weight $1+r$ if $r>0$, and all remaining weights 1. Since $c\ge0$, the original minimum equals the minimum on $n_j\le a_j\le\Lambda n_j$ of
$$
F(a)=D(a)-c S(a), \qquad S(a)^2=\sum_j R_j(a_j)g_j(a)^2.
$$
This equivalence requires repeated types for dimension reduction. The transported witness in the separate audit keeps the population weights unchanged. It need not realise $R_j$.

## Enclosures for the lead and its derivatives

Let $a=a^0+\delta$ in a box of half-width $w$ with centre $a^0$. A subscript or superscript zero on a function of $a$ denotes evaluation at the centre. In the following class calculation a subscript $b$ denotes model 0 or 1. Put
$$
d_b=\frac{(a^0)^\top T_b}{(a^0)^\top U_b},\qquad
B_b=\frac{U_b}{(a^0)^\top U_b},\qquad
A_b=\frac{T_b-d_bU_b}{(a^0)^\top U_b}.
$$
For one class before multiplying by $100/K$, let $P=A_0-A_1$, $V=A_1$, $Q=B_0-B_1$ and $t_b=(1+B_b^\top\delta)^{-1}$. The exact change in the difference of the two ratios is
$$
(P^\top\delta)t_0-(V^\top\delta)(Q^\top\delta)t_0 t_1.
$$
This expression retains cancellations when the two models give similar counts. Define $p=|P|^\top w$, $v=|V|^\top w$, $q=|Q|^\top w$, $z_b=B_b^\top w<1$, $s_b=(1-z_b)^{-1}$ and $f=s_0s_1$. The inequality $z_b<1$ follows from positive totals and a positive denominator at the lower corner. Define $G=s_0B_0+s_1B_1$ and $W=q|V|+v|Q|$. Absolute values and vector inequalities here are componentwise.

The class gradient at the centre is $P$. Write $A_{ij}'=P_i B_{0j}+P_j B_{0i}$ and $B_{ij}'=V_iQ_j+V_jQ_i$. Its Hessian at the centre is $-A'-B'$. The absolute remainders after the linear and quadratic terms, respectively, are bounded by
$$
p z_0 s_0+v q f,\qquad p z_0^2s_0+v q(f-1).
$$
These follow by expanding $t_0$ once and using $|t_0t_1-1|\le f-1$. For the gradient after its linear term the componentwise remainder is bounded by
$$
|P|z_0^2s_0+p B_0(s_0^2-1)+W(f-1)+v q f G.
$$
For the Hessian its change in entry $ij$ is bounded by
$$
|A_{ij}'|(s_0^2-1)+2p s_0^3 B_{0i}B_{0j}
+|B_{ij}'|(f-1)+f(W_iG_j+W_jG_i+2v q G_iG_j).
$$
To verify these last inequalities, differentiate the exact change using $\nabla t_b=-B_b t_b^2$. For $t_0t_1$, the absolute first derivatives are at most $fG_i$ and the absolute second derivatives at most $2fG_iG_j$ by the product rule and nonnegativity of both $B_b$.

Sum with factor $100/K$ over classes. Denote the resulting gradient and Hessian at the centre by $g^0,H$, the two lead remainder bounds by $E_1,E_2$, the gradient remainder bound by $b$ and the Hessian change bound by $J$. Then
$$
D(a)\ge D^0+(g^0)^\top\delta-E_D,\qquad
E_D=\min\left\{ E_1, E_2+\tfrac12\sum_i[-H_{ii}]_+ w_i^2+
 \sum_{i<j}|H_{ij}|w_iw_j\right\}.
$$
We also have $|g-g^0-H\delta|\le b$ and $|g-g^0|\le d=|H|w+b$.

## Two lower bounds

Write $R_i^-,R_i^+$ for the values at the two ends of coordinate $i$ and use $\Delta R_i=\max(R_i^+-R_i^0,R_i^0-R_i^-)$. The functions $R_i$ are continuous and nondecreasing. Put $m_i=[|g_i^0|-d_i]_+$ and $M_i=|g_i^0|+d_i$. Then
$$
S_-=\sqrt{\sum_i R_i^- m_i^2}\le S(a)\le
S_+=\sqrt{\sum_i R_i^+ M_i^2}.
$$
A direct lower bound is $D^0-E_D-|g^0|^\top w-cS_+$.

A second bound keeps first-order dependence on the same $\delta$. Set $p_i'=R_i^0 g_i^0$ and $P'=H^\top p'$. Expanding each squared gradient gives
$$
S(a)^2\le (S^0)^2+\sum_i(g_i^0)^2(R_i-R_i^0)+2(P')^\top\delta+E_S,
\qquad
E_S=\sum_i\left(2|p_i'| b_i+2\Delta R_i|g_i^0|d_i+R_i^+ d_i^2\right).
$$
For $S^0>10^{-14}$ put $\gamma=c/(2S^0)$. The upper tangent inequality for the square root gives a lower bound
$$
D^0-E_D-cS^0-\gamma E_S+
\sum_i\min_{a_i}\left[(g_i^0-2\gamma P'_i)(a_i-a_i^0)
-\gamma (g_i^0)^2(R_i(a_i)-R_i^0)\right].
$$
Each summand is concave between successive kinks $n_i+kh$. Its values at kinks are affine in $k$. Checking the two interval endpoints and the first and last included kinks therefore suffices. Use the larger of the two lower bounds when both are available.

## Face reduction and termination

Where $S>0$ and all relevant derivatives exist,
$$
S\,\partial_j F=Sg_j-c\left[\sum_i R_i g_i\,\partial^2_{ij}D+
 \tfrac12 R'_j g_j^2\right].
$$
The sum in brackets excluding the last term is within
$$
\sum_i\left[|p_i'|J_{ij}+
  (\Delta R_i |g_i^0|+R_i^+ d_i)(|H_{ij}|+J_{ij})\right]
$$
of $P'_j$. The last term lies in $[m_j^2,\Lambda M_j^2]$ because $2\le R'_j\le 2\Lambda$ between kinks. With $S_->10^{-12}$, the code combines these intervals with bounds on $Sg_j$. When the resulting derivative sign is strict throughout the box with a guard of $10^{-8}(1+S_+)$ on $S\,\partial_j F$, the coordinate is fixed at the minimising endpoint. Continuity across the finitely many kinks justifies this reduction. All tests use the box before any coordinate was fixed.

All corners and two sweeps over coordinate kinks give initial feasible values. The centre and the separable minimiser above supply further candidates. The search bisects a free coordinate selected by a width-weighted variation score. This score affects only the search order. Children inherit their parent lower bound and may improve it. New lower bounds are reduced by $10^{-8}$ points before use. The best feasible value is the upper end. Boxes with lower bound at least that value can be discarded. A box reduced to a point is evaluated directly. If a remaining interval cannot be bisected in binary64 its lower bound is retained.

The search selects the smallest queued lower bound and stops on an empty queue, a gap to that queued bound no larger than the target, or the expansion cap. The final lower end is the minimum of the remaining queued and terminal bounds and the best feasible value minus $10^{-8}$. Use the returned endpoints to determine whether the numerical target was reached. The guard is a numerical precaution. It does not bound every floating-point error.
