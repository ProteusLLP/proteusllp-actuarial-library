"""Inverse incomplete beta and gamma functions on the active backend.

The CPU uses SciPy. CuPy's own kernels for these functions iterate on full
evaluations of the distribution function. The cost of an evaluation varies widely,
and for the beta so does the number of iterations. Threads that run together wait
for the slowest, so varying or stochastic parameters are especially slow. The
kernel here limits how much the work differs between threads:

* It solves for y = log(x / (1 - x)) for the beta, or y = log(x) for the gamma.
  The density of y is log-concave, which gives bounds on the answer, and a
  second-order step on the log of the tail probability converges quickly.
* A search in single precision finds y to a few digits. Its cost is small
  because most GPUs have far fewer units for double precision. When every shape
  is above 500 a Cornish-Fisher expansion replaces it, which is as close except in
  the far tails.
* One evaluation of the tail in double precision is then normally enough, or two
  in the far tails. The derivatives of the quantile follow from the slope of the
  log density, and a fifth-order series removes the remaining error.

The ratio of tail to density comes from a continued fraction, or for large shapes
from a fixed quadrature, whose work does not grow with the shapes. The constant in
the density comes from the error of Stirling's formula, because the cancellation
between log-gamma functions would limit accuracy for large shapes.

For shapes below one, rounding errors in the quantile grow like 1 / shape. Shapes
above about 1e37 are not supported, because their reciprocals underflow in the
single-precision search.

References:
    DiDonato, A. R. and Morris, A. H. (1992). Algorithm 708: Significant digit
    computation of the incomplete beta function ratios. ACM TOMS 18(3), 360-373.
"""

from __future__ import annotations

import functools
import typing as t

from ._maths import _USE_GPU, special, xp

_KERNEL_SOURCE = """
#include <cupy/math_constants.h>

// Above this the quadrature gives the quantile to rounding error. The continued fraction needs more
// terms as the shapes grow, and would reach its limit of 300 at shapes of about 1e5.
#define PAL_LARGE_SHAPE 500.0

// Divisions by constants are written as products with reciprocals, which the compiler evaluates. It may
// not make that change itself, and a double-precision division costs about eight multiplications.

// Gauss-Legendre rule on [0, 1].
__constant__ double PAL_NODES[24] = {
    0.00240639000148932, 0.012635722014345251, 0.030862723998633622, 0.056792236497799485, 0.08999900701304854,
    0.12993790421072282, 0.17595317403151223, 0.22728926430558022, 0.2831032461869774, 0.3424786601519183,
    0.40444056626319186, 0.4679715535686972, 0.5320284464313028, 0.5955594337368082, 0.6575213398480817,
    0.7168967538130225, 0.7727107356944197, 0.8240468259684878, 0.8700620957892772, 0.9100009929869515,
    0.9432077635022005, 0.9691372760013663, 0.9873642779856547, 0.9975936099985107
};
__constant__ double PAL_WEIGHTS[24] = {
    0.0061706148999936, 0.014265694314466832, 0.022138719408709904, 0.02964929245771839, 0.03667324070554015,
    0.04309508076597664, 0.04880932605205694, 0.05372213505798282, 0.0577528340268628, 0.060835236463901696,
    0.06291872817341415, 0.06396909767337608, 0.06396909767337608, 0.06291872817341415, 0.060835236463901696,
    0.0577528340268628, 0.05372213505798282, 0.04880932605205694, 0.04309508076597664, 0.03667324070554015,
    0.02964929245771839, 0.022138719408709904, 0.014265694314466832, 0.0061706148999936
};

// Chebyshev interpolant of z * pal_stirling_error(z) in u = 2 / z - 1, as powers of u from the highest.
__constant__ double PAL_STIRLING[21] = {
    6.071641795175833e-11, 4.485371194759546e-11, -5.907856882120934e-10, 4.1881320082804916e-10,
    1.1151509446971493e-09, -2.0488133459681864e-09, 2.3298080493149754e-09, -3.6113006294314567e-09,
    1.5859066977998687e-09, 1.507365943447466e-08, -6.001277811436648e-08, 1.3008703000768288e-07,
    -1.1714500431842724e-07, -4.274273606927056e-07, 2.547362678470012e-06, -6.404040252602501e-06,
    -1.2621640739946877e-06, 0.00010076829927248208, -0.00048510438810680476, -0.0012300100649045274,
    0.08268139191081861
};

// log(Gamma(z)) - (z - 1/2) log(z) + z - log(2 pi) / 2, with an absolute error below 1e-16 for z >= 1.
__device__ static double pal_stirling_error(double z)
{
    double shift = 0;
    if (z < 1) {
        shift = (z + 0.5) * log1p(1 / z) - 1;
        z += 1;
    }
    const double t = 1 / z, u = 2 * t - 1;
    double sum = PAL_STIRLING[0];
    for (int i = 1; i < 21; i++) sum = sum * u + PAL_STIRLING[i];
    return sum * t + shift;
}

// log(1 + d), where ratio is a separately calculated value of 1 + d that stays accurate as d nears -1.
template <typename T>
__device__ static T pal_log_ratio(T d, T ratio)
{
    const bool direct = d > T(-0.5);
    const T u = direct ? 1 + d : ratio;
    return log(u) - (direct ? (u - 1) - d : T(0)) / u;
}

// Density of y divided by a tail probability, from the continued fraction of DiDonato and Morris.
// Their shapes are divided by s, the larger of a and 1, so that alpha = a / s and eps = 1 / s.
// Then bx = b * x, kappa = eps * (a + b) * x and psi = a - (a + b) * x. The two gamma tails are the
// limits b -> infinity and a -> infinity. Each term is multiplied through by its denominators, which
// leaves one division in each block of terms.
template <typename T>
__device__ static T pal_hazard(T alpha, T eps, T x, T bx, T kappa, T psi, float tolerance)
{
    // Single precision stops at a looser tolerance after fewer terms, so a shorter block wastes less work.
    const int block = sizeof(T) == 4 ? 2 : 4;
    const T first = alpha + eps;
    T before = 1, d = first, num0 = 1, num = alpha * (psi + 1), den0 = 0, den = 1;
    T value = num;
    float last = 1;
    for (int m = 1; m < 300;) {
        for (int j = 0; j < block; j++, m++) {
            const T after = d + 2 * eps, rest = bx - m * x;
            const T an = after * before * m * (alpha + eps * (m - 1)) * (kappa + eps * x * (m - 1)) * rest;
            const T bn = after * m * (d + eps * rest) + (alpha + eps * m) * d * (psi + 1 + m * (2 - x));
            const T num1 = bn * num + an * num0, den1 = bn * den + an * den0;
            num0 = num;
            den0 = den;
            num = num1;
            den = den1;
            before = d;
            d = after;
        }
        const T scale = 1 / den;
        num *= scale;
        num0 *= scale;
        den0 *= scale;
        den = 1;
        const float drop = (float)fabs(num - value) / (float)num;
        value = num;
        // At worst, as in the upper tail of a gamma, the error after m terms falls like exp(-k sqrt(m)),
        // more slowly than a geometric series, and this estimate of it allows for that. A relative error
        // in the hazard moves y by that error divided by the hazard, so a large hazard permits a looser
        // test. That does not hold for the search, which must come within a distance of the quantile that
        // shrinks as the hazard grows.
        const float allowed = sizeof(T) == 8 && num > 1 ? tolerance * (float)num : tolerance;
        if (drop * sqrt(drop / last) <= allowed) break;
        last = drop;
    }
    return value / first;
}

// Tail probability divided by the density of y, by quadrature over the tail. An upper tail is treated as
// the lower tail of -y, so x stands for 1 - x there (0 and 1 for the two gamma tails), and t <= 0 is the
// displacement from y. For large shapes the log of the integrand is close to quadratic, and its Taylor
// series in t is short.
__device__ static double pal_large_ratio(double psi, double curvature, double x)
{
    // Taylor coefficients of the logistic function about y, divided by x * (1 - x).
    double u[11];
    const double v = x * (1 - x), w = 1 - 2 * x;
    u[1] = 1;
    for (int k = 1; k < 10; k++) {
        double sum = u[k] * w;
        for (int i = 1; i < k; i++) sum -= v * u[i] * u[k - i];
        u[k + 1] = sum * (1.0 / (k + 1));
    }
    for (int k = 1; k < 11; k++) u[k] *= 1.0 / (k + 1);
    // The integrand has fallen by about exp(-37.5), below rounding error, at this distance.
    const double root = sqrt(curvature), q = psi / root;
    const double length = 75 / (q + sqrt(q * q + 75)) / root;
    double total = 0;
    for (int i = 0; i < 24; i++) {
        const double t = -length * PAL_NODES[i];
        double s = u[10];
        for (int k = 9; k > 0; k--) s = s * t + u[k];
        total += PAL_WEIGHTS[i] * exp(t * (psi - curvature * t * s));
    }
    return total * length;
}

// Hazard at a trial point, where c = a + b and e = c * x - a, or e = x - a for the gamma.
template <bool BETA, typename T>
__device__ static T pal_side_hazard(T a, T b, T c, T x, T xc, T e, bool lower, float tolerance)
{
    if (BETA) {
        const T near = lower ? a : b, far = lower ? b : a, side = lower ? x : xc;
        const T eps = near > 1 ? 1 / near : T(1);
        return pal_hazard<T>(near * eps, eps, side, far * side, eps * c * side, lower ? -e : e, tolerance);
    }
    const T eps = lower ? (a > 1 ? 1 / a : T(1)) : T(0);
    return pal_hazard<T>(lower ? a * eps : T(1), eps, lower ? T(0) : T(1), lower ? x : a, lower ? eps * x : T(1),
                         lower ? -e : e, tolerance);
}

// Change in y that solves a second-order expansion of the log of the target's tail. The log_side,
// hazard and psi arguments describe the lower or upper tail that was evaluated.
template <typename T>
__device__ static T pal_log_step(bool left, bool lower, T log_side, T log_density, T hazard, T psi, T log_target)
{
    T ratio = 1 / hazard, log_tail = log_side;
    if (lower != left) {
        T tail = -expm1(log_side);
        if (!(tail > T(1e-30))) tail = T(1e-30);
        ratio = tail * exp(-log_density);
        log_tail = log(tail);
        psi = -psi;
    }
    const T r = log_tail - log_target;
    const T disc = 1 - 2 * r * (psi * ratio - 1);
    const T step = -2 * r * ratio / (1 + sqrt(disc > 0 ? disc : T(0)));
    return left ? step : -step;
}

// Initial y, between bounds from pal_quantile.
template <bool BETA, typename T>
__device__ static T pal_start(T a, T b, T log_p, T log_q, bool left, T low, T high)
{
    // Approximate cumulants of y, from polygamma functions of a and, for the beta, of b.
    const T ia = 1 / a, ja = 1 / (a + T(0.5));
    T mean = log(a + T(0.5)) - ia, variance = ja + ia * ia, third = -(ja * ja + 2 * ia * ia * ia);
    T fourth = 2 * ja * ja * ja + 6 * ia * ia * ia * ia;
    T far_low = low, far_high = high;
    if (BETA) {
        const T ib = 1 / b, jb = 1 / (b + T(0.5)), up = -log_q, down = -log_p;
        mean -= log(b + T(0.5)) - ib;
        variance += jb + ib * ib;
        third += jb * jb + 2 * ib * ib * ib;
        fourth += 2 * jb * jb * jb + 6 * ib * ib * ib * ib;
        // When the other shape is large, the far tail is close to that of a gamma.
        if (b > 1) far_high = fmin(far_high, log((a + up + sqrt(2 * a * up)) / b));
        if (a > 1) far_low = fmax(far_low, -log((b + down + sqrt(2 * b * down)) / a));
    }
    // Normal quantile from Abramowitz and Stegun 26.2.23, then a Cornish-Fisher expansion.
    const T t = sqrt(-2 * (left ? log_p : log_q));
    T z = t - (T(2.515517) + t * (T(0.802853) + t * T(0.010328)))
        / (1 + t * (T(1.432788) + t * (T(0.189269) + t * T(0.001308))));
    if (left) z = -z;
    const T sd = sqrt(variance), skew = third / (variance * sd);
    const T kurtosis = fourth / (variance * variance);
    T y = mean + sd * (z + skew * (z * z - 1) * T(1.0 / 6) + kurtosis * z * (z * z - 3) * T(1.0 / 24)
                       - skew * skew * z * (2 * z * z - 5) * T(1.0 / 36));
    if (!(fabs(skew * z) < 3)) y = left ? far_low : far_high;
    // A bound is nearly exact when it lies in the region where the power law behind it holds.
    if (BETA && high > log(a + 1) + 1) y = high;
    if (low < (BETA ? -log(b + 1) : T(0)) - 1) y = low;
    return fmin(fmax(y, low), high);
}

// Single-precision search for y, which the double-precision stage then corrects.
template <bool BETA>
__device__ static float pal_search(float a, float b, float c, float log_a, float log_b, float log_peak,
                                   float log_p, float log_q, bool left, float low, float high)
{
    float y = pal_start<BETA, float>(a, b, log_p, log_q, left, low, high);
    for (int i = 0; i < 12; i++) {
        const float x = BETA ? 1 / (1 + exp(-y)) : exp(y), xc = BETA ? 1 / (1 + exp(y)) : 1;
        const float e = BETA ? b * x - a * xc : x - a;
        const bool lower = e < (BETA ? 2 - 4 * x : 2);
        const float hazard = pal_side_hazard<BETA, float>(a, b, c, x, xc, e, lower, 1e-3f);
        const float log_x = log_a + (BETA ? (y < 0 ? y - log1p(exp(y)) : -log1p(exp(-y))) : y);
        float log_density = log_peak + a * (e > -0.5f * a ? log1p(e / a) : log_x);
        if (BETA) {
            const float log_xc = log_b + (y < 0 ? -log1p(exp(y)) : -y - log1p(exp(-y)));
            log_density += b * (e < 0.5f * b ? log1p(-e / b) : log_xc);
        } else {
            log_density -= e;
        }
        const float log_side = log_density - log(hazard);
        // Single precision cannot resolve a small tail from its complement.
        if (lower != left && !(log_side < -1e-3f)) break;
        float next = y + pal_log_step<float>(left, lower, log_side, log_density, hazard, lower ? -e : e,
                                             left ? log_p : log_q);
        if (!(next > low)) next = low;
        if (!(next < high)) next = high;
        const float moved = fabs(next - y), curvature = BETA ? c * x * xc : x;
        y = next;
        if (moved * fabs(e) < 0.02f && moved * moved * curvature < 4e-4f) break;
    }
    return y;
}

// Quantile for 0 < p < 1, where q = 1 - p and the smaller of the two is accurate. The gamma has b = 1.
template <bool BETA>
__device__ static double pal_quantile(double a, double b, double p, double q)
{
    const bool left = p < q;
    const double c = BETA ? a + b : 1;
    // The logs of c / a and c / b. Forming the ratios first would lose a shape much smaller than the
    // other to rounding, and the bounds multiply these logs by the larger shape.
    const double log_a = BETA ? log1p(b / a) : -log(a), log_b = BETA ? log1p(a / b) : 0;
    // Log of the greatest density of y.
    double log_peak = 0.5 * log((BETA ? a / c * b : a) * 0.15915494309189535) - pal_stirling_error(a);
    if (BETA) log_peak += pal_stirling_error(c) - pal_stirling_error(b);
    const double log_p = left ? log(p) : log1p(-q), log_q = left ? log1p(-p) : log(q);
    const double log_target = left ? log_p : log_q;
    const double smallest = BETA && b < a ? b : a;
    const bool large = smallest > PAL_LARGE_SHAPE;
    // Log-concavity makes the power law of each tail a bound on the quantile. The upper tail of a gamma
    // is exponential instead, and its bound is Chernoff's.
    const double bound_low = (log_p + log(a) - log_peak - (BETA ? b * log_b : a)) / a - log_a;
    const double bound_high = BETA ? log_b - (log_q + log(b) - log_peak - a * log_a) / b
                                   : log(a - log_q + sqrt(-2 * a * log_q));
    double y = large ? pal_start<BETA, double>(a, b, log_p, log_q, left, bound_low, bound_high)
                     : pal_search<BETA>(a, b, c, log_a, log_b, log_peak, log_p, log_q, left, bound_low, bound_high);
    if (smallest > 1e20) {
        // The normal limit in the starting value gives the quantile to about 5e-14. For larger shapes the
        // spacing of adjacent values of y can keep the loop below from ever meeting its test.
        const double v = exp(BETA ? -fabs(y) : y);
        return BETA ? (y < 0 ? v : 1) / (1 + v) : v;
    }
    double low = -CUDART_INF, high = CUDART_INF;
    for (int i = 0;; i++) {
        // This close to zero the power law is exact, and x may underflow.
        if (y < -700) return exp(bound_low);
        if (BETA && y > 40) return 1;
        // For the beta v is the smaller of x and 1 - x, and for the gamma it is x. All else is calculated
        // from v, so its own rounding is harmless.
        const bool small = !BETA || y < 0;
        double v = exp(small ? y : -y);
        if (BETA) v /= 1 + v;
        const double rest = 1 - v, x = small ? v : rest, xc = small ? rest : v;
        const double offset = BETA ? fma(c, v, -(small ? a : b)) : v - a;
        const double e = small ? offset : -offset;
        const bool lower = e < (BETA ? 2 - 4 * x : 2);
        const double psi = lower ? -e : e, curvature = BETA ? c * v * rest : v;
        const double side = BETA ? (lower ? x : xc) : (lower ? 0 : 1);
        double log_density = log_peak + a * pal_log_ratio<double>(e / a, BETA ? c * x / a : x / a);
        log_density += BETA ? b * pal_log_ratio<double>(-e / b, c * xc / b) : -e;
        const double ratio = large ? pal_large_ratio(psi, curvature, side)
                                   : 1 / pal_side_hazard<BETA, double>(a, b, c, x, xc, e, lower, 4e-16f);
        // In logs because the density itself may underflow.
        const double delta = exp((lower ? log_p : log_q) - log_density) - ratio, size = fabs(delta);
        // The first terms that the series omits are about delta * (psi * delta)^5 / 6 and
        // curvature * delta^6 / 720. These limits keep them below 1e-16 for delta up to 0.01. Only shapes
        // below 0.001 give a larger delta, and their rounding errors exceed the omitted terms.
        if (i == 40 || (size < 0.1 && size * fabs(psi) < 2e-3 && size * size * curvature < 4e-6)) {
            // Series for the distance from y to the quantile in powers of delta. The coefficients follow
            // from the derivatives of psi, the slope of the log density.
            const double s2 = psi * psi, d2 = -curvature, d3 = d2 * (1 - 2 * side);
            const double d4 = d2 * (1 - 6 * side * (1 - side));
            const double q2 = -psi, q3 = 2 * s2 - d2, q4 = psi * (7 * d2 - 6 * s2) - d3;
            const double q5 = s2 * (24 * s2 - 46 * d2) + 11 * psi * d3 + 7 * d2 * d2 - d4;
            double t = q3 * (1.0 / 6) + delta * (q4 * (1.0 / 24) + delta * q5 * (1.0 / 120));
            t = delta * (1 + delta * (q2 * 0.5 + delta * t));
            if (lower != small) t = -t;
            const double growth = expm1(t);
            v += v * (BETA ? rest * growth / (1 + v * growth) : growth);
            return small ? v : 1 - v;
        }
        const double step = pal_log_step<double>(left, lower, log_density + log(ratio), log_density, 1 / ratio, psi,
                                                 log_target);
        if (step > 0) low = y;
        else high = y;
        const bool bracketed = low > -CUDART_INF && high < CUDART_INF;
        y += step;
        // A safeguard for steps that leave the bracket or converge slowly. No shape above 1e-10 is known to
        // need it, and the limit of 40 ends the loop in any case.
        if (bracketed && (i >= 8 || !(y > low && y < high))) y = (low + high) / 2;
    }
}

__device__ static double pal_betaincinv(double a, double b, double p)
{
    if (!(a > 0 && b > 0 && p >= 0 && p <= 1)) return CUDART_NAN;
    if (p == 0 || p == 1) return p;
    if (a == CUDART_INF || b == CUDART_INF) return CUDART_NAN;
    // As in SciPy, a result that underflows is the smallest normal number, since callers divide by it.
    const double x = pal_quantile<true>(a, b, p, 1 - p);
    return x < 2.2250738585072014e-308 ? 2.2250738585072014e-308 : x;
}

__device__ static double pal_gammaincinv(double a, double p)
{
    if (!(a >= 0 && p >= 0 && p <= 1)) return CUDART_NAN;
    if (p == 0 || p == 1) return p == 0 ? 0 : CUDART_INF;
    if (a == 0 || a == CUDART_INF) return CUDART_NAN;
    return pal_quantile<false>(a, 1, p, 1 - p);
}

__device__ static double pal_gammainccinv(double a, double q)
{
    if (!(a >= 0 && q >= 0 && q <= 1)) return CUDART_NAN;
    if (q == 0 || q == 1) return q == 1 ? 0 : CUDART_INF;
    if (a == 0 || a == CUDART_INF) return CUDART_NAN;
    return pal_quantile<false>(a, 1, 1 - q, q);
}
"""


@functools.cache
def _gpu_kernel(name: str, *parameters: str) -> t.Any:
    """Create the elementwise kernel of one function, which CuPy compiles on first use.

    Args:
        name: Name of the function in SciPy.
        *parameters: Names of its arguments.

    Returns:
        Callable CuPy kernel for double-precision arrays and Python scalars.
    """
    return t.cast(t.Any, xp).ElementwiseKernel(
        ", ".join(f"float64 {parameter}" for parameter in parameters),
        "float64 x",
        f"x = pal_{name}({', '.join(parameters)});",
        f"pal_{name}",
        preamble=_KERNEL_SOURCE,
    )


def _call_gpu_kernel(name: str, **operands: t.Any) -> t.Any:
    """Evaluate one of the kernels in double precision for operands of any real type.

    Args:
        name: Name of the function in SciPy.
        **operands: Device arrays or scalars for each argument, which are broadcast together.

    Returns:
        Device array of results, in single precision when that is the common type of the operands.
    """
    values = [
        operand.astype(xp.float64, copy=False) if isinstance(operand, xp.ndarray) else operand
        for operand in operands.values()
    ]
    if not any(isinstance(value, xp.ndarray) for value in values):
        # Unlike a CuPy ufunc, an elementwise kernel takes its shape only from arrays.
        values[-1] = xp.asarray(values[-1], dtype=xp.float64)
    result = _gpu_kernel(name, *operands)(*values)
    return result.astype(xp.float32) if xp.result_type(*operands.values()) == xp.float32 else result


def betaincinv(a: t.Any, b: t.Any, p: t.Any) -> t.Any:
    """Evaluate the inverse of the regularized incomplete beta function.

    Args:
        a: First shape parameter.
        b: Second shape parameter.
        p: Lower tail probability.

    Returns:
        Values x for which the lower tail probability of a beta variable is p.
    """
    if _USE_GPU:
        return _call_gpu_kernel("betaincinv", a=a, b=b, p=p)
    return special.betaincinv(a, b, p)


def gammaincinv(a: t.Any, p: t.Any) -> t.Any:
    """Evaluate the inverse of the regularized lower incomplete gamma function.

    Args:
        a: Shape parameter.
        p: Lower tail probability.

    Returns:
        Values x for which the lower tail probability of a unit-scale gamma variable is p.
    """
    if _USE_GPU:
        return _call_gpu_kernel("gammaincinv", a=a, p=p)
    return special.gammaincinv(a, p)


def gammainccinv(a: t.Any, q: t.Any) -> t.Any:
    """Evaluate the inverse of the regularized upper incomplete gamma function.

    Args:
        a: Shape parameter.
        q: Upper tail probability.

    Returns:
        Values x for which the upper tail probability of a unit-scale gamma variable is q.
    """
    if _USE_GPU:
        return _call_gpu_kernel("gammainccinv", a=a, q=q)
    return special.gammainccinv(a, q)
