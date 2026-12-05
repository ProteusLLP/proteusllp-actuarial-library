"""GPU implementations of the regularized incomplete beta and its inverse.

The regime selection, Lanczos-scaled power term, and inverse starting values
are adapted from Boost.Math. Boost.Math is distributed under the Boost
Software License, Version 1.0:
https://www.boost.org/LICENSE_1_0.txt

The kernels deliberately calculate in double precision. PAL uses these
functions for distribution and copula calculations where tail accuracy is
more important than preserving a float32 input dtype.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import math
import typing as t

from scipy.special import betaln

cp = t.cast(t.Any, importlib.import_module("cupy"))

_BETA_PREAMBLE = r"""
#include <cupy/math_constants.h>

#define PAL_DBL_MIN 2.22507385850720138309e-308
#define PAL_DBL_MAX 1.79769313486231570815e+308
#define PAL_DBL_EPSILON 2.22044604925031308085e-16
#define PAL_PI 3.141592653589793238462643383279502884

// Boost.Math lanczos13m53 coefficients, Boost Software License 1.0.
__constant__ double pal_lanczos_num[13] = {
    56906521.91347156388090791033559122686859,
    103794043.1163445451906271053616070238554,
    86363131.28813859145546927288977868422342,
    43338889.32467613834773723740590533316085,
    14605578.08768506808414169982791359218571,
    3481712.15498064590882071018964774556468,
    601859.6171681098786670226533699352302507,
    75999.29304014542649875303443598909137092,
    6955.999602515376140356310115515198987526,
    449.9445569063168119446858607650988409623,
    19.51992788247617482847860965652136208,
    0.5098416655656676188125178644804694509993,
    0.006061842346248906525783753964555936883222
};

__constant__ double pal_lanczos_den[13] = {
    0.0, 39916800.0, 120543840.0, 150917976.0, 105258076.0,
    45995730.0, 13339535.0, 2637558.0, 357423.0, 32670.0,
    1925.0, 66.0, 1.0
};

__device__ __forceinline__ double pal_lanczos_sum(const double z) {
    double numerator;
    double denominator;
    if (z <= 1.0) {
        numerator = pal_lanczos_num[12];
        denominator = pal_lanczos_den[12];
        for (int i = 11; i >= 0; --i) {
            numerator = numerator * z + pal_lanczos_num[i];
            denominator = denominator * z + pal_lanczos_den[i];
        }
    } else {
        numerator = pal_lanczos_num[0];
        denominator = pal_lanczos_den[0];
        const double inverse_z = 1.0 / z;
        for (int i = 1; i < 13; ++i) {
            numerator = fma(numerator, inverse_z, pal_lanczos_num[i]);
            denominator = fma(denominator, inverse_z, pal_lanczos_den[i]);
        }
    }
    return numerator / denominator;
}

__device__ __forceinline__ double pal_log_beta(double a, double b) {
    if (a < b) {
        const double temporary = a;
        a = b;
        b = temporary;
    }
    const double c = a + b;
    const double g = 6.024680040776729583740234375;
    const double agh = a + g - 0.5;
    const double bgh = b + g - 0.5;
    const double cgh = c + g - 0.5;
    const double ambh = a - 0.5 - b;

    double result = log(pal_lanczos_sum(a));
    result += log(pal_lanczos_sum(b));
    result -= log(pal_lanczos_sum(c));
    if ((fabs(b * ambh) < cgh * 100.0) && (a > 100.0)) {
        result += ambh * log1p(-b / cgh);
    } else {
        result += (a - 0.5 - b) * log(agh / cgh);
    }
    result += b * (log(agh / cgh) + log(bgh / cgh));
    result += 0.5 * (1.0 - log(bgh));
    return result;
}

// Boost's scaled Lanczos formulation avoids cancellation when a and b are
// large and x is close to the beta distribution's mode.
__device__ __forceinline__ double pal_ibeta_power_terms(
    const double a, const double b, const double x, const double y
) {
    const double c = a + b;
    const double gh = 5.524680040776729583740234375;
    const double agh = a + gh;
    const double bgh = b + gh;
    const double cgh = c + gh;

    double log_result = log(pal_lanczos_sum(c));
    log_result -= log(pal_lanczos_sum(a));
    log_result -= log(pal_lanczos_sum(b));
    log_result += 0.5 * (log(bgh) - 1.0);
    log_result += 0.5 * (log(agh) - log(cgh));

    const double l1 = ((x * b - y * a) - y * gh) / agh;
    const double l2 = ((y * a - x * b) - x * gh) / bgh;
    log_result += fabs(l1) < 0.5
        ? a * log1p(l1)
        : a * log((x * cgh) / agh);
    log_result += fabs(l2) < 0.5
        ? b * log1p(l2)
        : b * log((y * cgh) / bgh);

    if (log_result < log(PAL_DBL_MIN)) {
        return 0.0;
    }
    return exp(log_result);
}

// Convergents avoid the four dependent divisions in each Lentz iteration.
// Rescale all four recurrence values together to preserve their ratio.
__device__ __forceinline__ double pal_ibeta_fast_fraction(
    const double a, const double b, const double x
) {
    double numerator = 1.0, previous_numerator = 1.0;
    double denominator = 1.0 - (a + b) * x / (a + 1.0);
    double previous_denominator = 1.0;
    double result = numerator / denominator;
    for (int m = 1; m <= 256; ++m) {
        const double twice_m = 2.0 * m;
        double coefficient = m * (b - m) * x / ((a - 1.0 + twice_m) * (a + twice_m));
        double next_numerator = numerator + coefficient * previous_numerator;
        double next_denominator = denominator + coefficient * previous_denominator;
        previous_numerator = numerator;
        previous_denominator = denominator;
        numerator = next_numerator;
        denominator = next_denominator;
        coefficient = -(a + m) * (a + b + m) * x / ((a + twice_m) * (a + 1.0 + twice_m));
        next_numerator = numerator + coefficient * previous_numerator;
        next_denominator = denominator + coefficient * previous_denominator;
        previous_numerator = numerator;
        previous_denominator = denominator;
        numerator = next_numerator;
        denominator = next_denominator;
        const double next_result = numerator / denominator;
        if (fabs(next_result - result) <= 8.0 * PAL_DBL_EPSILON * fabs(next_result)) {
            return next_result;
        }
        result = next_result;
        const double magnitude = fmax(fabs(numerator), fabs(denominator));
        if (magnitude > 1e100 || magnitude < 1e-100) {
            const double scale = magnitude > 1e100 ? 1e-100 : 1e100;
            numerator *= scale;
            denominator *= scale;
            previous_numerator *= scale;
            previous_denominator *= scale;
        }
    }
    return CUDART_NAN;
}

__device__ __forceinline__ double pal_ibeta_fraction(
    const double a, const double b, const double x
) {
    if (a + b < 128.0) {
        return pal_ibeta_fast_fraction(a, b, x);
    }
    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;
    const double tiny = PAL_DBL_MIN / PAL_DBL_EPSILON;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (fabs(d) < tiny) {
        d = tiny;
    }
    d = 1.0 / d;
    double result = d;

    for (int m = 1; m <= 16384; ++m) {
        const double m2 = 2.0 * m;
        double coefficient = m * (b - m) * x;
        coefficient /= (qam + m2) * (a + m2);
        d = 1.0 + coefficient * d;
        c = 1.0 + coefficient / c;
        if (fabs(d) < tiny) {
            d = tiny;
        }
        if (fabs(c) < tiny) {
            c = tiny;
        }
        d = 1.0 / d;
        result *= d * c;

        coefficient = -(a + m) * (qab + m) * x;
        coefficient /= (a + m2) * (qap + m2);
        d = 1.0 + coefficient * d;
        c = 1.0 + coefficient / c;
        if (fabs(d) < tiny) {
            d = tiny;
        }
        if (fabs(c) < tiny) {
            c = tiny;
        }
        d = 1.0 / d;
        const double delta = d * c;
        result *= delta;
        if (fabs(delta - 1.0) <= 8.0 * PAL_DBL_EPSILON) {
            return result;
        }
    }
    return CUDART_NAN;
}

__device__ __forceinline__ double pal_gamma_q(
    const double shape, const double argument
) {
    if (argument == 0.0) {
        return 1.0;
    }
    const double log_prefix = -argument + shape * log(argument) - lgamma(shape);
    if (argument < shape + 1.0) {
        double term = 1.0 / shape;
        double sum = term;
        double denominator = shape;
        for (int iteration = 1; iteration <= 256; ++iteration) {
            denominator += 1.0;
            term *= argument / denominator;
            sum += term;
            if (fabs(term) <= fabs(sum) * PAL_DBL_EPSILON) {
                break;
            }
        }
        return fmax(0.0, 1.0 - sum * exp(log_prefix));
    }

    const double tiny = PAL_DBL_MIN / PAL_DBL_EPSILON;
    double denominator = argument + 1.0 - shape;
    double c = 1.0 / tiny;
    double d = 1.0 / denominator;
    double fraction = d;
    for (int iteration = 1; iteration <= 256; ++iteration) {
        const double coefficient = -iteration * (iteration - shape);
        denominator += 2.0;
        d = coefficient * d + denominator;
        if (fabs(d) < tiny) {
            d = tiny;
        }
        c = denominator + coefficient / c;
        if (fabs(c) < tiny) {
            c = tiny;
        }
        d = 1.0 / d;
        const double delta = d * c;
        fraction *= delta;
        if (fabs(delta - 1.0) <= PAL_DBL_EPSILON) {
            break;
        }
    }
    return exp(log_prefix) * fraction;
}

__device__ __forceinline__ double pal_factorial(const int value) {
    double result = 1.0;
    for (int factor = 2; factor <= value; ++factor) {
        result *= factor;
    }
    return result;
}

// DiDonato-Morris BGRAT expansion, following Boost.Math's
// beta_small_b_large_a_series implementation.
__device__ __noinline__ double pal_ibeta_small_b_large_a(
    const double a, const double b, const double x, const double y, const double log_beta
) {
    const double bm1 = b - 1.0;
    const double t = a + bm1 / 2.0;
    const double lx = y < 0.35 ? log1p(-y) : log(x);
    const double u = -t * lx;
    const double log_h = -u + b * log(u) - lgamma(b);
    const double h = exp(log_h);
    if (!(h > PAL_DBL_MIN)) {
        return 0.0;
    }

    // Gamma(a+b)/Gamma(a) loses digits when a is large. Cancel the
    // Gamma(b) terms analytically and use the scaled beta normalisation.
    double prefix = exp(-u + b * log(-lx) - log_beta);
    double coefficients[30] = {1.0};
    double j = pal_gamma_q(b, u) / h;
    double sum = prefix * j;
    int twice_n_plus_one = 1;
    double lx_power = 1.0;
    const double lx2 = lx * lx / 4.0;
    const double four_t2 = 4.0 * t * t;
    double b_plus_twice_n = b;

    for (int n = 1; n < 30; ++n) {
        twice_n_plus_one += 2;
        coefficients[n] = 0.0;
        int factorial_index = 3;
        for (int m = 1; m < n; ++m) {
            const double mbn = m * b - n;
            coefficients[n] += mbn * coefficients[n - m] / pal_factorial(factorial_index);
            factorial_index += 2;
        }
        coefficients[n] /= n;
        coefficients[n] += bm1 / pal_factorial(twice_n_plus_one);

        j = (b_plus_twice_n * (b_plus_twice_n + 1.0) * j
            + (u + b_plus_twice_n + 1.0) * lx_power) / four_t2;
        lx_power *= lx2;
        b_plus_twice_n += 2.0;
        const double term = prefix * coefficients[n] * j;
        sum += term;
        if (fabs(term) <= PAL_DBL_EPSILON * fabs(sum)) {
            break;
        }
    }
    return fmin(1.0, fmax(0.0, sum));
}

__device__ __forceinline__ double pal_temme_ibeta(
    const double a, const double b, const double x
);

__device__ __forceinline__ double pal_ibeta(
    const double a, const double b, const double x, const double log_beta
) {
    if (isnan(a) || isnan(b) || isnan(x)) {
        return CUDART_NAN;
    }
    if (!(a > 0.0) || !(b > 0.0) || x < 0.0 || x > 1.0) {
        return CUDART_NAN;
    }
    if (x == 0.0) {
        return 0.0;
    }
    if (x == 1.0) {
        return 1.0;
    }
    if ((a == b) && (x == 0.5)) {
        return 0.5;
    }
    if ((a == b) && (a >= 128.0) && (fabs(x - 0.5) * sqrt(a) <= 0.01)) {
        // Integrate f(1/2+t) = f(1/2)*(1-4*t*t)^(a-1) locally.
        // This avoids continued-fraction roundoff overwhelming the distance
        // from 1/2 at adjacent representable inputs. The omitted term is
        // bounded by (4e-4)^4/216 in relative integral units.
        const double distance = x - 0.5;
        const double square = 4.0 * distance * distance;
        const double correction = 1.0 + (a - 1.0) * square * (
            -1.0 / 3.0 + (a - 2.0) * square * (1.0 / 10.0 - (a - 3.0) * square / 42.0)
        );
        const double density = 4.0 * pal_ibeta_power_terms(a, b, 0.5, 0.5);
        return 0.5 + density * distance * correction;
    }
    if ((a == 0.5) && (b == 0.5)) {
        return x <= 0.5
            ? 2.0 * asin(sqrt(x)) / PAL_PI
            : 1.0 - 2.0 * asin(sqrt(1.0 - x)) / PAL_PI;
    }
    if (b == 1.0) {
        return exp(a * log(x));
    }
    if (a == 1.0) {
        return -expm1(b * log1p(-x));
    }

    if ((a >= 15.0) && (b < 1.0) && (x > 0.5)) {
        return pal_ibeta_small_b_large_a(a, b, x, 1.0 - x, log_beta);
    }

    const double switch_point = (a + 1.0) / (a + b + 2.0);
    double result;
    const bool integer_shape = (b == floor(b)) && (b <= 32.0) && (a <= 1e6);
    if (integer_shape) {
        double polynomial = 1.0;
        #pragma unroll
        for (int j = 31; j >= 1; --j) {
            if (j < b) {
                polynomial = 1.0 + (a + j - 1.0) * (1.0 - x) * polynomial / j;
            }
        }
        const double power = exp(a * log(x));
        result = power * polynomial;
        if (power == 0.0) {
            result = exp(a * log(x) + log(polynomial));
        }
        if (result > 1.0 - 1e-10 && x > switch_point) {
            const double tail_power = exp(b * log1p(-x) + a * log(x) - log_beta);
            result = 1.0 - tail_power * pal_ibeta_fraction(b, a, 1.0 - x) / b;
        }
    } else if (a + b < 128.0) {
        const double power = exp(a * log(x) + b * log1p(-x) - log_beta);
        if (x <= switch_point) {
            result = power * pal_ibeta_fraction(a, b, x) / a;
        } else {
            result = power * pal_ibeta_fraction(b, a, 1.0 - x) / b;
            result = 1.0 - result;
        }
    } else if (x <= switch_point) {
        result = pal_ibeta_power_terms(a, b, x, 1.0 - x);
        result *= pal_ibeta_fraction(a, b, x) / a;
    } else {
        result = pal_ibeta_power_terms(b, a, 1.0 - x, x);
        result *= pal_ibeta_fraction(b, a, 1.0 - x) / b;
        result = 1.0 - result;
    }
    return isfinite(result) ? fmin(1.0, fmax(0.0, result)) : CUDART_NAN;
}

// Section 2 of Temme (1992), as used by Boost for nearly symmetric large
// parameters. Map its normal-deviate parameter to the beta variate.
__device__ __forceinline__ double pal_temme_x_from_eta0(
    const double a, const double b, const double eta0
) {
    const double root_two = 1.4142135623730950488;
    const double difference = b - a;
    const double difference2 = difference * difference;
    const double difference3 = difference2 * difference;
    double terms[4];
    double workspace[7];
    terms[0] = eta0;

    workspace[0] = -difference * root_two / 2.0;
    workspace[1] = (1.0 - 2.0 * difference) / 8.0;
    workspace[2] = -difference * root_two / 48.0;
    workspace[3] = -1.0 / 192.0;
    workspace[4] = -difference * root_two / 3840.0;
    terms[1] = workspace[4];
    for (int i = 3; i >= 0; --i) {
        terms[1] = terms[1] * eta0 + workspace[i];
    }

    workspace[0] = difference * root_two * (3.0 * difference - 2.0) / 12.0;
    workspace[1] = (20.0 * difference2 - 12.0 * difference + 1.0) / 128.0;
    workspace[2] = difference * root_two * (20.0 * difference - 1.0) / 960.0;
    workspace[3] = (16.0 * difference2 + 30.0 * difference - 15.0) / 4608.0;
    workspace[4] = difference * root_two * (21.0 * difference + 32.0) / 53760.0;
    workspace[5] = (-32.0 * difference2 + 63.0) / 368640.0;
    workspace[6] = -difference * root_two * (120.0 * difference + 17.0) / 25804480.0;
    terms[2] = workspace[6];
    for (int i = 5; i >= 0; --i) {
        terms[2] = terms[2] * eta0 + workspace[i];
    }

    workspace[0] = difference * root_two * (-75.0 * difference2 + 80.0 * difference - 16.0) / 480.0;
    workspace[1] = (-1080.0 * difference3 + 868.0 * difference2 - 90.0 * difference - 45.0) / 9216.0;
    workspace[2] = difference * root_two * (-1190.0 * difference2 + 84.0 * difference + 373.0) / 53760.0;
    workspace[3] = (-2240.0 * difference3 - 2508.0 * difference2 + 2100.0 * difference - 165.0) / 368640.0;
    terms[3] = workspace[3];
    for (int i = 2; i >= 0; --i) {
        terms[3] = terms[3] * eta0 + workspace[i];
    }

    const double inverse_a = 1.0 / a;
    const double eta = ((terms[3] * inverse_a + terms[2]) * inverse_a + terms[1])
        * inverse_a + terms[0];
    const double eta2 = eta * eta;
    if (eta2 == 0.0) {
        return 0.5;
    }
    const double exponential = -exp(-eta2 / 2.0);
    return fmin(1.0, fmax(0.0, (1.0 + eta * sqrt((1.0 + exponential) / eta2)) / 2.0));
}

__device__ __forceinline__ double pal_temme_inverse_start(
    const double a, const double b, const double p
) {
    const double eta0 = erfcinv(2.0 * p) / -sqrt(a / 2.0);
    return pal_temme_x_from_eta0(a, b, eta0);
}

__device__ __forceinline__ double pal_temme_ibeta(
    const double a, const double b, const double x
) {
    const double root_two = 1.4142135623730950488;
    double eta0 = 2.0 * root_two * (x - a / (a + b));
    for (int iteration = 0; iteration < 8; ++iteration) {
        const double value = pal_temme_x_from_eta0(a, b, eta0);
        const double spacing = 1e-6 * fmax(1.0, fabs(eta0));
        const double right = pal_temme_x_from_eta0(a, b, eta0 + spacing);
        const double left = pal_temme_x_from_eta0(a, b, eta0 - spacing);
        const double derivative = (right - left) / (2.0 * spacing);
        if (!(derivative > 0.0) || !isfinite(derivative)) {
            break;
        }
        const double step = (value - x) / derivative;
        eta0 -= step;
        if (fabs(step) <= 8.0 * PAL_DBL_EPSILON * fmax(1.0, fabs(eta0))) {
            break;
        }
    }
    return 0.5 * erfc(-eta0 * sqrt(a / 2.0));
}

__device__ __forceinline__ double pal_ibeta_inverse(
    double a, double b, double p, const double input_log_beta
) {
    if (isnan(a) || isnan(b) || isnan(p)) {
        return CUDART_NAN;
    }
    if (!(a > 0.0) || !(b > 0.0) || p < 0.0 || p > 1.0) {
        return CUDART_NAN;
    }
    if (p == 0.0) {
        return 0.0;
    }
    if (p == 1.0) {
        return 1.0;
    }

    const double original_a = a;
    const double original_b = b;
    const double original_p = p;

    // Closed forms must precede reflection: 1 - x loses tiny quantiles
    // when the reflected solution rounds to exactly one.
    if (b == 1.0) {
        return exp(log(p) / a);
    }
    if (a == 1.0) {
        return -expm1(log1p(-p) / b);
    }

    bool reflect = false;
    // Central probabilities can have quantiles too close to an endpoint to
    // subtract accurately. In far tails retain probability-based reflection.
    const bool use_complement = fmin(a, b) < 1.0 && fmin(p, 1.0 - p) > 1e-4
        ? p > pal_ibeta(a, b, 0.5, input_log_beta)
        : p > 0.5;
    if (use_complement) {
        const double temporary = a;
        a = b;
        b = temporary;
        p = 1.0 - p;
        reflect = true;
    }

    double x;
    if ((a == 0.5) && (b == 0.5)) {
        const double sine = sin(p * PAL_PI / 2.0);
        x = sine * sine;
    } else if (b == 1.0) {
        x = exp(log(p) / a);
    } else if (a == 1.0) {
        x = -expm1(log1p(-p) / b);
    } else {
        const double log_beta = input_log_beta;
        const double minimum = fmin(a, b);
        const double maximum = fmax(a, b);

        if ((minimum >= 1000.0) && (sqrt(minimum) > maximum - minimum)) {
            x = pal_temme_inverse_start(a, b, p);
        } else if ((minimum > 5.0) && (sqrt(minimum) > maximum - minimum)) {
            x = pal_temme_inverse_start(a, b, p);
        } else if ((a > 1.0) && (b > 1.0)) {
            // Didonato-Morris/AS109 approximation, also used as a Boost
            // fallback away from the Temme regions.
            const double normal = -normcdfinv(p);
            const double correction = (normal * normal - 3.0) / 6.0;
            const double scale = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
            const double root = fmax(0.0, scale + correction);
            double exponent = normal * sqrt(root) / scale;
            exponent -= (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0))
                * (correction + 5.0 / 6.0 - 2.0 / (3.0 * scale));
            exponent *= 2.0;
            if (exponent > 700.0) {
                x = PAL_DBL_MIN;
            } else if (exponent < -700.0) {
                x = 1.0 - PAL_DBL_EPSILON;
            } else {
                x = a / (a + b * exp(exponent));
            }
        } else {
            // Boost's small-shape start follows from
            // I_x(a,b) ~ x^a / (a B(a,b)).
            const double log_x = (log(p) + log(a) + log_beta) / a;
            if (log_x >= 0.0) {
                x = a / (a + b);
            } else if (log_x < log(PAL_DBL_MIN)) {
                x = PAL_DBL_MIN;
            } else {
                x = exp(log_x);
                if ((a < 1.0) && (b < 1.0)) {
                    x /= 1.0 + x;
                }
            }
        }

        x = fmin(1.0 - PAL_DBL_EPSILON, fmax(PAL_DBL_MIN, x));
        double lower = 0.0;
        double upper = 1.0;

        // Difficult small-shape tails can require many safeguarded bisection
        // steps when the density underflows and Halley's step is unavailable.
        for (int iteration = 0; iteration < 96; ++iteration) {
            const double probability = pal_ibeta(a, b, x, log_beta);
            if (!isfinite(probability)) {
                return CUDART_NAN;
            }
            const double residual = probability - p;
            if (residual < 0.0) {
                lower = x;
            } else {
                upper = x;
            }
            if (fabs(residual) <= 8.0 * PAL_DBL_EPSILON * fmax(fmin(p, 1.0 - p), PAL_DBL_MIN)) {
                break;
            }

            const double log_density = (a - 1.0) * log(x)
                + (b - 1.0) * log1p(-x) - log_beta;
            double candidate = CUDART_NAN;
            if ((log_density > log(PAL_DBL_MIN)) &&
                (log_density < log(PAL_DBL_MAX))) {
                const double step = residual / exp(log_density);
                const double curvature = (a - 1.0) / x - (b - 1.0) / (1.0 - x);
                const double denominator = 1.0 - 0.5 * step * curvature;
                if ((denominator > 0.0) && isfinite(denominator)) {
                    candidate = x - step / denominator;
                }
            }

            if ((isfinite(candidate) && fabs(candidate - x) <= 8.0 * PAL_DBL_EPSILON * x)
                || nextafter(lower, upper) >= upper) {
                break;
            }
            if (!(candidate > lower && candidate < upper) || !isfinite(candidate)
                || fabs(candidate - x) > 0.5 * fmin(x, 1.0 - x)) {
                if (lower == 0.0) {
                    candidate = x <= 0.5 ? x / 2.0 : 2.0 * x - 1.0;
                    if (candidate == 0.0) {
                        x = 0.0;
                        break;
                    }
                } else if (upper == 1.0) {
                    candidate = x < 0.5 ? 2.0 * x : x + (1.0 - x) / 2.0;
                } else {
                    candidate = lower + (upper - lower) / 2.0;
                }
            }
            if (candidate == x) {
                break;
            }
            x = candidate;
        }
    }
    double answer = reflect ? 1.0 - x : x;
    if ((answer > 0.0) && (answer < 1e-4)) {
        const double log_beta = input_log_beta;
        for (int iteration = 0; iteration < 4; ++iteration) {
            const double probability = pal_ibeta(
                original_a, original_b, answer, log_beta
            );
            const double log_density = (original_a - 1.0) * log(answer)
                + (original_b - 1.0) * log1p(-answer) - log_beta;
            if (!(log_density > log(PAL_DBL_MIN)) ||
                !(log_density < log(PAL_DBL_MAX))) {
                break;
            }
            const double correction = (probability - original_p) / exp(log_density);
            const double candidate = answer - correction;
            if (!(candidate > 0.0) || !(candidate < 1.0) || !isfinite(candidate)) {
                break;
            }
            answer = candidate;
            if (fabs(correction) <= 4.0 * PAL_DBL_EPSILON * answer) {
                break;
            }
        }
    }
    return answer;
}
"""


_BETA_CDF_KERNEL = cp.ElementwiseKernel(
    "float64 a, float64 b, float64 x, float64 log_beta",
    "float64 result",
    "result = pal_ibeta(a, b, x, log_beta);",
    "pal_gpu_beta_cdf",
    preamble=_BETA_PREAMBLE,
)

_BETA_CDF_ARRAY_KERNEL = cp.ElementwiseKernel(
    "float64 a, float64 b, float64 x",
    "float64 result",
    "result = pal_ibeta(a, b, x, pal_log_beta(a, b));",
    "pal_gpu_beta_cdf_array",
    preamble=_BETA_PREAMBLE,
)

_BETA_INVERSE_ARRAY_KERNEL = cp.ElementwiseKernel(
    "float64 a, float64 b, float64 p",
    "float64 result",
    "result = pal_ibeta_inverse(a, b, p, pal_log_beta(a, b));",
    "pal_gpu_beta_inverse_array",
    preamble=_BETA_PREAMBLE,
)

_BETA_INVERSE_KERNEL = cp.ElementwiseKernel(
    "float64 a, float64 b, float64 p, float64 log_beta",
    "float64 result",
    "result = pal_ibeta_inverse(a, b, p, log_beta);",
    "pal_gpu_beta_inverse",
    preamble=_BETA_PREAMBLE,
)


def _coerce_device_array(value: t.Any) -> t.Any:
    """Promote device arrays to double precision.

    Args:
        value: Scalar or device array to pass to the beta kernels.

    Returns:
        The device array promoted to float64, or the original value if it is
        already float64 or is not a device array.
    """
    if isinstance(value, cp.ndarray) and value.dtype != cp.float64:
        return value.astype(cp.float64)
    return value


@functools.lru_cache(maxsize=256)
def _scalar_log_beta(a: float, b: float) -> float:
    """Cache normalisation for host scalar shapes without reading device arrays.

    Args:
        a: First positive beta shape parameter.
        b: Second positive beta shape parameter.

    Returns:
        The natural logarithm of B(a, b) as a host float.
    """
    return float(betaln(a, b))


@functools.lru_cache(maxsize=128)
def _scalar_kernels(a: float, b: float) -> tuple[t.Any, ...]:
    """Let CUDA fold constant distribution shapes across the full algorithm.

    Compilation is cached for repeated distribution parameters. Device shape
    arrays continue through the fused kernels without host inspection.

    Args:
        a: First positive beta shape parameter.
        b: Second positive beta shape parameter.

    Returns:
        The cached CDF and inverse-CDF elementwise kernels, in that order,
        specialized for the supplied host scalar shapes.
    """
    key = hashlib.sha256(f"{a.hex()},{b.hex()}".encode()).hexdigest()[:16]
    constants = f"const double a={a:.17e}, b={b:.17e}, log_beta={_scalar_log_beta(a, b):.17e};"
    return tuple(
        cp.ElementwiseKernel(
            "float64 value",
            "float64 result",
            constants + f"result = {function}(a, b, value, log_beta);",
            f"pal_beta_scalar_{name}_{key}",
            preamble=_BETA_PREAMBLE,
        )
        for name, function in (("cdf", "pal_ibeta"), ("inverse", "pal_ibeta_inverse"))
    )


def betainc(a: t.Any, b: t.Any, x: t.Any) -> t.Any:
    """Evaluate the regularized incomplete beta function on the GPU.

    Args:
        a: First positive beta shape parameter, scalar or device array.
        b: Second positive beta shape parameter, scalar or device array.
        x: Evaluation points in the interval from zero to one.

    Returns:
        A device array of regularized beta probabilities, broadcast over the inputs.
    """
    a = _coerce_device_array(a)
    b = _coerce_device_array(b)
    x = _coerce_device_array(x)
    if not any(isinstance(value, cp.ndarray) for value in (a, b, x)):
        x = cp.asarray(x, dtype=cp.float64)
    if not isinstance(a, cp.ndarray) and not isinstance(b, cp.ndarray):
        if (
            a > 0
            and b > 0
            and math.isfinite(a)
            and math.isfinite(b)
            and math.isfinite(_scalar_log_beta(float(a), float(b)))
        ):
            return _scalar_kernels(float(a), float(b))[0](x)
        return _BETA_CDF_KERNEL(a, b, x, _scalar_log_beta(float(a), float(b)))
    return _BETA_CDF_ARRAY_KERNEL(a, b, x)


def betaincinv(a: t.Any, b: t.Any, p: t.Any) -> t.Any:
    """Evaluate the inverse regularized incomplete beta function on the GPU.

    Args:
        a: First positive beta shape parameter, scalar or device array.
        b: Second positive beta shape parameter, scalar or device array.
        p: Cumulative probabilities in the interval from zero to one.

    Returns:
        A device array of beta quantiles, broadcast over the input probabilities
        and shape parameters.
    """
    a = _coerce_device_array(a)
    b = _coerce_device_array(b)
    p = _coerce_device_array(p)
    if not any(isinstance(value, cp.ndarray) for value in (a, b, p)):
        p = cp.asarray(p, dtype=cp.float64)
    if not isinstance(a, cp.ndarray) and not isinstance(b, cp.ndarray):
        if (
            a > 0
            and b > 0
            and math.isfinite(a)
            and math.isfinite(b)
            and math.isfinite(_scalar_log_beta(float(a), float(b)))
        ):
            return _scalar_kernels(float(a), float(b))[1](p)
        return _BETA_INVERSE_KERNEL(a, b, p, _scalar_log_beta(float(a), float(b)))
    return _BETA_INVERSE_ARRAY_KERNEL(a, b, p)


__all__ = ["betainc", "betaincinv"]
