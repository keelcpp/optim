#include "stem/optim.h"

#include "keel/arena.h"

using namespace keel;

namespace stem::optim {

namespace {

[[nodiscard]] bool opposite_signs(f64 u, f64 v) noexcept {
    if (!is_finite(u) || !is_finite(v)) return false;
    return (u < 0.0 && v > 0.0) || (u > 0.0 && v < 0.0);
}

[[nodiscard]] bool better_val(f64 a, f64 b) noexcept {
    if (is_nan(a)) return false;
    if (is_nan(b)) return true;
    return a < b;
}

} // namespace

Result<BracketResult> find_bracket(ScalarFn fn, f64 x0, i32 max_expansions) {
    if (fn.empty() || !is_finite(x0) || max_expansions <= 0) return ErrorCode::InvalidArgument;

    f64 step = (x0 == 0.0) ? 0.02 : (keel::abs(x0) * 0.02);
    if (step == 0.0 || !is_finite(step)) step = 0.02;

    f64 a = x0;
    f64 b = x0;
    f64 fa = fn(a);
    if (!is_finite(fa)) return ErrorCode::InvalidArgument;
    if (fa == 0.0) return BracketResult{a, a};
    f64 fb = fa;

    f64 scale = 1.0;
    for (i32 i = 0; i < max_expansions; ++i) {
        const f64 s = step * scale;
        if (!is_finite(s)) break;
        scale *= 2.0;
        const f64 a_prev = a;
        const f64 fa_prev = fa;
        const f64 b_prev = b;
        const f64 fb_prev = fb;
        a = x0 - s;
        b = x0 + s;
        if (!is_finite(a) || !is_finite(b)) break;
        fa = fn(a);
        if (!is_finite(fa)) return ErrorCode::InvalidArgument;
        if (fa == 0.0) return BracketResult{a, a};
        fb = fn(b);
        if (!is_finite(fb)) return ErrorCode::InvalidArgument;
        if (fb == 0.0) return BracketResult{b, b};
        if (opposite_signs(fa, fb)) return BracketResult{a, b};
        if (opposite_signs(fa_prev, fa)) return BracketResult{a, a_prev};
        if (opposite_signs(fb_prev, fb)) return BracketResult{b_prev, b};
    }
    return ErrorCode::NotConverged;
}

Result<ScalarResult> brent_root(ScalarFn fn, f64 a, f64 b, f64 tol, i32 max_iter) {
    if (fn.empty() || !is_finite(a) || !is_finite(b) || !(tol > 0.0) || !is_finite(tol) ||
        max_iter <= 0) {
        return ErrorCode::InvalidArgument;
    }
    constexpr f64 kEps = 2.2204460492503131e-16;

    f64 fa = fn(a);
    f64 fb = fn(b);
    if (!is_finite(fa) || !is_finite(fb)) return ErrorCode::InvalidArgument;
    if (fa == 0.0) return ScalarResult{a, 0.0, 0};
    if (fb == 0.0) return ScalarResult{b, 0.0, 0};
    if (!opposite_signs(fa, fb)) return ErrorCode::InvalidArgument;

    f64 c = a;
    f64 fc = fa;
    f64 d = b - a;
    f64 e = d;

    for (i32 it = 0; it < max_iter; ++it) {
        if ((fb < 0.0) == (fc < 0.0)) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if (keel::abs(fc) < keel::abs(fb)) {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        const f64 tol1 = 2.0 * kEps * keel::abs(b) + 0.5 * tol;
        const f64 xm = 0.5 * (c - b);
        if (keel::abs(xm) <= tol1 || fb == 0.0) {
            return ScalarResult{b, fb, it};
        }

        if (keel::abs(e) >= tol1 && keel::abs(fa) > keel::abs(fb)) {
            const f64 s = fb / fa;
            f64 p = 0.0;
            f64 q = 0.0;
            if (a == c) {
                p = 2.0 * xm * s;
                q = 1.0 - s;
            } else {
                const f64 r = fb / fc;
                const f64 sa = fa / fc;
                p = s * (2.0 * xm * sa * (sa - r) - (b - a) * (r - 1.0));
                q = (sa - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if (p > 0.0) q = -q;
            p = keel::abs(p);
            const f64 min1 = 3.0 * xm * q - keel::abs(tol1 * q);
            const f64 min2 = keel::abs(e * q);
            if (2.0 * p < min(min1, min2)) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if (keel::abs(d) > tol1) {
            b += d;
        } else {
            b += (xm > 0.0 ? keel::abs(tol1) : -keel::abs(tol1));
        }
        fb = fn(b);
        if (!is_finite(fb)) {
            return ErrorCode::InvalidArgument;
        }
    }
    return ErrorCode::NotConverged;
}

Result<ScalarResult> fzero(ScalarFn fn, f64 x0, f64 tol, i32 max_iter) {
    if (fn.empty() || !is_finite(x0) || !(tol > 0.0) || !is_finite(tol) || max_iter <= 0) {
        return ErrorCode::InvalidArgument;
    }
    KEEL_TRY_ASSIGN(BracketResult br, find_bracket(fn, x0));
    if (br.a == br.b) return ScalarResult{br.a, 0.0, 0};
    f64 lo = br.a;
    f64 hi = br.b;
    if (lo > hi) swap(lo, hi);
    return brent_root(fn, lo, hi, tol, max_iter);
}

Result<ScalarResult> brent_min(ScalarFn fn, f64 a, f64 b, f64 tol, i32 max_iter) {
    if (fn.empty() || !is_finite(a) || !is_finite(b) || a >= b || !(tol > 0.0) || !is_finite(tol) ||
        max_iter <= 0) {
        return ErrorCode::InvalidArgument;
    }
    const f64 gold = 0.5 * (3.0 - keel::sqrt(5.0));
    constexpr f64 kSqrtEps = 1.4901161193847656e-8;

    f64 x = a + gold * (b - a);
    f64 w = x;
    f64 v = x;
    f64 fx = fn(x);
    if (!is_finite(fx)) return ErrorCode::InvalidArgument;
    f64 fw = fx;
    f64 fv = fx;
    f64 d = 0.0;
    f64 e = 0.0;

    for (i32 it = 0; it < max_iter; ++it) {
        const f64 m = a + 0.5 * (b - a);
        const f64 t1 = kSqrtEps * keel::abs(x) + tol / 3.0;
        const f64 t2 = 2.0 * t1;
        if (keel::abs(x - m) <= (t2 - 0.5 * (b - a))) {
            return ScalarResult{x, fx, it};
        }

        bool use_gold = true;
        if (keel::abs(e) > t1) {
            const f64 r1 = (x - w) * (fx - fv);
            f64 q = (x - v) * (fx - fw);
            f64 p = (x - v) * q - (x - w) * r1;
            q = 2.0 * (q - r1);
            if (q > 0.0) p = -p;
            q = keel::abs(q);
            const f64 etemp = e;
            e = d;
            if (keel::abs(p) < keel::abs(0.5 * q * etemp) && p > q * (a - x) && p < q * (b - x)) {
                d = p / q;
                const f64 u = x + d;
                if ((u - a) < t2 || (b - u) < t2) d = (m >= x ? t1 : -t1);
                use_gold = false;
            }
        }
        if (use_gold) {
            e = (x >= m ? (a - x) : (b - x));
            d = gold * e;
        }
        const f64 u = (keel::abs(d) >= t1) ? (x + d) : (x + (d >= 0.0 ? t1 : -t1));
        const f64 fu = fn(u);
        if (!is_finite(fu)) {
            return ErrorCode::InvalidArgument;
        }

        if (fu <= fx) {
            if (u >= x) {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if (u < x) {
                a = u;
            } else {
                b = u;
            }
            if (fu <= fw || w == x) {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if (fu <= fv || v == x || v == w) {
                v = u;
                fv = fu;
            }
        }
    }
    return ErrorCode::NotConverged;
}

Result<OptimStats> nelder_mead_into(VectorFn fn, ArrayRef<f64> x0, MutArrayRef<f64> out_x,
                                    Allocator* scratch_alloc) {
    return nelder_mead_into(fn, x0, 1e-4, 500, out_x, scratch_alloc);
}

Result<OptimStats> nelder_mead_into(VectorFn fn, ArrayRef<f64> x0, f64 tol, i32 max_iter,
                                    MutArrayRef<f64> out_x, Allocator* scratch_alloc) {
    if (fn.empty() || x0.empty() || out_x.size() < x0.size() || !(tol > 0.0) || !is_finite(tol) ||
        max_iter <= 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = x0.size();
    for (usize i = 0; i < n; ++i) {
        if (!is_finite(x0[i])) {
            return ErrorCode::InvalidArgument;
        }
    }

    constexpr f64 kAlpha = 1.0; // reflection
    constexpr f64 kGamma = 2.0; // expansion
    constexpr f64 kRho = 0.5;   // contraction
    constexpr f64 kSigma = 0.5; // shrink

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* salloc = scratch.allocator();

    auto eval_at = [&](const f64* ptr) -> f64 { return fn(ArrayRef<f64>(ptr, n)); };

    Array<f64> sx((n + 1) * n, salloc);
    Array<f64> fv(n + 1, salloc);

    for (usize j = 0; j < n; ++j) sx[j] = x0[j];
    fv[0] = eval_at(sx.data());
    for (usize i = 1; i <= n; ++i) {
        for (usize j = 0; j < n; ++j) sx[i * n + j] = x0[j];
        const f64 xi = x0[i - 1];
        sx[i * n + (i - 1)] = (xi != 0.0) ? (1.05 * xi) : 0.00025;
        fv[i] = eval_at(sx.data() + i * n);
    }

    Array<usize> ord(n + 1, salloc);
    Array<f64> new_sx((n + 1) * n, salloc);
    Array<f64> new_fv(n + 1, salloc);
    Array<f64> centroid(n, salloc);
    Array<f64> xr(n, salloc);
    Array<f64> xe(n, salloc);
    Array<f64> xc(n, salloc);

    for (i32 it = 0; it < max_iter; ++it) {
        for (usize i = 0; i <= n; ++i) ord[i] = i;
        for (usize i = 1; i <= n; ++i) {
            const usize key = ord[i];
            const f64 key_val = fv[key];
            usize j = i;
            while (j > 0 && better_val(key_val, fv[ord[j - 1]])) {
                ord[j] = ord[j - 1];
                --j;
            }
            ord[j] = key;
        }

        for (usize i = 0; i <= n; ++i) {
            const f64* src = sx.data() + ord[i] * n;
            f64* dst = new_sx.data() + i * n;
            for (usize j = 0; j < n; ++j) dst[j] = src[j];
            new_fv[i] = fv[ord[i]];
        }
        swap(sx, new_sx);
        swap(fv, new_fv);

        if (!is_finite(fv[0])) {
            return ErrorCode::InvalidArgument;
        }

        const f64 fspread = is_finite(fv[n]) ? (fv[n] - fv[0]) : Limits<f64>::infinity();
        f64 xspread = 0.0;
        for (usize i = 1; i <= n; ++i) {
            for (usize j = 0; j < n; ++j) {
                xspread = max(xspread, keel::abs(sx[i * n + j] - sx[j]));
            }
        }
        if (fspread <= tol && xspread <= tol) {
            for (usize j = 0; j < n; ++j) out_x[j] = sx[j];
            return OptimStats{fv[0], it};
        }

        for (usize j = 0; j < n; ++j) centroid[j] = 0.0;
        for (usize i = 0; i < n; ++i) {
            for (usize j = 0; j < n; ++j) centroid[j] += sx[i * n + j];
        }
        const f64 inv_n = 1.0 / as<f64>(n);
        for (usize j = 0; j < n; ++j) centroid[j] *= inv_n;

        for (usize j = 0; j < n; ++j) {
            xr[j] = centroid[j] + kAlpha * (centroid[j] - sx[n * n + j]);
        }
        const f64 fxr = eval_at(xr.data());

        if (better_val(fxr, fv[0])) {
            for (usize j = 0; j < n; ++j) xe[j] = centroid[j] + kGamma * (xr[j] - centroid[j]);
            const f64 fxe = eval_at(xe.data());
            if (better_val(fxe, fxr)) {
                for (usize j = 0; j < n; ++j) sx[n * n + j] = xe[j];
                fv[n] = fxe;
            } else {
                for (usize j = 0; j < n; ++j) sx[n * n + j] = xr[j];
                fv[n] = fxr;
            }
        } else if (better_val(fxr, fv[n - 1])) {
            for (usize j = 0; j < n; ++j) sx[n * n + j] = xr[j];
            fv[n] = fxr;
        } else {
            const bool outside = better_val(fxr, fv[n]);
            const f64* base = outside ? xr.data() : (sx.data() + n * n);
            for (usize j = 0; j < n; ++j) xc[j] = centroid[j] + kRho * (base[j] - centroid[j]);
            const f64 fxc = eval_at(xc.data());
            const f64 fcompare = outside ? fxr : fv[n];
            if (!is_nan(fxc) && (is_nan(fcompare) || fxc <= fcompare)) {
                for (usize j = 0; j < n; ++j) sx[n * n + j] = xc[j];
                fv[n] = fxc;
            } else {
                for (usize i = 1; i <= n; ++i) {
                    for (usize j = 0; j < n; ++j) {
                        sx[i * n + j] = sx[j] + kSigma * (sx[i * n + j] - sx[j]);
                    }
                    fv[i] = eval_at(sx.data() + i * n);
                }
            }
        }
    }

    return ErrorCode::NotConverged;
}

Result<VectorResult> nelder_mead(VectorFn fn, ArrayRef<f64> x0, f64 tol, i32 max_iter,
                                 Allocator* alloc) {
    if (fn.empty() || x0.empty() || !(tol > 0.0) || !is_finite(tol) || max_iter <= 0) {
        return ErrorCode::InvalidArgument;
    }
    Array<f64> out_x(x0.size(), alloc);
    KEEL_TRY_ASSIGN(const OptimStats st,
                    nelder_mead_into(fn, x0, tol, max_iter, MutArrayRef<f64>(out_x), alloc));
    return VectorResult(keel::move(out_x), st.fval, st.iterations);
}

} // namespace stem::optim
