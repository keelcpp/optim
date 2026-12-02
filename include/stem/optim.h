#pragma once

#include "keel/array.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/function_ref.h"
#include "keel/math.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace stem::optim {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::f64;
using keel::FunctionRef;
using keel::i32;
using keel::MutArrayRef;
using keel::Result;

using ScalarFn = FunctionRef<f64(f64)>;
using VectorFn = FunctionRef<f64(ArrayRef<f64>)>;

struct BracketResult {
    f64 a = 0.0;
    f64 b = 0.0;
};

struct ScalarResult {
    f64 x = 0.0;
    f64 fval = 0.0;
    i32 iterations = 0;
};

struct OptimStats {
    f64 fval = 0.0;
    i32 iterations = 0;
};

struct VectorResult {
    Array<f64> x;
    f64 fval = 0.0;
    i32 iterations = 0;

    VectorResult() noexcept = default;
    explicit VectorResult(Allocator* alloc) noexcept : x(alloc) {}
    VectorResult(Array<f64> x_in, f64 fval_in, i32 iterations_in) noexcept
        : x(keel::move(x_in)), fval(fval_in), iterations(iterations_in) {}
};

/// Expand an interval outward from `x0` until a sign change is found.
/// Returns `a == b` if an exact root is hit during expansion, `ErrorCode::InvalidArgument` if `fn`
/// evaluates to NaN/Inf, or `ErrorCode::NotConverged` if no sign change is found within `max_expansions`.
[[nodiscard]] Result<BracketResult> find_bracket(ScalarFn fn, f64 x0, i32 max_expansions = 60);

/// Brent's method root finder on `[a, b]` (requires `f(a)` and `f(b)` to have
/// opposite signs, or one endpoint to be an exact root).
[[nodiscard]] Result<ScalarResult> brent_root(ScalarFn fn, f64 a, f64 b, f64 tol = 1e-15,
                                              i32 max_iter = 200);

/// Scalar root finder starting from initial guess `x0` (auto-brackets then runs `brent_root`).
[[nodiscard]] Result<ScalarResult> fzero(ScalarFn fn, f64 x0, f64 tol = 1e-15, i32 max_iter = 200);

/// Bounded 1D minimization on `[a, b]` via Brent's golden-section + parabolic hybrid.
[[nodiscard]] Result<ScalarResult> brent_min(ScalarFn fn, f64 a, f64 b, f64 tol = 1e-6,
                                             i32 max_iter = 200);

/// Unconstrained multi-dimensional minimization via Nelder-Mead simplex into `out_x` (`out_x.size() >= x0.size()`).
[[nodiscard]] Result<OptimStats> nelder_mead_into(VectorFn fn, ArrayRef<f64> x0,
                                                  MutArrayRef<f64> out_x,
                                                  Allocator* alloc = nullptr);
[[nodiscard]] Result<OptimStats> nelder_mead_into(VectorFn fn, ArrayRef<f64> x0, f64 tol,
                                                  i32 max_iter, MutArrayRef<f64> out_x,
                                                  Allocator* alloc = nullptr);

/// Unconstrained multi-dimensional minimization via Nelder-Mead simplex.
[[nodiscard]] Result<VectorResult> nelder_mead(VectorFn fn, ArrayRef<f64> x0, f64 tol = 1e-4,
                                               i32 max_iter = 500, Allocator* alloc = nullptr);

} // namespace stem::optim
