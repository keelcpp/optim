#include "keel/format.h"
#include "keel/math.h"
#include "keel/optim.h"
#include "keel/string.h"

namespace {

keel::i32 g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        keel::eprintln("FAIL: %s", msg);
        ++g_failures;
    }
}

void check_near(keel::f64 got, keel::f64 expected, keel::f64 tol, const char* msg) {
    if (keel::abs(got - expected) > tol || keel::is_nan(got)) {
        keel::eprintln("FAIL: %s (got %.15g, expected %.15g, tol %.3g)", msg, got, expected, tol);
        ++g_failures;
    }
}

void test_brent_root_and_fzero() {
    auto f = [](keel::f64 x) { return x * x - 2.0; };
    auto r1 = keel::optim::brent_root(f, 0.0, 2.0);
    check(r1.is_ok(), "brent_root ok");
    check_near(r1.value().x, keel::sqrt(2.0), 1e-14, "brent_root sqrt(2)");

    auto r2 = keel::optim::fzero([](keel::f64 x) { return keel::cos(x) - x; }, 0.5);
    check(r2.is_ok(), "fzero cos(x)-x ok");
    check_near(r2.value().x, 0.7390851332151607, 1e-14, "fzero Dottie number");

    auto r_even = keel::optim::fzero([](keel::f64 x) { return x * x - 4.0; }, 0.0);
    check(r_even.is_ok(), "fzero symmetric x^2-4 from 0");
    check_near(keel::abs(r_even.value().x), 2.0, 1e-14, "fzero |x|==2");

    auto r_big = keel::optim::brent_root([](keel::f64 x) { return x - 1234.567890123456; }, 1000.0,
                                         1500.0, 1e-15);
    check(r_big.is_ok(), "brent_root large root ok");
    check_near(r_big.value().x, 1234.567890123456, 1e-12, "brent_root large root precision");

    auto r_nan =
        keel::optim::brent_root([](keel::f64 x) { return (x > 0.5) ? keel::kNaN : -1.0; }, 0.0, 1.0);
    check(r_nan.error() == keel::ErrorCode::InvalidArgument, "brent_root NaN endpoint rejected");

    auto br_nan =
        keel::optim::find_bracket([](keel::f64 x) { return (x > 0.0) ? keel::kNaN : -1.0; }, 0.0, 10);
    check(br_nan.error() == keel::ErrorCode::InvalidArgument,
          "find_bracket NaN returns InvalidArgument");

    auto bad = keel::optim::brent_root([](keel::f64 x) { return x * x + 1.0; }, -1.0, 1.0);
    check(bad.error() == keel::ErrorCode::InvalidArgument, "brent_root no sign change");

    auto nobr = keel::optim::find_bracket([](keel::f64 x) { return x * x + 1.0; }, 0.0, 10);
    check(nobr.error() == keel::ErrorCode::NotConverged, "find_bracket NotConverged");
}

void test_brent_min() {
    auto f = [](keel::f64 x) { return (x - 1.25) * (x - 1.25) + 3.0; };
    auto r = keel::optim::brent_min(f, -2.0, 5.0, 1e-10);
    check(r.is_ok(), "brent_min ok");
    check_near(r.value().x, 1.25, 1e-7, "brent_min argmin");
    check_near(r.value().fval, 3.0, 1e-12, "brent_min fval");

    auto f0 = [](keel::f64 x) { return x * x; };
    auto r0 = keel::optim::brent_min(f0, -1.0, 2.0, 1e-12);
    check(r0.is_ok(), "brent_min near zero ok");
    check_near(r0.value().x, 0.0, 1e-11, "brent_min tight tol near zero");

    auto r_max = keel::optim::brent_min(f, -2.0, 5.0, 1e-12, 2);
    check(r_max.error() == keel::ErrorCode::NotConverged, "brent_min NotConverged");

    check(keel::optim::brent_min(f, 2.0, 1.0).error() == keel::ErrorCode::InvalidArgument,
          "brent_min bad bounds");
}

void test_nelder_mead() {
    auto rosen = [](keel::ArrayRef<keel::f64> x) {
        const keel::f64 a = 1.0 - x[0];
        const keel::f64 b = x[1] - x[0] * x[0];
        return a * a + 100.0 * b * b;
    };
    const keel::f64 x0[2] = {-1.2, 1.0};
    auto r = keel::optim::nelder_mead(rosen, x0, 1e-8, 2000);
    check(r.is_ok(), "nelder_mead rosenbrock ok");
    check(r.value().x.size() == 2, "nelder_mead dim == 2");
    check_near(r.value().x[0], 1.0, 1e-4, "nelder_mead x[0]");
    check_near(r.value().x[1], 1.0, 1e-4, "nelder_mead x[1]");
    check_near(r.value().fval, 0.0, 1e-7, "nelder_mead fval");

    keel::f64 out_x[2] = {};
    auto r_into = keel::optim::nelder_mead_into(rosen, x0, 1e-8, 2000, out_x);
    check(r_into.is_ok(), "nelder_mead_into ok");
    check_near(out_x[0], r.value().x[0], 1e-15, "nelder_mead_into x[0]");
    check_near(out_x[1], r.value().x[1], 1e-15, "nelder_mead_into x[1]");

    auto r_max = keel::optim::nelder_mead(rosen, x0, 1e-12, 5);
    check(r_max.error() == keel::ErrorCode::NotConverged, "nelder_mead NotConverged");

    const keel::f64 x_nan[2] = {1.0, keel::kNaN};
    check(keel::optim::nelder_mead(rosen, x_nan).error() == keel::ErrorCode::InvalidArgument,
          "nelder_mead NaN x0");
    check(keel::optim::nelder_mead(rosen, {}).error() == keel::ErrorCode::InvalidArgument,
          "nelder_mead empty x0");
}

void dump_reference() {
    auto r1 =
        keel::optim::brent_root([](keel::f64 x) { return keel::exp(-x) - x; }, 0.0, 2.0, 1e-15)
            .value();
    auto r2 =
        keel::optim::fzero([](keel::f64 x) { return x * x * x - 2.0 * x - 5.0; }, 2.0, 1e-15)
            .value();
    auto r3 = keel::optim::brent_root([](keel::f64 x) { return keel::sin(x) - 0.5 * x; }, 1.0, 3.0,
                                      1e-15)
                  .value();
    keel::println("root_exp_x: %.17g", r1.x);
    keel::println("root_cubic: %.17g", r2.x);
    keel::println("root_sin_halfx: %.17g", r3.x);

    auto m1 = keel::optim::brent_min([](keel::f64 x) { return keel::exp(x) - 3.0 * x; }, 0.0, 3.0,
                                     1e-10)
                  .value();
    auto m2 = keel::optim::brent_min(
                  [](keel::f64 x) { return x * keel::sin(x) + x * x * 0.25; }, -2.0, 4.0, 1e-10)
                  .value();
    keel::println("min_exp_3x: %.17g %.17g", m1.x, m1.fval);
    keel::println("min_xsinx: %.17g %.17g", m2.x, m2.fval);

    auto rosen = [](keel::ArrayRef<keel::f64> x) {
        const keel::f64 a = 1.0 - x[0];
        const keel::f64 b = x[1] - x[0] * x[0];
        return a * a + 100.0 * b * b;
    };
    const keel::f64 x0_r[2] = {-1.2, 1.0};
    auto nm1 = keel::optim::nelder_mead(rosen, x0_r, 1e-10, 4000).value();
    keel::println("nm_rosen: %.17g %.17g %.17g", nm1.x[0], nm1.x[1], nm1.fval);

    auto himmel_like = [](keel::ArrayRef<keel::f64> x) {
        return (x[0] - 2.0) * (x[0] - 2.0) + 3.0 * (x[1] + 1.5) * (x[1] + 1.5) +
               0.5 * (x[2] - 0.75) * (x[2] - 0.75) + 0.2 * (x[0] - 2.0) * (x[1] + 1.5);
    };
    const keel::f64 x0_3[3] = {0.0, 0.0, 0.0};
    auto nm2 = keel::optim::nelder_mead(himmel_like, x0_3, 1e-10, 4000).value();
    keel::println("nm_quad3d: %.17g %.17g %.17g %.17g", nm2.x[0], nm2.x[1], nm2.x[2], nm2.fval);
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && keel::StringRef(argv[1]) == "--dump-ref") {
        dump_reference();
        return 0;
    }
    test_brent_root_and_fzero();
    test_brent_min();
    test_nelder_mead();
    if (g_failures == 0) {
        keel::println("ALL keel::optim TESTS PASSED");
        return 0;
    }
    keel::eprintln("%d FAILURE(S)", g_failures);
    return 1;
}
