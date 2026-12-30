#include "../secure/secure.cpp"

// The shadow (fixed-delivery) controller has already chosen nominations n(k+2)
// and purchases q(k+1) at k. It does not see refinery response. Only use
// information known at k. The forecast for k+2 does not count on future orders.
extern "C" int shadow(int n, double H, double S, const double *prod, const double *pred,
                      const double *base, double *d) {
    const double h = 30000. / 8760., eps = 1e-7;
    State s{0., 0., 0., 0.};
    Model m = {S, .05, .075, S, S, .25, 1.2, 4000., 500., 500., 2};
    double net = 0;
    for (int k = 0; k < n; k++) {
        int left = n - k, until = 8759 - k % 8760;
        auto a = [&](int i) { return i < n ? base[12 * i] : 0.; };
        auto q = [&](int i) { return i < n ? base[12 * i + 3] : 0.; };
        const double *fc = pred + 5 * (k + 2);
        Plan f{m,
               H * h,
               h,
               a(k + 2),
               a(k + 2),
               .5,
               {fc[0], fc[1] + q(k + 1), fc[2], fc[3], fc[4]},
               {a(k), a(k + 1)},
               left,
               until,
               min(left, 3),
               0.,
               14000.,
               q(k),
               1};
        double e = 0.;
        if (S > 0 && !f.clear(s)) {
            f.search(s, 0, 0., 0., 0.);
            e = f.first;
        }
        Move y = m.move(s.x, e);
        double cur = s.carry + y.first;
        const double raw = s.buf + prod[k] - a(k) - h + cur + q(k);
        const double lower = f.lower(s.buf), upper = f.upper(s.buf, 0);
        double b = clamp(raw, lower, upper);
        double residual = max(0., lower - raw), spill = max(0., raw - upper);
        if (abs(raw + residual - spill - b) > eps || lower > upper + eps)
            return 8;
        net += cur;
        if (e < -m.dec - eps || e > m.inc + eps || e - s.x > m.up + eps || s.x - e > m.dn + eps ||
            e * s.x < -eps)
            return 4;
        s = {e, Plan::tidy(s.debt + y.total), Plan::tidy(y.total - y.first), b};
        if (abs(s.debt - net - s.carry) > eps || s.debt < -eps || s.debt > 1.2 + eps ||
            abs(net) > 1.2 + eps || net < -eps)
            return 5;
        if (until == 0 && (abs(s.debt) + abs(e) + abs(net) + abs(s.carry) > eps))
            return 6;
        double data[] = {b, net, cur, residual, y.positive, y.square, spill};
        copy(data, data + 7, d + 7 * k);
    }
    return 0;
}
