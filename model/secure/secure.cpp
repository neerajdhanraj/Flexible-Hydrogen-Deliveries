// Guarded dispatch. The base run has 19 parameters (indices 0 to 18).
// Define one experiment at compile time:
// START_INVENTORY: par[19] is stock in hours of contract demand.
// INJECTION_LIMIT: par[19] limits new injections, in tonnes per hour.
// ANNUAL_BOOKING: par[19:22] specify the return rule, year of loss and hour.
// RELIABILITY_STUDY, with START_INVENTORY: par[20] is calendar offset and
// par[21] is an optional injection ceiling (negative means no extra ceiling).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
using namespace std;
// Tonnes, hours and EUR. A new command arrives at k+tau. The preceding ramp
// continues to its own target until then. No sign crossing within a command.
struct State {
    double x, debt, carry, buf;
};
struct Move {
    double x, total, first, positive, square;
};
struct Model {
    double S, up, dn, inc, dec, tau, limit, pr, fee, curv;
    int levels;
    double r(double x, double e) const { return e > x ? up : dn; }
    double mass(double x, double e) const { return e + (x - e) * abs(e - x) / (2 * r(x, e)); }
    double brake(double x) const { return x * abs(x) / (2 * (x > 0 ? dn : up)); }
    Move move(double x, double e) const {
        const double duration = abs(e - x) / r(x, e);
        double l = 1. - tau, t = min(l, duration);
        double v = duration > 1.e-14 ? x + (e - x) * t / duration : e;
        double first = t * (x + v) * .5 + (l - t) * e, total = mass(x, e);
        double square = duration * (x * x + e * e + x * e) / 3. + (1 - duration) * e * e;
        return {e, total, first, max(0., total), square};
    }
    // Admissible end rates leave room to brake to zero inside the account.
    void bounds(double x, double b, double &low, double &high) const {
        low = max(x > 0 ? 0. : -dec, x - dn);
        high = min(x < 0 ? 0. : inc, x + up);
        auto stop = [&](double e) { return b + mass(x, e) + brake(e); };
        double z = clamp(0., low, high);
        if (stop(low) < -1e-12) {
            double l = low, h = z;
            if (b > 1e-12 || x != 0)
                for (int i = 0; i < 37; i++) {
                    double m = (l + h) / 2;
                    if (stop(m) < 0)
                        l = m;
                    else
                        h = m;
                }
            low = h;
        }
        if (stop(high) > limit + 1e-12) {
            double l = z, h = high;
            if (b < limit - 1e-12 || x != 0)
                for (int i = 0; i < 37; i++) {
                    double m = (l + h) / 2;
                    if (stop(m) > limit)
                        h = m;
                    else
                        l = m;
                }
            high = l;
        }
        if (low > high)
            low = high = z;
    }
};
struct Plan {
    Model m;
    double F, h, lo, hi, theta, pred[5], fixed[2];
    int left, until, depth;
    double cap, penalty, committed;
    int lead;
    double nextorder = 0;
    double best = 1e100, first = 0, order = 0;
    // Optimize the third flow continuously. Among all flows minimizing
    // third-hour purchases, take the closest to the five-lead stock target.
    double flow(double z, double lower, double target) const {
        return clamp(min(target, z - lower), lo, hi);
    }
    double preferred(double stock) const {
        double s = stock, target = 1e30;
        for (int i = 2; i < min(left, 5); i++) {
            s += pred[i] - h;
            target = min(target, s);
        }
        return target - F * theta;
    }
    static double tidy(double x) { return abs(x) < 1.e-10 ? 0. : x; }
    double lower(double b) const { return max(0., b - 5.6); }
    double upper(double b, int j) const { return min(min(F, b + 5.6), 5.6 * (left - 1 - j)); }
    bool clear(State s) const {
        if (s.x != 0. || s.carry != 0. || s.debt != 0.)
            return false;
        for (int i = 0; i < depth; i++) {
            double z = s.buf + pred[i] - h + (i == 0 ? committed : 0.);
            double a = i == 2 ? lo : fixed[i];
            if (z - a < lower(s.buf) - 1e-11)
                return false;
            s.buf = clamp(z - a, lower(s.buf), upper(s.buf, i));
        }
        return true;
    }

    void search(State s, int j, double score, double firstmove, double nextregular) {
        double l = lower(s.buf), u = upper(s.buf, j);
        double before = s.buf + pred[j] - h + s.carry + (j == 0 ? committed : 0.);
        double a = j < 2 ? fixed[j] : 0.;
        double low, high;
        m.bounds(s.x, s.debt, low, high);
        int recover = int(ceil(s.debt / m.dec) + ceil(m.inc / m.dn) + ceil(m.dec / m.up) + 5);
        if (until - j <= recover) {
            high = low;
        } else if (s.x >= 0 && j < 2 && before - a <= u)
            low = max(low, 0.);
        double prev = -1.e5;
        for (int i = -m.levels; i <= m.levels; i++) {
            double e = tidy(clamp(m.S * i / m.levels, low, high));
            if (abs(e - prev) < 1e-11)
                continue;
            prev = e;
            Move y = m.move(s.x, e);
            double z = before + y.first;
            if (j == 2)
                a = flow(z, l, preferred(s.buf));
            double b = clamp(z - a, l, u);
            // Today's binding purchase has already been added and its cost is sunk.
            // Future purchases cover just the forecast deficit up to the booking.
            double need = max(0., l - z + a);
            double q = (lead && j == 0) ? 0. : min(need, cap);
            double next =
                score + m.pr * q + penalty * (need - q) + m.fee * y.positive + m.curv * y.square;
            double scheduled = (lead && j == 1) ? q : nextregular;
            double f = j == 0 ? e : firstmove;
            State r{e, tidy(s.debt + y.total), tidy(y.total - y.first), b};
            if (j + 1 == depth) {
                next += 100 * r.debt + m.fee * max(0., m.brake(e));
                if (next < best - 1.e-9) {
                    best = next;
                    first = f;
                    order = a;
                    nextorder = scheduled;
                }
            } else if (next < best + 1.e-9)
                search(r, j + 1, next, f, scheduled);
        }
    }
};

extern "C" int dispatch_capped(int n, const double *p, const double *fc, const double *par,
                               double *out, double *detail) {
    const double h = par[0], K = par[1] * 171,
#ifdef RELIABILITY_STUDY
                 I = min(par[21] < 0 ? 5.6 : par[21], min(par[1] * .225, 5.6 - h)),
#elif defined(INJECTION_LIMIT)
                 I = min(par[19], min(par[1] * .225, 5.6 - h)),
#else
                 I = min(par[1] * .225, 5.6 - h),
#endif
                 J = min(h, par[1] * .225 + par[2]);
    const double F = par[3] * h, base = par[4], S = par[5], dt = par[8];
    const int levels = int(par[12]), lead = int(par[15]);
    const double theta = par[13], cap = par[14], penalty = 1000 * par[16];
    double committed = 0.;
    Model m = {S,     par[6], par[7],        min(S, .5 - base), min(S, base - .2),
               dt,    1.20,   par[9] * 1000, par[10] * 1000,    par[11],
               levels};
#ifdef START_INVENTORY
    const double start = par[19] * h;
#else
    const double start = 24 * h;
#endif
#ifdef ANNUAL_BOOKING
    const int mode = int(par[19]), loss = int(par[20]), offset = int(par[21]);
    // mode 0: ordinary regime. 1: restore stock. 2: restore except for empty hand-back.
    // 3: annual empty hand-back. 4: annual restoration except for rate-only suspension.
    // A missing booking spans [loss*8760+offset,(loss+1)*8760+offset).

#endif
    const double P = par[17], user = par[18];
    const bool secure = (P >= 0);
    // Optional credit for supply at the hour of the new nomination.
    const double cover = secure ? min(cap, user) : 0;
    const double room = P + cover - h - m.dec;
    // Reserve an attainable return path for the terminal cavern inventory.
    const double refill = (secure && room >= 0.) ? min(I, room) : I;

    double stock = start, prev = 0, prior = 0, net = 0;
#ifdef RELIABILITY_STUDY
    const int calendar = int(par[20]);
#else
    const int calendar = 0;
#endif
    const double eps = 1.e-7;
    vector<double> a(n + 3, 0.);
    State s{0., 0., 0., 0.};
    for (int k = -2; k < n; k++) {
        int t = k + 2, left = n - k, R = n - 1 - t,
            until = k < 0 ? 8760 : 8759 - (k + calendar) % 8760;
        auto pred = [&](int i) { return fc[5 * (k + 2) + i]; };
        double lo = max(-J, -stock), hi = min(I, K - stock);
        double target = start;
#ifdef ANNUAL_BOOKING
        if (mode > 0 && t < n) {
            // Cover the first year's residual five hours with rights already in force.
            const int phase = max(0, t - offset) / 8760;
            const int boundary = min(n, (phase + 1) * 8760 + offset);
            R = boundary - 1 - t;
            if (mode == 3 && boundary < n)
                target = 0.;
            if (mode == 2 && (phase + 1 == loss || phase == loss))
                target = 0.;
            if ((mode == 2 || mode == 4) && phase == loss) {
                lo = hi = 0.;
            }
        }
#endif
        if (max(prev, prior) > 0)
            lo = 0;
        if (min(prev, prior) < 0)
            hi = 0;
        double order = 0;
        if (t < n) {
            double low = 1e35, high = -1e35;
            for (int sign = -1; sign <= 1; ++sign) {
                int wait = sign != 0 ? 2 : (prev != 0 ? 1 : 0);
                int pos = sign != 0 ? sign : prev > 0 ? 1 : prev < 0 ? -1 : 0;
                double L = max(lo, target - stock - refill * max(0, R - (pos < 0 ? wait : 0)));
                double U = min(hi, target - stock + J * max(0, R - (pos > 0 ? wait : 0)));
                if (sign >= 0)
                    L = max(L, 0.);
                if (sign <= 0)
                    U = min(U, 0.);
                if (U + 1.e-9 < L)
                    continue;
                low = min(low, L);
                high = max(high, U);
            }
            if (high + 1e-8 < low)
                return 2;
            lo = low;
            hi = max(low, high);
        }
        Plan f{m,
               F,
               h,
               lo,
               hi,
               theta,
               {pred(0), pred(1), pred(2), pred(3), pred(4)},
               {k >= 0 ? a[k] : 0., k >= -1 ? a[k + 1] : 0.},
               left,
               until,
               min(left, 3),
               cap,
               penalty,
               committed,
               lead};
        double e = 0;
        if (k < 0 || S == 0 || f.clear(s)) {
            double b = s.buf;
            for (int j = max(0, -k); j < min(2, left); j++) {
                double raw = b + pred(j) - h - f.fixed[j] + (j == 0 ? committed : 0.);
                if (lead && j == 1)
                    f.nextorder = clamp(f.lower(b) - raw, 0., cap);
                b = clamp(raw, f.lower(b), f.upper(b, j));
            }
            if (t < n)
                order = f.flow(b + pred(2) - h, f.lower(b), f.preferred(b));
        } else {
            f.search(s, 0, 0., 0., 0.);
            e = f.first;
            order = f.order;
        }

        // Project only new orders; current production is not observed.
        double oldorder = order, oldq = f.nextorder;
        if (secure && k < n - 1) {
            double b = s.buf;
            if (k >= 0) {
                double cur = s.carry + m.move(s.x, e).first;
                b = clamp(b + committed - h - a[k] + cur, f.lower(b), f.upper(b, 0));
            }
            if (k >= -1) {
                double need = h + m.dec + a[k + 1] - min(5.6, b) - P;
                f.nextorder = clamp(max(f.nextorder, need), 0., cap);
                b = clamp(b + f.nextorder - h - a[k + 1] - m.dec, f.lower(b), f.upper(b, 1));
            }
            if (t < n)
                order = clamp(min(order, room + min(b, 5.6)), lo, hi);
        }
        if (t < n) {
            a[t] = Plan::tidy(order);
            stock += a[t];
            if (stock < -eps || stock > K + eps || a[t] > I + eps || a[t] < -J - eps ||
                prior * a[t] < -1.e-10 || prev * a[t] < -1.e-10)
                return 3;
            prior = prev;
            prev = a[t];
        }
        if (k < 0) {
            committed = f.nextorder;
            continue;
        }
        Move y = m.move(s.x, e);
        double cur = s.carry + y.first;
        double raw = s.buf + p[k] - a[k] - h + cur;
        const double lower = f.lower(s.buf), upper = f.upper(s.buf, 0);
        double gas = lead ? committed : clamp(lower - raw, 0., cap);
        double b = clamp(raw + gas, lower, upper);
        double residual = max(0., lower - raw - gas), spill = max(0., raw + gas - upper);
        if (gas < 0. || gas > cap + eps || abs(raw + gas + residual - spill - b) > eps ||
            lower > upper + eps)
            return 8;
        committed = f.nextorder;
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
        double *r = out + 18 * ((k + calendar) / 8760);
        r[0] += gas;
        r[1] += residual;
        r[2] += spill;
        r[3] += max(0., a[k]);
        r[4] += y.positive;
        r[5] += y.square;
        r[6] = max(r[6], gas);
        r[7] = max(r[7], residual);
        r[8] += (residual > eps);
        r[9] = max(r[9], s.debt);
        r[10] += (gas > eps);
        r[11] = max(r[11], gas + residual);
        r[12] += max(0., residual - P);
        r[13] += (residual > P + eps);
        r[14] += (oldorder > order + eps);
        r[15] += f.nextorder - oldq;
        r[16] += oldorder - order;
        r[17] = max(r[17], abs(s.debt - net - s.carry));
        if (detail) {
            double d[] = {a[k],   cur,      b,        gas,       spill,    e,
                          s.debt, y.square, residual, committed, oldorder, oldq};
            copy(d, d + 12, detail + 12 * k);
        }
    }
    if (abs(stock - start) + abs(s.buf) > eps)
        return 7;
    return 0;
}
