// Three independent trains. Power in MW, mass in tonnes, one-hour dispatch.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

namespace {
struct State {
    int on = 0, warm = 0;
    bool failed = false;
};
constexpr int plannedDay[3] = {122, 166, 210}; // one-based normalized days
bool leap(int y) { return y % 4 == 0 && (y % 100 != 0 || y % 400 == 0); }
double yield(double x, double m, int id) {
    // piecewise-linear output normalized to one unit of nominal capacity
    if (id == 6)
        return x;
    double lo = .85 * m, mid = .52;
    return x <= .5 ? lo + (mid - lo) * (x - m) / (.5 - m) : mid + (1. - mid) * (x - .5) / .5;
}
} // namespace
extern "C" void simulate(const double *mw, int n, int year0, bool greg, unsigned seed, int variant,
                         double *prod, double *diag) {
    int y = year0, hour = 0;
    std::mt19937 rng(seed);
    State st[3];
    const bool trains = variant == 4, fast = variant == 1, slow = variant == 2;
    const bool no_outage = variant == 3;
    for (int t = 0; t < n; ++t, ++hour) {
        if (hour == 8760 + (greg && leap(y) ? 24 : 0)) {
            hour = 0;
            ++y;
        }
        double rem = mw[t], h2 = 0;
        double draw[3];
        for (auto &z : draw)
            z = rng() / 4294967296.;
        for (int j = 0; j < 3; j++) {
            int i = (variant == 5 || variant == 7) ? (j + 2) % 3 : j;
            bool pem = i != 2;
            int size = trains ? 1 : (pem ? 50 : 10);
            double r = 100. / size;
            double m = pem ? (slow ? .10 : .05) : (fast ? .15 : slow ? .30 : .20);
            double cb = fast ? 0. : (pem ? (slow ? 15. : 5.) : (slow ? 60. : 20.));
            double wb = fast ? 0. : (pem ? .5 : 1.);
            double cap = (pem ? 1.8 : 2.) / size;
            auto &s = st[i];
            double u = draw[variant == 5 ? j : i];
            bool maint = hour / 24 + 1 >= plannedDay[i] && hour / 24 + 1 < plannedDay[i] + 15;
            s.failed = s.failed ? u >= 1. / 24 : u < (.03 / .97) / 24;
            bool off = (!no_outage && (maint || s.failed));
            double ceiling = off ? 0. : std::min(rem, 100.);
            // Engage only the number needed to cover the assigned MW.
            int act =
                ceiling + 1e-10 < r * m ? 0 : std::min(size, (int)std::ceil(ceiling / r - 1e-12));
            int hold = std::max(
                0, std::min(s.on - act,
                            (int)std::floor((ceiling - act * m * r) / (.015 * r) + 1e-10)));
            double standby = hold * .015 * r;
            double P = act ? ceiling - standby : 0.;
            double load = act ? P / (r * act) : 0.;
            int warm = std::min(std::max(act - s.on, 0), s.warm);
            int cold = std::max(0, act - s.on - s.warm);
            double lost = (cb * cold + wb * warm) / 60.;
            double gas = act ? cap * yield(load, m, variant) * (act - lost) : 0.;
            // During starts the skid consumes at minimum load, no product.
            double starting = lost * m * r;
            double energy = P * (act ? (1. - lost / act) : 0.) + starting + standby;
            if (diag) {
                double *f = diag + t * 3 * 12 + i * 12;
                f[0] = gas;
                f[1] = energy;
                f[2] = starting;
                f[3] = standby;
                f[4] = cold;
                f[5] = warm;
                f[6] = hold;
                f[7] = act;
                f[8] = load;
                f[9] = off;
                f[10] = !no_outage && maint;
                f[11] = !no_outage && s.failed;
            }
            // Reserve throughout the hour, rather than reusing transient released MW.
            rem = std::max(0., rem - P - standby);
            h2 += gas;
            s.on = act;
            s.warm = hold;
        }
        prod[t] = h2;
    }
}
