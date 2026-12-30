// Reserve account for a binding UTC daily allowance. All masses in tonnes.
#include <algorithm>
#include <cmath>
using std::max;
using std::min;
extern "C" int settle(int n, const double *base, double V, int active, double *out) {
    double debt = 0., allowance = V, booked = 0., b0 = 0.;
    for (int i = 0; i < n; i++) {
        const double *p = base + 12 * i;
        const double db = p[2] - b0, q = p[3], e = p[8], sale = p[4];
        if (i % 24 == 0)
            allowance = V;
        // p[9] is the base order for the NEXT hour issued now. No current output here.
        const double next =
            (!active || i == n - 1) ? 0. : min(max(0., debt - booked), max(0., 1. - p[9]));
        const double need = max(0., e - booked), net_sale = sale + max(0., booked - e);
        const double bought = min(allowance, need), draw = need - bought;
        const double ch = (db >= -1.e-10) ? max(0., 5.6 - db) : 0.;
        const double dis = (db <= 1.e-10) ? max(0., 5.6 + db) : 0.;
        const double fill = min(debt, min(ch, net_sale));
        const double export_gas = net_sale - fill;
        const double gap = max(0., draw - dis);
        if (q + booked > 1. + 1.e-7 || bought > 5.25 + 1.e-7 || draw * fill > 1.e-7)
            return 1;
        if (std::abs(booked + bought + draw - export_gas - fill - e + sale) > 1.e-7)
            return 2;
        debt += draw - fill;
        allowance -= bought;
        double *r = out + (i / 8760) * 11;
        r[0] += booked;
        r[1] += bought;
        r[2] += export_gas;
        r[3] += draw;
        r[4] += fill;
        r[5] = max(r[5], debt);
        r[6] = max(r[6], gap);
        r[7] = debt;
        r[8] = max(r[8], V - allowance);
        r[9] = max(r[9], q + booked);
        r[10] = max(r[10], bought);
        booked = next;
        b0 = p[2];
    }
    return 0;
}
