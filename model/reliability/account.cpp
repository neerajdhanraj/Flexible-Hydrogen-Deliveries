// Daily gas settlement with finite reserve and explicit missed deliveries.
// Existing orders and refinery commands remain binding. All masses are tonnes.
#include <algorithm>
#include <cmath>
using std::max;
using std::min;
extern "C" int account(int n, const double *base, double quota, int active,
                       double capacity, double initial, int begin, double *out,
                       double *trace) {
    double debt=0., allowance=quota, booked=0., buffer=0., cavern=initial;
    double required=0., port=0., initial_total=0.;
    int duration=0;
    const bool finite=capacity >= 0.;
    const double K=finite ? capacity : 1.e100;
    for (int i=0;i<n;i++) {
        const double *p=base+12*i;
        if (i%24==0) allowance=quota;
        const double before=cavern+buffer-debt;
        if (i==begin) {initial_total=before;out[0]=debt;out[17]=debt;out[18]=cavern;}
        const double db=p[2]-buffer, e=p[8], sale=p[4];
        // Order for the next hour uses only the state and order known now.
        const double next=(!active || i==n-1) ? 0. : min(max(0.,debt-booked),max(0.,1.-p[9]));
        const double need=max(0.,e-booked), net_sale=sale+max(0.,booked-e);
        const double bought=min(allowance,need), request=need-bought;
        const double ch=db>=-1.e-10 ? max(0.,5.6-db) : 0.;
        const double dis=db<=1.e-10 ? max(0.,5.6+db) : 0.;
        const double fill=min(debt,min(ch,net_sale));
        const double draw=finite ? min(request,min(max(0.,K-debt),dis)) : request;
        const double unmet=request-draw;
        const double exports=net_sale-fill;
        if (p[3]+booked>1.+1.e-7 || bought>5.25+1.e-7 || draw*fill>1.e-7) return 1;
        if (std::abs(booked+bought+draw+unmet-exports-fill-e+sale)>1.e-7) return 2;
        // Shortage is an unserved receipt, separate from contractual deferral.
        // Larger deficits would require changing the binding base schedule.
        if (unmet>30000./8760.-p[1]+1.e-7) return 3;
        debt+=draw-fill; allowance-=bought;
        out[16]+=unmet;
        out[19]+=(unmet>1.e-7);
        cavern+=p[0]; buffer=p[2];
        required=max(required,debt);port=max(port,max(0.,request-dis));
        if (finite && (debt< -1.e-7 || debt>K+1.e-7)) return 4;
        if (i>=begin) {
            out[0]=max(out[0],debt); // reserve requirement, or used finite reserve
            out[1]=max(out[1],max(0.,request-dis));
            out[2]+=draw;out[3]+=fill;out[4]+=unmet;
            if (unmet>1.e-7) {out[5]++; if (!duration) out[6]++;duration++;}
            else duration=0;
            out[7]=max(out[7],double(duration));out[8]=max(out[8],unmet);
            // Difference from original emergency and surplus accounting.
            out[9]+=5000.*booked+15000.*(bought-e)-1000.*(exports-sale);
            out[10]+=.5*(before+cavern+buffer-debt);
            out[11]=debt;out[12]=initial_total;out[13]=cavern+buffer-debt;
            out[14]=required;out[15]=port;
            if (trace) {
                double *t=trace+8*(i-begin);
                t[0]=draw;t[1]=fill;t[2]=unmet;t[3]=debt;t[4]=bought;
                t[5]=cavern;t[6]=buffer;t[7]=exports;
            }
        }
        booked=next;
    }
    return 0;
}
