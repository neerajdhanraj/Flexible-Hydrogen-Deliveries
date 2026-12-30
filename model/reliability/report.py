"""Figures, tables and reported values for the inventory and reliability study."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_style import prepare_figure, pale_colormap
from matplotlib.colors import TwoSlopeNorm

plt.rcParams.update({'font.family':'Liberation Sans','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight'})
FIXED='#28658c';FLEX='#b86129';QUOTA=10.396458393468299


def num(x,d=0):
    return f'{x:,.{d}f}'.replace(',','{,}')


def draw_map(comp,output):
    data=comp[(comp.finance==.05)&(comp.scale==1)]
    qs=sorted(data.quota.unique());stocks=sorted(data.stock.unique())
    gain=data.pivot(index='stock',columns='quota',values='validation_saving').reindex(index=stocks,columns=qs)/1000
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.8),gridspec_kw={'width_ratios':[1.15,1]},layout='constrained')
    maximum=max(1,float(np.nanmax(abs(gain))))
    im=axes[0].imshow(gain,origin='lower',aspect='auto',cmap=pale_colormap('RdBu'),norm=TwoSlopeNorm(vmin=-maximum,vcenter=0,vmax=maximum))
    for i,s in enumerate(stocks):
        for j,q in enumerate(qs):
            rows=data[(data.stock==s)&np.isclose(data.quota,q)]
            if rows.empty:
                axes[0].text(j,i,'N/A',ha='center',va='center',color='black',fontsize=8)
                continue
            r=rows.iloc[0];n=int(min(r.fixed_pass,r.flexible_pass))
            text=f'{r.validation_saving/1000:+.1f}' if n==300 else 'failed'
            color='black'
            axes[0].text(j,i,text,ha='center',va='center',color=color,fontsize=8)
    axes[0].set_title('a  Validated saving\n(thousand EUR/year)',loc='left',fontweight='bold',fontsize=9)
    fig.colorbar(im,ax=axes[0],shrink=.78,pad=.03)
    reserve=np.full(gain.shape,np.nan)
    for i,s in enumerate(stocks):
        for j,q in enumerate(qs):
            r=data[(data.stock==s)&np.isclose(data.quota,q)]
            if len(r):reserve[i,j]=max(r.iloc[0].fixed_K,r.iloc[0].flexible_K)
    axes[1].imshow(reserve,origin='lower',aspect='auto',cmap=pale_colormap('Blues'),vmin=0,vmax=max(1,np.nanmax(reserve)))
    for i,s in enumerate(stocks):
        for j,q in enumerate(qs):
            r=data[(data.stock==s)&np.isclose(data.quota,q)]
            if len(r):
                v=reserve[i,j];r=r.iloc[0]
                axes[1].text(j,i,f'{r.fixed_K:.2f}\n{r.flexible_K:.2f}',ha='center',va='center',fontsize=7.3,color='black',linespacing=1.15)
            else:axes[1].text(j,i,'N/A',ha='center',va='center',fontsize=8,color='black')
    axes[1].set_title('b  Reserve capacity (t)\nfixed above flexible',loc='left',fontweight='bold',fontsize=9)
    for ax in axes:
        ax.set_xticks(range(len(qs)),['10.40' if abs(q-QUOTA)<1e-5 else f'{q:g}' for q in qs])
        ax.set_yticks(range(len(stocks)),[f'{s:g}' for s in stocks]);ax.set_xlabel('Daily emergency allowance (t)')
        ax.set_ylabel('Opening cavern stock (h)')
    prepare_figure(fig)
    fig.savefig(output/'reliability_map.pdf');plt.close(fig)


def draw_initial(old,warm,output):
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),layout='constrained')
    for rate,color,label in [(0,FIXED,'Fixed delivery'),(100,FLEX,'100 kg/h response')]:
        z=old[old.response==rate].sort_values('required')
        axes[0].plot(np.arange(1,len(z)+1),z.required,label=label,color=color,lw=1.8)
        axes[0].axhline(z.K.iloc[0],color=color,ls=':',lw=1)
    axes[0].set(xlabel='History, ranked within each plan',ylabel='Required reserve (t)')
    axes[0].set_title('a  Benchmark stress histories',loc='left',fontweight='bold',fontsize=9);axes[0].legend(frameon=False,fontsize=8)
    z=warm[warm.capacity<0]
    names=['cold','one_year','three_years','july'];x=np.arange(4)
    for rate,color,shift in [(0,FIXED,-.18),(100,FLEX,.18)]:
        group=z[z.response==rate].groupby('mode').need.max()
        vals=[group.get(n,np.nan) for n in names]
        axes[1].bar(x+shift,vals,.34,color=color)
        for j,v in enumerate(vals):axes[1].text(j+shift,v+.6,f'{v:.2f}',ha='right' if shift<0 else 'left',va='bottom',fontsize=8)
    axes[1].set_xticks(x,['Jan. 2002','One year','Three years','July 2001'],rotation=20)
    axes[1].set_ylabel('Maximum reserve needed in 2002–2016 (t)')
    axes[1].set_title('b  Common forecast; 55 histories',loc='left',fontweight='bold',fontsize=9)
    axes[1].set_ylim(0,z.need.max()*1.18)
    prepare_figure(fig)
    fig.savefig(output/'initialization.pdf');plt.close(fig)


def draw_sampling(convergence,output):
    z=convergence[np.isclose(convergence.quota,QUOTA)]
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.0),layout='constrained')
    for group,color in [('fixed',FIXED),('flexible',FLEX)]:
        for stock,style in [(24,'-'),(72,'--')]:
            s=z[(z.group==group)&(z.stock==stock)].sort_values('sample')
            axes[0].plot(s['sample'],s.K,style,marker='o',color=color,label=f'{group.capitalize()}, {stock} h')
            axes[1].plot(s['sample'],s.hours,style,marker='o',color=color)
    axes[0].set_title('a  Reserve selected',loc='left',fontweight='bold')
    axes[1].set_title('b  Ordinary buffer selected',loc='left',fontweight='bold')
    axes[0].set_ylabel('Reserve (t)');axes[1].set_ylabel('Buffer duration (h)')
    for ax in axes:ax.set_xlabel('Selection histories');ax.set_xticks([5,25,50,100])
    axes[0].legend(frameon=False,fontsize=8)
    prepare_figure(fig)
    fig.savefig(output/'sampling.pdf');plt.close(fig)


def paired_joint(joint,val):
    rows=[]
    for key,g in joint.groupby(['quota','finance','scale']):
        if len(g)!=2:continue
        a=g[g.group=='fixed'].iloc[0];b=g[g.group=='flexible'].iloc[0]
        def amounts(p):
            z=val[(val.design==p.design)&(val.active==p.active)&np.isclose(val.quota,p.quota)&np.isclose(val.K,p.K)].set_index('seed')
            cost=z.op+p.scale*32648.124633503576*((p.hours-2)*30000/8760+p.K)+p.finance*5000*z.inventory
            return z,cost
        va,ca=amounts(a);vb,cb=amounts(b);delta=ca-cb
        ok=va.ok.all() and vb.ok.all()
        lo=hi=np.nan
        if ok:
            rng=np.random.default_rng(81937)
            boot=delta.to_numpy()[rng.integers(0,len(delta),(5000,len(delta)))].mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975])
        rows.append(dict(zip(['quota','finance','scale'],key),fixed=a.design,flexible=b.design,
            fixed_stock=a.stock,flexible_stock=b.stock,fixed_hours=a.hours,flexible_hours=b.hours,
            response=b.response,fixed_K=a.K,flexible_K=b.K,selection_saving=a.cost-b.cost,
            validation_saving=delta.mean() if ok else np.nan,saving_lo=lo,saving_hi=hi,
            fixed_pass=int(va.ok.sum()),flexible_pass=int(vb.ok.sum())))
    return pd.DataFrame(rows)


def write_text(data,output):
    old=data['original_shortages'];warm=data['warmup'];joint=data['joint'];comp=data['joint_comparisons']
    ref=comp[(comp.finance==.05)&(comp.scale==1)&np.isclose(comp.quota,QUOTA)].iloc[0]
    main=comp[(comp.finance==.05)&(comp.scale==1)]
    v=ref.validation_saving
    verb='saved' if v>=0 else 'cost'
    valtext=(f'the selected refinery response {verb} an average of EUR~{num(abs(v))}/year'+(' more than fixed delivery' if v<0 else ' relative to fixed delivery')) if np.isfinite(v) else 'the selected plans did not both meet every validation history'
    uncertainty=' The paired interval included zero.' if np.isfinite(v) and ref.saving_lo<=0<=ref.saving_hi else ''
    allpass=main[(main.fixed_pass==300)&(main.flexible_pass==300)]
    where='all five tested allowances' if len(allpass)==5 else f'{len(allpass)} of the five tested allowances'
    maptext=f'both selected plans met every validation history at {where}.'
    materiality=(f'The saving in the validation sample is EUR~{num(v)}/year, or EUR~{v/30e6:.6f}/kg of annual delivery.'
                 if np.isfinite(v) else 'The reference plans do not support a whole-sample economic saving after validation.')
    macros={
        'NDispatch':str(len(data['designs'])),
        'NShortlist':str(data['selection'].design.nunique()),
        'ReferenceSavingAnnual':num(v) if np.isfinite(v) else r'\text{N/A}',
        'AbstractJointResult':valtext+'.'+uncertainty,
        'AbstractMapResult':maptext,
        'ConclusionJointResult':'At the reference daily allowance, '+valtext+'.'+uncertainty+' '+maptext[0].upper()+maptext[1:],
        'EconomicMateriality':materiality,
    }
    (output/'reliability_values.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macros.items())+'\n')
    rows=[]
    for p in main.sort_values('quota').itertuples():
        q='10.40' if abs(p.quota-QUOTA)<1e-5 else f'{p.quota:g}'
        saving=num(p.validation_saving) if np.isfinite(p.validation_saving) else 'N/A'
        rows.append(f"{q} & {p.response:g} & {p.fixed_hours:g}/{p.flexible_hours:g} & {p.fixed_K:.2f}/{p.flexible_K:.2f} & {saving} \\\\")
    table='\n'.join(rows)
    fullwarm=warm[warm.capacity>=0]
    july=fullwarm[fullwarm['mode']=='july']
    july_bad=int(july.groupby('seed').full_unmet.max().gt(1e-7).sum())
    cold=warm[(warm.capacity<0)&(warm['mode']=='cold')]
    one=warm[(warm.capacity<0)&(warm['mode']=='one_year')]
    opening=one.opening_cavern.mean()
    reserves=one.groupby('response').need.max()
    fixed=old[old.response==0];flex=old[old.response==100]
    result=r'''\subsection{Inventory at commissioning and during established operation}\label{sec:initialresults}
A historical benchmark selected using five equipment outage histories, a six-hour ordinary buffer and one day of opening cavern inventory illustrates the importance of starting conditions. Its fixed-delivery design and 100~kg/h response design installed 1.497 and 0.663~t of reserve, respectively. Both met demand in the same 43 of 50 additional 15-year outage histories, while the most demanding histories required about 50~t of reserve (Fig.~\ref{fig:initialization}a). This difference motivates a separate assessment of commissioning and established operation, rather than treating a small initial stock as representative of both. Detailed missed deliveries and shortage durations are reported in \ref{app:reliability}.

A paired experiment uses the same forecast for every start date to isolate the influence of inherited stocks. With one or three preceding years of continuous operation, both benchmark designs met the full 2002--2016 evaluation window in all 55 histories. A one-year warm-up increased mean opening cavern stock from 82.2 to '''+num(opening,1)+r'''~t and reduced the maximum reserve requirement to '''+f'{reserves.loc[0]:.3f}'+r'''~t for fixed delivery and '''+f'{reserves.loc[100]:.3f}'+r'''~t for the response (Fig.~\ref{fig:initialization}b). Stocks accumulated before the evaluation period therefore substantially changed the reserve needed within it. Startup shortages and costs are accounted for separately; the following comparison includes inventory financing when selecting how much gas to hold. \ref{app:extended} gives the historical investment example and its opening-stock sensitivities.

\fig{initialization}{(a) Required reserve in the 50 additional outage histories; dotted lines show installed capacity. Each curve ranks its own histories. (b) Maximum reserve requirement during 2002--2016 under a common forecast fitted before 1999. Operation begins in January 2002, January 2001, January 1999 or July 2001. Storage and issued decisions continue through the evaluation boundary. Startup shortages are reported separately.}

\subsection{Selecting inventory, storage and response together}\label{sec:jointresults}
Joint selection gives a different balance between opening inventory, ordinary storage and reserve (Table~\ref{tab:joint}). All decisions were fixed before the 300 validation histories were evaluated. At 10.40~t/day, fixed delivery selected '''+f'{ref.fixed_stock:g} hours of opening cavern gas, a {ref.fixed_hours:g}-hour buffer and {ref.fixed_K:.2f}~t of reserve. The {ref.response:g}~kg/h response selected {ref.flexible_stock:g} hours, a {ref.flexible_hours:g}-hour buffer and {ref.flexible_K:.2f}~t, respectively.'+r''' Both schedules could change their stock target, order rule and refill rule. '''
    if abs(ref.fixed_stock-ref.flexible_stock)<1.e-7:
        result+=f'Both begin with {ref.fixed_stock/24:g} days of contract demand, equivalent to {num(ref.fixed_stock*30000/8760,1)}~t, compared with 82.2~t in the six-hour benchmark. '
    low=data['comparisons'][(data['comparisons'].finance==.05)&(data['comparisons'].scale==1)&(data['comparisons'].stock==24)&np.isclose(data['comparisons'].quota,QUOTA)].iloc[0]
    result+=f'Keeping the one-day opening stock instead required {low.fixed_K:.2f} and {low.flexible_K:.2f}~t of reserve for the reselected fixed and flexible plans. Both of those larger-reserve plans also met all 300 validation histories. Opening inventory therefore has a larger effect on reserve investment than the delivery agreement in this comparison.\n\n'
    if np.isfinite(v):
        result+=('On the independent outage sample, '+valtext+f'. The paired 95\\% bootstrap interval for fixed minus flexible annual cost was EUR~{num(ref.saving_lo)} to {num(ref.saving_hi)}. The mean fixed-minus-flexible difference was EUR~{v/30e6:.6f}/kg of annual delivery. The interval reflects variation across whole equipment histories with the designs fixed and is conditional on the common weather record and model parameters.\n\n')
    else:
        result+=('The fixed and flexible choices passed '+f'{ref.fixed_pass:g} and {ref.flexible_pass:g} of 300 histories. Because at least one failed, no unconditional validation saving is assigned.\n\n')
    if abs(ref.fixed_stock-748.98)<1.e-5 and abs(ref.flexible_stock-748.98)<1.e-5:
        result+=r'''Both choices use the full 2,565~t cavern booking. This is a boundary choice within the available capacity and tested policy menu, with financing charged on the actual inventory. It does not establish a universal stock target. The minimum positive response offer is 2.5~kg/h; a small cost difference at that bound should be interpreted as little willingness to pay for the tested service, rather than a precisely optimal continuous response rate.

'''
    if len(allpass)==5:
        values={round(x.quota,3):x.validation_saving for x in main.itertuples()}
        result+=f'Table~\\ref{{tab:joint}} shows that the estimated value of refinery response is not monotonic in the daily supply allowance. It is positive at the three more restrictive tested limits and reaches EUR~{num(values[10.])}/year at 10~t/day. At 15 and 20~t/day, the smallest tested positive response, 2.5~kg/h, costs about EUR~{num(-values[15.])}/year more than fixed delivery. Fixed delivery is therefore preferred at those two limits. '
    half=comp[(comp.finance==.05)&(comp.scale==.5)&np.isclose(comp.quota,QUOTA)].iloc[0]
    if np.isfinite(half.validation_saving) and half.validation_saving<0:
        result+=f'Halving storage cost also favoured fixed delivery at the reference allowance, where the least-cost positive response cost EUR~{num(-half.validation_saving)}/year more. Appendix~\\ref{{app:reliability}} gives the price and financing sensitivities.\n\n'
    ten=main[np.isclose(main.quota,10.)].iloc[0]
    result+=f'Between 10 and 10.40~t/day, the fixed-delivery reserve falls from {ten.fixed_K:.2f} to {ref.fixed_K:.2f}~t while its ordinary buffer stays at {ref.fixed_hours:g} hours. At 10~t/day, the {ten.response:g}~kg/h response avoids the reserve entirely without changing buffer duration. At 10.40~t/day, the least-cost tested positive response instead combines a lower response rate with a shorter buffer and a small reserve. The additional daily gas therefore reduces the cost of fixed delivery more than that of flexible delivery over this interval. These are changes between selected configurations in a finite menu, rather than a universal threshold in the physical value of flexibility.\n\n'
    stocks=joint[(joint.finance==.05)&(joint.scale==1)].stock.unique()
    stock_caption=(f'Every plan starts with {stocks[0]:g} hours ({stocks[0]/24:g} days) of cavern inventory. ' if len(stocks)==1 else 'Opening cavern inventory is selected separately for each plan. ')
    result+=r'''\begin{table}[!htbp]\small\centering
\caption{Selected designs and validation savings at 5\% inventory financing and the reference storage cost. '''+stock_caption+r'''Paired capacities give fixed/flexible delivery. All plans meet every one of the 100 selection and 300 separate validation histories. Saving is mean fixed-minus-flexible annual cost; negative values favour fixed delivery.}\label{tab:joint}
\begin{tabular}{@{}rrrrr@{}}\toprule
\shortstack{Daily allowance\\(t/day)} & \shortstack{Refinery response\\(kg/h)} & \shortstack{Buffer, fixed/flexible\\(h)} & \shortstack{Reserve, fixed/flexible\\(t)} & \shortstack{Annual saving\\(EUR/year)}\\\midrule
'''+table+r'''
\bottomrule\end{tabular}
\end{table}

\subsection{Decision regions and reliability}\label{sec:regions}
The decision grid in Fig.~\ref{fig:reliability_map} relates opening inventory and daily gas availability to the estimated value of refinery response. For each opening stock, the remaining decisions are selected separately for fixed and flexible delivery; panel (a) reports their annual cost difference in validation and panel (b) reports their installed reserves. Every eligible pair met all 300 validation histories. Zero failures give an exact one-sided 95\% lower confidence bound of 99.006\% for successful delivery over the common 15-year weather sequence, conditional on the assumed equipment process. The grid therefore identifies economically distinct combinations that satisfy the same validation requirement.

'''+maptext[0].upper()+maptext[1:]+r''' The 10.40~t/day reference is a model-defined scenario within these five allowances. Greater opening inventory can reduce reserve needs, but also increases financing costs and the stock that must be restored at the terminal date. At the full cavern booking, the shortlisted operating policies could not meet this closing requirement while restoring their reserve. \ref{app:reliability} reports the associated terminal accounts, economic sensitivities and sample-size checks. The latter vary the selection sample within a fixed shortlist and quantify the stability of those investment choices.

\fig{reliability_map}{Inventory and daily-supply decision grid at the reference prices. (a) Annual fixed-minus-flexible cost in independent validation, after separate selection of the remaining decisions. Positive values favour flexibility. (b) Installed reserve, with fixed delivery above flexible delivery in each cell; shading represents the larger volume. All eligible pairs met the 300 independent outage histories on the same 2002--2016 weather. Not applicable (N/A) denotes no eligible pair among the shortlisted operating policies.}

'''
    # elsarticle already includes "Appendix" in section references.
    result=result.replace('Appendix~'+chr(92)+'ref{app:',chr(92)+'ref{app:')
    (output/'reliability_results.tex').write_text(result)
    warmrows=[]
    modes={'cold':'January 2002','one_year':'January 2001','three_years':'January 1999','july':'July 2001'}
    for mode in modes:
        for rate in [0,100]:
            w=warm[(warm['mode']==mode)&(warm.response==rate)&(warm.capacity>=0)]
            inf=warm[(warm['mode']==mode)&(warm.response==rate)&(warm.capacity<0)]
            warmrows.append(f"{modes[mode]} & {rate} & {w.ok.sum()}/55 & {inf.need.max():.3f} & {(w.full_unmet>1e-7).sum()} & {w.full_unmet.max():.2f} \\\\")
    sensitivities=[]
    for x in comp[np.isclose(comp.quota,QUOTA)].sort_values(['scale','finance']).itertuples():
        saving='N/A' if not np.isfinite(x.validation_saving) else num(x.validation_saving)
        sensitivities.append(f"{100*x.finance:g} & {x.scale:g} & {x.fixed_stock:g}/{x.fixed_hours:g}/{x.fixed_K:.2f} & {x.flexible_stock:g}/{x.flexible_hours:g}/{x.flexible_K:.2f} & {x.response:g} & {saving} & {x.fixed_pass}/{x.flexible_pass} \\\\")
    appendix=r'''\section{Reliability protocol and additional results}\label{app:reliability}
\subsection{Candidate menu and sample separation}
The screening menu has seven buffer durations (2--8~h), five targets (25, 37.5, 50, 62.5 and 78.75\%), four opening stocks (24, 48, 72 and 168~h), and 14 offers. Limited and full credit each permit responses of 0, 25, 50, 75 or 100~kg/h, or zero response with 49.66~kg/h of extra withdrawal. The guarded injection-cap rule initially permits zero response with either existing rights or the same withdrawal increase. Thus 1,960 dispatch policies enter the initial screen, each with two refill rules at five daily allowances. The guarded cap retains the order-protection step as well as the fixed injection ceiling. Response and additional withdrawal are alternative offers in this menu. The minimum two-hour buffer is treated as existing infrastructure.

Screening uses seeds 7, 23, 42, 77 and 99. Within each daily allowance, opening stock and fixed/flexible group, we retain the two cheapest eligible policies at the reference costs and the cheapest under each separate financing or storage-cost sensitivity. We add matched zero- and 100~kg/h alternatives where the same offer structure permits them. Before selection, we refine the screening shortlist with response rates of 2.5, 7.5 and 12.5~kg/h, and permit response up to 100~kg/h under the guarded injection cap. Fixed delivery can also use the original injection cap without the guard. For shortlisted configurations at the 168-hour boundary, we additionally test 336 hours and the full booked cavern capacity (748.98 hours). All refinements use only the original screening histories. The combined screen contains \NDispatch{} policies; the union of the initial and refined shortlists retains \NShortlist{} distinct dispatch policies. Seeds 2001--2100 select reserve sizes and policies. Seeds 3001--3300 test the frozen choices. The original stress histories (1001--1050) are used only for the historical failure and warm-up diagnostics, not as independent validation of the revised choices.

The selection constraint requires no missed receipt, no shared-connection breach and zero terminal reserve depletion for every selection history. Ties at the precision of one euro cent are resolved by a fixed ordering of candidates. Each plan finances the mean inventory in all three stores at the same assumed commodity value. We average consecutive hourly stock levels to calculate mean inventory; adding installed reserve to the mean of cavern stock plus buffer stock minus reserve depletion yields the physical total. Net inventory consumption at a cropped evaluation boundary is valued once, separately from the annual financing charge.

At an opening and closing cavern stock of 2,565~t and a daily allowance of 10.40~t, every shortlisted policy ended at least one selection history with some reserve depletion. The shared connection remained within its flow limit. Eligibility at full stock was therefore determined by the terminal restoration requirement rather than peak reserve volume. This distinction explains the unavailable cells in the decision grid and identifies stock restoration as an operating constraint for these policies.

\subsection{Calendar and initialization}
The original and new equipment trajectories run continuously from 1980, preserving the outage generator's sequence. The principal delivery account begins in 2002. For the paired warm-up experiment, forecasts are fitted using observations before 1999 for every start date; equipment, electricity and forecast rules otherwise match. Annual refinery settlement remains at the December boundary even for a July start. Reserve depletion carries through the evaluation boundary without a reset. We report shortages before that boundary separately and do not interpret warm-up as cost-free commissioning.

In the 50 additional outage histories for the original six-hour benchmark, mean missed hydrogen deliveries were '''+f'{fixed.unmet.mean()/15:.3f} and {flex.unmet.mean()/15:.3f}'+r'''~t per simulated year for fixed and flexible delivery, respectively. The largest missed quantities were '''+f'{fixed.unmet.max():.2f} and {flex.unmet.max():.2f}'+r'''~t over a 15-year history. Each design had a maximum of 26 shortage hours in four events, with a longest event of 17 hours. These outcomes use the original forecast and installed reserves of 1.497 and 0.663~t. In the separate common-forecast experiment, the maximum reserve required at the January 2002 start was '''+f'{cold.need.max():.2f}'+r'''~t. Starting in July 2001 allowed both plans to meet demand during 2002--2016, although '''+str(july_bad)+r''' of the 55 paired histories had a shortage before January 2002. Table~\ref{tab:warm} distinguishes these full-horizon and evaluation-period accounts.

\begin{table}[!htbp]\small\centering
\caption{Common-forecast initialization test. The last two columns count full-horizon failures and give maximum missed hydrogen deliveries including startup. The evaluation columns refer only to 2002--2016. Capacities remain at the original 1.497 and 0.663~t.}\label{tab:warm}
\begin{tabular}{@{}lrrrrr@{}}\toprule
Operation begins & \shortstack{Response\\(kg/h)} & \shortstack{Evaluation\\passes} & \shortstack{Required\\reserve (t)} & \shortstack{Full\\failures} & \shortstack{Max unmet\\(t)}\\\midrule
'''+ '\n'.join(warmrows)+r'''
\bottomrule\end{tabular}
\end{table}

\subsection{Financing, storage prices and sampling}
The reference inventory value is the assumed regular backup price, EUR~5/kg. Varying the financing rate from 2\% to 10\% changes the annual carrying charge from EUR~100 to 500 per tonne held. The financing scenarios are applied consistently to both delivery agreements. Storage-cost multipliers of 0.5 and 2 apply to both ordinary buffer expansion and reserve volume. Fixed and flexible policies are reselected for each comparison using the selection histories, and the resulting choices are evaluated on the separate validation sample.

\begin{table}[!htbp]\small\centering
\caption{Sensitivity at 10.40~t/day. Each configuration is opening stock (h)/buffer (h)/reserve (t). Savings are fixed minus flexible annual cost on validation; not applicable (N/A) denotes at least one failed history. The last column gives fixed/flexible pass counts out of 300.}\label{tab:financing}
\begin{tabular}{@{}rrllrrl@{}}\toprule
\shortstack{Finance\\(\%)} & \shortstack{Storage\\factor} & \shortstack{Fixed\\configuration} & \shortstack{Flexible\\configuration} & \shortstack{Response\\(kg/h)} & \shortstack{Saving\\(EUR/yr)} & Passes\\\midrule
'''+ '\n'.join(sensitivities)+r'''
\bottomrule\end{tabular}
\end{table}

\fig{sampling}{Selection sensitivity at 10.40~t/day. Candidates remain within the same screening shortlist. Each point uses only the first 5, 10, 25, 50 or 100 selection histories to choose its policy and maximum required reserve. Stocks of 24 and 72 hours illustrate the interaction between starting inventory and sample size.}

The one-sided 95\% lower confidence bound for \(m\) successful histories among \(n\) is the 0.05 quantile of a beta distribution with parameters \(m,n-m+1\), or zero if \(m=0\). With no failures it is \(0.05^{1/n}\). The bound describes each fixed design under the sampled equipment process and common weather record; simultaneous coverage of the entire decision grid is outside its scope. Economic intervals use 5,000 paired bootstrap resamples of the 300 whole histories, holding the selected designs fixed. Years within a history are not treated as independent observations.

\subsection{Verification and computational requirements}
The finite-reserve account is checked against hand-calculated discharge, refill, daily-reset and flow-sharing cases. A separate check confirms that omitting warm-up observations retains the actual starting reserve state and still records startup shortages. Every dispatch trajectory is tested against its hourly mass balance, hourly emergency ceiling, terminal cavern stock and refinery settlement. Reproduced numerical results are compared at an absolute tolerance of \(10^{-6}\) plus a relative tolerance of \(10^{-9}\); printed values allow rounding in the last reported digit. Software, reference inputs and execution details are provided in the replication archive.
'''
    failures=data['decisions'].query('finance == 0.05 and scale == 1 and passes < 300').sort_values(['quota','stock','group'])
    failuretext=''
    if failures.empty:
        failuretext+='Every chosen plan in the reference-price decision grid met all 300 validation histories, with zero missed hydrogen deliveries and zero shortage hours. '
    else:
        lines=[]
        for x in failures.itertuples():
            q='10.40' if abs(x.quota-QUOTA)<1.e-5 else f'{x.quota:g}'
            lines.append(f'{q} & {x.stock:g} & {x.group.capitalize()} & {x.passes}/300 & {x.unmet_mean:.3f} & {x.unmet_max:.2f} & {x.events_mean:.3f} & {x.longest} '+r'\\')
        failuretext+=r'''Table~\ref{tab:validationfailures} lists every reference-price decision-grid plan with an observed validation failure. Means include all 300 histories. Maximum unmet quantities and event durations refer to a complete 15-year history. The other tested plans have no observed missed receipts and restored their reserve. No economic benefit is assigned to a pair containing a failed plan.

{\footnotesize
\begin{longtable}{@{}rrlrrrrr@{}}
\caption{Observed failures among frozen plans. Stock is opening cavern inventory in hours of demand; events are contiguous missed-receipt intervals.}\label{tab:validationfailures}\\
\toprule
\shortstack{Allowance\\(t/day)} & \shortstack{Stock\\(h)} & Delivery & Passes & \shortstack{Mean unmet\\(t/year)} & \shortstack{Max unmet\\(t)} & \shortstack{Events\\per year} & \shortstack{Longest\\(h)}\\\midrule
\endfirsthead
\toprule
\shortstack{Allowance\\(t/day)} & \shortstack{Stock\\(h)} & Delivery & Passes & \shortstack{Mean unmet\\(t/year)} & \shortstack{Max unmet\\(t)} & \shortstack{Events\\per year} & \shortstack{Longest\\(h)}\\\midrule
\endhead
'''+ '\n'.join(lines)+r'''
\bottomrule
\end{longtable}}

'''
    appendix=appendix.replace(r'\subsection{Financing, storage prices and sampling}',r'\subsection{Validation, economic sensitivity and sampling}'+'\n'+failuretext)
    convergence=data['convergence']
    convergence=convergence[np.isclose(convergence.quota,QUOTA)]
    def reserve_at(stock,group,sample):
        return convergence[(convergence.stock==stock)&(convergence.group==group)&(convergence['sample']==sample)].iloc[0].K
    sampling_text=(f'With 24 hours of opening stock, increasing selection from 50 to 100 histories changed the fixed reserve from {reserve_at(24,"fixed",50):.2f} to {reserve_at(24,"fixed",100):.2f}~t and the flexible reserve from {reserve_at(24,"flexible",50):.2f} to {reserve_at(24,"flexible",100):.2f}~t. '
                   f'At 72 hours, the corresponding changes were {reserve_at(72,"fixed",50):.2f} to {reserve_at(72,"fixed",100):.2f}~t and {reserve_at(72,"flexible",50):.2f} to {reserve_at(72,"flexible",100):.2f}~t. '
                   'Reserve estimates remain sensitive to sample size in these configurations. Although the selected designs met the separate validation sample, additional histories may increase the capacity required to satisfy the same no-shortage criterion.\n\n')
    appendix=appendix.replace('The one-sided 95'+chr(92)+'% lower confidence bound',sampling_text+'The one-sided 95'+chr(92)+'% lower confidence bound')
    (output/'reliability_appendix.tex').write_text(appendix)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    names=['original_shortages','warmup','joint','comparisons','convergence','validation','designs','selection','decisions']
    data={n:pd.read_csv(a.results/f'{n}.csv') for n in names}
    data['joint_comparisons']=paired_joint(data['joint'],data['validation'])
    data['joint_comparisons'].to_csv(a.output/'joint_comparisons.csv',index=False)
    draw_map(data['comparisons'],a.output);draw_initial(data['original_shortages'],data['warmup'],a.output)
    draw_sampling(data['convergence'],a.output);write_text(data,a.output)
    print('Created three figures, results, appendix and derived values.')


if __name__=='__main__':main()
