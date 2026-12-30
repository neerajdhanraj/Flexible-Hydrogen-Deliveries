"""Inventory, reserve and delivery reliability on independent outage histories.

Run from any directory. Screening, selection and validation seeds are disjoint.
Intermediate production and forecasts are regenerated from distributed MW inputs.
"""
from pathlib import Path
import argparse
import ctypes as ct
import itertools
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent
sys.path.insert(0, str(MODEL / "better"))
import forecast as forecast

H = 30000 / 8760
UNIT = 33.33 * 9703 * (.05 / (1 - 1.05 ** -25) + .03)
QUOTAS = [5., 10., 10.396458393468299, 15., 20.]
SCREEN = [7, 23, 42, 77, 99]
SELECT = list(range(2001, 2101))
VALIDATE = list(range(3001, 3301))
STOCKS = [24, 48, 72, 168]
TOL = 1.e-7
AR = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")


def compile_models():
    subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC",
                    "-DSTART_INVENTORY", "-DRELIABILITY_STUDY",
                    str(MODEL / "secure/secure.cpp"), "-o", str(HERE / "controller.so")], check=True)
    subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC",
                    str(HERE / "account.cpp"), "-o", str(HERE / "account.so")], check=True)


def load_models():
    global controller, account
    controller = ct.CDLL(str(HERE / "controller.so")).dispatch_capped
    controller.argtypes = [ct.c_int, AR, AR, AR, AR, ct.c_void_p]
    controller.restype = ct.c_int
    account = ct.CDLL(str(HERE / "account.so")).account
    account.argtypes = [ct.c_int, AR, ct.c_double, ct.c_int, ct.c_double,
                       ct.c_double, ct.c_int, AR, ct.c_void_p]
    account.restype = ct.c_int


def design_id(d):
    return f"H{d['hours']:g}_t{d['target']:g}_{d['rule']}_S{d['response']:g}_X{d['withdrawal']:g}_I{d['stock']:g}"


def menu():
    offers = [(r, s, 0.) for r in ['limited', 'full'] for s in [0., 25., 50., 75., 100.]]
    offers += [(r, 0., 1000*(H-3.375)) for r in ['limited', 'full']]
    offers += [('cap', 0., x) for x in [0., 1000*(H-3.375)]]
    rows = []
    for hours, target, offer, stock in itertools.product(range(2, 9), [.25, .375, .5, .625, .7875], offers, STOCKS):
        rule, response, withdrawal = offer
        d = dict(hours=hours, target=target, rule=rule, response=response, withdrawal=withdrawal, stock=stock)
        d['design'] = design_id(d)
        rows.append(d)
    return rows


def refine_designs(designs, shortlist):
    """Check the opening-stock boundary and small response offers after screening."""
    known={d['design']:d.copy() for d in designs}
    additions={}
    for key in shortlist:
        d=known[key].copy()
        variants=[d]
        if d['withdrawal']==0:
            rates=[2.5,7.5,12.5]
            if d['rule']=='cap':rates += [25.,50.,75.,100.]
            for response in rates:
                variants.append(dict(d,response=response))
        if d['rule']=='cap':
            variants.append(dict(d,rule='capraw',response=0.))
        for v in variants:
            stocks=[v['stock']]+([336.,2565/H] if v['stock']==168 else [])
            for stock in stocks:
                r=dict(v,stock=stock);r['design']=design_id(r)
                if r['design'] not in known:additions[r['design']]=r
    return list(additions.values())


def prepare_forecast(output, warm=False):
    begin = (1999 if warm else 2002) - 1980
    path = output / ('forecast1999.npy' if warm else 'forecast2002.npy')
    if not path.exists():
        x = forecast.load('wind240_mw')[:37*8760]
        beg = begin * 8760
        np.save(path, forecast.analog(x, forecast.mixes(x[:beg]), beg, len(x)))
    return path


def init_worker(output, warm=False):
    global DEST, X, EST, BEGIN, DESIGNS
    DEST = Path(output)
    load_models()
    X = forecast.load('wind240_mw')[:37*8760]
    BEGIN = (1999 if warm else 2002) - 1980
    EST = np.load(DEST / ('forecast1999.npy' if warm else 'forecast2002.npy'), mmap_mode='r')
    DESIGNS = pd.read_csv(DEST / 'designs.csv').to_dict('records')


def production(seed):
    q, detail = forecast.run(X, seed=seed, details=True)
    pred = forecast.predict(EST, detail[:, :, 11], BEGIN*8760, len(X))
    return q, pred


def dispatch(q, pred, d, start=22*8760):
    offset = start % 8760
    pro = np.ascontiguousarray(q[start:])
    fc = np.ascontiguousarray(pred[start-BEGIN*8760:])
    assert fc.shape == (len(pro)+2, 5)
    par = np.array([H,15,d['withdrawal']/1000,d['hours'],.4,d['response']/1000,
                    .05,.075,.25,4,.5,500,2,d['target'],1,1,14,5.25,
                    float(d['rule']=='full'),d['stock'],offset,
                    5.25-H if d['rule'].startswith('cap') else -1.])
    if d['rule']=='capraw':par[17]=-1.
    out = np.zeros(((len(pro)+offset+8759)//8760,18))
    mat = np.empty((len(pro),12))
    rc = controller(len(pro),pro,fc,par,out,mat.ctypes.data)
    if rc: raise ArithmeticError(('dispatch',rc,d,start))
    assert np.isfinite(mat).all() and out[:,7].max()<=5.25+TOL
    assert abs(mat[:,0].sum())<1.e-6 and abs(mat[-1,2])<TOL
    # Sample every hour of the balance, without relying on annual cancellation.
    np.testing.assert_allclose(pro+mat[:,1]+mat[:,3]+mat[:,8]-mat[:,0]-H-mat[:,4],
                               np.diff(mat[:,2],prepend=0.),rtol=0,atol=TOL)
    return out,mat


def settle(out, mat, d, quota, active, capacity=-1., begin=0, trace=False):
    stats = np.zeros(20)
    detail = np.empty((len(mat)-begin,8)) if trace else None
    rc = account(len(mat),mat,quota,active,capacity,d['stock']*H,begin,stats,
                 detail.ctypes.data if trace else None)
    if rc: raise ArithmeticError(('account',rc,d,quota,active,capacity,begin))
    years=(len(mat)-begin)/8760
    assert abs(years-round(years))<TOL
    base = (out[-int(years):,:6] @ np.array([5000,15000,-1000,400,500,500])).sum()/years
    base += 100*d['response']+530.629*d['withdrawal']
    op = base+stats[9]/years+5000*(stats[12]-stats[13])/years
    result=dict(need=stats[0],port=stats[1],draw=stats[2]/years,fill=stats[3]/years,
                unmet=stats[4],short_hours=int(stats[5]),events=int(stats[6]),
                longest=int(stats[7]),peak_short=stats[8],op=op,
                inventory=stats[10]/(len(mat)-begin),terminal=stats[11],
                initial_total=stats[12],final_total=stats[13],
                full_need=stats[14],full_port=stats[15],full_unmet=stats[16],
                opening_debt=stats[17],opening_cavern=stats[18],full_short_hours=int(stats[19]))
    if capacity>=0:
        result['ok']=stats[4]<TOL and stats[11]<TOL
        result['inventory'] += capacity
    else:
        result['eligible']=stats[1]<TOL and stats[11]<TOL
    return result,detail


def cost(frame, finance=.05, scale=1.):
    return frame['op']+scale*UNIT*((frame['hours']-2)*H+frame['K'])+finance*5000*(frame['inventory']+frame['K'])


def ranked(frame, column='cost'):
    """Resolve cent-level annual-cost ties independently of CSV round trips."""
    return (frame.assign(_rank=frame[column].round(2))
            .sort_values(['_rank','design','active']).drop(columns='_rank'))


def screen_worker(task):
    stage,seed,ids=task
    path=DEST/'paths'/f'{stage}_{seed}.csv'
    previous=pd.read_csv(path) if path.exists() else pd.DataFrame()
    done=set(previous.design) if len(previous) else set()
    required={d['design'] for d in DESIGNS if ids is None or d['design'] in ids}
    if required <= done: return str(path)
    q,pred=production(seed)
    rows=[]
    for d in DESIGNS:
        if d['design'] not in required or d['design'] in done: continue
        out,mat=dispatch(q,pred,d)
        for quota,active in itertools.product(QUOTAS,[0,1]):
            r,_=settle(out,mat,d,quota,active)
            rows.append(dict(seed=seed,quota=quota,active=active,**d,**r))
    pd.concat([previous,pd.DataFrame(rows)],ignore_index=True).sort_values(
        ['design','quota','active']).to_csv(path,index=False)
    print(stage,seed,len(rows),flush=True)
    return str(path)


def aggregate(frame):
    keys=['quota','active','design','hours','target','rule','response','withdrawal','stock']
    z=frame.groupby(keys,as_index=False).agg(K=('need','max'),op=('op','mean'),
             inventory=('inventory','mean'),eligible=('eligible','all'),n=('seed','size'))
    z['group']=np.where(z.response>0,'flexible','fixed')
    z['cost']=cost(z)
    return z


def candidates(screen, designs):
    good=screen[screen.eligible].copy()
    ids=set()
    for finance,scale in [(.05,1),(.02,1),(.1,1),(.05,.5),(.05,2)]:
        good['score']=cost(good,finance,scale)
        take=ranked(good,'score').groupby(['quota','stock','group']).head(2 if (finance,scale)==(.05,1) else 1)
        ids.update(take.design)
    # Retain direct comparisons with and without response at identical settings.
    lookup={r['design']:r for r in designs}
    for key in list(ids):
        d=lookup[key].copy()
        for rate in [0.,100.]:
            if d['rule']=='capraw' or d['withdrawal']>0: continue
            d['response']=rate
            if design_id(d) in lookup:ids.add(design_id(d))
    return sorted(ids)


def select_plans(frame):
    z=aggregate(frame)
    good=z[z.eligible]
    selected=[]
    for finance,scale in [(.05,1),(.02,1),(.1,1),(.05,.5),(.05,2)]:
        g=good.copy();g['cost']=cost(g,finance,scale)
        a=ranked(g).groupby(['quota','stock','group']).head(1).copy()
        a['finance']=finance;a['scale']=scale
        selected.append(a)
    return z,pd.concat(selected,ignore_index=True)


def validate_worker(seed):
    path=DEST/'paths'/f'validation_{seed}.csv'
    plans=pd.read_csv(DEST/'selected.csv')
    plans=plans[['quota','active','design','hours','target','rule','response','withdrawal','stock','K']].drop_duplicates()
    previous=pd.read_csv(path) if path.exists() else pd.DataFrame()
    done=set(evaluation_keys(previous)) if len(previous) else set()
    plans=plans[[k not in done for k in evaluation_keys(plans)]]
    if plans.empty:return str(path)
    q,pred=production(seed)
    rows=[]
    for design,group in plans.groupby('design',sort=False):
        d=group.iloc[0].to_dict();out,mat=dispatch(q,pred,d)
        for a in group.itertuples():
            r,_=settle(out,mat,d,a.quota,int(a.active),a.K)
            need,_=settle(out,mat,d,a.quota,int(a.active))
            rows.append(dict(seed=seed,quota=a.quota,active=a.active,design=design,K=a.K,
                             required=need['need'],**r))
    pd.concat([previous,pd.DataFrame(rows)],ignore_index=True).to_csv(path,index=False)
    print('validation',seed,len(rows),flush=True)
    return str(path)


def evaluation_keys(frame):
    return list(zip(frame.quota.round(10),frame.active,frame.design,frame.K.round(10)))


def warm_worker(seed):
    path=DEST/'paths'/f'warm_{seed}.csv'
    if path.exists(): return str(path)
    q,pred=production(seed);rows=[]
    modes={'cold':22*8760,'one_year':21*8760,'three_years':19*8760,'july':21*8760+181*24}
    for mode,start in modes.items():
        for response in [0.,100.]:
            d=dict(hours=6,target=.375,rule='limited',response=response,withdrawal=0.,stock=24)
            out,mat=dispatch(q,pred,d,start)
            begin=22*8760-start
            for capacity in [-1.,1.4965274698060558 if response==0 else .6631941364727498]:
                r,_=settle(out,mat,d,QUOTAS[2],0,capacity,begin)
                rows.append(dict(seed=seed,mode=mode,response=response,capacity=capacity,**r))
    pd.DataFrame(rows).to_csv(path,index=False)
    print('warm',seed,flush=True)
    return str(path)


def old_worker(seed):
    path=DEST/'paths'/f'original_{seed}.csv'
    if path.exists():return str(path)
    q,pred=production(seed);rows=[]
    for response in [0.,100.]:
        d=dict(hours=6,target=.375,rule='limited',response=response,withdrawal=0.,stock=24)
        out,mat=dispatch(q,pred,d)
        k=1.4965274698060558 if response==0 else .6631941364727498
        r,trace=settle(out,mat,d,QUOTAS[2],0,k,trace=seed==1018)
        need,_=settle(out,mat,d,QUOTAS[2],0)
        rows.append(dict(seed=seed,response=response,K=k,required=need['need'],**r))
        if trace is not None:
            pd.DataFrame(trace[:31*24],columns=['draw','fill','unmet','debt','emergency','cavern','buffer','sales']).to_csv(
                DEST/f'january1018_{int(response)}.csv',index_label='hour')
    pd.DataFrame(rows).to_csv(path,index=False)
    return str(path)


def confidence(success,n):
    # Exact one-sided 95% lower confidence bound on history-level success.
    return float(beta.ppf(.05,success,n-success+1)) if success else 0.


def summarise(output):
    plans=pd.read_csv(output/'selected.csv')
    val=pd.read_csv(output/'validation.csv')
    rows=[]
    for p in plans.to_dict('records'):
        v=val[(val.design==p['design']) & (val.active==p['active']) & np.isclose(val.quota,p['quota']) & np.isclose(val.K,p['K'])]
        assert len(v)==len(VALIDATE)
        ok=v.ok.astype(bool)
        charge=p['scale']*UNIT*((p['hours']-2)*H+p['K'])
        costs=v.op+charge+p['finance']*5000*v.inventory
        rows.append(dict(**p,passes=int(ok.sum()),trials=len(v),lower95=confidence(int(ok.sum()),len(v)),
                         unmet_mean=v.unmet.mean()/15,unmet_max=v.unmet.max(),
                         shortage_hours=v.short_hours.mean()/15,events_mean=v.events.mean()/15,
                         longest=int(v.longest.max()),max_required=v.required.max(),
                         validation_cost=costs.mean() if ok.all() else np.nan,
                         successful_cost=costs[ok].mean(),inventory_actual=v.inventory.mean()))
    result=pd.DataFrame(rows);result.to_csv(output/'decisions.csv',index=False)
    comparisons=[]
    for key,g in result.groupby(['quota','stock','finance','scale']):
        if len(g)!=2:continue
        a=g[g.group=='fixed'].iloc[0];b=g[g.group=='flexible'].iloc[0]
        va=val[(val.design==a.design)&(val.active==a.active)&np.isclose(val.quota,a.quota)&np.isclose(val.K,a.K)].set_index('seed')
        vb=val[(val.design==b.design)&(val.active==b.active)&np.isclose(val.quota,b.quota)&np.isclose(val.K,b.K)].set_index('seed')
        delta=(va.op+key[3]*UNIT*((a.hours-2)*H+a.K)+key[2]*5000*va.inventory)-(vb.op+key[3]*UNIT*((b.hours-2)*H+b.K)+key[2]*5000*vb.inventory)
        if va.ok.all() and vb.ok.all():
            rng=np.random.default_rng(81937)
            boot=delta.to_numpy()[rng.integers(0,len(delta),(5000,len(delta)))].mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975])
        else:lo=hi=np.nan
        comparisons.append(dict(zip(['quota','stock','finance','scale'],key),
            fixed=a.design,flexible=b.design,fixed_K=a.K,flexible_K=b.K,
            selection_saving=a.cost-b.cost,validation_saving=a.validation_cost-b.validation_cost,
            fixed_pass=a.passes,flexible_pass=b.passes,fixed_lower=a.lower95,flexible_lower=b.lower95,
            saving_lo=lo,saving_hi=hi))
    pd.DataFrame(comparisons).to_csv(output/'comparisons.csv',index=False)
    # Joint opening-stock choice is frozen using selection costs only.
    joint=ranked(result).groupby(['quota','finance','scale','group']).head(1)
    joint.to_csv(output/'joint.csv',index=False)
    training=pd.read_csv(output/'selection_paths.csv')
    convergence=[]
    base=plans[(plans.finance==.05)&(plans.scale==1)]
    for n in [5,10,25,50,100]:
        z=aggregate(training[training.seed.isin(SELECT[:n])])
        chosen=ranked(z[z.eligible]).groupby(['quota','stock','group']).head(1)
        chosen['sample']=n
        convergence.append(chosen)
    pd.concat(convergence,ignore_index=True).to_csv(output/'convergence.csv',index=False)
    print('Joint choices at reference finance and storage cost:',flush=True)
    print(joint[(joint.finance==.05)&(joint.scale==1)][['quota','group','stock','hours','response','rule','target','K','cost','passes','unmet_mean']].to_string(index=False),flush=True)


def batch(output,fn,tasks,jobs,warm=False):
    with Pool(jobs,initializer=init_worker,initargs=(str(output),warm)) as pool:
        files=list(pool.imap_unordered(fn,tasks,chunksize=1))
    frame=pd.concat([pd.read_csv(p) for p in sorted(files)],ignore_index=True)
    return frame


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'results')
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--stage',choices=['all','screen','selection','validation','diagnostics','summary'],default='all')
    args=parser.parse_args();output=args.out.resolve();output.mkdir(parents=True,exist_ok=True)
    (output/'paths').mkdir(exist_ok=True)
    if not __debug__:raise RuntimeError('Assertions must remain enabled.')
    if set(SCREEN)&set(SELECT) or set(SELECT)&set(VALIDATE):raise RuntimeError('Seed leakage')
    started=time.monotonic();compile_models()
    if args.stage in ['all','screen'] or not (output/'designs.csv').exists():
        designs=menu();pd.DataFrame(designs).to_csv(output/'designs.csv',index=False)
    else:designs=pd.read_csv(output/'designs.csv').to_dict('records')
    (output/'protocol.json').write_text(json.dumps(dict(screen=SCREEN,selection=SELECT,validation=VALIDATE,
        stocks=sorted({d['stock'] for d in designs}),quotas=QUOTAS,designs=len(designs),
        refinement_policies=max(0,len(designs)-1960),years=[2002,2016],
        validation_lower_bound_target=.99,one_sided_confidence=.95,
        finance_rates=[.02,.05,.10],inventory_price_eur_per_t=5000.,storage_cost=UNIT),indent=2)+'\n')
    prepare_forecast(output)
    if args.stage in ['all','screen']:
        a=batch(output,screen_worker,[('screen',s,None) for s in SCREEN],args.jobs)
        a=a[a.design.isin({d['design'] for d in designs})]
        b=aggregate(a)
        first=candidates(b,designs)
        additions=refine_designs(designs,first)
        designs+=additions
        pd.DataFrame(designs).to_csv(output/'designs.csv',index=False)
        a=batch(output,screen_worker,[('screen',s,None) for s in SCREEN],args.jobs)
        a=a[a.design.isin({d['design'] for d in designs})]
        a.to_csv(output/'screen_paths.csv',index=False)
        b=aggregate(a);b.to_csv(output/'screen.csv',index=False)
        shortlist=sorted(set(first)|set(candidates(b,designs)))
        meta=json.loads((output/'protocol.json').read_text())
        meta.update(designs=len(designs),refinement_policies=len(additions),
                    stocks=sorted({d['stock'] for d in designs}))
        (output/'protocol.json').write_text(json.dumps(meta,indent=2)+'\n')
        (output/'shortlist.json').write_text(json.dumps(shortlist,indent=2)+'\n')
        print('Shortlisted',len(shortlist),'dispatch policies',flush=True)
    if args.stage in ['all','selection']:
        ids=set(json.loads((output/'shortlist.json').read_text()))
        a=batch(output,screen_worker,[('selection',s,ids) for s in SELECT],args.jobs)
        a=a[a.design.isin(ids)]
        a.to_csv(output/'selection_paths.csv',index=False)
        b,c=select_plans(a);b.to_csv(output/'selection.csv',index=False);c.to_csv(output/'selected.csv',index=False)
    if args.stage in ['all','validation']:
        a=batch(output,validate_worker,VALIDATE,args.jobs)
        keys=set(evaluation_keys(pd.read_csv(output/'selected.csv')))
        a=a[[k in keys for k in evaluation_keys(a)]]
        a=a.sort_values(['seed','quota','active','design','K']).reset_index(drop=True)
        a.to_csv(output/'validation.csv',index=False)
    if args.stage in ['all','diagnostics']:
        a=batch(output,old_worker,range(1001,1051),args.jobs);a.to_csv(output/'original_shortages.csv',index=False)
        prepare_forecast(output,warm=True)
        a=batch(output,warm_worker,SCREEN+list(range(1001,1051)),args.jobs,warm=True)
        a.to_csv(output/'warmup.csv',index=False)
    if args.stage in ['all','summary']:summarise(output)
    with (output/'timing.jsonl').open('a') as f:
        f.write(json.dumps(dict(stage=args.stage,seconds=time.monotonic()-started,jobs=args.jobs))+'\n')
    print('Completed',args.stage,round(time.monotonic()-started,1),'seconds',flush=True)


if __name__=='__main__':main()
