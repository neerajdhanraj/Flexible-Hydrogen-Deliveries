"""Physical and statistical checks for finite reserve accounting."""
from pathlib import Path
import ctypes as ct
import importlib.util
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('reliability_run',HERE/'run.py')
sim=importlib.util.module_from_spec(spec);spec.loader.exec_module(sim)


def run():
    sim.compile_models();sim.load_models()
    # Three known deficits: daily quota 3 t, initial reserve 1 t. The third
    # receipt misses 2 t; a later 3 t surplus restores the reserve exactly.
    base=np.zeros((48,12));base[:3,8]=2.;base[3,4]=3.;base[24,8]=2.
    out=np.zeros(20);trace=np.empty((48,8))
    assert sim.account(48,base,3.,0,1.,10.,0,out,trace.ctypes.data)==0
    np.testing.assert_allclose(out[[2,3,4,5,6,7,8,11]],[1,1,2,1,1,1,2,0],atol=1.e-12)
    np.testing.assert_allclose(trace[:4,0],[0,1,0,0])
    np.testing.assert_allclose(trace[:4,2],[0,0,2,0])
    assert trace[24,4]==2.  # UTC daily allowance resets.
    # A warm-up exclusion must retain the actual reserve state and record
    # startup shortages separately, rather than resetting inventory.
    later=np.zeros(20)
    assert sim.account(48,base,3.,0,1.,10.,3,later,None)==0
    assert later[4]==0 and later[16]==2 and later[17]==1 and later[0]==1
    # A shared connection blocks discharge while the ordinary buffer charges.
    base=np.zeros((24,12));base[:,2]=1.;base[0,8]=2.
    out=np.zeros(20)
    assert sim.account(24,base,0.,0,10.,10.,0,out,None)==0
    assert out[4]==2 and out[1]==2
    # With no failures, the exact lower bound is alpha**(1/n).
    assert abs(sim.confidence(200,200)-.05**(1/200))<1.e-12
    assert not(set(sim.SCREEN)&set(sim.SELECT) or set(sim.SELECT)&set(sim.VALIDATE))
    # Equivalent costs retain the same policy after storage-format round trips.
    tie=pd.DataFrame(dict(design=['z','a'],active=[0,0],cost=[1000.,1000.+1.e-10]))
    assert sim.ranked(tie).iloc[0].design == 'a'
    assert sim.ranked(tie.iloc[::-1]).iloc[0].design == 'a'
    print('Passed finite mass balance, refill, flow sharing, calendar, warm-up, confidence and cost-tie checks.')


if __name__=='__main__':run()
