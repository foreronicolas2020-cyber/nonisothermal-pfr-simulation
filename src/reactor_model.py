import numpy as np
from scipy.integrate import solve_ivp, solve_bvp
import pandas as pd
import matplotlib.pyplot as plt

# Hypothetical reaction only; all inputs illustrative, SI units.
NAMES = {1:'Adiabatic',2:'Constant utility',3:'Co-current',4:'Countercurrent'}
def rhs(v,y,c):
    x,t=y[:2]
    r=.3*np.exp(75000/8.314*(1/600-1/t))*200000/(8.314*t)*(1-x)/(1+x)
    q=0 if c==1 else 1500*((750 if c==2 else y[2])-t)
    a=[r/.05,(q-65000*r)/5]
    return np.array(a+([(-1 if c==3 else 1)*q/20] if c>2 else []))

def simulate():
    v=np.linspace(0,.01,201)
    s={}
    for c in (1,2,3):
        z=solve_ivp(lambda v,y:rhs(v,y,c),[0,.01],[0,600]+([750] if c==3 else []),t_eval=v,rtol=1e-9,atol=1e-10)
        assert z.success,z.message
        s[c]=z.y
    z=solve_bvp(lambda v,y:rhs(v,y,4),lambda a,b:np.array([a[0],a[1]-600,b[2]-750]),v,np.vstack([s[3][:2],np.linspace(650,750,len(v))]),tol=1e-7)
    assert z.success,z.message
    s[4]=z.sol(v)
    return v,s

def validate(s):
    assert np.max(np.abs(s[1][1]-600+650*s[1][0]))<1e-6
    for c,y in s.items():
        assert np.all((y[0]>=-1e-8)&(y[0]<=1+1e-8))
        assert np.all(y[1]>0)
        assert np.all(np.diff(y[0])>=-1e-8)
        if c>2:
            q=3250*y[0,-1]+5*(y[1,-1]-600)
            qa=20*(y[2,0]-y[2,-1])*(1 if c==3 else -1)
            assert abs(q-qa)<1e-5
    assert abs(s[4][2,-1]-750)<1e-6

def report(s):
    return pd.DataFrame([dict(case=NAMES[c],conversion_pct=100*y[0,-1],outlet_K=y[1,-1],minimum_K=y[1].min(),heat_kW=(3250*y[0,-1]+5*(y[1,-1]-600))/1000) for c,y in s.items()])

def plot(v,s):
    for i,label in [(0,'Conversion (%)'),(1,'Temperature (K)')]:
        plt.figure()
        for c,y in s.items():
            plt.plot(v*1000,y[i]*(100 if i==0 else 1),label=NAMES[c])
        plt.xlabel('Volume (L)')
        plt.ylabel(label)
        plt.legend()
        plt.tight_layout()
        plt.show()

if __name__=='__main__':
    v,s=simulate()
    validate(s)
    print(report(s).to_string(index=False))
    plot(v,s)
