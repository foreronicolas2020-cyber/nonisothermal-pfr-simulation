import numpy as np
from scipy.integrate import solve_ivp
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import json

# Abstract dimensionless hypothetical thermal benchmark.
def physical(z):
    da,h,b,g=z
    def rhs(s,y):
        x,t=y
        r=da*np.exp(-g/max(t,0.2))*(1-x)
        return [r,h*(1.3-t)-b*r]
    sol=solve_ivp(rhs,[0,1],[0,1],rtol=1e-7,atol=1e-9)
    assert sol.success
    return sol.y[:,-1]

def main():
    rng=np.random.default_rng(42)
    X=rng.uniform([.2,.1,.05,.5],[3,2,.4,2],size=(2000,4))
    Y=np.array([physical(z) for z in X])
    a,b,c,d=train_test_split(X,Y,test_size=.2,random_state=42)
    out={}
    for i,name in enumerate(['conversion','dimensionless_temperature']):
        m=HistGradientBoostingRegressor(random_state=42).fit(a,c[:,i])
        p=m.predict(b)
        out[name]={'mae':float(mean_absolute_error(d[:,i],p)), 'r2':float(r2_score(d[:,i],p)), 'baseline_mae':float(mean_absolute_error(d[:,i],np.full(len(d),c[:,i].mean())))}
    print(json.dumps(out,indent=2))
    return out

if __name__=='__main__':
    main()
