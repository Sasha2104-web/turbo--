import pandas as pd,numpy as np
from pathlib import Path
def main():
 p=Path('data/demo');p.mkdir(exist_ok=True,parents=True)
 rng=np.random.default_rng(42)
 dates=pd.date_range('2020-04-01',periods=86400,freq='min')
 for k,name in enumerate(['BTCUSDT','ETHUSDT','BNBUSDT']):
  o=[8000,200,15][k]*np.exp(rng.normal(0,.0004,len(dates)).cumsum())
  scale=(1+k*.2)*np.where(dates.weekday>=5,.65,1)*np.where(dates.month==5,1.2,1)*.0004
  a,b=rng.exponential(scale,(2,len(o)))
  t=pd.DataFrame(dict(time=dates,symbol=name,open=o,high=o*(1+a),low=o*(1-b),close=o*(1+(a-b)*.6),volume=rng.lognormal(2,1,len(o))))
  t.loc[5,'open']=0;t.loc[10,'volume']=np.nan
  pd.concat([t,t.iloc[:1]]).to_parquet(p/(name+'.parquet'),index=False)
if __name__=='__main__':main()
