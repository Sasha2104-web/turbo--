import re,logging
import pandas as pd,numpy as np,pyarrow.parquet as pq
from src.config import *
def batches(path):
 for f in sorted(path.iterdir()) if path.is_dir() else [path]:
  if f.suffix in ('.pq','.parquet'):chunks=(x.to_pandas() for x in pq.ParquetFile(f).iter_batches(200000))
  elif f.suffix in ('.csv','.gz'):chunks=pd.read_csv(f,chunksize=200000,on_bad_lines='error')
  elif f.suffix=='.feather':chunks=[pd.read_feather(f)]
  else:raise ValueError(f'Формат {f} не поддержан')
  for chunk in chunks:
   if not isinstance(chunk.index,pd.RangeIndex):chunk=chunk.reset_index()
   yield chunk,f
def names(d,f):
 d=d.copy()
 d.columns=[re.sub('[^a-z0-9]','',str(c).lower()) for c in d]
 for key,opts in dict(time='opentime time timestamp datetime date starttime index',symbol='symbol pair ticker market',volume='volume basevolume baseassetvolume vol').items():
  for c in opts.split():
   if c in d:
    d=d.rename(columns={c:key});break
 if 'symbol' not in d:
  d['symbol']=max(re.findall('[A-Z0-9]{4,}',f.stem.upper()),key=len)
 return d[list(SCHEMA)].copy()
def typed(d):
 d=d.replace(['-','нет данных','null',''],np.nan)
 t=d.time
 if pd.api.types.is_numeric_dtype(t):
  t=pd.to_datetime(t,unit={10:'s',13:'ms',16:'us',19:'ns'}.get(len(str(int(t.dropna().iloc[0]))),'ms'),utc=True,errors='coerce')
 d['time']=pd.to_datetime(t,utc=True,errors='coerce')
 d['symbol']=d.symbol.astype('string').str.strip().str.upper().replace('',pd.NA)
 for c in NUM:d[c]=pd.to_numeric(d[c],errors='coerce')
 return d.astype(SCHEMA).replace([np.inf,-np.inf],np.nan)
def valid(d):
 return d[(d.low>0)&(d.volume>=0)&(d.high>=d[['open','close']].max(axis=1))&(d.low<=d[['open','close']].min(axis=1))&d.time.between('2017-07-01',pd.Timestamp.now(tz='UTC'))].copy()
def spread(d):
 d['spread']=10000*(d.high-d.low)/d.open
 d['weekday']=d.time.dt.weekday.astype('int8')
 return d
def audit(d):
 a=d.spread;q,r=a.quantile([.25,.75])
 return (a<q-1.5*(r-q))|(a>r+1.5*(r-q)),(a-a.mean()).abs()>3*a.std()
