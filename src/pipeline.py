import argparse,logging,json
import polars as pl
from src.cleaning import *
def run(path=Path('data/raw'),output=CLEAN,mode='full'):
 mid=Path('data/interim');mid.mkdir(parents=True,exist_ok=True);output.parent.mkdir(parents=True,exist_ok=True)
 files=[];log=[];left=200000;sample=[];missing=[]
 for i,(raw,f) in enumerate(batches(path)):
  if mode=='debug':raw=raw.head(left)
  d=names(raw,f)
  if left>0:
   sample.append(d.head(left));left-=len(sample[-1])
  def record(stage,before,after,changed=0):
   log.append([f.name,stage,before,after,changed,before-after])
  record('Поля',len(raw),len(d),len(d))
  d=typed(d);record('Типы',len(d),len(d),len(d))
  missing.append(d.isna().groupby(d.symbol,observed=True).sum().assign(rows=d.groupby('symbol',observed=True).size()))
  for label,fn in [('Пропуски',lambda x:x.dropna()),('Повторы',lambda x:x.drop_duplicates()),('Границы',valid)]:
   n=len(d);d=fn(d);record(label,n,len(d))
  d=spread(d.copy());record('Размах',len(d),len(d),len(d))
  fn=mid/f'part{i}.parquet';d.to_parquet(fn,index=False);files.append(str(fn))
  if mode=='debug' and not left:break
 if not files:raise ValueError('Нет данных')
 pd.concat(sample).to_parquet(mid/'sample.parquet',index=False)
 pd.concat(missing).groupby(level=0,observed=True).sum().to_csv(mid/'missing.csv')
 q=pl.scan_parquet(files).with_columns(pl.col('symbol').cast(pl.String)).unique(['symbol','time'],keep='first').sort('symbol','time')
 q.sink_parquet(output,engine='streaming')
 n=pq.ParquetFile(output).metadata.num_rows
 record('Ключ',sum(x[3] for x in log if x[1]=='Размах'),n)
 a=pd.DataFrame(log,columns=['Файл','Этап','Вход','Выход','Изменено','Удалено'])
 a.to_csv(mid/'journal.csv',index=False)
 (mid/'source.json').write_text(json.dumps(dict(path=str(path),mode=mode,bytes=sum(f.stat().st_size for f in path.iterdir()) if path.is_dir() else path.stat().st_size)))
 return a.groupby('Этап',sort=False).sum(numeric_only=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('data/raw'));p.add_argument('--output',type=Path,default=CLEAN);p.add_argument('--mode',choices=['full','debug'],default='full')
 args=p.parse_args()
 try:print(run(args.input,args.output,args.mode))
 except Exception:
  logging.basicConfig(filename='pipeline.log');logging.exception('Ошибка чтения или обработки');raise
