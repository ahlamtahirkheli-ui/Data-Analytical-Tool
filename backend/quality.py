import sys, json, warnings; sys.path.insert(0,'.'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import stats
import analysis as A, model_comparison as M, chatbot
from analysis import load_clean, EU27
out={}
# (a) completeness
tot=miss=flag=0; per={}
allc=[]
for n in range(1,25):
    d=load_clean(n); d=d[~d.is_aggregate]
    tot+=len(d); miss+=int(d.value.isna().sum()); flag+=int((d.flag.fillna('')!='').sum())
    per[n]=(len(d),int(d.value.isna().sum()))
out['cells']=tot; out['missing']=miss; out['flagged']=flag
out['missing_pct']=round(100*miss/tot,1); out['flag_pct']=round(100*flag/tot,1)
d1=load_clean(1); d1c=d1[~d1.is_aggregate]
out['sheet1_missing']=int(d1c.value.isna().sum()); out['sheet1_rows']=len(d1c)
d23=load_clean(23); d23c=d23[~d23.is_aggregate]
out['mobile_years']=sorted(d23c[d23c.value.notna()].year.unique().tolist())
cnt=d23c.dropna(subset=['value']).groupby('geo').size()
out['mobile_pts']=cnt.value_counts().sort_index().to_dict(); out['mobile_countries']=int(cnt.shape[0])
fl=d1c[d1c.flag.fillna('')!='']
out['sheet1_flags']=fl.flag.value_counts().to_dict()
# flags on Q1 endpoints
q1=A.country_growth(d1); top=q1['ranking']
fl14=d1c[(d1c.year.isin([2014,2020]))&(d1c.flag.fillna('')!='')][['geo','year','flag']]
out['q1_flagged_endpoints']=fl14.values.tolist()
w=d1c.pivot(index='geo',columns='year',values='value')
fw=d1c.assign(f=d1c.flag.fillna('')).pivot(index='geo',columns='year',values='f')
clean_ids=[g for g in w.index if fw.loc[g,[2014,2020]].eq('').all() and w.loc[g,[2014,2020]].notna().all()]
inc=(w.loc[clean_ids,2020]-w.loc[clean_ids,2014]).sort_values(ascending=False)
out['q1_unflagged_top3']=[(g,round(v,2)) for g,v in inc.head(3).items()]
rel=((w[2020]-w[2014])/w[2014]*100).dropna().sort_values(ascending=False)
out['q1_relative_top3']=[(g,round(v,1)) for g,v in rel.head(3).items()]
out['q1_gap_to_second']=round(float(top.iloc[0].increase-top.iloc[1].increase),2)
# any break in series for Hungary?
out['hungary_flags']=d1c[(d1c.geo=='Hungary')&(d1c.flag.fillna('')!='')][['year','flag']].values.tolist()
# (c) Q2 bootstrap
rng=np.random.default_rng(42); inc2={}
for lab,sh in A.AGE_SHEETS.items():
    d=load_clean(sh); d=d[~d.is_aggregate].pivot(index='geo',columns='year',values='value')[[2019,2020]].dropna()
    inc2[lab]=(d[2020]-d[2019])
common=pd.concat(inc2,axis=1).dropna()
out['q2_common_countries']=len(common)
wins={k:0 for k in common.columns}; B=5000
for _ in range(B):
    idx=rng.integers(0,len(common),len(common)); m=common.iloc[idx].mean()
    wins[m.idxmax()]+=1
out['q2_boot_win_pct']={k:round(100*v/B,1) for k,v in wins.items()}
out['q2_mean_ci']={k:[round(common[k].mean(),2), round(common[k].mean()-1.96*common[k].sem(),2), round(common[k].mean()+1.96*common[k].sem(),2)] for k in common.columns}
fr=stats.friedmanchisquare(*[common[k] for k in common.columns]); out['q2_friedman_p']=round(fr.pvalue,2)
# (d) Q3
mob=d23c.dropna(subset=['value'])
def lin(df,years,tgt=2023):
    r={}
    for g,x in df[df.year.isin(years)].groupby('geo'):
        if len(x)>=2:
            b,a=np.polyfit(x.year,x.value,1); r[g]=min(100,a+b*tgt)
    return pd.Series(r).sort_values(ascending=False)
full=lin(mob,[2014,2018,2019]); last2=lin(mob,[2018,2019]); first2=lin(mob,[2014,2018])
out['q3_full_top5']=[(g,round(v,1)) for g,v in full.head(5).items()]
out['q3_last2_top5']=[(g,round(v,1)) for g,v in last2.head(5).items()]
out['q3_first2_top5']=[(g,round(v,1)) for g,v in first2.head(5).items()]
fo=M.forecast(d23,'forest',2023); out['q3_forest_top5']=[(r.geo,round(r.predicted,1)) for r in fo.head(5).itertuples()]
# interval for Iceland (3 points, df=1)
x=mob[mob.geo=='Iceland']; yrs=x.year.values; v=x.value.values
b,a=np.polyfit(yrs,v,1); pred=a+b*2023; res=v-(a+b*yrs); s=np.sqrt((res**2).sum()/(len(v)-2)); n=len(v)
se=s*np.sqrt(1+1/n+(2023-yrs.mean())**2/((yrs-yrs.mean())**2).sum()); t=stats.t.ppf(.975,n-2)
out['iceland_pred_interval']=[round(pred,1), round(pred-t*se,1), round(pred+t*se,1)]
out['iceland_points']=list(zip(yrs.tolist(),v.tolist()))
# leave-one-out: predict 2019 from 2014 and 2018
pv=[];ac=[]
for g,xx in mob.groupby('geo'):
    xx=xx.set_index('year').value
    if all(y in xx.index for y in (2014,2018,2019)):
        b,a=np.polyfit([2014,2018],[xx[2014],xx[2018]],1); pv.append(a+b*2019); ac.append(xx[2019])
pv,ac=np.array(pv),np.array(ac); out['mobile_loo']={'n':len(pv),'mae':round(float(np.abs(pv-ac).mean()),2),'rmse':round(float(np.sqrt(((pv-ac)**2).mean())),2)}
# naive baseline on all-individuals holdout: "2018 value carried forward"
ev=M.evaluate_models(d1)
w1=d1c.pivot(index='geo',columns='year',values='value')
e=[]
for yv in (2019,2020):
    z=(w1[[2018,yv]].dropna()); e+=list(np.abs(z[yv]-z[2018]))
out['naive_mae']=round(float(np.mean(e)),2)
# worst forecast errors
# (e) lagging stability
mk=chatbot._markets() if hasattr(chatbot,'_markets') else None
lv=w1[2020].dropna(); 
cut={p:float(np.percentile(lv,p)) for p in (25,33.33,40)}
out['lagging_counts']={str(p):int((lv<=c).sum()) for p,c in cut.items()}
base=set(lv[lv<=cut[33.33]].index); 
out['lagging_overlap_25_vs_33']=len(set(lv[lv<=cut[25]].index)&base); out['lagging_overlap_40_vs_33']=len(base&set(lv[lv<=cut[40]].index))
# mean/median
print(json.dumps(out,indent=1,default=str))
json.dump(out,open('/tmp/claude-0/quality.json','w'),default=str)
