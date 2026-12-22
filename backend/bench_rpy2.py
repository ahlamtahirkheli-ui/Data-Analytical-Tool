import time, statistics as st, tempfile, warnings, sys
warnings.filterwarnings("ignore")
sys.path.insert(0,'.')
import pandas as pd, numpy as np
import chatbot
from r_bridge import forecast_with_r, run_r_script
from model_comparison import _countries_only
df = chatbot._mobile()
data = _countries_only(df)[["geo","year","value"]]
print("rows",len(data),"countries",data.geo.nunique())
def med(f,n=7):
    t=[]
    for _ in range(n):
        s=time.perf_counter(); f(); t.append(time.perf_counter()-s)
    return st.median(t)*1000
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
ro.r('''lm_forecast <- function(d, yr){ out <- lapply(split(d, d$geo), function(x){ x <- x[!is.na(x$value),]; if(nrow(x)<2) return(NULL)
 f <- lm(value~year,data=x); data.frame(geo=x$geo[1], pred=as.numeric(predict(f,data.frame(year=yr)))) }); do.call(rbind,out)}''')
def rpy2_call(d):
    with localconverter(ro.default_converter + pandas2ri.converter):
        rd = ro.conversion.py2rpy(d)
        res = ro.r['lm_forecast'](rd, 2023)
        return ro.conversion.rpy2py(res)
def py_call(d):
    out=[]
    for g,x in d.dropna().groupby("geo"):
        if len(x)>=2:
            b,a=np.polyfit(x.year,x.value,1); out.append((g,a+b*2023))
    return out
def sub_call(d):
    with tempfile.TemporaryDirectory() as t:
        i,o=f"{t}/i.csv",f"{t}/o.csv"; d.to_csv(i,index=False); run_r_script(i,o,2023,timeout=600); return pd.read_csv(o)
rpy2_call(data)  # warm
print("actual data (%d countries):"%data.geo.nunique())
res={}
for name,f in [("subprocess+CSV",sub_call),("rpy2 in-process",rpy2_call),("pure Python (numpy)",py_call)]:
    res[name]=med(lambda: f(data)); print(f"  {name}: {res[name]:.1f} ms")
# scaled
for k in (100,500):
    big=pd.concat([data.assign(geo=data.geo+f"_{i}") for i in range(k)],ignore_index=True)
    print(f"scaled x{k}: {big.geo.nunique()} countries, {len(big)} rows")
    for name,f in [("subprocess+CSV",sub_call),("rpy2 in-process",rpy2_call),("pure Python (numpy)",py_call)]:
        print(f"  {name}: {med(lambda: f(big),3):.0f} ms")
import platform;print(platform.python_version(), ro.r('R.version.string')[0])
