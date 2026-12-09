import numpy as np, pandas as pd
from scipy.optimize import minimize
D='data/'; FY=list(range(2014,2025))
def rd(p,n):
    out={}
    for x in open(p).read().strip().split(';'):
        k,v=x.split(':'); out[k]=v.split(',')
    return out
S=pd.DataFrame({k:list(map(float,v)) for k,v in rd(D+'irf_stays_state_fy2014_2024.txt',11).items()},index=FY).T
E=rd(D+'enrollment_state_cy2013_2024.txt',12)
CY=list(range(2013,2025))
enr=pd.DataFrame({k:[float(x.split('/')[0])*10 for x in v] for k,v in E.items()},index=CY).T
ma=pd.DataFrame({k:[float(x.split('/')[1])/10 for x in v] for k,v in E.items()},index=CY).T
den=pd.DataFrame({t:0.25*enr[t-1]+0.75*enr[t] for t in FY})
units=[s for s in S.index if s not in('US','PR')]
rate=S.loc[units]/den.loc[units]*1000
lr=np.log(rate)
DON=[s for s in units if s not in('AL','PA')]
def synth(y,tr,don,pre):
    Y1=y.loc[tr,pre].values; Y0=y.loc[don,pre].values.T; J=len(don)
    r=minimize(lambda w:np.sum((Y1-Y0@w)**2),np.repeat(1/J,J),bounds=[(0,1)]*J,
               constraints=({'type':'eq','fun':lambda w:w.sum()-1},),method='SLSQP',options={'maxiter':3000,'ftol':1e-14})
    w=np.clip(r.x,0,None); w/=w.sum(); sp=pd.Series(y.loc[don].T.values@w,index=y.columns)
    return w,sp
def run(y,tr,don,pre,post):
    w,sp=synth(y,tr,don,pre); g=y.loc[tr]-sp
    return dict(w=dict(zip(don,w)),gap=g,rm=np.sqrt(np.mean(g[pre]**2)),pct=100*(np.exp(g[post])-1))
PRE=[t for t in FY if t<=2023]
m=run(lr,'AL',DON,PRE,2024)
print('primary %.1f%% rmspe %.3f'%(m['pct'],m['rm']), {k:round(v,3) for k,v in sorted(m['w'].items(),key=lambda x:-x[1]) if v>.01})
print('AL rate',rate.loc['AL',[2023,2024]].round(1).tolist(),'den',den.loc['AL',[2023,2024]].round(0).tolist())
# ---- (a) in-time placebos: pseudo-treatment year T, fit FY2014..T-1, gap at T
out=[]
for T in range(2018,2024):
    pre=[t for t in FY if t<T]
    r=run(lr,'AL',DON,pre,T)
    # in-space placebo for the same pseudo-year, comparable-fit filter
    pl=[]
    for s in DON:
        rr=run(lr,s,[d for d in DON if d!=s],pre,T)
        if rr['rm']<=2*r['rm']: pl.append(rr['pct'])
    pl=np.array(pl); p=(1+np.sum(pl<=r['pct']))/(1+len(pl))
    out.append((T,round(r['pct'],1),round(r['rm'],3),len(pl),round(p,2)))
    print('in-time placebo FY%d: AL gap %.1f%% (pre RMSPE %.3f); rank-based one-sided P=%.2f among %d comparable placebos'%(T,r['pct'],r['rm'],p,len(pl)))
# ---- (b) high-use states
chg=(lr[2024]-lr[2023]); lvl=rate[2023]
oth=[s for s in units if s not in('AL','PA')]
top=lvl[oth].sort_values(ascending=False)
print('FY2023 rate rank of AL:', int((lvl[units]>lvl['AL']).sum())+1,'of',len(units), 'AL',round(lvl['AL'],1))
t10=top.index[:10]; print('top10',list(t10))
print('top10 mean FY23-24 change %.1f%%; others %.1f%%; AL %.1f%%'%(100*(np.exp(chg[t10].mean())-1),100*(np.exp(chg[top.index[10:]].mean())-1),100*(np.exp(chg['AL'])-1)))
print('top10 individual', {s:round(100*(np.exp(chg[s])-1),1) for s in t10})
X=np.log(lvl[oth]); b=np.polyfit(X,chg[oth],1); pred=np.polyval(b,np.log(lvl['AL']))
res=chg[oth]-np.polyval(b,X); sd=res.std(ddof=2)
print('slope of FY23-24 log change on log FY23 level: %.3f; predicted AL change %.1f%%; observed %.1f%%; AL residual %.1f%% (z=%.1f)'%(b[0],100*(np.exp(pred)-1),100*(np.exp(chg['AL'])-1),100*(np.exp(chg['AL']-pred)-1),(chg['AL']-pred)/sd))
# pooled earlier years: mean reversion
rows=[]
for t in range(2015,2024):
    for s in oth: rows.append((np.log(rate.loc[s,t-1]),lr.loc[s,t]-lr.loc[s,t-1]))
rows=np.array(rows); bb=np.polyfit(rows[:,0],rows[:,1],1); print('pooled FY2015-2023 slope %.3f'%bb[0])
# ---- (c) MA
dma=ma[2024]-ma[2022]
print('MA share AL 2021-2024', ma.loc['AL',[2021,2022,2023,2024]].tolist(),' change 22-24 %.1f pts; donor median %.1f, donor IQR %.1f-%.1f'%(dma['AL'],dma[DON].median(),dma[DON].quantile(.25),dma[DON].quantile(.75)))
print('AL MA rank 2023',int((ma.loc[units,2023]>ma.loc['AL',2023]).sum())+1)
wts=pd.Series(m['w']); print('synthetic control MA share 2023 %.1f (AL %.1f); change 2022-24 synth %.1f'%((wts*ma.loc[DON,2023]).sum(),ma.loc['AL',2023],(wts*dma[DON]).sum()))
# FFS enrollment change FY23->24
dden=np.log(den[2024]/den[2023]); print('FFS denom change AL %.1f%%, synth %.1f%%, donors median %.1f%%'%(100*(np.exp(dden['AL'])-1),100*(np.exp((wts*dden[DON]).sum())-1),100*(np.exp(dden[DON].median())-1)))
# regression of FY23-24 change on MA change (other states), adjust AL
dma1=ma[2024]-ma[2023]
b2=np.polyfit(dma1[oth],chg[oth],1); print('slope change-on-MA-change %.4f per pt; AL predicted %.1f%%'%(b2[0],100*(np.exp(np.polyval(b2,dma1['AL']))-1)))
# SC with donor pool restricted to high-MA states (MA share 2023 >= 45%)
hi=[s for s in DON if ma.loc[s,2023]>=45]
r=run(lr,'AL',hi,PRE,2024); print('High-MA donor pool (n=%d): %.1f%% rmspe %.3f'%(len(hi),r['pct'],r['rm']), {k:round(v,3) for k,v in r['w'].items() if v>.01})
# SC matching jointly on log rate and MA share (standardized)
def synth2(tr,don):
    A=np.r_[lr.loc[tr,PRE].values, ma.loc[tr,range(2014,2024)].values/ma.loc[units,range(2014,2024)].values.std()*lr.loc[units,PRE].values.std()]
    B=np.c_[lr.loc[don,PRE].values, ma.loc[don,range(2014,2024)].values/ma.loc[units,range(2014,2024)].values.std()*lr.loc[units,PRE].values.std()].T
    J=len(don); rr=minimize(lambda w:np.sum((A-B@w)**2),np.repeat(1/J,J),bounds=[(0,1)]*J,constraints=({'type':'eq','fun':lambda w:w.sum()-1},),method='SLSQP',options={'maxiter':3000,'ftol':1e-14})
    w=np.clip(rr.x,0,None); w/=w.sum(); sp=lr.loc[don].T.values@w; g=lr.loc[tr]-sp
    return w,g
w,g=synth2('AL',DON); ws=dict(zip(DON,w))
print('Joint rate+MA match: %.1f%%; rate RMSPE %.3f; synth MA 2023 %.1f'%(100*(np.exp(g[2024])-1),np.sqrt(np.mean(g[PRE]**2)),sum(ws[s]*ma.loc[s,2023] for s in DON)),{k:round(v,3) for k,v in ws.items() if v>.01})
