import numpy as np
ab='AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA PR RI SC SD TN TX UT VT VI VA WA WV WI WY'.split()
m={f'{i+1:02d}':a for i,a in enumerate(ab)}; m.update({'67':'TX','74':'TX','71':'LA'})
RS={}
for x in open('data/ratesetting_state_fy2022_2024.txt').read().strip().split(';'):
    c,v=x.split(':'); v=np.array(list(map(float,v.split(','))))
    a=m[c]; RS[a]=RS.get(a,np.zeros(6))+v
P={a:np.array(list(map(float,v.split(',')))) for a,v in (x.split(':') for x in open('data/irf_stays_state_fy2022_2024.txt').read().strip().split(';'))}
ex={'PA','PR'}
st=[a for a in RS if a in P and a not in ex and RS[a][1]>=200]
print(len(st),'states incl AL')
def metric(a,kind,t0,t1):
    r=RS[a]
    if kind=='disc': return np.log(r[t1]/r[t0])
    if kind=='pay': return np.log(r[3+t1]/r[3+t0])
    if kind=='ppd': return np.log((r[3+t1]/r[t1])/(r[3+t0]/r[t0]))
    if kind=='puf': return np.log(P[a][t1]/P[a][t0])
    if kind=='ratio': return P[a][t1]/r[t1]-P[a][t0]/r[t0]
for kind in ['disc','pay','ppd','puf','ratio']:
  for t0,t1 in [(0,1),(1,2)]:
    others=[a for a in st if a!='AL']
    # pooled comparison
    if kind in('disc','puf'):
        idx={'disc':(RS,0),'puf':(P,0)}[kind]
        D=RS if kind=='disc' else P
        pool=np.log(sum(D[a][t1] for a in others)/sum(D[a][t0] for a in others))
    elif kind=='pay':
        pool=np.log(sum(RS[a][3+t1] for a in others)/sum(RS[a][3+t0] for a in others))
    elif kind=='ppd':
        pool=np.log((sum(RS[a][3+t1] for a in others)/sum(RS[a][t1] for a in others))/(sum(RS[a][3+t0] for a in others)/sum(RS[a][t0] for a in others)))
    else:
        pool=sum(P[a][t1] for a in others)/sum(RS[a][t1] for a in others)-sum(P[a][t0] for a in others)/sum(RS[a][t0] for a in others)
    al=metric('AL',kind,t0,t1); did=al-pool
    # placebo: each other state vs pool of remaining (excluding AL)
    pl=[]
    for s in others:
        rest=[a for a in others if a!=s]
        if kind=='ratio':
            pp=sum(P[a][t1] for a in rest)/sum(RS[a][t1] for a in rest)-sum(P[a][t0] for a in rest)/sum(RS[a][t0] for a in rest)
        elif kind=='ppd':
            pp=np.log((sum(RS[a][3+t1] for a in rest)/sum(RS[a][t1] for a in rest))/(sum(RS[a][3+t0] for a in rest)/sum(RS[a][t0] for a in rest)))
        else:
            D=P if kind=='puf' else RS; o=3 if kind=='pay' else 0
            pp=np.log(sum(D[a][o+t1] for a in rest)/sum(D[a][o+t0] for a in rest))
        pl.append(metric(s,kind,t0,t1)-pp)
    pl=np.array(pl)
    p2=(1+np.sum(np.abs(pl)>=abs(did)))/(1+len(pl)); p1=(1+np.sum(pl<=did))/(1+len(pl))
    lo,hi=did-np.percentile(pl,97.5),did-np.percentile(pl,2.5)
    f=(lambda x:f'{(np.exp(x)-1)*100:+.1f}%') if kind!='ratio' else (lambda x:f'{x*100:+.1f}pt')
    print(f'{kind} FY{22+t0}->{22+t1}: AL {f(al)} others {f(pool)} DiD {f(did)} (95% {f(lo)} to {f(hi)}) p2={p2:.2f} p1={p1:.2f} rank {int(np.sum(pl<did))+1}/{len(pl)+1}')
# levels
for a in ['AL']:
    r=RS[a]; print('AL disc',r[:3],'pay',r[3:]/1e6,'ppd',r[3:]/r[:3],'ratio',P[a]/r[:3])
o=[a for a in st if a!='AL']
print('others ratio',[round(sum(P[a][t] for a in o)/sum(RS[a][t] for a in o),3) for t in range(3)])
print('others ppd',[round(sum(RS[a][3+t] for a in o)/sum(RS[a][t] for a in o)) for t in range(3)])
print('others disc',[sum(RS[a][t] for a in o) for t in range(3)])
# implied stays: AL counterfactual discharges FY24 = 9587*exp(pool)
