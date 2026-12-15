from pathlib import Path
import io,zipfile,sys,hashlib
import numpy as np,pandas as pd
from scipy.special import logit,expit
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
from sklearn.linear_model import LogisticRegression
P=Path(__file__).resolve().parent; R=P.parent;sys.path.insert(0,str(R/'phase11'))
from phase11_correct import read_table,score
w1=zipfile.ZipFile(R/'NGA_2010_GHSP-W1_v03_M_CSV.zip');b=zipfile.ZipFile(R/'files/GHSP_W2_W3_bundle.zip');w2=zipfile.ZipFile(io.BytesIO(b.read(next(n for n in b.namelist() if 'W2' in n))))
keys=['hhid','indiv']
def raw(z,n):
 f=[x for x in z.namelist() if x.lower().endswith('/household/'+n) or x.lower()==n];assert len(f)==1,(n,f);return pd.read_csv(z.open(f[0]),low_memory=False)
def date(d,cols):
 x=d[cols].apply(pd.to_numeric,errors='coerce');x.columns=['day','month','year'];return pd.to_datetime(x,errors='coerce')
def roster(z,w,visit):
 d=raw(z,f'sect1_{visit}w{w}.csv');assert not d.duplicated(keys).any();tag=f'w{w}'+('ph' if visit=='harvest' else 'pp')
 prefix='s1q6' if visit=='harvest' else 's1q5' if w==1 else 's1q7';dob=date(d,[prefix+'_day',prefix+'_month',prefix+'_year']);sex=d.s1q2;age=d.s1q6 if w==2 and visit=='planting' else d.s1q4
 if w==1 and visit=='harvest':
  dob=dob.where(d.s1q16.ne(2),date(d,['s1q18a','s1q18b','s1q18c']));age=age.where(d.s1q16.ne(2),d.s1q17);sex=sex.where(d.s1q14.ne(2),d.s1q15)
 c=raw(z,f'secta_{visit}w{w}.csv');assert c.hhid.is_unique;c=c.assign(interview=date(c,['saq13d','saq13m','saq13y']))[['hhid','interview']]
 q=d[keys].assign(dob=dob,sex=sex,age=age,present=True).merge(c,on='hhid',how='left',validate='many_to_one');return q.rename(columns={c:tag+'_'+c for c in q if c not in keys})
def meas(z,w):
 d=raw(z,f'sect4a_harvestw{w}.csv');assert not d.duplicated(keys).any();q=d[keys+['zone','state','ea','s4aq51','s4aq52','s4aq53','s4aq54']].copy();return q.rename(columns={c:f'w{w}_'+c for c in q if c not in keys})
a=meas(w1,1);b=meas(w2,2);print('measurement rows',len(a),len(b));print('W1 status',a.w1_s4aq54.value_counts().to_dict(),'W2',b.w2_s4aq54.value_counts().to_dict());d=a.merge(b,on=keys,validate='one_to_one');flow=[('Matched health-module keys',len(d))]
for w in [1,2]:
 d=d[d[f'w{w}_s4aq54'].eq(1)&d[f'w{w}_s4aq52'].gt(0)&d[f'w{w}_s4aq53'].gt(0)];flow.append((f'W{w} measured positive weight and height',len(d)))
for w in [1,2]:
 d=d[d[f'w{w}_s4aq51'].eq(1)];flow.append((f'W{w} reported age eligible',len(d)))
for z,w in [(w1,1),(w2,2)]:
 for v in ['planting','harvest']:d=d.merge(roster(z,w,v),on=keys,how='left',validate='one_to_one')
p=raw(w2,'ptrack.csv');d=d.merge(p[keys+['pstatus_w1v1','pstatus_w1v2','pstatus_w2v1','pstatus_w2v2','sex']],on=keys,how='left',validate='one_to_one');d=d[d.pstatus_w1v2.eq(1)&d.pstatus_w2v2.eq(1)&d.w1ph_present.eq(True)&d.w2ph_present.eq(True)].copy();flow.append(('Both PH rosters and PTrack interviewed',len(d)))
V=['w1ph','w1pp','w2pp','w2ph']; out=[]
for rr in d.to_dict('records'):
 dates={v:rr[v+'_dob'] for v in V if pd.notna(rr[v+'_dob'])};checks=[];presence=[]
 def status(v):return rr['pstatus_w'+v[1]+'v'+('1' if v.endswith('pp') else '2')]
 for v in V:
  t=rr[v+'_interview'];y=rr[v+'_age']
  if status(v)==1 and rr[v+'_present']==True and pd.notna(t):
   presence.append(t)
   if pd.notna(y) and 0<=y<=120:checks.append((t,y))
 t1=rr['w1ph_interview'];t2=rr['w2ph_interview'];earliest=min(presence) if presence else pd.NaT
 sx=[rr[v+'_sex'] for v in V if status(v)==1 and rr[v+'_sex'] in (1,2)];sx+=[rr['sex']] if rr['sex'] in (1,2) else []
 sex=sx[0] if sx and len(set(sx))==1 and rr['w1ph_sex'] in (1,2) and rr['w2ph_sex'] in (1,2) else np.nan
 dates={v:x for v,x in dates.items() if status(v)==1 and x<=earliest};evidence=[]
 for x in set(dates.values()):
  near=sum(abs((y-x).days)<=1 for y in dates.values());exact=sum(y==x for y in dates.values());age=sum(t>=x and t.year-x.year-((t.month,t.day)<(x.month,x.day))==y for t,y in checks);evidence.append((x,near,exact,age))
 def choose(q):
  if not q or (max(x[0] for x in q)-min(x[0] for x in q)).days>1:return pd.NaT
  return sorted(q,key=lambda x:(-x[3],-x[1],-x[2],next(i for i,v in enumerate(V) if dates.get(v)==x[0])))[0][0]
 near=choose([x for x in evidence if x[1]>=2 and x[3]>=2]);strict=choose([x for x in evidence if x[2]>=2 and x[3]>=3 and x[3]==len(checks)]);anchor=dates.get('w1ph',dates.get('w1pp',pd.NaT))
 for sc,x in [('near',near),('strict',strict),('baseline_anchor',anchor)]:
  a1=(t1-x).days if pd.notna(x) and pd.notna(t1) else np.nan;a2=(t2-x).days if pd.notna(x) and pd.notna(t2) else np.nan
  months=lambda t,x:(t.year-x.year)*12+t.month-x.month-(t.day<x.day)
  eligible=pd.notna(sex) and pd.notna(a1) and pd.notna(a2) and 0<=a1<a2<=1856 and 0<=months(t1,x)<60 and 0<=months(t2,x)<60
  out.append(dict(hhid=rr['hhid'],indiv=rr['indiv'],scenario=sc,dob=x,sex=sex,age_days_w1=a1,age_days_w2=a2,eligible=eligible,zone=rr['w1_zone'],state=rr['w1_state'],ea=rr['w1_ea'],zone_w2=rr['w2_zone'],height_w1=rr['w1_s4aq53'],height_w2=rr['w2_s4aq53'],weight_w1=rr['w1_s4aq52'],weight_w2=rr['w2_s4aq52']))
o=pd.DataFrame(out);pd.DataFrame(flow,columns=['step','n']).to_csv(P/'cohort_flow.csv',index=False);print(pd.DataFrame(flow));print(o.groupby('scenario').agg(n=('hhid','size'),dob=('dob','count'),sex=('sex','count'),eligible=('eligible','sum')))
z=zipfile.ZipFile(R/'GHS_Phase11_Results.zip');tables={};manifest=pd.read_csv(z.open('GHS_Phase11_WHO_Reference_Manifest.csv'))
for r in manifest.itertuples():
 bb=z.read(f'WHO_daily_tables/{r.indicator}_{r.sex}.xlsx');assert hashlib.sha256(bb).hexdigest()==r.sha256;tables[r.indicator,r.sex]=read_table(io.BytesIO(bb))
for ind,measure,lo,hi in [('haz','height',-6,6),('waz','weight',-6,5)]:
 for w in [1,2]:
  def calc(r):
   t=tables[ind,int(r.sex)].loc[int(r[f'age_days_w{w}'])];return score(r[f'{measure}_w{w}'],t.L,t.M,t.S,ind)
  vals=o.loc[o.eligible].apply(calc,axis=1);o[f'{ind}_w{w}']=vals.where(vals.between(lo,hi))
 o[ind+'_at_risk']=o[f'{ind}_w1'].ge(-2)&o[f'{ind}_w2'].notna();o[ind+'_incident']=o[f'{ind}_w2'].lt(-2).astype(float).where(o[ind+'_at_risk'])
dev=pd.read_csv(z.open('GHS_Phase11_Primary_Outcome_Labels.csv'));dev=dev[dev.haz_at_risk];assert len(dev)==496
p2=pd.read_csv(zipfile.ZipFile(R/'GHS_Phase11_Execution_Package.zip').open('GHS_Phase11_Baseline_Source_Extract.csv'));dev=dev.merge(p2[keys+['state','ea']],on=keys,validate='one_to_one');devkeys=set(map(tuple,dev[keys].to_numpy()));allhh=set(p2.hhid);deva=set(zip(dev.state,dev.ea));o['development_child_overlap']=[(h,i) in devkeys for h,i in zip(o.hhid,o.indiv)];o['development_household_overlap']=o.hhid.isin(dev.hhid);o['development_ea_overlap']=[(s,e) in deva for s,e in zip(o.state,o.ea)];o['any_prepared_household_overlap']=o.hhid.isin(allhh);fr=pd.read_csv(R/'phase14/frozen_region_model.csv');o['predicted_risk']=o.zone.map(fr.set_index('zone').predicted_risk);o['followup_years']=(o.age_days_w2-o.age_days_w1)/365.25;o['height_change']=o.height_w2-o.height_w1;o.to_csv(P/'validation_ledger.csv',index=False)
rows=[];zone=[];boots=[]
for sc,a in o.groupby('scenario'):
 for ind in ['haz','waz']:
  for subset,m in [('all',pd.Series(True,index=a.index)),('person_disjoint',~a.development_child_overlap),('household_disjoint',~a.development_household_overlap),('ea_disjoint',~a.development_household_overlap&~a.development_ea_overlap),('all_prepared_households_disjoint',~a.any_prepared_household_overlap),('household_disjoint_no_height_loss',~a.development_household_overlap&a.height_change.ge(-2))]:
   t=a[m&a[ind+'_at_risk']].copy();y=t[ind+'_incident'].astype(int);p=t.predicted_risk;row=dict(scenario=sc,outcome=ind,subset=subset,n=len(t),events=int(y.sum()),households=t.hhid.nunique(),state_ea=t[['state','ea']].drop_duplicates().shape[0],incidence=y.mean(),followup_years=t.followup_years.mean(),mean_predicted=p.mean() if ind=='haz' else np.nan)
   if ind=='haz' and y.nunique()==2 and p.notna().all():
    lp=logit(p);row.update(auroc=roc_auc_score(y,p),ap=average_precision_score(y,p),brier=brier_score_loss(y,p),logloss=log_loss(y,p),calibration_intercept=brentq(lambda k:expit(lp+k).mean()-y.mean(),-30,30),calibration_slope=LogisticRegression(C=1e8).fit(lp.to_numpy().reshape(-1,1),y).coef_[0,0],brier_constant_dev=brier_score_loss(y,np.repeat(147/496,len(y))))
    if sc=='near' and subset=='household_disjoint':
     rng=np.random.default_rng(2026);groups=list(t.groupby(['state','ea']).indices.values());yy=y.to_numpy();pp=p.to_numpy()
     for i in range(1000):
      ix=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]);yt=yy[ix];pt=pp[ix]
      if len(set(yt))==2:boots.append(dict(auroc=roc_auc_score(yt,pt),brier=brier_score_loss(yt,pt),incidence=yt.mean()))
   rows.append(row)
   if ind=='haz' and subset=='household_disjoint':
    for zz,tt in t.groupby('zone'):zone.append(dict(scenario=sc,zone=zz,n=len(tt),events=int(tt.haz_incident.sum()),observed=tt.haz_incident.mean(),predicted=tt.predicted_risk.mean()))
res=pd.DataFrame(rows);res.to_csv(P/'validation_metrics.csv',index=False);pd.DataFrame(zone).to_csv(P/'zone_calibration.csv',index=False);pd.DataFrame(boots).to_csv(P/'bootstrap.csv',index=False);print(res.to_string(index=False));print('bootstrap',pd.DataFrame(boots).quantile([.025,.975]).to_string())
