from pathlib import Path
import zipfile,io,hashlib,sys
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'phase11'))
from phase11_correct import read_table,score
keys=['hhid','indiv'];bundle=zipfile.ZipFile(R/'files/GHSP_W2_W3_bundle.zip');Z={w:zipfile.ZipFile(io.BytesIO(bundle.read(next(n for n in bundle.namelist() if f'W{w}' in n)))) for w in (2,3)};Z[1]=zipfile.ZipFile(R/'NGA_2010_GHSP-W1_v03_M_CSV.zip')
def raw(w,n):
 z=Z[w];f=[x for x in z.namelist() if x.lower().endswith('/household/'+n) or x.lower()==n];assert len(f)==1,(w,n,f);return pd.read_csv(z.open(f[0]),low_memory=False,encoding="latin1")
def date(d,cols):
 x=d[cols].apply(pd.to_numeric,errors='coerce');x.columns=['day','month','year'];return pd.to_datetime(x,errors='coerce')
def roster(w,visit):
 d=raw(w,f'sect1_{visit}w{w}.csv');assert not d.duplicated(keys).any();tag=f'w{w}'+('ph' if visit=='harvest' else 'pp');prefix='s1q6' if visit=='harvest' else 's1q7';dob=date(d,[prefix+'_day',prefix+'_month',prefix+'_year']);age=d.s1q4 if visit=='harvest' else d.s1q6
 c=raw(w,f'secta_{visit}w{w}.csv');assert c.hhid.is_unique;c=c.assign(interview=date(c,['saq13d','saq13m','saq13y']))[['hhid','interview']]
 q=d[keys].assign(dob=dob,sex=d.s1q2,age=age,present=True).merge(c,on='hhid',how='left',validate='many_to_one');return q.rename(columns={c:tag+'_'+c for c in q if c not in keys})
def meas(w):
 d=raw(w,f'sect4a_harvestw{w}.csv');assert not d.duplicated(keys).any();q=d[keys+['zone','state','ea','s4aq51','s4aq52','s4aq53','s4aq54']].copy();return q.rename(columns={c:f'w{w}_'+c for c in q if c not in keys})
a=meas(2);b=meas(3);d=a.merge(b,on=keys,validate='one_to_one');flow=[('Matched raw health-module keys',len(d))]
for w in (2,3):
 d=d[d[f'w{w}_s4aq54'].eq(1)&d[f'w{w}_s4aq52'].gt(0)&d[f'w{w}_s4aq53'].gt(0)];flow.append((f'W{w} measured positive weight and height',len(d)))
for w in (2,3):
 d=d[d[f'w{w}_s4aq51'].eq(1)];flow.append((f'W{w} reported age eligible',len(d)))
assert len(d)==1886
for w in (2,3):
 for v in ('planting','harvest'):d=d.merge(roster(w,v),on=keys,how='left',validate='one_to_one')
p=raw(3,'ptrack.csv');assert not p.duplicated(keys).any();p2=raw(2,'ptrack.csv');assert not p2.duplicated(keys).any()
d=d.merge(p[keys+['pstatus_w1v2','pstatus_w2v1','pstatus_w2v2','pstatus_w3v1','pstatus_w3v2','sex']].rename(columns={'sex':'ptrack3sex'}),on=keys,how='left',validate='one_to_one').merge(p2[keys+['sex']].rename(columns={'sex':'ptrack2sex'}),on=keys,how='left',validate='one_to_one')
d=d[d.pstatus_w2v2.eq(1)&d.pstatus_w3v2.eq(1)&d.w2ph_present.eq(True)&d.w3ph_present.eq(True)].copy();flow.append(('Both PH rosters and PTrack interviewed',len(d)))
w1=raw(1,'sect1_harvestw1.csv');wc=raw(1,'secta_harvestw1.csv');assert not w1.duplicated(keys).any() and wc.hhid.is_unique;w1=w1[keys].merge(wc[['hhid']].assign(w1_interview=date(wc,['saq13d','saq13m','saq13y'])),on='hhid',how='left',validate='many_to_one');d=d.merge(w1.assign(w1_present=True),on=keys,how='left',validate='one_to_one')
V=['w2ph','w2pp','w3pp','w3ph'];out=[]
for rr in d.to_dict('records'):
 dates={v:rr[v+'_dob'] for v in V if pd.notna(rr[v+'_dob'])};checks=[];presence=[]
 def status(v):return rr['pstatus_w'+v[1]+'v'+('1' if v.endswith('pp') else '2')]
 for v in V:
  t=rr[v+'_interview'];y=rr[v+'_age']
  if status(v)==1 and rr[v+'_present']==True and pd.notna(t):
   presence.append(t)
   if pd.notna(y) and 0<=y<=120:checks.append((t,y))
 if rr['pstatus_w1v2']==1 and rr['w1_present']==True and pd.notna(rr['w1_interview']):presence.append(rr['w1_interview'])
 t2=rr['w2ph_interview'];t3=rr['w3ph_interview'];earliest=min(presence) if presence else pd.NaT
 sx=[rr[v+'_sex'] for v in V if status(v)==1 and rr[v+'_sex'] in (1,2)];sx+=[rr[k] for k in ['ptrack2sex','ptrack3sex'] if rr[k] in (1,2)]
 sex=sx[0] if sx and len(set(sx))==1 and rr['w2ph_sex'] in (1,2) and rr['w3ph_sex'] in (1,2) else np.nan
 dates={v:x for v,x in dates.items() if status(v)==1 and x<=earliest};evidence=[]
 for x in set(dates.values()):
  near=sum(abs((y-x).days)<=1 for y in dates.values());exact=sum(y==x for y in dates.values());age=sum(t>=x and t.year-x.year-((t.month,t.day)<(x.month,x.day))==y for t,y in checks);evidence.append((x,near,exact,age))
 def choose(q):
  if not q or (max(x[0] for x in q)-min(x[0] for x in q)).days>1:return pd.NaT
  return sorted(q,key=lambda x:(-x[3],-x[1],-x[2],next(i for i,v in enumerate(V) if dates.get(v)==x[0])))[0][0]
 near=choose([x for x in evidence if x[1]>=2 and x[3]>=2]);strict=choose([x for x in evidence if x[2]>=2 and x[3]>=3 and x[3]==len(checks)]);anchor=dates.get('w2ph',pd.NaT)
 for sc,x in [('near',near),('strict',strict),('baseline_anchor',anchor)]:
  a2=(t2-x).days if pd.notna(x) and pd.notna(t2) else np.nan;a3=(t3-x).days if pd.notna(x) and pd.notna(t3) else np.nan
  months=lambda t,x:(t.year-x.year)*12+t.month-x.month-(t.day<x.day)
  eligible=pd.notna(sex) and pd.notna(a2) and pd.notna(a3) and 0<=a2<a3 and 0<=months(t2,x)<60 and 0<=months(t3,x)<84
  out.append(dict(hhid=rr['hhid'],indiv=rr['indiv'],scenario=sc,dob=x,sex=sex,age_days_w2=a2,age_days_w3=a3,eligible=eligible,zone=rr['w2_zone'],state=rr['w2_state'],ea=rr['w2_ea'],height_w2=rr['w2_s4aq53'],height_w3=rr['w3_s4aq53'],weight_w2=rr['w2_s4aq52'],weight_w3=rr['w3_s4aq52']))
o=pd.DataFrame(out);old=pd.read_csv(R/'GHS_Phase9_Adjudication.csv');oldkeys=set(map(tuple,old[keys].to_numpy()));o['in_original_extract']=[(h,i) in oldkeys for h,i in zip(o.hhid,o.indiv)];o['height_change']=o.height_w3-o.height_w2;o['followup_years']=(o.age_days_w3-o.age_days_w2)/365.25
pd.DataFrame(flow,columns=['step','n']).to_csv(P/'cohort_flow.csv',index=False);print(pd.DataFrame(flow));print(o.groupby(['scenario','in_original_extract']).agg(n=('hhid','size'),dob=('dob','count'),sex=('sex','count'),eligible=('eligible','sum')))
z=zipfile.ZipFile(R/'GHS_Phase11_Results.zip');tables={};manifest=pd.read_csv(z.open('GHS_Phase11_WHO_Reference_Manifest.csv'))
for r in manifest.itertuples():
 bb=z.read(f'WHO_daily_tables/{r.indicator}_{r.sex}.xlsx');assert hashlib.sha256(bb).hexdigest()==r.sha256;tables[r.indicator,r.sex]=read_table(io.BytesIO(bb))
older=pd.read_csv(P/'who2007_lms_61_84.csv').set_index(['indicator','sex','month'])
def calc(age,sex,y,ind):
 if pd.isna(age) or pd.isna(sex) or pd.isna(y) or age<0 or age>=85*30.4375:return np.nan
 t=tables[ind,int(sex)].loc[int(age)] if age<=1856 else older.loc[ind,int(sex),int(age//30.4375)];return score(y,t.L,t.M,t.S,ind)
for ind,measure,lo,hi in [('haz','height',-6,6),('waz','weight',-6,5)]:
 for w in (2,3):
  vals=o.loc[o.eligible].apply(lambda r:calc(r[f'age_days_w{w}'],r.sex,r[f'{measure}_w{w}'],ind),axis=1);o[f'{ind}_w{w}']=vals.where(vals.between(lo,hi))
 o[ind+'_at_risk']=o[f'{ind}_w2'].ge(-2)&o[f'{ind}_w3'].notna();o[ind+'_incident']=o[f'{ind}_w3'].lt(-2).astype(float).where(o[ind+'_at_risk'])
o.to_csv(P/'raw_rebuilt_outcomes.csv',index=False);rows=[]
for sc,t in o.groupby('scenario'):
 for label,sub in [('all',t),('previous_extract',t[t.in_original_extract]),('newly_included',t[~t.in_original_extract]),('no_height_loss_gt2cm',t[t.height_change.ge(-2)])]:
  for ind in ('haz','waz'):
   at=sub[sub[ind+'_at_risk']];rows.append(dict(scenario=sc,subset=label,outcome=ind,eligible=int(sub.eligible.sum()),valid_pairs=int((sub[f'{ind}_w2'].notna()&sub[f'{ind}_w3'].notna()).sum()),n=len(at),events=int(at[ind+'_incident'].sum()),incidence=at[ind+'_incident'].mean(),followup_years=at.followup_years.mean()))
inc=pd.DataFrame(rows);inc.to_csv(P/'incidence.csv',index=False);print(inc.to_string(index=False))
# Baseline-only source covariates; do not use adjudicated sex/age as model predictors.
r=raw(2,'sect1_harvestw2.csv');h=raw(2,'sect8_harvestw2.csv');f=raw(2,'sect12_harvestw2.csv');p=d[keys+['w2ph_interview','w2_s4aq52','w2_s4aq53']].merge(r[keys+['state','ea','zone','sector','s1q2','s1q6_day','s1q6_month','s1q6_year']],on=keys,validate='one_to_one').merge(h[['hhid','s8q17']],on='hhid',how='left',validate='many_to_one').merge(f[['hhid','s12q1a','s12q1d','s12q1g']],on='hhid',how='left',validate='many_to_one')
p['w2_baseline_age_days']=(p.w2ph_interview-date(p,['s1q6_day','s1q6_month','s1q6_year'])).dt.days;p['w2_baseline_age_days']=p.w2_baseline_age_days.where(p.w2_baseline_age_days.between(0,1826));p['w2_sex']=p.s1q2.where(p.s1q2.isin([1,2]));p['urban']=p.sector.map({1:1,2:0});p['electricity_code']=p.s8q17.where(p.s8q17.isin([1,2]));p['weight_source_w2']=p.w2_s4aq52;p['height_source_w2']=p.w2_s4aq53
for col,n in [('s12q1a','days_less_preferred_food'),('s12q1d','days_reduced_meals'),('s12q1g','days_no_food')]:p[n]=p[col].where(p[col].between(0,7))
for ind,m in [('haz','height'),('waz','weight')]:
 p['baseline_'+ind]=p.apply(lambda r:calc(r.w2_baseline_age_days,r.w2_sex,r[m+'_source_w2'],ind),axis=1);p['baseline_'+ind]=p['baseline_'+ind].where(p['baseline_'+ind].between(-6,6 if ind=='haz' else 5))
p['state_ea']=p.state.astype(str)+'_'+p.ea.astype(str);p.to_csv(P/'baseline_predictors.csv',index=False)
