from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logit,expit
from scipy.optimize import brentq
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold,GridSearchCV
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
P=Path(__file__).resolve().parent;R=P.parent;K=['hhid','indiv']
a=pd.read_csv(P/'raw_rebuilt_outcomes.csv');p=pd.read_csv(P/'baseline_predictors.csv');assert not a.duplicated(K+['scenario']).any() and not p.duplicated(K).any()
d=a.merge(p,on=K,validate='many_to_one',suffixes=('','_baseline'));assert (d.zone==d.zone_baseline).all() and (d.state==d.state_baseline).all() and (d.ea==d.ea_baseline).all();assert d.groupby('hhid').state_ea.nunique().max()==1
base=['w2_baseline_age_days','w2_sex'];raw=base+['weight_source_w2','height_source_w2'];zs=base+['baseline_haz','baseline_waz'];ctx=['zone','urban','electricity_code','days_less_preferred_food','days_reduced_meals','days_no_food'];sets={'zone_only':['zone'],'anthropometry':raw,'zscore':zs,'context':raw+ctx,'context_no_zone':raw+ctx[1:],'zscore_context':zs+ctx,'shallow_rf':zs+ctx}
def model(name):
 cols=sets[name];cat=[c for c in cols if c in ['w2_sex','zone','urban','electricity_code']];num=[c for c in cols if c not in cat];ts=[]
 if num:ts.append(('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num))
 if cat:ts.append(('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),cat))
 if name=='shallow_rf':est=RandomForestClassifier(n_estimators=60,max_features=.7,random_state=2026,n_jobs=1);grid={'randomforestclassifier__max_depth':[2,4],'randomforestclassifier__min_samples_leaf':[10,20]}
 else:est=LogisticRegression(max_iter=2000);grid={'logisticregression__C':[.01,.1,1,10]}
 return make_pipeline(ColumnTransformer(ts),est),grid
def metrics(y,pp):
 y=np.asarray(y);pp=np.asarray(pp);lp=logit(np.clip(pp,1e-6,1-1e-6));cil=brentq(lambda k:expit(lp+k).mean()-y.mean(),-30,30);slope=LogisticRegression(C=1e8,max_iter=2000).fit(lp.reshape(-1,1),y).coef_[0,0] if np.ptp(lp)>1e-10 else np.nan
 return dict(auroc=roc_auc_score(y,pp),ap=average_precision_score(y,pp),brier=brier_score_loss(y,pp),logloss=log_loss(y,pp),mean_predicted=pp.mean(),calibration_intercept=cil,calibration_slope=slope)


b=d[d.scenario.eq('near')&d.haz_at_risk].copy();y=b.haz_incident.astype(int);pipe,grid=model('zone_only');gs=GridSearchCV(pipe,grid,cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=2026),scoring='neg_log_loss',error_score='raise',n_jobs=1).fit(b[['zone']],y,groups=b.state_ea);fr=pd.DataFrame({'zone':sorted(b.zone.unique())});fr['predicted_risk']=gs.predict_proba(fr)[:,1];fr['C']=gs.best_params_['logisticregression__C'];fr.to_csv(P/'frozen_region_model.csv',index=False)
v=pd.read_csv(R/'phase15/validation_ledger.csv');devkeys=set(map(tuple,b[K].to_numpy()));devea=set(b.state_ea);v['dev_person']=[(h,i) in devkeys for h,i in zip(v.hhid,v.indiv)];v['dev_household']=v.hhid.isin(b.hhid);v['dev_ea']=(v.state.astype(str)+'_'+v.ea.astype(str)).isin(devea);v['dev_any_candidate_household']=v.hhid.isin(p.hhid);v['prediction']=v.zone.map(fr.set_index('zone').predicted_risk);v.to_csv(P/'earlier_period_predictions.csv',index=False);out=[];vb=[]
for sc,c in v.groupby('scenario'):
 for sub,m in [('all',pd.Series(True,index=c.index)),('person_disjoint',~c.dev_person),('household_disjoint',~c.dev_household),('ea_household_disjoint',~c.dev_household&~c.dev_ea),('all_candidate_households_disjoint',~c.dev_any_candidate_household),('household_disjoint_no_height_loss',~c.dev_household&c.height_change.ge(-2))]:
  t=c[m&c.haz_at_risk].copy();yy=t.haz_incident.astype(int);pp=t.prediction;row=dict(scenario=sc,subset=sub,n=len(t),events=int(yy.sum()),households=t.hhid.nunique(),groups=t[['state','ea']].drop_duplicates().shape[0],incidence=yy.mean(),followup_years=t.followup_years.mean())
  if yy.nunique()==2:
   row.update(metrics(yy,pp));row['brier_constant_development']=brier_score_loss(yy,np.repeat(y.mean(),len(yy)))
   if sc=='near' and sub=='household_disjoint':
    rng=np.random.default_rng(2026);groups=list(t.groupby(['state','ea']).indices.values());yy=yy.to_numpy();pp=pp.to_numpy()
    for i in range(1000):
     ix=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]);yt=yy[ix]
     if len(set(yt))==2:vb.append(dict(auroc=roc_auc_score(yt,pp[ix]),brier=brier_score_loss(yt,pp[ix])))
  out.append(row)
pd.DataFrame(out).to_csv(P/'earlier_period_metrics.csv',index=False);pd.DataFrame(vb).quantile([.025,.975]).to_csv(P/'earlier_period_intervals.csv');print(pd.DataFrame(out).to_string(index=False))
