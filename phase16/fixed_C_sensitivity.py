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

rows=[];oof=[]
for sc in ['near_operational','near_no_height_loss']:
 c=d[d.scenario.eq('near')&d.eligible].copy()
 if sc=='near_operational':
  b=c[c.baseline_haz.ge(-2)&c.haz_w3.notna()].copy();b['y']=b.haz_w3.lt(-2).astype(int)
 else:
  b=c[c.haz_at_risk&c.height_change.ge(-2)].copy();b['y']=b.haz_incident.astype(int)
 b=b.reset_index(drop=True);y=b.y;g=b.state_ea;folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=2026).split(b,y,g))
 for name in ['zone_only','context','zscore_context']:
  pp=np.empty(len(b));fold=np.empty(len(b),int)
  for i,(tr,te) in enumerate(folds):
   assert not set(g.iloc[tr])&set(g.iloc[te]);pipe,_=model(name);pipe.set_params(logisticregression__C=1);pipe.fit(b[sets[name]].iloc[tr],y.iloc[tr]);pp[te]=pipe.predict_proba(b[sets[name]].iloc[te])[:,1];fold[te]=i+1
  rows.append(dict(scenario=sc,outcome='haz',model=name,n=len(b),events=int(y.sum()),households=b.hhid.nunique(),groups=g.nunique(),**metrics(y,pp)));oof.append(b[K+['zone','state_ea','y']].assign(scenario=sc,outcome='haz',model=name,fold=fold,p=pp))
pd.DataFrame(rows).to_csv(P/'fixed_C_sensitivity_metrics.csv',index=False);pd.concat(oof).to_csv(P/'fixed_C_sensitivity_oof.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
