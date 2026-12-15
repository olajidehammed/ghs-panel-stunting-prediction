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
rows=[];oofs=[];tunes=[];pairs=[];bt=[]
for sc in ['near','strict','baseline_anchor']:
 for ind in ['haz','waz']:
  if sc!='near' and ind=='waz':continue
  c=d[d.scenario.eq('near' if sc.startswith('near_') else sc)&d.eligible].copy()
  if sc=='near_operational':b=c[c['baseline_'+ind].ge(-2)&c[f'{ind}_w3'].notna()].copy();b['y']=b[f'{ind}_w3'].lt(-2).astype(int)
  else:
   b=c[c[ind+'_at_risk']].copy();b['y']=b[ind+'_incident'].astype(int)
   if sc=='near_no_height_loss':b=b[b.height_change.ge(-2)].copy()
  b=b.reset_index(drop=True);y=b.y;g=b.state_ea;splits=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=2026).split(b,y,g));names=list(sets) if sc=='near' and ind=='haz' else ['zone_only','context','zscore_context'] if sc!='near' else ['zone_only','anthropometry','zscore','context','zscore_context']
  pred={}
  for name in ['null']+names:
   pp=np.empty(len(b));fold=np.empty(len(b),int)
   for i,(tr,te) in enumerate(splits):
    assert not set(g.iloc[tr])&set(g.iloc[te]);fold[te]=i+1
    if name=='null':pp[te]=y.iloc[tr].mean();continue
    pipe,grid=model(name);inner=StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=100+i);gs=GridSearchCV(pipe,grid,cv=inner,scoring='neg_log_loss',error_score='raise',n_jobs=1);gs.fit(b[sets[name]].iloc[tr],y.iloc[tr],groups=g.iloc[tr]);pp[te]=gs.predict_proba(b[sets[name]].iloc[te])[:,1];tunes.append(dict(scenario=sc,outcome=ind,model=name,fold=i+1,params=str(gs.best_params_)))
   pred[name]=pp;rows.append(dict(scenario=sc,outcome=ind,model=name,n=len(b),events=int(y.sum()),households=b.hhid.nunique(),groups=g.nunique(),**metrics(y,pp)));oofs.append(b[K+['zone','state_ea','y']].assign(scenario=sc,outcome=ind,model=name,fold=fold,p=pp))
  if ind=='haz':
   yy=y.to_numpy();rng=np.random.default_rng(2026);groups=list(b.groupby('state_ea').indices.values());v=[]
   for j in range(1000):
    ix=np.concatenate([groups[k] for k in rng.integers(0,len(groups),len(groups))]);yt=yy[ix]
    if len(set(yt))==2:
     rr=roc_auc_score(yt,pred['zone_only'][ix]);cc=roc_auc_score(yt,pred['context'][ix]);v.append([rr,cc,cc-rr,brier_score_loss(yt,pred['context'][ix])-brier_score_loss(yt,pred['zone_only'][ix])]);
   v=np.array(v);est=[roc_auc_score(y,pred['zone_only']),roc_auc_score(y,pred['context']),roc_auc_score(y,pred['context'])-roc_auc_score(y,pred['zone_only']),brier_score_loss(y,pred['context'])-brier_score_loss(y,pred['zone_only'])]
   for j,n in enumerate(['region_auc','context_auc','auc_difference','brier_difference']):bt.append(dict(scenario=sc,metric=n,estimate=est[j],lower=np.quantile(v[:,j],.025),upper=np.quantile(v[:,j],.975)))
   if sc=='near':
    for name in ['context','zscore_context','shallow_rf']:
     q=b[['zone','y']].assign(fold=fold,p=pred[name]);num=den=0
     for _,t in q.groupby(['zone','fold']):
      if t.y.nunique()==2:
       w=int(t.y.sum()*(len(t)-t.y.sum()));num+=w*roc_auc_score(t.y,t.p);den+=w
     pairs.append(dict(model=name,pair_weighted_within_zone_fold_auc=num/den,comparable_pairs=den))
  print(sc,ind,'done',flush=True);pd.DataFrame(rows).to_csv(P/'metrics.csv',index=False);pd.concat(oofs).to_csv(P/'oof.csv',index=False);pd.DataFrame(tunes).to_csv(P/'tuning.csv',index=False);pd.DataFrame(bt).to_csv(P/'bootstrap_intervals.csv',index=False);pd.DataFrame(pairs).to_csv(P/'within_zone.csv',index=False)
