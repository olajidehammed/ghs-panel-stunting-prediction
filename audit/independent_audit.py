from pathlib import Path
import numpy as np,pandas as pd, scipy,sklearn,openpyxl,sys
from scipy.special import expit,logit
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
from sklearn.linear_model import LogisticRegression
P=Path(sys.argv[1]); O=Path(sys.argv[2]); O.mkdir(parents=True,exist_ok=True); A=pd.read_csv(P/'raw_rebuilt_outcomes.csv'); B=pd.read_csv(P/'baseline_predictors.csv'); D=A.merge(B,on=['hhid','indiv'],validate='many_to_one'); V=pd.read_csv(P/'earlier_period_predictions.csv'); M=pd.read_csv(P/'metrics.csv',keep_default_na=False); Q=pd.read_csv(P/'oof.csv',keep_default_na=False); T=pd.read_csv(P/'earlier_period_metrics.csv'); K=['hhid','indiv']; checks=[]
assert not A.duplicated(K+['scenario']).any() and not B.duplicated(K).any()
for data,base,fu in [(A,'w2','w3'),(V,'w1','w2')]:
 for ind in ['haz','waz']:
  x=data[f'{ind}_{base}'];y=data[f'{ind}_{fu}'];risk=x.ge(-2)&y.notna();event=y.lt(-2).astype(float).where(risk);assert risk.equals(data[f'{ind}_at_risk']); assert np.allclose(event,data[f'{ind}_incident'],equal_nan=True);assert data.loc[risk,'eligible'].all()
checks.append('All HAZ/WAZ outcome and risk flags independently rederived in both periods; exact agreement.')
for (sc,ind,model),g in Q.groupby(['scenario','outcome','model']):
 assert not g.duplicated(K).any() and g.p.between(0,1).all();assert g.groupby('state_ea').fold.nunique().max()==1
 orig=A[A.scenario.eq(sc)&A[ind+'_at_risk']][K+[ind+'_incident']]; j=g.merge(orig,on=K,validate='one_to_one');assert len(j)==len(g)==len(orig) and (j.y==j[ind+'_incident']).all();r=M.query('scenario==@sc and outcome==@ind and model==@model').iloc[0]
 for col,val in [('auroc',roc_auc_score(g.y,g.p)),('ap',average_precision_score(g.y,g.p)),('brier',brier_score_loss(g.y,g.p)),('logloss',log_loss(g.y,g.p))]:assert np.isclose(r[col],val,rtol=1e-11,atol=1e-12)
checks.append('All 22 nested-CV model rows independently recalculated from stored predictions; exact to numerical tolerance; no state-EA crosses folds in a model; labels and keys match.')
for sc,g in V.groupby('scenario'):
 for subset,mask in [('all',pd.Series(True,index=g.index)),('person_disjoint',~g.dev_person),('household_disjoint',~g.dev_household),('ea_household_disjoint',~g.dev_household&~g.dev_ea),('all_candidate_households_disjoint',~g.dev_any_candidate_household),('household_disjoint_no_height_loss',~g.dev_household&g.height_change.ge(-2))]:
  t=g[mask&g.haz_at_risk];r=T.query('scenario==@sc and subset==@subset').iloc[0];assert len(t)==r.n and t.haz_incident.sum()==r.events;assert np.isclose(roc_auc_score(t.haz_incident,t.prediction),r.auroc);assert np.isclose(brier_score_loss(t.haz_incident,t.prediction),r.brier)
checks.append('All 18 earlier-period metric rows independently checked for N, events, AUROC and Brier score.')
# conditional cluster bootstrap for calibration and discrimination; explicit independent audit seed
rng=np.random.default_rng(2212026)
def stat(y,p):
 y=np.asarray(y);p=np.asarray(p);lp=logit(np.clip(p,1e-6,1-1e-6));a=brentq(lambda k:expit(lp+k).mean()-y.mean(),-30,30);s=LogisticRegression(C=1e8,max_iter=2000).fit(lp.reshape(-1,1),y).coef_[0,0] if np.ptp(lp)>1e-10 else np.nan
 return [roc_auc_score(y,p),average_precision_score(y,p),brier_score_loss(y,p),a,s]
rows=[]
for ind,models in [('haz',['zone_only','context','shallow_rf']),('waz',['zone_only','zscore','context'])]:
 for name in models:
  g=Q.query('scenario=="near" and outcome==@ind and model==@name').reset_index(drop=True); y=g.y.to_numpy();p=g.p.to_numpy(); groups=list(g.groupby('state_ea').indices.values()); vals=[]
  for i in range(1000):
   ix=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]);
   if np.unique(y[ix]).size==2: vals.append(stat(y[ix],p[ix]))
  for k,n in enumerate(['AUROC','AP','Brier','Calibration intercept','Calibration slope']): rows.append(['development '+ind,name,n,stat(y,p)[k],np.quantile(vals,.025,axis=0)[k],np.quantile(vals,.975,axis=0)[k],len(vals)])
g=V.query('scenario=="near" and haz_at_risk and not dev_household').reset_index(drop=True);y=g.haz_incident.to_numpy();p=g.prediction.to_numpy();groups=list(g.groupby(['state','ea']).indices.values());vals=[]
for i in range(1000):
 ix=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]);
 if np.unique(y[ix]).size==2: vals.append(stat(y[ix],p[ix]))
for k,n in enumerate(['AUROC','AP','Brier','Calibration intercept','Calibration slope']):rows.append(['earlier period','zone_only',n,stat(y,p)[k],np.quantile(vals,.025,axis=0)[k],np.quantile(vals,.975,axis=0)[k],len(vals)])
ci=pd.DataFrame(rows,columns=['population','model','metric','estimate','lower','upper','valid_resamples']);ci.to_csv(O/'audit_conditional_intervals.csv',index=False)
# incidence uncertainty in primary development risk sets
inc=[]
for ind in ['haz','waz']:
 g=D.query('scenario=="near"')[lambda x:x[ind+'_at_risk']].reset_index(drop=True);y=g[ind+'_incident'].to_numpy();groups=list(g.groupby('state_ea').indices.values());vals=[]
 for i in range(1000):
  ix=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]);vals.append(y[ix].mean())
 inc.append([ind,len(y),int(y.sum()),y.mean(),np.quantile(vals,.025),np.quantile(vals,.975)])
pd.DataFrame(inc,columns=['outcome','n','events','proportion','lower','upper']).to_csv(O/'audit_incidence_intervals.csv',index=False)
sel=D.query('scenario=="near"').groupby('zone_x').eligible.agg(['size','sum']);sel['retained_pct']=100*sel['sum']/sel['size'];sel.to_csv(O/'audit_selection_by_zone.csv')
zone=D.query('scenario=="near" and haz_at_risk').groupby('zone_x').haz_incident.agg(['count','sum','mean']);zone.to_csv(O/'audit_stunting_by_zone.csv')
# Riley binary prediction sample-size criteria
pi=217/696; maxr=1-np.exp(2*(pi*np.log(pi)+(1-pi)*np.log(1-pi)));r=[]
for p in [5,14]:
 for cs in [.05,.10,.15]:
  n1=p/((.9-1)*np.log(1-cs/.9));s=cs/(cs+.05*maxr);n2=p/((s-1)*np.log(1-cs/s));n3=1.96**2*pi*(1-pi)/.05**2;r.append([p,cs,*np.ceil([n1,n2,n3,max(n1,n2,n3)]).astype(int)])
ss=pd.DataFrame(r,columns=['parameters','cox_snell_r2','shrinkage','r2_optimism','overall_risk','minimum']);ss.to_csv(O/'audit_sample_size.csv',index=False)
print(ci.to_string(index=False));print(inc);print(ss.to_string(index=False));print('\n'.join(checks));print('Python',sys.version.split()[0],'numpy',np.__version__,'pandas',pd.__version__,'scipy',scipy.__version__,'sklearn',sklearn.__version__,'openpyxl',openpyxl.__version__)
(O/'audit_checks.txt').write_text('\n'.join(checks)+'\nPython '+sys.version.split()[0]+'; NumPy '+np.__version__+'; pandas '+pd.__version__+'; SciPy '+scipy.__version__+'; scikit-learn '+sklearn.__version__+'; openpyxl '+openpyxl.__version__+'\n')
