"""Patch only the WHO2006 age gap, preserving all other Phase10 scores.
Run in Colab with internet. Official daily tables must pass validation before outputs.
"""
from pathlib import Path
import hashlib, io, json, re, zipfile
import numpy as np
import pandas as pd
import requests
P=Path(__file__).resolve().parent
BASE='https://cdn.who.int/media/docs/default-source/child-growth/child-growth-standards/indicators/'
URLS={(i,s):BASE+path+f'{prefix}-{sex}-zscore-expanded-tables.xlsx' for i,path,prefix in [('haz','length-height-for-age/expandable-tables/','lhfa'),('waz','weight-for-age/expanded-tables/','wfa')] for s,sex in [(1,'boys'),(2,'girls')]}

def read_table(path):
    # Look for the actual LMS header, then select the column containing age in days.
    book=pd.ExcelFile(path,engine='openpyxl'); candidates=[]
    for sheet in book.sheet_names:
        raw=pd.read_excel(book,sheet_name=sheet,header=None)
        for row in range(min(30,len(raw))):
            labels=[re.sub(r'[^a-z0-9]','',str(v).lower()) for v in raw.iloc[row]]
            if not all(x in labels for x in ['l','m','s']): continue
            vals=raw.iloc[row+1:].copy(); vals.columns=range(vals.shape[1]); lms=[labels.index(x) for x in ['l','m','s']]
            for j,label in enumerate(labels):
                if j in lms: continue
                day=pd.to_numeric(vals[j],errors='coerce'); mask=day.between(0,1856)&day.eq(np.floor(day))
                t=vals.loc[mask,lms].apply(pd.to_numeric,errors='coerce'); t.columns=['L','M','S']; t['day']=day[mask].astype(int).values;t=t.dropna()
                if t.day.is_unique and set(range(1857)).issubset(t.day) and (t[['M','S']]>0).all().all():
                    candidates.append(t.set_index('day').sort_index().loc[0:1856])
    if len(candidates)!=1: raise ValueError(f'{path.name}: expected one complete daily LMS table, found {len(candidates)}. Inspect headers; do not guess.')
    return candidates[0]

def score(y,L,M,S,ind):
    if not(np.isfinite(y) and y>0): return np.nan
    z=np.log(y/M)/S if abs(L)<1e-12 else np.expm1(L*np.log(y/M))/(L*S)
    if ind=='waz' and abs(z)>3:
        def q(k): return M*np.exp(S*k) if abs(L)<1e-12 else M*(1+L*S*k)**(1/L)
        if z>3: z=3+(y-q(3))/(q(3)-q(2))
        else: z=-3+(y-q(-3))/(q(-2)-q(-3))
    return round(float(z),2)

def main():
    refdir=P/'WHO_daily_tables';refdir.mkdir(exist_ok=True)
    tables={};manifest=[]
    for (ind,sex),url in URLS.items():
        path=refdir/f'{ind}_{sex}.xlsx'
        if not path.exists():
            r=requests.get(url,timeout=60);r.raise_for_status();path.write_bytes(r.content)
        tables[ind,sex]=read_table(path)
        manifest.append(dict(indicator=ind,sex=sex,url=url,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(tables[ind,sex])))
    pd.DataFrame(manifest).to_csv(P/'GHS_Phase11_WHO_Reference_Manifest.csv',index=False)
    d=pd.read_csv(P/'GHS_Phase10_Zscores.csv'); assert len(d)==2688 and not d.duplicated(['hhid','indiv','scenario']).any()
    def compute(row,ind,w):
        age=int(row[f'age_days_w{w}']); sex=int(row.sex); y=row[f'{"height" if ind=="haz" else "weight"}_source_w{w}']; l,m,s=tables[ind,sex].loc[age,['L','M','S']]
        return score(y,l,m,s,ind)
    # Verify the table-based implementation against existing WHO2006 package scores
    # for all valid age-appropriate scores, before touching any missing value.
    checks=[]
    for ind in ['haz','waz']:
        for w in [2,3]:
            use=d[f'age_days_w{w}'].between(731,1826)&d[f'{ind}_w{w}'].notna()
            old=d.loc[use,f'{ind}_w{w}']; new=d.loc[use].apply(lambda r:compute(r,ind,w),axis=1)
            delta=(old-new).abs(); checks.append(dict(indicator=ind,wave=w,n=len(old),max_abs_diff=delta.max(),mean_abs_diff=delta.mean(),classification_disagreements=int(((old<-2)!=(new<-2)).sum())))
            assert len(delta)>0 and delta.max()<=0.021, f'LMS benchmark failed: {ind} W{w}; inspect before using.'
    pd.DataFrame(checks).to_csv(P/'GHS_Phase11_LMS_Validation.csv',index=False)
    print(pd.DataFrame(checks).to_string(index=False))
    gap=d.age_days_w3.between(1827,1856);assert gap.sum()==79 and d.loc[gap,['haz_w3','waz_w3']].isna().all().all()
    d['who_gap_patched']=gap
    for ind in ['haz','waz']:
        new=d.loc[gap].apply(lambda r:compute(r,ind,3),axis=1)
        flag=~new.between(-6,6 if ind=='haz' else 5)
        d.loc[gap,f'{ind}_flag_w3']=flag.astype(int); d.loc[gap,f'{ind}_w3']=new.where(~flag)
        if ind=='haz': d.loc[gap,'haz_standing_w3']=new.where(~flag)
    results=[]
    for s,a in d.groupby('scenario',sort=False):
        for mode in ['standard','standing_assumption','exclude_height_loss_gt2cm']:
            b=a if mode!='exclude_height_loss_gt2cm' else a.loc[a.height_decrease>=-2]
            for ind in ['haz','waz']:
                prefix='haz_standing' if ind=='haz' and mode=='standing_assumption' else ind
                x=b[f'{prefix}_w2'];y=b[f'{prefix}_w3'];pair=x.notna()&y.notna();risk=pair&x.ge(-2);event=risk&y.lt(-2)
                results.append(dict(scenario=s,mode=mode,outcome=ind,N=len(b),valid_pairs=int(pair.sum()),baseline_cases=int((pair&x.lt(-2)).sum()),at_risk=int(risk.sum()),incident=int(event.sum()),incidence_pct=100*event.sum()/risk.sum() if risk.any() else np.nan))
    for ind in ['haz','waz']:
        pair=d[f'{ind}_w2'].notna()&d[f'{ind}_w3'].notna();risk=pair&d[f'{ind}_w2'].ge(-2)
        d[f'{ind}_at_risk']=risk;d[f'{ind}_incident']=d[f'{ind}_w3'].lt(-2).astype(float).where(risk)
    d.to_csv(P/'GHS_Phase11_Corrected_Zscores.csv',index=False)
    pd.DataFrame(results).to_csv(P/'GHS_Phase11_Incidence_Summary.csv',index=False)
    d.loc[gap].to_csv(P/'GHS_Phase11_Gap_Records_Corrected.csv',index=False)
    pred=pd.read_csv(P/'GHS_Phase11_Baseline_Source_Extract.csv'); assert not pred.duplicated(['hhid','indiv']).any()
    # Keep separate feature/outcome files. No follow-up variables in feature file.
    primary=d[d.scenario.eq('near')];outcome_cols=['hhid','indiv','haz_at_risk','haz_incident','waz_at_risk','waz_incident']
    primary[outcome_cols].to_csv(P/'GHS_Phase11_Primary_Outcome_Labels.csv',index=False)
    print(pd.DataFrame(results).to_string(index=False))
    files=['GHS_Phase11_Corrected_Zscores.csv','GHS_Phase11_Incidence_Summary.csv','GHS_Phase11_Gap_Records_Corrected.csv','GHS_Phase11_LMS_Validation.csv','GHS_Phase11_WHO_Reference_Manifest.csv','GHS_Phase11_Primary_Outcome_Labels.csv']
    with zipfile.ZipFile(P/'GHS_Phase11_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(P/f,f)
        for f in refdir.glob('*.xlsx'):z.write(f,'WHO_daily_tables/'+f.name)
    print('Results:',P/'GHS_Phase11_Results.zip')
if __name__=='__main__':main()
