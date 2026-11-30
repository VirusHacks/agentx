"""Forecast classifiers and calibration. Fit train only; Platt calibration uses separate split."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import brier_score_loss,average_precision_score,roc_auc_score,log_loss
from xgboost import XGBClassifier,XGBRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
TASKS=['future_category','future_colour','future_size','future_brand','future_max_price','future_revision','end_now','candidate_correct']
def mask(task,meta):return meta.candidate.notna().to_numpy() if task=='candidate_correct' else np.ones(len(meta),dtype=bool)
def weights(meta,m):
 sub=meta.loc[m];counts=sub.groupby('id').id.transform('size');return (1/counts).to_numpy()*len(sub)/sub.id.nunique()
def fit_binary(X,y,w):
 return {'logistic':LogisticRegression(C=.5,max_iter=350,random_state=42).fit(X,y,sample_weight=w),'tree':DecisionTreeClassifier(max_depth=5,min_samples_leaf=80,random_state=42).fit(X,y,sample_weight=w),'xgb':XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.08,subsample=.85,colsample_bytree=.85,reg_lambda=4,n_jobs=2,random_state=42,eval_metric='logloss').fit(X,y,sample_weight=w)}
def pred(m,X):return np.clip(m.predict_proba(X)[:,1],1e-6,1-1e-6)
def logits(p):p=np.clip(p,1e-6,1-1e-6);return np.log(p/(1-p)).reshape(-1,1)
def calibrate(p,y,w):return LogisticRegression(C=1e3,max_iter=300).fit(logits(p),y,sample_weight=w) if len(set(y))>1 else None
def apply_cal(m,p):return pred(m,logits(p)) if m is not None else p

def metrics(y,p,w):
 return dict(n=len(y),prevalence=float(np.average(y,weights=w)),brier=brier_score_loss(y,p,sample_weight=w),logloss=log_loss(y,p,labels=[0,1],sample_weight=w),auprc=average_precision_score(y,p,sample_weight=w),auroc=roc_auc_score(y,p,sample_weight=w) if len(set(y))>1 else float('nan'),accuracy=float(np.average((p>=.5)==y,weights=w)))
