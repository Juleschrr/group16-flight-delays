# Victor: AutoGluon vs our 5 models, on exactly the same data
# - same split as data_preparation.ipynb: train = 2023+2024, test = 2025
# - our models re-trained with the same parameters (gradient boosting: best params of the grid search)
# - AutoGluon run twice: medium_quality (fast) and best_quality (bagging + stacking)
# - is the gain real? paired bootstrap on the 2025 flights for the AUC difference vs XGBoost
#
# Output: results_victor/ (results.csv, charts, AutoGluon leaderboard and feature importance)

import os, sys, time, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

OUT = 'results_victor'
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*a):
    print(f'[{(time.time()-T0)/60:5.1f} min]', *a, flush=True)

df = pd.read_parquet('clean_data/jetblue_flights.parquet')
log('data', df.shape)

# ---------- our models (same code as data_preparation.ipynb) ----------
df2 = df.copy()
df2['origin_recent_late'] = df2['origin_recent_late'].fillna(df2['origin_recent_late'].median())
df2['dest_recent_late'] = df2['dest_recent_late'].fillna(df2['dest_recent_late'].median())
X = pd.get_dummies(df2.drop(columns=['ArrDel15', 'Year']),
                   columns=['Month', 'DayOfWeek', 'dep_hour', 'Origin', 'Dest'], drop_first=True)
y = df2['ArrDel15']
X_train, X_test = X[df2['Year'] <= 2024], X[df2['Year'] == 2025]
y_train, y_test = y[df2['Year'] <= 2024], y[df2['Year'] == 2025]
log('train', X_train.shape, 'test', X_test.shape)

preds, fit_times = {}, {}
def run(name, fn):
    t = time.time()
    try:
        preds[name] = fn()
        fit_times[name] = time.time() - t
        log(f'{name}: AUC {roc_auc_score(y_test, preds[name]):.4f} ({fit_times[name]/60:.1f} min)')
    except Exception as e:
        log(f'{name} FAILED: {e!r}')

def logistic():
    s = StandardScaler()
    m = LogisticRegression(max_iter=1000).fit(s.fit_transform(X_train), y_train)
    return m.predict_proba(s.transform(X_test))[:, 1]
def tree():
    m = DecisionTreeClassifier(max_depth=5, min_samples_leaf=500, random_state=42).fit(X_train, y_train)
    return m.predict_proba(X_test)[:, 1]
def forest():
    m = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features=0.3, max_samples=0.5,
                               n_jobs=-1, random_state=42).fit(X_train, y_train)
    return m.predict_proba(X_test)[:, 1]
def gboost():
    s = X_train.sample(200000, random_state=42)
    m = GradientBoostingClassifier(learning_rate=0.1, max_depth=5, n_estimators=200, random_state=42).fit(s, y_train[s.index])
    return m.predict_proba(X_test)[:, 1]
def xgb():
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                      n_jobs=-1, random_state=42).fit(X_train, y_train)
    return m.predict_proba(X_test)[:, 1]

run('Logistic regression', logistic)
run('Decision tree', tree)
run('Random forest', forest)
run('Gradient boosting', gboost)
run('XGBoost', xgb)
pd.DataFrame(preds, index=y_test.index).assign(ArrDel15=y_test).to_parquet(f'{OUT}/predictions_our_models.parquet')

# ---------- AutoGluon ----------
from autogluon.tabular import TabularPredictor
data = df.copy()
for c in ['Month', 'DayOfWeek', 'dep_hour', 'Origin', 'Dest']:
    data[c] = data[c].astype('category')
train = data[data['Year'] <= 2024].drop(columns=['Year'])
test = data[data['Year'] == 2025].drop(columns=['Year'])

runs = [('AutoGluon (medium, 10 min)', 'medium_quality', 600),
        ('AutoGluon (best, 30 min)', 'best_quality', 1800)]
for name, preset, limit in runs:
    t = time.time()
    try:
        extra = {'dynamic_stacking': False} if preset == 'best_quality' else {}
        p = TabularPredictor(label='ArrDel15', problem_type='binary', eval_metric='roc_auc',
                             path=f'autogluon_models/{preset}', verbosity=1).fit(train, presets=preset, time_limit=limit, **extra)
        preds[name] = p.predict_proba(test)[1].values
        fit_times[name] = time.time() - t
        log(f'{name}: AUC {roc_auc_score(y_test, preds[name]):.4f} ({fit_times[name]/60:.1f} min)')
        p.leaderboard(test, silent=True).to_csv(f'{OUT}/leaderboard_{preset}.csv', index=False)
        if preset == 'best_quality':
            imp = p.feature_importance(test.sample(20000, random_state=42), silent=True)
            imp.to_csv(f'{OUT}/feature_importance_autogluon.csv')
    except Exception as e:
        log(f'{name} FAILED: {e!r}')

# ---------- comparison ----------
yt = y_test.values
rows = []
for name, p in preds.items():
    p = np.asarray(p)
    top = p >= np.quantile(p, 0.9)          # the 10% riskiest flights
    rows.append({'model': name,
                 'AUC': roc_auc_score(yt, p),
                 'PR_AUC': average_precision_score(yt, p),
                 'log_loss': log_loss(yt, np.clip(p, 1e-6, 1 - 1e-6)),
                 'late_share_in_top10pct': yt[top].mean(),
                 'late_flights_caught_top10pct': yt[top].sum() / yt.sum(),
                 'fit_minutes': fit_times[name] / 60})
res = pd.DataFrame(rows).sort_values('AUC', ascending=False)

# paired bootstrap: AUC difference vs XGBoost on the same resampled 2025 flights
rng = np.random.default_rng(42)
idx = [rng.integers(0, len(yt), len(yt)) for _ in range(200)]
if 'XGBoost' in preds:
    base = np.asarray(preds['XGBoost'])
    lo, hi = [], []
    for name in res['model']:
        p = np.asarray(preds[name])
        d = [roc_auc_score(yt[i], p[i]) - roc_auc_score(yt[i], base[i]) for i in idx]
        lo.append(np.percentile(d, 2.5)); hi.append(np.percentile(d, 97.5))
    res['AUC_vs_XGBoost'] = res['AUC'] - roc_auc_score(yt, base)
    res['diff_CI95_low'], res['diff_CI95_high'] = lo, hi
res.to_csv(f'{OUT}/results.csv', index=False)
log('\n' + res.round(4).to_string(index=False))

plt.figure(figsize=(8, 7))
for name in res['model']:
    fpr, tpr, _ = roc_curve(yt, preds[name])
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(yt, preds[name]):.3f})")
plt.plot([0, 1], [0, 1], 'k--', label='Random guess (AUC=0.5)')
plt.xlabel('FPR- on time flights wrongly flagged'); plt.ylabel('TPR- late flights caught')
plt.title('ROC curves on 2025 (test year)'); plt.legend()
plt.savefig(f'{OUT}/roc_curves_with_autogluon.png', dpi=200, bbox_inches='tight')

a = res.set_index('model')['AUC'].sort_values()
ax = a.plot.barh(figsize=(8, 4.5), color=['indianred' if 'AutoGluon' in m else 'lightgray' for m in a.index])
for i, v in enumerate(a):
    ax.text(v + 0.002, i, f'{v:.3f}', va='center')
ax.set_xlim(0.5, a.max() + 0.03)
plt.title('AUC of each model on 2025'); plt.xlabel('AUC (0.5 = random guess)')
plt.savefig(f'{OUT}/auc_comparison_with_autogluon.png', dpi=200, bbox_inches='tight')
log('DONE')
