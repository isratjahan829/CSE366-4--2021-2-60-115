# %% [markdown]
# # A Machine Learning Framework for Real-Time Patient Vital Signs Monitoring in Smart Healthcare Systems
#
# **Reproducible analysis notebook.** Every number, table and figure in the manuscript is produced by this notebook
# from the open-access **PhysioNet/Computing in Cardiology Challenge 2019** database (Reyna et al., *Crit Care Med* 2020;
# Goldberger et al., *Circulation* 2000), which contains hourly bedside vital signs of **40,336 ICU patients** from two
# independent US hospital systems (training set A: 20,336 patients; training set B: 20,000 patients).
#
# **Task.** At every hour of an ICU stay, using only the bedside vital-sign stream observed *up to that hour*, estimate the
# risk that the patient will meet Sepsis-3 criteria within the next 6 hours (the challenge label `SepsisLabel` is already
# shifted 6 h earlier than the clinical onset time), and raise an alarm when the risk is high.
#
# **Design.** Hospital A is split at the *patient* level into training (70 %), validation (10 %) and internal-test (20 %)
# sets; Hospital B is never used for training or tuning and serves as an **external (temporal/geographic) validation set**.
#
# Notebook outline
# 1. Environment and configuration
# 2. Data acquisition (automatic download from PhysioNet) and integrity checks
# 3. Cohort characterisation (Table 1, Figures 2–3)
# 4. Causal, streaming-compatible feature engineering (Table 2)
# 5. Evaluation utilities: PhysioNet utility score, patient-level early-warning metrics, cluster bootstrap
# 6. Model development: clinical early-warning baselines and five ML models (Table 3)
# 7. Results on internal and external test sets (Tables 4–6, 8; Figures 4–6, 8–9)
# 8. Ablation study and alarm management (Table 9)
# 9. Explainability with SHAP (Figure 7, Table 7)
# 10. Real-time streaming simulation and latency benchmark (Table 10)
# 11. Patient case study (Figure 10) and export of all results

# %% [markdown]
# ## 1. Environment and configuration
# The software versions were frozen to releases available in 2023 (Python 3.11, NumPy 1.26.2, pandas 2.1.4,
# scikit-learn 1.3.2, LightGBM 4.1.0, XGBoost 2.0.2, SHAP 0.44.0, matplotlib 3.8.2). See `requirements.txt`.

# %%
import os, sys, json, time, math, glob, pickle, warnings, platform, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
                             brier_score_loss)
from sklearn.calibration import calibration_curve
import lightgbm as lgb
import xgboost as xgb
import shap

warnings.filterwarnings('ignore')
SEED = 2023
np.random.seed(SEED)
N_JOBS = os.cpu_count()

ROOT = Path('.').resolve()
DATA_DIR = ROOT / 'data'; FIG_DIR = ROOT / 'figures'; TAB_DIR = ROOT / 'tables'
for d in (DATA_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(exist_ok=True)

versions = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
            'scikit-learn': sklearn.__version__, 'lightgbm': lgb.__version__, 'xgboost': xgb.__version__,
            'shap': shap.__version__, 'matplotlib': matplotlib.__version__, 'cpu_cores': N_JOBS,
            'platform': platform.platform()}
print(json.dumps(versions, indent=1))

# Figure style: validated colour-blind-aware categorical palette used in a fixed order
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 300, 'font.size': 9, 'axes.titlesize': 10,
                     'axes.labelsize': 9, 'legend.fontsize': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.6, 'axes.edgecolor': '#999999', 'font.family': 'DejaVu Sans'})
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
MODELS_ORDER = ['LightGBM (proposed)', 'XGBoost', 'Random Forest', 'Logistic Regression', 'MLP',
                'NEWS (vitals)', 'qSOFA (vitals)', 'SIRS (vitals)']
COLOR = dict(zip(MODELS_ORDER, PALETTE))
LSTYLE = dict(zip(MODELS_ORDER, ['-', '--', '-.', ':', (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (4, 2, 1, 2))]))

def savefig(fig, name):
    fig.savefig(FIG_DIR / f'{name}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(FIG_DIR / f'{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.show()

def savetab(df, name, index=False):
    df.to_csv(TAB_DIR / f'{name}.csv', index=index)
    return df

# %% [markdown]
# ## 2. Data acquisition and integrity checks
# The 40,336 pipe-separated patient files are downloaded from PhysioNet (Open Data Commons Attribution License v1.0)
# and consolidated into a single parquet file. Each file holds one row per ICU hour with 40 clinical variables and the
# hourly `SepsisLabel`. A file is re-downloaded if it is empty or any row does not have exactly 41 fields.

# %%
BASE_URL = 'https://physionet.org/files/challenge-2019/1.0.0/training/'
PARQUET = DATA_DIR / 'cinc2019.parquet'

def _fetch(url, dest, retries=5):
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:  # follows the redirect to PhysioNet's open S3 mirror
                data = r.read()
            if data.count(b'\n') >= 2 and all(l.count(b'|') == 40 for l in data.strip().split(b'\n')):
                dest.write_bytes(data); return True
        except Exception:
            time.sleep(2 * (k + 1))
    return False

def download_cinc2019():
    for s in 'AB':
        sub = DATA_DIR / f'set{s}'; sub.mkdir(exist_ok=True)
        html = urllib.request.urlopen(f'{BASE_URL}training_set{s}/', timeout=120).read().decode()
        names = sorted(set(__import__('re').findall(r'p\d{6}\.psv', html)))
        todo = [n for n in names if not (sub / n).exists() or (sub / n).stat().st_size == 0]
        print(f'set {s}: {len(names)} files listed, {len(todo)} to download')
        with ThreadPoolExecutor(32) as ex:
            ok = list(ex.map(lambda n: _fetch(f'{BASE_URL}training_set{s}/{n}', sub / n), todo))
        assert all(ok), 'some files failed to download'

def consolidate():
    frames = []
    for s in 'AB':
        for f in sorted((DATA_DIR / f'set{s}').glob('p*.psv')):
            d = pd.read_csv(f, sep='|')
            d.insert(0, 'patient', f.stem); d.insert(1, 'hospital', s)
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(PARQUET)
    return df

if not PARQUET.exists():
    download_cinc2019()
    consolidate()

raw = pd.read_parquet(PARQUET)
raw = raw.sort_values(['patient', 'ICULOS']).reset_index(drop=True)
# integrity checks
assert raw.patient.nunique() == 40336
assert raw.groupby('hospital').patient.nunique().to_dict() == {'A': 20336, 'B': 20000}
assert raw.select_dtypes('object').columns.tolist() == ['patient', 'hospital']
assert (raw.groupby('patient').ICULOS.diff().dropna() == 1).all(), 'ICU hours must be consecutive'
QUICK = os.environ.get('QUICK') == '1'   # smoke-test mode on a patient subsample (not used for the paper)
if QUICK:
    keep = pd.Series(raw.patient.unique()).sample(6000, random_state=SEED)
    raw = raw[raw.patient.isin(keep)].reset_index(drop=True)
print(raw.shape)
raw.head()

# %% [markdown]
# ## 3. Cohort characterisation

# %%
VITALS = ['HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp']
VITAL_NAMES = {'HR': 'Heart rate (bpm)', 'O2Sat': 'SpO$_2$ (%)', 'Temp': 'Temperature (°C)',
               'SBP': 'Systolic BP (mmHg)', 'MAP': 'Mean arterial pressure (mmHg)',
               'DBP': 'Diastolic BP (mmHg)', 'Resp': 'Respiratory rate (breaths/min)', 'EtCO2': 'EtCO$_2$ (mmHg)'}
LABS = ['BaseExcess', 'HCO3', 'FiO2', 'pH', 'PaCO2', 'SaO2', 'AST', 'BUN', 'Alkalinephos', 'Calcium', 'Chloride',
        'Creatinine', 'Bilirubin_direct', 'Glucose', 'Lactate', 'Magnesium', 'Phosphate', 'Potassium',
        'Bilirubin_total', 'TroponinI', 'Hct', 'Hgb', 'PTT', 'WBC', 'Fibrinogen', 'Platelets']

raw['t_idx'] = raw.groupby('patient').cumcount()                       # 0-based hour index within stay
pat = raw.groupby('patient').agg(hospital=('hospital', 'first'), septic=('SepsisLabel', 'max'),
                                 los=('ICULOS', 'size'), age=('Age', 'first'), male=('Gender', 'first'),
                                 hosp_adm=('HospAdmTime', 'first'))
first_pos = raw[raw.SepsisLabel == 1].groupby('patient').t_idx.min()
pat['t_sepsis'] = (first_pos + 6).reindex(pat.index)                    # clinical onset index (label is shifted 6 h)
raw['t_sepsis'] = raw.patient.map(pat.t_sepsis)

def q(x, fmt='{:.0f}'):
    return f"{fmt.format(np.nanmedian(x))} [{fmt.format(np.nanpercentile(x, 25))}–{fmt.format(np.nanpercentile(x, 75))}]"

rows = []
for h, name in [('A', 'Hospital A (development)'), ('B', 'Hospital B (external)')]:
    p = pat[pat.hospital == h]; r = raw[raw.hospital == h]
    d = {'Cohort': name,
         'Patients, n': f'{len(p):,}',
         'Septic patients, n (%)': f'{int(p.septic.sum()):,} ({100 * p.septic.mean():.1f})',
         'Patient-hours, n': f'{len(r):,}',
         'Positive (SepsisLabel=1) hours, n (%)': f'{int(r.SepsisLabel.sum()):,} ({100 * r.SepsisLabel.mean():.2f})',
         'Age, years, median [IQR]': q(p.age),
         'Male sex, n (%)': f'{int(p.male.sum()):,} ({100 * p.male.mean():.1f})',
         'ICU length of record, h, median [IQR]': q(p.los),
         'Sepsis onset hour (septic), median [IQR]': q(p.t_sepsis[p.septic == 1])}
    for v in VITALS + ['EtCO2']:
        d[f'Missing hourly {v}, %'] = f'{100 * r[v].isna().mean():.1f}'
    rows.append(d)
table1 = pd.DataFrame(rows).set_index('Cohort').T.reset_index().rename(columns={'index': 'Characteristic'})
savetab(table1, 'Table1_cohort_characteristics')
table1

# %%
# Figure 2: missingness of each bedside signal per hospital
miss = raw.groupby('hospital')[VITALS + ['EtCO2']].apply(lambda x: 100 * x.isna().mean()).T
fig, ax = plt.subplots(figsize=(6.6, 2.9))
xx = np.arange(len(miss)); w = 0.38
for k, (h, c) in enumerate([('A', PALETTE[0]), ('B', PALETTE[1])]):
    bars = ax.bar(xx + (k - 0.5) * w, miss[h], w - 0.04, color=c, label=f'Hospital {h}', hatch=None if k == 0 else '//',
                  edgecolor='white', linewidth=0.6)
    for b, val in zip(bars, miss[h]):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.5, f'{val:.0f}', ha='center', va='bottom', fontsize=6.5, color='#444')
ax.set_xticks(xx); ax.set_xticklabels(miss.index)
ax.set_ylabel('Hours with no measurement (%)'); ax.set_ylim(0, 110); ax.legend(frameon=False, ncol=2, loc='upper left')
ax.set_title('Missingness of hourly bedside signals')
savefig(fig, 'Fig2_missingness')

# %%
# Figure 3: vital-sign trajectories aligned to clinical sepsis onset (septic) vs. all hours of non-septic patients
sep_rows = raw[raw.t_sepsis.notna()].copy()
sep_rows['rel'] = sep_rows.t_idx - sep_rows.t_sepsis
sep_rows = sep_rows[(sep_rows.rel >= -36) & (sep_rows.rel <= 6)]
non = raw[raw.t_sepsis.isna()]
fig, axes = plt.subplots(2, 4, figsize=(10, 4.6)); axes = axes.ravel()
for ax, v in zip(axes, VITALS):
    gm = sep_rows.groupby('rel')[v].agg(['mean', 'std', 'count'])
    se = 1.96 * gm['std'] / np.sqrt(gm['count'])
    ax.plot(gm.index, gm['mean'], color=PALETTE[7], lw=1.8, label='Septic (aligned to onset)')
    ax.fill_between(gm.index, gm['mean'] - se, gm['mean'] + se, color=PALETTE[7], alpha=0.2, lw=0)
    mu, sd = non[v].mean(), non[v].std(); n_ = non[v].notna().sum()
    ax.axhline(mu, color=PALETTE[0], lw=1.6, ls='--', label='Non-septic (all hours)')
    ax.axvline(0, color='#666', lw=0.8); ax.axvline(-6, color='#666', lw=0.8, ls=':')
    ax.set_title(VITAL_NAMES[v], fontsize=8.5); ax.set_xlabel('Hours relative to sepsis onset')
axes[-1].axis('off')
h_, l_ = axes[0].get_legend_handles_labels()
axes[-1].legend(h_, l_, loc='center', frameon=False)
axes[-1].text(0.5, 0.18, 'Shaded band: 95% CI of the mean\nSolid line at 0: onset; dotted at −6: label start',
              ha='center', va='center', fontsize=7.5, color='#444', transform=axes[-1].transAxes)
fig.suptitle('Mean bedside vital signs before sepsis onset (Hospitals A + B)', fontsize=10)
fig.tight_layout()
savefig(fig, 'Fig3_vital_trajectories')

# %% [markdown]
# ## 4. Causal, streaming-compatible feature engineering
# Every feature at hour *t* is computed only from observations at hours ≤ *t* of the same patient (no look-ahead),
# so the identical function can run offline on a whole cohort or online on a single patient's growing stream
# (verified in Section 10). Feature families per vital sign *v*:
# * last observed value (forward-filled), measurement indicator, hours since last measurement, number of measurements in the last 6 h;
# * 6-h window of observed values: mean, standard deviation, minimum, maximum and least-squares slope;
# * 24-h window: mean and standard deviation; differences to 1 h and 6 h earlier;
# * clinical composites: shock index (HR/SBP), pulse pressure, vital-sign NEWS, qSOFA and SIRS components;
# * context: age, sex, time from hospital to ICU admission, hours since ICU admission.

# %%
def news_vital(HR, O2, Temp, SBP, Resp):
    """NEWS2 (Royal College of Physicians, 2017) computed from the five charted bedside vitals only
    (no consciousness level / supplemental-oxygen items). Missing parameters contribute 0 points."""
    s = np.zeros(len(HR))
    s += np.select([Resp <= 8, Resp <= 11, Resp <= 20, Resp <= 24, Resp >= 25], [3, 1, 0, 2, 3], 0)
    s += np.select([O2 <= 91, O2 <= 93, O2 <= 95], [3, 2, 1], 0)
    s += np.select([SBP <= 90, SBP <= 100, SBP <= 110, SBP <= 219, SBP >= 220], [3, 2, 1, 0, 3], 0)
    s += np.select([HR <= 40, HR <= 50, HR <= 90, HR <= 110, HR <= 130, HR >= 131], [3, 1, 0, 1, 2, 3], 0)
    s += np.select([Temp <= 35.0, Temp <= 36.0, Temp <= 38.0, Temp <= 39.0, Temp > 39.0], [3, 1, 0, 1, 2], 0)
    return s

def _grolling(frame, keys, window, how):
    r = frame.groupby(keys, sort=False).rolling(window, min_periods=1)
    r = getattr(r, how)()
    return r.reset_index(level=0, drop=True).reindex(frame.index)

def build_features(df, use_vitals_windows=True, use_missingness=True, use_labs=False, use_24h=True):
    """df: rows of one or many patients sorted by (patient, ICULOS). Returns a float32 feature frame."""
    keys = df['patient'].values
    g = df.groupby('patient', sort=False)
    F = {'Age': df.Age.values, 'Gender': df.Gender.values, 'HospAdmTime': df.HospAdmTime.values,
         'ICULOS': df.ICULOS.values}
    t = df.ICULOS.astype(float)
    ff = g[VITALS].ffill()
    for v in VITALS:
        F[v] = ff[v].values
    if use_missingness:
        meas = df[VITALS].notna().astype(float)
        last_t = t.values[:, None] * np.where(meas.values > 0, 1, np.nan)
        last_t = pd.DataFrame(last_t, columns=VITALS, index=df.index).groupby(keys, sort=False).ffill()
        cnt6 = _grolling(meas, keys, 6, 'sum')
        for v in VITALS:
            F[f'{v}_meas'] = meas[v].values
            F[f'{v}_tsince'] = (t - last_t[v]).values
            F[f'{v}_cnt6'] = cnt6[v].values
    if use_vitals_windows:
        obs = df[VITALS]
        m = obs.notna().astype(float); x0 = obs.fillna(0.0)
        parts = {'n': m, 's': x0, 'ss': x0 ** 2, 'st': m.mul(t, axis=0), 'stt': m.mul(t ** 2, axis=0),
                 'sxt': x0.mul(t, axis=0)}
        big = pd.concat({k: v for k, v in parts.items()}, axis=1)
        big.columns = [f'{a}|{b}' for a, b in big.columns]
        wins = [6, 24] if use_24h else [6]
        sums = {w: _grolling(big, keys, w, 'sum') for w in wins}
        mn6 = _grolling(obs, keys, 6, 'min'); mx6 = _grolling(obs, keys, 6, 'max')
        for v in VITALS:
            for w in wins:
                S = sums[w]; n = S[f'n|{v}'].values; s = S[f's|{v}'].values; ss = S[f'ss|{v}'].values
                with np.errstate(invalid='ignore', divide='ignore'):
                    mean = np.where(n > 0, s / n, np.nan)
                    var = np.where(n > 1, (ss - s ** 2 / np.maximum(n, 1)) / np.maximum(n - 1, 1), np.nan)
                    std = np.sqrt(np.clip(var, 0, None))
                F[f'{v}_mean{w}'] = mean; F[f'{v}_std{w}'] = std
                if w == 6:
                    st = S[f'st|{v}'].values; stt = S[f'stt|{v}'].values; sxt = S[f'sxt|{v}'].values
                    den = n * stt - st ** 2
                    with np.errstate(invalid='ignore', divide='ignore'):
                        F[f'{v}_slope6'] = np.where((n > 1) & (np.abs(den) > 1e-9), (n * sxt - st * s) / den, np.nan)
            F[f'{v}_min6'] = mn6[v].values; F[f'{v}_max6'] = mx6[v].values
            ffv = ff[v]
            F[f'{v}_d1'] = (ffv - ffv.groupby(keys, sort=False).shift(1)).values
            F[f'{v}_d6'] = (ffv - ffv.groupby(keys, sort=False).shift(6)).values
    HR, O2, Tp, SBP, DBP, RR = (ff[c].values for c in ['HR', 'O2Sat', 'Temp', 'SBP', 'DBP', 'Resp'])
    with np.errstate(invalid='ignore', divide='ignore'):
        F['ShockIndex'] = HR / SBP
    F['PulsePressure'] = SBP - DBP
    F['NEWS_vital'] = news_vital(HR, O2, Tp, SBP, RR)
    F['qSOFA_vital'] = (np.nan_to_num(RR) >= 22).astype(float) + ((SBP <= 100) & ~np.isnan(SBP)).astype(float)
    F['SIRS_vital'] = ((HR > 90).astype(float) + ((Tp > 38) | (Tp < 36)).astype(float) + (RR > 20).astype(float))
    if use_labs:
        ffl = g[LABS].ffill()
        for v in LABS:
            F[f'lab_{v}'] = ffl[v].values
    out = pd.DataFrame(F, index=df.index).astype(np.float32)
    return out

t0 = time.time()
X_all = build_features(raw)
print(f'feature matrix {X_all.shape} built in {time.time() - t0:.1f}s')
FEATURES = list(X_all.columns)
y_all = raw.SepsisLabel.values.astype(np.int8)

# %%
# Table 2: feature families
fam = [('Context', 'Age, sex, hospital-to-ICU admission time, hours since ICU admission', 4),
       ('Current value', 'Last observed (forward-filled) value of HR, SpO2, Temp, SBP, MAP, DBP, Resp', 7),
       ('Measurement process', 'Measured-this-hour indicator, hours since last measurement, no. of measurements in last 6 h (×7 vitals)', 21),
       ('Short-term dynamics (6 h)', 'Mean, SD, min, max, least-squares slope of observed values (×7)', 35),
       ('Longer-term context (24 h)', 'Mean and SD of observed values (×7)', 14),
       ('Change', 'Difference from value 1 h and 6 h earlier (×7)', 14),
       ('Clinical composites', 'Shock index, pulse pressure, vital-sign NEWS, qSOFA and SIRS components', 5)]
table2 = pd.DataFrame(fam, columns=['Feature family', 'Definition (causal: uses hours ≤ t only)', 'Number of features'])
assert table2['Number of features'].sum() == len(FEATURES), (table2['Number of features'].sum(), len(FEATURES))
table2.loc[len(table2)] = ['Total', '', len(FEATURES)]
savetab(table2, 'Table2_feature_set')
table2

# %% [markdown]
# ## 5. Evaluation utilities
# **PhysioNet 2019 normalised utility** (Reyna et al., 2020): rewards alarms raised 12 h to 3 h around the
# optimal time (6 h before onset), penalises late or missed detections (−2) and false alarms (−0.05 per hour).
# Because the utility is additive over hours, the reward for predicting *positive* and *negative* at every hour is
# pre-computed once, which makes threshold sweeps and bootstrap resampling exact and fast. The vectorised version is
# checked against a direct re-implementation of the official per-patient loop.

# %%
DT_EARLY, DT_OPT, DT_LATE = -12, -6, 3
MAX_TP, MIN_FN, U_FP, U_TN = 1.0, -2.0, -0.05, 0.0

def utility_loop(labels, preds):
    """Direct transcription of compute_prediction_utility() from the official challenge scoring code."""
    if np.any(labels):
        is_septic = True; t_sepsis = np.argmax(labels) - DT_OPT
    else:
        is_septic = False; t_sepsis = float('inf')
    m1 = MAX_TP / (DT_OPT - DT_EARLY); b1 = -m1 * DT_EARLY
    m2 = -MAX_TP / (DT_LATE - DT_OPT); b2 = -m2 * DT_LATE
    m3 = MIN_FN / (DT_LATE - DT_OPT); b3 = -m3 * DT_OPT
    u = np.zeros(len(labels))
    for t in range(len(labels)):
        if t <= t_sepsis + DT_LATE:
            if is_septic and preds[t]:
                u[t] = max(m1 * (t - t_sepsis) + b1, U_FP) if t <= t_sepsis + DT_OPT else m2 * (t - t_sepsis) + b2
            elif (not is_septic) and preds[t]:
                u[t] = U_FP
            elif is_septic and not preds[t]:
                u[t] = 0 if t <= t_sepsis + DT_OPT else m3 * (t - t_sepsis) + b3
            else:
                u[t] = U_TN
    return u.sum()

def utility_tables(df):
    """Per-row utility of predicting positive (u_pos) / negative (u_neg) and the optimal prediction (best)."""
    t = df.t_idx.values.astype(float); ts = df.t_sepsis.values.astype(float)
    sep = ~np.isnan(ts); ts_ = np.where(sep, ts, np.inf)
    m1 = MAX_TP / (DT_OPT - DT_EARLY); b1 = -m1 * DT_EARLY
    m2 = -MAX_TP / (DT_LATE - DT_OPT); b2 = -m2 * DT_LATE
    m3 = MIN_FN / (DT_LATE - DT_OPT); b3 = -m3 * DT_OPT
    rel = t - np.where(sep, ts, 0)
    active = t <= ts_ + DT_LATE
    u_pos = np.where(sep, np.where(t <= ts_ + DT_OPT, np.maximum(m1 * rel + b1, U_FP), m2 * rel + b2), U_FP)
    u_neg = np.where(sep, np.where(t <= ts_ + DT_OPT, 0.0, m3 * rel + b3), U_TN)
    u_pos = np.where(active, u_pos, 0.0); u_neg = np.where(active, u_neg, 0.0)
    best = sep & (t >= ts_ + DT_EARLY) & (t <= ts_ + DT_LATE)
    return u_pos, u_neg, best

def normalized_utility(pred, U, weights=None):
    u_pos, u_neg, best = U
    w = np.ones_like(u_pos) if weights is None else weights
    obs = np.sum(w * np.where(pred, u_pos, u_neg)); inact = np.sum(w * u_neg)
    opt = np.sum(w * np.where(best, u_pos, u_neg))
    return (obs - inact) / (opt - inact)

# check vectorised utility against the official loop on 300 random patients with random predictions
rng = np.random.default_rng(SEED)
chk = raw[raw.patient.isin(rng.choice(pat.index, 300, replace=False))]
pr = rng.random(len(chk)) < 0.3
Uc = utility_tables(chk)
vec = np.where(pr, Uc[0], Uc[1])
loop = [utility_loop(g_.SepsisLabel.values, pr[chk.index.get_indexer(g_.index)]) for _, g_ in chk.groupby('patient')]
assert np.isclose(vec.sum(), np.sum(loop)), (vec.sum(), np.sum(loop))
print('vectorised utility matches official loop:', round(vec.sum(), 4), round(np.sum(loop), 4))

# %%
def patient_level(df_idx, scores, thr):
    """Patient-level early-warning statistics for alarm rule score >= thr."""
    d = pd.DataFrame({'patient': raw.patient.values[df_idx], 't': raw.t_idx.values[df_idx],
                      'ts': raw.t_sepsis.values[df_idx], 'a': scores >= thr})
    d['prev'] = d.groupby('patient').a.shift(1, fill_value=False)
    d['onset'] = d.a & ~d.prev
    first_alarm = d[d.a].groupby('patient').t.min()
    P = d.groupby('patient').agg(ts=('ts', 'first'), hours=('t', 'size'), events=('onset', 'sum'))
    P['first_alarm'] = first_alarm.reindex(P.index)
    sep = P.ts.notna()
    det = sep & (P.first_alarm <= P.ts)                      # alarm at or before clinical onset
    win = d[d.a & (d.t >= d.ts - 12) & (d.t <= d.ts)].patient.unique()   # alarm active within 12 h before onset
    lead = (P.ts - P.first_alarm)[det]
    nons = P[~sep]
    return {'patient_sensitivity': det.sum() / sep.sum(),
            'window_sensitivity': len(win) / sep.sum(),
            'patient_specificity': (nons.first_alarm.isna()).mean(),
            'patient_ppv': det.sum() / (det.sum() + nons.first_alarm.notna().sum()),
            'median_lead_h': float(np.median(lead)) if len(lead) else np.nan,
            'lead_iqr': (float(np.percentile(lead, 25)), float(np.percentile(lead, 75))) if len(lead) else (np.nan, np.nan),
            'alarm_events_per_patient_day': P.events.sum() / (P.hours.sum() / 24),
            'false_alarm_events_per_patient_day_nonseptic': nons.events.sum() / (nons.hours.sum() / 24),
            'lead_times': lead.values}

def hourly_metrics(y, s, thr):
    p = s >= thr
    tp = np.sum(p & (y == 1)); fp = np.sum(p & (y == 0)); fn = np.sum(~p & (y == 1)); tn = np.sum(~p & (y == 0))
    sens = tp / (tp + fn); spec = tn / (tn + fp); ppv = tp / max(tp + fp, 1)
    return {'sensitivity': sens, 'specificity': spec, 'ppv': ppv, 'f1': 2 * ppv * sens / max(ppv + sens, 1e-12)}

def cluster_bootstrap(idx, score_dict, B=200, seed=SEED, ref='LightGBM (proposed)'):
    """Patient-level (cluster) bootstrap: AUROC, AUPRC, utility per model and paired differences vs ref."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(raw.patient.values[idx])
    y = y_all[idx]; U = utility_tables(raw.iloc[idx])
    res = {m: {'auroc': [], 'auprc': [], 'utility': []} for m in score_dict}
    for b in range(B):
        cnt = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = cnt[codes].astype(float); keep = w > 0
        for m, (s, thr) in score_dict.items():
            res[m]['auroc'].append(roc_auc_score(y[keep], s[keep], sample_weight=w[keep]))
            res[m]['auprc'].append(average_precision_score(y[keep], s[keep], sample_weight=w[keep]))
            res[m]['utility'].append(normalized_utility(s >= thr, U, w))
    return {m: {k: np.array(v) for k, v in r.items()} for m, r in res.items()}

# %% [markdown]
# ## 6. Model development
# ### 6.1 Patient-level data partitioning

# %%
pA = pat[pat.hospital == 'A']
tr_p, te_p = train_test_split(pA.index, test_size=0.20, stratify=pA.septic, random_state=SEED)
tr_p, va_p = train_test_split(tr_p, test_size=0.125, stratify=pA.loc[tr_p, 'septic'], random_state=SEED)
pB = pat[pat.hospital == 'B'].index
split = pd.Series('external', index=pat.index)
split[tr_p] = 'train'; split[va_p] = 'validation'; split[te_p] = 'internal_test'
raw['split'] = raw.patient.map(split)
IDX = {s: np.where(raw.split.values == s)[0] for s in ['train', 'validation', 'internal_test', 'external']}
assert not set(tr_p) & set(te_p) and not set(tr_p) & set(va_p)
split_tab = pd.DataFrame([{'Partition': s, 'Hospital': 'B' if s == 'external' else 'A',
                           'Patients': len(np.unique(raw.patient.values[i])),
                           'Septic patients': int(pat.loc[np.unique(raw.patient.values[i]), 'septic'].sum()),
                           'Patient-hours': len(i), 'Positive hours (%)': round(100 * y_all[i].mean(), 2)}
                          for s, i in IDX.items()])
savetab(split_tab, 'Table_S1_data_partitions')
split_tab

# %% [markdown]
# ### 6.2 Clinical early-warning baselines (no training)
# Vital-sign NEWS, qSOFA and SIRS computed from the most recent bedside values. Their integer scores are used as
# risk scores for ROC/PR analysis and their alarm thresholds are tuned on the validation set like every ML model.

# %%
scores = {s: {} for s in IDX}
for s, i in IDX.items():
    scores[s]['NEWS (vitals)'] = X_all['NEWS_vital'].values[i]
    scores[s]['qSOFA (vitals)'] = X_all['qSOFA_vital'].values[i]
    scores[s]['SIRS (vitals)'] = X_all['SIRS_vital'].values[i]

# %% [markdown]
# ### 6.3 Machine-learning models
# * **LightGBM (proposed risk engine)** – gradient-boosted trees with native missing-value handling; hyper-parameters
#   selected on the validation set (AUPRC) from a small grid, early stopping on validation log-loss.
# * **XGBoost** – histogram gradient boosting, early stopping on validation log-loss.
# * **Random forest**, **logistic regression** (L2) and a **multilayer perceptron** – median imputation (+ standardisation
#   for LR/MLP). RF and MLP are trained on a stratified random 40 % subsample of training hours for tractability.

# %%
Xtr, ytr = X_all.values[IDX['train']], y_all[IDX['train']]
Xva, yva = X_all.values[IDX['validation']], y_all[IDX['validation']]
fit_time = {}

# --- LightGBM with small validation grid
grid = [dict(num_leaves=nl, min_child_samples=mcs) for nl in (31, 63, 127) for mcs in (100, 400)]
best = None; grid_rows = []
for gp in grid:
    params = dict(objective='binary', learning_rate=0.03, n_estimators=3000, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, n_jobs=N_JOBS, verbose=-1, **gp)
    t0 = time.time()
    m = lgb.LGBMClassifier(**params)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric='binary_logloss',
          callbacks=[lgb.early_stopping(100, verbose=False)])
    pv = m.predict_proba(Xva)[:, 1]
    ap = average_precision_score(yva, pv); au = roc_auc_score(yva, pv)
    grid_rows.append({**gp, 'best_iteration': m.best_iteration_, 'val_AUROC': au, 'val_AUPRC': ap, 'fit_s': time.time() - t0})
    print(grid_rows[-1])
    if best is None or ap > best[0]:
        best = (ap, m, params, time.time() - t0)
grid_df = savetab(pd.DataFrame(grid_rows).round(4), 'Table_S2_lightgbm_grid')
lgbm = best[1]; LGB_PARAMS = {**best[2], 'n_estimators': lgbm.best_iteration_}; fit_time['LightGBM (proposed)'] = best[3]
print('selected LightGBM params:', LGB_PARAMS)

# --- XGBoost
t0 = time.time()
xgbm = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=6, min_child_weight=5, subsample=0.8,
                         colsample_bytree=0.7, reg_lambda=1.0, tree_method='hist', eval_metric='logloss',
                         early_stopping_rounds=100, random_state=SEED, n_jobs=N_JOBS)
xgbm.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
fit_time['XGBoost'] = time.time() - t0

# --- subsample for RF / MLP
sub_idx, _ = train_test_split(np.arange(len(ytr)), train_size=0.40, stratify=ytr, random_state=SEED)

t0 = time.time()
rf = make_pipeline(SimpleImputer(strategy='median'),
                   RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features='sqrt',
                                          max_samples=0.5, n_jobs=N_JOBS, random_state=SEED))
rf.fit(Xtr[sub_idx], ytr[sub_idx]); fit_time['Random Forest'] = time.time() - t0

t0 = time.time()
lr = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                   LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs'))
lr.fit(Xtr, ytr); fit_time['Logistic Regression'] = time.time() - t0

t0 = time.time()
mlp = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                    MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4, batch_size=1024, learning_rate_init=1e-3,
                                  max_iter=60, early_stopping=True, validation_fraction=0.1, n_iter_no_change=6,
                                  random_state=SEED))
mlp.fit(Xtr[sub_idx], ytr[sub_idx]); fit_time['MLP'] = time.time() - t0
print({k: round(v, 1) for k, v in fit_time.items()})

ML = {'LightGBM (proposed)': lgbm, 'XGBoost': xgbm, 'Random Forest': rf, 'Logistic Regression': lr, 'MLP': mlp}
for s, i in IDX.items():
    if s == 'train':
        continue
    Xs = X_all.values[i]
    for name, mdl in ML.items():
        scores[s][name] = mdl.predict_proba(Xs)[:, 1]

# %%
# Table 3: hyper-parameters
table3 = pd.DataFrame([
    ('LightGBM (proposed)', f"learning_rate=0.03, num_leaves={LGB_PARAMS['num_leaves']}, min_child_samples={LGB_PARAMS['min_child_samples']}, "
                            f"subsample=0.8, colsample_bytree=0.7, λ=1, trees={LGB_PARAMS['n_estimators']} (early stopping)", 'All training hours'),
    ('XGBoost', f'learning_rate=0.03, max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.7, λ=1, trees={xgbm.best_iteration + 1} (early stopping)', 'All training hours'),
    ('Random Forest', '300 trees, min_samples_leaf=20, max_features=√p, max_samples=0.5, median imputation', '40 % stratified subsample'),
    ('Logistic Regression', 'L2 penalty, C=1.0, lbfgs, median imputation + standardisation', 'All training hours'),
    ('MLP', f'2 hidden layers (128, 64), ReLU, Adam (lr=1e-3), batch 1024, α=1e-4, early stopping (epochs run={mlp[-1].n_iter_})', '40 % stratified subsample'),
    ('NEWS / qSOFA / SIRS (vitals)', 'Rule-based scores from latest vitals; no training', '—')],
    columns=['Model', 'Configuration', 'Training data'])
table3['Training time (s)'] = table3.Model.map(lambda m: round(fit_time.get(m, 0), 1) if m in fit_time else '—')
savetab(table3, 'Table3_model_configuration')
table3

# %% [markdown]
# ### 6.4 Alarm-threshold selection on the validation set
# For each model the alarm threshold θ* maximising the normalised utility on the validation patients is selected and then
# frozen; internal- and external-test results are therefore genuinely out-of-sample.

# %%
U = {s: utility_tables(raw.iloc[i]) for s, i in IDX.items()}

def best_threshold(s_val, U_val):
    cand = np.unique(np.quantile(s_val, np.linspace(0.50, 0.999, 300)))
    us = np.array([normalized_utility(s_val >= c, U_val) for c in cand])
    k = int(np.argmax(us))
    return cand[k], us[k], cand, us

THR = {}; util_curves = {}
for name in MODELS_ORDER:
    thr, u, cand, us = best_threshold(scores['validation'][name], U['validation'])
    THR[name] = thr; util_curves[name] = (cand, us)
    print(f'{name:22s} θ*={thr:.4f}  validation utility={u:.3f}')

# %% [markdown]
# ## 7. Results
# ### 7.1 Discrimination, calibration, utility and hourly alarm statistics

# %%
B_BOOT = 10 if QUICK else 200
boot = {}
for s in ['internal_test', 'external']:
    t0 = time.time()
    boot[s] = cluster_bootstrap(IDX[s], {m: (scores[s][m], THR[m]) for m in MODELS_ORDER}, B=B_BOOT)
    print(s, f'bootstrap done in {time.time() - t0:.0f}s')

def ci(a):
    return f'[{np.percentile(a, 2.5):.3f}–{np.percentile(a, 97.5):.3f}]'

def perf_table(s):
    rows = []
    y = y_all[IDX[s]]
    for m in MODELS_ORDER:
        sc = scores[s][m]
        hm = hourly_metrics(y, sc, THR[m])
        bri = brier_score_loss(y, sc) if m in ML else np.nan
        rows.append({'Model': m,
                     'AUROC': round(roc_auc_score(y, sc), 3), 'AUROC 95% CI': ci(boot[s][m]['auroc']),
                     'AUPRC': round(average_precision_score(y, sc), 3), 'AUPRC 95% CI': ci(boot[s][m]['auprc']),
                     'Utility': round(normalized_utility(sc >= THR[m], U[s]), 3), 'Utility 95% CI': ci(boot[s][m]['utility']),
                     'Sensitivity': round(hm['sensitivity'], 3), 'Specificity': round(hm['specificity'], 3),
                     'PPV': round(hm['ppv'], 3), 'F1': round(hm['f1'], 3),
                     'Brier': round(bri, 4) if not np.isnan(bri) else '—'})
    return pd.DataFrame(rows)

table4 = savetab(perf_table('internal_test'), 'Table4_internal_test_performance')
table5 = savetab(perf_table('external'), 'Table5_external_validation_performance')
display(table4); display(table5)

# %%
# Table 8: patient-level early-warning behaviour at θ*
rows = []
PL = {}
for s, lab in [('internal_test', 'Internal (A)'), ('external', 'External (B)')]:
    for m in MODELS_ORDER:
        r = patient_level(IDX[s], scores[s][m], THR[m]); PL[(s, m)] = r
        rows.append({'Test set': lab, 'Model': m,
                     'Septic patients detected before onset (%)': round(100 * r['patient_sensitivity'], 1),
                     'Septic patients alarmed within 12 h before onset (%)': round(100 * r['window_sensitivity'], 1),
                     'Non-septic patients without any alarm (%)': round(100 * r['patient_specificity'], 1),
                     'Patient-level PPV (%)': round(100 * r['patient_ppv'], 1),
                     'Median lead time, h [IQR]': f"{r['median_lead_h']:.0f} [{r['lead_iqr'][0]:.0f}–{r['lead_iqr'][1]:.0f}]",
                     'Alarm events per patient-day': round(r['alarm_events_per_patient_day'], 2),
                     'False-alarm events per non-septic patient-day': round(r['false_alarm_events_per_patient_day_nonseptic'], 2)})
table6 = savetab(pd.DataFrame(rows), 'Table8_patient_level_early_warning')
table6

# %%
# Table 6: paired bootstrap differences (proposed minus comparator)
rows = []
for s, lab in [('internal_test', 'Internal (A)'), ('external', 'External (B)')]:
    ref = boot[s]['LightGBM (proposed)']
    for m in MODELS_ORDER[1:]:
        for k, kn in [('auroc', 'ΔAUROC'), ('auprc', 'ΔAUPRC'), ('utility', 'ΔUtility')]:
            d = ref[k] - boot[s][m][k]
            rows.append({'Test set': lab, 'Comparator': m, 'Metric': kn, 'Mean difference': round(d.mean(), 3),
                         '95% CI': ci(d), 'Bootstrap P (two-sided)': round(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 3)})
table9 = savetab(pd.DataFrame(rows), 'Table6_paired_bootstrap_comparison')
table9.pivot_table(index=['Test set', 'Comparator'], columns='Metric', values='Mean difference', aggfunc='first')

# %%
# Figures 4 and 5: ROC and precision–recall curves
for kind in ['roc', 'pr']:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
    for ax, (s, lab) in zip(axes, [('internal_test', 'Internal test (Hospital A)'), ('external', 'External validation (Hospital B)')]):
        y = y_all[IDX[s]]
        for m in MODELS_ORDER:
            sc = scores[s][m]
            if kind == 'roc':
                fpr, tpr, _ = roc_curve(y, sc); val = roc_auc_score(y, sc)
                ax.plot(fpr, tpr, color=COLOR[m], ls=LSTYLE[m], lw=1.6 if m.startswith('Light') else 1.2, label=f'{m} ({val:.3f})')
            else:
                pr_, rc_, _ = precision_recall_curve(y, sc); val = average_precision_score(y, sc)
                ax.plot(rc_, pr_, color=COLOR[m], ls=LSTYLE[m], lw=1.6 if m.startswith('Light') else 1.2, label=f'{m} ({val:.3f})')
        if kind == 'roc':
            ax.plot([0, 1], [0, 1], color='#aaaaaa', lw=0.8); ax.set_xlabel('1 − specificity'); ax.set_ylabel('Sensitivity')
        else:
            ax.axhline(y.mean(), color='#aaaaaa', lw=0.8); ax.set_xlabel('Recall (sensitivity)'); ax.set_ylabel('Precision (PPV)')
            ax.set_ylim(0, 0.45)
        ax.set_title(lab); ax.legend(frameon=False, fontsize=6.8, title='AUROC' if kind == 'roc' else 'AUPRC', title_fontsize=7,
                                     loc='lower right' if kind == 'roc' else 'upper right')
    fig.tight_layout()
    savefig(fig, 'Fig4_roc_curves' if kind == 'roc' else 'Fig5_precision_recall_curves')

# %%
# Figure 6: calibration (reliability) of the ML models
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
for ax, (s, lab) in zip(axes, [('internal_test', 'Internal test (Hospital A)'), ('external', 'External validation (Hospital B)')]):
    y = y_all[IDX[s]]
    for m in list(ML):
        fp, mp = calibration_curve(y, scores[s][m], n_bins=10, strategy='quantile')
        ax.plot(mp, fp, marker='o', ms=3.5, color=COLOR[m], ls=LSTYLE[m], lw=1.2, label=f'{m} (Brier {brier_score_loss(y, scores[s][m]):.4f})')
    ax.plot([0, 0.25], [0, 0.25], color='#aaaaaa', lw=0.8)
    ax.set_xlim(0, 0.25); ax.set_ylim(0, 0.25)
    ax.set_xlabel('Mean predicted risk (decile)'); ax.set_ylabel('Observed positive fraction'); ax.set_title(lab)
    ax.legend(frameon=False, fontsize=6.8, loc='upper left')
fig.tight_layout()
savefig(fig, 'Fig6_calibration')

# %%
# Figure 8: (a) utility vs. threshold on validation; (b) alarm burden vs. patient sensitivity trade-off (external)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax = axes[0]
for m in list(ML):
    cand, us = util_curves[m]
    q_ = np.array([(scores['validation'][m] >= c).mean() for c in cand]) * 100
    ax.plot(q_, us, color=COLOR[m], ls=LSTYLE[m], lw=1.4, label=m)
    k = np.argmax(us); ax.plot(q_[k], us[k], 'o', color=COLOR[m], ms=5, mec='white')
ax.set_xlabel('Hours flagged as alarm (%)'); ax.set_ylabel('Normalised utility (validation)'); ax.set_xlim(0, 25)
ax.set_title('(a) Threshold selection'); ax.legend(frameon=False, fontsize=7)
ax = axes[1]
s = 'external'
for m in ['LightGBM (proposed)', 'XGBoost', 'Logistic Regression', 'NEWS (vitals)']:
    sc = scores[s][m]
    qs = np.unique(np.quantile(sc, np.linspace(0.70, 0.995, 25)))
    pts = [patient_level(IDX[s], sc, c) for c in qs]
    ax.plot([p['false_alarm_events_per_patient_day_nonseptic'] for p in pts], [100 * p['patient_sensitivity'] for p in pts],
            color=COLOR[m], ls=LSTYLE[m], marker='o', ms=3, lw=1.3, label=m)
    r = PL[(s, m)]
    ax.plot(r['false_alarm_events_per_patient_day_nonseptic'], 100 * r['patient_sensitivity'], '*', ms=11, color=COLOR[m], mec='black', mew=0.5)
ax.set_xlabel('False-alarm events per non-septic patient-day'); ax.set_ylabel('Septic patients alarmed before onset (%)')
ax.set_title('(b) Alarm burden trade-off, Hospital B (★ = θ*)'); ax.legend(frameon=False, fontsize=7, loc='lower right')
fig.tight_layout()
savefig(fig, 'Fig8_threshold_and_alarm_burden')

# %%
# Figure 9: timeliness of detection for the proposed model
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
for k, (s, lab) in enumerate([('internal_test', 'Internal (A)'), ('external', 'External (B)')]):
    lt = PL[(s, 'LightGBM (proposed)')]['lead_times']
    bins = np.append(np.arange(0, 74, 4), 400)
    h_, _ = np.histogram(np.minimum(lt, 399), bins=bins)
    xs = np.arange(len(h_)) * 4
    axes[0].step(np.append(xs, xs[-1] + 4), np.append(100 * h_ / len(lt), 100 * h_[-1] / len(lt)), where='post',
                 color=PALETTE[k], lw=1.8, ls='-' if k == 0 else '--', label=f'{lab}, n={len(lt)} detected')
    n_sep = int(pat.loc[np.unique(raw.patient.values[IDX[s]]), 'septic'].sum())
    hrs = np.arange(0, 49)
    axes[1].plot(hrs, [100 * (lt >= h).sum() / n_sep for h in hrs], color=PALETTE[k], lw=1.8, ls='-' if k == 0 else '--', label=lab)
axes[0].set_xticks([0, 12, 24, 36, 48, 60, 72]); axes[0].set_xticklabels(['0', '12', '24', '36', '48', '60', '≥72'])
axes[0].set_xlabel('Lead time of first alarm before onset (h, 4-h bins)'); axes[0].set_ylabel('Detected septic patients (%)'); axes[0].legend(frameon=False)
axes[0].set_title('(a) Distribution of warning lead time')
axes[1].set_xlabel('Required warning horizon (h before onset)'); axes[1].set_ylabel('Septic patients warned (%)')
axes[1].axvline(6, color='#888', lw=0.8, ls=':'); axes[1].set_title('(b) Patients warned at least h hours early'); axes[1].legend(frameon=False)
fig.tight_layout()
savefig(fig, 'Fig9_detection_lead_time')

# %% [markdown]
# ## 8. Ablation study and alarm management
# Each configuration re-trains LightGBM with the selected hyper-parameters (early stopping on validation) and selects its own
# θ* on validation. The *vitals + laboratory* row quantifies what the framework would gain if laboratory results were streamed.

# %%
def run_config(name, kw):
    Xc = build_features(raw, **kw) if kw is not None else X_all
    p = {k: v for k, v in LGB_PARAMS.items() if k != 'n_estimators'}; p['n_estimators'] = 3000
    m = lgb.LGBMClassifier(**p)
    m.fit(Xc.values[IDX['train']], ytr, eval_set=[(Xc.values[IDX['validation']], yva)], eval_metric='binary_logloss',
          callbacks=[lgb.early_stopping(100, verbose=False)])
    sv = m.predict_proba(Xc.values[IDX['validation']])[:, 1]
    thr = best_threshold(sv, U['validation'])[0]
    row = {'Configuration': name, 'Features': Xc.shape[1]}
    for s, lab in [('internal_test', 'A'), ('external', 'B')]:
        sc = m.predict_proba(Xc.values[IDX[s]])[:, 1]; y = y_all[IDX[s]]
        row[f'AUROC ({lab})'] = round(roc_auc_score(y, sc), 3); row[f'AUPRC ({lab})'] = round(average_precision_score(y, sc), 3)
        row[f'Utility ({lab})'] = round(normalized_utility(sc >= thr, U[s]), 3)
    print(row)
    return row

ablation_rows = [
    run_config('Current values + context only', dict(use_vitals_windows=False, use_missingness=False, use_24h=False)),
    run_config('+ measurement-process features', dict(use_vitals_windows=False, use_missingness=True, use_24h=False)),
    run_config('+ 6-h temporal window features', dict(use_vitals_windows=True, use_missingness=True, use_24h=False)),
    run_config('Full framework (+ 24-h context) [proposed]', None),
    run_config('Full framework + laboratory values (reference)', dict(use_labs=True)),
]

# %%
# Alarm management: causal exponential smoothing of the risk and k-of-n persistence rules
def ema_by_patient(idx, s, alpha):
    keys = raw.patient.values[idx]
    return pd.Series(s).groupby(keys, sort=False).transform(lambda x: x.ewm(alpha=alpha, adjust=False).mean()).values

def persist_by_patient(idx, s, thr, k):
    keys = raw.patient.values[idx]
    a = pd.Series((s >= thr).astype(float))
    return (a.groupby(keys, sort=False).rolling(k, min_periods=k).sum().reset_index(level=0, drop=True).sort_index().values >= k)

alarm_rows = []
m = 'LightGBM (proposed)'
for rule, alpha, k in [('Raw risk ≥ θ* (proposed default)', None, 1), ('EMA-smoothed risk (α = 0.5)', 0.5, 1),
                       ('EMA-smoothed risk (α = 0.3)', 0.3, 1), ('Raw risk ≥ θ for 2 consecutive hours', None, 2)]:
    sv = scores['validation'][m] if alpha is None else ema_by_patient(IDX['validation'], scores['validation'][m], alpha)
    if k == 1:
        thr = best_threshold(sv, U['validation'])[0]
    else:
        cand = np.unique(np.quantile(sv, np.linspace(0.5, 0.999, 120)))
        us = [normalized_utility(persist_by_patient(IDX['validation'], sv, c, k), U['validation']) for c in cand]
        thr = cand[int(np.argmax(us))]
    row = {'Alarm rule': rule}
    for s, lab in [('internal_test', 'A'), ('external', 'B')]:
        sc = scores[s][m] if alpha is None else ema_by_patient(IDX[s], scores[s][m], alpha)
        if k == 1:
            alarm = sc >= thr; pl = patient_level(IDX[s], sc, thr)
        else:
            alarm = persist_by_patient(IDX[s], sc, thr, k); pl = patient_level(IDX[s], alarm.astype(float), 0.5)
        row[f'Utility ({lab})'] = round(normalized_utility(alarm, U[s]), 3)
        row[f'Patients detected ({lab}, %)'] = round(100 * pl['patient_sensitivity'], 1)
        row[f'False-alarm events / non-septic patient-day ({lab})'] = round(pl['false_alarm_events_per_patient_day_nonseptic'], 2)
    alarm_rows.append(row); print(row)

table7a = savetab(pd.DataFrame(ablation_rows), 'Table9a_feature_ablation')
table7b = savetab(pd.DataFrame(alarm_rows), 'Table9b_alarm_management')
display(table7a); display(table7b)

# %% [markdown]
# ## 9. Explainability (SHAP)

# %%
rng = np.random.default_rng(SEED)
shap_idx = rng.choice(IDX['external'], 6000, replace=False)
Xs = X_all.iloc[shap_idx]
explainer = shap.TreeExplainer(lgbm)
sv = explainer.shap_values(Xs)
sv = sv[1] if isinstance(sv, list) else sv
imp = pd.DataFrame({'Feature': FEATURES, 'Mean |SHAP|': np.abs(sv).mean(0)}).sort_values('Mean |SHAP|', ascending=False)
gain = pd.Series(lgbm.booster_.feature_importance('gain'), index=FEATURES)
imp['Gain importance (%)'] = (100 * imp.Feature.map(gain) / gain.sum()).round(2)
imp['Rank'] = np.arange(1, len(imp) + 1)
table10 = savetab(imp.head(20)[['Rank', 'Feature', 'Mean |SHAP|', 'Gain importance (%)']].round(4), 'Table7_top20_shap_features')

plt.figure()
shap.summary_plot(sv, Xs, feature_names=FEATURES, max_display=20, show=False, plot_size=(7.2, 6.2))
fig = plt.gcf(); fig.axes[0].set_title('SHAP values of the proposed model (6,000 Hospital B patient-hours)', fontsize=9.5)
savefig(fig, 'Fig7_shap_summary')
table10

# %% [markdown]
# ## 10. Real-time streaming simulation and latency benchmark
# `StreamingVitalMonitor` receives one hourly observation at a time per bed, updates the patient's buffer, recomputes the
# causal feature vector for the newest hour with the *same* `build_features` function, scores it and applies the alarm
# rule. Feature vectors produced online are compared with the offline batch features to prove the absence of look-ahead.

# %%
class StreamingVitalMonitor:
    def __init__(self, model, threshold, history_hours=24):
        self.model, self.thr, self.H = model, threshold, history_hours
        self.buffers = {}       # bed/patient id -> list of raw hourly rows
        self.state = {}         # carry-over of last observation times for buffer truncation
    def update(self, row):
        """row: dict with patient, ICULOS, vitals and context; returns (risk, alarm, feature_vector)."""
        buf = self.buffers.setdefault(row['patient'], [])
        buf.append(row)
        hist = pd.DataFrame(buf)
        feats = build_features(hist).iloc[[-1]]
        risk = float(self.model.predict_proba(feats.values)[0, 1])
        return risk, risk >= self.thr, feats

rng = np.random.default_rng(SEED + 1)
stream_patients = rng.choice(np.unique(raw.patient.values[IDX['external']]), 60, replace=False)
cols = ['patient', 'ICULOS', 'Age', 'Gender', 'HospAdmTime'] + VITALS
mon = StreamingVitalMonitor(lgbm, THR['LightGBM (proposed)'])
lat_feat, lat_inf, max_abs_diff, n_updates = [], [], 0.0, 0
for p in stream_patients:
    rows_p = raw.loc[raw.patient == p, cols]
    for ridx, r in rows_p.iterrows():
        t0 = time.perf_counter()
        buf = mon.buffers.setdefault(p, []); buf.append(r.to_dict())
        f = build_features(pd.DataFrame(buf)).iloc[[-1]]
        t1 = time.perf_counter()
        risk = mon.model.predict_proba(f.values)[0, 1]
        t2 = time.perf_counter()
        lat_feat.append((t1 - t0) * 1e3); lat_inf.append((t2 - t1) * 1e3)
        ref = X_all.loc[ridx].values
        diff = np.nanmax(np.abs(np.nan_to_num(f.values[0], nan=-999) - np.nan_to_num(ref, nan=-999)))
        max_abs_diff = max(max_abs_diff, diff); n_updates += 1
print(f'{n_updates} streamed updates from {len(stream_patients)} patients; max |online - offline| feature difference = {max_abs_diff:.2e}')
assert max_abs_diff < 1e-3

# throughput of batch scoring (e.g. one hourly tick of a large hospital)
lat_rows = []
for name in list(ML):
    mdl = ML[name]; xb = X_all.values[IDX['external'][:1]]
    for _ in range(20): mdl.predict_proba(xb)
    ts_ = []
    for _ in range(300):
        t0 = time.perf_counter(); mdl.predict_proba(xb); ts_.append((time.perf_counter() - t0) * 1e3)
    xb = X_all.values[IDX['external'][:10000]]
    t0 = time.perf_counter(); mdl.predict_proba(xb); tb = time.perf_counter() - t0
    size = len(pickle.dumps(mdl)) / 1e6
    lat_rows.append({'Model': name, 'Single-patient inference latency, ms (median)': round(np.median(ts_), 2),
                     'p95 latency, ms': round(np.percentile(ts_, 95), 2),
                     'Batch throughput (patient-hours/s)': f'{10000 / tb:,.0f}', 'Serialized model size (MB)': round(size, 2)})
table8 = pd.DataFrame(lat_rows)
stream_row = pd.DataFrame([{'Model': 'Streaming pipeline (feature update + LightGBM)',
                            'Single-patient inference latency, ms (median)': round(np.median(np.array(lat_feat) + np.array(lat_inf)), 2),
                            'p95 latency, ms': round(np.percentile(np.array(lat_feat) + np.array(lat_inf), 95), 2),
                            'Batch throughput (patient-hours/s)': '—', 'Serialized model size (MB)': '—'}])
table8 = savetab(pd.concat([table8, stream_row], ignore_index=True), 'Table10_computational_performance')
stream_summary = {'n_updates': n_updates, 'n_patients': len(stream_patients), 'max_abs_feature_diff': float(max_abs_diff),
                  'feature_ms_median': float(np.median(lat_feat)), 'inference_ms_median': float(np.median(lat_inf)),
                  'total_ms_p95': float(np.percentile(np.array(lat_feat) + np.array(lat_inf), 95)),
                  'hardware': f'{N_JOBS}-core CPU (cloud VM), no GPU'}
print(stream_summary)
table8

# %% [markdown]
# ## 11. Patient case study and export

# %%
# Figure 10: two external-validation patients streamed hour by hour
def case_plot(ax_top, ax_bot, p, title):
    r = raw[raw.patient == p]; i = r.index.values
    risk = lgbm.predict_proba(X_all.loc[i].values)[:, 1]
    hrs = r.ICULOS.values
    for v, c, ls in [('HR', PALETTE[7], '-'), ('Resp', PALETTE[0], '--'), ('SBP', PALETTE[2], '-.'), ('O2Sat', PALETTE[6], ':')]:
        ax_top.plot(hrs, r[v].ffill(), color=c, ls=ls, lw=1.2, label=v)
    ax_bot.plot(hrs, risk, color='#191919', lw=1.6, label='Predicted risk')
    ax_bot.axhline(THR['LightGBM (proposed)'], color=PALETTE[1], lw=1, ls='--', label='Alarm threshold θ*')
    ax_bot.fill_between(hrs, 0, 1, where=risk >= THR['LightGBM (proposed)'], color=PALETTE[1], alpha=0.12, lw=0, transform=ax_bot.get_xaxis_transform())
    ts_ = pat.loc[p, 't_sepsis']
    if not np.isnan(ts_):
        onset = hrs[0] + ts_
        for a in (ax_top, ax_bot):
            a.axvline(onset, color='#444', lw=1); a.axvline(onset - 6, color='#444', lw=0.8, ls=':')
        ax_top.text(onset, ax_top.get_ylim()[1], ' onset', fontsize=7, va='top')
    ax_top.set_title(title, fontsize=9); ax_top.legend(frameon=False, ncol=4, fontsize=6.5, loc='upper left')
    ax_bot.set_xlabel('Hours since ICU admission'); ax_bot.set_ylabel('Risk'); ax_bot.set_ylim(0, max(0.3, risk.max() * 1.1))
    ax_bot.legend(frameon=False, fontsize=6.5, loc='upper left')

ext_p = pat.loc[np.unique(raw.patient.values[IDX['external']])]
r_ = PL[('external', 'LightGBM (proposed)')]
cands = ext_p[(ext_p.septic == 1) & (ext_p.t_sepsis.between(24, 60))].index
lead_df = patient_level(IDX['external'], scores['external']['LightGBM (proposed)'], THR['LightGBM (proposed)'])
sep_case = None
for p in cands:
    rr = raw[raw.patient == p]; sc = lgbm.predict_proba(X_all.loc[rr.index].values)[:, 1]
    fa = np.where(sc >= THR['LightGBM (proposed)'])[0]
    if len(fa) and 4 <= pat.loc[p, 't_sepsis'] - fa[0] <= 10:
        sep_case = p; break
if sep_case is None:
    sep_case = cands[0]
non_case = ext_p[(ext_p.septic == 0) & (ext_p.los.between(48, 80))].sample(1, random_state=SEED).index[0]
fig, axes = plt.subplots(2, 2, figsize=(10, 4.8), sharex='col', gridspec_kw={'height_ratios': [1.4, 1]})
case_plot(axes[0, 0], axes[1, 0], sep_case, f'(a) Septic patient {sep_case} (Hospital B)')
case_plot(axes[0, 1], axes[1, 1], non_case, f'(b) Non-septic patient {non_case} (Hospital B)')
axes[0, 0].set_ylabel('Vital value'); fig.tight_layout()
savefig(fig, 'Fig10_case_study')

# %%
# Figure 1: framework architecture (drawn last so it can quote measured numbers)
fig, ax = plt.subplots(figsize=(11, 3.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 3.6); ax.axis('off')
boxes = [(0.1, 'Sensing layer', 'Bedside monitors /\nwearables\nHR, SpO$_2$, Temp,\nSBP, MAP, DBP, RR', PALETTE[0]),
         (1.95, 'Ingestion & edge\npre-processing', 'Hourly aggregation\ncausal forward-fill\nmeasurement flags', PALETTE[2]),
         (3.8, 'Temporal feature\nengine', f'{len(FEATURES)} causal\nfeatures: 6-h / 24-h\nwindows, slopes,\nNEWS / qSOFA / SIRS', PALETTE[3]),
         (5.65, 'ML risk engine', 'LightGBM\n(native missing-\nvalue handling)\nrisk p(sepsis ≤ 6 h)', PALETTE[1]),
         (7.5, 'Alarm manager', 'Utility-optimised\nthreshold θ*\noptional smoothing /\npersistence', PALETTE[7]),
         (9.35, 'Clinician\ndashboard', 'Risk trend + alarm\nSHAP explanation\nper patient', PALETTE[6])]
for x, head, body, c in boxes:
    ax.add_patch(FancyBboxPatch((x, 0.75), 1.55, 2.3, boxstyle='round,pad=0.02,rounding_size=0.08', fc='white', ec=c, lw=1.8))
    ax.add_patch(FancyBboxPatch((x, 2.45), 1.55, 0.6, boxstyle='round,pad=0.02,rounding_size=0.08', fc=c, ec=c, lw=1.8))
    ax.text(x + 0.775, 2.75, head, ha='center', va='center', fontsize=8, color='white', weight='bold')
    ax.text(x + 0.775, 1.55, body, ha='center', va='center', fontsize=7.2, color='#191919')
for x in [1.65, 3.5, 5.35, 7.2, 9.05]:
    ax.annotate('', xy=(x + 0.3, 1.9), xytext=(x, 1.9), arrowprops=dict(arrowstyle='-|>', color='#555', lw=1.3))
ax.plot([10.125, 10.125, 6.425], [0.72, 0.45, 0.45], color='#888', lw=1, ls='--')
ax.annotate('', xy=(6.425, 0.72), xytext=(6.425, 0.45), arrowprops=dict(arrowstyle='-|>', color='#888', lw=1, ls='--'))
ax.text(8.275, 0.2, 'Feedback: confirmed diagnoses → periodic re-training / re-calibration', ha='center', fontsize=7.2, color='#555')
ax.text(5.5, 3.42, f"Streaming loop per bed, every hour  |  measured end-to-end latency ≈ {stream_summary['feature_ms_median'] + stream_summary['inference_ms_median']:.0f} ms on a {N_JOBS}-core CPU",
        ha='center', fontsize=8, color='#333')
savefig(fig, 'Fig1_framework_architecture')

# %%
# Export: all tables into one workbook + key numbers for the manuscript
with pd.ExcelWriter(TAB_DIR / 'All_tables.xlsx') as xw:
    for f in sorted(TAB_DIR.glob('*.csv')):
        pd.read_csv(f).to_excel(xw, sheet_name=f.stem[:31], index=False)

summary = {'versions': versions, 'n_features': len(FEATURES), 'thresholds': {k: float(v) for k, v in THR.items()},
           'lgb_params': {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in LGB_PARAMS.items()},
           'stream': stream_summary, 'case_septic': sep_case, 'case_nonseptic': non_case,
           'fit_time_s': fit_time, 'bootstrap_B': B_BOOT}
(TAB_DIR / 'key_results.json').write_text(json.dumps(summary, indent=1, default=str))
print(json.dumps(summary, indent=1, default=str)[:3000])
print(sorted(p.name for p in FIG_DIR.glob('*.png')))
print(sorted(p.name for p in TAB_DIR.glob('*')))
