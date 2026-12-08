"""Turn the notebook's result tables into compact manuscript tables (build/docx_tables) and a JSON of every
number quoted in the manuscript text (build/K.json), so the text can never drift from the computed results."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / 'tables'; OUT = Path(__file__).resolve().parent / 'docx_tables'; OUT.mkdir(exist_ok=True)
rd = lambda n: pd.read_csv(T / f'{n}.csv')
f3 = lambda x: f'{x:.3f}'

K = {}
key = json.loads((T / 'key_results.json').read_text())
K['v'] = key['versions']; K['nfeat'] = key['n_features']; K['cores'] = key['versions']['cpu_cores']
K['stream_updates'] = key['stream']['n_updates']; K['stream_patients'] = key['stream']['n_patients']
K['stream'] = key['stream']; K['thr'] = key['thresholds']; K['lgb'] = key['lgb_params']
K['case_septic'] = key['case_septic']; K['case_nonseptic'] = key['case_nonseptic']

# Table 1
t1 = rd('Table1_cohort_characteristics'); t1.columns = ['Characteristic', 'Hospital A (development)', 'Hospital B (external validation)']
t1.to_csv(OUT / 'Table1.csv', index=False)
K['t1'] = {r.Characteristic: [r.iloc[1], r.iloc[2]] for _, r in t1.iterrows()}
K['nA'] = t1.iloc[0, 1]; K['nB'] = t1.iloc[0, 2]; K['npat'] = '40,336'

# Table 2
rd('Table2_feature_set').to_csv(OUT / 'Table2.csv', index=False)

# Table 3
rd('Table3_model_configuration').to_csv(OUT / 'Table3.csv', index=False)

# partitions
s1 = rd('Table_S1_data_partitions'); s1.to_csv(OUT / 'TableS1.csv', index=False)
P = s1.set_index('Partition')
K['ntrain'] = f"{P.loc['train', 'Patients']:,}"; K['nval'] = f"{P.loc['validation', 'Patients']:,}"; K['ntest'] = f"{P.loc['internal_test', 'Patients']:,}"
s2 = rd('Table_S2_lightgbm_grid'); s2.columns = ['num_leaves', 'min_child_samples', 'Best iteration', 'Validation AUROC', 'Validation AUPRC', 'Fit time (s)']
s2.round(3).to_csv(OUT / 'TableS2.csv', index=False)

# Tables 4/5 performance
K['perf'] = {}
for name, s in [('Table4_internal_test_performance', 'A'), ('Table5_external_validation_performance', 'B')]:
    d = rd(name); K['perf'][s] = {r.Model: r.to_dict() for _, r in d.iterrows()}
    c = pd.DataFrame({'Model': d.Model,
                      'AUROC [95% CI]': [f'{a:.3f} {b}' for a, b in zip(d.AUROC, d['AUROC 95% CI'])],
                      'AUPRC [95% CI]': [f'{a:.3f} {b}' for a, b in zip(d.AUPRC, d['AUPRC 95% CI'])],
                      'Utility [95% CI]': [f'{a:.3f} {b}' for a, b in zip(d.Utility, d['Utility 95% CI'])],
                      'Sens.': d.Sensitivity.map(f3), 'Spec.': d.Specificity.map(f3), 'PPV': d.PPV.map(f3),
                      'F1': d.F1.map(f3), 'Brier': d.Brier})
    c.to_csv(OUT / f'Table{"4" if s == "A" else "5"}.csv', index=False)

# Table 6 paired comparison -> wide
d = rd('Table6_paired_bootstrap_comparison'); K['paired'] = {}
rows = []
for (ts, comp), g in d.groupby(['Test set', 'Comparator'], sort=False):
    row = {'Test set': ts, 'Comparator': comp}
    for _, r in g.iterrows():
        row[f"{r.Metric} [95% CI]"] = f"{r['Mean difference']:+.3f} {r['95% CI']}"
        row[f"P ({r.Metric[1:]})"] = '<0.005' if r['Bootstrap P (two-sided)'] == 0 else f"{r['Bootstrap P (two-sided)']:.3f}"
        K['paired'].setdefault(ts[-2], {}).setdefault(comp, {})[r.Metric[1:]] = r.to_dict()
    rows.append(row)
w = pd.DataFrame(rows)
w = w[['Test set', 'Comparator', 'ΔAUROC [95% CI]', 'P (AUROC)', 'ΔAUPRC [95% CI]', 'P (AUPRC)', 'ΔUtility [95% CI]', 'P (Utility)']]
w.to_csv(OUT / 'Table6.csv', index=False)

# Table 7 SHAP top features (with readable descriptions)
VN = {'HR': 'heart rate', 'O2Sat': 'SpO~2~', 'Temp': 'temperature', 'SBP': 'systolic BP', 'MAP': 'mean arterial pressure',
      'DBP': 'diastolic BP', 'Resp': 'respiratory rate'}
SUF = {'mean24': '24-h mean', 'std24': '24-h SD', 'mean6': '6-h mean', 'std6': '6-h SD', 'min6': '6-h minimum',
       'max6': '6-h maximum', 'slope6': '6-h slope', 'd1': 'change vs. 1 h earlier', 'd6': 'change vs. 6 h earlier',
       'cnt6': 'no. of measurements in last 6 h', 'tsince': 'hours since last measurement', 'meas': 'measured this hour'}
SPECIAL = {'ICULOS': 'Hours since ICU admission', 'HospAdmTime': 'Hospital-to-ICU admission time', 'Age': 'Age',
           'Gender': 'Sex', 'ShockIndex': 'Shock index (HR/SBP)', 'PulsePressure': 'Pulse pressure',
           'NEWS_vital': 'Vital-sign NEWS', 'qSOFA_vital': 'Vital-sign qSOFA', 'SIRS_vital': 'Vital-sign SIRS'}
def desc(f):
    if f in SPECIAL: return SPECIAL[f]
    if f in VN: return f'Current {VN[f]}'
    v, s = f.split('_', 1); return f'{VN[v][0].upper() + VN[v][1:]}, {SUF[s]}'
d = rd('Table7_top20_shap_features').head(15)
d.insert(2, 'Description', d.Feature.map(desc))
d['Mean |SHAP|'] = d['Mean |SHAP|'].map(f3)
d.to_csv(OUT / 'Table7.csv', index=False)
K['shap'] = [{'f': f, 'd': desc(f)} for f in d.Feature]

# Table 8 patient level
d = rd('Table8_patient_level_early_warning'); K['pl'] = {}
for _, r in d.iterrows():
    K['pl'].setdefault(r['Test set'][-2], {})[r.Model] = r.to_dict()
d.columns = ['Test set', 'Model', 'Septic detected ≤ onset (%)', 'Septic alarmed in 12 h pre-onset (%)',
             'Non-septic never alarmed (%)', 'Patient PPV (%)', 'Median lead, h [IQR]', 'Alarm episodes / patient-day',
             'False-alarm episodes / non-septic patient-day']
d.to_csv(OUT / 'Table8.csv', index=False)

# Table 9 ablations
a = rd('Table9a_feature_ablation'); K['abl'] = a.to_dict('records')
for c in a.columns[2:]: a[c] = a[c].map(f3)
a.to_csv(OUT / 'Table9a.csv', index=False)
b = rd('Table9b_alarm_management'); K['alarm'] = b.to_dict('records')
for c in [b.columns[1], b.columns[4]]: b[c] = b[c].map(f3)
for c in [b.columns[3], b.columns[6]]: b[c] = b[c].map(lambda x: f'{x:.2f}')
b.columns = ['Alarm rule', 'Utility (A)', 'Detected (A, %)', 'False alarms / patient-day (A)', 'Utility (B)', 'Detected (B, %)', 'False alarms / patient-day (B)']
b.to_csv(OUT / 'Table9b.csv', index=False)

# Table 10 latency
d = rd('Table10_computational_performance'); K['lat'] = {r.Model: r.to_dict() for _, r in d.iterrows()}
d.columns = ['Model / component', 'Median latency per patient-hour (ms)', 'p95 latency (ms)', 'Batch throughput (patient-hours/s)', 'Model size (MB)']
d.to_csv(OUT / 'Table10.csv', index=False)

(Path(__file__).resolve().parent / 'K.json').write_text(json.dumps(K, indent=1, default=str, ensure_ascii=False))
print('ok', sorted(p.name for p in OUT.glob('*.csv')))
