# A Machine Learning Framework for Real-Time Patient Vital Signs Monitoring in Smart Healthcare Systems

Complete, reproducible research package: manuscript, analysis notebook, figures and tables.

| Item | Description |
|---|---|
| `Vital_Signs_Monitoring_ML_Paper.docx` | Full manuscript (abstract, introduction, related work, methods, results, discussion, conclusion, references ≤ 2023, supplementary tables) |
| `Vital_Signs_Monitoring_ML.ipynb` | Executed analysis notebook – downloads the data and produces every number, table and figure |
| `figures/` | Fig. 1–10 as 300-dpi PNG and vector PDF |
| `tables/` | Tables 1–10 and S1–S2 as CSV, all tables in `All_tables.xlsx`, key numbers in `key_results.json` |
| `build/` | Source of the notebook (`pipeline_cells.py`) and of the manuscript (`paper_content.js`, `content_methods.js`, `references.json`, `build_docx.js`) |

## Data
PhysioNet/Computing in Cardiology Challenge 2019 – *Early Prediction of Sepsis from Clinical Data*
(https://physionet.org/content/challenge-2019/1.0.0/, Open Data Commons Attribution License v1.0).
40,336 ICU patients from two hospitals (A: 20,336; B: 20,000), 1,552,210 hourly records.
The notebook downloads the 40,336 `.psv` files automatically into `data/` (≈ 320 MB, not committed).

## Reproduce
```bash
python3.11 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Vital_Signs_Monitoring_ML.ipynb
# rebuild the manuscript (Node.js + `npm install docx`)
python build/prepare_docx_inputs.py && node build/build_docx.js
```
Full run time ≈ 30 min on a 4-core CPU (no GPU required). Random seed: 2023.

## Citation of data
- Reyna MA, et al. Early prediction of sepsis from clinical data: the PhysioNet/Computing in Cardiology Challenge 2019. *Crit Care Med.* 2020;48(2):210–217.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation.* 2000;101(23):e215–e220.
