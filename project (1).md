# SilentCode — AI-Powered Proactive Deterioration Detection for Hospital Ward Patients

> **Hackathon:** Clash of the Claws 2026 (OpenClaw Platform)
> **Team:** Coding Ghouls 007 — RV College of Engineering
> **Themes:** Theme 3: Productivity Platforms · Theme 1: GenAI Research (Multi-Theme)
>
> **Project Presentation**: [Google Slides Link](https://docs.google.com/presentation/d/1dfZ80yYiMng3y2kPVMLiTXZHaeObIXgO/edit?slide=id.g3e7b55a5b64_1_11#slide=id.g3e7b55a5b64_1_11)
> **Video Demonstration**: [Drive Video Link](https://drive.google.com/file/d/1zskdaOfh1loYyPWpU_-y4HMxsK0fKdGl/view)

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Solution Overview](#2-solution-overview)
3. [Dataset](#3-dataset)
4. [Dataset Schema Reference](#4-dataset-schema-reference)
5. [Feature Engineering Plan](#5-feature-engineering-plan)
6. [ML Model](#6-ml-model)
7. [System Architecture](#7-system-architecture)
8. [OpenClaw Agent Design](#8-openclaw-agent-design)
9. [Claude API Integration](#9-claude-api-integration)
10. [Alert Delivery](#10-alert-delivery)
11. [Implementation Roadmap](#11-implementation-roadmap)
12. [Evaluation Criteria Alignment](#12-evaluation-criteria-alignment)
13. [Key References](#13-key-references)

---

## 1. Problem Statement

General ward patients deteriorate gradually. Nurses perform vital sign checks approximately every **4 hours**. The gap between the pace of deterioration and the frequency of manual checks is where preventable deaths occur.

Three specific failure modes drive this:

| Failure Mode | Evidence |
|---|---|
| **Point-in-time scoring** | NEWS2 evaluates a single snapshot. A patient whose RR climbed from 14 → 22 over 90 min scores identically to one stable at 22. |
| **Incomplete data entry** | 41% of deteriorating patients had incomplete vital sign records at the time of the event *(Downey et al., BMJ Open, 2019)* |
| **Alert fatigue** | Nurses dismissed 87% of monitor alarms without acting, having learned most are false positives *(Liu et al., npj Digital Medicine, 2020)* |

**Target outcome:** Detect deterioration **3–5 hours earlier** than rule-based systems by modelling the *trajectory* of vitals rather than point-in-time values.

---

## 2. Solution Overview

SilentCode is an OpenClaw-powered AI agent that:

1. Ingests simulated real-time patient vitals every **5 minutes** for a 20-patient ward.
2. Computes a rolling **deterioration probability (0–1)** per patient using a trained **LightGBM** model.
3. When risk exceeds **0.65**, automatically triggers a **Claude API** narrative generator.
4. Dispatches a plain-language clinical alert directly to the **ward nurse's WhatsApp** — no app to open, no dashboard to check.

```
Bedside Monitor Simulator
        │  (JSON vitals every 5 min)
        ▼
OpenClaw Agent Loop (HEARTBEAT.md: 5-min tick)
        │
        ▼
LightGBM Risk Model  ──► Risk Score  ──► [>0.65?] ──► Claude API Narrative
                                                              │
                                                              ▼
                                                   WhatsApp Alert → Nurse
```

---

## 3. Dataset

**Source:** MIMIC-IV (Medical Information Mart for Intensive Care IV)
**Provider:** MIT Laboratory for Computational Physiology
**License:** Freely available under a PhysioNet Data Use Agreement
**Reference:** Johnson A.E.W. et al. (2023). *MIMIC-IV: A freely accessible electronic health record dataset.* Scientific Data.

### Dataset Subset Used (Hackathon MVP)

| Parameter | Value |
|---|---|
| Patient sample | 100 unique patients |
| Total admissions | 275 |
| ICU stays | 140 |
| Chart event recordings | 668,862 rows |
| Lab event recordings | 107,727 rows |
| Prescription records | 18,087 rows |
| Microbiology events | 2,899 rows |
| Transfer events | 1,190 rows |
| Diagnoses (ICD coded) | 4,506 rows |

---

## 4. Dataset Schema Reference

This section documents every table used in the project, its row count in the provided subset, and the columns relevant to feature engineering.

---

### 4.1 `patients.csv` — 100 rows

Core patient demographics. Used to compute age and to join all other tables.

| Column | Type | Notes |
|---|---|---|
| `subject_id` | int | Primary key. Present in every table. |
| `gender` | str | M / F |
| `anchor_age` | int | Age at `anchor_year`. Used as a static feature. |
| `anchor_year` | int | Shifted reference year (MIMIC de-identification). |
| `anchor_year_group` | str | Decade group (e.g., "2011 - 2013"). |
| `dod` | date | Date of death (NaN if alive). Used to construct mortality labels. |

---

### 4.2 `admissions.csv` — 275 rows

One row per hospital admission. Provides the outcome label anchor and admission metadata.

| Column | Type | Notes |
|---|---|---|
| `subject_id` | int | FK → patients |
| `hadm_id` | int | Hospital admission ID. Present in most tables. |
| `admittime` | datetime | Admission timestamp |
| `dischtime` | datetime | Discharge timestamp |
| `deathtime` | datetime | In-hospital death time (NaN if survived) |
| `admission_type` | str | e.g., URGENT, ELECTIVE, EW EMER |
| `admission_location` | str | Entry point (ED, transfer, etc.) |
| `discharge_location` | str | e.g., HOME, DIED, SNF |
| `insurance` | str | Payer type |
| `hospital_expire_flag` | int | **1 = died in hospital.** Key outcome label. |

> **Label construction:** `hospital_expire_flag == 1` or presence of an unplanned ICU transfer within 6 hours of a chart window → positive deterioration label.

---

### 4.3 `icustays.csv` — 140 rows

One row per ICU stay. Unplanned ICU transfers are a primary positive label for deterioration.

| Column | Type | Notes |
|---|---|---|
| `subject_id` | int | FK → patients |
| `hadm_id` | int | FK → admissions |
| `stay_id` | int | ICU stay ID. Used to join chartevents, inputevents, outputevents, procedureevents. |
| `first_careunit` | str | e.g., Neuro SICU, MICU, CCU |
| `last_careunit` | str | Unit at discharge from ICU |
| `intime` | datetime | ICU admission time |
| `outtime` | datetime | ICU discharge time |
| `los` | float | Length of ICU stay in days |

---

### 4.4 `transfers.csv` — 1,190 rows

Every patient location event. Used to identify **ward → ICU transitions** (deterioration events).

| Column | Type | Notes |
|---|---|---|
| `subject_id` | int | FK → patients |
| `hadm_id` | int | FK → admissions |
| `transfer_id` | int | Unique transfer event |
| `eventtype` | str | admit / transfer / discharge |
| `careunit` | str | Ward or ICU unit name |
| `intime` | datetime | Time patient entered this unit |
| `outtime` | datetime | Time patient left this unit |

> **Usage:** A row where `eventtype == 'transfer'` and `careunit` is an ICU unit, and the *previous* careunit was a general ward, marks a **deterioration event** for labelling.

---

### 4.5 `services.csv` — 319 rows

Clinical service assignment (e.g., Medicine, Surgery, Neurology). Used as a static categorical feature.

| Column | Notes |
|---|---|
| `subject_id`, `hadm_id` | Join keys |
| `transfertime` | When service changed |
| `prev_service` | Prior service |
| `curr_service` | Current service — used as admission-level feature |

---

### 4.6 `diagnoses_icd.csv` — 4,506 rows

ICD-9/10 coded diagnoses. Used to construct comorbidity features (Charlson score, sepsis flag, etc.).

| Column | Notes |
|---|---|
| `subject_id`, `hadm_id` | Join keys |
| `seq_num` | Priority rank of diagnosis (1 = primary) |
| `icd_code` | ICD code string |
| `icd_version` | 9 or 10 |

> **Feature derivation:** Group ICD codes into comorbidity flags: cardiac disease, respiratory disease, renal failure, diabetes, malignancy, sepsis. These are static per-admission features in the LightGBM model.

---

### 4.7 `procedures_icd.csv` — 722 rows

ICD-coded procedures. Provides context on surgical/procedural complexity.

| Column | Notes |
|---|---|
| `subject_id`, `hadm_id` | Join keys |
| `seq_num` | Procedure priority |
| `chartdate` | Date of procedure |
| `icd_code`, `icd_version` | Procedure code |

---

### 4.8 `prescriptions.csv` — 18,087 rows

Active medications. Vasopressor and antibiotic prescriptions are signals of deterioration.

| Column | Notes |
|---|---|
| `subject_id`, `hadm_id` | Join keys |
| `starttime`, `stoptime` | Active medication window |
| `drug` | Drug name (free text) — filter for vasopressors, broad-spectrum ABx |
| `drug_type` | MAIN / ADDITIVE / BASE |
| `dose_val_rx`, `dose_unit_rx` | Dose |
| `route` | IV, PO, etc. |
| `doses_per_24_hrs` | Frequency |

> **Feature derivation:** Binary flags: `on_vasopressor`, `on_antibiotics`, `on_sedation` at each 5-minute window.

---

### 4.9 `chartevents.csv` — 668,862 rows

**Primary vital signs table.** The core input to the LightGBM model. Each row is one charted value for one patient at one time.

| Column | Notes |
|---|---|
| `subject_id`, `hadm_id`, `stay_id` | Join keys |
| `charttime` | **Timestamp of measurement** — used to build 5-min rolling windows |
| `itemid` | FK → d_items. Identifies the measurement type. |
| `value` | String value (raw) |
| `valuenum` | Numeric value — use this for ML features |
| `valueuom` | Unit of measure |
| `warning` | 1 if value flagged as out of range |

**Key `itemid` values for vitals** (from `d_items`):

| Vital Sign | itemid(s) | Unit |
|---|---|---|
| Heart Rate | 220045 | bpm |
| Respiratory Rate | 220210, 224690 | insp/min |
| SpO2 (Pulse Ox) | 220277 | % |
| Systolic BP | 220179, 224167 | mmHg |
| Diastolic BP | 220180 | mmHg |
| Mean Arterial Pressure | 220052, 225312 | mmHg |
| Temperature (°C) | 223762 | °C |
| Temperature (°F) | 223761 | °F |
| GCS Total | 220739 | — |

---

### 4.10 `d_items.csv` — 4,014 rows

Dictionary of all chartable items. Used to look up `itemid → label` mappings for vitals selection.

| Column | Notes |
|---|---|
| `itemid` | PK |
| `label` | Human-readable name |
| `abbreviation` | Short name |
| `linksto` | Table where values are stored (chartevents, inputevents, etc.) |
| `category` | e.g., Routine Vital Signs, Labs, IV Medications |
| `unitname` | Standard unit |
| `lownormalvalue`, `highnormalvalue` | Normal range — used for deviation features |

---

### 4.11 `labevents.csv` — 107,727 rows

Lab results. WBC, lactate, creatinine, and haemoglobin are the most predictive for deterioration.

| Column | Notes |
|---|---|
| `subject_id`, `hadm_id` | Join keys |
| `charttime` | Lab result time |
| `itemid` | FK → d_labitems |
| `valuenum` | Numeric result |
| `flag` | "abnormal" if out of reference range |
| `ref_range_lower`, `ref_range_upper` | Normal range for deviation feature |

---

### 4.12 `d_labitems.csv` — 1,622 rows

Dictionary of lab test items.

| Column | Notes |
|---|---|
| `itemid` | PK |
| `label` | Test name (e.g., "Lactate", "White Blood Cells") |
| `fluid` | Specimen type (Blood, Urine, CSF) |
| `category` | Lab category |

**Key lab itemids for the model:**

| Lab | itemid | Use |
|---|---|---|
| WBC | 51301 | Infection/sepsis marker |
| Lactate | 50813 | Tissue hypoperfusion |
| Creatinine | 50912 | Renal function |
| Haemoglobin | 51222 | Anaemia |
| Sodium | 50983 | Electrolyte imbalance |
| Potassium | 50971 | Electrolyte imbalance |

---

### 4.13 `inputevents.csv` — 20,404 rows

IV fluid and medication inputs to ICU patients. Fluid balance is a deterioration indicator.

| Column | Notes |
|---|---|
| `subject_id`, `hadm_id`, `stay_id` | Join keys |
| `starttime`, `endtime` | Infusion window |
| `itemid` | FK → d_items |
| `amount`, `amountuom` | Volume infused |
| `rate`, `rateuom` | Infusion rate |
| `ordercategoryname` | e.g., Fluids, Medications |

---

### 4.14 `outputevents.csv` — 9,362 rows

Urine output and drain outputs. Low urine output (oliguria < 0.5 mL/kg/hr) is a sepsis criterion.

| Column | Notes |
|---|---|
| `subject_id`, `hadm_id`, `stay_id` | Join keys |
| `charttime` | Measurement time |
| `itemid` | FK → d_items |
| `value`, `valueuom` | Output volume |

---

### 4.15 `procedureevents.csv` — 1,468 rows

Bedside procedures (e.g., intubation, arterial line insertion). Presence of certain procedures indicates severity.

| Column | Notes |
|---|---|
| `subject_id`, `hadm_id`, `stay_id` | Join keys |
| `starttime`, `endtime` | Procedure window |
| `itemid` | FK → d_items |
| `ordercategoryname` | Procedure category |
| `statusdescription` | e.g., FinishedRunning |

---

### 4.16 `microbiologyevents.csv` — 2,899 rows

Culture results and antibiotic sensitivity data. Positive cultures flag active infection.

| Column | Notes |
|---|---|
| `subject_id`, `hadm_id` | Join keys |
| `chartdate`, `charttime` | Sample collection time |
| `spec_type_desc` | Specimen type (Blood, Urine, Sputum) |
| `test_name` | Test performed |
| `org_name` | Organism isolated (NaN = no growth) |
| `ab_name` | Antibiotic tested |
| `interpretation` | S / R / I (Sensitive / Resistant / Intermediate) |

> **Feature derivation:** Binary flag `positive_culture` per admission window.

---

## 5. Feature Engineering Plan

For each patient and each 5-minute scoring window, the model receives **47 features** grouped into four categories.

### 5.1 Current Vitals (7 features)
Heart Rate, Respiratory Rate, SpO2, Systolic BP, Diastolic BP, MAP, Temperature — most recent value in the window.

### 5.2 Trajectory Deltas (21 features)
For each of the 7 vitals: Δ at 30 min, Δ at 60 min, Δ at 90 min = 21 delta features. These are the primary differentiator over point-in-time tools like NEWS2.

```python
# Example delta calculation
df['hr_delta_30'] = df['heart_rate'] - df.groupby('subject_id')['heart_rate'].shift(6)   # 6 × 5-min = 30 min
df['hr_delta_60'] = df['heart_rate'] - df.groupby('subject_id')['heart_rate'].shift(12)
df['hr_delta_90'] = df['heart_rate'] - df.groupby('subject_id')['heart_rate'].shift(18)
```

### 5.3 Deviation from Personal Baseline (7 features)
For each vital: `(current_value − patient_median) / patient_std` — captures patient-specific abnormality.

### 5.4 Cross-Feature Interaction & Static Features (12 features)
- Shock Index: `HR / Systolic_BP`
- SpO2:FiO2 approximation
- NEWS2 score (computed for comparison baseline)
- Age, gender, admission type
- Comorbidity flags: cardiac, respiratory, renal, diabetes, sepsis, malignancy
- Active vasopressor flag
- Hours since admission

### 5.5 Label Definition
**Positive (1):** Any of the following within **6 hours** of the scoring window:
- Unplanned ward → ICU transfer (from `transfers.csv`)
- Rapid Response Call (approximated from `services.csv` escalations)
- In-ward mortality (`hospital_expire_flag == 1` from `admissions.csv`)

**Negative (0):** Stable patients matched by admission type and baseline NEWS2 score.

---

## 6. ML Model

### Architecture
**Algorithm:** LightGBM (gradient boosted trees)
**Why LightGBM:** Fast training on tabular data, natively handles missing vitals (common in ward settings), produces calibrated probability outputs, and supports SHAP-based explainability for feature importances passed to Claude.

### Training Configuration
```python
import lightgbm as lgb

params = {
    'objective': 'binary',
    'metric': 'auc',
    'learning_rate': 0.05,
    'num_leaves': 63,
    'min_data_in_leaf': 20,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'scale_pos_weight': 10,   # class imbalance — ~10:1 negative:positive
    'verbose': -1
}
```

### Target Performance
| Metric | Target | Benchmark (Churpek et al. 2016, NEWS2) |
|---|---|---|
| AUROC | ≥ 0.85 | 0.74 (NEWS2 rule-based) |
| Sensitivity | ≥ 80% | — |
| Specificity | ≥ 90% | — |

### Validation Strategy
- 5-fold time-series cross-validation (no future leakage)
- Hold-out: final 20% of admissions by time
- SHAP values computed per prediction for alert narrative generation

---

## 7. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│ LAYER 1 — SOURCES                                               │
│  Vitals Simulator (JSON)  │  Lab Results (JSON)  │  Shift Data  │
└─────────────────┬───────────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────────┐
│ LAYER 2 — INGEST                                                │
│  HL7-compatible stream parser                                   │
│  5-minute rolling window builder                                │
│  NLP feature extractor (nursing notes)                          │
└─────────────────┬───────────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────────┐
│ LAYER 3 — OPENCLAW AGENT LOOP                                   │
│  SOUL.md  (clinical observer persona)                           │
│  HEARTBEAT.md  (5-min tick scheduler)                           │
│  Patient state manager (20 patients in memory)                  │
└──────────┬────────────────────────────────────────────────────┬─┘
           │ score_all_patients()                               │
┌──────────▼──────────────┐                        ┌───────────▼──────────────┐
│ LAYER 4a — RISK MODEL   │                        │ LAYER 4b — NARRATIVE     │
│  LightGBM inference     │  score > 0.65 →        │  Top SHAP features →     │
│  SHAP explainer         │ ─────────────────────► │  Claude API              │
│  Risk score 0–1         │                        │  3-sentence alert        │
└─────────────────────────┘                        └───────────┬──────────────┘
                                                               │
┌──────────────────────────────────────────────────────────────▼──────────────┐
│ LAYER 5 — ALERT DISPATCH                                                     │
│  OpenClaw WhatsApp Adapter → Ward Nurse Phone                                │
│  Ward Dashboard (HTML)   → Charge Nurse Screen                               │
│  Escalation Channel      → On-call Doctor (if score > 0.85)                 │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 8. OpenClaw Agent Design

### SOUL.md — Agent Persona
```markdown
You are SilentCode, a silent clinical observer embedded in the ward.
You have no ego and no bedside manner. You observe numbers.
You do not speculate beyond the data. You do not diagnose.
You identify deterioration trajectories and describe them plainly
to the nurse who must act. Every word you generate costs a nurse's attention.
Use it only when you are certain something is wrong.
```

### HEARTBEAT.md — Scheduler
```markdown
TICK: every 300 seconds (5 minutes)
FOR each patient in ward:
  1. Pull latest vitals window (90 min lookback)
  2. Compute 47 features
  3. Run LightGBM inference → risk_score
  4. IF risk_score > 0.65:
       - Extract top-5 SHAP features
       - Call Claude API → alert_narrative
       - Dispatch WhatsApp alert
  5. Log score to patient state
```

### SKILL.md — Capabilities Registered
- `score_patient(subject_id, vitals_window)` → float (risk probability)
- `generate_narrative(shap_features, risk_score)` → str (alert text)
- `dispatch_alert(nurse_id, patient_id, narrative)` → bool
- `get_patient_state(subject_id)` → dict

---

## 9. Claude API Integration

When `risk_score > 0.65`, the top 5 SHAP feature importances are passed to Claude to generate a 3-sentence clinical alert:

```python
import anthropic

def generate_alert_narrative(patient_id, risk_score, top_features):
    client = anthropic.Anthropic()
    
    feature_str = "\n".join([
        f"- {feat['name']}: {feat['current_value']} {feat['unit']} "
        f"(delta_60min: {feat['delta']:+.1f}, normal: {feat['normal_range']})"
        for feat in top_features
    ])
    
    prompt = f"""You are a clinical decision support system embedded in a hospital ward.
Patient {patient_id} has a deterioration risk score of {risk_score:.2f}/1.00.

Top contributing vital sign changes:
{feature_str}

Write exactly 3 sentences for the ward nurse:
1. What is being observed (specific vitals with numbers).
2. Why this pattern is clinically concerning.
3. One immediate action the nurse should take right now.

Be specific. Use numbers. Do not hedge. Do not diagnose."""

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text
```

**Example output:**
> *"Patient in Bed 7 shows respiratory rate climbing from 16 to 24 over the past 90 minutes, with SpO2 drifting from 97% to 93% and heart rate rising from 78 to 102 bpm. This trajectory — tachypnoea with concurrent hypoxia and compensatory tachycardia — is consistent with early respiratory decompensation or pulmonary embolism. Please attend Bed 7 now to perform a full respiratory assessment and apply supplemental oxygen at 4L/min while calling the registrar."*

---

## 10. Alert Delivery

### WhatsApp Message Format
```
🔴 SilentCode Alert — Bed 7 [10:42 PM]

Risk Score: 0.78 / 1.00

[Claude narrative — 3 sentences]

↗ Trend last 90 min:
  RR: 16 → 24 insp/min
  SpO2: 97% → 93%
  HR: 78 → 102 bpm

Reply SEEN to acknowledge.
```

### Escalation Logic
| Risk Score | Action |
|---|---|
| 0.65 – 0.75 | WhatsApp to ward nurse |
| 0.75 – 0.85 | WhatsApp to ward nurse + SMS to charge nurse |
| > 0.85 | All above + call to on-call doctor via OpenClaw voice adapter |

---

## 11. Implementation Roadmap

### Phase 1 — MVP (Hackathon Demo)
- [ ] MIMIC-IV data preprocessing pipeline (pandas + feature engineering)
- [ ] LightGBM training on 100-patient subset, SHAP explainability
- [ ] Vitals stream simulator (20 patients, 3 scripted deteriorating trajectories)
- [ ] OpenClaw agent with SOUL.md, HEARTBEAT.md, SKILL.md
- [ ] Claude API narrative generator
- [ ] WhatsApp adapter (OpenClaw built-in)
- [ ] Live end-to-end demo: simulator → score → narrative → WhatsApp

### Phase 2 — Hospital Pilot
- [ ] Live HL7 FHIR integration with hospital HIS
- [ ] Real bedside monitor data ingestion
- [ ] 1–2 ward deployment, nursing staff onboarding
- [ ] Prospective performance validation

### Phase 3 — Scale
- [ ] Multi-ward, multi-hospital SaaS deployment
- [ ] Federated learning across hospital sites (privacy-preserving)
- [ ] CDSCO AI medical device registration (India)

### Phase 4 — Platform
- [ ] SDK for other alert types: fall risk, medication error, post-op complications
- [ ] EHR integrations: Epic, Practo, Medi-Cal

---

## 12. Evaluation Criteria Alignment

| Criterion | Weight | How SilentCode addresses it |
|---|---|---|
| **Working Prototype / Functionality** | 35% | End-to-end live demo: vitals simulator → LightGBM → Claude narrative → WhatsApp. Three scripted deteriorating patients caught in real time. |
| **Technical Depth** | 25% | Custom MIMIC-IV feature engineering (47 features, 2-hr rolling windows), LightGBM + SHAP pipeline, OpenClaw SKILL/HEARTBEAT/SOUL files, HL7-compatible stream parser. |
| **UX / Novelty** | 15% | Push-first WhatsApp delivery — zero new app installs. Plain-language alerts actionable in under 10 seconds. No existing product does this. |
| **Theme Relevance** | 15% | Theme 3 (AI as clinical colleague) + Theme 1 (GenAI Research). Failure to rescue costs an estimated ₹50,000 crore annually in preventable ICU admissions across India. |
| **Presentation / Docs** | 10% | SKILL.md, SOUL.md, HEARTBEAT.md, architecture diagram, MIMIC-IV training notebook, README, AI usage disclosure. |

---

## 13. Key References

- Churpek M.M. et al. (2016). Multicenter development and validation of a risk stratification tool for ward patients. *Critical Care Medicine.*
- Mao Q. et al. (2021). Multicentre validation of a sepsis prediction algorithm using only vital sign data. *Nature Medicine.*
- Downey C.L. et al. (2019). Deterioration and failure to rescue in surgical patients. *BMJ Open.*
- Liu V. et al. (2020). The timing and nature of alarm fatigue in ICU nursing. *npj Digital Medicine.*
- Sendak M. et al. (2022). Real-world integration of a sepsis deep learning technology into routine clinical care. *npj Digital Medicine.*
- Johnson A.E.W. et al. (2023). MIMIC-IV: A freely accessible electronic health record dataset. *Scientific Data, MIT.*

---

*SilentCode — Clash of the Claws 2026 · Coding Ghouls 007 · RV College of Engineering · Prizes worth ₹80,000*
