"""
Clinical domain mappings, validation rules, feature lists, and pipeline
configuration for the STCS v4.0 preprocessing pipeline.
"""

import os
import re
from pathlib import Path
import numpy as np
import pandas as pd

# =============================================================================
# PATH & PIPELINE CONFIGURATION
# =============================================================================

DATASET_VERSION = "v4.0"
DEFAULT_BASE_DATA_DIR = Path("/home/shares/ds4dh/aiidkit_project/data_new/")
BASE_DATA_DIR = Path(os.environ.get("STCS_DATA_DIR", DEFAULT_BASE_DATA_DIR))
INPUT_DIR = BASE_DATA_DIR / "parquet"

DEFAULT_OUTPUT_DIR = BASE_DATA_DIR / "processed" / DATASET_VERSION

SPLIT_RATIOS = [0.70, 0.15, 0.15]
SPLIT_RANDOM_SEED = 1234
SPLIT_STRATEGIES = ["random", "center", "temporal"]
SPLIT_TEST_CENTER = "CHUV"
MIN_TEST_SAMPLES = 10
MIN_FOLLOW_UP_DAYS = 0
MAX_FOLLOW_UP_DAYS = 3600
DELTA_FOLLOW_UP_DAYS = 30
MIN_TPX_AGE, MAX_TPX_AGE = 18, 120
MIN_TPX_DATE, MAX_TPX_DATE = "2008-01-01", "2020-12-31"
HORIZON_LIST = [30, 60, 90, 180, 360, 720, 1080, 1800, 3600]
FOLLOW_UP_LIST = [None] + list(range(0, MAX_FOLLOW_UP_DAYS + 1, DELTA_FOLLOW_UP_DAYS))

TIME_STEP_DAYS_LIST = [30]
MAX_FOLLOW_UP_YEARS = 50
ROLLING_WINDOW_DAYS = [None]

CENSORING_STRATEGIES = {
    "teav": ["death_date"],
    "classic_ml": ["death_date"],
    "longitudinal": ["death_date", "graft_loss_date"],
}

# =============================================================================
# HELPER FUNCTIONS FOR MAPPING
# =============================================================================

to_float = lambda x: float(x) if pd.notna(x) else None
to_int = lambda x: int(float(x)) if pd.notna(x) else None
to_hours = lambda x: float(x) / 60.0 if pd.notna(x) else None
yes_to_int = lambda x: 1 if str(x).lower() == "yes" else 0
pos_to_int = lambda x: 1 if str(x).lower() == "positive" else 0
first_to_int = lambda x: 0 if str(x).lower() == "first" else 1

GLOBAL_SENTINELS = [
    np.nan, pd.NA, float("nan"),
    -9999, -9999.0, -9000, -9000.0,
]
GLOBAL_NUMERIC_SENTINELS = {-9999, -9999.0, -9000, -9000.0}
INVALID_STRINGS = {"missing", "unknown", "nan", "none", ""}


def test_to_symbol(x):
    formatted = str(x).lower()
    if formatted in ["positive", "pos", "yes", "+", "1"]:
        return "+"
    elif formatted in ["negative", "neg", "no", "-", "0"]:
        return "-"
    return "?"


def banff_to_int(val: str) -> float:
    if pd.isna(val) or str(val).lower() in INVALID_STRINGS:
        return np.nan
    match = re.search(r"(\d+)$", str(val))
    if match:
        return float(match.group())
    return np.nan


# =============================================================================
# PATHOGEN GROUP CONFIGURATION
# =============================================================================

PATHOGEN_GROUPS = {
    # Bacteria groups
    "enterobacterales": ["E. coli", "Klebsiella sp", "Enterobacter", "Other enterobacteria"],
    "gn_nonfermenters": [
        "Pseudomonas aeruginosa", "Acinetobacter", "Stenotrophomonas", "Burkholderia cenocepacia",
    ],
    "gram_positive": [
        "Enterococcus", "Staph aureus", "MSSA", "MRSA", "St. coagulase negative",
        "Streptococcus sp", "Pneumococcus", "Other GP bacteria",
    ],
    "clostridium": ["Clostridium sp"],
    "other_gn_bacteria": ["Other non-enteric GN bacteria"],
    "anaerobic_bacteria": ["Other anaerobic bacteria", "Bacteroides fragilis"],
    "other_opportunistic": ["Nocardia", "Legionella", "MOTT", "M. tuberculosis group"],
    "other_bacteria": ["Haemophilus influenzae", "Actinomyces", "Other bacteria"],

    # Virus groups
    "cmv": ["CMV"],
    "herpes_viruses": ["HSV", "VZV", "EBV", "HHV6", "HHV8"],
    "hepatitis_viruses": ["HBV", "HCV"],
    "enteric_viruses": ["Noro"],
    "influenza": ["Influenza"],
    "sars_cov_2": ["SARS-CoV-2"],
    "other_resp_viruses": ["RSV", "Parainfluenza", "Metapneumovirus", "Rhinovirus", "Enterovirus"],
    "bkpyv": ["BKV"],
    "other_viruses": ["Adenovirus", "JCV", "Parvo B19", "HIV", "Other viruses"],

    # Fungi groups
    "aspergillus": ["Aspergillus fumigatus", "Aspergillus non-fumigatus"],
    "candida": ["Candida albicans", "Candida non albicans"],
    "other_fungi": ["Zygomycetes", "Cryptococcus neoformans", "Other fungi"],
    "pneumocystis": ["Pneumocystis sp"],
}

GROUP_TO_CATEGORY = {
    gid: (
        "Bacteria" if any(gid.startswith(p) for p in [
            "enterobacterales", "gn_nonfermenters", "gram_positive",
            "clostridium", "other_gn", "anaerobic", "other_opp", "other_bac",
        ])
        else "Fungi" if any(gid.startswith(p) for p in [
            "aspergillus", "candida", "other_fungi", "pneumocystis",
        ])
        else "Virus"
    )
    for gid in PATHOGEN_GROUPS
}

UNKNOWN_PATHOGENS = {
    "Bacteria": ["Missing", "Unknown"],
    "Virus": ["Missing", "Unknown"],
    "Fungi": ["Missing", "Unknown", "Fungus unidentified", "Bioassay pos"],
}

# =============================================================================
# CLINICAL MAPPINGS
# =============================================================================

STATIC_PATIENT_MAPPING = {
    "tpx_age": ("Age at transplant (years)", to_int),
    "sex": "Sex",
    "ethnicity": "Ethnicity",
    "bg": "Blood group",
    "pre_organ_count": "Previous transplanted organ count",
    "pre_tpx_count": "Previous transplant count (any organ)",
    "istreat": "Pre-transplant immuno-suppressed",
    "urgentlisting": ("Urgent listing", yes_to_int),
}

STATIC_TRANSPLANT_MAPPING = {
    "abocomp": ("ABO compatible", to_int),
    "tpx_year": "Transplantation year",
    "hospital_duration": "Hospital stay duration (days)",
    "virtual_based_tpx": ("Virtual crossmatch", yes_to_int),
    "pre_tpxspecific_count": "Previous transplant count (kidney)",
    "coldisch_kidney1": ("Cold ischemia time (hours)", to_hours),
    "coldisch_kidney2": ("Cold ischemia time - 2nd kidney (hours)", to_hours),
    "asystolic_isch": "Asystolic ischemia",
    "dgf": ("Delayed graft function", yes_to_int),
    "dgf_duration": "DGF duration (days)",
    "organ_resec": "Re-transplant",
    "nephrectomy": "Nephrectomy",
    "past_pregnancy": ("Previous pregnancy", yes_to_int),
    "ec_transfusion": ("Previous transfusion", yes_to_int),
    "procedure_provider": "Procedure provider",
    "urine24": ("24h Urine Collection", yes_to_int),
    "dialysistype": "Dialysis Type (Pre-Tx)",
    "dialysistype_tx": "Dialysis Type (at Tx)",
    "listingtpx": "Listing Organ Type",
    "organ_count": "Total Organ Count",
    "tpx_resec": "Transplant Resection",
    "tpx_order": "Transplant Order",
}

STATIC_DONOR_MAPPING = {
    "dontype": "Type",
    "sex": "Sex",
    "donage": ("Age at transplant (years)", to_int),
    "donheight": ("Height (cm)", to_float),
    "bg": "Blood group",
    "doncod": "Cause of death",
    "donsmokh": ("Smoker", yes_to_int),
    "packyears": "Cigarette pack per year",
    "donmc": ("History of myocardial contusion", yes_to_int),
    "graftcad": ("History of CAD", yes_to_int),
    "graftvalvdis": ("Valvular disease", yes_to_int),
    "donef": "Ejection fraction (%)",
    "kpd": ("KPD", yes_to_int),
    "donrelsubtype": "Relation",
    "altruistic": ("Altruistic", yes_to_int),
    "identical_twins": ("Identical twin", yes_to_int),
}

SEROLOGY_MAPPING = {
    "anticmv": "CMV",
    "antiebv": "EBV",
    "antihiv": "HIV",
    "antivzv": "VZV",
    "antihcv": "HCV",
    "antihsv": "HSV",
    "antihsv1": "HSV-1",
    "antihsv2": "HSV-2",
    "antihbc": "HBcAb",
    "antihbs": "HBsAb",
    "hbsag": "HBsAg",
    "tpha": "Syphilis",
    "antitoxo": "Toxoplasmosis",
}

STATIC_MISMATCH_MAPPING = {
    "hlaamismatch": "Mismatch HLA-A",
    "hlabmismatch": "Mismatch HLA-B",
    "hladrb1mismatch": "Mismatch HLA-DRB1",
    "hlacmismatch": "Mismatch HLA-C",
    "hladqbmismatch": "Mismatch HLA-DQB1",
    "hladpbmismatch": "Mismatch HLA-DPB1",
    "hladrb35mismatch": "Mismatch HLA-DRB35",
    "sumhlamismatch": "Mismatch HLA sum",
}
STATIC_MISMATCH_MAPPING.update(SEROLOGY_MAPPING)

BANFF_SCORE_COLUMNS = [
    "t", "i", "ti",
    "ptc", "v", "cv",
    "g", "cg", "mm",
    "ci", "ct", "c4d",
    "ah", "aah",
]

VITALS_MAPPING = {
    "dbp": "Patient diastolic BP (mmHg)",
    "sbp": "Patient systolic BP (mmHg)",
    "bmi": "Patient BMI (kg/m²)",
    "weight": "Patient weight (kg)",
    "height": "Patient height (cm)",
}

SUBSTANCE_USE_MAPPING = {
    "tobacco": "Tobacco use",
    "marihuana": "Marijuana use",
    "other_illicit_subs": "Other illicit substance",
}

TRANSPLANT_EVENT_MAPPING = {
    "tpx_event": "Transplant event",
    "listing_date": "Waitlist start",
    "removal_date": "Waitlist removal",
    "hospital_stopdate": "Hospital discharge",
    "hospital_startdate": "Hospital admission",
}

PATIENT_INDEX_MAPPING = {
    "eGFR 2021 (mL/min/1.73m2)": "eGFR (mL/min/1.73m²)",
    "eGFR 2009 (mL/min/1.73m2)": "eGFR (mL/min/1.73m²)",
}

PATIENT_LAB_MAPPING = {
    "crea (µmol/l)": "Creatinine (µmol/l)",
    "chol (mmol/l)": "Total cholesterol (mmol/l)",
    "hdlchol (mmol/l)": "HDL cholesterol (mmol/l)",
    "ldlchol (mmol/l)": "LDL cholesterol (mmol/l)",
    "gluc (mmol/l)": "Glucose (mmol/l)",
    "HbA1C (%)": "Glycated hemoglobin (HbA1c) (%)",
    "bilitot (µmol/l)": "Total bilirubin (µmol/l)",
}

ORGAN_LAB_MAPPING = {
    "alat (IU/l)": "Alanine aminotransferase (IU/l)",
    "albumin (g/l)": "Albumin (g/l)",
    "AFP (µg/l)": "Alpha-fetoprotein (µg/l)",
    "tg (mmol/l)": "Triglycerides (mmol/l)",
    "sodium (mmol/l)": "Sodium (mmol/l)",
    "inr ()": "International normalized ratio",
    "f5 (%)": "Factor V (%)",
    "fibrinogen (g/l)": "Fibrinogen (g/l)",
    "C-peptide (pmol/L)": "C-Peptide (pmol/L)",
    "MAGE (mmol/l)": "Glycemic Excursion (mmol/l)",
    "CGMS": "Continuous glucose monitoring syycore",
    "Proteinuria (mg/mmol)": "Proteinuria (mg/mmol)",
}

VIROLOGY_MAPPING = {
    "bkv (copies/ml)": "BKV (copies/ml)",
    "bkv (IU/ml)": "BKV (IU/ml)",
    "HCV RNA (IU/ml)": "HCV RNA (IU/ml)",
    "HCV RNA (copies/ml)": "HCV RNA (copies/ml)",
    "HBV DNA (IU/ml)": "HBV DNA (IU/ml)",
    "HBV DNA (copies/ml)": "HBV DNA (copies/ml)",
}

COMORBIDITY_DIAGNOSIS_MAPPING_INVERSE = {
    "Hypertension": ["HTN"],
    "Coronary artery disease": ["CAD"],
    "Peripheral artery disease": ["PAD"],
    "Cerebrovascular disease": ["CVD"],
    "Thromboembolic disease": ["VT_PE"],
    "Heart failure / cardiomyopathy": [
        "LVEF < 30%", "LVEF (EF<=35%)", "Dilated CMP", "non ARVD", "ARVD",
        "Hypertrophic CMP", "Non-ischemic cardiomyopathy", "Cardiac valvular disease",
        "HFpEF (Symptomatic Heart failure with preserved LVEF)",
    ],
    "Arrhythmia": ["AF", "Other arrythmogenic HD", "Pacemaker, ICD"],
    "Other cardio-pulmonary disease": ["Other cardio-pulmonary", "COPD", "PAH", "ILD"],
    "Diabetes mellitus": [
        "DM type1", "DM type2 treated", "PTDM", "DM postpancreatectomy", "Brittle diabetes",
    ],
    "Hyperlipidemia": ["Hyperlipidemia"],
    "Other metabolic disease": ["Other metabolic"],
    "Chronic kidney disease": ["CKD"],
    "Acute kidney injury": ["ARF", "Acute on chronic RF"],
    "Diabetic nephropathy": ["DM nephropathy"],
    "Glomerulonephritis": ["GN"],
    "Polycystic kidney disease": ["PCKD"],
    "Nephrosclerosis": ["Nephrosclerosis"],
    "Other kidney disease": [
        "Reflux/Pyelonephritis", "Hereditary non_PCKD", "Interstitial nephritis",
        "Congenital kidney", "CNI nephrotoxicity", "Oxalosis",
    ],
    "Skin cancer (non-melanoma)": ["Spinalioma", "Basalioma", "Other skin cancer"],
    "Skin cancer (melanoma)": ["Melanoma"],
    "Hematologic malignancy": ["PTLD", "Lymphoma", "Leukemia", "Myeloma", "Myeloid neoplasm"],
    "Kidney malignancy": ["Kidney cancer"],
    "Genitourinary malignancy": [
        "Prostate cancer", "Uro_bladder cancer", "Testicular cancer", "Cervix - Uterus - Adnex ca",
    ],
    "Gastrointestinal malignancy": [
        "Colorectal cancer", "Liver cancer", "HCC", "Cholangicarcinoma",
        "Pancreas cancer", "Gastric cancer", "Esophageal cancer", "Liver metastasis from CRC",
    ],
    "Thoracic/Respiratory malignancy": ["Lung cancer", "Head and neck cancer"],
    "Breast & Endocrine malignancy": ["Breast cancer", "Thyroid cancer", "Neuroendocrine TU"],
    "Other neoplasia": ["Other neoplasia", "Sarkoma", "CUP", "Kaposi", "Desmoid TU"],
    "GvHD": ["GvHD"],
    "Previous graft failure": ["Previous GF"],
    "Previous transplant": [
        "Kidney tpx", "Liver tpx", "Lung tpx", "Heart tpx",
        "Pancreas tpx", "Islets tpx", "HSCT allo", "HSCT auto",
    ],
    "Non-transplant surgery": ["Non-Tx surgery", "Bariatric surgery"],
    "Pregnancy / birth": ["Birth", "Pregnancy", "Abortion/miscarriage"],
    "Agranulocytosis": ["Agranulocytosis"],
    "Bone disease": ["Bone fracture", "Osteoporosis"],
    "GI hemorrhage": ["GI haemorrhage"],
    "Drug / alcohol disease": ["Drug-induced liver injury", "Alcohol", "Cirrhosis", "Other cirrhosis"],
    "Liver disease": [
        "Hep B", "Hep C", "PBC", "PFIC", "Wilson", "PSC",
        "Cryptogenic/idiopathic liver disease", "Hemochromatosis", "Budd-Chiari",
    ],
    "Other": ["Other event or disease", "Condition unknown", "MOF", "CF", "Glycogenosis", "BCT"],
}
COMORBIDITY_DIAGNOSIS_MAPPING = {
    v: name for name, vals in COMORBIDITY_DIAGNOSIS_MAPPING_INVERSE.items() for v in vals
}

MEDICATION_CATEGORY_MAPPING = {
    "drug_is": "immunosuppression",
    "drug_ind": "induction",
    "drug_idpro": "infection prophylaxis",
    "drug_other": "other",
}

MEDICATION_NAME_MAPPING_INVERSE = {
    "Abiraterone": ["Abirateron"],
    "Acetylcysteine": ["Acetylcystein"],
    "Aspirin": ["Acetylsalicylsäure"],
    "Acyclovir": ["Aciclovir"],
    "Albendazole": ["Albendazol"],
    "Alendronic acid": ["Alendronsäure"],
    "Alfuzosin": ["Alfuzosin hydrochlorid"],
    "Alpha-1-Proteinase Inhibitor": ["Alpha-1-Proteinaseinhibitor"],
    "Amiodarone": ["Amiodaron"],
    "Amlodipine": ["Amlodipin"],
    "Angiotensinamide": ["Angiotensinamid"],
    "Homeopathic Araneus": ["Araneus diadematus hom"],
    "Atorvastatin": ["Atorvastatin", "Atorvastatin calcium-3-Wasser"],
    "Atovaquone": ["Atovaquon"],
    "Azathioprine": ["Azathioprin"],
    "Azilsartan": ["Azilsartan medoxomil"],
    "Bendamustine": ["Bendamustin"],
    "Benserazide": ["Benserazid"],
    "Vitamin D": ["Calcitriol", "Cholecalciferol (Vitamin D3)", "Colecalciferol ölige Lösungen", "Paricalcitol"],
    "Calcium": ["Calcium", "Calcium acetat"],
    "Calcium Folinate": ["Calcium folinat"],
    "Candesartan": ["Candesartan", "Candesartan cilexetil"],
    "Carbamazepine": ["Carbamazepin"],
    "Ceftazidime": ["Ceftazidim"],
    "Cefuroxime": ["Cefuroxim"],
    "Chloroquine": ["Chloroquin"],
    "Chlortalidone": ["Chlortalidon"],
    "Cyclosporine": ["Ciclosporin"],
    "Clemastine": ["Clemastin"],
    "Clonidine": ["Clonidin"],
    "Co-Amoxicillin": ["Co-Amoxicillin (Amoxicillin/Clavulansäure)"],
    "Cotrimoxazole": ["Co-trimoxazol", "TM-sulfamethoxazole"],
    "Colchicine": ["Colchicin"],
    "Colistimethate": ["Colistimethat natrium"],
    "Cortisone": ["Cortison"],
    "Cyclophosphamide": ["Cyclophosphamid"],
    "Cyproterone": ["Cyproteron acetat"],
    "Dapsone": ["Dapson"],
    "Darbepoetin": ["Darbepoetin alfa"],
    "Dexamethasone": ["Dexamethason", "Dexamethason dihydrogenphosphat"],
    "Diltiazem": ["Diltiazem", "Diltiazem hydrochlorid"],
    "Domperidone": ["Domperidon"],
    "Doxycycline": ["Doxycyclin"],
    "Dulaglutide": ["Dulaglutid"],
    "Dutasteride": ["Dutasterid"],
    "Mycophenolic Acid": ["EC-MPA", "Mycophenolsäure"],
    "Emtricitabine": ["Emtricitabin"],
    "Entacapone": ["Entacapon"],
    "Ephedrine": ["Ephedrin"],
    "Eplerenone": ["Eplerenon"],
    "Esomeprazole": ["Esomeprazol"],
    "Ezetimibe": ["Ezetimib"],
    "Felodipine": ["Felodipin"],
    "Fenofibrate": ["Fenofibrat"],
    "Fesoterodine": ["Fesoterodin"],
    "Filgrastim": ["Filgrastim rekombiniert"],
    "Flecainide": ["Flecainid", "Flecainid acetat"],
    "Fluconazole": ["Fluconazol"],
    "Fludrocortisone": ["Fludrocortison"],
    "Folic Acid": ["Folsäure"],
    "Fondaparinux": ["Fondaparinux natrium"],
    "Furosemide": ["Furosemid"],
    "Hepatitis B Immunoglobulin": ["Hepatitis-B-Immunglobulin vom Menschen"],
    "Hydrochlorothiazide": ["Hydrochlorothiazid"],
    "Hydrocortisone": ["Hydrocortison"],
    "Hydromorphone": ["Hydromorphon"],
    "Hydroxychloroquine": ["Hydroxychloroquin", "Hydroxychloroquin sulfat"],
    "IVIG": ["IG iv"],
    "Ibandronic acid": ["Ibandronsäure"],
    "Rabbit ATG": ["ATGAM", "ATG", "Immunglobulin anti-T-Lymphozyten human von Kaninchen", "Thymoglobulin"],
    "Human Immunoglobulin": ["Immunglobulin human", "Immunglobulin vom Menschen"],
    "Indapamide": ["Indapamid"],
    "Insulin": ["Insulin", "Insulin (Schwein)", "Insulin aspart", "Insulin glargin", "Insulin human", "Insulin normal (Schwein)"],
    "Iodine": ["Iod"],
    "Itraconazole": ["Itraconazol"],
    "Ivabradine": ["Ivabradin"],
    "Potassium": ["Kalium"],
    "Lacosamide": ["Lacosamid"],
    "Lamivudine": ["Lamivudin"],
    "Lamotrigine": ["Lamotrigin"],
    "Leflunomide": ["Leflunomid"],
    "Lenalidomide": ["Lenalidomid"],
    "Lercanidipine": ["Lercanidipin"],
    "Letrozole": ["Letrozol"],
    "Levothyroxine": ["Levothyroxin", "Levothyroxin natrium"],
    "Liraglutide": ["Liraglutid"],
    "Losartan": ["Losartan", "Losartan kalium"],
    "Mercaptopurine": ["Mercaptopurin"],
    "Methadone": ["Methadon"],
    "Methylphenidate": ["Methylphenidat"],
    "Methylprednisolone": ["Methylprednisolon", "Methylprednisolon 21-hydrogensuccinat"],
    "Metoclopramide": ["Metoclopramid"],
    "Metolazone": ["Metolazon"],
    "Metoprolol": ["Metoprolol", "Metoprolol tartrat"],
    "Metronidazole": ["Metronidazol"],
    "Miltefosine": ["Miltefosin"],
    "Mirtazapine": ["Mirtazapin"],
    "Molsidomine": ["Molsidomin"],
    "Morphine": ["Morphin"],
    "Moxonidine": ["Moxonidin"],
    "Mycophenolate Mofetil": ["Mycophenolat mofetil"],
    "Sodium Picosulfate": ["Natrium picosulfat"],
    "Sodium Chloride": ["Natriumchlorid"],
    "Sodium Bicarbonate": ["Natriumhydrogencarbonat"],
    "Nifedipine": ["Nifedipin"],
    "Olmesartan": ["Olmesartan", "Olmesartan medoxomil"],
    "Oxycodone": ["Oxycodon hydrochlorid"],
    "Pancreatin": ["Pankreatin"],
    "Pantoprazole": ["Pantoprazol"],
    "Paroxetine": ["Paroxetin"],
    "Pentamidine": ["Pentamidin", "Pentamidin diisetionat"],
    "Pentoxifylline": ["Pentoxifyllin"],
    "Phenoxymethylpenicillin": ["Phenoxymethylpenicillin", "Phenoxymethylpenicillin kalium"],
    "Phosphate": ["Phosphat"],
    "Pipamperone": ["Pipamperon"],
    "Plasmapheresis": ["Plasmapheresis/PE"],
    "Posaconazole": ["Posaconazol"],
    "Pramipexole": ["Pramipexol"],
    "Prednisolone": ["Prednisolon"],
    "Prednisone": ["Prednison"],
    "Pyrimethamine": ["Pyrimethamin"],
    "Quetiapine": ["Quetiapin"],
    "Ranolazine": ["Ranolazin"],
    "Repaglinide": ["Repaglinid"],
    "Riluzole": ["Riluzol"],
    "Risperidone": ["Risperidon"],
    "Sacubitril/Valsartan": ["Sacubitril natrium-Valsartan dinatrium (1:1)-2,5-Wasser"],
    "Semaglutide": ["Semaglutid"],
    "Sertraline": ["Sertralin"],
    "Simethicone": ["Simeticon"],
    "Spironolactone": ["Spironolacton"],
    "Tamsulosin": ["Tamsulosin", "Tamsulosin hydrochlorid"],
    "Tenofovir": ["ATN", "Tenofovir", "Tenofovir alafenamid"],
    "Testosterone": ["Testosteron"],
    "Torasemide": ["Torasemid"],
    "Toremifene": ["Toremifen"],
    "Tramadol": ["Tramadol hydrochlorid"],
    "Trazodone": ["Trazodon"],
    "Trimipramine": ["Trimipramin"],
    "Trospium": ["Trospium chlorid"],
    "Venlafaxine": ["Venlafaxin"],
    "Voriconazole": ["Voriconazol"],
    "Vortioxetine": ["Vortioxetin"],
    "Zoledronic acid": ["Zoledronsäure"],
}
MEDICATION_NAME_MAPPING = {
    name: mapped
    for mapped, names in MEDICATION_NAME_MAPPING_INVERSE.items() for name in names
}

IMPUTE_STOP_CATEGORIES = ("induction", "infection prophylaxis")
MIN_CLOSED_MED_RECORDS = 10

# =============================================================================
# INFECTION & RESISTANCE MAPPINGS
# =============================================================================

INFECTION_RESISTANCE_MAPPING = {
    "rp_esbl": "Resistance - ESBL",
    "rp_mdr": "Resistance - MDR",
    "rp_vre": "Resistance - VRE",
    "rp_cpe": "Resistance - CPE",
    "rp_penr": "Resistance - PENR",
    "rp_staph": "Resistance - STAPH",
}

INFECTION_ATTRIBUTE_MAPPING = {
    "category": "Category",
    "inftype": "Type",
    "infsite": "Site",
    "pathogen_species": "Pathogen",
    "clinically_significant": "Clinically significant",
}

INFECTION_DIAGNOSIS_CATEGORY_MAPPING = {
    "Pathogen unknown": "Unknown",
    "Other infection": "Unknown",
    "M. tuberculosis": "Bacteria",
    "ESBL": "Bacteria",
    "MRSA": "Bacteria",
    "Hep B": "Virus",
    "Hep C": "Virus",
    "HIV": "Virus",
    "Aspergillus": "Fungi",
    "Virus": "Virus",
    "Bacteria": "Bacteria",
    "Fungi": "Fungi",
    "Parasite": "Parasite",
}

_INFECTION_PATHOGEN_CATEGORY_MAPPING_INVERSE = {
    "Bacteria": (
        "Other bacteria", "Other enterobacteria", "Other GP bacteria",
        "Other anaerobic bacteria", "Other non-enteric GN bacteria",
        "E. coli", "Enterococcus", "Klebsiella sp", "Pseudomonas aeruginosa",
        "St. coagulase negative", "Streptococcus  sp", "Staph aureus", "Enterobacter",
        "Clostridium sp", "Haemophilus influenzae", "Pneumococcus", "Acinetobacter",
        "MSSA", "Stenotrophomonas", "M. tuberculosis group", "Legionella", "Actinomyces",
        "MOTT", "Bacteroides fragilis", "Nocardia", "MRSA", "Burkholderia cenocepacia",
    ),
    "Virus": (
        "Other viruses",
        "CMV", "BKV", "SARS-CoV-2", "HSV", "EBV", "Influenza", "VZV", "HCV",
        "Adenovirus", "Noro", "Rhinovirus", "RSV", "Parainfluenza", "Metapneumovirus",
        "HBV", "Parvo B19", "Enterovirus", "HIV", "HHV8", "JCV", "HHV6",
    ),
    "Fungi": (
        "Other fungi", "Fungus unidentified",
        "Pneumocystis sp", "Candida albicans", "Candida non albicans", "Zygomycetes",
        "Aspergillus fumigatus", "Cryptococcus neoformans", "Aspergillus non-fumigatus",
    ),
    "Parasite": (
        "Other parasites",
        "Cryptosporidium sp", "Toxo", "Strongyloides stercoralis", "Leishmania sp",
    ),
}
INFECTION_PATHOGEN_CATEGORY_MAPPING = {
    pathogen: category
    for category, pathogens in _INFECTION_PATHOGEN_CATEGORY_MAPPING_INVERSE.items()
    for pathogen in pathogens
}

INFECTION_REGISTRY = {
    "attribute": INFECTION_ATTRIBUTE_MAPPING,
    "patdiagnosis_to_category": INFECTION_DIAGNOSIS_CATEGORY_MAPPING,
    "pathogen_to_category": INFECTION_PATHOGEN_CATEGORY_MAPPING,
    "resistance": INFECTION_RESISTANCE_MAPPING,
}

# =============================================================================
# VALIDATION REGISTRY
# =============================================================================

VALIDATION_REGISTRY = {
    "static_transplant": {
        "mapping": STATIC_TRANSPLANT_MAPPING,
        "defaults": {
            "pre_tpxspecific_count": 0,
            "virtual_based_tpx": 0,
            "urgentlisting": 0,
            "asystolic_isch": 0,
            "dgf_duration": 0,
            "dgf": 0,
            "past_pregnancy": 0,
            "ec_transfusion": 0,
            "abocomp": 1,
        },
    },
    "static_patient": {
        "mapping": STATIC_PATIENT_MAPPING,
        "defaults": {
            "pre_organ_count": 0,
            "pre_tpx_count": 0,
            "istreat": 0,
        },
    },
    "static_donor": {
        "mapping": STATIC_DONOR_MAPPING,
        "defaults": {
            "donsmokh": 0,
            "donmc": 0,
            "graftcad": 0,
            "graftvalvdis": 0,
            "kpd": 0,
            "altruistic": 0,
            "identical_twins": 0,
        },
    },
    "static_mismatch": {"mapping": STATIC_MISMATCH_MAPPING},
    "transplant_events": {"mapping": TRANSPLANT_EVENT_MAPPING},
    "patient_indexes": {"mapping": PATIENT_INDEX_MAPPING, "min_val": 0.0},
    "patient_labs": {"mapping": PATIENT_LAB_MAPPING},
    "organ_labs": {"mapping": ORGAN_LAB_MAPPING},
    "vital_signs": {"mapping": VITALS_MAPPING, "min_val": 0.0, "max_val": 300.0},
    "substance_use": {"mapping": SUBSTANCE_USE_MAPPING},
    "virology": {"mapping": VIROLOGY_MAPPING, "min_val": 0.0},
    "serology": {"mapping": SEROLOGY_MAPPING},
    "rejection": {"transform_cols": BANFF_SCORE_COLUMNS, "transform_func": banff_to_int},
    "comorbidities": {"mapping": COMORBIDITY_DIAGNOSIS_MAPPING},
    "medications": {
        "mapping": MEDICATION_CATEGORY_MAPPING,
        "defaults": {"drug_category": "other"},
        "transform_cols": ["name"],
        "transform_func": lambda name: MEDICATION_NAME_MAPPING.get(name, name),
    },
}

# =============================================================================
# CLASSIC ML / LONGITUDINAL FIXED FEATURE LISTS
# =============================================================================

FIXED_STATIC_LIST = [
    # Patient baseline (8)
    "Patient Age at transplant (years)", "Patient Sex", "Patient Blood group",
    "Patient Ethnicity", "Patient Previous transplant count (any organ)",
    "Patient Previous transplanted organ count", "Patient Pre-transplant immuno-suppressed",
    "Etiology",
    # Donor baseline (13)
    "Donor Age at transplant (years)", "Donor Sex", "Donor Type",
    "Donor Blood group", "Donor Cause of death", "Donor Altruistic", "Donor KPD",
    "Donor Smoker", "Donor History of CAD", "Donor History of myocardial contusion",
    "Donor Valvular disease", "Donor Identical twin", "Donor Relation",
    # HLA mismatch (9)
    "Mismatch HLA-A", "Mismatch HLA-B", "Mismatch HLA-C",
    "Mismatch HLA-DQB1", "Mismatch HLA-DPB1", "Mismatch HLA-DRB1", "Mismatch HLA-DRB35",
    "Mismatch HLA sum", "Mismatch HLA sum (minimum)",
    # Transplant & pre-Tx baseline (23)
    "24h Urine Collection", "ABO compatible", "Asystolic ischemia",
    "Cold ischemia time (hours)", "Cold ischemia time - 2nd kidney (hours)",
    "DGF duration (days)", "Delayed graft function",
    "Dialysis Type (Pre-Tx)", "Dialysis Type (at Tx)",
    "Graft recovery score", "Listing Organ Type", "Nephrectomy",
    "Previous pregnancy", "Previous transfusion", "Previous transplant count (kidney)",
    "Procedure provider", "Re-transplant", "Total Organ Count",
    "Transplant Order", "Transplant Resection", "Transplantation year",
    "Virtual crossmatch", "urgentlisting",
]

FIXED_SEROLOGY_LIST = [
    "Serology CMV", "Serology EBV", "Serology VZV", "Serology HSV",
    "Serology HCV", "Serology HIV", "Serology Toxoplasmosis",
    "Serology HBsAg", "Serology HBcAb", "Serology HBsAb",
]

FIXED_MED_LIST = [
    "ACE inhibitor", "Angiotensin receptor blocker",
    "Anticoagulation therapy", "Atovaquone", "Azathioprine", "Basiliximab",
    "Beta-Lactame", "Beta-blocker", "Calcium channel blocker", "Cephalosporin",
    "Cotrimoxazole", "Cyclosporine", "Everolimus", "Glucocorticoid", "IVIG",
    "Insulin", "Lamivudine", "Mycophenolate Mofetil", "Mycophenolic Acid",
    "Oral antidiabetic drug", "Other drugs", "Platelet aggregation inhibitor",
    "Pentamidine", "Quinolone", "Rabbit ATG", "Sirolimus", "Statin",
    "Tacrolimus", "Torasemide", "Valaciclovir", "Valganciclovir",
]

MED_ROLES = {
    "CNI": ["Tacrolimus", "Cyclosporine"],
    "Antimetabolite": ["Mycophenolate Mofetil", "Mycophenolic Acid", "Azathioprine"],
    "mTOR inhibitor": ["Everolimus", "Sirolimus"],
    "Steroids": ["Glucocorticoid"],
    "Induction": ["Basiliximab", "Rabbit ATG"],
    "Rejection treatment": ["Rituximab", "IVIG"],
    "Antiviral prophylaxis": ["Valganciclovir", "Valaciclovir", "Lamivudine"],
    "Antibiotic prophylaxis": ["Cotrimoxazole", "Atovaquone", "Pentamidine"],
    "Antibiotic treatment": ["Beta-Lactame", "Quinolone", "Cephalosporin"],
    "Antifungal treatment": ["Amphotericin B"],
    "Antihypertensive": ["Calcium channel blocker", "Beta-blocker", "ACE inhibitor", "Angiotensin receptor blocker"],
    "Antithrombotic": ["Platelet aggregation inhibitor", "Anticoagulation therapy"],
    "Diabetes treatment": ["Insulin", "Oral antidiabetic drug"],
    "Diuretic": ["Torasemide"],
    "Lipid lowering": ["Statin"],
}
MED_MAPPING = {med: cat for cat, meds in MED_ROLES.items() for med in meds}

FIXED_MED_CATS = ["immunosuppression", "induction", "infection prophylaxis", "other"]

FIXED_VITAL_LIST = [
    "Patient BMI (kg/m²)", "Patient diastolic BP (mmHg)", "Patient height (cm)",
    "Patient systolic BP (mmHg)", "Patient weight (kg)",
]

FIXED_LAB_LIST = [
    "Creatinine (µmol/l)", "Glucose (mmol/l)", "Glycated hemoglobin (HbA1c) (%)",
    "HDL cholesterol (mmol/l)", "LDL cholesterol (mmol/l)", "Total cholesterol (mmol/l)",
]

FIXED_ORGAN_LAB_LIST = ["Proteinuria (mg/mmol)"]
FIXED_VIRUS_LIST = ["BKV (copies/ml)"]
FIXED_BANFF_LIST = []
FIXED_COMORB_CATS = ["Cardiovascular", "General", "Hematology", "Malignancy", "Metabolic"]
FIXED_INFECTION_CATS = ["Bacteria", "Fungi", "Unknown", "Virus"]
FIXED_REJECTION_CATS = ["Biops proven rj", "Clinically suspected rj"]
FIXED_ORGAN_EVENT_LIST = [
    "ATN", "Lymphocele", "Tpx-related re-surgery", "Obstruction",
    "CNI nephrotoxicity", "BKV nephropathy",
]

# =============================================================================
# v4.0 ADDITIONS: REJECTION TREATMENT, SUBSTANCE USE & MULTI-SCALE WINDOWS
# =============================================================================

REJECTION_TREATMENT_GROUPS = {
    "Methyl-prednisone iv": "Steroid pulse (IV)",
    "Prednisone po": "Oral steroid",
    "Thymoglobulin": "Lymphocyte depletion",
    "ATG": "Lymphocyte depletion",
    "Plasmapheresis": "Antibody-mediated Rx",
    "IVIG": "Antibody-mediated Rx",
    "Rituximab": "Antibody-mediated Rx",
    "Other": "Other",
}
REJECTION_TREATMENT_IGNORE = {"No rj treatment", "Missing", "Unknown", "nan", "none", ""}
FIXED_REJ_TREAT_CATS = [
    "Steroid pulse (IV)",
    "Oral steroid",
    "Lymphocyte depletion",
    "Antibody-mediated Rx",
    "Other",
]

FIXED_SUBUSE_LIST = ["Tobacco use", "Marijuana use", "Other illicit substance"]

# =============================================================================
# CLASSIC ML FEATURE CONFIGURATION (Single Source of Truth)
# =============================================================================
# Edit this dictionary to review or customize how every Classic ML feature is
# generated. It is consumed directly by TabularFeatureEngine, ClassicMLStore,
# and serialized into manifest.json so aiidkit reads the same settings automatically.
#
# Available stats for NumericSeriesIndex:
#   "mean", "last", "min", "max", "std", "delta" (last - first), "slope" (per 30 days)
#
# Window naming convention (strictly causal: upper bound <= landmark day):
#   "All"       -> (-inf, landmark_day]                    (if include_cumulative=True)
#   "First{d}d" -> [0, min(d, landmark_day)]               (for d in post_transplant_days)
#   "Last{d}d"  -> (landmark_day - d, landmark_day]        (for d in pre_observation_days)
CLASSIC_ML_FEATURE_CONFIG = {
    "windows": {
        "include_cumulative": True,            # "All": lifetime baseline (-inf, T]
        "post_transplant_days": [],            # dropped redundant First30d
        "pre_observation_days": [30, 90, 365], # acute (30d), subacute (90d), recent-year (365d)
    },
    "numeric_series": {
        # Labs, vitals, and organ labs receive `rich_stats` on `rich_windows` and `default_stats` elsewhere
        "rich_windows": ["All", "Last90d"],
        "rich_stats": ["last", "mean", "min", "max", "slope"],  # dropped redundant std & delta
        "default_stats": ["mean"],
        # Derived patient indexes (eGFR) computed across every active window
        "patient_index_stats": ["last", "mean", "min", "slope"],
        # Single-stat log/score summaries per window (set to None to disable)
        "virology_stat": "max",  # on log10(copies/ml + 1)
        "banff_stat": "max",     # on numeric Banff biopsy scores
        "dsa_stat": "max",       # on log10(MFI + 1)
    },
    "events": {
        "include_hospitalization": True,  # Hosp_days_{w} and Hosp_inpatient_{w}
        "include_medications": True,      # Med_*_{w} and MedCat_*_{w} interval overlaps
        "include_immunology": True,       # Immu_AntiHLA_{w}, Immu_MaxDSA_{w}_log, Immu_cm_*
        # Recurrent event counts: Inf_Any_*_count, Inf_{cat}_*_count, Rej_{cat}_*_count
        "count_windows": ["All", "Last90d", "Last365d"],
        "infection_count_categories": ["Bacteria", "Virus", "Fungi"],
        # Per-group RejTreat_{group}_*_count windows (RejTreat_Any_*_count spans all windows)
        "rejection_treatment_count_windows": ["All", "Last365d"],
        # Windows for SubUse_* binary indicators
        "substance_use_windows": ["All", "Last365d"],
    },
    "recency": {
        # Days elapsed since most recent occurrence at or before landmark day (NaN if none)
        "enabled": True,
        "events": {
            "Infection_Any": ["misc", "inf_all"],
            "Infection_Bacteria": ["inf_count", "Bacteria"],
            "Infection_Virus": ["inf_count", "Virus"],
            "Infection_Fungi": ["inf_count", "Fungi"],
            "Rejection_BiopsyProven": ["rej_count", "Biops proven rj"],
            "RejectionTreatment_Any": ["misc", "rej_treat_all"],
        },
        "measurements": {
            "Creatinine": ["lab", "Creatinine (µmol/l)"],
            "eGFR": ["patient_index", "eGFR (mL/min/1.73m²)"],
            "BKV": ["virus", "BKV (copies/ml)"],
        },
        "include_hospital_discharge": True,
    },
    # Feature allow-lists indexed from the STCS raw tables (edit the FIXED_* lists above or override here)
    "feature_lists": {
        "static": FIXED_STATIC_LIST,
        "serology": FIXED_SEROLOGY_LIST,
        "labs": FIXED_LAB_LIST,
        "vitals": FIXED_VITAL_LIST,
        "organ_labs": FIXED_ORGAN_LAB_LIST,
        "patient_indexes": None,  # None = include all derived indexes (eGFR)
        "viruses": FIXED_VIRUS_LIST,
        "banff": FIXED_BANFF_LIST,
        "medications": FIXED_MED_LIST,
        "medication_categories": FIXED_MED_CATS,
        "infections": FIXED_INFECTION_CATS,
        "rejections": FIXED_REJECTION_CATS,
        "rejection_treatments": FIXED_REJ_TREAT_CATS,
        "organ_events": FIXED_ORGAN_EVENT_LIST,
        "comorbidities": FIXED_COMORB_CATS,
        "substance_use": FIXED_SUBUSE_LIST,
    },
}

# Convenience aliases derived from CLASSIC_ML_FEATURE_CONFIG
CLASSIC_ML_POST_TPX_DAYS = CLASSIC_ML_FEATURE_CONFIG["windows"]["post_transplant_days"]
CLASSIC_ML_PRE_OBS_DAYS = CLASSIC_ML_FEATURE_CONFIG["windows"]["pre_observation_days"]
LONGITUDINAL_PRE_OBS_DAYS = [30, 90]

# High-salience t-EAV entities pinned during middle truncation (FastEHR global_diagnoses concept)
GLOBAL_SALIENT_ENTITIES = {
    "Infection",
    "Biopsy",
    "Rejection treatment",
    "Malignancy",
    "Graft Loss",
    "Comorbidity",
    "History",
}
