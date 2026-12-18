#!/usr/bin/env python
# coding: utf-8
import argparse
parser = argparse.ArgumentParser(description="Classical ML pipeline for learning antimicrobial resistance on patient EHR")
parser.add_argument("-d", "--drug", type=str, help="Tested antibiotic (AST_code) to learn on")
parser.add_argument("-s", "--autosave", type=bool, default=True, help="Save to file with the model code?")
parser.add_argument("-r", "--resample", type=bool, default=False, help="Resample to a smaller dataset?")
parser.add_argument("-u", "--undersample", type=bool, default=False, help="Undersample using Imbalanced Learn?")
parser.add_argument("-o", "--oversample", type=bool, default=False, help="Oversample using Imbalanced Learn?")
parser.add_argument("-c", "--count", type=int, default=5000, help="Number of samples in resample")
parser.add_argument("--reduce", type=bool, default=False, help="Reduce the comorbidities to 12 PCA components (20 features)?")
parser.add_argument("--debug", type=bool, default=False, help="Show all debug print statements?")
parser.add_argument("-v", "--verbose", type=bool, default=False, help="Show verbose status messages?")

args = parser.parse_args()

VERBOSE = args.verbose
DEBUG = args.debug

# In[33]:


import pandas as pd
from amr_code_fixes import (
    build_preprocessor, fit_model, load_corrected_cohort, load_patient_split,
    make_sampler, predictor_columns, report_metrics, score_holdout, split_cohort,
)

# Rows for this tested antibiotic (AST_code), built by data-preprocessing-pipeline.ipynb.
dataset = load_corrected_cohort(args.drug)

if VERBOSE:
    print("loaded dataset! (1/6)")
# In[34]:

if DEBUG:
    print(dataset.columns)


# In[35]:


AUTO_SAVE = args.autosave
MODEL_CODE = f"{args.drug.replace('/', '')}_hgbc_alpha0.01_maxiter5000"
RESAMPLE = args.resample
SAMPLES = args.count
OVERSAMPLE = args.oversample
UNDERSAMPLE = args.undersample

if OVERSAMPLE and UNDERSAMPLE:
    raise ValueError("You cannot both oversample and undersample!")

if args.reduce:
    MODEL_CODE += "_12features"
else:
    MODEL_CODE += "_521features"
if RESAMPLE:
    MODEL_CODE += f"_{SAMPLES}samples"
if OVERSAMPLE:
    MODEL_CODE += "_oversampled"
if UNDERSAMPLE:
    MODEL_CODE += "_undersampled"

# In[36]:

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import SVC

clf = make_pipeline(MinMaxScaler(feature_range=(-np.pi, np.pi)), HistGradientBoostingClassifier(learning_rate=0.01, max_iter=5000,class_weight="balanced"))
# clf = make_pipeline(StandardScaler(), SVC(gamma="auto",class_weight="balanced"))

if VERBOSE:
    print("created scaler-model pipeline! (2/6)")
# In[37]:


# Fix 2: split by patient first, using the saved split shared with the quantum
# model. Encoding, comorbidity PCA and balancing are fitted on training rows only.
train, test = split_cohort(dataset, load_patient_split())

columns = predictor_columns(dataset, reduce_comorbidities=args.reduce)
preprocessor, categorical_positions = build_preprocessor(
    columns, comorbidity_components=12 if args.reduce else None
)
rs = make_sampler(OVERSAMPLE, UNDERSAMPLE, categorical_positions)

if DEBUG:
    print(columns)
    print(f"train rows: {len(train)}, test rows: {len(test)}")

if VERBOSE:
    print("Completed data preparation (3/6)")

# In[38]:


# In[39]:

if VERBOSE:
    print("training model... (4/6)")
clf, preprocessor = fit_model(
    clf, preprocessor, train, columns, sampler=rs,
    max_rows=SAMPLES if RESAMPLE else None,
)
if VERBOSE:
    print("Model training complete! (5/6)")

# In[40]:


if AUTO_SAVE:
    import pickle
    # The fitted preprocessor is saved next to the model: the model only works on
    # inputs prepared exactly as during training.
    with open(f"CML Models/{MODEL_CODE}.model", "wb") as file:
        pickle.dump(clf, file)
    with open(f"CML Models/{MODEL_CODE}.preprocessor", "wb") as file:
        pickle.dump({"preprocessor": preprocessor, "predictor_columns": columns}, file)

    if VERBOSE:
        print("Saved model! (6/6)")

# In[43]:


# Score the held-out patients' original (unbalanced) records.
predictions = score_holdout(clf, preprocessor, test, columns)
report_metrics(predictions, MODEL_CODE)

if AUTO_SAVE:
    import os
    os.makedirs("Predictions", exist_ok=True)
    predictions.to_csv(f"Predictions/{MODEL_CODE}.csv", index=False)
