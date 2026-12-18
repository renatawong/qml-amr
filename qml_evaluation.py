#!/usr/bin/env python
# coding: utf-8
import argparse

parser = argparse.ArgumentParser(description="Quantum ML evaluation pipeline")
parser.add_argument("-m", "--model", type=str, help="Model code to load")
parser.add_argument("-d", "--drug", type=str, help="Tested antibiotic (AST_code) to load")
parser.add_argument("-v", "--verbose", type=bool, default=False, help="Show verbose status messages?")

args = parser.parse_args()
# In[23]:


MODEL_CODE = args.model
VERBOSE = args.verbose

# In[24]:


import os
import pickle

import numpy as np
from amr_code_fixes import (
    LABEL, load_corrected_cohort, load_patient_split, report_metrics,
    score_holdout, split_cohort,
)

# Use the saved patient split (fix 2) instead of making a new split here, so the
# quantum model is scored on exactly the same test rows as the classical model.
dataset = load_corrected_cohort(args.drug)
train, test = split_cohort(dataset, load_patient_split())


# In[25]:

if VERBOSE:
    print(np.mean(dataset[LABEL]))


# In[26]:


from qiskit_machine_learning.algorithms.classifiers import VQC

# Load the model together with the preprocessor that was fitted on its training rows.
vqc = VQC.from_dill(f"QML Models/{MODEL_CODE}.model")
with open(f"QML Models/{MODEL_CODE}.preprocessor", "rb") as file:
    saved = pickle.load(file)
preprocessor = saved["preprocessor"]
columns = saved["predictor_columns"]


# In[27]:


test_predictions = score_holdout(vqc, preprocessor, test, columns)
train_predictions = score_holdout(vqc, preprocessor, train, columns)


# In[29]:


from sklearn.metrics import accuracy_score

train_acc = accuracy_score(train_predictions[LABEL], train_predictions["score"] >= 0.5)
report_metrics(test_predictions, MODEL_CODE)
print(f"    Train accuracy (original, unbalanced training rows): {train_acc}")

os.makedirs("Predictions", exist_ok=True)
test_predictions.to_csv(f"Predictions/{MODEL_CODE}.csv", index=False)
