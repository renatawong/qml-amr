#!/usr/bin/env python
# coding: utf-8
import argparse
parser = argparse.ArgumentParser(description="Quantum ML pipeline for learning antimicrobial resistance on patient EHR")
parser.add_argument("-d", "--drug", type=str, help="Tested antibiotic (AST_code) to learn on")
parser.add_argument("-s", "--autosave", type=bool, default=True, help="Save to file with the model code?")
parser.add_argument("-r", "--resample", type=bool, default=False, help="Resample to a smaller dataset?")
parser.add_argument("-u", "--undersample", type=bool, default=False, help="Undersample using Imbalanced Learn?")
parser.add_argument("-o", "--oversample", type=bool, default=False, help="Oversample using Imbalanced Learn?")
parser.add_argument("-c", "--count", type=int, default=5000, help="Number of samples in resample")
parser.add_argument("-f", "--featuremap", type=str, default="efficientsu2", help="Which featuremap to use?")
parser.add_argument("-t", "--continuetraining", type=bool, default=False, help="Continue model training?")
parser.add_argument("-g", "--gpuaccel", type=bool, default=False, help="Use a GPU accelerated sampler?")
parser.add_argument("--debug", type=bool, default=False, help="Show all debug print statements?")
parser.add_argument("-v", "--verbose", type=bool, default=False, help="Show verbose status messages?")

args = parser.parse_args()

VERBOSE = args.verbose
DEBUG = args.debug
# In[15]:


import pandas as pd
from amr_code_fixes import (
    build_preprocessor, comorbidity_columns, fit_model, load_corrected_cohort, load_patient_split,
    make_sampler, predictor_columns, split_cohort,
)
FEATURE_MAP = args.featuremap
if FEATURE_MAP != "amplitude":
    features = 20
else:
    features = 521
# Rows for this tested antibiotic (AST_code), built by data-preprocessing-pipeline.ipynb.
dataset = load_corrected_cohort(args.drug)

if VERBOSE:
    print("loaded dataset! (1/9)")


# In[16]:

if DEBUG:
    print(dataset.columns)


# In[ ]:


AUTO_SAVE = args.autosave
MODEL_CODE = f"{args.drug.replace('/', '')}_{features}features_{FEATURE_MAP}map_realamplitudes3reps"
RESAMPLE = args.resample
SAMPLES = args.count
OVERSAMPLE = args.oversample
UNDERSAMPLE = args.undersample
CONTINUE_TRAINING = args.continuetraining
if OVERSAMPLE and UNDERSAMPLE:
    raise ValueError("You cannot both oversample and undersample!")

if RESAMPLE:
    MODEL_CODE += f"_{SAMPLES}samples"
if OVERSAMPLE:
    MODEL_CODE += "_oversampled"
if UNDERSAMPLE:
    MODEL_CODE += "_undersampled"


GPU_ACCEL = args.gpuaccel

if GPU_ACCEL:
    MODEL_CODE += "_gpu"

# In[ ]:


import numpy as np

# Fix 2: split by patient first, using the saved split shared with the classical
# model. Encoding, PCA, scaling to [-pi, pi] and balancing are fitted on
# training rows only, inside fit_model.
train, test = split_cohort(dataset, load_patient_split())

reduce = FEATURE_MAP != "amplitude"
columns = predictor_columns(dataset, reduce_comorbidities=reduce)
preprocessor, categorical_positions = build_preprocessor(
    columns,
    comorbidity_components=12 if reduce else None,
    scale_to_pi=True,
    # The amplitude feature map takes 512 values (9 qubits).
    output_components=512 if FEATURE_MAP == "amplitude" else None,
)
rs = make_sampler(OVERSAMPLE, UNDERSAMPLE, categorical_positions)

if VERBOSE:
    print("Completed data preparation (2/9)")

# In[19]:


from qiskit.circuit.library import ZZFeatureMap
from qiskit.circuit.library import efficient_su2
from qiskit_machine_learning.circuit.library import raw_feature_vector

# Number of values the preprocessor hands to the circuit: 512 PCA components for
# the amplitude map, otherwise the inputs with the comorbidities reduced to 12.
if FEATURE_MAP == "amplitude":
    num_features = 512
else:
    num_features = len(columns) - len(comorbidity_columns(columns)) + 12

if FEATURE_MAP == "efficientsu2":
    reps = 1
    num_qubits = int(num_features / (2*(reps+1))) # enable for efficient su2
    feature_map = efficient_su2(num_qubits=num_qubits, reps=reps, entanglement="full", parameter_prefix="f")
elif FEATURE_MAP == "zz":
    num_qubits = num_features # enable for zzfeaturemap

    feature_map = ZZFeatureMap(num_features)  
elif FEATURE_MAP == "amplitude":
    feature_map = raw_feature_vector(512)
else:
    raise ValueError("Invalid feature map! Please check spelling.")
if VERBOSE:
    print("Created feature map! (3/9)")

# In[20]:


from qiskit.circuit.library import real_amplitudes
from qiskit.circuit.library import efficient_su2

# log2features = int(np.log2(num_features)) # use with raw feature map

if FEATURE_MAP == "amplitude":
    ansatz = real_amplitudes(num_qubits=9, reps=3, parameter_prefix="a")
else:
    ansatz = real_amplitudes(num_qubits=num_qubits, reps=3, parameter_prefix="a")
# ansatz = efficient_su2(num_qubits=int(np.log2(num_features)), reps=3)

OPTIMIZER_ITERS = 100 #40 for efficient_su2 ansatz, 100 for real_amplitudes

if VERBOSE:
    print("Created ansatz! (4/9)")
# In[21]:


from qiskit_machine_learning.optimizers import COBYLA

optimizer = COBYLA(maxiter=OPTIMIZER_ITERS)
if VERBOSE:
    print("Created optimizer! (5/9)")

# In[22]:


from qiskit.primitives import StatevectorSampler as Sampler
from qiskit_aer.primitives import SamplerV2 as GPUSampler
from qiskit_aer import AerSimulator
if GPU_ACCEL:
    backend = AerSimulator(device="GPU", method="statevector", cuStateVec_enable=True)
    sampler = GPUSampler.from_backend(backend=backend)
else:
    sampler = Sampler()
if VERBOSE:
    print("Created sampler! (6/9)")

# In[23]:


from matplotlib import pyplot as plt
from IPython.display import clear_output

objective_func_vals = []
plt.rcParams["figure.figsize"] = (12, 6)


def callback_graph(weights, obj_func_eval):

    # clear_output(wait=True)
    global VERBOSE
    if VERBOSE:
        objective_func_vals.append(obj_func_eval)
        # plt.title("Objective function value against iteration")
        # plt.xlabel("Iteration")
        # plt.ylabel("Objective function value")
        # plt.plot(range(len(objective_func_vals)), objective_func_vals)
        # plt.show()
        print(len(objective_func_vals))

# In[24]:
import logging

# Hard-override logging outputs across all Qiskit modules globally
logging.basicConfig(level=logging.ERROR)
logging.getLogger("qiskit").setLevel(logging.ERROR)
logging.getLogger("qiskit_machine_learning").setLevel(logging.ERROR)

import time
from qiskit_machine_learning.algorithms.classifiers import VQC

if CONTINUE_TRAINING:
    vqc = VQC.from_dill(f"QML Models/{MODEL_CODE}.model")
    vqc.warm_start = True
    vqc.optimizer = optimizer
    vqc.sampler = sampler
else:
    vqc = VQC(
        sampler=sampler,
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        callback=callback_graph
    )


# clear objective value history
objective_func_vals = []

if VERBOSE:
    print("Starting training! (7/9)")

start = time.time()
vqc, preprocessor = fit_model(
    vqc, preprocessor, train, columns, sampler=rs,
    max_rows=SAMPLES if RESAMPLE else None,
)
elapsed = time.time() - start

if VERBOSE:
    print(f"Finished training! Training time: {round(elapsed)} seconds (8/9)")


# In[25]:


if AUTO_SAVE:
    vqc.to_dill(f"QML Models/{MODEL_CODE}.model")
    # qml_evaluation.py needs the preprocessor fitted on the same training rows.
    import pickle
    with open(f"QML Models/{MODEL_CODE}.preprocessor", "wb") as file:
        pickle.dump({"preprocessor": preprocessor, "predictor_columns": columns}, file)
    if VERBOSE:
        print("Saved model! (9/9)")

print(MODEL_CODE)
# In[26]:


# train_score_q4 = vqc.score(X_train, y_train)
# test_score_q4 = vqc.score(X_test, y_test)

# print(f"Quantum VQC on the training dataset: {train_score_q4:.2f}")
# print(f"Quantum VQC on the test dataset:     {test_score_q4:.2f}")


# In[27]:


# from sklearn.metrics import confusion_matrix

# y_pred = vqc.predict(X_test)

# tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel().tolist()
# print(f"True negatives: {tn} ({tn / len(y_test)})\n False positives: {fp} ({fp / len(y_test)})\n False negatives: {fn} ({fn / len(y_test)})\n True positives: {tp} ({tp / len(y_test)})")

