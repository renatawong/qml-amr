import subprocess
import os
import argparse
parser = argparse.ArgumentParser(description="Quantum ML pipeline for learning antimicrobial resistance on patient EHR")
parser.add_argument("-g", "--gpuaccel", type=bool, default=False, help="Use a GPU accelerated sampler?")
parser.add_argument("-s", "--shortlist", type=bool, default=False, help="Use a drug shortlist? Leave unset to use all.")

shortlist = ['AMP.csv', 'CFR.csv', 'CXM.csv', 'FOF.csv', 'GEN.csv', 'LZD.csv', 'MFG.csv', 'MIN.csv', 'PEN.csv']

args = parser.parse_args()

if args.shortlist:
    drugs_list = shortlist
else:
    # Every tested antibiotic (AST_code) in the corrected labels from the preprocessing notebook.
    import pandas as pd
    from amr_code_fixes import CORRECTED_DIR, LABELS_FILE
    codes = pd.read_csv(CORRECTED_DIR / LABELS_FILE, usecols=["AST_code"])["AST_code"]
    drugs_list = [f"{code}.csv" for code in sorted(codes.dropna().unique())]

for filename in drugs_list:

    drug = filename.replace(".csv", "")
    if args.gpuaccel:
        raw = subprocess.run(f"python3.11 ./quantum_ml_pipeline.py -d {drug} -g 1", shell=True, capture_output=True, text=True).stdout.strip()
        over = subprocess.run(f"python3.11 ./quantum_ml_pipeline.py -d {drug} -o 1 -g 1", shell=True, capture_output=True, text=True).stdout.strip()
        under = subprocess.run(f"python3.11 ./quantum_ml_pipeline.py -d {drug} -u 1 -g 1", shell=True, capture_output=True, text=True).stdout.strip()
    else:
        raw = subprocess.run(f"python3.11 ./quantum_ml_pipeline.py -d {drug}", shell=True, capture_output=True, text=True).stdout.strip()
        over = subprocess.run(f"python3.11 ./quantum_ml_pipeline.py -d {drug} -o 1", shell=True, capture_output=True, text=True).stdout.strip()
        under = subprocess.run(f"python3.11 ./quantum_ml_pipeline.py -d {drug} -u 1", shell=True, capture_output=True, text=True).stdout.strip()
    
    result_raw = subprocess.run(f"python3.11 ./qml_evaluation.py -d {drug} -m {raw}", shell=True, capture_output=True, text=True).stdout.strip()
    result_over = subprocess.run(f"python3.11 ./qml_evaluation.py -d {drug} -m {over}", shell=True, capture_output=True, text=True).stdout.strip()
    result_under = subprocess.run(f"python3.11 ./qml_evaluation.py -d {drug} -m {under}", shell=True, capture_output=True, text=True).stdout.strip()
    
    with open(f"QML Results/{drug.replace('/', '')}.txt", "w+") as file:
        file.write(f"{result_raw}\n{result_over}\n{result_under}")
