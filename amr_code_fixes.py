"""Helpers for the two fixes described in AMR-code-fixes.pdf.

Fix 1 (labels): every resistance result is tied to the antibiotic that the lab
actually tested (``AST_code``) for one culture, instead of to an antibiotic the
patient took before (``drug_code`` from the prior-medication table).

Fix 2 (patient split): the train/test split is made once, by patient, before
any balancing, and saved to a file. Both the classical and the quantum models
read that same file, so they are trained on the same patients and scored on
exactly the same held-out culture results. Balancing (under/oversampling),
encoding, scaling and PCA are fitted on training rows only.

Typical use, in the preprocessing notebook::

    labels = culture_antibiotic_labels(microbiology)
    cohort = join_preorder_features(labels, culture_features)
    manifest = make_patient_split(cohort, test_fraction=0.2, seed=42)

and in the training scripts::

    drug_rows = load_corrected_cohort("AMP")
    train, test = split_cohort(drug_rows, load_patient_split())
    model, preprocessor = fit_model(model, preprocessor, train, columns, sampler)
    predictions = score_holdout(model, preprocessor, test, columns)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OrdinalEncoder

# --------------------------------------------------------------------------
# Column names and file locations
# --------------------------------------------------------------------------

CULTURE_KEY = ["anon_id", "order_proc_id_coded"]
ROW_KEY = CULTURE_KEY + ["AST_code"]
ORDER_TIME = "order_time_jittered_utc_shifted"
LABEL = "resistant"

# Read patient and culture IDs as text everywhere, so that "00123" and 123
# (or 123.0 after a missing value) can never be confused when tables are joined.
ID_TYPES = {"anon_id": "string", "order_proc_id_coded": "string"}

# Model inputs, grouped by how they are prepared.
ENCODED_COLUMNS = ["age", "gender", "procedure_description"]
CONTINUOUS_COLUMNS = [
    "adi_score",
    "nursing_home_visit_culture",
    "last_dose_to_culture",
    "procedure_days_culture",
]
WARD_COLUMNS = [
    "hosp_ward_IP",
    "hosp_ward_OP",
    "hosp_ward_ER",
    "hosp_ward_UC",
    "hosp_ward_day_surg",
]
WARD_CODE = "wards_int"
COMORBIDITY_PREFIX = "comorbidity: "

# Missing continuous values were filled with this number in the original code.
MISSING_VALUE = -9999999

CORRECTED_DIR = Path("dataset") / "corrected"
FEATURES_FILE = "culture_features.csv"
LABELS_FILE = "culture_antibiotic_labels.csv"
SPLIT_FILE = "patient_split.csv"


# --------------------------------------------------------------------------
# Fix 1: one label per culture and tested antibiotic
# --------------------------------------------------------------------------


def culture_antibiotic_labels(microbiology):
    """Return one row per culture and tested antibiotic, with a 0/1 label.

    Uses only "Susceptible" and "Resistant" results. If a culture has more
    than one definitive result for the same antibiotic, it counts as resistant
    when any of them is resistant. Intermediate, other and missing results are
    left out, because they do not establish susceptibility.
    """
    _require_columns(microbiology, ROW_KEY + ["CLSI_2022_pheno"], "microbiology")
    _require_string_ids(microbiology, CULTURE_KEY, "microbiology")

    lab = microbiology[ROW_KEY + ["CLSI_2022_pheno"]].copy()
    lab["AST_code"] = lab["AST_code"].astype("string").str.strip().str.upper()
    phenotype = lab["CLSI_2022_pheno"].astype("string").str.strip().str.lower()
    lab[LABEL] = phenotype.map({"susceptible": 0, "resistant": 1})
    lab = lab.dropna(subset=ROW_KEY + [LABEL])
    lab = lab.loc[lab["AST_code"].ne("")].copy()
    lab[LABEL] = lab[LABEL].astype("int8")

    # With multiple definitive results, any resistant result makes the
    # culture-antibiotic pair resistant. Pairs without a definitive result
    # were excluded above.
    return lab.groupby(ROW_KEY, as_index=False)[LABEL].max()


def join_preorder_features(labels, culture_features):
    """Attach model inputs to each culture-antibiotic label.

    ``culture_features`` must have exactly one row per culture (``anon_id`` and
    ``order_proc_id_coded``) and should hold only information that was
    available when the culture was ordered. Every label row keeps its own
    tested antibiotic; nothing is collapsed to one row per patient.

    Labels for cultures that have no row in ``culture_features`` are dropped.
    """
    _require_columns(labels, ROW_KEY + [LABEL], "labels")
    _require_columns(culture_features, CULTURE_KEY, "culture_features")
    _require_string_ids(labels, CULTURE_KEY, "labels")
    _require_string_ids(culture_features, CULTURE_KEY, "culture_features")

    if culture_features.duplicated(subset=CULTURE_KEY).any():
        raise ValueError(
            "culture_features has more than one row for some cultures; "
            "reduce it to one row per anon_id and order_proc_id_coded first."
        )
    clashing = set(labels.columns) & set(culture_features.columns) - set(CULTURE_KEY)
    if clashing:
        raise ValueError(f"culture_features must not contain {sorted(clashing)}")

    cohort = labels.merge(
        culture_features, on=CULTURE_KEY, how="inner", validate="many_to_one"
    )
    return cohort.reset_index(drop=True)


def attach_culture_table(cultures, table, columns, aggregate="first"):
    """Add ``columns`` from ``table`` to ``cultures`` (one row per culture).

    The join uses the most specific key the table has: the culture ID, else
    patient and culture order time, else patient only. ``table`` is first
    reduced to one row per key with ``aggregate`` (for example "first",
    "last", "max" or "min"), so the result still has one row per culture.

    Returns the joined table and the key that was used, so the notebook can
    show which tables are per culture and which are per patient.
    """
    for key in (CULTURE_KEY, ["anon_id", ORDER_TIME], ["anon_id"]):
        if set(key) <= set(table.columns) and set(key) <= set(cultures.columns):
            break
    _require_columns(table, key + list(columns), "table")
    _require_string_ids(table, [k for k in key if k in ID_TYPES], "table")

    reduced = table[key + list(columns)]
    reduced = reduced.groupby(key, as_index=False, sort=False).agg(
        {column: aggregate for column in columns}
    )
    joined = cultures.merge(reduced, on=key, how="left", validate="many_to_one")
    return joined, key


# --------------------------------------------------------------------------
# Fix 2: split by patient once, then balance training rows only
# --------------------------------------------------------------------------


def make_patient_split(cohort, test_fraction=0.2, seed=42):
    """Assign each patient to "train" or "test" and return the assignment.

    The split is made over all patients in the corrected cohort, so a patient
    is on the same side for every antibiotic. Save the result once and reuse
    it; do not recreate it for each model.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    _require_string_ids(cohort, ["anon_id"], "cohort")

    patients = np.sort(cohort["anon_id"].dropna().unique().astype(str))
    n_test = int(round(len(patients) * test_fraction))
    if n_test == 0 or n_test == len(patients):
        raise ValueError("Too few patients for this test_fraction")

    rng = np.random.default_rng(seed)
    test_patients = set(rng.choice(patients, size=n_test, replace=False))
    manifest = pd.DataFrame({"anon_id": pd.array(patients, dtype="string")})
    manifest["split"] = np.where(manifest["anon_id"].isin(test_patients), "test", "train")
    return manifest


def split_cohort(rows, manifest):
    """Split ``rows`` into training and test rows using the saved assignment.

    All rows of a patient go to the same side. Raises an error if a patient is
    missing from the assignment, or if any patient ends up on both sides.
    """
    _require_columns(manifest, ["anon_id", "split"], "manifest")
    _require_string_ids(rows, ["anon_id"], "rows")
    _require_string_ids(manifest, ["anon_id"], "manifest")
    if manifest["anon_id"].duplicated().any():
        raise ValueError("The patient split lists some patients more than once")
    unknown = set(manifest["split"].unique()) - {"train", "test"}
    if unknown:
        raise ValueError(f"Unexpected split values: {sorted(unknown)}")

    assigned = rows.merge(
        manifest[["anon_id", "split"]], on="anon_id", how="left", validate="many_to_one"
    )
    missing = assigned["split"].isna()
    if missing.any():
        raise ValueError(
            f"{assigned.loc[missing, 'anon_id'].nunique()} patients are not in the "
            "patient split. Recreate the split from the full corrected cohort."
        )

    train = assigned.loc[assigned["split"].eq("train")].drop(columns="split")
    test = assigned.loc[assigned["split"].eq("test")].drop(columns="split")
    check_no_patient_overlap(train, test)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def check_no_patient_overlap(train, test):
    """Raise an error if any patient ID appears in both train and test."""
    shared = set(train["anon_id"]) & set(test["anon_id"])
    if shared:
        raise ValueError(f"{len(shared)} patients appear in both train and test")
    return 0


def fit_model(model, preprocessor, train, predictor_columns, sampler=None, max_rows=None, seed=42):
    """Fit the preprocessor, optional sampler and model on training rows only.

    ``sampler`` is an imbalanced-learn sampler (for example RandomUnderSampler
    or SMOTENC), or None for an unbalanced run. ``max_rows`` optionally takes a
    stratified random subset of the training rows (after balancing), for slow
    models; the test rows are never touched.
    """
    x_train = preprocessor.fit_transform(train[predictor_columns])
    y_train = train[LABEL].to_numpy()
    if sampler is not None:
        x_train, y_train = sampler.fit_resample(x_train, y_train)
    if max_rows is not None and max_rows < len(y_train):
        from sklearn.utils import resample

        x_train, y_train = resample(
            x_train, y_train, n_samples=max_rows, replace=False,
            stratify=y_train, random_state=seed,
        )
    model.fit(x_train, y_train)
    return model, preprocessor


def score_holdout(model, preprocessor, test, predictor_columns):
    """Score test rows with an already fitted preprocessor and model.

    Returns one row per test culture-antibiotic pair with its IDs, true label
    and predicted probability of resistance, so that predictions from
    different models can be lined up row by row.
    """
    x_test = preprocessor.transform(test[predictor_columns])
    scores = np.asarray(model.predict_proba(x_test))[:, 1]
    predictions = test[ROW_KEY + [LABEL]].copy().reset_index(drop=True)
    predictions["score"] = scores
    return predictions


def report_metrics(predictions, title, threshold=0.5):
    """Print accuracy, confusion matrix, AUROC and PRAUC for ``predictions``."""
    from sklearn.metrics import (
        accuracy_score, average_precision_score, confusion_matrix, roc_auc_score,
    )

    y_true = predictions[LABEL].to_numpy()
    y_pred = predictions["score"].to_numpy() >= threshold
    n = len(y_true)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel().tolist()
    print(f"   {title}")
    print(f"    Test rows: {n} ({predictions['anon_id'].nunique()} patients)")
    print(f"    Accuracy: {accuracy_score(y_true, y_pred)}")
    print(
        f"    Confusion Matrix\n     True negatives: {tn} ({tn / n})\n"
        f"     False positives: {fp} ({fp / n})\n     False negatives: {fn} ({fn / n})\n"
        f"     True positives: {tp} ({tp / n})"
    )
    if len(np.unique(y_true)) == 2:
        print(f"    AUROC: {roc_auc_score(y_true, predictions['score']):.4f}")
        print(f"    PRAUC: {average_precision_score(y_true, predictions['score']):.4f}")
    else:
        print("    AUROC/PRAUC: not defined (test rows contain only one class)")


# --------------------------------------------------------------------------
# Loading the corrected data and building the input preparation steps
# --------------------------------------------------------------------------


def load_corrected_cohort(drug, data_dir=CORRECTED_DIR):
    """Return the corrected rows for one tested antibiotic (an AST_code)."""
    data_dir = Path(data_dir)
    labels = pd.read_csv(data_dir / LABELS_FILE, dtype={**ID_TYPES, "AST_code": "string"})
    drug = str(drug).strip().upper()
    labels = labels.loc[labels["AST_code"].eq(drug)]
    if labels.empty:
        raise ValueError(f"No results for tested antibiotic {drug!r} in {data_dir / LABELS_FILE}")
    features = pd.read_csv(data_dir / FEATURES_FILE, dtype=ID_TYPES)
    return join_preorder_features(labels, features)


def load_patient_split(data_dir=CORRECTED_DIR):
    """Read the saved patient split made by the preprocessing notebook."""
    return pd.read_csv(Path(data_dir) / SPLIT_FILE, dtype={"anon_id": "string"})


def comorbidity_columns(columns):
    return [c for c in columns if str(c).startswith(COMORBIDITY_PREFIX)]


def predictor_columns(cohort, reduce_comorbidities):
    """List the model inputs.

    With ``reduce_comorbidities`` the five ward flags are replaced by the
    single ward code, as in the original 20-feature models; the comorbidity
    flags are then reduced by PCA inside the preprocessor (fitted on training
    rows only).
    """
    wards = [WARD_CODE] if reduce_comorbidities else WARD_COLUMNS
    columns = ENCODED_COLUMNS + wards + comorbidity_columns(cohort.columns) + CONTINUOUS_COLUMNS
    _require_columns(cohort, columns, "cohort")
    return columns


def _as_text(frame):
    # Missing categories become their own category, as in the original code
    # (which filled them with MISSING_VALUE before converting to text).
    frame = frame.astype(object)
    return frame.where(frame.notna(), str(MISSING_VALUE)).astype(str)


def build_preprocessor(columns, comorbidity_components=None, scale_to_pi=False,
                       output_components=None, seed=42):
    """Return an unfitted preprocessor and the positions of categorical outputs.

    Output columns come in this order: encoded categories, flags (wards, and
    comorbidities when not reduced), comorbidity PCA components (when
    reduced), then continuous values. The categorical positions are what
    SMOTENC needs; they are empty when ``output_components`` applies a final
    PCA, because every output is then continuous.
    """
    comorbidities = comorbidity_columns(columns)
    encoded = [c for c in columns if c in ENCODED_COLUMNS]
    continuous = [c for c in columns if c in CONTINUOUS_COLUMNS]
    flags = [c for c in columns if c not in encoded + continuous + comorbidities]
    if comorbidity_components is None:
        flags += comorbidities

    parts = [
        ("encoded",
         make_pipeline(
             FunctionTransformer(_as_text, feature_names_out="one-to-one"),
             OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         ),
         encoded),
        ("flags", SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True), flags),
    ]
    if comorbidity_components is not None:
        parts.append((
            "comorbidity_pca",
            make_pipeline(
                SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True),
                PCA(n_components=comorbidity_components, random_state=seed),
            ),
            comorbidities,
        ))
    parts.append((
        "continuous",
        SimpleImputer(strategy="constant", fill_value=MISSING_VALUE, keep_empty_features=True),
        continuous,
    ))

    steps = [ColumnTransformer(parts, remainder="drop")]
    if scale_to_pi:
        steps.append(MinMaxScaler(feature_range=(-np.pi, np.pi)))
    if output_components is not None:
        steps.append(PCA(n_components=output_components, random_state=seed))
        categorical = []
    else:
        categorical = list(range(len(encoded) + len(flags)))
    return make_pipeline(*steps), categorical


def make_sampler(oversample, undersample, categorical_positions, seed=42):
    """Return the balancing step for training rows, or None."""
    if oversample and undersample:
        raise ValueError("You cannot both oversample and undersample!")
    if undersample:
        from imblearn.under_sampling import RandomUnderSampler

        return RandomUnderSampler(sampling_strategy=1, random_state=seed)
    if oversample:
        if categorical_positions:
            from imblearn.over_sampling import SMOTENC

            return SMOTENC(categorical_features=categorical_positions,
                           sampling_strategy=1, random_state=seed)
        from imblearn.over_sampling import SMOTE

        return SMOTE(sampling_strategy=1, random_state=seed)
    return None


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


def _require_columns(frame, columns, name):
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise KeyError(f"{name} is missing columns: {missing}")


def _require_string_ids(frame, columns, name):
    for column in columns:
        if column in frame.columns and not pd.api.types.is_string_dtype(frame[column]):
            raise TypeError(
                f"{name}[{column!r}] must be read as text, e.g. "
                f"pd.read_csv(..., dtype={ID_TYPES})"
            )
