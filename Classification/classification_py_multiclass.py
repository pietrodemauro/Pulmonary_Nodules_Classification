import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, auc, cohen_kappa_score, make_scorer
from scipy.stats import norm

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier

from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")


# ==========================
# Function for CI Calculation
# ==========================
def calculate_accuracy_ci(y_true, y_pred, confidence=0.95):
    n_success = np.sum(y_true == y_pred)
    n_total = len(y_true)
    if n_total == 0:
        return np.nan, np.nan, np.nan
    p_hat = n_success / n_total
    alpha = 1 - confidence
    z = norm.ppf(1 - alpha / 2)
    denominator = 1 + z**2 / n_total
    center = p_hat + (z**2 / (2 * n_total))
    term_sqrt = np.sqrt(p_hat * (1 - p_hat) / n_total + z**2 / (4 * n_total**2))
    ci_lower = (1 / denominator) * (center - z * term_sqrt)
    ci_upper = (1 / denominator) * (center + z * term_sqrt)
    return p_hat, ci_lower, ci_upper

# ==========================
# QWK Scorer for GridSearchCV
# ==========================
qwk_scorer = make_scorer(
    lambda yt, yp: cohen_kappa_score(yt, yp, weights="quadratic"),
    greater_is_better=True
)

# ==========================
# Load Dataset
# ==========================
df = pd.read_csv("/Users/jeromekeyaniyan/Documents/UAB/DA_O/Data Analysis/Practicum/Dataset/merged_features_clean (1).csv")
X = df.drop(columns=["FILE_NAME", "Malignancy_value"])
y = df["Malignancy_value"]

# ==========================
# Encode Labels
# ==========================
le = LabelEncoder()
y_encoded = le.fit_transform(y)
classes = list(le.classes_)
n_classes = len(classes)
y_bin = label_binarize(y_encoded, classes=range(n_classes))

# ==========================
# Train-Test Split
# ==========================
X_train, X_test, y_train_enc, y_test_enc = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)
y_train = le.inverse_transform(y_train_enc)
y_test = le.inverse_transform(y_test_enc)

# ==========================
# Model Definitions
# ==========================
models = {
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier(),
    "NeuralNet": MLPClassifier(max_iter=500, random_state=42),
    "RandomForest": RandomForestClassifier(random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42),
    "CatBoost": CatBoostClassifier(verbose=0, random_state=42),
    "EBM": ExplainableBoostingClassifier(random_state=42),
}

param_grids = {
    "SVM": {
        "clf__C": [0.1, 1, 10],
        "clf__kernel": ["linear", "rbf"],
        "clf__gamma": ["scale", "auto"]
    },
    "KNN": {
        "clf__n_neighbors": [3, 5, 7],
        "clf__weights": ["uniform", "distance"]
    },
    "NeuralNet": {
        "clf__hidden_layer_sizes": [(64,), (64, 32)],
        "clf__alpha": [0.0001, 0.001],
        "clf__solver": ["adam"]
    },
    "RandomForest": {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [None, 10, 20],
        "clf__min_samples_split": [2, 5]
    },
    "XGBoost": {
        "clf__n_estimators": [100, 200],
        "clf__learning_rate": [0.05, 0.1],
        "clf__max_depth": [3, 5]
    },
    "CatBoost": {
        "clf__iterations": [100, 200],
        "clf__learning_rate": [0.01, 0.1],
        "clf__depth": [3, 6]
    },
    "EBM": {
        "clf__interactions": [0, 1, 2],
        "clf__max_bins": [64, 128],
        "clf__learning_rate": [0.01, 0.05, 0.1],
        "clf__max_leaves": [3, 5]
    }
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
trained_models = {}

# ==========================
# Train with GridSearchCV
# ==========================
print("Training models with GridSearchCV")
for name in tqdm(models.keys(), desc="Training models"):
    model = models[name]
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", model)
    ])
    grid = GridSearchCV(
        pipe,
        param_grid=param_grids[name],
        scoring=qwk_scorer,
        cv=cv,
        n_jobs=-1
    )
    grid.fit(X_train, y_train_enc)
    trained_models[name] = grid.best_estimator_

    y_pred_enc = grid.best_estimator_.predict(X_test)
    y_proba = grid.best_estimator_.predict_proba(X_test)
    y_pred = le.inverse_transform(y_pred_enc)

    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    test_accuracy, acc_ci_lower, acc_ci_upper = calculate_accuracy_ci(y_test, y_pred)
    qwk = cohen_kappa_score(y_test_enc, y_pred_enc, weights="quadratic")

    try:
        auc_score = roc_auc_score(
            label_binarize(y_test_enc, classes=range(n_classes)),
            y_proba,
            multi_class="ovr"
        )
    except:
        auc_score = None

    results[name] = {
        "report": pd.DataFrame(report).transpose(),
        "confusion_matrix": pd.DataFrame(cm, index=[f"True_{i}" for i in classes], columns=[f"Pred_{i}" for i in classes]),
        "auc": auc_score,
        "f1_score": report["weighted avg"]["f1-score"],
        "best_params": grid.best_params_,
        "accuracy": test_accuracy,
        "accuracy_ci": (acc_ci_lower, acc_ci_upper),
        "qwk": qwk
    }

# (Rest of the script remains unchanged)


# ==========================
# Prepare Summary Results
# ==========================
print("Preparing summary results for saving...")
summary_data = []
for name, data in results.items():
    summary_data.append({
        "Model": name,
        "Accuracy": data["accuracy"],
        "CI_Lower": data["accuracy_ci"][0],
        "CI_Upper": data["accuracy_ci"][1],
        "AUC": data["auc"],
        "F1_Weighted": data["f1_score"],
        "QWK": data["qwk"],
        "Best_Parameters": str(data["best_params"])
    })

df_summary = pd.DataFrame(summary_data).set_index("Model")

# ==========================
# Save All Results
# ==========================
print("Saving results to Excel...")
output_excel = "classification_results_all_models.xlsx"
with pd.ExcelWriter(output_excel, engine="xlsxwriter") as writer:
    df_summary.to_excel(writer, sheet_name="Summary_Metrics_and_Params")
    for name, data in results.items():
        data["report"].to_excel(writer, sheet_name=f"{name}_Report")
        data["confusion_matrix"].to_excel(writer, sheet_name=f"{name}_ConfMatrix")
print(f"All results saved to: {output_excel}")

# ==========================
# ROC Curve Plot
# ==========================
plt.figure(figsize=(10, 7))
for name, model in trained_models.items():
    try:
        y_score = model.predict_proba(X_test)
        y_test_bin = label_binarize(y_test_enc, classes=range(n_classes))
        all_fpr = np.linspace(0, 1, 100)
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            mean_tpr += np.interp(all_fpr, fpr, tpr)
        mean_tpr /= n_classes
        macro_auc = auc(all_fpr, mean_tpr)
        plt.plot(all_fpr, mean_tpr, label=f"{name} (AUC = {macro_auc:.2f})")
    except Exception as e:
        print(f"ROC curve failed for {name}: {e}")

plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.title("ROC Curves (Macro-Averaged)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("roc_curves_all_models.png")
plt.show()

# ==========================
# Normalized Confusion Matrices
# ==========================
with PdfPages("confusion_matrices_all_models.pdf") as pdf:
    for name, data in results.items():
        print(f"Plotting confusion matrix for: {name}")
        cm = data["confusion_matrix"].values
        cm_normalized = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        plt.figure(figsize=(7, 5))
        sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues",
                    xticklabels=[f"Predicted {label}" for label in classes],
                    yticklabels=[f"Actual {label}" for label in classes])
        plt.title(f"Normalized Confusion Matrix: {name}", fontsize=14)
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.tight_layout()
        pdf.savefig()
        plt.show()

