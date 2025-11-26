import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, auc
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
    """
    Calculates the Accuracy and the Confidence Interval (Wilson Score Interval).
    
    Args:
        y_true (np.array): True labels.
        y_pred (np.array): Predicted labels.
        confidence (float): Confidence level (e.g., 0.95 for 95% CI).
        
    Returns:
        tuple: (accuracy, ci_lower, ci_upper)
    """
    
    # 1. Calculate Accuracy
    n_success = np.sum(y_true == y_pred)
    n_total = len(y_true)
    
    if n_total == 0:
        return np.nan, np.nan, np.nan
        
    p_hat = n_success / n_total
    
    # 2. Calculate the Z-score for the desired confidence level
    alpha = 1 - confidence
    z = norm.ppf(1 - alpha / 2) 
    
    # 3. Wilson Score Interval Formula Implementation
    n = n_total
    
    denominator = 1 + z**2 / n
    
    center = p_hat + (z**2 / (2 * n))
    
    term_sqrt = np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2))
    
    ci_lower = (1 / denominator) * (center - z * term_sqrt)
    ci_upper = (1 / denominator) * (center + z * term_sqrt)
    
    return p_hat, ci_lower, ci_upper

# ==========================
# Load Dataset
# ==========================
print("Loading dataset...")
df = pd.read_csv(r'C:\Users\pietr\Desktop\Data_Analysis_Data\Features\merged_features_clean.csv')
X = df.drop(columns=["FILE_NAME", "Diagnosis_value"])
y = df["Diagnosis_value"]

# ==========================
# Encode Labels
# ==========================
print("Encoding labels...")
le = LabelEncoder()
y_encoded = le.fit_transform(y)
classes = list(le.classes_)
n_classes = len(classes)
y_bin = label_binarize(y_encoded, classes=range(n_classes))

# ==========================
# Train-Test Split
# ==========================
print("Splitting train/test...")
X_train, X_test, y_train_enc, y_test_enc = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)
y_train = le.inverse_transform(y_train_enc)
y_test = le.inverse_transform(y_test_enc)

# ==========================
# Model Definitions
# ==========================
print("Defining models...")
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
        "clf__solver": ["adam"],
        "clf__activation":["relu","tanh"]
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
print("Training models with GridSearchCV...")
for name in tqdm(models.keys(), desc="Training models"):
    model = models[name]
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", model)
    ])
    grid = GridSearchCV(
        pipe,
        param_grid=param_grids[name],
        scoring="f1_weighted",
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
    try:
        auc_score = roc_auc_score(
            y_test_enc,
            y_proba,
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
        "accuracy_ci": (acc_ci_lower, acc_ci_upper)
    }

# ==========================
# Prepare Summary Results for Saving
# ==========================
print("Preparing summary results for saving...")

# Create a summary DataFrame including Accuracy and CIs
summary_data = []
for name, data in results.items():
    summary_data.append({
        "Model": name,
        "Accuracy": data["accuracy"],
        "CI_Lower": data["accuracy_ci"][0],
        "CI_Upper": data["accuracy_ci"][1],
        "AUC": data["auc"],
        "F1_Weighted": data["f1_score"],
        "Best_Parameters": str(data["best_params"]) # Convert params dict to string for Excel
    })
    
df_summary = pd.DataFrame(summary_data).set_index("Model")


# ==========================
# Save All Results
# ==========================
print("Saving results to Excel...")
output_excel = "Binary_classification//classification_results_all_models_binary.xlsx"
with pd.ExcelWriter(output_excel, engine="xlsxwriter") as writer:
    
    # SAVE THE SUMMARY TABLE with Accuracy and CIs
    df_summary.to_excel(writer, sheet_name="Summary_Metrics_and_Params") 
    
    for name, data in results.items():
        data["report"].to_excel(writer, sheet_name=f"{name}_Report")
        data["confusion_matrix"].to_excel(writer, sheet_name=f"{name}_ConfMatrix")
        # AUC is now included in the Summary sheet
        
print(f"All results saved to: {output_excel}")

# ==========================
# ROC Curve Plot
# ==========================
print("Plotting ROC curves...")
plt.figure(figsize=(10, 7))

for name, model in trained_models.items():
    try:
        X_input = X_test # X_test is the feature matrix for the test set
        y_score = model.predict_proba(X_input)
        
        # Determine the correct column for the positive class probability (index 1).
        
        if y_score.ndim == 2 and y_score.shape[1] > 1:
            # Standard binary case: use the probability of the positive class (index 1)
            y_proba_positive = y_score[:, 1]
        elif y_score.ndim == 2 and y_score.shape[1] == 1:
            # Non-standard case (as reported by the error): use the only available column (index 0)
            y_proba_positive = y_score[:, 0]
        else:
            # Fallback for unexpected probability array shape
            print(f"Invalid probability data shape for {name}. Skipping ROC.")
            continue
            
        # Calculate the standard binary ROC curve
        # y_test_enc are the true binary labels (0 or 1)
        fpr, tpr, _ = roc_curve(y_test_enc, y_proba_positive)
        auc_value = auc(fpr, tpr)
        
        # Plot the curve for the current model
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_value:.2f})")
        
    except Exception as e:
        print(f"ROC curve calculation failed for {name}: {e}")

plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.title("ROC Curves (Binary Classification)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("roc_curves_all_models.png")
plt.show()
print("ROC curves saved and displayed.")

# ==========================
# Normalized Confusion Matrices
# ==========================
print("Plotting normalized confusion matrices...")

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

print("All confusion matrices saved and displayed.")
