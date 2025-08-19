# visualization_utils.py
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, PrecisionRecallDisplay
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, RocCurveDisplay, roc_curve, auc
import os
from datetime import datetime

# Create a central plots directory if not exists
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

def _get_plot_path(method_name, plot_type):
    """Generate a timestamped file path for saving plots."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"{method_name}_{plot_type}_{timestamp}.png"
    return os.path.join(PLOTS_DIR, filename)

# ---------------- Confusion Matrix ----------------
def plot_confusion_matrix(y_true, y_pred, method_name="Model"):
    """
    Plots and saves a confusion matrix automatically into plots/ directory.
    """
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"{method_name} - Confusion Matrix")

    save_path = _get_plot_path(method_name, "confusion_matrix")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    return save_path

# ---------------- ROC Curve ----------------
def plot_roc_curve(model, X_test, y_test, method_name="Model"):
    """
    Plots and saves the ROC curve automatically into plots/ directory.
    """
    y_score = model.predict_proba(X_test)[:, 1]  # Probabilities for positive class
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)

    RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc, estimator_name=method_name).plot()
    plt.title(f"{method_name} - ROC Curve (AUC = {roc_auc:.4f})")

    save_path = _get_plot_path(method_name, "roc_curve")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# ---------------- Precision-Recall Curve ----------------
def plot_precision_recall_curve(model, X_test, y_test, method_name="Model"):
    """
    Plots and saves the Precision-Recall curve automatically into plots/ directory.
    """
    y_score = model.predict_proba(X_test)[:, 1]  # Probabilities for positive class
    precision, recall, _ = precision_recall_curve(y_test, y_score)

    disp = PrecisionRecallDisplay(precision=precision, recall=recall)
    disp.plot()
    plt.title(f"{method_name} - Precision-Recall Curve")

    save_path = _get_plot_path(method_name, "precision_recall_curve")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    return save_path

