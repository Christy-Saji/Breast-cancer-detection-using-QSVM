"""
Quantum Breast Cancer Classifier - Pure Quantum Mode (Fixed)
============================================================
Clean quantum-classical hybrid classifier with full quantum kernel compatibility.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import warnings

warnings.filterwarnings("ignore")

# --- Quantum imports with proper error handling ---
QUANTUM_AVAILABLE = False
try:
    from qiskit.circuit.library import ZZFeatureMap
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    from qiskit_machine_learning.algorithms import QSVC

    QUANTUM_AVAILABLE = True
    print("✅ Quantum libraries loaded successfully!")
except ImportError as e:
    print(f"❌ Quantum libraries not available: {e}")
    print("Install with: pip install qiskit qiskit-aer qiskit-machine-learning")


class QuantumBreastCancerClassifier:
    """
    Pure quantum classifier plus Random Forest comparison.
    Preprocessing: StandardScaler -> PCA(n_qubits)
    Quantum: QSVC with ZZFeatureMap and FidelityQuantumKernel
    Meta model: LogisticRegression on QSVC predictions (for demonstration)
    """

    def __init__(self, n_qubits=4, random_state=42):
        if not QUANTUM_AVAILABLE:
            raise RuntimeError("Quantum libraries missing, cannot proceed.")

        self.n_qubits = n_qubits
        self.random_state = random_state

        # Preprocessing components
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_qubits, random_state=random_state)

        # Models
        self.quantum_svm = None
        self.quantum_kernel = None
        self.feature_map = None

        self.meta_model = LogisticRegression(random_state=random_state)
        self.rf_model = RandomForestClassifier(n_estimators=50, random_state=random_state)

        self.is_fitted = False
        self.results = {}

        self._setup_quantum()

    def _setup_quantum(self):
        """Setup the quantum kernel and QSVC (no deprecated sampler args)."""
        print(f"🌀 Setting up quantum components with {self.n_qubits} qubits...")
        self.feature_map = ZZFeatureMap(
            feature_dimension=self.n_qubits, reps=2, entanglement="full"
        )
        print(f" 📊 Feature map depth: {self.feature_map.depth()}")

        self.quantum_kernel = FidelityQuantumKernel(feature_map=self.feature_map)
        self.quantum_svm = QSVC(quantum_kernel=self.quantum_kernel)
        print("✅ Quantum setup completed successfully!")

    # ----------------- Public API -----------------

    def fit(self, X, y):
        """
        Train QSVM (on a subset for speed), meta-learner, and Random Forest.
        Expects X,y already split to TRAIN set before calling.
        """
        print("🔬 Training PURE Quantum Model...")
        X_scaled = self.scaler.fit_transform(X)
        X_processed = self.pca.fit_transform(X_scaled)
        print(f" 📊 Processed data shape: {X_processed.shape}")
        print(
            f" 📈 PCA variance explained: {np.sum(self.pca.explained_variance_ratio_):.1%}"
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_processed, y, test_size=0.2, random_state=self.random_state, stratify=y
        )

        # Fit Quantum SVM on a capped subset (optional speed tweak)
        n_train = min(80, len(X_train))
        X_train_q = X_train[:n_train]
        y_train_q = y_train[:n_train]
        print(f" 🌀 Quantum training on {n_train} samples")
        self.quantum_svm.fit(X_train_q, y_train_q)

        quantum_pred_val = self.quantum_svm.predict(X_val)
        quantum_acc = accuracy_score(y_val, quantum_pred_val)
        print(f" ✅ Quantum SVM validation accuracy: {quantum_acc:.4f}")

        # Meta learner uses QSVM predictions (toy example)
        meta_features = quantum_pred_val.astype(float).reshape(-1, 1)
        self.meta_model.fit(meta_features, y_val)
        meta_pred = self.meta_model.predict(meta_features)
        meta_acc = accuracy_score(y_val, meta_pred)

        # Random Forest trained on classical (PCA) features
        print("🌲 Training Random Forest model...")
        self.rf_model.fit(X_train, y_train)
        rf_pred_val = self.rf_model.predict(X_val)
        rf_acc = accuracy_score(y_val, rf_pred_val)
        print(f" ✅ Random Forest validation accuracy: {rf_acc:.4f}")

        # Confusion matrices (validation)
        rf_confusion = confusion_matrix(y_val, rf_pred_val)
        quantum_confusion = confusion_matrix(y_val, quantum_pred_val)

        self.results = {
            "model_type": "Pure Quantum + RF",
            "quantum_accuracy": quantum_acc,
            "meta_accuracy": meta_acc,
            "rf_accuracy": rf_acc,
            "quantum_enabled": True,
            "n_features_original": X.shape[1],
            "n_features_processed": X_processed.shape[1],
            "pca_variance_explained": float(
                np.sum(self.pca.explained_variance_ratio_)
            ),
            "rf_confusion_matrix": rf_confusion.tolist(),
            "quantum_confusion_matrix": quantum_confusion.tolist(),
        }
        self.is_fitted = True
        print("✅ Training completed! Model type: Pure Quantum + RF")
        return self

    def predict(self, X):
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        X_scaled = self.scaler.transform(X)
        X_processed = self.pca.transform(X_scaled)
        quantum_pred = self.quantum_svm.predict(X_processed).astype(float)
        meta_features = quantum_pred.reshape(-1, 1)
        return self.meta_model.predict(meta_features)

    def predict_proba(self, X):
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        X_scaled = self.scaler.transform(X)
        X_processed = self.pca.transform(X_scaled)
        quantum_pred = self.quantum_svm.predict(X_processed).astype(float)
        meta_features = quantum_pred.reshape(-1, 1)
        return self.meta_model.predict_proba(meta_features)

    def predict_rf(self, X):
        """Predict with Random Forest."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        X_scaled = self.scaler.transform(X)
        X_processed = self.pca.transform(X_scaled)
        return self.rf_model.predict(X_processed)

    def get_results_summary(self):
        if not self.results:
            return "No results available - model not fitted yet."
        quantum_acc = self.results.get("quantum_accuracy")
        rf_acc = self.results.get("rf_accuracy")
        quantum_acc_str = f"{quantum_acc:.4f}" if quantum_acc is not None else "N/A"
        rf_acc_str = f"{rf_acc:.4f}" if rf_acc is not None else "N/A"
        summary = f"""
🎯 MODEL PERFORMANCE SUMMARY
============================
Model Type: {self.results['model_type']}
Quantum Enabled: {'✅ Yes' if self.results['quantum_enabled'] else '❌ No'}

📊 Validation Accuracies:
- Quantum SVM: {quantum_acc_str}
- Random Forest: {rf_acc_str}
- Meta-learner: {self.results['meta_accuracy']:.4f}

🔧 Data Processing:
- Original features: {self.results['n_features_original']}
- Processed features: {self.results['n_features_processed']}
- PCA variance explained: {self.results['pca_variance_explained']:.1%}
"""
        return summary


# ----------------- Helpers & Pipeline -----------------


def load_breast_cancer_data():
    data = load_breast_cancer()
    return data.data, data.target, data.feature_names, data.target_names


def run_complete_analysis(n_qubits=4, test_size=0.2, random_state=42):
    """
    Full pipeline: load data, split, fit model, evaluate on holdout, return metrics & artifacts.
    """
    print("🚀 RUNNING PURE QUANTUM BREAST CANCER ANALYSIS")
    print("=" * 50)

    X, y, feature_names, target_names = load_breast_cancer_data()
    print(f"📊 Loaded dataset: {X.shape[0]} samples, {X.shape[1]} features")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=random_state, stratify=y
    )

    model = QuantumBreastCancerClassifier(n_qubits=n_qubits, random_state=random_state)
    model.fit(X_train, y_train)

    print("\n🎯 Testing on holdout set...")
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    rf_pred = model.predict_rf(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    rf_acc = accuracy_score(y_test, rf_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    rf_conf = confusion_matrix(y_test, rf_pred)
    quantum_conf = confusion_matrix(y_test, y_pred)

    print("\n📈 FINAL TEST RESULTS:")
    print(f"Quantum Accuracy: {accuracy:.4f}")
    print(f"Random Forest Accuracy: {rf_acc:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(model.get_results_summary())

    return {
        "model": model,
        "accuracy": float(accuracy),
        "rf_accuracy": float(rf_acc),
        "roc_auc": float(roc_auc),
        "predictions": y_pred.tolist(),
        "rf_predictions": rf_pred.tolist(),
        "probabilities": y_pred_proba.tolist(),
        "test_labels": y_test.tolist(),
        "quantum_confusion_matrix": quantum_conf.tolist(),
        "rf_confusion_matrix": rf_conf.tolist(),
        "feature_names": list(feature_names),
        "target_names": list(target_names),
    }


if __name__ == "__main__":
    results = run_complete_analysis()
    print("\n🎉 Pure quantum analysis completed successfully!")
