"""
Fixed Streamlit App - No Import Issues
=====================================
Clean Streamlit app that imports the fixed quantum classifier and compares to Random Forest.
"""

import streamlit as st

# 🚨 MUST be the first Streamlit command:
st.set_page_config(
    page_title="🌀 Quantum ML Fixed",
    page_icon="⚛️",
    layout="wide",
)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time

# Import from the FIXED quantum classifier
try:
    from quantum_classifier_fixed import (
        QuantumBreastCancerClassifier,
        run_complete_analysis,
        load_breast_cancer_data,
    )
    st.success("✅ Successfully imported quantum classifier!")
except ImportError as e:
    st.error(f"❌ Import failed: {e}")
    st.error("Make sure quantum_classifier_fixed.py is in the same directory")
    st.info("Files needed: quantum_classifier_fixed.py and app_fixed.py")
    st.stop()


def main():
    st.title("🌀 Quantum Breast Cancer Detection")
    st.info("✅ All imports successful — ready to run quantum analysis!")
    st.markdown("---")

    st.sidebar.title("⚙️ Settings")
    n_qubits = st.sidebar.selectbox("🌀 Qubits (PCA components)", [3, 4, 5], index=1)
    test_size = float(st.sidebar.slider("📊 Test Size", 0.1, 0.3, 0.2, 0.05))
    random_seed = int(st.sidebar.number_input("🎲 Random Seed", 1, 1000, 42))

    tab1, tab2 = st.tabs(["🚀 Analysis", "📊 Results"])
    with tab1:
        analysis_tab(n_qubits, test_size, random_seed)
    with tab2:
        if "results" in st.session_state:
            results_tab()
        else:
            st.info("👈 Run analysis first to see results")


def analysis_tab(n_qubits, test_size, random_seed):
    st.subheader("📊 Dataset Overview")
    try:
        X, y, feature_names, target_names = load_breast_cancer_data()
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📋 Samples", f"{X.shape[0]}")
        with col2:
            st.metric("🔢 Features", f"{X.shape[1]}")
        with col3:
            st.metric("⚛️ Qubits", f"{n_qubits}")
        with col4:
            st.metric("📊 Test Size", f"{test_size:.0%}")

        st.subheader("📈 Class Distribution")
        class_counts = pd.Series(y).value_counts()
        fig = px.pie(
            values=[class_counts[0], class_counts[1]],
            names=["Benign", "Malignant"],
            title="Breast Cancer Cases",
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Failed to load dataset: {e}")
        return

    st.markdown("---")
    st.subheader("🔬 Quantum-Classical Hybrid Architecture")
    architecture_steps = [
        "📊 **Data Preprocessing**: StandardScaler + PCA (30 → n_qubits)",
        "🌲 **Classical Component**: Random Forest (50 trees)",
        "🌀 **Quantum Component**: QSVM with ZZ Feature Map",
        "🧠 **Meta-Learning**: Logistic Regression on QSVM predictions",
        "🎯 **Final Prediction**: Hybrid ensemble output",
    ]
    for step in architecture_steps:
        st.markdown(f"- {step}")
    st.markdown("---")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 Run Quantum Analysis", type="primary", use_container_width=True):
            run_analysis(n_qubits, test_size, random_seed)


def run_analysis(n_qubits, test_size, random_seed):
    progress_bar = st.progress(0)
    status_text = st.empty()
    try:
        status_text.text("🔧 Initializing quantum classifier...")
        progress_bar.progress(20)
        time.sleep(0.2)

        status_text.text("📊 Loading and preprocessing data...")
        progress_bar.progress(40)
        time.sleep(0.2)

        status_text.text("🎯 Training quantum-classical hybrid model...")
        progress_bar.progress(60)

        with st.spinner("Training in progress..."):
            results = run_complete_analysis(
                n_qubits=int(n_qubits),
                test_size=float(test_size),
                random_state=int(random_seed),
            )

        progress_bar.progress(90)
        status_text.text("✅ Analysis completed!")
        time.sleep(0.2)

        st.session_state.results = results

        progress_bar.progress(100)
        status_text.text("🎉 Success!")
        st.success("✅ Quantum-Classical Analysis Completed!")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🎯 Quantum Accuracy", f"{results['accuracy']:.4f}")
        with col2:
            st.metric("🌲 RF Accuracy", f"{results['rf_accuracy']:.4f}")
        with col3:
            st.metric("📈 ROC-AUC", f"{results['roc_auc']:.3f}")

        with st.expander("📋 Detailed Model Summary"):
            summary = results["model"].get_results_summary()
            st.text(summary)

        st.info("👉 Check the Results tab for detailed analysis!")
    except Exception as e:
        progress_bar.progress(0)
        status_text.text("")
        st.error(f"❌ Analysis failed: {str(e)}")
        st.error("**Debugging Information:**")
        st.code(f"Error type: {type(e).__name__}")
        st.code(f"Error message: {str(e)}")
        if "qiskit" in str(e).lower():
            st.info("🔧 **Fix**: Install quantum packages:")
            st.code("pip install qiskit qiskit-aer qiskit-machine-learning")
        st.exception(e)


def results_tab():
    results = st.session_state.results
    model = results["model"]

    st.subheader("📊 Performance Results")

    # Display model metrics
    col1, col2, col3, col4 = st.columns(4)
    rf_acc = results.get("rf_accuracy", None)
    quantum_acc = results.get("accuracy", None)
    meta_acc = model.results.get("meta_accuracy", None)
    quantum_enabled = model.results.get("quantum_enabled", False)
    model_type = model.results.get("model_type", "Unknown")

    with col1:
        st.metric(
            "🌲 Random Forest Accuracy",
            f"{rf_acc:.4f}" if rf_acc is not None else "N/A",
        )
    with col2:
        st.metric(
            "🌀 Quantum SVM Accuracy",
            f"{quantum_acc:.4f}" if quantum_acc is not None else "N/A",
        )
    with col3:
        st.metric(
            "🧠 Meta-Learner Accuracy",
            f"{meta_acc:.4f}" if meta_acc is not None else "N/A",
        )
    with col4:
        st.metric("🔬 Model Type", model_type)
        st.metric("🌀 Quantum Enabled", "✅ Yes" if quantum_enabled else "❌ No")

    st.markdown("---")

    # Side-by-side confusion matrices (holdout/test)
    st.subheader("Confusion Matrices (Test Set)")
    cm1, cm2 = st.columns(2)
    with cm1:
        st.markdown("#### 🌀 Quantum SVM")
        q_cm = np.array(results.get("quantum_confusion_matrix"))
        fig_q = px.imshow(
            q_cm,
            text_auto=True,
            color_continuous_scale="Blues",
            title="Quantum SVM Confusion Matrix",
        )
        fig_q.update_xaxes(tickvals=[0, 1], ticktext=["Benign", "Malignant"])
        fig_q.update_yaxes(tickvals=[0, 1], ticktext=["Benign", "Malignant"])
        st.plotly_chart(fig_q, use_container_width=True)
    with cm2:
        st.markdown("#### 🌲 Random Forest")
        rf_cm = np.array(results.get("rf_confusion_matrix"))
        fig_rf = px.imshow(
            rf_cm,
            text_auto=True,
            color_continuous_scale="Viridis",
            title="Random Forest Confusion Matrix",
        )
        fig_rf.update_xaxes(tickvals=[0, 1], ticktext=["Benign", "Malignant"])
        fig_rf.update_yaxes(tickvals=[0, 1], ticktext=["Benign", "Malignant"])
        st.plotly_chart(fig_rf, use_container_width=True)

    # Performance bar plot
    st.subheader("Comparison: Quantum SVM vs Random Forest Accuracy")
    acc_fig = go.Figure()
    acc_fig.add_trace(
        go.Bar(
            x=["Quantum SVM", "Random Forest"],
            y=[quantum_acc, rf_acc],
            text=[f"{quantum_acc:.4f}", f"{rf_acc:.4f}"] if quantum_acc is not None and rf_acc is not None else None,
            textposition="auto",
        )
    )
    acc_fig.update_layout(
        title="Model Accuracy Comparison",
        yaxis_title="Accuracy",
        xaxis_title="Model",
        height=400,
    )
    st.plotly_chart(acc_fig, use_container_width=True)

    # Key insights
    st.subheader("🔍 Key Insights")
    insights = []
    if quantum_enabled:
        insights.append("🌀 Quantum computing is active in this model.")
    if quantum_acc is not None and rf_acc is not None:
        adv = quantum_acc - rf_acc
        if adv > 0:
            insights.append(f"⚡ Quantum model improved accuracy by {adv:.3f} compared to Random Forest.")
        else:
            insights.append(f"ℹ️ Random Forest outperformed the quantum model by {-adv:.3f}.")
    if meta_acc is not None and meta_acc > 0.95:
        insights.append("🎯 Exceptional validation performance with accuracy > 95%.")
    if not insights:
        insights.append("ℹ️ Run analysis to populate insights.")
    for insight in insights:
        st.markdown(f"- {insight}")


if __name__ == "__main__":
    main()
