# 🌀 Quantum Breast Cancer Detection  
### Hybrid Quantum–Classical Machine Learning using Qiskit + Streamlit

This repository contains a complete quantum–classical hybrid machine learning system designed to classify breast cancer tumors using the Wisconsin Breast Cancer Dataset. The project includes a fully interactive Streamlit dashboard that visualizes dataset statistics, model performance, confusion matrices, accuracy comparisons, and more. A Quantum Support Vector Machine (QSVM) using Qiskit is combined with classical methods such as Random Forest and Logistic Regression meta-learning to create a powerful hybrid prediction system.

---

## 📂 Project Structure 

   ├── app.py 
   ├── quantum_classifier.py
   └──requirements.txt 


## 🚀 Features

### 🔬 Quantum Components  
- QSVC using **FidelityQuantumKernel**  
- Feature embedding via **ZZFeatureMap**  
- PCA to reduce dataset to qubits  
- End-to-end quantum inference pipeline  

### 🌲 Classical Components  
- Random Forest model  
- Logistic Regression as a meta-learner on QSVM predictions  
- StandardScaler + PCA preprocessing  

### 📊 Interactive Streamlit Dashboard  
- Dataset overview  
- Pie chart for class distribution  
- Quantum vs Random Forest metrics  
- Confusion matrices  
- ROC-AUC scores  
- Model performance summaries  
- Insights and observations  

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/quantum-breast-cancer.git
cd quantum-breast-cancer


Install dependencies:

pip install -r requirements.txt


Run the App

streamlit run app.py


🧠 Model Workflow

Load Breast Cancer dataset

Apply StandardScaler

Apply PCA → reduce to chosen qubits

Train QSVM with quantum kernel

Train Random Forest for comparison

Train Meta-model on quantum predictions

Evaluate on hold-out test set

Display results in Streamlit dashboard
