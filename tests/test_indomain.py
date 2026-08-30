import sys
import os
sys.path.insert(0, os.path.abspath("."))
import torch
if hasattr(torch.backends, "mkldnn"):
    torch.backends.mkldnn.enabled = False

from src.data.csi_simulator import CSISimulator, DomainSpec
from src.data.preprocessor import CSIPreprocessor
from src.data.dataset import CSIDataset
from src.models import (
    DG_CNNLSTM_DANN,
    SpatialOnlyCNN,
    StandardCNNLSTM,
    extract_handcrafted_features,
)
from src.training import (
    train_proposed_dann,
    train_standard_model,
    evaluate_model,
)
from src.evaluation import compute_all_metrics
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

dom = DomainSpec("Domain_A", "Cluttered Lab", 18, 25.0, 8.0, -10.0)
sim = CSISimulator(1, 3, 256)
prep = CSIPreprocessor()

X_raw, y_raw = sim.generate_domain_dataset(dom, 100, 100, window_size=100)
X_proc = prep.preprocess_dataset(X_raw)

N_A = len(y_raw)
split_idx = int(0.8 * N_A)
X_train_np, y_train_np = X_proc[:split_idx], y_raw[:split_idx]
X_test_np, y_test_np = X_proc[split_idx:], y_raw[split_idx:]

train_loader_in = torch.utils.data.DataLoader(CSIDataset(X_train_np, y_train_np), batch_size=64, shuffle=True)
test_loader_in = torch.utils.data.DataLoader(CSIDataset(X_test_np, y_test_np), batch_size=64, shuffle=False)

feat_train_stat = extract_handcrafted_features(X_train_np)
feat_test_stat = extract_handcrafted_features(X_test_np)

print("Running SVM...")
svm_model = SVC(kernel="rbf", probability=True, random_state=42)
svm_model.fit(feat_train_stat, y_train_np)
svm_pred = svm_model.predict(feat_test_stat)
svm_prob = svm_model.predict_proba(feat_test_stat)[:, 1]
res_svm = compute_all_metrics(y_test_np, svm_pred, svm_prob)
print("SVM OK:", res_svm["accuracy"])

print("Running RF...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(feat_train_stat, y_train_np)
rf_pred = rf_model.predict(feat_test_stat)
rf_prob = rf_model.predict_proba(feat_test_stat)[:, 1]
res_rf = compute_all_metrics(y_test_np, rf_pred, rf_prob)
print("RF OK:", res_rf["accuracy"])

print("Running 1D-CNN...")
m_1dcnn = SpatialOnlyCNN(6, 256)
train_standard_model(m_1dcnn, train_loader_in, num_epochs=2)
y_t, y_p, y_pr, _ = evaluate_model(m_1dcnn, test_loader_in)
res_1d = compute_all_metrics(y_t, y_p, y_pr)
print("1D-CNN OK:", res_1d["accuracy"])

print("Running CNN-LSTM...")
m_cnnlstm = StandardCNNLSTM(6, 256)
train_standard_model(m_cnnlstm, train_loader_in, num_epochs=2)
y_t, y_p, y_pr, _ = evaluate_model(m_cnnlstm, test_loader_in)
res_lstm = compute_all_metrics(y_t, y_p, y_pr)
print("CNN-LSTM OK:", res_lstm["accuracy"])

print("Running Proposed...")
m_prop = DG_CNNLSTM_DANN(6, 256)
train_proposed_dann(m_prop, train_loader_in, num_epochs=2)
y_t, y_p, y_pr, _ = evaluate_model(m_prop, test_loader_in)
res_prop = compute_all_metrics(y_t, y_p, y_pr)
print("Proposed OK:", res_prop["accuracy"])
