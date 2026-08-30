import sys
import os
sys.path.insert(0, os.path.abspath("."))
import torch
print("1. Imported torch", flush=True)

if hasattr(torch.backends, "mkldnn"):
    torch.backends.mkldnn.enabled = False
print("2. Set mkldnn", flush=True)

from src.data.csi_simulator import CSISimulator, DomainSpec
from src.data.preprocessor import CSIPreprocessor
from src.data.dataset import CSIDataset
from src.models import (
    DG_CNNLSTM_DANN,
    SpatialOnlyCNN,
    StandardCNNLSTM,
    extract_handcrafted_features,
)
print("3. Imported models", flush=True)

from src.training import (
    train_proposed_dann,
    train_standard_model,
    evaluate_model,
)
print("4. Imported training", flush=True)

dom = DomainSpec("Domain_A", "Cluttered Lab", 18, 25.0, 8.0, -10.0)
sim = CSISimulator(1, 3, 256)
prep = CSIPreprocessor()

X_raw, y_raw = sim.generate_domain_dataset(dom, 100, 100, window_size=100)
print("5. Generated domain dataset", flush=True)

X_proc = prep.preprocess_dataset(X_raw)
print("6. Preprocessed dataset", flush=True)

train_loader_in = torch.utils.data.DataLoader(CSIDataset(X_proc[:160], y_raw[:160]), batch_size=64, shuffle=True)
test_loader_in = torch.utils.data.DataLoader(CSIDataset(X_proc[160:], y_raw[160:]), batch_size=64, shuffle=False)
print("7. Created DataLoaders", flush=True)

m_1dcnn = SpatialOnlyCNN(6, 256)
print("8. Created SpatialOnlyCNN", flush=True)
train_standard_model(m_1dcnn, train_loader_in, num_epochs=1, verbose=True)
print("9. Trained SpatialOnlyCNN", flush=True)

m_lstm = StandardCNNLSTM(6, 256)
print("10. Created StandardCNNLSTM", flush=True)
train_standard_model(m_lstm, train_loader_in, num_epochs=1, verbose=True)
print("11. Trained StandardCNNLSTM", flush=True)
