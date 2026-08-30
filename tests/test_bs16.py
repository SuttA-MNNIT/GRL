import os
import sys
sys.path.insert(0, os.path.abspath("."))
import torch
if hasattr(torch.backends, "mkldnn"):
    torch.backends.mkldnn.enabled = False

from src.data.csi_simulator import CSISimulator, DomainSpec
from src.data.preprocessor import CSIPreprocessor
from src.data.dataset import CSIDataset
from src.models import SpatialOnlyCNN, StandardCNNLSTM, DG_CNNLSTM_DANN
from src.training import train_standard_model, train_proposed_dann

dom = DomainSpec("Domain_A", "Cluttered Lab", 18, 25.0, 8.0, -10.0)
sim = CSISimulator(1, 3, 256)
prep = CSIPreprocessor()

X_raw, y_raw = sim.generate_domain_dataset(dom, 60, 60, window_size=100)
X_proc = prep.preprocess_dataset(X_raw)

# Batch size 16
train_loader = torch.utils.data.DataLoader(CSIDataset(X_proc, y_raw), batch_size=16, shuffle=True)

print("Training SpatialOnlyCNN with batch_size=16...", flush=True)
m1 = SpatialOnlyCNN(6, 256)
train_standard_model(m1, train_loader, num_epochs=3, verbose=True)

print("Training StandardCNNLSTM with batch_size=16...", flush=True)
m2 = StandardCNNLSTM(6, 256)
train_standard_model(m2, train_loader, num_epochs=3, verbose=True)

print("Training DG_CNNLSTM_DANN with batch_size=16...", flush=True)
m3 = DG_CNNLSTM_DANN(6, 256, num_domains=2)
train_proposed_dann(m3, train_loader, num_epochs=3, verbose=True)

print("SUCCESS with batch_size=16!", flush=True)
