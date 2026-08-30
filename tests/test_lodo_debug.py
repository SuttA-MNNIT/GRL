import sys, os, traceback
sys.path.insert(0, os.path.abspath("."))
import torch
if hasattr(torch.backends, "mkldnn"):
    torch.backends.mkldnn.enabled = False

from src.data.csi_simulator import CSISimulator, DomainSpec
from src.data.preprocessor import CSIPreprocessor
from src.data.dataset import create_lodo_dataloaders
from src.models import SpatialOnlyCNN, StandardCNNLSTM, DG_CNNLSTM_DANN, RFTransformer
from src.training import (
    train_standard_model,
    train_proposed_dann,
    train_coral_model,
    train_mmd_model,
    evaluate_model,
)

try:
    domains = [
        DomainSpec("Domain_A", "Cluttered Lab", 18, 25.0, 8.0, -10.0),
        DomainSpec("Domain_B", "Narrow Hallway", 8, 12.0, 4.0, -8.0),
        DomainSpec("Domain_C", "Open-Plan Office", 28, 35.0, 15.0, -12.0),
        DomainSpec("Domain_D", "Industrial Workshop", 35, 50.0, 25.0, -15.0),
    ]
    sim = CSISimulator(1, 3, 256)
    prep = CSIPreprocessor()
    proc_domain_data = {}
    for d in domains:
        xr, yr = sim.generate_domain_dataset(d, 30, 30, window_size=100)
        proc_domain_data[d.name] = (prep.preprocess_dataset(xr), yr)
        print(f"Preprocessed {d.name}", flush=True)

    tr_loader, te_loader, dom_map = create_lodo_dataloaders(proc_domain_data, "Domain_A", batch_size=16)
    print("Created LODO dataloaders for Domain A, dom_map:", dom_map, flush=True)

    print("1. Training 1D-CNN...", flush=True)
    m1 = SpatialOnlyCNN(6, 256)
    train_standard_model(m1, tr_loader, num_epochs=2, verbose=True)
    y_t, y_p, _, _ = evaluate_model(m1, te_loader)
    print("1D-CNN Acc:", (y_t == y_p).mean(), flush=True)

    print("2. Training CNN-LSTM...", flush=True)
    m2 = StandardCNNLSTM(6, 256)
    train_standard_model(m2, tr_loader, num_epochs=2, verbose=True)
    y_t, y_p, _, _ = evaluate_model(m2, te_loader)
    print("CNN-LSTM Acc:", (y_t == y_p).mean(), flush=True)

    print("3. Training CORAL...", flush=True)
    m3 = StandardCNNLSTM(6, 256)
    train_coral_model(m3, tr_loader, num_epochs=2, verbose=True)
    y_t, y_p, _, _ = evaluate_model(m3, te_loader)
    print("CORAL Acc:", (y_t == y_p).mean(), flush=True)

    print("4. Training MMD...", flush=True)
    m4 = StandardCNNLSTM(6, 256)
    train_mmd_model(m4, tr_loader, num_epochs=2, verbose=True)
    y_t, y_p, _, _ = evaluate_model(m4, te_loader)
    print("MMD Acc:", (y_t == y_p).mean(), flush=True)

    print("5. Training Proposed DANN...", flush=True)
    m5 = DG_CNNLSTM_DANN(6, 256, num_domains=len(dom_map))
    train_proposed_dann(m5, tr_loader, num_epochs=2, verbose=True)
    y_t, y_p, _, _ = evaluate_model(m5, te_loader)
    print("Proposed DANN Acc:", (y_t == y_p).mean(), flush=True)

    print("ALL LODO MODELS WORKED PERFECTLY!", flush=True)
except Exception as e:
    traceback.print_exc()
