import sys, os, traceback
sys.path.insert(0, os.path.abspath("."))
import torch
if hasattr(torch.backends, "mkldnn"):
    torch.backends.mkldnn.enabled = False

from src.models import SpatialOnlyCNN
from src.data.dataset import CSIDataset
from src.training import train_standard_model

try:
    x = torch.randn(192, 100, 1536)
    y = torch.randint(0, 2, (192,))
    ds = CSIDataset(x.numpy(), y.numpy())
    dl = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True)
    m = SpatialOnlyCNN(6, 256)
    print("Starting train_standard_model for 3 epochs...", flush=True)
    train_standard_model(m, dl, num_epochs=3, verbose=True)
    print("train_standard_model finished successfully!", flush=True)
except Exception as e:
    traceback.print_exc()
