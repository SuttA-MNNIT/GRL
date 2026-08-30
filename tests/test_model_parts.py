import os
import sys
sys.path.insert(0, os.path.abspath("."))
import torch
import torch.nn as nn
if hasattr(torch.backends, "mkldnn"):
    torch.backends.mkldnn.enabled = False

from src.models.proposed_model import SpatialCNN, TemporalLSTM, DG_CNNLSTM_DANN

print("Testing SpatialCNN...", flush=True)
scnn = SpatialCNN(6, 256, 64)
x = torch.randn(10, 6, 256, requires_grad=True)
z = scnn(x)
z.sum().backward()
print("SpatialCNN OK, z shape:", z.shape, flush=True)

print("Testing TemporalLSTM...", flush=True)
lstm = TemporalLSTM(64, 128, 2, dropout=0.3)
z_seq = torch.randn(8, 100, 64, requires_grad=True)
h = lstm(z_seq)
h.sum().backward()
print("TemporalLSTM OK, h shape:", h.shape, flush=True)

print("Testing Full DG_CNNLSTM_DANN...", flush=True)
model = DG_CNNLSTM_DANN(6, 256, num_domains=2)
x_full = torch.randn(8, 100, 1536, requires_grad=True)
task_logits, dom_logits, features = model(x_full, grl_alpha=0.5)
loss = task_logits.sum() + dom_logits.sum()
loss.backward()
print("DG_CNNLSTM_DANN backward OK!", flush=True)
