import sys, os
sys.path.insert(0, os.path.abspath("."))
import torch
import torch.nn as nn
if hasattr(torch.backends, "mkldnn"):
    torch.backends.mkldnn.enabled = False

from src.models import SpatialOnlyCNN

m = SpatialOnlyCNN(6, 256)
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
crit = nn.CrossEntropyLoss()

x = torch.randn(16, 100, 1536)
y = torch.randint(0, 2, (16,))

print("Step 1: zero_grad", flush=True)
opt.zero_grad()

print("Step 2: forward", flush=True)
logits, _ = m(x)
print("Forward output shape:", logits.shape, flush=True)

print("Step 3: criterion", flush=True)
loss = crit(logits, y)
print("Loss value:", loss.item(), flush=True)

print("Step 4: backward", flush=True)
loss.backward()
print("Backward done!", flush=True)

print("Step 5: clip_grad_norm", flush=True)
torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=5.0)
print("Clip done!", flush=True)

print("Step 6: optimizer.step", flush=True)
opt.step()
print("Opt step done!", flush=True)

print("Step 7: repeated 10 times in loop", flush=True)
for i in range(10):
    opt.zero_grad()
    logits, _ = m(x)
    loss = crit(logits, y)
    loss.backward()
    opt.step()
    print(f"Iter {i} done!", flush=True)

print("ALL SINGLE BATCH TESTS PASSED!", flush=True)
