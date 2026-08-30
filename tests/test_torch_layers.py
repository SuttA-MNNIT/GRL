import torch
import torch.nn as nn

print("Testing Conv1d...", flush=True)
c = nn.Conv1d(6, 32, 3, padding=1)
x = torch.randn(10, 6, 256, requires_grad=True)
y = c(x)
y.sum().backward()
print("Conv1d OK", flush=True)

print("Testing BatchNorm1d...", flush=True)
bn = nn.BatchNorm1d(32)
y_bn = bn(y.detach().requires_grad_())
y_bn.sum().backward()
print("BatchNorm1d OK", flush=True)

print("Testing AdaptiveAvgPool1d...", flush=True)
pool = nn.AdaptiveAvgPool1d(1)
y_pool = pool(y_bn.detach().requires_grad_())
y_pool.sum().backward()
print("AdaptiveAvgPool1d OK", flush=True)

print("Testing Linear...", flush=True)
fc = nn.Linear(32, 64)
y_fc = fc(y_pool.squeeze(-1).detach().requires_grad_())
y_fc.sum().backward()
print("Linear OK", flush=True)

print("ALL LAYERS OK!", flush=True)
