import torch
from ffn import FF_Net
from cnn import Conv_Net

# Fake test image
x = torch.randn(1, 1, 28, 28)

# Test Feedforward Net
ff = FF_Net()
out_ff = ff(x)
print("Feedforward output:", out_ff.shape)

# Test CNN
cnn = Conv_Net()
out_cnn = cnn(x)
print("CNN output:", out_cnn.shape)
