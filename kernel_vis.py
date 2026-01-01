import cv2
import numpy
import torch
import torchvision
import torchvision.transforms.v2 as transforms
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from cnn import *
import matplotlib.pyplot as plt

conv_net = Conv_Net()
conv_net.load_state_dict(torch.load('cnn.pth'))
conv_net.eval()

# Get the weights of the first convolutional layer of the network

kernels = conv_net.conv.weight.data.clone()   # (8,1,3,3)
kernels_norm = (kernels - kernels.min()) / (kernels.max() - kernels.min())


# Create a plot that is a grid of images, where each image is one kernel from the conv layer.
# Choose dimensions of the grid appropriately. For example, if the first layer has 32 kernels, 
# the grid might have 4 rows and 8 columns. Finally, normalize the values in the grid to be 
# between 0 and 1 before plotting.


fig, axes = plt.subplots(2, 4, figsize=(6,3))
axes = axes.flatten()
for i in range(8):
    axes[i].imshow(kernels_norm[i,0], cmap='gray')
    axes[i].axis('off')



# Save the grid to a file named 'kernel_grid.png'. Add the saved image to the PDF report you submit.

# Save the grid to a file named 'kernel_grid.png'. Add the saved image to the PDF report you submit.

plt.tight_layout()
plt.savefig("kernel_grid.png")
plt.close()

# Apply the kernel to the provided sample image.

img = cv2.imread('sample_image.png', cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (28, 28))
img = img / 255.0					# Normalize the image
img = torch.tensor(img).float()
img = img.unsqueeze(0).unsqueeze(0)

print(img.shape)

# Apply the kernel to the image

output = conv_net.conv(img)   # (1,8,H,W)
output = output.squeeze(0).unsqueeze(1)
output_norm = (output - output.min()) / (output.max() - output.min())


# convert output from shape (1, num_channels, output_dim_0, output_dim_1) to (num_channels, 1, output_dim_0, output_dim_1) for plotting.
# If not needed for your implementation, you can remove these lines.

output = output.squeeze(0)
output = output.unsqueeze(1)


# Create a plot that is a grid of images, where each image is the result of applying one kernel to the sample image.
# Choose dimensions of the grid appropriately. For example, if the first layer has 32 kernels, the grid might have 4 rows and 8 columns.
# Finally, normalize the values in the grid to be between 0 and 1 before plotting.

fig, axes = plt.subplots(2, 4, figsize=(6,3))
axes = axes.flatten()
for i in range(8):
    axes[i].imshow(output_norm[i,0].detach(), cmap='gray')
    axes[i].axis('off')


# Save the grid to a file named 'image_transform_grid.png'. Add the saved image to the PDF report you submit.

plt.tight_layout()
plt.savefig("image_transform_grid.png")
plt.close()


# Create a feature map progression. You can manually specify the forward pass order or programatically track each activation through the forward pass of the CNN.

feat1 = conv_net.conv(img)
feat2 = F.relu(feat1)
feat3 = conv_net.pool(feat2)

def norm(t):
    return (t - t.min()) / (t.max() - t.min())

fig, axes = plt.subplots(3, 8, figsize=(10,4))
for i in range(8):
    axes[0,i].imshow(norm(feat1[0,i]), cmap='gray')
    axes[1,i].imshow(norm(feat2[0,i]), cmap='gray')
    axes[2,i].imshow(norm(feat3[0,i]), cmap='gray')
    axes[0,i].axis('off')
    axes[1,i].axis('off')
    axes[2,i].axis('off')
axes[0,0].set_ylabel("Conv")
axes[1,0].set_ylabel("ReLU")
axes[2,0].set_ylabel("Pool")

# Save the image as a file named 'feature_progression.png'
plt.tight_layout()
plt.savefig("feature_progression.png")
plt.close()








