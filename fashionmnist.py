import torch
import torchvision
import torchvision.transforms.v2 as transforms
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from cnn import *
from ffn import *
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

'''

In this file you will write end-to-end code to train two neural networks to categorize fashion-mnist data,
one with a feedforward architecture and the other with a convolutional architecture. You will also write code to
evaluate the models and generate plots.

'''


'''

PART 1:
Preprocess the fashion mnist dataset and determine a good batch size for the dataset.
Anything that works is accepted. Please do not change the transforms given below - the autograder assumes these.

'''

transform = transforms.Compose([                            # Use transforms to convert images to tensors and normalize them
    transforms.ToTensor(),                                  # convert images to tensor
    transforms.Normalize(mean=[0.5], std=[0.5])             # Common method for grayscale images
])

batch_size = 64


'''

PART 2:
Load the dataset. Make sure to utilize the transform and batch_size from the last section.

'''

trainset = torchvision.datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)

testset = torchvision.datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)
testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False)

'''

PART 3:
Complete the model defintion classes in ffn.py and cnn.py. We instantiate the models below.

'''


feedforward_net = FF_Net()
conv_net = Conv_Net()



'''

PART 4:
Choose a good loss function and optimizer - you can use the same loss for both networks.

'''

criterion = nn.CrossEntropyLoss()

optimizer_ffn = optim.Adam(feedforward_net.parameters(), lr=0.001)
optimizer_cnn = optim.Adam(conv_net.parameters(), lr=0.001)


'''

PART 5:
Train both your models, one at a time! (You can train them simultaneously if you have a powerful enough computer,
and are using the same number of epochs, but it is not recommended for this assignment.)

'''

num_epochs_ffn = 15
train_losses_ffn = []

print("\nTraining Feedforward Network...\n")

for epoch in range(num_epochs_ffn):
    running_loss = 0.0

    for inputs, labels in trainloader:
        # Flatten for FFN
        inputs = inputs.view(inputs.size(0), -1)

        optimizer_ffn.zero_grad()
        outputs = feedforward_net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_ffn.step()

        running_loss += loss.item()

    train_losses_ffn.append(running_loss)
    print(f"Epoch {epoch+1} Loss: {running_loss}")

torch.save(feedforward_net.state_dict(), "ffn.pth")
print("\nFinished Training FFN\n")

num_epochs_cnn = 15
train_losses_cnn = []

print("\nTraining CNN...\n")

for epoch in range(num_epochs_cnn):
    running_loss = 0.0

    for inputs, labels in trainloader:

        optimizer_cnn.zero_grad()
        outputs = conv_net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer_cnn.step()

        running_loss += loss.item()

    train_losses_cnn.append(running_loss)
    print(f"Epoch {epoch+1} Loss: {running_loss}")

torch.save(conv_net.state_dict(), "cnn.pth")
print("\nFinished Training CNN\n")

'''

PART 6:
Evalute your models! Accuracy should be greater or equal to 80% for both models.

Code to load saved weights commented out below - may be useful for debugging.

'''

# feedforward_net.load_state_dict(torch.load('ffn.pth'))
# conv_net.load_state_dict(torch.load('cnn.pth'))

# feedforward_net.load_state_dict(torch.load('ffn.pth'))
# conv_net.load_state_dict(torch.load('cnn.pth'))

correct_ffn = 0
total_ffn = 0

correct_cnn = 0
total_cnn = 0

# lists for confusion matrix later
all_preds_ffn = []
all_labels_ffn = []

all_preds_cnn = []
all_labels_cnn = []

# Store example images for visualization
ffn_correct_examples = []
ffn_incorrect_examples = []
cnn_correct_examples = []
cnn_incorrect_examples = []

feedforward_net.eval()
conv_net.eval()

with torch.no_grad():   # we are not training -> no gradients needed
    for inputs, labels in testloader:

        # -------- FFN ----------
        flat = inputs.view(inputs.size(0), -1)      # flatten
        outputs_ffn = feedforward_net(flat)         # forward pass
        _, predicted_ffn = torch.max(outputs_ffn, 1)
        
        total_ffn += labels.size(0)
        correct_ffn += (predicted_ffn == labels).sum().item()

        all_preds_ffn.extend(predicted_ffn.tolist())
        all_labels_ffn.extend(labels.tolist())
        
        # Collect example images for FFN
        for i in range(len(labels)):
            if predicted_ffn[i] == labels[i] and len(ffn_correct_examples) < 6:
                ffn_correct_examples.append((inputs[i], labels[i].item(), predicted_ffn[i].item()))
            elif predicted_ffn[i] != labels[i] and len(ffn_incorrect_examples) < 6:
                ffn_incorrect_examples.append((inputs[i], labels[i].item(), predicted_ffn[i].item()))

        # -------- CNN ----------
        outputs_cnn = conv_net(inputs)              # forward pass
        _, predicted_cnn = torch.max(outputs_cnn, 1)

        total_cnn += labels.size(0)
        correct_cnn += (predicted_cnn == labels).sum().item()

        all_preds_cnn.extend(predicted_cnn.tolist())
        all_labels_cnn.extend(labels.tolist())
        
        # Collect example images for CNN
        for i in range(len(labels)):
            if predicted_cnn[i] == labels[i] and len(cnn_correct_examples) < 6:
                cnn_correct_examples.append((inputs[i], labels[i].item(), predicted_cnn[i].item()))
            elif predicted_cnn[i] != labels[i] and len(cnn_incorrect_examples) < 6:
                cnn_incorrect_examples.append((inputs[i], labels[i].item(), predicted_cnn[i].item()))

ffn_acc = 100 * correct_ffn / total_ffn
cnn_acc = 100 * correct_cnn / total_cnn

print(f'\nFFN Accuracy: {ffn_acc:.2f}%')
print(f'CNN Accuracy: {cnn_acc:.2f}%\n')
'''

'''

'''
PART 7:
Generate required plots: loss curves + confusion matrices
'''

class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# 1. FFN Prediction Examples (6 correct + 6 incorrect)
fig, axes = plt.subplots(2, 6, figsize=(15, 5))

# Plot correct predictions
for i in range(6):
    img, true_label, pred_label = ffn_correct_examples[i]
    axes[0, i].imshow(img.squeeze().cpu(), cmap='gray')
    axes[0, i].set_title(f'True: {class_names[true_label]}\nPred: {class_names[pred_label]}', 
                         fontsize=9, color='green')
    axes[0, i].axis('off')

# Plot incorrect predictions
for i in range(6):
    img, true_label, pred_label = ffn_incorrect_examples[i]
    axes[1, i].imshow(img.squeeze().cpu(), cmap='gray')
    axes[1, i].set_title(f'True: {class_names[true_label]}\nPred: {class_names[pred_label]}', 
                         fontsize=9, color='red')
    axes[1, i].axis('off')

axes[0, 0].set_ylabel('Correct', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('Incorrect', fontsize=12, fontweight='bold')
fig.suptitle('FFN Predictions - 6 Correct + 6 Incorrect', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("ffn_predictions.png", dpi=300, bbox_inches='tight')
plt.close()

# 2. CNN Prediction Examples (6 correct + 6 incorrect)
fig, axes = plt.subplots(2, 6, figsize=(15, 5))

# Plot correct predictions
for i in range(6):
    img, true_label, pred_label = cnn_correct_examples[i]
    axes[0, i].imshow(img.squeeze().cpu(), cmap='gray')
    axes[0, i].set_title(f'True: {class_names[true_label]}\nPred: {class_names[pred_label]}', 
                         fontsize=9, color='green')
    axes[0, i].axis('off')

# Plot incorrect predictions
for i in range(6):
    img, true_label, pred_label = cnn_incorrect_examples[i]
    axes[1, i].imshow(img.squeeze().cpu(), cmap='gray')
    axes[1, i].set_title(f'True: {class_names[true_label]}\nPred: {class_names[pred_label]}', 
                         fontsize=9, color='red')
    axes[1, i].axis('off')

axes[0, 0].set_ylabel('Correct', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('Incorrect', fontsize=12, fontweight='bold')
fig.suptitle('CNN Predictions - 6 Correct + 6 Incorrect', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("cnn_predictions.png", dpi=300, bbox_inches='tight')
plt.close()

# 3. Training loss curves
plt.figure(figsize=(10, 5))
plt.plot(range(1, num_epochs_ffn + 1), train_losses_ffn, 'b-', label='FFN', linewidth=2)
plt.plot(range(1, num_epochs_cnn + 1), train_losses_cnn, 'r-', label='CNN', linewidth=2)
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Training Loss", fontsize=12)
plt.title("Training Loss Curves", fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("loss_curves.png", dpi=300)
plt.close()

# 4. Confusion matrices
cm_ffn = confusion_matrix(all_labels_ffn, all_preds_ffn)
cm_cnn = confusion_matrix(all_labels_cnn, all_preds_cnn)

# FFN Confusion Matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm_ffn, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title("FFN Confusion Matrix", fontsize=14, fontweight='bold')
plt.xlabel("Predicted", fontsize=12)
plt.ylabel("True", fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("ffn_confusion.png", dpi=300)
plt.close()

# CNN Confusion Matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm_cnn, annot=True, fmt='d', cmap='Greens',
            xticklabels=class_names, yticklabels=class_names)
plt.title("CNN Confusion Matrix", fontsize=14, fontweight='bold')
plt.xlabel("Predicted", fontsize=12)
plt.ylabel("True", fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("cnn_confusion.png", dpi=300)
plt.close()

print("\nSaved: ffn_predictions.png, cnn_predictions.png, loss_curves.png,")
print("       ffn_confusion.png, cnn_confusion.png\n")

'''

'''

'''
PART 8:
Compare the performance and characteristics of FFN and CNN models.

'''


print("\nCompare FFN vs CNN:\n")
print("- FFN treats the image as a 784-long vector → loses spatial information.")
print("- CNN uses convolution kernels → learns edges, textures, shapes.")
print("- CNN almost always outperforms FFN on image tasks.")