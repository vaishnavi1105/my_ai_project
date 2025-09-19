import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import AlexNet_Weights, VGG16_Weights
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score


# Fully Connected Neural Network
class DeepANN(nn.Module):
    def __init__(self, input_size=128 * 128 * 3):
        super(DeepANN, self).__init__()
        self.fc1 = nn.Linear(input_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 1)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# Convolutional Neural Network
class CNN(nn.Module):
    def __init__(self, num_classes=1):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(0.5)

        self.flattened_size = 64 * 32 * 32
        self.fc1 = nn.Linear(self.flattened_size, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))

        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


# Pretrained AlexNet Model
class AlexNet(nn.Module):
    def __init__(self, num_classes=1, pretrained=True):
        super(AlexNet, self).__init__()
        weights = AlexNet_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = models.alexnet(weights=weights)
        self.model.classifier[6] = nn.Linear(4096, num_classes)

    def forward(self, x):
        return self.model(x)


# Pretrained VGG16 Model
class VGGNet(nn.Module):
    def __init__(self, num_classes=1, pretrained=True):
        super(VGGNet, self).__init__()
        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = models.vgg16(weights=weights)
        self.model.classifier[6] = nn.Linear(4096, num_classes)

    def forward(self, x):
        return self.model(x)


# Function to compute precision, recall, f1-score, and accuracy
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import torch

from sklearn.metrics import confusion_matrix


def compute_metrics(model, data_loader, device):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            predicted = torch.round(torch.sigmoid(outputs)).cpu().numpy()
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted)

    precision = precision_score(y_true, y_pred, average='binary')
    recall = recall_score(y_true, y_pred, average='binary')
    f1 = f1_score(y_true, y_pred, average='binary')
    accuracy = accuracy_score(y_true, y_pred)

    cm = confusion_matrix(y_true, y_pred)

    return precision, recall, f1, accuracy, cm
