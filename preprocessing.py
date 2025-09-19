import random
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

def load_data(data_dir, batch_size=32):
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])

    train_dataset = datasets.ImageFolder(root=f"{data_dir}/train", transform=transform)
    val_dataset = datasets.ImageFolder(root=f"{data_dir}/test", transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, train_dataset.classes


# Function to visualize some images from the dataset
def visualize_data(dataloader, classes, num_samples=5):
    images, labels = next(iter(dataloader))
    images = images.numpy().transpose((0, 2, 3, 1))

    indices = random.sample(range(len(images)), num_samples)

    fig, axes = plt.subplots(1, num_samples, figsize=(10, 5))
    for i, idx in enumerate(indices):
        ax = axes[i]
        ax.imshow(images[idx])
        ax.set_title(classes[labels[idx].item()])
        ax.axis("off")

    plt.show()
