import torch
import torch.nn as nn
import torch.optim as optim
import preprocessing as pre
from classification_model import DeepANN, CNN, AlexNet, VGGNet, compute_metrics
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix


def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, device):
    """Train the model and evaluate performance."""
    model.to(device)
    model.train()

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)
        outputs = model(inputs)
        loss = criterion(outputs.view(-1), labels.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    precision, recall, f1, accuracy, cm = compute_metrics(model, val_loader, device)

    return accuracy, precision, recall, f1, cm


def plot_metrics_separately(metrics_dict):
    """Plot separate line graphs for accuracy, precision, recall, and F1-score."""
    models = list(metrics_dict.keys())
    accuracies = [metrics_dict[m]['accuracy'] for m in models]
    precisions = [metrics_dict[m]['precision'] for m in models]
    recalls = [metrics_dict[m]['recall'] for m in models]
    f1_scores = [metrics_dict[m]['f1'] for m in models]

    metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
    metric_values = [accuracies, precisions, recalls, f1_scores]
    colors = ['b', 'g', 'r', 'm']

    for i, (metric_name, values, color) in enumerate(zip(metric_names, metric_values, colors)):
        plt.figure(figsize=(8, 5))
        plt.plot(models, values, marker='o', linestyle='-', color=color, label=metric_name)
        plt.xlabel('Models')
        plt.ylabel(metric_name)
        plt.title(f'{metric_name} Comparison')
        plt.show()


def plot_confusion_matrix(cm, model_name):
    """Plot the confusion matrix for a given model."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Healthy', 'Diseased'], yticklabels=['Healthy', 'Diseased'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.show()


def main():
    """Main function to load data, train models, and visualize performance."""
    data_dir = r"C:\Users\91832\Project\data"
    batch_size = 32
    train_loader, val_loader, classes = pre.load_data(data_dir, batch_size=batch_size)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    criterion = nn.BCEWithLogitsLoss()

    models_dict = {
        "ANN": DeepANN(),
        "CNN": CNN(),
        "AlexNet": AlexNet(num_classes=1),
        "VGG": VGGNet(num_classes=1)
    }

    optimizer_choice = optim.Adam  # Using Adam optimizer for all models

    models_metrics = {}
    confusion_matrices = {}

    for model_name, model in models_dict.items():
        print(f"\n🔹 Training {model_name}...")
        optimizer = optimizer_choice(model.parameters(), lr=0.001)

        acc, prec, rec, f1, cm = train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, device)

        models_metrics[model_name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1
        }
        confusion_matrices[model_name] = cm

        print(f"{model_name} - Accuracy: {acc:.2f}, Precision: {prec:.2f}, Recall: {rec:.2f}, F1-score: {f1:.2f}")

    # 🔴 Show metric comparison graphs separately
    plot_metrics_separately(models_metrics)

    # 🔵 Show confusion matrices for all models
    for model_name, cm in confusion_matrices.items():
        plot_confusion_matrix(cm, model_name)

    # 🟢 Print final performance metrics
    print("\n🔹 Final Performance Metrics:")
    for model, metrics in models_metrics.items():
        print(f"\n▶ {model}:")
        print(f"   Accuracy: {metrics['accuracy']:.2f}")
        print(f"   Precision: {metrics['precision']:.2f}")
        print(f"   Recall: {metrics['recall']:.2f}")
        print(f"   F1-score: {metrics['f1']:.2f}")


if __name__ == '__main__':
    main()
