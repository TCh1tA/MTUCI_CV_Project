import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import cv2
import torch


def plot_training_curves(history, save_path='results/plots/training_curves.png'):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history['val_mAP'], label='mAP@0.5')
    axes[1].plot(history['val_mAP_0.5:0.95'], label='mAP@0.5:0.95')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('mAP')
    axes[1].set_title('Validation Metrics')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_comparison_table(results, save_path='results/plots/comparison.png'):
    df = pd.DataFrame(results).T
    df = df.round(4)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('tight')
    ax.axis('off')

    table = ax.table(cellText=df.values,
                     colLabels=df.columns,
                     rowLabels=df.index,
                     cellLoc='center',
                     loc='center')

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    for i, col in enumerate(df.columns):
        max_val = df[col].max()
        for j, val in enumerate(df[col]):
            if val == max_val:
                table[(j + 1, i)].set_facecolor('lightgreen')

    plt.title('Model Comparison Results', fontsize=14, pad=20)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def visualize_predictions(model, image, save_path='results/plots/prediction.png'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()

    with torch.no_grad():
        image_tensor = torch.tensor(image).unsqueeze(0).to(device)
        outputs = model(image_tensor)


    plt.figure(figsize=(12, 8))
    plt.imshow(image)
    plt.title('Model Predictions')
    plt.axis('off')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_confusion_matrix(cm, class_names, save_path='results/plots/confusion_matrix.png'):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()