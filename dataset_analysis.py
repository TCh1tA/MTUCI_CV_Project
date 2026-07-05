import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

KITTI_PATH = "data/raw/kitti"


def analyze_kitti_structure():

    train_images = len(os.listdir(f"{KITTI_PATH}/training/image_2"))
    train_labels = len(os.listdir(f"{KITTI_PATH}/training/label_2"))

    print(f"Training images: {train_images}")
    print(f"Training labels: {train_labels}")

    class_counts = {}
    for label_file in os.listdir(f"{KITTI_PATH}/training/label_2")[:100]:
        with open(f"{KITTI_PATH}/training/label_2/{label_file}", 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 1:
                    cls = parts[0]
                    class_counts[cls] = class_counts.get(cls, 0) + 1

    print("\nClass distribution:")
    for cls, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {cls}: {count}")


def visualize_samples():
    pass


if __name__ == "__main__":
    analyze_kitti_structure()