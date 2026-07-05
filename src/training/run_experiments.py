import torch
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.yolo import YOLOv8Model
from src.models.faster_rcnn import FasterRCNNModel, tune_faster_rcnn
from src.models.ssd import train_ssd
from src.models.efficientdet import train_efficientdet
from src.models.detr import DETRModel
from src.dataset.dataset import create_dataloaders
import json


def train_yolo(epochs=50, batch_size=16, tune=False):
    print("TRAINING YOLOv8")
    print(f"Epochs: {epochs}, Batch size: {batch_size}, Tune: {tune}")

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    yolo_data_path = os.path.join(project_root, "data", "yolo_dataset")

    if not os.path.exists(yolo_data_path):
        print("YOLO dataset not found! Creating YOLO structure...")
        from src.dataset.prepare_yolo_links import create_yolo_links
        kitti_path = os.path.join(project_root, "data", "raw", "kitti")
        create_yolo_links(kitti_path, yolo_data_path)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    yaml_path = os.path.join(project_root, "configs", "kitti_yolo_final.yaml")

    if not os.path.exists(yaml_path):
        from src.models.yolo import create_yolo_config
        class_names = ['Car', 'Pedestrian', 'Cyclist', 'Van', 'Truck', 'Tram']
        create_yolo_config(yolo_data_path, class_names, yaml_path, force=True)

    model = YOLOv8Model(model_size='s', num_classes=6)
    model.load_pretrained()

    train_params = {
        'data_yaml': yaml_path,
        'epochs': epochs,
        'batch': batch_size,
        'imgsz': 640,
        'device': device,
        'project': 'runs/detect',
        'name': 'kitti_yolo',
        'exist_ok': True,
        'cache': True,
        'amp': True
    }

    if tune:
        print("\nRunning hyperparameter tuning for YOLOv8...")
        param_grid = [
            {'lr0': 0.01, 'momentum': 0.937, 'weight_decay': 0.0005},
            {'lr0': 0.001, 'momentum': 0.937, 'weight_decay': 0.0005},
            {'lr0': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005},
        ]

        best_params = None
        best_map = 0

        for i, params in enumerate(param_grid):
            print(f"\nConfig {i + 1}/{len(param_grid)}: {params}")
            train_params.update(params)
            train_params['name'] = f'kitti_yolo_tune_{i + 1}'
            results = model.train(**train_params)

            if hasattr(results, 'results_dict'):
                current_map = results.results_dict.get('mAP_0.5', 0)
                if current_map > best_map:
                    best_map = current_map
                    best_params = params

        print(f"\nBest params: {best_params} with mAP@0.5: {best_map:.4f}")
        return best_params
    else:
        results = model.train(**train_params)
        return results


def train_faster_rcnn(epochs=50, batch_size=8, tune=False):
    print("TRAINING FASTER R-CNN")
    print(f"Epochs: {epochs}, Batch size: {batch_size}, Tune: {tune}")

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    annotations_file = os.path.join(project_root, "data", "processed", "kitti_coco.json")
    img_dir = os.path.join(project_root, "data", "raw", "kitti", "training", "image_2")

    if not os.path.exists(annotations_file):
        print(f"Annotations file not found: {annotations_file}")
        return None

    train_loader, val_loader = create_dataloaders(
        annotations_file, img_dir, batch_size=batch_size, num_workers=2
    )

    if tune:
        print("\nRunning hyperparameter tuning for Faster R-CNN...")
        return tune_faster_rcnn(train_loader, val_loader)

    model = FasterRCNNModel(num_classes=8)
    model.build_model()
    model.train(train_loader, val_loader, epochs=epochs)
    return model


def train_ssd_model(epochs=50, batch_size=8):
    print("TRAINING SSD")
    print(f"Epochs: {epochs}, Batch size: {batch_size}")

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    annotations_file = os.path.join(project_root, "data", "processed", "kitti_coco.json")
    img_dir = os.path.join(project_root, "data", "raw", "kitti", "training", "image_2")

    train_loader, val_loader = create_dataloaders(
        annotations_file, img_dir, batch_size=batch_size, num_workers=2
    )

    return train_ssd(train_loader, val_loader, epochs)


def train_efficientdet_model(epochs=50, batch_size=8):
    print("TRAINING EFFICIENTDET")
    print(f"Epochs: {epochs}, Batch size: {batch_size}")

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    annotations_file = os.path.join(project_root, "data", "processed", "kitti_coco.json")
    img_dir = os.path.join(project_root, "data", "raw", "kitti", "training", "image_2")

    train_loader, val_loader = create_dataloaders(
        annotations_file, img_dir, batch_size=batch_size, num_workers=2
    )

    return train_efficientdet(train_loader, val_loader, epochs)


def train_detr_model(epochs=50, batch_size=8):
    print("TRAINING DETR")
    print(f"Epochs: {epochs}, Batch size: {batch_size}")

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    annotations_file = os.path.join(project_root, "data", "processed", "kitti_coco.json")
    img_dir = os.path.join(project_root, "data", "raw", "kitti", "training", "image_2")

    train_loader, val_loader = create_dataloaders(
        annotations_file, img_dir, batch_size=batch_size, num_workers=2
    )

    model = DETRModel(num_classes=8)
    model.load_model()
    model.train(train_loader, val_loader, epochs)
    return model


def run_all_experiments(epochs=50, tune=False):
    print("STARTING ALL EXPERIMENTS")

    if torch.cuda.is_available():
        print(f"GPU available: {torch.cuda.get_device_name(0)}")
    else:
        print("GPU not available, using CPU")

    results = {}

    try:
        print("\nRunning YOLOv8...")
        results['yolo'] = train_yolo(epochs=epochs, tune=tune)
    except Exception as e:
        print(f"YOLOv8 failed: {e}")

    try:
        print("\nRunning Faster R-CNN...")
        results['faster_rcnn'] = train_faster_rcnn(epochs=epochs, tune=tune)
    except Exception as e:
        print(f"Faster R-CNN failed: {e}")

    try:
        print("\nRunning SSD...")
        results['ssd'] = train_ssd_model(epochs=epochs)
    except Exception as e:
        print(f"SSD failed: {e}")

    try:
        print("\nRunning EfficientDet...")
        results['efficientdet'] = train_efficientdet_model(epochs=epochs)
    except Exception as e:
        print(f"EfficientDet failed: {e}")

    try:
        print("\nRunning DETR...")
        results['detr'] = train_detr_model(epochs=epochs)
    except Exception as e:
        print(f"DETR failed: {e}")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_path = f'results/experiments_{timestamp}.json'
    os.makedirs('results', exist_ok=True)

    with open(results_path, 'w') as f:
        json.dump(str(results), f, indent=2)

    print("ALL EXPERIMENTS COMPLETED")
    print(f"Results saved to: {results_path}")

    return results


__all__ = ['train_yolo', 'train_faster_rcnn', 'train_ssd_model',
           'train_efficientdet_model', 'train_detr_model', 'run_all_experiments']