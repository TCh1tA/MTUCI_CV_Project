from src.models.yolo import YOLOv8Model, create_yolo_config
import os


def train_yolo_baseline():

    class_names = ['Car', 'Pedestrian', 'Cyclist', 'Van', 'Truck', 'Tram', 'Misc']
    yaml_path = create_yolo_config(
        data_path='data/yolo_dataset',
        class_names=class_names,
        output_path='configs/kitti_yolo.yaml'
    )

    model = YOLOv8Model(model_size='s', num_classes=7)
    model.load_pretrained()

    results = model.train(
        data_yaml=yaml_path,
        epochs=50,
        batch=16,
        imgsz=640,
        device='cuda',
        lr0=0.01,
        momentum=0.937,
        weight_decay=0.0005
    )

    print("Training completed!")
    print(f"Results saved to: runs/detect/train")

    return results


if __name__ == "__main__":
    train_yolo_baseline()