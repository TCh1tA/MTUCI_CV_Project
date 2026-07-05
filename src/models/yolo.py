from ultralytics import YOLO
import os


class YOLOv8Model:
    def __init__(self, model_size='n', num_classes=7):
        self.model_size = model_size
        self.num_classes = num_classes
        self.model = None

    def load_pretrained(self):
        model_name = f'yolov8{self.model_size}.pt'
        self.model = YOLO(model_name)
        print(f"Loaded {model_name} pretrained model")
        return self.model

    def train(self, data_yaml, epochs=50, batch=16, imgsz=640,
              device='cuda', lr0=0.01, momentum=0.937, weight_decay=0.0005,
              **kwargs):
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=device,
            lr0=lr0,
            momentum=momentum,
            weight_decay=weight_decay,
            **kwargs
        )
        return results

    def evaluate(self, data_yaml, split='val'):
        metrics = self.model.val(data=data_yaml, split=split)
        return metrics

    def predict(self, image, conf=0.25, iou=0.45):
        results = self.model.predict(image, conf=conf, iou=iou)
        return results


def create_yolo_config(data_path, class_names, output_path, force=False):
    if os.path.exists(output_path) and not force:
        print(f"Config already exists: {output_path}")
        print("Use force=True to overwrite")
        return output_path

    yaml_content = f"""
# KITTI Dataset Configuration
path: {data_path}
train: images/train
val: images/val
test: images/val

nc: {len(class_names)}
names: {class_names}
"""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)

    print(f"YOLO config created: {output_path}")
    return output_path