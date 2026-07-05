import json
import os
from PIL import Image


def convert_kitti_to_coco(kitti_path, output_path):
    coco_data = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 1, "name": "Car"},
            {"id": 2, "name": "Pedestrian"},
            {"id": 3, "name": "Cyclist"},
            {"id": 4, "name": "Van"},
            {"id": 5, "name": "Truck"},
            {"id": 6, "name": "Tram"},
            {"id": 7, "name": "Misc"}
        ]
    }

    image_dir = f"{kitti_path}/training/image_2"
    label_dir = f"{kitti_path}/training/label_2"

    class_to_id = {
        "Car": 1, "Pedestrian": 2, "Cyclist": 3,
        "Van": 4, "Truck": 5, "Tram": 6, "Misc": 7
    }

    ann_id = 1

    for img_id, img_file in enumerate(os.listdir(image_dir)):
        img_path = os.path.join(image_dir, img_file)
        img = Image.open(img_path)
        width, height = img.size

        coco_data["images"].append({
            "id": img_id,
            "file_name": img_file,
            "width": width,
            "height": height
        })

        label_file = img_file.replace(".png", ".txt").replace(".jpg", ".txt")
        label_path = os.path.join(label_dir, label_file)

        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 15:
                        continue

                    cls = parts[0]
                    if cls not in class_to_id:
                        continue

                    x1 = float(parts[4])
                    y1 = float(parts[5])
                    x2 = float(parts[6])
                    y2 = float(parts[7])

                    if x2 <= x1 or y2 <= y1:
                        continue

                    width_bbox = x2 - x1
                    height_bbox = y2 - y1

                    coco_data["annotations"].append({
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": class_to_id[cls],
                        "bbox": [x1, y1, width_bbox, height_bbox],
                        "area": width_bbox * height_bbox,
                        "iscrowd": 0
                    })
                    ann_id += 1

    with open(output_path, 'w') as f:
        json.dump(coco_data, f)

    return coco_data


if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    convert_kitti_to_coco(os.path.join(project_root, "data", "raw", "kitti"), os.path.join(project_root, "data", "processed", "kitti_coco.json"))