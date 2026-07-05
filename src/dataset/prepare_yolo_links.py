import os
import sys
from pathlib import Path


def create_yolo_links(kitti_path, yolo_links_path):
    images_train = os.path.join(yolo_links_path, 'images', 'train')
    images_val = os.path.join(yolo_links_path, 'images', 'val')
    labels_train = os.path.join(yolo_links_path, 'labels', 'train')
    labels_val = os.path.join(yolo_links_path, 'labels', 'val')

    for path in [images_train, images_val, labels_train, labels_val]:
        os.makedirs(path, exist_ok=True)

    src_images = os.path.join(kitti_path, 'training', 'image_2')
    src_labels = os.path.join(kitti_path, 'training', 'label_2')

    if not os.path.exists(src_images):
        raise FileNotFoundError(f"Images not found: {src_images}")

    image_files = [f for f in os.listdir(src_images) if f.endswith(('.png', '.jpg', '.jpeg'))]

    split_idx = int(0.8 * len(image_files))
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]

    class_map = {
        'Car': 0,
        'Pedestrian': 1,
        'Cyclist': 2,
        'Van': 3,
        'Truck': 4,
        'Tram': 5
    }

    def create_links(file_list, img_dest, label_dest, is_train=True):
        for img_file in file_list:

            src_img = os.path.join(src_images, img_file)
            dst_img = os.path.join(img_dest, img_file)

            if os.name == 'nt':
                import shutil
                if not os.path.exists(dst_img):
                    shutil.copy2(src_img, dst_img)
            else:
                if not os.path.exists(dst_img):
                    os.symlink(src_img, dst_img)

            label_file = os.path.join(src_labels,
                                      img_file.replace('.png', '.txt').replace('.jpg', '.txt'))
            dst_label = os.path.join(label_dest,
                                     img_file.replace('.png', '.txt').replace('.jpg', '.txt'))

            if os.path.exists(label_file):
                from PIL import Image
                img = Image.open(src_img)
                width, height = img.size

                with open(label_file, 'r') as f_in, open(dst_label, 'w') as f_out:
                    for line in f_in:
                        parts = line.strip().split()
                        if len(parts) < 15:
                            continue

                        cls = parts[0]
                        if cls not in class_map:
                            continue

                        x1 = float(parts[4])
                        y1 = float(parts[5])
                        x2 = float(parts[6])
                        y2 = float(parts[7])

                        if x2 <= x1 or y2 <= y1:
                            continue

                        center_x = (x1 + x2) / 2 / width
                        center_y = (y1 + y2) / 2 / height
                        box_w = (x2 - x1) / width
                        box_h = (y2 - y1) / height

                        f_out.write(f"{class_map[cls]} {center_x:.6f} {center_y:.6f} {box_w:.6f} {box_h:.6f}\n")

    print("Creating training data...")
    create_links(train_files, images_train, labels_train, True)

    print("Creating validation data...")
    create_links(val_files, images_val, labels_val, False)

    print(f"YOLO dataset structure created at: {yolo_links_path}")
    return yolo_links_path


if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    kitti_path = os.path.join(project_root, "data", "raw", "kitti")
    yolo_path = os.path.join(project_root, "data", "yolo_dataset")

    create_yolo_links(kitti_path, yolo_path)