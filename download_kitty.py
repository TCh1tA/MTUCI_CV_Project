import os
import requests
from tqdm import tqdm
import zipfile
import shutil


def download_kitti():

    urls = {
        'training_images': 'https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip',
        'training_labels': 'https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip',
        'testing_images': 'https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2_test.zip'
    }

    data_dir = 'data/raw/kitti'
    os.makedirs(data_dir, exist_ok=True)

    for name, url in urls.items():
        print(f"Downloading {name}...")
        zip_path = os.path.join(data_dir, f"{name}.zip")

        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))

        with open(zip_path, 'wb') as f, tqdm(
                desc=name,
                total=total_size,
                unit='iB',
                unit_scale=True
        ) as pbar:
            for data in response.iter_content(chunk_size=1024):
                size = f.write(data)
                pbar.update(size)

        print(f"Extracting {name}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)

        os.remove(zip_path)

    print("KITTI dataset downloaded successfully!")


if __name__ == "__main__":
    download_kitti()