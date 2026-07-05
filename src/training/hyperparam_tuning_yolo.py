import itertools
import json
from src.models.yolo import YOLOv8Model


def tune_yolo_hyperparams():
    params_grid = {
        'lr0': [0.01, 0.001, 0.0001],
        'momentum': [0.937, 0.9, 0.95],
        'weight_decay': [0.0005, 0.0001],
        'batch_size': [8, 16],
        'image_size': [640, 416]
    }

    results = []

    for lr, momentum, wd in itertools.product(
            params_grid['lr0'][:2],
            params_grid['momentum'][:2],
            params_grid['weight_decay']
    ):
        print(f"\nTraining with lr={lr}, momentum={momentum}, wd={wd}")

        model = YOLOv8Model(model_size='n', num_classes=7)
        model.load_pretrained()

        result = model.train(
            data_yaml='configs/kitti_yolo.yaml',
            epochs=30,
            batch=16,
            imgsz=640,
            device='cuda',
            lr0=lr,
            momentum=momentum,
            weight_decay=wd
        )

        results.append({
            'params': {'lr': lr, 'momentum': momentum, 'weight_decay': wd},
            'metrics': result.results_dict
        })

    with open('results/yolo_tuning_results.json', 'w') as f:
        json.dump(results, f)

    best_result = max(results, key=lambda x: x['metrics']['mAP_0.5'])
    print(f"\nBest parameters: {best_result['params']}")
    print(f"Best mAP@0.5: {best_result['metrics']['mAP_0.5']}")

    return best_result