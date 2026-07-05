import torch
import json
from src.models.faster_rcnn import FasterRCNNModel, train_faster_rcnn_with_params


def tune_faster_rcnn_hyperparams():
    params_grid = {
        'lr': [0.01, 0.005, 0.001],
        'momentum': [0.9, 0.95],
        'weight_decay': [0.0005, 0.0001],
        'batch_size': [4, 8]
    }

    results = []

    for lr in [0.01, 0.005]:
        for momentum in [0.9]:
            for wd in [0.0005]:
                print(f"\nTraining Faster R-CNN with lr={lr}, momentum={momentum}, wd={wd}")

                params = {
                    'lr': lr,
                    'momentum': momentum,
                    'weight_decay': wd,
                    'epochs': 30,
                    'batch_size': 8
                }

                model = train_faster_rcnn_with_params(params)

                results.append({
                    'params': params,
                    'metrics': evaluate_model(model)  # Функция оценки
                })

    with open('results/frcnn_tuning_results.json', 'w') as f:
        json.dump(results, f)

    best_result = max(results, key=lambda x: x['metrics']['mAP'])
    print(f"\nBest Faster R-CNN parameters: {best_result['params']}")

    return best_result