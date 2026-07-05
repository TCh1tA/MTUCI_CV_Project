import argparse
import torch
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description='KITTI Object Detection Project')
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'evaluate', 'visualize'],
                        help='Mode to run')
    parser.add_argument('--model', type=str, default='yolo',
                        choices=['yolo', 'frcnn', 'ssd', 'effdet', 'detr', 'all'],
                        help='Model to train')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--tune', action='store_true',
                        help='Run hyperparameter tuning (only for YOLO and Faster R-CNN)')

    args = parser.parse_args()

    if args.mode == 'train':
        if args.model == 'all':
            from src.training import run_all_experiments
            run_all_experiments(epochs=args.epochs, tune=args.tune)
        elif args.model == 'yolo':
            from src.training import train_yolo
            train_yolo(epochs=args.epochs, batch_size=args.batch_size, tune=args.tune)
        elif args.model == 'frcnn':
            from src.training import train_faster_rcnn
            train_faster_rcnn(epochs=args.epochs, batch_size=args.batch_size, tune=args.tune)
        elif args.model == 'ssd':
            from src.training import train_ssd_model
            train_ssd_model(epochs=args.epochs, batch_size=args.batch_size)
        elif args.model == 'effdet':
            from src.training import train_efficientdet_model
            train_efficientdet_model(epochs=args.epochs, batch_size=args.batch_size)
        elif args.model == 'detr':
            from src.training import train_detr_model
            train_detr_model(epochs=args.epochs, batch_size=args.batch_size)
        else:
            print(f"Model {args.model} not implemented yet")

    elif args.mode == 'evaluate':
        print("Evaluation mode - to be implemented")

    elif args.mode == 'visualize':
        print("Visualization mode - to be implemented")


if __name__ == "__main__":
    main()