import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
import json
from datetime import datetime


class FasterRCNNModel:
    def __init__(self, num_classes=8, pretrained=True):
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.writer = None
        self.results = {'train_loss': [], 'val_loss': [], 'epochs': []}

    def build_model(self):
        backbone = torchvision.models.mobilenet_v2(pretrained=self.pretrained).features
        backbone.out_channels = 1280

        anchor_generator = AnchorGenerator(
            sizes=((32, 64, 128, 256, 512),),
            aspect_ratios=((0.5, 1.0, 2.0),)
        )

        roi_pooler = torchvision.ops.MultiScaleRoIAlign(
            featmap_names=['0'],
            output_size=7,
            sampling_ratio=2
        )

        self.model = FasterRCNN(
            backbone,
            num_classes=self.num_classes,
            rpn_anchor_generator=anchor_generator,
            box_roi_pool=roi_pooler
        )

        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, self.num_classes)

        self.model.to(self.device)
        print(f"Faster R-CNN built on {self.device}")
        return self.model

    def train(self, train_loader, val_loader, epochs=50, lr=0.005,
              momentum=0.9, weight_decay=0.0005, save_dir='runs/faster_rcnn'):

        os.makedirs(save_dir, exist_ok=True)

        self.writer = SummaryWriter(os.path.join(save_dir, 'logs'))

        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = optim.SGD(params, lr=lr, momentum=momentum,
                              weight_decay=weight_decay)
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

        print(f"\nStarting Faster R-CNN training for {epochs} epochs...")

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0

            for batch_idx, batch in enumerate(train_loader):
                images = [img.to(self.device) for img in batch['images']]
                targets = []
                for i in range(len(images)):
                    targets.append({
                        'boxes': batch['boxes'][i].to(self.device),
                        'labels': batch['labels'][i].to(self.device)
                    })

                loss_dict = self.model(images, targets)
                losses = sum(loss for loss in loss_dict.values())

                optimizer.zero_grad()
                losses.backward()
                optimizer.step()

                epoch_loss += losses.item()

                if batch_idx % 50 == 0:
                    print(f"Epoch {epoch + 1}/{epochs}, Batch {batch_idx}, Loss: {losses.item():.4f}")

            avg_loss = epoch_loss / len(train_loader)
            self.results['train_loss'].append(avg_loss)
            self.results['epochs'].append(epoch)

            self.writer.add_scalar('Loss/Train', avg_loss, epoch)

            lr_scheduler.step()

            if (epoch + 1) % 5 == 0:
                val_loss = self._validate(val_loader)
                self.results['val_loss'].append(val_loss)
                self.writer.add_scalar('Loss/Validation', val_loss, epoch)
                print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}")

            if (epoch + 1) % 10 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': avg_loss,
                }, os.path.join(save_dir, f'checkpoint_epoch_{epoch + 1}.pth'))

        torch.save(self.model.state_dict(), os.path.join(save_dir, 'final_model.pth'))

        with open(os.path.join(save_dir, 'training_results.json'), 'w') as f:
            json.dump(self.results, f, indent=2)

        self.writer.close()
        print(f"Faster R-CNN training completed! Results saved to {save_dir}")
        return self.model

    def _validate(self, val_loader):
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for batch in val_loader:
                images = [img.to(self.device) for img in batch['images']]
                targets = []
                for i in range(len(images)):
                    targets.append({
                        'boxes': batch['boxes'][i].to(self.device),
                        'labels': batch['labels'][i].to(self.device)
                    })

                loss_dict = self.model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                total_loss += losses.item()

        return total_loss / len(val_loader)

    def predict(self, image):
        self.model.eval()
        with torch.no_grad():
            prediction = self.model([image.to(self.device)])
        return prediction


def tune_faster_rcnn(train_loader, val_loader, save_dir='runs/faster_rcnn_tuning'):
    param_grid = [
        {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005},
        {'lr': 0.005, 'momentum': 0.9, 'weight_decay': 0.0005},
        {'lr': 0.001, 'momentum': 0.9, 'weight_decay': 0.0005},
        {'lr': 0.005, 'momentum': 0.95, 'weight_decay': 0.0001},
    ]

    best_model = None
    best_loss = float('inf')
    results = []

    for i, params in enumerate(param_grid):
        print(f"\n{'=' * 50}")
        print(f"Tuning configuration {i + 1}/{len(param_grid)}: {params}")
        print('=' * 50)

        model = FasterRCNNModel(num_classes=8)
        model.build_model()

        model.train(
            train_loader,
            val_loader,
            epochs=10,
            lr=params['lr'],
            momentum=params['momentum'],
            weight_decay=params['weight_decay'],
            save_dir=os.path.join(save_dir, f'config_{i + 1}')
        )

        final_loss = model.results['train_loss'][-1] if model.results['train_loss'] else float('inf')
        results.append({
            'params': params,
            'final_loss': final_loss
        })

        if final_loss < best_loss:
            best_loss = final_loss
            best_model = model

    with open(os.path.join(save_dir, 'tuning_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nBest configuration: {results[0]['params']} with loss {results[0]['final_loss']:.4f}")
    return best_model