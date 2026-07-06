import os
import torch
import pandas as pd
from skimage import io, transform
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
from PIL import Image
from torch import nn
import pytorch_lightning as pl
import lightning as L
from geopy.distance import geodesic

import segmentation_models_pytorch as smp
import torchmetrics



class GPR_multiclass(L.LightningModule):
    def __init__(self, hp):
        super().__init__()
        self.save_hyperparameters()
        # self.model = timm.create_model('efficientnet_b0', pretrained=True)
        self.model = smp.FPN(
            encoder_name="resnet34",  # choose encoder, e.g. mobilenet_v2 or efficientnet-b7
            encoder_weights="imagenet",  # use `imagenet` pre-trained weights for encoder initialization
            in_channels=1,  # model input channels (1 for gray-scale images, 3 for RGB, etc.)
            classes=3,  # model output channels (number of classes in your dataset)
        )
        self.train_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=3).cuda()
        self.val_iou   = torchmetrics.JaccardIndex(task="multiclass", num_classes=3).cuda()

        self.loss = nn.CrossEntropyLoss().cuda()

    def forward(self, x):
        # embedding = self.decoder(self.encoder(x))
        embedding = self.model(x)

        return embedding

    # def configure_optimizers(self):
    #     optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
    #     return optimizer

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.hp['learning_rate'], weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=(self.hparams.hp['max_epochs']-1), eta_min=1e-1*self.hparams.hp['learning_rate'])
        return [optimizer], [scheduler]

    def training_step(self, train_batch, batch_idx):
        x, y = train_batch['im'], train_batch['gt']
        y = y[:,0,...].to(torch.long)
        # x = x.view(x.size(0), -1)
        # z = self.encoder(x)
        # y_hat = self.decoder(z)

        y_hat = self.model(x)

        # loss = F.mse_loss(y_hat, y)
        # loss = self.loss(y_hat, torch.cat([1. - y, y],1))
        loss = self.loss(y_hat, y)
        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True)
        pred = torch.argmax(y_hat, 1)
        iou = self.train_iou(pred, y)
        self.log('train_iou', iou, prog_bar=True, on_step=True, on_epoch=True)

        return loss

    def validation_step(self, val_batch, batch_idx):
        x, y = val_batch['im'], val_batch['gt']
        y = y[:,0,...].to(torch.long)

        # x = x.view(x.size(0), -1)
        # z = self.encoder(x)
        # y_hat = self.decoder(z)

        y_hat = self.model(x)

        # loss = F.mse_loss(y_hat, y)
        # loss = self.loss(y_hat, torch.cat([1. - y, y], 1))
        loss = self.loss(y_hat, y)
        self.log('val_loss', loss, prog_bar=True, on_step=True, on_epoch=True)
        pred = torch.argmax(y_hat, 1)
        iou = self.val_iou(pred, y)
        self.log('val_iou', iou, prog_bar=True, on_step=True, on_epoch=True)

    def dice_loss(self, input, target):
        smooth = 1.

        iflat = input.view(-1)>0.5
        tflat = torch.cat([target.view(-1)>0.5, 1-target.view(-1)>0.5],1)
        intersection = (iflat * tflat).sum()

        return 1 - ((2. * intersection + smooth) /
                    (iflat.sum() + tflat.sum() + smooth))


    def iou_pytorch(self, outputs: torch.Tensor, labels: torch.Tensor):
        SMOOTH = 1e-6
        # You can comment out this line if you are passing tensors of equal shape
        # But if you are passing output from UNet or something it will most probably
        # be with the BATCH x 1 x H x W shape
        outputs = outputs.squeeze(1)  # BATCH x 1 x H x W => BATCH x H x W

        intersection = (outputs & labels).float().sum((1, 2))  # Will be zero if Truth=0 or Prediction=0
        union = (outputs | labels).float().sum((1, 2))  # Will be zzero if both are 0

        iou = (intersection + SMOOTH) / (union + SMOOTH)  # We smooth our devision to avoid 0/0

        thresholded = torch.clamp(20 * (iou - 0.5), 0, 10).ceil() / 10  # This is equal to comparing with thresolds

        return thresholded

    def metrics(self, ds, name='Train'):
        import torchmetrics

        device = next(self.model.parameters()).device  # Get model device

        # Move metric objects to the same device as the model
        jaccard = torchmetrics.JaccardIndex(task="multiclass", average='none', num_classes=3).to(device)
        f1score = torchmetrics.F1Score(task="multiclass", average='none', num_classes=3).to(device)
        precision_metric = torchmetrics.Precision(task="multiclass", average='none', num_classes=3).to(device)
        recall_metric = torchmetrics.Recall(task="multiclass", average='none', num_classes=3).to(device)

        f1 = []
        iou = []
        precision = []
        recall = []

        self.model.eval() # Set model to evaluation mode

        for sample in ds:

            im = sample['im'].to(device)
            gt = sample['gt'].int().to(device)
            
            pred = torch.argmax(self.model(im), 1)

            # Squeeze channel dim if present (e.g., [batch, 1, H, W] -> [batch, H, W])
            if gt.dim() == 4 and gt.size(1) == 1:
                gt = gt.squeeze(1)
            if pred.dim() == 4 and pred.size(1) == 1:
                pred = pred.squeeze(1)

            iou.append(jaccard(pred, gt))
            f1.append(f1score(pred, gt))
            precision.append(precision_metric(pred, gt))
            recall.append(recall_metric(pred, gt))

            t_iou = torch.stack(iou).cpu().numpy()
            t_f1 = torch.stack(f1).cpu().numpy()
            t_precision = torch.stack(precision).cpu().numpy()
            t_recall = torch.stack(recall).cpu().numpy()

        print('{:>5} metrics --> IoU: {:.03f} | F1: {:.03f} | Precision: {:.03f} | Recall: {:.03f}'.format(name, np.average(t_iou), np.average(t_f1), np.average(t_precision), np.average(t_recall)))

        return t_iou.mean(axis=0), t_f1.mean(axis=0), t_precision.mean(axis=0), t_recall.mean(axis=0)

    def metrics_pooled(self, ds, name='Test', num_classes=3, class_names=None):
        import torch
        import numpy as np
        import torchmetrics

        device = next(self.model.parameters()).device
        if class_names is None:
            class_names = [f'class_{i}' for i in range(num_classes)]

        # Confusion matrix acumulada sobre TODOS los píxeles del dataset.
        # Convención torchmetrics: filas = ground truth, columnas = predicción.
        confmat = torchmetrics.ConfusionMatrix(
            task='multiclass', num_classes=num_classes
        ).to(device)

        self.model.eval()
        with torch.no_grad():
            for sample in ds:
                im = sample['im'].to(device)
                gt = sample['gt'].int().to(device)

                pred = torch.argmax(self.model(im), 1)

                if gt.dim() == 4 and gt.size(1) == 1:
                    gt = gt.squeeze(1)
                if pred.dim() == 4 and pred.size(1) == 1:
                    pred = pred.squeeze(1)

                # update acumula; NO se calcula nada por imagen
                confmat.update(pred, gt)

        cm = confmat.compute().double()       # [C, C]
        tp = torch.diag(cm)
        fp = cm.sum(dim=0) - tp                # predicho c, verdad != c
        fn = cm.sum(dim=1) - tp                # verdad c, predicho != c

        # NaN solo si una clase no aparece NI se predice en todo el test (improbable en pooled).
        iou       = tp / (tp + fp + fn)
        precision = tp / (tp + fp)
        recall    = tp / (tp + fn)
        f1        = 2 * tp / (2 * tp + fp + fn)

        iou, precision, recall, f1 = (x.cpu().numpy()
                                    for x in (iou, precision, recall, f1))

        print(f'\n{name} (pooled / micro)')
        print(f'{"Clase":<16}{"IoU":>9}{"F1":>9}{"Prec":>9}{"Recall":>9}')
        for c, cname in enumerate(class_names):
            print(f'{cname:<16}{iou[c]:>9.4f}{f1[c]:>9.4f}'
                f'{precision[c]:>9.4f}{recall[c]:>9.4f}')
        # Media macro sobre clases (no sobre imágenes) por si la quieres reportar
        print(f'{"mean":<16}{np.nanmean(iou):>9.4f}{np.nanmean(f1):>9.4f}'
            f'{np.nanmean(precision):>9.4f}{np.nanmean(recall):>9.4f}')
        print(f'{"std":<16}{np.nanstd(iou):>9.4f}{np.nanstd(f1):>9.4f}'
            f'{np.nanstd(precision):>9.4f}{np.nanstd(recall):>9.4f}')

        return iou, f1, precision, recall, cm.cpu().numpy()
    
    
    def plot(self, ds, name='Train', plot_folder='./plots_unai/'):

        rows = 10
        cols = 4
        fig, axs = plt.subplots(rows, cols, figsize=(cols, rows), dpi=300)
        # plt.gca().set_axis_off()
        plt.subplots_adjust(top=0.95, bottom=0.05, right=0.95, left=0.05,
                            hspace=0.1, wspace=0.1)
        # plt.margins(0, 0)
        axs = axs.flatten()
        i = 0
        counter = 0 
        for sample in ds:

            im = sample['im']
            gt = sample['gt']
            # pred = torch.argmax(self.decoder(self.encoder(im.view(im.size(0), -1))), 1)
            self.model.eval()
            pred = torch.argmax(self.model(im), 1)
            for j in range(im.size(0)):
                if i + 3 >= len(axs):
                    break
                axs[i+0].imshow(im[j, 0, ...].numpy(), cmap='gray_r')
                axs[i+1].imshow(gt[j, 0, ...].numpy(), cmap='gray')
                axs[i+2].imshow(pred[j, ...].detach().numpy(), cmap='gray')
                TP = ((pred[j, ...].detach().numpy() >= 0.5) * (gt[j, 0, ...].numpy() >= 0.5)).astype(np.float32)
                TN = ((pred[j, ...].detach().numpy() < 0.5) * (gt[j, 0, ...].numpy() < 0.5)).astype(np.float32)
                FP = ((pred[j, ...].detach().numpy() >= 0.5) * (gt[j, 0, ...].numpy() < 0.5)).astype(np.float32)
                FN = ((pred[j, ...].detach().numpy() < 0.5) * (gt[j, 0, ...].numpy() >= 0.5)).astype(np.float32)

                tp_color = np.array([3, 133, 37])/255.0
                tn_color = np.array([16, 60, 173])/255.0
                fp_color = np.array([191, 0, 0])/255.0
                fn_color = np.array([191, 102, 0])/255.0
                TP = TP[..., np.newaxis]
                TP = np.concatenate([tp_color[0]*TP, tp_color[1]*TP, tp_color[2]*TP], -1)

                TN = TN[..., np.newaxis]
                TN = np.concatenate([tn_color[0]*TN, tn_color[1]*TN, tn_color[2]*TN], -1)

                FP = FP[..., np.newaxis]
                FP = np.concatenate([fp_color[0]*FP, fp_color[1]*FP, fp_color[2]*FP], -1)

                FN = FN[..., np.newaxis]
                FN = np.concatenate([fn_color[0]*FN, fn_color[1]*FN, fn_color[2]*FN], -1)


                errors = TP + TN + FP + FN
                # axs[i+3].imshow(pred[j, ...].detach().numpy() - gt[j, 0, ...].numpy())
                axs[i+3].imshow(errors)

                if i == 0:
                    axs[i+0].set_title('Org')
                    axs[i+1].set_title('GT')
                    axs[i+2].set_title('Pred')
                    axs[i+3].set_title('Error')

                i += cols
                counter += 1

                if counter >= rows:
                    break

        for ax in fig.axes:
            # ax.axis('off')
            # ax.margins(0, 0)
            ax.xaxis.set_major_locator(plt.NullLocator())
            ax.yaxis.set_major_locator(plt.NullLocator())

        plt.show()
        # if not os.path.exists(plot_folder):
        #     os.makedirs(plot_folder)
        # fig.savefig(plot_folder+name+'.png', pad_inches = 0.1, bbox_inches='tight')


