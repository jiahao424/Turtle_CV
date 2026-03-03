import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from torch.optim.lr_scheduler import StepLR
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import time
import copy
from collections import defaultdict
import argparse
from PIL import Image
import torch
from torch.utils.data import Dataset
import numpy as np


# load arguments
def load_argv():

    parser = argparse.ArgumentParser()

    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--lr_step', type=float, default=10000)
    parser.add_argument('--lr_gamma', type=float, default=1.0)
    parser.add_argument('--optimizer_selection', type=str, default='SGD')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--weight_decay', type=float, default=0.0001)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--model_selection', type=str, default='deeplabv3')

    parser.add_argument('--image_folder', type=str, default='/home/kemove/datasets/9444_proj/proj1/datasets/image_folder')
    parser.add_argument('--epochs', type=int, default=100)

    parser.add_argument('--save_model_path', type=str, default='result_model_parameters/best_result.pth')
    parser.add_argument('--plot_path', type=str, default='result_plots/best_result')
    parser.add_argument('--log_dir', type=str, default='runs/experiment1')


    args = parser.parse_args()

    return args



def load_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print('Using GPU device: {}'.format(device))
    else:
        device = torch.device("cpu")
        print('Using CPU device: {}'.format(device))

    return device


# custom dataset class
class SegmentationDataset(Dataset):
    def __init__(self, image_folder_term, transform=None):
        self.image_dir = os.path.join(image_folder_term, 'images')
        self.mask_dir = os.path.join(image_folder_term, 'masks')
        self.images = os.listdir(self.image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_path = os.path.join(self.image_dir, self.images[index])
        mask_path = os.path.join(self.mask_dir, self.images[index])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L") # grayscale

        if self.transform:
            image = self.transform['images'](image)
            mask = self.transform['masks'](mask)

        mask = mask.squeeze(0).long() 

        return image, mask


def load_dataset(image_folder, batch_size):
    # data preparation
    data_transforms = {
    'train': {
        'images': transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(), 
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        'masks': transforms.Compose([
            transforms.Resize((256, 256)), 
            # transforms.ToTensor(),
            lambda x: torch.tensor(np.array(x), dtype=torch.long)
        ])
    },
    'valid': {
        'images': transforms.Compose([
            transforms.Resize((256, 256)), 
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        'masks': transforms.Compose([
            transforms.Resize((256, 256)),
            # transforms.ToTensor()
            lambda x: torch.tensor(np.array(x), dtype=torch.long)
        ])
    }
}



    image_datasets = {
        x: SegmentationDataset(image_folder_term=os.path.join(image_folder, x), transform=data_transforms[x]) for x in ['train', 'valid']
    }

    data_loaders = {x: DataLoader(image_datasets[x],
                                                batch_size=batch_size,
                                                shuffle=True if x == 'train' else False,
                                                num_workers=72,
                                                pin_memory=True) for x in ['train', 'valid']}

    return data_loaders



def load_model(model_selection):
    if model_selection == 'deeplabv3':
        model = models.segmentation.deeplabv3_resnet50(pretrained=True)
        model.classifier[4] = nn.Conv2d(256, 4, kernel_size=1)

    elif model_selection == 'fcn':
        model = models.segmentation.fcn_resnet50(pretrained=True)
        model.classifier[4] = nn.Conv2d(512, 4, kernel_size=1)

    else:
        raise ValueError(f"Invalid model selection.")

    return model
    

def compute_iou(preds, labels, num_classes):
    ious = []
    preds = preds.view(-1)
    labels = labels.view(-1)

    for cls in range(num_classes):
        intersection = torch.sum((preds == cls) & (labels == cls)).item()
        union = torch.sum((preds == cls) | (labels == cls)).item()
        if union == 0:
            ious.append(float('nan'))  # Ignore this class if union is 0
        else:
            ious.append(intersection / union)

    return torch.tensor(ious).nanmean().item()  # Mean IoU




def train_model(model, data_loaders, criterion, optimizer, scheduler, EPOCH=20, file_name=None, log_dir='results/runs/experiment1'):
    start_time = time.strftime("%H:%M:%S", time.localtime())
    print(f'Start time: {start_time}')
    since = time.time()

    # TensorBoard SummaryWriter
    writer = SummaryWriter(log_dir)

    model.to(device)
    best_iou = 0
    history = defaultdict(list)

    # learning rate
    LRs = [optimizer.param_groups[0]['lr']]

    for epoch in range(EPOCH):
        print('Epoch {}/{}'.format(epoch, EPOCH - 1))
        print('-' * 10)

        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train()  # train
            else:
                model.eval()   # validation

            running_loss = 0.0
            total_iou = 0.0


            for images, labels in data_loaders[phase]:
                with torch.set_grad_enabled(phase == 'train'):  # disable gradient calculation for val
                    images = images.to(device)
                    labels = labels.to(device)

                    # zero gradient for train
                    if phase == 'train':
                        optimizer.zero_grad()
                    scores = model(images)['out']
                    loss = criterion(scores, labels)  # average loss per image
                    _, preds = torch.max(scores, 1)

                    # compute loss
                    running_loss += loss.item() * images.size(0) # total loss for the batch
                    # running_corrects += torch.sum(preds == labels).item() # compare the predictions with labels

                    # compute IoU for this batch
                    batch_iou = compute_iou(preds, labels, 4) # mIoU
                    total_iou += batch_iou

                    if phase == 'train':
                        loss.backward()  # backprop
                        optimizer.step()  # update parameters

            epoch_loss = running_loss / len(data_loaders[phase].dataset) # compute the mean
            # epoch_acc = running_corrects / total_pixels
            epoch_iou = total_iou / len(data_loaders[phase])

            time_elapsed = time.time() - since # compute time taken for each epoch
            print(f"Time elapsed {time_elapsed//60:.0f}m {time_elapsed%60:.0f}s")
            print(f"{phase.capitalize()} Loss: {epoch_loss:.2f}, IoU: {epoch_iou:.4f}")

            writer.add_scalar(f'{phase} Loss', epoch_loss, epoch)
            writer.add_scalar(f'{phase} IoU', epoch_iou, epoch)


            if phase == 'valid' and epoch_iou > best_iou:
                best_iou = epoch_iou
                best_model_wts = copy.deepcopy(model.state_dict())  # copy the best result and save into a file

                state = {
                  'state_dict': best_model_wts, # all parameters
                  'best_iou': best_iou,  # result from the model
                  'optimizer' : optimizer.state_dict(),  # optimizer used
                  'scheduler': scheduler.state_dict()  # scheduler used
                }
                if file_name:
                    torch.save(state, file_name)

            # save results for plot
            history[f"{phase}_loss"].append(epoch_loss)
            history[f"{phase}_iou"].append(epoch_iou)

        # step the scheduler to adjust the learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print('Optimizer learning rate : {:.7f}\n'.format(current_lr))
        LRs.append(current_lr)

        writer.add_scalar('Learning Rate', current_lr, epoch)

    time_elapsed = time.time() - since
    print(f"Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"Best val IoU: {best_iou:4f}")

    writer.close()

    return history




if __name__ == '__main__':
    args = load_argv()

    device = load_device()

    data_loaders = load_dataset(args.image_folder, args.batch_size)

    # training parameters
    lr = args.lr
    lr_step = args.lr_step
    lr_gamma = args.lr_gamma
    optimizer_selection = args.optimizer_selection
    weight_decay = args.weight_decay
    momentum = args.momentum
    epochs = args.epochs
    save_model_path = args.save_model_path
    log_dir = args.log_dir
    model_selection = args.model_selection

    # load pretrained model
    model = load_model(model_selection)

    optimizer_selection = getattr(optim, optimizer_selection)
    if args.optimizer_selection in ['SGD', 'RMSprop']:
        optimizer = optimizer_selection(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=momentum)
    else:
        optimizer = optimizer_selection(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = StepLR(optimizer, step_size=lr_step, gamma=lr_gamma)
    criterion = nn.CrossEntropyLoss()

    # train model
    history = train_model(model, data_loaders, criterion, optimizer, scheduler, EPOCH=epochs, file_name=save_model_path, log_dir=log_dir)

    # extract history for plotting
    train_loss_history, train_iou_history, val_loss_history, val_iou_history = history.values()

    # plot the results
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))  # 1 row, 2 columns

    # Subplot 1: Training and Validation Loss
    ax[0].plot(train_loss_history, 'r', label='Training Loss')
    ax[0].plot(val_loss_history, 'g', label='Validation Loss')
    ax[0].set_xlabel("Iteration")
    ax[0].set_title("Loss")
    ax[0].legend()

    # Subplot 2: Training and Validation IoU
    ax[1].plot(train_iou_history, 'r', label='Training IoU')
    ax[1].plot(val_iou_history, 'g', label='Validation IoU')
    ax[1].set_xlabel("Iteration")
    ax[1].set_title("IoU")
    ax[1].legend()

    plot_path = args.plot_path

    plt.savefig(plot_path)