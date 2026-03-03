import torch
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import argparse


# load arguments
def load_argv():

    parser = argparse.ArgumentParser()

    parser.add_argument('--state_path', type=str, default='results/result_model_parameters/deeplabv3_1.pth')
    parser.add_argument('--sample_image_path', type=str, default="/home/kemove/datasets/9517_proj/turtles-data/image_folder/valid/images/JxTSndpczj.png")


    args = parser.parse_args()

    return args



def load_model(model, state_path):
    # load model
    model = models.segmentation.deeplabv3_resnet50(pretrained=False)
    model.classifier[4] = torch.nn.Conv2d(256, 4, kernel_size=1)
    model.eval()

    checkpoint = torch.load(state_path)
    model.load_state_dict(checkpoint['state_dict'], strict=False)

    return model


def load_image(image_path):

    image = Image.open(image_path).convert("RGB")
    image = image.resize((256, 256))

    return image



# map the class predictions to colors for visualization
def decode_segmentation_mask(mask):
    # color map for the classes
    colors = np.array([[0, 0, 0],      # Class 0: black (background)
                [0, 255, 0],    # Class 1: green
                [0, 0, 255],    # Class 2: blue
                [255, 0, 0]])   # Class 3: red

    color_mask = colors[mask]  # Shape: [H, W, 3]
    return color_mask


def segment_image(model, image_path):
    image = load_image(image_path)

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    input_tensor = transform(image).unsqueeze(0)  # add batch dimension

    if torch.cuda.is_available():
        input_tensor = input_tensor.to('cuda')
        model.to('cuda')

    with torch.no_grad():
        output = model(input_tensor)['out'][0]  # shape [3, H, W]
    output_predictions = output.argmax(0).cpu().numpy()  # shape [H, W]

    segmented_image = decode_segmentation_mask(output_predictions)

    return segmented_image


def plot_result_image(original_image, segmented_image):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(original_image)
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    axes[1].imshow(segmented_image)
    axes[1].set_title("Segmented Image")
    axes[1].axis('off')

    plt.show()


if __name__ == '__main__':
    args = load_argv()

    state_path = args.state_path
    sample_image_path = args.sample_image_path

    model = load_model('', state_path)

    sample_image = load_image(sample_image_path)
    segmented_image = segment_image(model, sample_image_path)

    plot_result_image(sample_image, segmented_image)