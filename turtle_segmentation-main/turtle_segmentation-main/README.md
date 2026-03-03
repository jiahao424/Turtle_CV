# 9517_project

**Due Date: Friday 15 November 2024 18:00:00**

## Project Specification
Use two different methods (either deep learning or traditional methods) for image segmentation.

## Dataset Link:
https://www.kaggle.com/datasets/wildlifedatasets/seaturtleid2022

## Model Guidance

The ipynb files are designed for visualizing and presenting the functions designed in the py file for better understanding.

To run the model, please follow the instructions:

1. Data Preparation:

    Make sure your original dataset is structured as below:

    ```
    turtles-data
    ├── annotations.json
    ├── images
    │   ├── t001
    │   ├── t002
    │   ├── t003
    │   ├── ...
    ├── metadata.csv
    └── metadata_splits.csv
    ```

2. Create ImageFolder

    Replace `turtles_data_dir = '/home/kemove/datasets/9517_proj/turtles-data'` at the main function in create_imagefolder.py with your local data directory. 
    Then run `python create_imagefolder.py` inside the folder where the py file is stored.

    This will help create the image folder for training. The processed image folder will be structured as:

    ```
    ├── image_folder
    │   ├── annotations
    │   │   ├── train.json
    │   │   ├── val.json
    │   ├── train
    │   │   ├── images
    │   │   │   ├── aAfeJIMWyq.JPG
    │   │   │   ├── aAIPugFRGe.JPG
    │   │   ├── masks
    │   │       ├── aAfeJIMWyq.png
    │   │       ├── aAIPugFRGe.png
    │   ├── val
    │       ├── images
    │       │   ├── AaWYPQvBzV.jpg
    │       │   ├── abKieKAlBi.jpg
    │       ├── masks
    │           ├── AaWYPQvBzV.png
    │           ├── abKieKAlBi.png

    ```

3. Train the Model

    I've completed the DeepLabV3 model and implemented some training. To train your model, carefully tune the parameters inside run_train.sh. **Remember to change --image_folder with your local directory storing the image data.**

## Next Stage Job
I'll continue tuning the models and try the other deep learning models to make comparison. 

Model selection:
- Fully Convolutional Networks (FCN)
- U-Net
- SegNet
- DeepLab (v1, v2, v3, v3+)
- PSPNet


