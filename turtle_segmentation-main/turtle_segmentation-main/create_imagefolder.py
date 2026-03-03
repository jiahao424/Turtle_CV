import os
import numpy as np
import pandas as pd
import json
from pycocotools.coco import COCO
import shutil
from tqdm import tqdm
from PIL import Image
import cv2


# function for converting original image into mask
def convert_to_mask(coco_data, image_id):
    # load the info from coco
    image_info = coco_data.loadImgs(image_id)

    cat_ids = coco_data.getCatIds()
    anns_ids = coco_data.getAnnIds(imgIds=image_info[0]['id'], catIds=cat_ids, iscrowd=None)
    anns = coco_data.loadAnns(anns_ids)

    if not anns:  # check if anns is empty
        print(f"No annotations found for image_id: {image_id}")
        # create an empty mask if no annotations are available
        img_info = coco_data.loadImgs([image_id])[0]
        height, width = img_info['height'], img_info['width']
        return np.zeros((height, width), dtype=np.uint8)
    
    mask = coco_data.annToMask(anns[0])
    for i in range(len(anns)):
        mask += coco_data.annToMask(anns[i])
    
    # apply dilation and erosion to prevent overflow
    if len(np.unique(mask)) > 4:
        kernel = np.ones((5, 5), np.uint8)

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if len(np.unique(mask)) > 4:
        print(f"Warning: Mask for image_id {image_id} has too many classes. Replacing it.")
        # map excessive values to the closest valid class
        mask = np.clip(mask, 0, 3)

    return mask





# extract id, file_name and split_open information from metadata_splits.csv
def load_datasplit_df(turtles_data_dir):
    metadata_splits_dir = os.path.join(turtles_data_dir, 'metadata_splits.csv')
    metadata_splits = pd.read_csv(metadata_splits_dir)

    # extract split information
    data_split = metadata_splits.loc[:, ['id', 'file_name', 'split_open']]

    # Extract train, valid, test DataFrame
    terms = ['train', 'valid', 'test']
    datasets_df = {}

    for term in terms:
        datasets_df[term] = data_split[data_split.loc[:, 'split_open'] == term]

    return datasets_df



# function for creating the folders for image split
def prepare_imagefolder(turtles_data_dir):
    image_folder = os.path.join(turtles_data_dir, 'image_folder')
    os.makedirs(image_folder, exist_ok=True)

    # create sub-dirs under imagefolder
    sub_dirs = ['annotations', 'train', 'valid']
    for sub_dir in sub_dirs:
        sub_path = os.path.join(image_folder, sub_dir)
        os.makedirs(sub_path, exist_ok=True)
        print(f"Creating {sub_path}")
        if sub_dir in ['train', 'valid']:
            image_path = os.path.join(image_folder, sub_dir, 'images')
            mask_path = os.path.join(image_folder, sub_dir, 'masks')
            os.makedirs(image_path, exist_ok=True)
            print(f"Creating {image_path}")
            os.makedirs(mask_path, exist_ok=True)
            print(f"Creating {mask_path}")
    return image_folder



# function for splitting the json file
def split_annotations(annotation_data, datasets_df, term):
    # get the image ids
    image_ids = list(datasets_df[term].loc[:, 'id'])

    # change path inside annotation
    new_img = []
    for img in annotation_data['images']:
        if img['id'] in image_ids:
            img_copy = img.copy()
            # new_image_path = image_folder + term + images
            new_path = os.path.join('image_folder', term, 'images', os.path.basename(img['file_name']))
            img_copy['file_name'] = new_path
            new_img.append(img_copy)
    
    # extract corresponding annotation
    annotations = []
    for ann in annotation_data['annotations']:
        if ann['image_id'] in image_ids:
            annotations.append(ann)

    # keep the original information, change 'images' and 'annotations'
    new_data = {
        "info": annotation_data['info'],
        "licenses": annotation_data['licenses'],
        "images": new_img,
        "annotations": annotations,
        "categories": annotation_data['categories']
    }

    return new_data



# function for splitting json files
def split_json_files(turtles_data_dir, datasets_df):
    annotations_dir = os.path.join(turtles_data_dir, 'annotations.json')
    with open(annotations_dir, 'r', encoding='utf8') as file:
        annotation_data = json.load(file)
    image_folder = os.path.join(turtles_data_dir, 'image_folder')

    
    terms = ['train', 'valid']
    for term in terms:
        # split json files
        new_data = split_annotations(annotation_data, datasets_df, term)
        new_annotation_path = os.path.join(image_folder, 'annotations', f'{term}.json')
        with open(new_annotation_path, 'w') as f:
            json.dump(new_data, f)
            print(f"Writting into {new_annotation_path}")



# function for moving images
def move_images(turtles_data_dir, datasets_df, coco_data):
    image_folder = os.path.join(turtles_data_dir, 'image_folder')
    terms = ['train', 'valid']
    for term in terms:
        file_names = list(datasets_df[term].loc[:, 'file_name'])
        image_ids = list(datasets_df[term].loc[:, 'id'])
        for i in tqdm(range(len(file_names)), desc=f"Processing {term} images and masks"):
            file_name = file_names[i]
            image_id = image_ids[i]
            image_name = os.path.splitext(os.path.basename(file_name))[0] + ".png"
            # move the original images
            src_image_path = os.path.join(turtles_data_dir, file_name)
            dest_image_path = os.path.join(image_folder, term, 'images', image_name)
            shutil.copy(src_image_path, dest_image_path)

            # create mask and move into 'masks'
            mask = convert_to_mask(coco_data, image_id)
            dest_mask_path = os.path.join(image_folder, term, 'masks', image_name)

            mask_image = Image.fromarray(mask).convert('L') # convert to gray level
            mask_image.save(dest_mask_path, format='PNG')


if __name__ == '__main__':
    turtles_data_dir = '/home/kemove/datasets/9517_proj/test_data'
    # load coco
    annotations_dir = os.path.join(turtles_data_dir, 'annotations.json')
    coco = COCO(annotations_dir)

    # extract df
    datasets_df = load_datasplit_df(turtles_data_dir)

    # prepare image folders
    image_folder_dir = prepare_imagefolder(turtles_data_dir)

    # split json files and save
    split_json_files(turtles_data_dir, datasets_df)

    # move images, create masks
    move_images(turtles_data_dir, datasets_df, coco)

    # remove the image with no mask
    original_image_path = coco.loadImgs(3793)[0]['file_name']
    image_path = os.path.basename(original_image_path)

    images_path = os.path.join(image_folder_dir, 'train', 'images', image_path)
    masks_path = os.path.join(image_folder_dir, 'train', 'masks', image_path)

    os.remove(images_path)
    print(f"{images_path} has been removed.")
    os.remove(masks_path)
    print(f"{masks_path} has been removed.")