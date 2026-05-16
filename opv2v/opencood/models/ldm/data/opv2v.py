import os
import numpy as np
from torch.utils.data import Dataset
import re
import cv2
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from PIL import Image

def data_check(data):
    data_sum = np.sum(data, axis=-1)
    if np.all(data_sum == 1):
        return True
    else:
        return False


class Opv2vBase(Dataset):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.data = None
        self.pre_data = None
        self.gt_data = None
        self.data_order = []
        self.background_channel = False
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        res_example = {}
        gt = self.load_data_sample(i).astype(int)
        assert data_check(gt), f"Data check failed at {i}"
        if self.use_aug:
            gt = Image.fromarray(gt.astype(np.uint8))
            gt = self.data_transforms(gt)
            gt = np.array(gt).astype(np.int64)
            # padding all zeros to the background channel
            gt[gt.sum(axis=-1) == 0, -1] = 1
            assert data_check(gt), f"Data check failed after augmentation at {i}"
        
        res_example['image'] = gt
        return res_example

    def load_data_sample(self, i):
        def generate_label(bev_map):
            # Convert rgb images to binary output, from CameraBevPostprocessor.generate_label
            bev_map = cv2.cvtColor(bev_map, cv2.COLOR_BGR2GRAY)
            bev_map = np.array(bev_map, dtype=np.float) / 255.
            bev_map[bev_map > 0] = 1
            return bev_map
        file_paths = self.gt_data[i]
        datas = {}
        for label in self.data_order:
            img = cv2.imread(file_paths[label])
            datas[label] = generate_label(img)
        if self.background_channel:
            # Add background mask where not any of lane and road
            background = (~(np.stack([datas['lane'], datas['static']], axis=0).any(axis=0))).astype(float)
            datas['background'] = background

        # make sure one-hot in each position, lane > road > background
        datas['static'][datas['lane'] == 1] = 0
        datas = np.stack([datas['lane'], datas['static'], datas['background']], axis=-1)
        assert datas.sum() == datas.shape[0] * datas.shape[1]
        return datas
    

def get_path_in_dir(dir_path: str, data_names: list):
    """get the path of file containing the data_names in the dir_path

    Args:
        dir_path (str): folder path
        data_names (list): list of data names need to recoder

    Returns:
        list: dict of data names and their path
    """
    data = []

    # Define the regular expression pattern to match the numeric part and type part of the filenames
    matched_names = '|'.join(data_names)
    pattern = re.compile(r'(\d+)_bev_('+matched_names+')\.png')
    
    temp_dict = {}  # set to save file which has the same id
    
    # Traverse all files in the folder
    for filename in os.listdir(dir_path):
        match = pattern.match(filename)
        if match:
            file_id = match.group(1)
            file_type = match.group(2)
            file_path = os.path.join(dir_path, filename)
            
            # If the file_id is not in the temp_dict, create a new dict to save the file path
            if file_id not in temp_dict:
                temp_dict[file_id] = {}
            # Save the file path to the temp_dict
            temp_dict[file_id][file_type] = file_path
            temp_dict[file_id]['id'] = file_id

    # Traverse the temp_dict to save the data to the list
    for file_id, file_info in temp_dict.items():
        data.append(file_info)
    return data

def get_data_list(data_root, data_names):
    # walk through the data_root to get the data list from each folder
    data_list = []
    for root, dirs, files in os.walk(data_root):
        if len(dirs) == 0:
            # only leaf folder contains data
            data_list.extend(get_path_in_dir(root, data_names))        
    return data_list

class RandomRotationAndCrop:
    def __init__(self, degrees, output_size):
        self.rotation = transforms.RandomRotation(degrees=degrees, expand=True)
        self.output_size = output_size

    def __call__(self, img):
        rotated_img = self.rotation(img)
        rotated_width, rotated_height = rotated_img.size
        
        crop_left = (rotated_width - self.output_size[0]) // 2
        crop_top = (rotated_height - self.output_size[1]) // 2

        cropped_img = rotated_img.crop((crop_left, crop_top, crop_left + self.output_size[0], crop_top + self.output_size[1]))
        
        return cropped_img

class Opv2vTrain(Opv2vBase):
    def __init__(self, size, data_root, data_names, background_channel, use_aug=False):
        super().__init__()
        self.train = True
        self.size = size
        self.data_order = data_names
        self.background_channel = background_channel
        self.use_aug = use_aug
        self.data = self.gt_data = get_data_list(data_root, data_names)
        if self.use_aug:
            self.data_transforms = transforms.Compose([
                transforms.RandomResizedCrop(size=size, scale=(0.5, 1.0), interpolation=InterpolationMode.NEAREST),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                RandomRotationAndCrop(degrees=(-15, 15), output_size=(size, size)),
            ])
class Opv2vTest(Opv2vBase):
    def __init__(self, size, data_root, data_names, background_channel):
        super().__init__()
        self.train = False
        self.size = size
        self.data_order = data_names
        self.background_channel = background_channel
        self.data = self.gt_data = get_data_list(data_root, data_names)
        self.use_aug = False
