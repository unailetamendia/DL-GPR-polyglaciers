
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
from geopy.distance import geodesic

import segmentation_models_pytorch as smp


class GeoDataset_multi(Dataset):
    """GeoRadar dataset."""

    def __init__(self, csv_file, root_dir, transform_pair=None, transform_im=None, transform_gt=None):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.im_gt = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform_pair = transform_pair
        self.transform_im = transform_im
        self.transform_gt = transform_gt

    def __len__(self):
        return len(self.im_gt)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        im_name = self.im_gt.iloc[idx, 0]
        gt_name = self.im_gt.iloc[idx, 1]

        if 'gprmax' in im_name:
            im = np.load(im_name)
            im = 10*np.log10(np.abs(im)+1)
            im -= im.min()
            im /= im.max()
            # im = (im - im.min())/(im.max() - im.min())
        else: 
            im = np.load(im_name, allow_pickle=True)['data']
            im = 10*np.log10(np.abs(im)+1)
            im -= im.min()
            im /= im.max()

        im = Image.fromarray(im)

        # gt = np.load(gt_name)
        if 'gprmax' in gt_name:
            gt = np.load(gt_name) 

        else:
            gt = np.load(gt_name, allow_pickle=True)['gt']
            gt = gt.astype(float)

        gt = Image.fromarray(gt)

        if self.transform_pair:
            im = self.transform_pair(im)
            gt = self.transform_pair(gt)
        if self.transform_im:
            im = self.transform_im(im)
        if self.transform_gt:
            gt = self.transform_gt(gt)
        
        sample = {'im': im, 'gt': gt}

        return sample


    
class GeoDataset_cut(Dataset):
    """GeoRadar dataset s."""

    def __init__(self, data, transform_pair=None, transform_im=None, transform_gt=None):
        """
        Args:
            data (DF): DataFrame with the data
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.im_gt = data # DataFrame with the data
        # self.transform = transform
        self.transform_pair = transform_pair
        self.transform_im = transform_im
        self.transform_gt = transform_gt

    def __len__(self):
        return len(self.im_gt)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        im_cut = self.im_gt.iloc[idx, 0]
        gt_cut = self.im_gt.iloc[idx, 1]

        im_cut = Image.fromarray(im_cut)
        gt_cut = Image.fromarray(gt_cut)

        if self.transform_pair:
            im_cut, gt_cut = self.transform_pair(im_cut, gt_cut)
        if self.transform_im:
            im_cut = self.transform_im(im_cut)
        if self.transform_gt:
            gt_cut = self.transform_gt(gt_cut)
        
        sample = {'im': im_cut, 'gt': gt_cut}


        return sample


def cut_distance(data, distance):
    '''Cut the GPR profile with a costume distance
    Return: a list of dictionaries with the data cutted by distance
    
    data: DataFrame with the data to cut
    distance: distance to cut the profile (in meters)
    '''
    
    # im_gt = pd.read_csv(csv_file)
    im_gt = data
    
    im_list = []
    gt_list = []

    for idx in range(len(im_gt)):
        im_name = im_gt.iloc[idx, 0]
        gt_name = im_gt.iloc[idx, 1]

        if 'lat' in np.load(im_name, allow_pickle=True)['bed_columns']: # skip the data with no coordinates
            im = np.load(im_name, allow_pickle=True)['data']
            im = 10*np.log10(np.abs(im)+1)
            im -= im.min()
            im /= im.max()
            # im = (im - im.min())/(im.max() - im.min())

            gt = np.load(gt_name, allow_pickle=True)['gt']
            # gt = np.where(gt == 2, 0, gt) # convert to binary mask. Bedrock = 0, as cold Ice [0  is cold ice, 1 is temperate ice, 2 is bedrock]
            gt = gt.astype(float)

            bed = np.load(im_name, allow_pickle=True)['bed']
            bed = pd.DataFrame(bed, columns=np.load(im_name, allow_pickle=True)['bed_columns'])
            coord = [0]*len(bed)
            for k in range(len(bed)):
                coord[k] = (bed['lat'][k], bed['lon'][k]) 

            dist = [geodesic(coord[i], coord[i+1]).meters for i in range(len(coord)-1)]
            dist = np.array(dist) 
            dist = dist[dist<200] # Remove distances larger than 200 m without picking (avoiding unknwon areas)
            ind = np.round(np.cumsum(dist) / 200)
            
            for j in range(len(np.unique(ind))):
                indices = np.where(ind == j)[0]
                b = bed.loc[indices]
                if len(b) > 20: # Avoid cutting small profiles (less than 20 traces)
                    im_cut = im[:, b.trace.values[0]:b.trace.values[-1]+1]
                    gt_cut = gt[:, b.trace.values[0]:b.trace.values[-1]+1]

                    b.reset_index(drop=True, inplace=True)

                    # Crear DataFrames con los datos cortados concatenados
                    im_list.append(im_cut)
                    gt_list.append(gt_cut)
        
    data = pd.DataFrame()
    data[0] = im_list
    data[1] = gt_list

    return data

def read_gprmax_data(csv_file):
    im_gt = pd.read_csv(csv_file)

    im_list = []
    gt_list = []
    
    for idx in range(len(im_gt)):
        im_name = im_gt.iloc[idx, 0]
        gt_name = im_gt.iloc[idx, 1]
        im = np.load(im_name)
        im = 10*np.log10(np.abs(im)+1)
        im -= im.min()
        im /= im.max()
        gt = np.load(gt_name)
        im_list.append(im)
        gt_list.append(gt)
    
    data = pd.DataFrame()
    data[0] = im_list
    data[1] = gt_list

    return data




