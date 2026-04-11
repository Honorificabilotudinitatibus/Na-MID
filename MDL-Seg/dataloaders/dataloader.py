from __future__ import print_function, division
import os
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
import torch
from glob import glob
import random
import copy
import matplotlib.pyplot as plt

class FundusSegmentation(Dataset):
    """
    Fundus segmentation dataset
    including 5 domain dataset
    one for test others for training
    """

    def __init__(self,
                 base_dir='../../data/Fundus',
                 phase='train',
                 splitid=2,
                 domain=[1,2,3,4],
                 weak_transform=None,
                 strong_tranform=None,
                 normal_toTensor = None,
                 selected_idxs = None
                 ):
        """
        :param base_dir: path to VOC dataset directory
        :param split: train/val
        :param transform: transform to apply
        """
        # super().__init__()
        self._base_dir = base_dir
        self.image_list = []
        self.phase = phase
        self.domain_name = {1:'DGS', 2:'RIM', 3:'REF', 4:'REF_val'}
        self.image_pool = []
        self.label_pool = []
        self.img_name_pool = []
        self.img_domain_code_pool = []

        self.flags_DGS = ['gd', 'nd']
        self.flags_REF = ['g', 'n']
        self.flags_RIM = ['G', 'N', 'S']
        self.flags_REF_val = ['V']
        self.splitid = splitid
        self.domain = domain
        SEED = 1212
        random.seed(SEED)
        excluded_num = 0
        for i in self.domain:
            self._image_dir = os.path.join(self._base_dir, 'Domain'+str(i), phase, 'ROIs/image/')
            print('==> Loading {} data from: {}'.format(phase, self._image_dir))

            imagelist = glob(self._image_dir + '*.png')

            if self.splitid == i and selected_idxs is not None:
                total = list(range(len(imagelist)))
                excluded_idxs = [x for x in total if x not in selected_idxs]
                excluded_num += len(excluded_idxs)
            else:
                excluded_idxs = []
            
            for exclude_id in reversed(sorted(excluded_idxs)):
                imagelist.pop(exclude_id)
                
            for image_path in imagelist:
                self.image_pool.append(image_path)
                gt_path = image_path.replace('image', 'mask')
                self.label_pool.append(gt_path)
                self.img_domain_code_pool.append(i)
                _img_name = image_path.split('/')[-1]
                self.img_name_pool.append(_img_name)

        self.weak_transform = weak_transform
        self.strong_transform = strong_tranform
        self.normal_toTensor = normal_toTensor
        
        print('-----Total number of images in {}: {:d}, Excluded: {:d}'.format(phase, len(self.image_pool), excluded_num))

    def __len__(self):
        return len(self.image_pool)
        
    def __getitem__(self, index):
        if self.phase != 'test':
            _img = Image.open(self.image_pool[index]).convert('RGB').resize((256, 256), Image.LANCZOS)
            _target = Image.open(self.label_pool[index])
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            _target = _target.resize((256, 256), Image.NEAREST)
            anco_sample = {'image': _img, 'label': _target, 'img_name':self.img_name_pool[index], 'dc': self.img_domain_code_pool[index]}
            if self.weak_transform is not None:
                anco_sample = self.weak_transform(anco_sample)
            if self.strong_transform is not None:
                anco_sample['strong_aug'] = self.strong_transform(anco_sample['image'])
            anco_sample = self.normal_toTensor(anco_sample)
        else:
            _img = Image.open(self.image_pool[index]).convert('RGB').resize((256, 256), Image.LANCZOS)
            _target = Image.open(self.label_pool[index])
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            _target = _target.resize((256, 256), Image.NEAREST)
            anco_sample = {'image': _img, 'label': _target, 'img_name':self.img_name_pool[index], 'dc': self.img_domain_code_pool[index]}
            anco_sample = self.normal_toTensor(anco_sample)
        return anco_sample

    def _read_img_into_memory(self):
        img_num = len(self.image_list)
        for index in range(img_num):
            basename = os.path.basename(self.image_list[index]['image'])
            Flag = "NULL"
            if basename[0:2] in self.flags_DGS:
                Flag = 'DGS'
            elif basename[0] in self.flags_REF:
                Flag = 'REF'
            elif basename[0] in self.flags_RIM:
                Flag = 'RIM'
            elif basename[0] in self.flags_REF_val:
                Flag = 'REF_val'
            else:
                print("[ERROR:] Unknown dataset!")
                return 0
            self.image_pool.append(
                Image.open(self.image_list[index]['image']).convert('RGB').resize((256, 256), Image.LANCZOS))
            _target = Image.open(self.image_list[index]['label'])

            if _target.mode is 'RGB':
                _target = _target.convert('L')
            _target = _target.resize((256, 256), Image.NEAREST)
            self.label_pool.append(_target)
            _img_name = self.image_list[index]['image'].split('/')[-1]
            self.img_name_pool.append(_img_name)
            self.img_domain_code_pool.append(self.image_list[index]['domain_code'])



    def __str__(self):
        return 'Fundus(phase=' + self.phase+str(self.splitid) + ')'

class ProstateSegmentation(Dataset):
    """
    Fundus segmentation dataset
    including 5 domain dataset
    one for test others for training
    """

    def __init__(self,
                 base_dir='../../data/ProstateSlice',
                 phase='train',
                 splitid=2,
                 domain=[1,2,3,4,5,6],
                 weak_transform=None,
                 strong_tranform=None,
                 normal_toTensor = None,
                 selected_idxs = None
                 ):
        """
        :param base_dir: path to VOC dataset directory
        :param split: train/val
        :param transform: transform to apply
        """
        # super().__init__()
        self._base_dir = base_dir
        self.image_list = []
        self.phase = phase
        self.domain_name = {1:'BIDMC', 2:'BMC', 3:'HK', 4:'I2CVB', 5:'RUNMC', 6:'UCL'}
        self.image_pool = []
        self.label_pool = []
        self.img_name_pool = []
        self.img_domain_code_pool = []

        self.splitid = splitid
        self.domain = domain
        SEED = 1212
        random.seed(SEED)
        excluded_num = 0
        for i in self.domain:
            self._image_dir = os.path.join(self._base_dir, self.domain_name[i], phase,'image/')
            print('==> Loading {} data from: {}'.format(phase, self._image_dir))

            imagelist = glob(self._image_dir + '*.png')
            imagelist.sort()
            if self.splitid == i and selected_idxs is not None:
                total = list(range(len(imagelist)))
                excluded_idxs = [x for x in total if x not in selected_idxs]
                excluded_num += len(excluded_idxs)
            else:
                excluded_idxs = []
            
            for exclude_id in reversed(sorted(excluded_idxs)):
                imagelist.pop(exclude_id)
                
            for image_path in imagelist:
                self.image_pool.append(image_path)
                gt_path = image_path.replace('image', 'mask')
                self.label_pool.append(gt_path)
                self.img_domain_code_pool.append(i)
                _img_name = image_path.split('/')[-1]
                self.img_name_pool.append(self.domain_name[i]+'_'+_img_name)

        self.weak_transform = weak_transform
        self.strong_transform = strong_tranform
        self.normal_toTensor = normal_toTensor
        
        
        print('-----Total number of images in {}: {:d}, Excluded: {:d}'.format(phase, len(self.image_pool), excluded_num))

    def __len__(self):
        return len(self.image_pool)
        
    def __getitem__(self, index):
        if self.phase != 'test':
            _img = Image.open(self.image_pool[index])
            _target = Image.open(self.label_pool[index])
            if _img.mode is 'RGB':
                print('img rgb')
                _img = _img.convert('L')
            if _target.mode is 'RGB':
                print('target rgb')
                _target = _target.convert('L')
            anco_sample = {'image': _img, 'label': _target, 'img_name':self.img_name_pool[index], 'dc': self.img_domain_code_pool[index]}
            if self.weak_transform is not None:
                anco_sample = self.weak_transform(anco_sample)
            if self.strong_transform is not None:
                anco_sample['strong_aug'] = self.strong_transform(anco_sample['image'])
            anco_sample = self.normal_toTensor(anco_sample)
        else:
            _img = Image.open(self.image_pool[index])
            _target = Image.open(self.label_pool[index])
            if _img.mode is 'RGB':
                _img = _img.convert('L')
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            anco_sample = {'image': _img, 'label': _target, 'img_name':self.img_name_pool[index], 'dc': self.img_domain_code_pool[index]}
            anco_sample = self.normal_toTensor(anco_sample)
        return anco_sample




    def __str__(self):
        return 'Prostate(phase=' + self.phase+str(self.splitid) + ')'

class MNMSSegmentation(Dataset):
    """
    MNMS segmentation dataset
    including 5 domain dataset
    one for test others for training
    """

    def __init__(self,
                 base_dir='../../data/MNMS/mnms',
                 phase='train',
                 splitid=2,
                 domain=[1,2,3,4],
                 weak_transform=None,
                 strong_tranform=None,
                 normal_toTensor = None,
                 selected_idxs = None
                 ):
        """
        :param base_dir: path to VOC dataset directory
        :param split: train/val
        :param transform: transform to apply
        """
        # super().__init__()
        self._base_dir = base_dir
        self.image_list = []
        self.phase = phase
        self.domain_name = {1:'vendorA', 2:'vendorB', 3:'vendorC', 4:'vendorD'}
        self.image_pool = []
        self.label_pool = []
        self.img_name_pool = []
        self.img_domain_code_pool = []

        self.splitid = splitid
        self.domain = domain
        SEED = 1212
        random.seed(SEED)
        excluded_num = 0
        for i in self.domain:
            self._image_dir = os.path.join(self._base_dir, self.domain_name[i], phase,'image/')
            print('==> Loading {} data from: {}'.format(phase, self._image_dir))

            imagelist = glob(self._image_dir + '*.png')
            imagelist.sort()
            if self.splitid == i and selected_idxs is not None:
                total = list(range(len(imagelist)))
                excluded_idxs = [x for x in total if x not in selected_idxs]
                excluded_num += len(excluded_idxs)
            else:
                excluded_idxs = []
            
            for exclude_id in reversed(sorted(excluded_idxs)):
                imagelist.pop(exclude_id)
                
            for image_path in imagelist:
                self.image_pool.append(image_path)
                gt_path = image_path.replace('image', 'mask')
                self.label_pool.append(gt_path)
                self.img_domain_code_pool.append(i)
                _img_name = image_path.split('/')[-1]
                self.img_name_pool.append(self.domain_name[i]+'_'+_img_name)

        self.weak_transform = weak_transform
        self.strong_transform = strong_tranform
        self.normal_toTensor = normal_toTensor
        
        
        print('-----Total number of images in {}: {:d}, Excluded: {:d}'.format(phase, len(self.image_pool), excluded_num))

    def __len__(self):
        return len(self.image_pool)
        
    def __getitem__(self, index):
        if self.phase != 'test':
            _img = Image.open(self.image_pool[index]).resize((288, 288), Image.BILINEAR)
            _target = Image.open(self.label_pool[index]).resize((288, 288), Image.NEAREST)
            if _img.mode is 'RGB':
                print('img rgb')
                _img = _img.convert('L')
            anco_sample = {'image': _img, 'label': _target, 'img_name':self.img_name_pool[index], 'dc': self.img_domain_code_pool[index]}
            if self.weak_transform is not None:
                anco_sample = self.weak_transform(anco_sample)
            if self.strong_transform is not None:
                anco_sample['strong_aug'] = self.strong_transform(anco_sample['image'])
            anco_sample = self.normal_toTensor(anco_sample)
        else:
            _img = Image.open(self.image_pool[index]).resize((288, 288), Image.BILINEAR)
            _target = Image.open(self.label_pool[index]).resize((288,288), Image.NEAREST)
            if _img.mode is 'RGB':
                _img = _img.convert('L')
            anco_sample = {'image': _img, 'label': _target, 'img_name':self.img_name_pool[index], 'dc': self.img_domain_code_pool[index]}
            anco_sample = self.normal_toTensor(anco_sample)
        return anco_sample




    def __str__(self):
        return 'MNMS(phase=' + self.phase+str(self.splitid) + ')'


class FundusSegmentation_A(Dataset):
    """
    Fundus segmentation dataset
    including 5 domain dataset
    one for test others for training
    """

    def __init__(
        self,
        base_dir='../../data/Fundus',
        phase='train',
        splitid=2,
        domain=[1, 2, 3, 4],
        weak_transform=None,
        strong_tranform=None,
        normal_toTensor=None,
        selected_idxs=None,
        samples_per_extra_domain=5  
    ):
        self._base_dir = base_dir
        self.image_pool = []
        self.label_pool = []
        self.img_name_pool = []
        self.img_domain_code_pool = []
        
        self.phase = phase
        self.domain_name = {1:'DGS', 2:'RIM', 3:'REF', 4:'REF_val'}
        self.splitid = splitid
        self.domain = domain
        
        random.seed(1212)

        excluded_num = 0
        domain_imgs = {}
        
        for current_domain in self.domain:
            self._image_dir = os.path.join(self._base_dir, f'Domain{current_domain}', phase, 'ROIs/image/')
            imagelist = glob(self._image_dir + '*.png')
            
            if self.splitid == current_domain and selected_idxs is not None:
                total = list(range(len(imagelist)))
                excluded_idxs = [x for x in total if x not in selected_idxs]
                excluded_num += len(excluded_idxs)
            else:
                excluded_idxs = []
                
            for exclude_id in reversed(sorted(excluded_idxs)):
                imagelist.pop(exclude_id)
                
            domain_imgs[current_domain] = imagelist  

            if current_domain == self.splitid:
                n_samples = 20  
                selected_images = random.sample(imagelist, min(n_samples, len(imagelist)))
                
                for image_path in selected_images:
                    self._add_image_to_pool(image_path, current_domain)

        for extra_domain in self.domain:
            if extra_domain != self.splitid and extra_domain in domain_imgs:
                imagelist = domain_imgs[extra_domain]
                selected_images = random.sample(imagelist, min(samples_per_extra_domain, len(imagelist)))
                
                for image_path in selected_images:
                    self._add_image_to_pool(image_path, extra_domain)

        self.weak_transform = weak_transform
        self.strong_transform = strong_tranform
        self.normal_toTensor = normal_toTensor
        print(f'Total loaded: {len(self.image_pool)} (splitid={self.splitid} - 20 + extra={samples_per_extra_domain}*3)')


    def __len__(self):
        return len(self.image_pool)
        
    def __getitem__(self, index):
        if self.phase != 'test':
            _img = Image.open(self.image_pool[index]).convert('RGB').resize((256, 256), Image.LANCZOS)
            _target = Image.open(self.label_pool[index])
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            _target = _target.resize((256, 256), Image.NEAREST)
            anco_sample = {'image': _img, 'label': _target, 'img_name':self.img_name_pool[index], 'dc': self.img_domain_code_pool[index]}
            if self.weak_transform is not None:
                anco_sample = self.weak_transform(anco_sample)
            if self.strong_transform is not None:
                anco_sample['strong_aug'] = self.strong_transform(anco_sample['image'])
            anco_sample = self.normal_toTensor(anco_sample)
        else:
            _img = Image.open(self.image_pool[index]).convert('RGB').resize((256, 256), Image.LANCZOS)
            _target = Image.open(self.label_pool[index])
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            _target = _target.resize((256, 256), Image.NEAREST)
            anco_sample = {'image': _img, 'label': _target, 'img_name':self.img_name_pool[index], 'dc': self.img_domain_code_pool[index]}
            anco_sample = self.normal_toTensor(anco_sample)
        return anco_sample

    def _read_img_into_memory(self):
        img_num = len(self.image_list)
        for index in range(img_num):
            basename = os.path.basename(self.image_list[index]['image'])
            Flag = "NULL"
            if basename[0:2] in self.flags_DGS:
                Flag = 'DGS'
            elif basename[0] in self.flags_REF:
                Flag = 'REF'
            elif basename[0] in self.flags_RIM:
                Flag = 'RIM'
            elif basename[0] in self.flags_REF_val:
                Flag = 'REF_val'
            else:
                print("[ERROR:] Unknown dataset!")
                return 0
            self.image_pool.append(
                Image.open(self.image_list[index]['image']).convert('RGB').resize((256, 256), Image.LANCZOS))
            _target = Image.open(self.image_list[index]['label'])

            if _target.mode is 'RGB':
                _target = _target.convert('L')
            _target = _target.resize((256, 256), Image.NEAREST)
            self.label_pool.append(_target)
            _img_name = self.image_list[index]['image'].split('/')[-1]
            self.img_name_pool.append(_img_name)
            self.img_domain_code_pool.append(self.image_list[index]['domain_code'])

    def _add_image_to_pool(self, image_path, domain_id):
        """Helper: append one image path and metadata to internal pools."""
        self.image_pool.append(image_path)
        self.label_pool.append(image_path.replace('image', 'mask'))
        self.img_name_pool.append(image_path.split('/')[-1])
        self.img_domain_code_pool.append(domain_id)


    def __str__(self):
        return 'Fundus(phase=' + self.phase+str(self.splitid) + ')'

class FundusSegmentation_B(Dataset):
    """
    Fundus segmentation dataset
    including 5 domain dataset
    one for test others for training
    Now with domain weighting support
    """

    def __init__(self,
                 base_dir='../../data/Fundus',
                 phase='train',
                 splitid=2,
                 domain=[1,2,3,4],
                 weak_transform=None,
                 strong_tranform=None,
                 normal_toTensor=None,
                 selected_idxs=None,
                 repeat_times=1):
        """
        :param base_dir: path to VOC dataset directory
        :param split: train/val
        :param transform: transform to apply
        """
        self._base_dir = base_dir
        self.image_list = []
        self.phase = phase
        self.domain_name = {1:'DGS', 2:'RIM', 3:'REF', 4:'REF_val'}
        self.image_pool = []
        self.label_pool = []
        self.img_name_pool = []
        self.img_domain_code_pool = []
        # Domain-weighted sampling (optional)
        self.domain_weights = None  # None -> uniform sampling
        self.domain_indices = {}    # Per-domain index range in pooled lists
        self.domain_counts = {}     # Sample count per domain

        self.flags_DGS = ['gd', 'nd']
        self.flags_REF = ['g', 'n']
        self.flags_RIM = ['G', 'N', 'S']
        self.flags_REF_val = ['V']
        self.splitid = splitid
        self.domain = domain
        SEED = 1212
        random.seed(SEED)
        excluded_num = 0
        
        # Build per-domain index metadata
        current_idx = 0
        for i in self.domain:
            self._image_dir = os.path.join(self._base_dir, 'Domain'+str(i), phase, 'ROIs/image/')
            print('==> Loading {} data from: {}'.format(phase, self._image_dir))

            imagelist = glob(self._image_dir + '*.png')

            if self.splitid == i and selected_idxs is not None:
                total = list(range(len(imagelist)))
                excluded_idxs = [x for x in total if x not in selected_idxs]
                excluded_num += len(excluded_idxs)
            else:
                excluded_idxs = []
            
            for exclude_id in reversed(sorted(excluded_idxs)):
                imagelist.pop(exclude_id)
                
            # Start/end indices for this domain in image_pool
            start_idx = len(self.image_pool)
            for image_path in imagelist:
                for _ in range(repeat_times):
                    self.image_pool.append(image_path)
                    gt_path = image_path.replace('image', 'mask')
                    self.label_pool.append(gt_path)
                    self.img_domain_code_pool.append(i)

                    _img_name = image_path.split('/')[-1]
                    self.img_name_pool.append(_img_name)
            end_idx = len(self.image_pool)
            
            # Store index range and count for this domain
            self.domain_indices[i] = (start_idx, end_idx)
            self.domain_counts[i] = end_idx - start_idx

        self.weak_transform = weak_transform
        self.strong_transform = strong_tranform
        self.normal_toTensor = normal_toTensor
        
        print('-----Total number of images in {}: {:d}, Excluded: {:d}'.format(phase, len(self.image_pool), excluded_num))
        print('-----Domain counts:', self.domain_counts)

    def set_domain_weights(self, weights):
        """
        Set per-domain sampling weights.
        :param weights: dict (domain_id -> weight) or array aligned with self.domain
        """
        if isinstance(weights, dict):
            # Build weight array aligned with self.domain
            weight_arr = np.ones(len(self.domain))
            for domain_id, weight in weights.items():
                if domain_id in self.domain_counts:
                    idx = self.domain.index(domain_id)
                    weight_arr[idx] = weight
            self.domain_weights = weight_arr
        else:
            # Use array directly
            assert len(weights) == len(self.domain), "Weights length must match number of domains"
            self.domain_weights = np.array(weights)
        
        # Normalize weights
        self.domain_weights = self.domain_weights / self.domain_weights.sum() * len(self.domain)
        print(f'Updated domain weights: {dict(zip(self.domain, self.domain_weights))}')

    def get_weighted_indices(self, size):
        """
        Sample indices according to domain_weights.
        :param size: number of indices to draw
        :return: list of indices into image_pool
        """
        if self.domain_weights is None:
            return random.sample(range(len(self.image_pool)), size)
        
        # Target count per domain
        domain_probs = self.domain_weights / self.domain_weights.sum()
        domain_sample_counts = np.round(domain_probs * size).astype(int)
        
        diff = size - domain_sample_counts.sum()
        if diff > 0:
            domain_sample_counts[np.argmax(domain_probs)] += diff
        elif diff < 0:
            domain_sample_counts[np.argmin(domain_probs)] -= diff
        
        sampled_indices = []
        for domain_id, count in zip(self.domain, domain_sample_counts):
            if count <= 0:
                continue
            start, end = self.domain_indices[domain_id]
            indices = random.sample(range(start, end), min(count, end - start))
            sampled_indices.extend(indices)
      
        if len(sampled_indices) < size:
            additional = size - len(sampled_indices)
            extra_indices = random.sample(range(len(self.image_pool)), additional)
            sampled_indices.extend(extra_indices)
        
        return sampled_indices

    def __len__(self):
        return len(self.image_pool)
        
    def __getitem__(self, index):
        if isinstance(index, tuple) and len(index) == 2:
            domain_id, sub_idx = index
            start, end = self.domain_indices[domain_id]
            index = start + sub_idx

        if self.phase != 'test':
            _img = Image.open(self.image_pool[index]).convert('RGB').resize((256, 256), Image.LANCZOS)
            _target = Image.open(self.label_pool[index])
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            _target = _target.resize((256, 256), Image.NEAREST)
            anco_sample = {
                'image': _img, 
                'label': _target, 
                'img_name': self.img_name_pool[index], 
                'dc': self.img_domain_code_pool[index]
            }
            if self.weak_transform is not None:
                anco_sample = self.weak_transform(anco_sample)
            if self.strong_transform is not None:
                anco_sample['strong_aug'] = self.strong_transform(anco_sample['image'])
            anco_sample = self.normal_toTensor(anco_sample)
        else:
            _img = Image.open(self.image_pool[index]).convert('RGB').resize((256, 256), Image.LANCZOS)
            _target = Image.open(self.label_pool[index])
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            _target = _target.resize((256, 256), Image.NEAREST)
            anco_sample = {
                'image': _img, 
                'label': _target, 
                'img_name': self.img_name_pool[index], 
                'dc': self.img_domain_code_pool[index]
            }
            anco_sample = self.normal_toTensor(anco_sample)
        return anco_sample

    def __str__(self):
        return 'Fundus(phase=' + self.phase+str(self.splitid) + ')'


class ProstateSegmentation_A(Dataset):
    """
    Prostate segmentation dataset
    including 6 domain dataset
    one for test others for training
    """

    def __init__(
        self,
        base_dir='../../data/ProstateSlice',
        phase='train',
        splitid=2,
        domain=[1, 2, 3, 4, 5, 6],
        weak_transform=None,
        strong_tranform=None,
        normal_toTensor=None,
        selected_idxs=None,
        samples_per_extra_domain=5  
    ):
        self._base_dir = base_dir
        self.image_pool = []
        self.label_pool = []
        self.img_name_pool = []
        self.img_domain_code_pool = []
        
        self.phase = phase
        self.domain_name = {1:'BIDMC', 2:'BMC', 3:'HK', 4:'I2CVB', 5:'RUNMC', 6:'UCL'}
        self.splitid = splitid
        self.domain = domain
        
        random.seed(1212)

        excluded_num = 0
        domain_imgs = {}
        
        for current_domain in self.domain:
            self._image_dir = os.path.join(self._base_dir, self.domain_name[current_domain], phase, 'image/')
            imagelist = glob(self._image_dir + '*.png')
            imagelist.sort()  # Keep the sorting for consistency with original
            
            if self.splitid == current_domain and selected_idxs is not None:
                total = list(range(len(imagelist)))
                excluded_idxs = [x for x in total if x not in selected_idxs]
                excluded_num += len(excluded_idxs)
            else:
                excluded_idxs = []
                
            for exclude_id in reversed(sorted(excluded_idxs)):
                imagelist.pop(exclude_id)
                
            domain_imgs[current_domain] = imagelist  

            if current_domain == self.splitid:
                n_samples = 20  
                selected_images = random.sample(imagelist, min(n_samples, len(imagelist)))
                
                for image_path in selected_images:
                    self._add_image_to_pool(image_path, current_domain)

        for extra_domain in self.domain:
            if extra_domain != self.splitid and extra_domain in domain_imgs:
                imagelist = domain_imgs[extra_domain]
                selected_images = random.sample(imagelist, min(samples_per_extra_domain, len(imagelist)))
                
                for image_path in selected_images:
                    self._add_image_to_pool(image_path, extra_domain)

        self.weak_transform = weak_transform
        self.strong_transform = strong_tranform
        self.normal_toTensor = normal_toTensor
        print(f'Total loaded: {len(self.image_pool)} (splitid={self.splitid} - 20 + extra={samples_per_extra_domain}*{len(domain)-1})')


    def __len__(self):
        return len(self.image_pool)
        
    def __getitem__(self, index):
        if self.phase != 'test':
            _img = Image.open(self.image_pool[index])
            _target = Image.open(self.label_pool[index])
            if _img.mode is 'RGB':
                _img = _img.convert('L')
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            anco_sample = {'image': _img, 'label': _target, 'img_name':self.img_name_pool[index], 'dc': self.img_domain_code_pool[index]}
            if self.weak_transform is not None:
                anco_sample = self.weak_transform(anco_sample)
            if self.strong_transform is not None:
                anco_sample['strong_aug'] = self.strong_transform(anco_sample['image'])
            anco_sample = self.normal_toTensor(anco_sample)
        else:
            _img = Image.open(self.image_pool[index])
            _target = Image.open(self.label_pool[index])
            if _img.mode is 'RGB':
                _img = _img.convert('L')
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            anco_sample = {'image': _img, 'label': _target, 'img_name':self.img_name_pool[index], 'dc': self.img_domain_code_pool[index]}
            anco_sample = self.normal_toTensor(anco_sample)
        return anco_sample

    def _add_image_to_pool(self, image_path, domain_id):
        """Helper method: add image to pool"""
        self.image_pool.append(image_path)
        self.label_pool.append(image_path.replace('image', 'mask'))
        _img_name = image_path.split('/')[-1]
        self.img_name_pool.append(f"{self.domain_name[domain_id]}_{_img_name}")
        self.img_domain_code_pool.append(domain_id)

    def __str__(self):
        return 'Prostate_A(phase=' + self.phase+str(self.splitid) + ')'


class FundusSegmentation_A_Raw(Dataset):
    """
    Fundus segmentation dataset based on FundusSegmentation_A
    Additional raw data without any augmentation for training
    """

    def __init__(
        self,
        base_dir='../../data/Fundus',
        phase='train',
        splitid=2,
        domain=[1, 2, 3, 4],
        weak_transform=None,
        strong_tranform=None,
        normal_toTensor=None,
        selected_idxs=None,
        samples_per_extra_domain=5  
    ):
        self._base_dir = base_dir
        self.image_pool = []
        self.label_pool = []
        self.img_name_pool = []
        self.img_domain_code_pool = []
        
        self.phase = phase
        self.domain_name = {1:'DGS', 2:'RIM', 3:'REF', 4:'REF_val'}
        self.splitid = splitid
        self.domain = domain
        
        random.seed(1212)

        excluded_num = 0
        domain_imgs = {}
        
        for current_domain in self.domain:
            self._image_dir = os.path.join(self._base_dir, f'Domain{current_domain}', phase, 'ROIs/image/')
            imagelist = glob(self._image_dir + '*.png')
            
            if self.splitid == current_domain and selected_idxs is not None:
                total = list(range(len(imagelist)))
                excluded_idxs = [x for x in total if x not in selected_idxs]
                excluded_num += len(excluded_idxs)
            else:
                excluded_idxs = []
                
            for exclude_id in reversed(sorted(excluded_idxs)):
                imagelist.pop(exclude_id)
                
            domain_imgs[current_domain] = imagelist  

            if current_domain == self.splitid:
                n_samples = 20  
                selected_images = random.sample(imagelist, min(n_samples, len(imagelist)))
                
                for image_path in selected_images:
                    self._add_image_to_pool(image_path, current_domain)

        for extra_domain in self.domain:
            if extra_domain != self.splitid and extra_domain in domain_imgs:
                imagelist = domain_imgs[extra_domain]
                selected_images = random.sample(imagelist, min(samples_per_extra_domain, len(imagelist)))
                
                for image_path in selected_images:
                    self._add_image_to_pool(image_path, extra_domain)

        self.weak_transform = weak_transform
        self.strong_transform = strong_tranform
        self.normal_toTensor = normal_toTensor
        print(f'Total loaded: {len(self.image_pool)} (splitid={self.splitid} - 20 + extra={samples_per_extra_domain}*3)')


    def __len__(self):
        return len(self.image_pool)
        
    def __getitem__(self, index):
        if self.phase != 'test':
            # Train: load image and label
            _img = Image.open(self.image_pool[index]).convert('RGB').resize((256, 256), Image.LANCZOS)
            _target = Image.open(self.label_pool[index])
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            _target = _target.resize((256, 256), Image.NEAREST)
            
            # Sample dict before augmentation
            anco_sample = {
                'image': _img, 
                'label': _target, 
                'img_name': self.img_name_pool[index], 
                'dc': self.img_domain_code_pool[index]
            }
            
            # Keep un-augmented copies for style / raw branch
            raw_img = _img.copy()
            raw_target = _target.copy()
            
            # Weak augmentation
            if self.weak_transform is not None:
                anco_sample = self.weak_transform(anco_sample)
            
            # Strong augmentation
            if self.strong_transform is not None:
                anco_sample['strong_aug'] = self.strong_transform(anco_sample['image'])
            
            # Normalize and to tensor
            anco_sample = self.normal_toTensor(anco_sample)
            
            # Tensor version of raw (no aug)
            raw_sample = {
                'image': raw_img,
                'label': raw_target,
                'img_name': self.img_name_pool[index],
                'dc': self.img_domain_code_pool[index]
            }
            raw_sample = self.normal_toTensor(raw_sample)
            
            anco_sample['raw_image'] = raw_sample['image']
            anco_sample['raw_label'] = raw_sample['label']
            
        else:
            # Test: original behavior
            _img = Image.open(self.image_pool[index]).convert('RGB').resize((256, 256), Image.LANCZOS)
            _target = Image.open(self.label_pool[index])
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            _target = _target.resize((256, 256), Image.NEAREST)
            anco_sample = {
                'image': _img, 
                'label': _target, 
                'img_name': self.img_name_pool[index], 
                'dc': self.img_domain_code_pool[index]
            }
            anco_sample = self.normal_toTensor(anco_sample)
            
        return anco_sample

    def _add_image_to_pool(self, image_path, domain_id):
        """Helper: append one image path and metadata to internal pools."""
        self.image_pool.append(image_path)
        self.label_pool.append(image_path.replace('image', 'mask'))
        self.img_name_pool.append(image_path.split('/')[-1])
        self.img_domain_code_pool.append(domain_id)

    def __str__(self):
        return 'Fundus_A_Raw(phase=' + self.phase+str(self.splitid) + ')'


class ProstateSegmentation_A_Raw(Dataset):
    """
    Prostate segmentation dataset based on ProstateSegmentation_A
    Additional raw data without any augmentation for training
    """

    def __init__(
        self,
        base_dir='../../data/ProstateSlice',
        phase='train',
        splitid=2,
        domain=[1, 2, 3, 4, 5, 6],
        weak_transform=None,
        strong_tranform=None,
        normal_toTensor=None,
        selected_idxs=None,
        samples_per_extra_domain=5  
    ):
        self._base_dir = base_dir
        self.image_pool = []
        self.label_pool = []
        self.img_name_pool = []
        self.img_domain_code_pool = []
        
        self.phase = phase
        self.domain_name = {1:'BIDMC', 2:'BMC', 3:'HK', 4:'I2CVB', 5:'RUNMC', 6:'UCL'}
        self.splitid = splitid
        self.domain = domain
        
        random.seed(1212)

        excluded_num = 0
        domain_imgs = {}
        
        for current_domain in self.domain:
            self._image_dir = os.path.join(self._base_dir, self.domain_name[current_domain], phase, 'image/')
            imagelist = glob(self._image_dir + '*.png')
            imagelist.sort()  # Keep the sorting for consistency with original
            
            if self.splitid == current_domain and selected_idxs is not None:
                total = list(range(len(imagelist)))
                excluded_idxs = [x for x in total if x not in selected_idxs]
                excluded_num += len(excluded_idxs)
            else:
                excluded_idxs = []
                
            for exclude_id in reversed(sorted(excluded_idxs)):
                imagelist.pop(exclude_id)
                
            domain_imgs[current_domain] = imagelist  

            if current_domain == self.splitid:
                n_samples = 20  
                selected_images = random.sample(imagelist, min(n_samples, len(imagelist)))
                
                for image_path in selected_images:
                    self._add_image_to_pool(image_path, current_domain)

        for extra_domain in self.domain:
            if extra_domain != self.splitid and extra_domain in domain_imgs:
                imagelist = domain_imgs[extra_domain]
                selected_images = random.sample(imagelist, min(samples_per_extra_domain, len(imagelist)))
                
                for image_path in selected_images:
                    self._add_image_to_pool(image_path, extra_domain)

        self.weak_transform = weak_transform
        self.strong_transform = strong_tranform
        self.normal_toTensor = normal_toTensor
        print(f'Total loaded: {len(self.image_pool)} (splitid={self.splitid} - 20 + extra={samples_per_extra_domain}*{len(domain)-1})')

    def __len__(self):
        return len(self.image_pool)
        
    def __getitem__(self, index):
        if self.phase != 'test':
            # Train: load image and label
            _img = Image.open(self.image_pool[index])
            _target = Image.open(self.label_pool[index])
            if _img.mode is 'RGB':
                _img = _img.convert('L')
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            
            anco_sample = {
                'image': _img, 
                'label': _target, 
                'img_name': self.img_name_pool[index], 
                'dc': self.img_domain_code_pool[index]
            }
            
            raw_img = _img.copy()
            raw_target = _target.copy()
            
            if self.weak_transform is not None:
                anco_sample = self.weak_transform(anco_sample)
            
            if self.strong_transform is not None:
                anco_sample['strong_aug'] = self.strong_transform(anco_sample['image'])
            
            anco_sample = self.normal_toTensor(anco_sample)
            
            raw_sample = {
                'image': raw_img,
                'label': raw_target,
                'img_name': self.img_name_pool[index],
                'dc': self.img_domain_code_pool[index]
            }
            raw_sample = self.normal_toTensor(raw_sample)
            
            anco_sample['raw_image'] = raw_sample['image']
            anco_sample['raw_label'] = raw_sample['label']
            
        else:
            # Test: original behavior
            _img = Image.open(self.image_pool[index])
            _target = Image.open(self.label_pool[index])
            if _img.mode is 'RGB':
                _img = _img.convert('L')
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            anco_sample = {
                'image': _img, 
                'label': _target, 
                'img_name': self.img_name_pool[index], 
                'dc': self.img_domain_code_pool[index]
            }
            anco_sample = self.normal_toTensor(anco_sample)
            
        return anco_sample

    def _add_image_to_pool(self, image_path, domain_id):
        """Helper method: add image to pool"""
        self.image_pool.append(image_path)
        self.label_pool.append(image_path.replace('image', 'mask'))
        _img_name = image_path.split('/')[-1]
        self.img_name_pool.append(f"{self.domain_name[domain_id]}_{_img_name}")
        self.img_domain_code_pool.append(domain_id)

    def __str__(self):
        return 'Prostate_A_Raw(phase=' + self.phase+str(self.splitid) + ')'
