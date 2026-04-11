import argparse
import logging
import os
import random
import shutil
import sys
from typing import Iterable

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.nn.functional as F
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from networks.unet_model import UNet
from networks.unet_model import UNetWithStyleRouter
from networks.unet_model import UNet_AT
from networks.unet_model import UNet_EH
from networks.unet_model import BinaryGateGumbel
from dataloaders.dataloader import FundusSegmentation, FundusSegmentation_A_Raw, ProstateSegmentation, ProstateSegmentation_A_Raw, MNMSSegmentation
import dataloaders.utils as ul
import dataloaders.custom_transforms as tr
from utils import losses, metrics, ramps, util
from torch.amp import autocast, GradScaler
import contextlib
import matplotlib.pyplot as plt 

from torch.autograd import Variable

from torch.optim.lr_scheduler import LambdaLR
import math

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='prostate', choices=['fundus', 'prostate'])
parser.add_argument("--save_name", type=str, default="debug", help="experiment_name")
parser.add_argument("--overwrite", action='store_true')
parser.add_argument("--model", type=str, default="unet", help="model_name")
parser.add_argument("--max_iterations", type=int, default=30000, help="maximum epoch number to train")
parser.add_argument('--num_eval_iter', type=int, default=500)
parser.add_argument("--deterministic", type=int, default=1, help="whether use deterministic training")
parser.add_argument("--base_lr", type=float, default=0.03, help="segmentation network learning rate")
parser.add_argument("--seed", type=int, default=1337, help="random seed")
parser.add_argument("--gpu", type=str, default='0')
parser.add_argument('--load',action='store_true')
parser.add_argument('--load_path',type=str,default='../model/lb1_ratio0.2/iter_6000.pth')
parser.add_argument("--threshold", type=float, default=0.95, help="confidence threshold for using pseudo-labels",)

parser.add_argument('--amp', type=int, default=1, help='use mixed precision training or not')

parser.add_argument("--label_bs", type=int, default=4, help="labeled_batch_size per gpu")
parser.add_argument("--unlabel_bs", type=int, default=4)
parser.add_argument("--test_bs", type=int, default=1)
parser.add_argument('--domain_num', type=int, default=6)
parser.add_argument('--lb_domain', type=int, default=1)
parser.add_argument('--lb_num', type=int, default=40)
# costs
parser.add_argument("--ema_decay", type=float, default=0.99, help="ema_decay")
parser.add_argument("--consistency_type", type=str, default="mse", help="consistency_type")
parser.add_argument("--consistency", type=float, default=1.0, help="consistency")
parser.add_argument("--consistency_rampup", type=float, default=200.0, help="consistency_rampup")

parser.add_argument('--depth', type=int, default=28)
parser.add_argument('--widen_factor', type=int, default=2)
parser.add_argument('--leaky_slope', type=float, default=0.1)
parser.add_argument('--bn_momentum', type=float, default=0.1)
parser.add_argument('--dropout', type=float, default=0.0)

parser.add_argument("--cutmix_prob", default=1.0, type=float)
parser.add_argument("--LB", default=0.01, type=float)

args = parser.parse_args()


def get_current_consistency_weight(epoch):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)


def update_ema_variables(model, ema_model, alpha, global_step):
    # teacher network: ema_model
    # student network: model
    # Use the true average until the exponential average is more correct
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)

def cycle(iterable: Iterable):
    """Make an iterator returning elements from the iterable.

    .. note::
        **DO NOT** use `itertools.cycle` on `DataLoader(shuffle=True)`.\n
        Because `itertools.cycle` saves a copy of each element, batches are shuffled only at the first epoch. \n
        See https://docs.python.org/3/library/itertools.html#itertools.cycle for more details.
    """
    while True:
        for x in iterable:
            yield x

def get_SGD(net, name='SGD', lr=0.1, momentum=0.9, \
                  weight_decay=5e-4, nesterov=True, bn_wd_skip=True):
    '''
    return optimizer (name) in torch.optim.
    If bn_wd_skip, the optimizer does not apply
    weight decay regularization on parameters in batch normalization.
    '''
    optim = getattr(torch.optim, name)
    
    decay = []
    no_decay = []
    for name, param in net.named_parameters():
        if ('bn' in name) and bn_wd_skip:
            no_decay.append(param)
        else:
            decay.append(param)
    
    per_param_args = [{'params': decay},
                      {'params': no_decay, 'weight_decay': 0.0}]
    
    optimizer = optim(per_param_args, lr=lr,
                    momentum=momentum, weight_decay=weight_decay, nesterov=nesterov)
    return optimizer
        
        
def get_cosine_schedule_with_warmup(optimizer,
                                    num_training_steps,
                                    num_cycles=7./16.,
                                    num_warmup_steps=0,
                                    last_epoch=-1):
    '''
    Get cosine scheduler (LambdaLR).
    if warmup is needed, set num_warmup_steps (int) > 0.
    '''
    
    def _lr_lambda(current_step):
        '''
        _lr_lambda returns a multiplicative factor given an interger parameter epochs.
        Decaying criteria: last_epoch
        '''
        
        if current_step < num_warmup_steps:
            _lr = float(current_step) / float(max(1, num_warmup_steps))
        else:
            num_cos_steps = float(current_step - num_warmup_steps)
            num_cos_steps = num_cos_steps / float(max(1, num_training_steps - num_warmup_steps))
            _lr = max(0.0, math.cos(math.pi * num_cycles * num_cos_steps))
        return _lr
    
    return LambdaLR(optimizer, _lr_lambda, last_epoch)

def extract_amp_spectrum(img_np):
    # trg_img is of dimention CxHxW (C = 3 for RGB image and 1 for slice)
    
    fft = np.fft.fft2( img_np, axes=(-2, -1) )
    amp_np, pha_np = np.abs(fft), np.angle(fft)

    return amp_np

def low_freq_mutate_np( amp_src, amp_trg, L=0.1, degree=1 ):
    a_src = np.fft.fftshift( amp_src, axes=(-2, -1) )
    a_trg = np.fft.fftshift( amp_trg, axes=(-2, -1) )

    _, h, w = a_src.shape
    b = (  np.floor(np.amin((h,w))*L)  ).astype(int)
    c_h = np.floor(h/2.0).astype(int)
    c_w = np.floor(w/2.0).astype(int)
    # print (b)
    h1 = c_h-b
    h2 = c_h+b+1
    w1 = c_w-b
    w2 = c_w+b+1

    # ratio = random.randint(1,10)/10
    ratio = random.uniform(0, degree)

    a_src[:,h1:h2,w1:w2] = a_src[:,h1:h2,w1:w2] * (1-ratio) + a_trg[:,h1:h2,w1:w2] * ratio
    a_src = np.fft.ifftshift( a_src, axes=(-2, -1) )
    return a_src

def source_to_target_freq( src_img, amp_trg, L=0.1, degree=1 ):
    # exchange magnitude
    # input: src_img, trg_img
    src_img = src_img #.transpose((2, 0, 1))
    src_img_np = src_img #.cpu().numpy()
    fft_src_np = np.fft.fft2( src_img_np, axes=(-2, -1) )

    # extract amplitude and phase of both ffts
    amp_src, pha_src = np.abs(fft_src_np), np.angle(fft_src_np)

    # mutate the amplitude part of source with target
    amp_src_ = low_freq_mutate_np( amp_src, amp_trg, L=L, degree=degree)

    # mutated fft of source
    fft_src_ = amp_src_ * np.exp( 1j * pha_src )

    # get the mutated image
    src_in_trg = np.fft.ifft2( fft_src_, axes=(-2, -1) )
    src_in_trg = np.real(src_in_trg)

    return src_in_trg #.transpose(1, 2, 0)

import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

def bilateral_filter(image, d=9, sigma_color=75, sigma_space=75):
    """
    PyTorch implementation of bilateral filtering for 4D tensors.
    Args:
        image: Input tensor of shape (B, C, H, W).
        d: Diameter of the pixel neighborhood.
        sigma_color: Sigma for intensity difference.
        sigma_space: Sigma for spatial distance.
    Returns:
        Filtered tensor of the same shape as input.
    """
    if not isinstance(image, torch.Tensor):
        raise TypeError("Input must be a PyTorch tensor.")

    # Get the device of the input tensor
    device = image.device

    B, C, H, W = image.shape

    # Pad the image to handle borders
    half_d = d // 2
    padded_image = F.pad(image, (half_d, half_d, half_d, half_d), mode='reflect')

    # Create space kernel
    space_kernel = torch.zeros((d, d), device=device)
    for i in range(-half_d, half_d + 1):
        for j in range(-half_d, half_d + 1):
            # Convert the result to a tensor before passing to torch.exp
            space_kernel[i + half_d, j + half_d] = torch.exp(torch.tensor(-(i**2 + j**2) / (2 * sigma_space**2), device=device))

    # Initialize result tensor
    result = torch.zeros_like(image, device=device)

    # Apply bilateral filter to each batch and channel
    for b in range(B):
        for c in range(C):
            for y in range(H):
                for x in range(W):
                    # Extract the region
                    region = padded_image[b, c, y:y + d, x:x + d]

                    # Compute value difference kernel
                    value_diff = torch.abs(region - image[b, c, y, x])
                    value_kernel = torch.exp(-value_diff**2 / (2 * sigma_color**2))

                    # Compute total weight
                    total_weight = space_kernel * value_kernel
                    total_weight_sum = torch.sum(total_weight)

                    if total_weight_sum > 1e-5:
                        result[b, c, y, x] = torch.sum(region * total_weight) / total_weight_sum

    return result



class Smoothing(nn.Module):
    def __init__(self):
        super(Smoothing, self).__init__()

    def compute_kernels(self, sigma=1, chennels=1):
        size_denom = 5.
        sigma = int(sigma * size_denom)
        kernel_size = sigma
        mgrid = torch.arange(kernel_size, dtype=torch.float32)
        mean = (kernel_size - 1.) / 2.
        mgrid = mgrid - mean
        mgrid = mgrid * size_denom
        kernel = 1. / (sigma * math.sqrt(2. * math.pi)) * \
                 torch.exp(-(((mgrid - 0.) / (sigma)) ** 2) * 0.5)

        # Make sure sum of values in gaussian kernel equals 1.
        kernel = kernel / torch.sum(kernel)

        # Reshape to depthwise convolutional weight
        kernelx = kernel.view(1, 1, int(kernel_size), 1).repeat(chennels, 1, 1, 1)
        kernely = kernel.view(1, 1, 1, int(kernel_size)).repeat(chennels, 1, 1, 1)

        return kernelx.cuda(), kernely.cuda(), kernel_size

    def forward(self, input, sigma):
        if sigma > 0:
            channels = input.size(1)
            kx, ky, kernel_size = self.compute_kernels(sigma=sigma, chennels=channels)

            # padd the input
            padd0 = int(kernel_size // 2)
            evenorodd = int(1 - kernel_size % 2)
            # self.pad = torch.nn.ConstantPad2d((padd0 - evenorodd, padd0, padd0 - evenorodd, padd0), 0.)

            input = F.pad(input, (padd0 - evenorodd, padd0, padd0 - evenorodd, padd0), 'constant', 0.)
            input = F.conv2d(input, weight=kx, groups=channels)
            input = F.conv2d(input, weight=ky, groups=channels)
        return input
    
smoother = Smoothing().cuda()

if args.dataset == 'fundus':
    part = ['cup', 'disc']
    input_dim = 16
    dataset = FundusSegmentation_A_Raw
elif args.dataset == 'prostate':
    part = ['base']
    input_dim = 8
    dataset = ProstateSegmentation_A_Raw
n_part = len(part)
dice_calcu = {'fundus':metrics.dice_coeff_2label, 'prostate':metrics.dice_coeff}
stu_all_dices = [1, 1, 1, 1, 1, 1, 1, 1]
ema_all_dices = [1, 1, 1, 1, 1, 1, 1, 1]

class DomainAdaptiveContrastiveLoss(nn.Module):
    def __init__(self, temp=0.1, fg_weight=1.0, bg_weight=0.5, max_samples=256):
        super().__init__()
        self.temp = temp
        self.fg_weight = fg_weight
        self.bg_weight = bg_weight
        self.max_samples = max_samples  

    def _masked_contrast(self, src_feat, tgt_feat, mask):
        B, C, H, W = src_feat.shape
        
        src_flat = src_feat.view(B, C, -1).permute(0, 2, 1)  
        tgt_flat = tgt_feat.view(B, C, -1).permute(0, 2, 1)
        mask_flat = mask.view(B, -1) > 0.5

        src_sampled = self._batch_aware_sampling(src_flat, mask_flat)
        tgt_sampled = self._batch_aware_sampling(tgt_flat, mask_flat)

        total_loss = 0
        for b in range(B):
            src_norm = F.normalize(src_sampled[b], p=2, dim=-1)
            tgt_norm = F.normalize(tgt_sampled[b], p=2, dim=-1)

            sim = torch.mm(src_norm, tgt_norm.T) / self.temp
            
            labels = torch.arange(src_norm.size(0)).to(src_norm.device)
            total_loss += F.cross_entropy(sim, labels)

            del src_norm, tgt_norm, sim
        torch.cuda.empty_cache()
        
        return total_loss / B

    def _batch_aware_sampling(self, feat, mask):
        B, N, C = feat.shape
        sampled_list = []
        
        for b in range(B):
            attn = torch.sigmoid(feat[b].mean(-1)) * mask[b].float()
            valid = mask[b].sum().item()
            topk = max(1, int(valid * 0.2))

            topk = min(topk, self.max_samples)
            
            if valid == 0:
                sampled = feat[b][0:1].detach()
            else:
                valid_idx = mask[b].nonzero().squeeze()
                weights = attn[valid_idx].clamp(min=1e-8)  
                weights /= weights.sum()
                
                if len(valid_idx) > topk:
                    selected = torch.multinomial(weights, topk)
                else:
                    selected = slice(None)  
                
                sampled = feat[b][valid_idx[selected]]
            
            sampled_list.append(sampled)

        padded = torch.stack([
            F.pad(s, (0,0,0,self.max_samples-s.size(0)), value=0) 
            if s.size(0) < self.max_samples 
            else s[:self.max_samples]
            for s in sampled_list
        ])
        return padded  

    def forward(self, src_feat, tgt_feat, src_mask, tgt_mask):
        src_fg = src_feat * src_mask
        src_bg = src_feat * (1 - src_mask)
        tgt_fg = tgt_feat * tgt_mask
        tgt_bg = tgt_feat * (1 - tgt_mask)

        fg_loss = self._masked_contrast(src_fg, tgt_fg, tgt_mask)
        bg_loss = self._masked_contrast(src_bg, tgt_bg, 1 - tgt_mask)
        
        return self.fg_weight * fg_loss + self.bg_weight * bg_loss

def feature_similarity_mask_update(img_mask, model, a_x_w, b_x_w, confidence_mask, threshold):
    """
    Mask update driven by multi-scale feature similarity between two inputs.
    """
    model.eval()
    
    with torch.no_grad():
        # Encoder intermediate features
        x1_a = model.inc(a_x_w)
        x2_a = model.down1(x1_a)
        x3_a = model.down2(x2_a)
        x4_a = model.down3(x3_a)
        
        x1_b = model.inc(b_x_w)
        x2_b = model.down1(x1_b)
        x3_b = model.down2(x2_b)
        x4_b = model.down3(x3_b)
        
        # Multi-scale feature similarity
        similarity_maps = []
        for feat_a, feat_b in [(x1_a, x1_b), (x2_a, x2_b), (x3_a, x3_b), (x4_a, x4_b)]:
            # Cosine similarity per spatial location
            feat_a_norm = F.normalize(feat_a, p=2, dim=1)
            feat_b_norm = F.normalize(feat_b, p=2, dim=1)
            similarity = F.cosine_similarity(feat_a_norm, feat_b_norm, dim=1)
            similarity = similarity.unsqueeze(1)  # Add channel dim
            similarity_maps.append(similarity)
        
        # Fuse multi-scale similarities
        # Upsample to common spatial size
        target_size = img_mask.shape[-2:]
        similarity_fused = torch.zeros_like(img_mask)
        
        for i, sim in enumerate(similarity_maps):
            sim_resized = F.interpolate(sim, size=target_size, mode='bilinear', align_corners=False)
            similarity_fused += sim_resized / len(similarity_maps)
        
        # Update mask from similarity: low similarity -> higher mask (target fg);
        # high similarity -> lower mask (source bg).
        mask_update = (1 - similarity_fused) - 0.5  # Center around zero
        
        learning_rate = 0.005
        img_mask = img_mask + learning_rate * mask_update
        img_mask = torch.clamp(img_mask, 0, 1)
        
        # Update confidence mask
        confidence_mask = torch.max(confidence_mask, similarity_fused)
    
    return img_mask, confidence_mask, threshold

def Mask_Update(img_mask, model, a_dataloader, b_dataloader, confidence_mask, threshold):
    """
    One mask-update step using feature-similarity logic above.
    """
    # Fetch one batch from each stream
    a_sample = next(a_dataloader)
    b_sample = next(b_dataloader)

    a_x_w, a_y = a_sample['image'], a_sample['label']
    b_x_w, b_y = b_sample['image'], b_sample['label']
    a_x_w, a_y, b_x_w, b_y = a_x_w.cuda(), a_y.cuda(), b_x_w.cuda(), b_y.cuda()

    # Apply feature-similarity mask update
    img_mask, confidence_mask, threshold = feature_similarity_mask_update(
        img_mask, model, a_x_w, b_x_w, confidence_mask, threshold
    )

    # Drop references and free GPU cache
    variables_to_clear = ['a_x_w', 'a_y', 'b_x_w', 'b_y']
    for var in variables_to_clear:
        if var in locals():
            del locals()[var]
    torch.cuda.empty_cache()

    return img_mask, confidence_mask, threshold


def train_Mask(args, img_mask, model, a_dataloader, b_dataloader, snapshot_path):
    writer = SummaryWriter(snapshot_path + '/log')
    if args.dataset == 'fundus':
        patch_size = 256
    if args.dataset == 'prostate':
        patch_size = 384
    max_epochs = 10
    threshold = 0.9
    for epoch in range(max_epochs):
        confidence_mask = torch.zeros((4, 1, patch_size, patch_size))
        confidence_mask = confidence_mask.cuda()
        model.train()

        progress_bar = tqdm(range(args.num_eval_iter), desc=f'Epoch {epoch+1}/{max_epochs}')

        for step in progress_bar:
            img_mask,  confidence_mask, threshold = Mask_Update(img_mask, model, a_dataloader, b_dataloader, confidence_mask, threshold)
            
            conf_mean = confidence_mask.mean(1).mean(1).mean(1).mean(0).item()
            frozen_ratio = (confidence_mask >= 1.0).float().mean().item()

            progress_bar.set_postfix({
                'confidence_mean': f"{conf_mean:.4f}",
                'threshold': f"{threshold:.4f}",
                'frozen ratio': f"{frozen_ratio:.2%}"
            })
            global_step = epoch * args.num_eval_iter + step
            
            writer.add_scalar('mask/confidence_mean', conf_mean, global_step)
            writer.add_scalar('mask/threshold', threshold, global_step)
            writer.add_scalar('mask/frozen_ratio', frozen_ratio, global_step)

            if conf_mean > 0.8:
                threshold = min(threshold + 0.01, 0.95)

            if conf_mean >= 0.99:
                break
        if conf_mean >= 0.99:
            break
    return img_mask

def obtain_gaussian_mask(
    img_size, 
    p=0.5, 
    sigma_min=0.1,  
    sigma_max=0.3,
    radius_ratio_min=0.1,  
    radius_ratio_max=0.2,
    edge_width=3,  
):
    mask = torch.zeros(img_size, img_size).cuda()
    if random.random() > p:
        return mask
   
    radius = random.uniform(radius_ratio_min, radius_ratio_max) * img_size
    sigma = random.uniform(sigma_min, sigma_max) * edge_width 
    
    center_x = random.uniform(0.3, 0.7) * img_size
    center_y = random.uniform(0.3, 0.7) * img_size

    y, x = torch.meshgrid(torch.arange(img_size), torch.arange(img_size))
    x, y = x.cuda().float(), y.cuda().float()
    dist = torch.sqrt((x - center_x)**2 + (y - center_y)**2)

    mask = torch.where(
        dist <= radius, 
        1.0,  
        torch.where(
            dist <= (radius + edge_width), 
            torch.exp(-((dist - radius)**2) / (2 * sigma**2)),  
            0.0 
        )
    )
    return mask

def obtain_cutmix_box(img_size, p=0.5, size_min=0.1, size_max=0.4, ratio_1=0.3, ratio_2=1/0.3):
    mask = torch.zeros(img_size, img_size).cuda()
    if random.random() > p:
        return mask

    size = np.random.uniform(size_min, size_max) * img_size * img_size
    while True:
        ratio = np.random.uniform(ratio_1, ratio_2)
        cutmix_w = int(np.sqrt(size / ratio))
        cutmix_h = int(np.sqrt(size * ratio))
        x = np.random.randint(0, img_size)
        y = np.random.randint(0, img_size)

        if x + cutmix_w <= img_size and y + cutmix_h <= img_size:
            break

    mask[y:y + cutmix_h, x:x + cutmix_w] = 1

    return mask

@torch.no_grad()
def test(args, model, test_dataloader, epoch, writer, ema=True):
    model.eval()
    model_name = 'ema' if ema else 'stu'
    val_loss = 0.0
    val_dice = [0.0] * n_part
    domain_metrics = []
    domain_num = len(test_dataloader)
    if args.dataset == 'fundus':
        ce_loss = torch.nn.BCEWithLogitsLoss(reduction='none')
        softmax, sigmoid, multi = False, True, True
    elif args.dataset == 'prostate':
        ce_loss = CrossEntropyLoss(reduction='none')
        softmax, sigmoid, multi = True, False, False
    dice_loss = losses.DiceLossWithMask(2)
    for i in range(domain_num):
        cur_dataloader = test_dataloader[i]
        dc = -1
        domain_val_loss = 0.0
        domain_val_dice = [0.0] * n_part
        for batch_num,sample in enumerate(cur_dataloader):
            dc = sample['dc'][0].item()
            data = sample['image'].cuda()
            mask = sample['label'].cuda()
            if args.dataset == 'fundus':
                cup_mask = mask.eq(0).float()
                disc_mask = mask.le(128).float()
                mask = torch.cat((cup_mask.unsqueeze(1), disc_mask.unsqueeze(1)),dim=1)
            elif args.dataset == 'prostate':
                mask = mask.eq(0).long()
            # At test time, fall back to input if raw_image is absent
            raw_image = sample.get('raw_image', data)
            if raw_image is not data:
                raw_image = raw_image.cuda()
            output = model(data, raw_image=raw_image)
            loss_seg = ce_loss(output, mask).mean() + \
                        dice_loss(output, mask.unsqueeze(1), softmax=softmax, sigmoid=sigmoid, multi=multi)

            
            if args.dataset == 'fundus':
                dice = dice_calcu[args.dataset](np.asarray(torch.sigmoid(output.cpu()))>=0.5,mask.clone().cpu())
            elif args.dataset == 'prostate':
                dice = dice_calcu[args.dataset](np.asarray(torch.max(torch.softmax(output.cpu(),dim=1), dim=1)[1]),mask.clone().cpu())
            
            domain_val_loss += loss_seg.item()
            for i in range(len(domain_val_dice)):
                domain_val_dice[i] += dice[i]

        domain_val_loss /= len(cur_dataloader)
        val_loss += domain_val_loss
        writer.add_scalar('{}_val/domain{}/loss'.format(model_name, dc), domain_val_loss, epoch)
        for i in range(len(domain_val_dice)):
            domain_val_dice[i] /= len(cur_dataloader)
            val_dice[i] += domain_val_dice[i]
        for n, p in enumerate(part):
            writer.add_scalar('{}_val/domain{}/val_{}_dice'.format(model_name, dc, p), domain_val_dice[n], epoch)
        text = 'domain%d epoch %d : loss : %f' % (dc, epoch, domain_val_loss)
        i = 0
        for n, p in enumerate(part):
            text += ' val_%s_dice: %f' % (p, domain_val_dice[n])
            if ema:
                ema_all_dices[i] = domain_val_dice[n]
            else:
                stu_all_dices[i] = domain_val_dice[n]
            if n != n_part-1:
                text += ','
            i += 1
        logging.info(text)
        
    model.train()
    val_loss /= domain_num
    writer.add_scalar('{}_val/loss'.format(model_name), val_loss, epoch)
    for i in range(len(val_dice)):
        val_dice[i] /= domain_num
    for n, p in enumerate(part):
        writer.add_scalar('{}_val/val_{}_dice'.format(model_name, p), val_dice[n], epoch)
    text = 'epoch %d : loss : %f' % (epoch, val_loss)
    for n, p in enumerate(part):
        text += ' val_%s_dice: %f' % (p, val_dice[n])
        if n != n_part-1:
            text += ','
    logging.info(text)
    return val_dice


def train(args, snapshot_path):
    writer = SummaryWriter(snapshot_path + '/log')
    base_lr = args.base_lr

    if args.dataset == 'fundus':
        num_channels = 3      
        patch_size = 256      
        num_classes = 2       
        args.label_bs = 4     
        args.unlabel_bs = 4   
        min_v, max_v = 0.5, 1.5  
        fillcolor = 255       
        args.max_iterations = 30000  
        if args.domain_num >=4:
            args.domain_num = 4  

    elif args.dataset == 'prostate':
        num_channels = 1      
        patch_size = 384      
        num_classes = 2       
        args.label_bs = 4     
        args.unlabel_bs = 4   
        min_v, max_v = 0.1, 2  
        fillcolor = 255       
        args.max_iterations = 60000  
        if args.domain_num >= 6:
            args.domain_num = 6  

    max_iterations = args.max_iterations

    weak = transforms.Compose([
        tr.RandomScaleCrop(patch_size),        
        tr.RandomScaleRotate(fillcolor=fillcolor),  
        tr.RandomHorizontalFlip(),             
        tr.elastic_transform(),                 
    ])
    
    strong = transforms.Compose([
        tr.Brightness(min_v, max_v),           
        tr.Contrast(min_v, max_v),             
        tr.GaussianBlur(kernel_size=int(0.1 * patch_size), num_channels=num_channels),  
    ])

    normal_toTensor = transforms.Compose([
        tr.Normalize_tf(), 
        tr.ToTensor()      
    ])

    domain_num = args.domain_num
    domain = list(range(1,domain_num+1))
    if args.dataset == 'fundus':
        domain_len = [50, 99, 320, 320]
    elif args.dataset == 'prostate':
        domain_len = [225, 305, 136, 373, 338, 133]
    lb_domain = args.lb_domain
    data_num = domain_len[lb_domain-1]
    lb_num = args.lb_num
    lb_idxs = list(range(lb_num))
    unlabeled_idxs = list(range(lb_num, data_num))
    test_dataset = []
    test_dataloader = []
    lb_dataset = dataset(base_dir=train_data_path, phase='train', splitid=lb_domain, 
                                                selected_idxs = lb_idxs, weak_transform=weak, normal_toTensor=normal_toTensor, samples_per_extra_domain=7)
    ulb_dataset = dataset(base_dir=train_data_path, phase='train', splitid=lb_domain, domain=domain, 
                                                selected_idxs=unlabeled_idxs, weak_transform=weak, strong_tranform=strong,normal_toTensor=normal_toTensor)
    for i in range(1, domain_num+1):
        cur_dataset = dataset(base_dir=train_data_path, phase='test', splitid=-1, domain=[i], normal_toTensor=normal_toTensor)
        test_dataset.append(cur_dataset)
    lb_dataloader = cycle(DataLoader(lb_dataset, batch_size = args.label_bs, shuffle=True, num_workers=2, pin_memory=True, drop_last=True))
    ulb_dataloader = cycle(DataLoader(ulb_dataset, batch_size = args.unlabel_bs, shuffle=True, num_workers=2, pin_memory=True, drop_last=True))
    for i in range(0,domain_num):
        cur_dataloader = DataLoader(test_dataset[i], batch_size = args.test_bs, shuffle=False, num_workers=0, pin_memory=True)
        test_dataloader.append(cur_dataloader)

    def print_model_structure(model):
        for name, param in model.named_parameters():
            print(f"{name}:{param.shape}")

    def tensor_to_list(tensor):
        if tensor.requires_grad:
            tensor = tensor.detach()
        if tensor.is_cuda:
            tensor = tensor.cpu()

        return tensor.tolist()

    def create_model(ema=False):
        # Network definition
        if args.model == 'unet':
            model = UNetWithStyleRouter(
                n_channels=num_channels, 
                n_classes=num_classes,
                style_feature_dims=[64, 128, 256],
                bottleneck_layers=4,
                base_dilations=[1, 2, 4, 8]
            )
        if ema:
            for param in model.parameters():
                param.detach_()
        return model.cuda()

    model = create_model()
    ema_model = create_model(ema=True)

    iter_num = 0
    start_epoch = 0

    # instantiate optimizers
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    # set to train
    if args.dataset == 'fundus':
        ce_loss = torch.nn.BCEWithLogitsLoss(reduction='none')
        softmax, sigmoid, multi = False, True, True
    elif args.dataset == 'prostate':
        ce_loss = CrossEntropyLoss(reduction='none')
        softmax, sigmoid, multi = True, False, False
    dice_loss = losses.DiceLossWithMask(num_classes)

    logging.info("{} iterations per epoch".format(args.num_eval_iter))

    max_epoch = max_iterations // args.num_eval_iter
    best_dice = [0.0] * n_part
    best_dice_iter = [-1] * n_part
    best_avg_dice = 0.0
    best_avg_dice_iter = -1
    dice_of_best_avg = [0.0] * n_part
    stu_best_dice = [0.0] * n_part
    stu_best_dice_iter = [-1] *n_part
    stu_best_avg_dice = 0.0
    stu_best_avg_dice_iter = -1
    stu_dice_of_best_avg = [0.0] * n_part

    iter_num = int(iter_num)
    threshold = args.threshold
    # control_vector = [1, 1, 1, 1]

    if args.load:
        path_str = '../model/prostate/dm{}/checkpoint.pth'.format(args.lb_domain)
        start_epoch, ema_model, model, optimizer, best_avg_dice, best_avg_dice_iter, stu_best_avg_dice, stu_best_avg_dice_iter = util.load_osmancheckpoint(
            path_str, ema_model, model, optimizer
        )
        iter_num = start_epoch*args.num_eval_iter
        logging.info('Models restored from epoch {}'.format(start_epoch))


    scaler = GradScaler(device='cuda')
    amp_cm = (lambda: torch.amp.autocast(device_type='cuda')) if args.amp else contextlib.nullcontext
    
    for epoch_num in range(start_epoch, max_epoch):
        source_box = torch.stack([obtain_cutmix_box(img_size=patch_size, p=args.cutmix_prob) for i in range(4)], dim=0)
        img_mask= source_box.unsqueeze(1)
        img_mask = train_Mask(args, img_mask, model, lb_dataloader, ulb_dataloader, snapshot_path)
        label_box = img_mask
        img_box = label_box
        model.train()
        ema_model.train()

        # # MLP
        # all_dices = stu_all_dices + ema_all_dices
        # all_dices_tensor = torch.tensor(all_dices)

        # MLP.train()
        # control_vector = MLP(all_dices_tensor.float())

        # control_vector = tensor_to_list(control_vector)

        p_bar = tqdm(range(args.num_eval_iter))
        p_bar.set_description(f'No. {epoch_num+1}')
        for i_batch in range(1, args.num_eval_iter+1):
            lb_sample = next(lb_dataloader)
            ulb_sample = next(ulb_dataloader)
            lb_x_w, lb_y = lb_sample['image'], lb_sample['label']
            ulb_x_w, ulb_x_s, ulb_y = ulb_sample['image'], ulb_sample['strong_aug'], ulb_sample['label']
            lb_dc, ulb_dc = lb_sample['dc'].cuda(), ulb_sample['dc'].cuda()
            
            # Raw images for style extraction
            lb_raw_image = lb_sample['raw_image']  # Labeled batch, raw
            ulb_raw_image = ulb_sample['raw_image']  # Unlabeled batch, raw
            
            move_transx = []
            for i in range(len(lb_x_w)):
                amp_trg = extract_amp_spectrum((ulb_x_w[i].numpy()+1)*127.5)
                img_freq = source_to_target_freq(((lb_x_w[i]+1)*127.5).numpy(), amp_trg, L=args.LB, degree=iter_num/max_iterations)
                img_freq = np.clip(img_freq, 0, 255).astype(np.float32)
                move_transx.append(img_freq)
            move_transx = torch.tensor(np.array(move_transx), dtype=torch.float32)
            move_transx = move_transx/127.5 -1
            move_transx = move_transx.cuda()

            lb_x_w, lb_y, ulb_x_w, ulb_x_s, ulb_y = lb_x_w.cuda(), lb_y.cuda(), ulb_x_w.cuda(), ulb_x_s.cuda(), ulb_y.cuda()
            lb_raw_image, ulb_raw_image = lb_raw_image.cuda(), ulb_raw_image.cuda()
            if args.dataset == 'fundus':
                lb_cup_label = lb_y.eq(0).float() # == 0
                lb_disc_label = lb_y.le(128).float()  # <= 128
                lb_mask = torch.cat((lb_cup_label.unsqueeze(1), lb_disc_label.unsqueeze(1)),dim=1)
                ulb_cup_label = ulb_y.eq(0).float()
                ulb_disc_label = ulb_y.le(128).float()
                ulb_mask = torch.cat((ulb_cup_label.unsqueeze(1), ulb_disc_label.unsqueeze(1)),dim=1)
            elif args.dataset == 'prostate':
                lb_mask = lb_y.eq(0).long()
                ulb_mask = ulb_y.eq(0).long()

            with amp_cm():
                with torch.no_grad():
                    if args.dataset == 'prostate':
                        label_box = label_box.squeeze(1)
                    logits_ulb_x_w = ema_model(ulb_x_w, raw_image=ulb_raw_image)
                    ulb_x_w_ul = ulb_x_w * (1-img_box) + lb_x_w * img_box
                    logits_w_ul = ema_model(ulb_x_w_ul, raw_image=ulb_raw_image)
                    ulb_x_w_lu = lb_x_w * (1-img_box) + ulb_x_w * img_box
                    logits_w_lu = ema_model(ulb_x_w_lu, raw_image=ulb_raw_image)
                    if args.dataset == 'fundus':
                        prob = logits_ulb_x_w.sigmoid()
                        pseudo_label = prob.ge(0.5).float()
                        mask = prob.ge(threshold).float() + prob.le(1-threshold).float()
                        prob_w_ul = logits_w_ul.sigmoid()
                        pseudo_label_w_ul = prob_w_ul.ge(0.5).float()
                        mask_w_ul = prob_w_ul.ge(threshold).float() + prob_w_ul.le(1-threshold).float()
                        prob_w_lu = logits_w_lu.sigmoid()
                        pseudo_label_w_lu = prob_w_lu.ge(0.5).float()
                        mask_w_lu = prob_w_lu.ge(threshold).float() + prob_w_lu.le(1-threshold).float()
                    elif args.dataset == 'prostate':
                        prob_ulb_x_w = torch.softmax(logits_ulb_x_w, dim=1)
                        prob, pseudo_label = torch.max(prob_ulb_x_w, dim=1)
                        mask = (prob > threshold).unsqueeze(1).float()
                        prob_w_ul = torch.softmax(logits_w_ul, dim=1)
                        conf_w_ul, pseudo_label_w_ul = torch.max(prob_w_ul, dim=1)
                        mask_w_ul = (conf_w_ul > threshold).unsqueeze(1).float()
                        prob_w_lu = torch.softmax(logits_w_lu, dim=1)
                        conf_w_lu, pseudo_label_w_lu = torch.max(prob_w_lu, dim=1)
                        mask_w_lu = (conf_w_lu > threshold).unsqueeze(1).float()

                    mask_w = mask_w_ul * (1-img_box) + mask_w_lu * img_box
                    pseudo_label_w = (pseudo_label_w_ul * (1-label_box) + pseudo_label_w_lu * label_box).long()
                    if args.dataset == 'fundus':
                        pseudo_label_w = pseudo_label_w.float()
                        ensemble = (pseudo_label_w == pseudo_label).float() * mask
                    elif args.dataset == 'prostate':
                        ensemble = (pseudo_label_w == pseudo_label).unsqueeze(1).float() * mask
                    mask_w[ensemble == 0] = 0

                mask_ul, mask_lu = mask.clone(), mask.clone()
                ulb_x_s_ul = ulb_x_s * (1-img_box) + move_transx * img_box
                pseudo_label_ul = (pseudo_label * (1-label_box) + lb_mask * label_box).long()
                mask_ul[img_box.expand(mask_ul.shape) == 1] = 1
                ulb_x_s_lu = move_transx * (1-img_box) + ulb_x_s * img_box
                pseudo_label_lu = (lb_mask * (1-label_box) + pseudo_label * label_box).long()
                if args.dataset == 'fundus':
                    pseudo_label_ul = pseudo_label_ul.float()
                    pseudo_label_lu = pseudo_label_lu.float()
                mask_lu[img_box.expand(mask_lu.shape) == 0] = 1
                # outputs for model
                logits_lb_x_w = model(lb_x_w, raw_image=lb_raw_image)
                logits_ulb_x_s_ul = model(ulb_x_s_ul, raw_image=ulb_raw_image)
                logits_ulb_x_s_lu = model(ulb_x_s_lu, raw_image=ulb_raw_image)
                logits_ulb_x_s = model(ulb_x_s, raw_image=ulb_raw_image)

                sup_loss = ce_loss(logits_lb_x_w, lb_mask).mean() + \
                            dice_loss(logits_lb_x_w, lb_mask.unsqueeze(1), softmax=softmax, sigmoid=sigmoid, multi=multi)
                
                consistency_weight = get_current_consistency_weight(
                    iter_num // (args.max_iterations/args.consistency_rampup))

                unsup_loss_ul = (ce_loss(logits_ulb_x_s_ul, pseudo_label_ul) * mask_ul.squeeze(1)).mean() + \
                                dice_loss(logits_ulb_x_s_ul, pseudo_label_ul.unsqueeze(1), mask=mask_ul, softmax=softmax, sigmoid=sigmoid, multi=multi)

                unsup_loss_lu = (ce_loss(logits_ulb_x_s_lu, pseudo_label_lu) * mask_lu.squeeze(1)).mean() + \
                                dice_loss(logits_ulb_x_s_lu, pseudo_label_lu.unsqueeze(1), mask=mask_lu, softmax=softmax, sigmoid=sigmoid, multi=multi)

                unsup_loss_s = (ce_loss(logits_ulb_x_s, pseudo_label_w) * mask_w.squeeze(1)).mean() + \
                                dice_loss(logits_ulb_x_s, pseudo_label_w.unsqueeze(1), mask=mask_w, softmax=softmax, sigmoid=sigmoid, multi=multi)

                loss = sup_loss + consistency_weight * (unsup_loss_ul + unsup_loss_lu + consistency_weight * unsup_loss_s)

            optimizer.zero_grad()

            if args.amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            # update ema model
            update_ema_variables(model, ema_model, args.ema_decay, iter_num)
            # update learning rate
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            writer.add_scalar('train/mask', mask.mean(), iter_num)
            writer.add_scalar('train/lr', lr_, iter_num)
            writer.add_scalar('train/loss', loss.item(), iter_num)
            writer.add_scalar('train/sup_loss', sup_loss.item(), iter_num)
            writer.add_scalar('train/unsup_loss_ul', unsup_loss_ul.item(), iter_num)
            writer.add_scalar('train/unsup_loss_lu', unsup_loss_lu.item(), iter_num)
            writer.add_scalar('train/unsup_loss_s', unsup_loss_s.item(), iter_num)
            writer.add_scalar('train/consistency_weight', consistency_weight, iter_num)
            writer.add_scalar('train/bi_consistency_weight', consistency_weight**2, iter_num)
            if p_bar is not None:
                p_bar.update()

            if args.dataset == 'fundus':
                p_bar.set_description('iteration %d: loss:%.4f,sup_loss:%.4f, unsup_loss_ul:%f, unsup_loss_lu:%f, cons_w:%.4f,mask_ratio:%.4f' 
                                        % (iter_num, loss.item(), sup_loss.item(), unsup_loss_ul.item(), unsup_loss_lu.item(), consistency_weight, mask.mean()))
            elif args.dataset == 'prostate':
                p_bar.set_description('iteration %d : loss:%.3f, sup_loss:%.3f, unsup_loss_ul:%.3f, unsup_loss_lu:%.3f, unsup_loss_s:%.3f, cons_w:%.3f, mask_ratio:%.3f' 
                                    % (iter_num, loss.item(), sup_loss.item(), unsup_loss_ul.item(), unsup_loss_lu.item(), unsup_loss_s.item(), consistency_weight, mask.mean()))

        if p_bar is not None:
            p_bar.close()

        logging.info('test ema model')
        text = ''
        val_dice = test(args, ema_model, test_dataloader, epoch_num+1, writer)
        for n, p in enumerate(part):
            if val_dice[n] > best_dice[n]:
                best_dice[n] = val_dice[n]
                best_dice_iter[n] = iter_num
            text += 'val_%s_best_dice: %f at %d iter' % (p, best_dice[n], best_dice_iter[n])
            text += ', '
        if sum(val_dice) / len(val_dice) > best_avg_dice:
            best_avg_dice = sum(val_dice) / len(val_dice)
            best_avg_dice_iter = iter_num
            for n, p in enumerate(part):
                dice_of_best_avg[n] = val_dice[n]
        text += 'val_best_avg_dice: %f at %d iter' % (best_avg_dice, best_avg_dice_iter)
        if n_part > 1:
            for n, p in enumerate(part):
                text += ', %s_dice: %f' % (p, dice_of_best_avg[n])
        logging.info(text)
        logging.info('test stu model')
        stu_val_dice = test(args, model, test_dataloader, epoch_num+1, writer, ema=False)
        text = ''
        for n, p in enumerate(part):
            if stu_val_dice[n] > stu_best_dice[n]:
                stu_best_dice[n] = stu_val_dice[n]
                stu_best_dice_iter[n] = iter_num
            text += 'stu_val_%s_best_dice: %f at %d iter' % (p, stu_best_dice[n], stu_best_dice_iter[n])
            text += ', '
        if sum(stu_val_dice) / len(stu_val_dice) > stu_best_avg_dice:
            stu_best_avg_dice = sum(stu_val_dice) / len(stu_val_dice)
            stu_best_avg_dice_iter = iter_num
            for n, p in enumerate(part):
                stu_dice_of_best_avg[n] = stu_val_dice[n]
            save_text = "{}_avg_dice_best_model.pth".format(args.model)
            save_best = os.path.join(snapshot_path, save_text)
            logging.info('save cur best avg model to {}'.format(save_best))
            torch.save(model.state_dict(), save_best)
        text += 'val_best_avg_dice: %f at %d iter' % (stu_best_avg_dice, stu_best_avg_dice_iter)

        # """Debug (disabled)."""
        # print(f'all_dices type: {type(all_dices)}')
        # print(f'all_dices: {all_dices}')


        

        if n_part > 1:
            for n, p in enumerate(part):
                text += ', %s_dice: %f' % (p, stu_dice_of_best_avg[n])
        logging.info(text)
        text = 'checkpoint.pth'
        checkpoint_path = os.path.join(snapshot_path, text)
        util.save_osmancheckpoint(epoch_num+1, ema_model, model, optimizer, best_avg_dice, best_avg_dice_iter, stu_best_avg_dice, stu_best_avg_dice_iter, img_mask, img_box, checkpoint_path)
        logging.info('save checkpoint to {}'.format(checkpoint_path))

        
    writer.close()


if __name__ == "__main__":
    snapshot_path = "/share/home/ncu_418000240044/Wyl_catalyst/MiDSS/model" + args.dataset + "/" + args.save_name + "/"
    if args.dataset == 'fundus':
        train_data_path='/share/home/ncu_418000240044/Wyl_catalyst/MiDSS/data/Fundus'
    elif args.dataset == 'prostate':
        train_data_path="/share/home/ncu_418000240044/Wyl_catalyst/MiDSS/data/ProstateSlice"
    elif args.dataset == 'MNMS':
        train_data_path="../../data/MNMS/mnms"

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)

    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    elif not args.overwrite:
        raise Exception('file {} is exist!'.format(snapshot_path))
    if os.path.exists(snapshot_path + '/code'):
        shutil.rmtree(snapshot_path + '/code')
    shutil.copytree('.', snapshot_path + '/code', shutil.ignore_patterns(['.git', '__pycache__']))

    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    cmd = " ".join(["python"] + sys.argv)
    logging.info(cmd)
    logging.info(str(args))

    train(args, snapshot_path)

