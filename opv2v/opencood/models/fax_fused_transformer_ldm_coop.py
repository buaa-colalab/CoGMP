"""
Implementation of Brady Zhou's cross view transformer
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from opencood.models.sub_modules.fax_modules import FAXModule
from opencood.models.backbones.resnet_ms import ResnetEncoder
from opencood.models.sub_modules.naive_decoder import NaiveDecoder
from opencood.models.sub_modules.bev_seg_head import BevSegHead
from opencood.models.sub_modules.naive_downsampler import NaiveDownsampler
from opencood.models.fax_fused_transformer_ldm import FaxFusedTransformerLDM
from opencood.models.sub_modules.fuse_utils import regroup, ungroup
from opencood.models.sub_modules.torch_transformation_utils import \
    get_transformation_matrix, warp_affine, get_roi_and_cav_mask, \
    get_discretized_transformation_matrix, get_roi_mask

import sys
import os

root_path = os.path.abspath(os.path.join(os.path.abspath(__file__), '../'))
sys.path.append(root_path)
from ldm.util import instantiate_from_config

def convert_to_label(sample):
        if len(sample.shape) == 3:
            sample = sample.unsqueeze(0)
        max_channel_indices = torch.argmax(sample, dim=1, keepdim=True)
        mapper = torch.tensor([2, 1, 0]) # 0 -> 2, 1 -> 1, 2 -> 0
        new_label = mapper[max_channel_indices] # [B, 1, H, W]
        new_label = new_label.squeeze(1) # [B, 1, H, W] -> [B, H, W]
        return new_label

def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode
    does not change anymore."""
    return self

def load_model_from_config(config, ckpt, verbose=False):
    model = instantiate_from_config(config.model)
    if os.path.isfile(ckpt):
        print(f"Loading model from {ckpt}")
        pl_sd = torch.load(ckpt, map_location="cpu")
        sd = pl_sd["state_dict"]
        m, u = model.load_state_dict(sd, strict=False)
        if len(m) > 0 and verbose:
            print("missing keys:")
            print(m)
        if len(u) > 0 and verbose:
            print("unexpected keys:")
            print(u)
    else:
        print("No checkpoint provided, only load model from config. [warning, error during training]")

    model.cuda()
    model.train = disabled_train
    model.eval()
    return model

def freeze_module(model):
    for param in model.parameters():
        param.requires_grad = False 

def reshape_confidences_vectorized(confidences, record_len, B, max_cav):
    output = torch.zeros((B, max_cav), dtype=confidences.dtype, device=confidences.device)
    range_tensor = torch.arange(max_cav).unsqueeze(0).repeat(B, 1).to(confidences.device)   # (B, max_cav)
    record_len_expanded = record_len.unsqueeze(1) # (B, 1)
    mask = range_tensor < record_len_expanded  # (B, max_cav)
    start_indices = torch.cat([torch.tensor([0], device=confidences.device), record_len.cumsum(0)[:-1]], dim=0)  # (B,)
    indices = start_indices.unsqueeze(1) + range_tensor  # (B, max_cav)
    
    total_confidences = len(confidences)
    indices = torch.clamp(indices, max=total_confidences-1)
    selected_confidences = confidences[indices] * mask.float()
    
    output = selected_confidences
    return output


class FaxFusedTransformerLDMCoop(FaxFusedTransformerLDM):
    """For multi agent inference"""
    def __init__(self, config):
        super(FaxFusedTransformerLDMCoop, self).__init__(config=config)

    def vae_warp_forward(self, x_idx, trans_mat=None, record_len=None):
        """
        Input:
            x_idx: [N, H, W]
            trans_mat: [B, L, 4, 4]
            record_len: [B]
        Output:
            x_vae_feat_warpped: [B, L, C(64), H(16), W(16)]
            mask: [B, L, H(16), W(16)]
            pred_map: [B*L, C(3), H(256), W(256)]
        """
        x_vae_feat = self.get_vae_entry(x_idx) # [BL, C(64), H(16), W(16)]
        x_vae_feat_warpped, mask = self.bev_feat_warper(x_vae_feat, trans_mat, record_len)
        pred_map = self.vae_decode(x_vae_feat_warpped.flatten(0, 1)) # [BL, C(3), H(256), W(256)]
        # refine outputs
        pred_map = pred_map[:,[2, 1, 0], :, :]

        return x_vae_feat_warpped, mask, pred_map
    
    def bev_warp_forward(self, bev_feat, trans_mat=None, record_len=None):
        """
        Input:
            bev_feat: [N, C, H, W]
            trans_mat: [N, 4, 4]
            redord_len: [B]
        Output:
        """
        # transform the bev features to ego space
        bev_feat_warpped, mask = self.bev_feat_warper(bev_feat, trans_mat, record_len)      # [N, C/1, H(32), W(32)]
        # get the vae feature index and downsample mask
        bev_index_posb = bev_feat_warpped = self.downsampler(bev_feat_warpped)   # [N, C(128), H(16), W(16)]
        # make the region valid only for all regions are valid
        if bev_feat_warpped.shape[-2:] != mask.shape[-2:]:
            mask = 1 - mask
            mask = F.max_pool2d(mask, 2, 2)     # [N, 1, H(16), W(16)]
            mask = 1 - mask
        # get the vae feature 
        x_vae_feat_warpped = self.get_vae_entry(torch.argmax(bev_feat_warpped, dim=1)) # [N, C(64), H(16), W(16)]

        # regroup the data for each scene based on the record_len
        x_vae_feat_warpped, _ = regroup(x_vae_feat_warpped, record_len, self.bev_feat_warper.max_cav)
        mask, _ = regroup(mask, record_len, self.bev_feat_warper.max_cav)
        mask = mask.squeeze(2) # [B, L, H(16), W(16)]
        # get the pred map
        pred_map = self.vae_decode(x_vae_feat_warpped.flatten(0, 1)) # [BL, C(3), H(256), W(256)]
        pred_map = pred_map[:,[2, 1, 0], :, :]

        return x_vae_feat_warpped, mask, pred_map, bev_index_posb

    def forward(self, batch_dict):
        x = batch_dict['inputs']
        if 'record_len' in batch_dict:
            record_len = batch_dict['record_len']
        else:
            # for inference with latefusion-dataset, no record_len is provided
            assert x.shape[0] == 1, "record_len is required for multi batch inference"
            record_len = torch.tensor([x.shape[1]], device=x.device)
        trans_mat = batch_dict['transformation_matrix']
        image = rearrange(batch_dict['image'], 'b h w c -> b c h w')
        b, l, m, _, _, _ = x.shape
        batch_size = batch_dict['gt_static'].shape[0]

        # image -> bev
        x = self.encoder(x)
        batch_dict.update({'features': x})
        x = self.fax(batch_dict) # [B, L, C(128), H(32), W(32)]
        x = rearrange(x, 'b l c h w -> (b l) c h w') #[BL, C, H ,W]
        
        # bev -> vae
        trans_mat = ungroup(trans_mat.unsqueeze(dim=2), record_len).squeeze(dim=1)  # [N, 4, 4]
        x_warpped_feat, mask, x_pred, x_index_posb = self.bev_warp_forward(x, trans_mat, record_len)

        probabilities = F.softmax(x_index_posb, dim=1) 
        max_probs, _ = torch.max(probabilities, dim=1)
        average_confidence = max_probs.mean(dim=(1, 2))
        # get mask for single-agent prediction
        pred_static_mask = F.interpolate(mask, size=x_pred.shape[-2:], mode='nearest')

        # gt -> vae(only for ego)
        gt_feat = self.vae_encode(image)
        gt_idx = self.get_vae_index(gt_feat)
        _, gt_pred = self.vae_forward(gt_idx)


        output_dict = {}
        output_dict.update({'gt_index': gt_idx}) # [B, H(16), W(16)]
        output_dict.update({'pred_feature': x_warpped_feat}) # [B, Max, C(64), H(16), W(16)]
        confidence = reshape_confidences_vectorized(average_confidence, record_len, batch_size, self.bev_feat_warper.max_cav)
        output_dict.update({'confidence': confidence})
        output_dict.update({'pred_mask': mask})
        output_dict.update({'transformation_matrix': trans_mat})
        output_dict.update({'record_len': record_len})
        static_seg = self.reshape2maxcav(x_pred, self.bev_feat_warper.max_cav, batch_size) 
        output_dict.update({'static_seg': static_seg}) # [B, Max, C(3), H(256), W(256)]
        output_dict.update({'pred_static_mask': pred_static_mask}) # [B, L, H(256), W(256)]
        output_dict.update({'dynamic_seg': torch.zeros_like(static_seg, device=x_pred.device)})
        output_dict.update({'recon_gt': gt_pred}) # [B, C(3), H(256), W(256)]
        return output_dict
