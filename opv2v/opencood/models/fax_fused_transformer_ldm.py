"""
Implementation of Brady Zhou's cross view transformer
"""
import torch
import torch.nn as nn
from einops import rearrange
import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.models.sub_modules.fax_modules import FAXModule
from opencood.models.backbones.resnet_ms import ResnetEncoder
from opencood.models.sub_modules.naive_decoder import NaiveDecoder
from opencood.models.sub_modules.bev_seg_head import BevSegHead
from opencood.models.sub_modules.naive_downsampler import NaiveDownsampler
import sys
import os
from torch.functional import F

root_path = os.path.abspath(os.path.join(os.path.abspath(__file__), '../'))
sys.path.append(root_path)
from ldm.util import instantiate_from_config
from opencood.models.sub_modules.fuse_utils import regroup, ungroup
from opencood.models.sub_modules.torch_transformation_utils import \
    sttf_flatten, get_roi_mask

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
    model = instantiate_from_config(config["model"])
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


class BEVFeatureWarper(nn.Module):
    """
    Warps the BEV features to ego space based on the spatial correction matrix.
    """
    def __init__(self, args):
        super().__init__()
        self.discrete_ratio = args['resolution']
        self.downsample_rate = args['downsample_rate']
        self.max_cav = args['max_cav']
        assert self.downsample_rate == 8, "Downsample rate should be 8 for BEV feature warping"
        self.mode = 'bilinear'

    def forward(self, x, spatial_correction_matrix, record_len):
        x = sttf_flatten(x, spatial_correction_matrix, self.downsample_rate, self.discrete_ratio, self.mode)
        mask = get_roi_mask(x.shape, spatial_correction_matrix, self.discrete_ratio, self.downsample_rate)
        return x, mask


class FaxFusedTransformerLDM(nn.Module):
    def __init__(self, config):
        super(FaxFusedTransformerLDM, self).__init__()
        # encoder params
        self.encoder = ResnetEncoder(config['encoder'])
        # freeze_module(self.encoder)

        # cvm params
        cvm_params = config['fax']
        cvm_params['backbone_output_shape'] = self.encoder.output_shapes
        self.fax = FAXModule(cvm_params)
        # freeze_module(self.fax)

        # decoder params
        decoder_params = config['decoder']
        # decoder for dynamic and static differet
        self.decoder = NaiveDecoder(decoder_params)
        self.target = config['target']
        self.seg_head = BevSegHead(self.target,
                                   config['seg_head_dim'],
                                   config['output_dynamic_class'],
                                   config['output_static_class'])
        # freeze_module(self.decoder) 
        if 'max_cav' not in config:
            config['max_cav'] = 5
        warp_config = dict(config.get('sttf', {}))
        warp_config['resolution'] = warp_config.get('resolution', 0.390625)
        warp_config['downsample_rate'] = warp_config.get('downsample_rate', 8)
        warp_config['max_cav'] = warp_config.get('max_cav', config['max_cav'])
        self.bev_feat_warper = BEVFeatureWarper(warp_config)
        if config.get('vae', None) is not None:
            # TODO: trans model config to VAEInterface
            self.vae_config = yaml_utils.load_yaml(config['vae']['vae_cfg_path'])
            self.vae_config['model']['params']['sane_index_shape'] = True
            self.vae_config['model']['params']['lossconfig']['target'] = 'torch.nn.Identity'
            self.vae_config['model']['params'].pop('n_labels', None)
            self.vae_config['model']['target'] = 'ldm.models.autoencoder.VQModelInterface'
            self.vae_model = load_model_from_config(self.vae_config, config['vae']['checkpoint_path'])
            freeze_module(self.vae_model)
            self.downsampler = NaiveDownsampler(config['vae']['downsampler'])
    
    def warp(self, x, trans_mat, sttf):
        """
        Transform the bev features to ego space.

        Parameters
        ----------
        x : torch.Tensor
            B C H W
        trans_mat : torch.Tensor
            B, L, 4, 4
            Transformation matrix to ego

        Returns
        -------
        x : torch.Tensor
            B C H W
        The bev feature same shape as x but with transformation
        """
        _, c, h, w = x.shape
        b, l, _, _ = trans_mat.shape
        x = x.view(b, l, c, h, w)
        x = sttf(x, trans_mat)
        x = rearrange(x, 'b l h w c -> (b l) c h w')
        return x
    
    def get_vae_index(self, x):
        """
        x in vae feature space, feature -> index

        Parameters
        ----------
        x : torch.Tensor
            B C(64) H(16) W(16)

        Returns
        -------
        x : torch.Tensor
            B H W (each element is the index of the codebook)
        vae feature index
        """
        _, _, (_, _, vae_index) = self.vae_model.quantize(x)
        return vae_index
    
    def get_vae_entry(self, vae_index):
        """
        x in vae feature index, index -> code book feature

        Parameters
        ----------
        vae_index : torch.Tensor
            B H W

        Returns
        -------
        vae_idx_feat : torch.Tensor
            B C(64) H(16) W(16)
        vae feature index
        """
        vae_idx_feat = self.vae_model.quantize.get_codebook_entry(vae_index, shape=None)
        vae_idx_feat = rearrange(vae_idx_feat, 'b h w c -> b c h w')
        return vae_idx_feat

    def vae_decode(self, vae_idx_feat):
        """
        x in vae feature index, index -> code book feature

        Parameters
        ----------
        vae_index_feat : torch.Tensor
            B C64 H16 W16

        Returns
        -------
        label map : torch.Tensor
            B C(3) H(256) W(256)
        vae feature index
        """
        x = self.vae_model.decode(vae_idx_feat)
        return x
    
    def vae_forward(self, x_idx):
        """
        x in vae feature index

        index -> feat -> warp -> decode -> seg posibility in ego space

        Parameters
        ----------
        vae_index_feat : torch.Tensor
            B H16 W16

        Returns
        -------
        x_vae_feat_warp : torch.Tensor
            B C(64) H(16) W(16)

        mask : torch.Tensor
        B N H16 W16
            
        pred map : torch.Tensor
            B C(3) H(256) W(256)
        vae feature index
        """
        x_vae_feat = self.get_vae_entry(x_idx) # [BL, C(64), H(16), W(16)]
        pred_map = self.vae_decode(x_vae_feat) # [BL, C(3), H(256), W(256)]
        pred_map = pred_map[:,[2, 1, 0], :, :]
        return x_vae_feat, pred_map
    
    def vae_encode(self, image):
        """
        x in vae feature index, index -> code book feature

        Parameters
        ----------
        image : torch.Tensor
            B C(3) H(256) W(256)

        Returns
        -------
        vae_feat : torch.Tensor
            B C(64) H(16) W(16)
        vae feature index
        """
        vae_feat = self.vae_model.encode(image)
        return vae_feat
    
    def reshape2maxcav(self, x, max_cav, batch_size):
        _, c, h, w = x.shape
        return x.view(batch_size, max_cav, c, h, w)

    @staticmethod
    def reshape_by_record_len(x, record_len):
        batch_size = record_len.shape[0]
        cav_num = int(record_len[0].item())
        assert torch.all(record_len == cav_num), \
            "All samples in a late-fusion batch must have the same number of agents"
        _, c, h, w = x.shape
        return x.view(batch_size, cav_num, c, h, w)

    def forward(self, batch_dict):
        x = batch_dict['inputs']
        b, l, m, _, _, _ = x.shape
        batch_size = batch_dict['gt_static'].shape[0]
        has_record_len = 'record_len' in batch_dict
        record_len = batch_dict.get(
            'record_len',
            torch.full((b,), l, dtype=torch.long, device=batch_dict['gt_static'].device)
        )
        gt_static = batch_dict['gt_static']
        trans_mat = batch_dict['transformation_matrix']
        
        x = self.encoder(x)
        batch_dict.update({'features': x})
        x = self.fax(batch_dict) # [B, L, C(128), H(32), W(32)]
        seg_head_x = x
        x = rearrange(x, 'b l c h w -> (b l) c h w') #[BL, C, H ,W]

        trans_mat_flat = ungroup(trans_mat.unsqueeze(dim=2), record_len).squeeze(dim=1)
        x, feat_mask = self.bev_feat_warper(x, trans_mat_flat, record_len)
        _, c, h, w = x.shape
        seg_head_x = x.view(b, l, c, h, w) if not has_record_len else x.unsqueeze(1)
        gt_mask_flat = F.interpolate(feat_mask, size=gt_static.shape[-2:], mode='nearest')

        # x->vae
        x_idx_posb = self.downsampler(x) # [BL, C(128), H(32), W(32)] classified index
        x_idx = torch.argmax(x_idx_posb, dim=1) #[BL, H, W]
        x_warpped_feat, x_pred = self.vae_forward(x_idx)

        # gt -> vae
        image = convert_to_one_hot(gt_static).to(gt_static.device)      # [BL, H, W, 3]
        image = image.permute(0, 3, 1, 2).to(torch.float32) # [BL, 3, H, W]
        gt_feat = self.vae_encode(image)
        gt_idx = self.get_vae_index(gt_feat)
        _, gt_pred = self.vae_forward(gt_idx)

        # segment head
        seg_head_x = self.decoder(seg_head_x)
        seg_head_x = rearrange(seg_head_x, 'b l c h w -> (b l) c h w')
        output_dict_seg = self.seg_head(seg_head_x, b, l)
                
        output_dict = {}
        output_dict.update({'gt_index': gt_idx}) # [B, H(16), W(16)]
        output_dict.update({'pred_index': x_idx_posb}) # [B, H(16), W(16)]
        output_dict.update({'transformation_matrix': trans_mat_flat})
        output_dict.update({'record_len': record_len})

        if has_record_len:
            pred_feature, _ = regroup(x_warpped_feat, record_len, self.bev_feat_warper.max_cav)
            pred_mask, _ = regroup(feat_mask, record_len, self.bev_feat_warper.max_cav)
            pred_mask = pred_mask.squeeze(2)
            gt_mask, _ = regroup(gt_mask_flat, record_len, self.bev_feat_warper.max_cav)
            gt_mask = gt_mask.squeeze(2)
            static_seg, _ = regroup(x_pred, record_len, self.bev_feat_warper.max_cav)
        else:
            pred_feature = self.reshape_by_record_len(x_warpped_feat, record_len)
            pred_mask = self.reshape_by_record_len(feat_mask, record_len).squeeze(2)
            gt_mask = self.reshape_by_record_len(gt_mask_flat, record_len).squeeze(2)
            static_seg = self.reshape_by_record_len(x_pred, record_len)

        output_dict.update({'pred_mask': pred_mask})
        output_dict.update({'pred_feature': pred_feature})
        output_dict.update({'static_seg': static_seg}) # [BL, C(3), H(256), W(256)]
        output_dict.update({'dynamic_seg': torch.zeros_like(static_seg, device=x_pred.device)})
        output_dict.update({'recon_gt': gt_pred}) # [B, Max, C(3), H(256), W(256)]
        output_dict.update({'seg_head_map': output_dict_seg['static_seg']})
        output_dict.update({'seg_mask': gt_mask})   
        output_dict.update({'pred_static_mask': gt_mask})
        output_dict.update({'gt_static': gt_static})
        return output_dict
        
def convert_to_one_hot(static=None, dynamic=None, background_channel=True):
    datas = []
    if dynamic != None:
        if len(dynamic.shape) == 4:
            dynamic = dynamic.squeeze(1)
        B, H, W = dynamic.shape
        dynamic_one_hot = torch.zeros(B, 1, H, W, dtype=torch.float)
        dynamic_one_hot[:, 0, :, :] = (dynamic == 1)
        datas.append(dynamic_one_hot)
    if static != None:
        if len(static.shape) == 4:
            static = rearrange(static, 'b l h w -> (b l) h w')
        B, H, W = static.shape
        lane_one_hot = torch.zeros(B, 1, H, W, dtype=torch.float)
        road_one_hot = torch.zeros(B, 1, H, W, dtype=torch.float)
        lane_one_hot[:, 0, :, :] = (static == 2) # static == 2 is lane
        road_one_hot[:, 0, :, :] = (static == 1) # static == 1 is road
        datas.append(lane_one_hot)
        datas.append(road_one_hot)
    if background_channel:
        background = (~(torch.stack(datas, dim=1).any(dim=1))).float()
        datas.append(background)
    one_hot = torch.cat(datas, dim=1)
    one_hot = rearrange(one_hot, 'b c h w -> b h w c')

    return one_hot

if __name__ == '__main__':
    import os
    import torch
    from opencood.hypes_yaml.yaml_utils import load_yaml

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'

    test_data = torch.rand(1, 2, 4, 512, 512, 3)
    test_data = test_data.cuda()

    extrinsic = torch.rand(1, 2, 4, 4, 4)
    intrinsic = torch.rand(1, 2, 4, 3, 3)

    extrinsic = extrinsic.cuda()
    intrinsic = intrinsic.cuda()

    params = load_yaml('../hypes_yaml/opcamera/fax.yaml')

    model = FaxFusedTransformerLDM(params['model']['args'])
    model = model.cuda()
    while True:
        output = model({'inputs': test_data,
                        'extrinsic': extrinsic,
                        'intrinsic': intrinsic})
        print('test_passed')
