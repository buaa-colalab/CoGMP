import copy

import torch
import torch.nn as nn

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.tools import train_utils

from ldm.modules.diffusionmodules.util import conv_nd, zero_module


def disabled_train(self, mode=True):
    return self


class DownsampleResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return self.relu(out)


class NaiveBEVFuser(nn.Module):
    def __init__(self, in_channel, out_channel, max_cav, reduce_type="conv"):
        super().__init__()
        self.reduce_type = reduce_type
        if reduce_type == "conv":
            fuse_in_channels = in_channel * max_cav
        elif reduce_type == "sum":
            fuse_in_channels = in_channel * 2
        else:
            raise ValueError(f"Unsupported BEV reduce type `{reduce_type}`.")

        self.fuse_layer = nn.Conv2d(
            in_channels=fuse_in_channels,
            out_channels=out_channel,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.proj_layer = nn.Conv2d(out_channel, out_channel, kernel_size=1)

    def forward(self, x, mask):
        x = x * mask.unsqueeze(dim=2)
        if self.reduce_type == "conv":
            x = x.flatten(1, 2)
        else:
            ego_x = x[:, 0]
            other_x = x[:, 1:].sum(dim=1)
            x = torch.cat([ego_x, other_x], dim=1)
        return self.proj_layer(self.fuse_layer(x))


class BEVControlNet(nn.Module):
    def __init__(self, in_channel, out_channels, fuse=False, **kwargs):
        super().__init__()
        self.fuse = fuse
        if fuse:
            bev_warper = kwargs["bev_warper"]
            self.proj_layer = NaiveBEVFuser(
                in_channel,
                out_channels[0],
                bev_warper["max_cav"],
                bev_warper.get("reduce_type", "conv"),
            )
        else:
            self.proj_layer = nn.Sequential(
                nn.Conv2d(in_channel, out_channels[0], kernel_size=3, stride=2, padding=1),
                self.make_zero_conv(out_channels[0]),
            )

        self.input_blocks = nn.ModuleList()
        in_ch = out_channels[0]
        for out_ch in out_channels[1:]:
            self.input_blocks.append(nn.Sequential(
                DownsampleResBlock(in_ch, out_ch),
                self.make_zero_conv(out_ch),
            ))
            in_ch = out_ch

    @staticmethod
    def make_zero_conv(channels):
        return zero_module(conv_nd(2, channels, channels, 1, padding=0))

    def forward(self, x, mask):
        x = self.proj_layer(x, mask) if self.fuse else self.proj_layer(x)
        out_list = [x]
        for block in self.input_blocks:
            x = block(x)
            out_list.append(x)
        return out_list


class BEVEmbedder(nn.Module):
    def __init__(
        self,
        bev_config_name,
        bev_ckpt_path,
        input_dim,
        out_channels,
        ego_dropout=False,
        train_bev=False,
        fuse=False,
        epoch_id=-1,
        shuffle=False,
        random_mask=0,
        cond_type="concat",
        **kwargs,
    ):
        super().__init__()
        bev_hypes = yaml_utils.load_yaml(bev_config_name)
        self.bev_emb_channel = input_dim
        self.out_channels = out_channels
        self.fuse = fuse
        self.ego_dropout = ego_dropout
        self.shuffle = shuffle
        self.random_mask = random_mask
        self.cond_type = cond_type

        if not bev_ckpt_path:
            raise ValueError("`bev_ckpt_path` is required.")

        if kwargs.get("bev_model_name", None):
            bev_hypes["model"]["core_method"] = kwargs["bev_model_name"]
        if kwargs.get("bev_warper", None):
            bev_hypes["model"]["args"]["sttf"] = kwargs["bev_warper"]

        print("---------------Creating BEV Model------------------")
        model = train_utils.create_model(bev_hypes)
        print("Loading Model from checkpoint")
        _, model = train_utils.load_saved_model(bev_ckpt_path, model, epoch_id=epoch_id)
        model = model.eval()
        if not train_bev:
            model.train = disabled_train
            for param in model.parameters():
                param.requires_grad = False
        self.bev_backbone = model

        if cond_type == "concat":
            self.proj_layer = nn.Sequential(
                nn.Conv2d(input_dim, out_channels[0], kernel_size=3, stride=2, padding=1),
            )
        elif cond_type == "controlnet":
            self.proj_layer = BEVControlNet(input_dim, out_channels, fuse=fuse, **kwargs)
        else:
            raise ValueError(f"Unsupported BEV conditioning type `{cond_type}`.")

    def forward(self, x):
        output_dict = self.bev_backbone(x)
        features = output_dict["pred_feature"]
        ego_features = copy.deepcopy(features[:, 0])
        mask = output_dict["pred_mask"]

        if self.ego_dropout:
            _, _, c, h, w = features.shape
            features[:, 0] = torch.zeros(c, h, w, device=features.device, dtype=features.dtype)
        if self.training and self.shuffle:
            b, n, _, _, _ = features.shape
            permuted_indices = torch.rand(b, n, device=features.device).argsort(dim=1)
            features = features[torch.arange(b, device=features.device).unsqueeze(1), permuted_indices]
            mask = mask[torch.arange(b, device=mask.device).unsqueeze(1), permuted_indices]
        if self.training and self.random_mask > 0:
            b, n, _, h, w = features.shape
            random_mask = (torch.rand(b, n, 1, h, w, device=features.device) < self.random_mask).float()
            features = features * random_mask

        if self.cond_type == "concat":
            features = self.proj_layer(features[:, 0])
        else:
            features = self.proj_layer(features, mask)
        return features, output_dict, ego_features

    def encode(self, x):
        features, _, ego_feat = self(x)
        return {"ego_feat": ego_feat, "cond_feat": features}
