import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class KDLoss(nn.Module):
    def __init__(self, args):
        super(KDLoss, self).__init__()
        self.seg_loss_weight = args["seg_loss_weight"]
        self.kd_loss_weight = args["kd_loss_weight"]
        self.mask_loss_weight = args.get("mask_loss_weight", 0.0)
        self.rate_loss_weight = args.get("rate_loss_weight", 0.0)
        self.loss_type = args.get("loss_type", "mse")

        if self.loss_type == "ce":
            self.loss_func = nn.CrossEntropyLoss(ignore_index=-1)
        elif self.loss_type == "mse":
            self.loss_func = nn.MSELoss()
        else:
            raise ValueError("Unsupported kd loss_type: %s" % self.loss_type)

        self.loss_func_seg = nn.CrossEntropyLoss(ignore_index=-1)
        self.loss_masked_recon = nn.CrossEntropyLoss(ignore_index=-1)
        self.loss_dict = {}

    @staticmethod
    def _flatten_mask(mask, target_shape):
        """Normalize masks to [N, H, W] so they can index flattened targets."""
        if mask is None:
            return None

        if mask.dim() == 5 and mask.shape[2] == 1:
            mask = mask.squeeze(2)
        if mask.dim() == 4:
            if mask.shape[1] == 1 and mask.shape[0] == target_shape[0]:
                mask = mask.squeeze(1)
            elif mask.shape[0] * mask.shape[1] == target_shape[0]:
                mask = rearrange(mask, "b l h w -> (b l) h w")

        if mask.dim() != 3:
            raise ValueError(
                "Expected mask compatible with [N, H, W], got shape %s"
                % (tuple(mask.shape),)
            )

        if mask.shape[-2:] != target_shape[-2:]:
            mask = F.interpolate(
                mask.unsqueeze(1).float(),
                size=target_shape[-2:],
                mode="nearest",
            ).squeeze(1)

        if mask.shape != target_shape:
            raise ValueError(
                "Mask shape %s is not compatible with target shape %s"
                % (tuple(mask.shape), tuple(target_shape))
            )
        return mask.bool()

    def forward(self, output_dict, gt_dict):
        pred_index = output_dict["pred_index"]
        gt_index = output_dict["gt_index"]
        static_pred = output_dict["seg_head_map"]
        static_gt = gt_dict["gt_static"]

        static_gt = rearrange(static_gt, "b l h w -> (b l) h w").clone()
        static_pred = rearrange(static_pred, "b l c h w -> (b l) c h w")
        gt_index = gt_index.clone()

        seg_mask = self._flatten_mask(output_dict.get("seg_mask", None), static_gt.shape)
        pred_mask = self._flatten_mask(output_dict.get("pred_mask", None), gt_index.shape)

        if seg_mask is not None:
            static_gt[~seg_mask] = -1
        if pred_mask is not None:
            gt_index[~pred_mask] = -1

        seg_loss = self.loss_func_seg(static_pred, static_gt.long())
        if self.loss_type == "ce":
            kd_loss = self.loss_func(pred_index, gt_index.long())
        else:
            kd_loss = self.loss_func(pred_index, gt_index)

        zero = pred_index.new_tensor(0.0)
        select_rate_target = 0.2
        if "masked_pred_idx" in output_dict:
            masked_pred_idx = output_dict["masked_pred_idx"]
            select_mask = output_dict["select_mask"]
            mask_loss = self.loss_masked_recon(masked_pred_idx, gt_index.long())
            rate_loss = (select_mask.mean() - select_rate_target) ** 2
        else:
            mask_loss = zero
            rate_loss = zero

        total_loss = (
            kd_loss * self.kd_loss_weight
            + seg_loss * self.seg_loss_weight
            + mask_loss * self.mask_loss_weight
            + rate_loss * self.rate_loss_weight
        )

        self.loss_dict.update(
            {
                "total_loss": total_loss,
                "seg_loss": seg_loss,
                "kd_loss": kd_loss,
                "mask_loss": mask_loss,
                "rate_loss": rate_loss,
            }
        )
        return total_loss

    def logging(self, epoch, batch_id, batch_len, writer, pbar=None):
        total_loss = self.loss_dict["total_loss"]
        seg_loss = self.loss_dict["seg_loss"]
        kd_loss = self.loss_dict["kd_loss"]
        mask_loss = self.loss_dict["mask_loss"]
        rate_loss = self.loss_dict["rate_loss"]

        message = (
            "[epoch %d][%d/%d], || Loss: %.4f || kd Loss: %.4f"
            " || seg Loss: %.4f || mask Loss: %.4f || rate Loss: %.4f"
            % (
                epoch,
                batch_id + 1,
                batch_len,
                total_loss.item(),
                kd_loss.item(),
                seg_loss.item(),
                mask_loss.item(),
                rate_loss.item(),
            )
        )
        if pbar is None:
            print(message)
        else:
            pbar.set_description(message)

        writer.add_scalar("total_loss", total_loss.item(), epoch * batch_len + batch_id)
        writer.add_scalar("seg_loss", seg_loss.item(), epoch * batch_len + batch_id)
        writer.add_scalar("kd_loss", kd_loss.item(), epoch * batch_len + batch_id)
        writer.add_scalar("mask_loss", mask_loss.item(), epoch * batch_len + batch_id)
        writer.add_scalar("rate_loss", rate_loss.item(), epoch * batch_len + batch_id)
