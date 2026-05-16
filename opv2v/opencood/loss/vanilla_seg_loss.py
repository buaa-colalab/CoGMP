import torch
import torch.nn as nn
from einops import rearrange


class VanillaSegLoss(nn.Module):
    def __init__(self, args):
        super(VanillaSegLoss, self).__init__()
        self.d_weights = args["d_weights"]
        self.s_weights = args["s_weights"]
        self.l_weights = args.get("l_weights", 50)
        self.d_coe = args["d_coe"]
        self.s_coe = args["s_coe"]
        self.target = args["target"]

        self.register_buffer(
            "static_weight",
            torch.tensor([1.0, self.s_weights, self.l_weights], dtype=torch.float32),
        )
        self.register_buffer(
            "dynamic_weight",
            torch.tensor([1.0, self.d_weights], dtype=torch.float32),
        )
        self.loss_dict = {}

    def forward(self, output_dict, gt_dict):
        static_pred = output_dict["static_seg"]
        dynamic_pred = output_dict["dynamic_seg"]

        static_loss = torch.tensor(0.0, device=static_pred.device)
        dynamic_loss = torch.tensor(0.0, device=dynamic_pred.device)

        static_gt = gt_dict["gt_static"]
        dynamic_gt = gt_dict["gt_dynamic"]
        static_gt = rearrange(static_gt, "b l h w -> (b l) h w")
        dynamic_gt = rearrange(dynamic_gt, "b l h w -> (b l) h w")

        if self.target == "dynamic":
            dynamic_pred = rearrange(dynamic_pred, "b l c h w -> (b l) c h w")
            dynamic_loss = nn.functional.cross_entropy(
                dynamic_pred, dynamic_gt, weight=self.dynamic_weight.to(dynamic_pred.device)
            )
        elif self.target == "static":
            static_pred = rearrange(static_pred, "b l c h w -> (b l) c h w")
            static_loss = nn.functional.cross_entropy(
                static_pred, static_gt, weight=self.static_weight.to(static_pred.device)
            )
        else:
            dynamic_pred = rearrange(dynamic_pred, "b l c h w -> (b l) c h w")
            static_pred = rearrange(static_pred, "b l c h w -> (b l) c h w")
            dynamic_loss = nn.functional.cross_entropy(dynamic_pred, dynamic_gt)
            static_loss = nn.functional.cross_entropy(static_pred, static_gt)

        total_loss = self.s_coe * static_loss + self.d_coe * dynamic_loss
        self.loss_dict.update(
            {
                "total_loss": total_loss,
                "static_loss": static_loss,
                "dynamic_loss": dynamic_loss,
            }
        )
        return total_loss

    def logging(self, epoch, batch_id, batch_len, writer, pbar=None):
        total_loss = self.loss_dict["total_loss"]
        static_loss = self.loss_dict["static_loss"]
        dynamic_loss = self.loss_dict["dynamic_loss"]

        message = (
            "[epoch %d][%d/%d], || Loss: %.4f || static Loss: %.4f"
            " || Dynamic Loss: %.4f"
            % (
                epoch,
                batch_id + 1,
                batch_len,
                total_loss.item(),
                static_loss.item(),
                dynamic_loss.item(),
            )
        )
        if pbar is None:
            print(message)
        else:
            pbar.set_description(message)

        writer.add_scalar("Static_loss", static_loss.item(), epoch * batch_len + batch_id)
        writer.add_scalar("Dynamic_loss", dynamic_loss.item(), epoch * batch_len + batch_id)
