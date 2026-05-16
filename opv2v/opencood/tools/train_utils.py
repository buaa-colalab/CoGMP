import glob
import importlib
import os
import random
import re
import statistics
import sys
import yaml
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim
import torchvision
from einops import rearrange
from PIL import Image

from opencood.tools.multi_gpu_utils import get_dist_info
from opencood.utils.seg_utils import cal_iou_training


MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
SUPPORTED_MODELS = {
    "fax_fused_transformer_ldm": "FaxFusedTransformerLDM",
    "fax_fused_transformer_ldm_coop": "FaxFusedTransformerLDMCoop",
}


class WarmupCosineStepScheduler:
    """Small iteration-based fallback compatible with timm's step_update API."""

    def __init__(self, optimizer, t_initial, warmup_t=0, warmup_lr_init=0.0, lr_min=0.0):
        self.optimizer = optimizer
        self.t_initial = max(int(t_initial), 1)
        self.warmup_t = max(int(warmup_t), 0)
        self.warmup_lr_init = warmup_lr_init
        self.lr_min = lr_min
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.last_step = -1
        if self.warmup_t > 0:
            self._set_lrs([self.warmup_lr_init for _ in self.base_lrs])

    def _set_lrs(self, lrs):
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr

    def _get_lrs(self, step):
        if self.warmup_t > 0 and step < self.warmup_t:
            warmup_factor = float(step + 1) / float(self.warmup_t)
            return [
                self.warmup_lr_init + (base_lr - self.warmup_lr_init) * warmup_factor
                for base_lr in self.base_lrs
            ]

        progress_steps = max(self.t_initial - self.warmup_t, 1)
        progress = min(max(step - self.warmup_t, 0), progress_steps) / progress_steps
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return [self.lr_min + (base_lr - self.lr_min) * cosine for base_lr in self.base_lrs]

    def step_update(self, num_updates):
        self.last_step = int(num_updates)
        self._set_lrs(self._get_lrs(self.last_step))

    def step(self):
        self.step_update(self.last_step + 1)


def load_saved_model(saved_path, model, epoch_id=-1):
    assert os.path.exists(saved_path), "{} not found".format(saved_path)

    def find_last_checkpoint(save_dir):
        file_list = glob.glob(os.path.join(save_dir, "*epoch*.pth"))
        if not file_list:
            return 0
        epochs = []
        for file_name in file_list:
            result = re.findall(".*epoch(.*).pth.*", file_name)
            if result:
                epochs.append(int(result[0]))
        return max(epochs) if epochs else 0

    initial_epoch = epoch_id if epoch_id > 0 else find_last_checkpoint(saved_path)
    if initial_epoch <= 0:
        return initial_epoch, model

    print("resuming by loading epoch %d" % initial_epoch)
    checkpoint = torch.load(
        os.path.join(saved_path, "net_epoch%d.pth" % initial_epoch),
        map_location="cpu",
    )
    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint, strict=False)

    model_keys = set(model.state_dict().keys())
    checkpoint_keys = set(checkpoint.keys())
    missing_keys = model_keys - checkpoint_keys
    unexpected_keys = checkpoint_keys - model_keys
    if missing_keys or unexpected_keys:
        print(f"Keys missing in checkpoint (needed by model): {missing_keys}")
        print(f"Unexpected keys in checkpoint (not needed): {unexpected_keys}")
    else:
        print("Checkpoint loaded successfully")

    del checkpoint
    return initial_epoch, model


def init_random_seed(seed=None, device="cuda"):
    if seed is not None:
        return seed

    rank, world_size = get_dist_info()
    seed = np.random.randint(2**31)
    if world_size == 1:
        return seed

    if rank == 0:
        random_num = torch.tensor(seed, dtype=torch.int32, device=device)
    else:
        random_num = torch.tensor(0, dtype=torch.int32, device=device)
    dist.broadcast(random_num, src=0)
    return random_num.item()


def set_random_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def setup_train(hypes, log_path=None):
    model_name = hypes["name"]
    folder_name = model_name + datetime.now().strftime("_%Y_%m_%d_%H_%M_%S")

    if log_path is not None:
        full_path = os.path.join(log_path, folder_name)
    else:
        current_path = os.path.dirname(__file__)
        full_path = os.path.join(current_path, "../logs", folder_name)

    os.makedirs(full_path, exist_ok=True)
    with open(os.path.join(full_path, "config.yaml"), "w") as outfile:
        yaml.dump(hypes, outfile)
    return full_path


def create_model(hypes):
    backbone_name = hypes["model"]["core_method"]
    if backbone_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model `{backbone_name}`. "
            f"This pruned codebase only supports {sorted(SUPPORTED_MODELS)}."
        )

    model_lib = importlib.import_module("opencood.models." + backbone_name)
    model_cls = getattr(model_lib, SUPPORTED_MODELS[backbone_name])
    return model_cls(hypes["model"]["args"])


def create_loss(hypes):
    loss_func_name = hypes["loss"]["core_method"]
    loss_func_config = hypes["loss"]["args"]

    loss_lib = importlib.import_module("opencood.loss." + loss_func_name)
    target_loss_name = loss_func_name.replace("_", "")
    loss_func = None
    for name, lfunc in loss_lib.__dict__.items():
        if name.lower() == target_loss_name.lower():
            loss_func = lfunc
            break

    if loss_func is None:
        raise ValueError(
            "loss function not found. Expected class matching "
            f"`{target_loss_name}` in opencood.loss.{loss_func_name}"
        )
    return loss_func(loss_func_config)


def setup_optimizer(hypes, model):
    method_dict = hypes["optimizer"]
    optimizer_method = getattr(optim, method_dict["core_method"], None)
    print("optimizer method is: %s" % optimizer_method)

    if optimizer_method is None:
        raise ValueError("{} is not supported".format(method_dict["core_method"]))

    optimizer_args = method_dict.get("args", {})
    return optimizer_method(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=method_dict["lr"],
        **optimizer_args,
    )


def setup_lr_schedular(hypes, optimizer, n_iter_per_epoch):
    lr_schedule_config = hypes["lr_scheduler"]
    scheduler_name = lr_schedule_config["core_method"]

    if scheduler_name == "step":
        print("StepLR is chosen for lr scheduler")
        from torch.optim.lr_scheduler import StepLR
        return StepLR(
            optimizer,
            step_size=lr_schedule_config["step_size"],
            gamma=lr_schedule_config["gamma"],
        )

    if scheduler_name == "multistep":
        print("MultiStepLR is chosen for lr scheduler")
        from torch.optim.lr_scheduler import MultiStepLR
        return MultiStepLR(
            optimizer,
            milestones=lr_schedule_config["step_size"],
            gamma=lr_schedule_config["gamma"],
        )

    if scheduler_name == "exponential":
        print("ExponentialLR is chosen for lr scheduler")
        from torch.optim.lr_scheduler import ExponentialLR
        return ExponentialLR(optimizer, gamma=lr_schedule_config["gamma"])

    if scheduler_name == "cosineannealing":
        print("CosineAnnealingLR is chosen for lr scheduler")
        from torch.optim.lr_scheduler import CosineAnnealingLR
        return CosineAnnealingLR(
            optimizer,
            T_max=lr_schedule_config["epoches"],
            eta_min=lr_schedule_config.get("eta_min", 0),
        )

    if scheduler_name == "cosineannealwarm":
        print("cosine annealing with warmup is chosen for lr scheduler")
        num_steps = lr_schedule_config["epoches"] * n_iter_per_epoch
        warmup_steps = lr_schedule_config["warmup_epoches"] * n_iter_per_epoch
        try:
            from timm.scheduler.cosine_lr import CosineLRScheduler
            return CosineLRScheduler(
                optimizer,
                t_initial=num_steps,
                lr_min=lr_schedule_config["lr_min"],
                warmup_lr_init=lr_schedule_config["warmup_lr"],
                warmup_t=warmup_steps,
                cycle_limit=1,
                t_in_epochs=False,
            )
        except ModuleNotFoundError:
            print("timm is not installed; using local WarmupCosineStepScheduler fallback")
            return WarmupCosineStepScheduler(
                optimizer,
                t_initial=num_steps,
                warmup_t=warmup_steps,
                warmup_lr_init=lr_schedule_config["warmup_lr"],
                lr_min=lr_schedule_config["lr_min"],
            )

    sys.exit("Unidentified scheduler")


def to_device(inputs, device):
    if isinstance(inputs, list):
        return [to_device(x, device) for x in inputs]
    if isinstance(inputs, dict):
        return {k: to_device(v, device) for k, v in inputs.items()}
    if isinstance(inputs, (int, float, str)):
        return inputs
    return inputs.to(device)


def add_grid_to_image(rgb_tensor, grid_num=16):
    rgb_tensor = rgb_tensor.permute(0, 2, 3, 1)
    b, h, w, _ = rgb_tensor.shape
    green = torch.tensor([0, 255, 0], dtype=torch.uint8)

    rgb_tensor[:, 0, :, :] = green
    rgb_tensor[:, -1, :, :] = green
    rgb_tensor[:, :, 0, :] = green
    rgb_tensor[:, :, -1, :] = green

    for i in range(1, grid_num):
        rgb_tensor[:, i * (h // grid_num), :, :] = green
        rgb_tensor[:, :, i * (w // grid_num), :] = green

    for batch_idx in range(b):
        for i in range(min(h, w)):
            rgb_tensor[batch_idx, i, i, :] = green
            rgb_tensor[batch_idx, i, w - 1 - i, :] = green

    return rgb_tensor.permute(0, 3, 1, 2)


def visualize_batch_labeled_image(img):
    color_map = {
        0: [255, 255, 255],
        1: [255, 128, 88],
        2: [0, 148, 244],
        -1: [255, 255, 255],
    }
    b, h, w = img.shape
    rgb_image = torch.zeros((b, h, w, 3), dtype=torch.uint8)
    for label_value, color in color_map.items():
        rgb_image[img == label_value] = torch.tensor(color, dtype=torch.uint8)
    return rgb_image.permute(0, 3, 1, 2)


def get_one_line_vis(raw_images, gt_rgb, pred_rgb):
    raw_images = (raw_images * STD + MEAN) * 255
    raw_images = raw_images.permute(0, 3, 1, 2).numpy().astype(np.uint8)
    h, w = gt_rgb.shape[-2], gt_rgb.shape[-1]
    raw_images = np.stack([
        cv2.resize(cv2.cvtColor(img.transpose(1, 2, 0), cv2.COLOR_BGR2RGB), (h, w))
        for img in raw_images
    ])
    raw_images = torch.from_numpy(raw_images).permute(0, 3, 1, 2)
    raw_images = raw_images[:, [2, 1, 0], :, :]
    return torch.cat([raw_images, gt_rgb.unsqueeze(0), pred_rgb.unsqueeze(0)], dim=0)


def log_local_opv2v(batch_dict, output_dict, output_dir, batch_iter, epoch, split="train", use_grid=False):
    output_folder = os.path.join(output_dir, split, str(epoch))
    os.makedirs(output_folder, exist_ok=True)

    record_len = output_dict["record_len"]
    batch_size = len(record_len)

    raw_images_n = rearrange(batch_dict["ego"]["inputs"], "b l m h w c -> (b l) m h w c")
    raw_images_n = raw_images_n.cpu().data
    batch_gt = batch_dict["ego"]["gt_static"]
    batch_pred = output_dict["static_map"]
    batch_recon = output_dict.get("recon_map", None)
    batch_inter = output_dict.get("inter_map", None)
    if batch_recon is not None:
        batch_recon = batch_recon.view(batch_size, -1, batch_recon.shape[-2], batch_recon.shape[-1])
    if batch_inter is not None:
        batch_inter = batch_inter.view(batch_size, -1, batch_inter.shape[-2], batch_inter.shape[-1])

    batch_pred_mask = output_dict.get("pred_static_mask", None)
    max_cav = batch_pred.shape[1]
    counter = 0
    for batch_id in range(batch_size):
        vis_num = min(max_cav, record_len[batch_id])
        raw_images_b = raw_images_n[counter:counter + record_len[batch_id]]
        counter += record_len[batch_id]
        pred_label = batch_pred[batch_id]
        gt_label = batch_gt[batch_id]

        if batch_pred_mask is not None:
            pred_mask = batch_pred_mask[batch_id][0:vis_num]
            pred_label[0:vis_num][pred_mask == 0] = -1
        if gt_label.shape[0] == 1:
            gt_label = gt_label.repeat(vis_num, 1, 1)

        recon_rgb = None
        inter_rgb = None
        if batch_recon is not None:
            recon_label = batch_recon[batch_id].repeat(vis_num, 1, 1)
            if batch_pred_mask is not None:
                recon_label[pred_mask == 0] = -1
            recon_rgb = visualize_batch_labeled_image(recon_label)
        if batch_inter is not None:
            inter_rgb = visualize_batch_labeled_image(batch_inter[batch_id])

        gt_rgb = visualize_batch_labeled_image(gt_label)
        pred_rgb = visualize_batch_labeled_image(pred_label)
        if use_grid:
            gt_rgb = add_grid_to_image(gt_rgb)
            pred_rgb = add_grid_to_image(pred_rgb)
            if recon_rgb is not None:
                recon_rgb = add_grid_to_image(recon_rgb)
            if inter_rgb is not None:
                inter_rgb = add_grid_to_image(inter_rgb)

        all_images = []
        for agent_id in range(vis_num):
            all_images.append(get_one_line_vis(raw_images_b[agent_id], gt_rgb[agent_id], pred_rgb[agent_id]))
        if recon_rgb is not None:
            all_images.append(recon_rgb)
        if inter_rgb is not None:
            all_images.append(inter_rgb)

        all_images = torch.cat(all_images, dim=0).to(torch.uint8)
        grid = torchvision.utils.make_grid(all_images, nrow=6, padding=2, range=(0, 255))
        grid_np = grid.permute(1, 2, 0).numpy().astype("uint8")
        img = Image.fromarray(grid_np)
        img.save(os.path.join(output_folder, "e%d_b%d_%d_vis.png") % (epoch, batch_iter, batch_id))


class OPV2VSegEvaluator:
    def __init__(self, hypes=None, writer=None, save_path=None):
        self.hypes = hypes
        self.writer = writer
        self.save_path = save_path
        self.statistic = {
            "valid_avg_loss": [],
            "dynamic_avg_iou": [],
            "road_avg_iou": [],
            "lane_avg_iou": [],
        }

    def visualize(self, batch_data, output_dict, batch_iter, epoch, split="train"):
        log_local_opv2v(batch_data, output_dict, self.save_path, batch_iter, epoch, split)

    def update_statistic(self, output_dict, batch_data, valid_loss=None):
        iou_dynamic, iou_static = cal_iou_training(batch_data, output_dict)
        if valid_loss is not None:
            self.statistic["valid_avg_loss"].append(valid_loss)
        self.statistic["dynamic_avg_iou"].append(iou_dynamic[1])
        self.statistic["road_avg_iou"].append(iou_static[1])
        self.statistic["lane_avg_iou"].append(iou_static[2])

    def log_statistic(self, epoch=0, file=None):
        avg_values = {
            key: statistics.mean(value) if value else 0
            for key, value in self.statistic.items()
        }
        max_key_len = max(len(key) for key in avg_values.keys())
        print(f"Epoch {epoch} statistics:")
        if file is not None:
            file.write(f"Epoch {epoch} statistics:\n")
        for key, value in avg_values.items():
            print(f"{key:>{max_key_len}}: {value:.4f}")
            if file is not None:
                file.write(f"{key:>{max_key_len}}: {value:.4f}\n")
        for key in self.statistic:
            self.statistic[key] = []
