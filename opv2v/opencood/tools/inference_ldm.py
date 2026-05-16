import argparse
import os
import sys

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
from opencood.tools.train_utils import OPV2VSegEvaluator

root_path = os.path.abspath(os.path.join(os.path.abspath(__file__), "../../"))
project_path = os.path.abspath(os.path.join(root_path, ".."))
sys.path.append(os.path.join(root_path, "models"))

from ldm.models.diffusion.ddim import DDIMSampler
from ldm.util import instantiate_from_config


def parse_args():
    parser = argparse.ArgumentParser(description="LDM inference for CoBEVT.")
    parser.add_argument("--config_path", type=str, required=True, help="Path to the LDM config.")
    parser.add_argument("--ldm_ckpt", type=str, required=True, help="Path to the LDM checkpoint.")
    parser.add_argument("--dataset_config", type=str, default=None, help="Override dataset config path.")
    parser.add_argument("--outdir", type=str, default=None, help="Directory for visualizations and metrics.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--sample_freq", type=int, default=1)
    parser.add_argument("--ddim_steps", type=int, default=10)
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument("--qd", action="store_true", help="Quantize predicted x0 during DDIM sampling.")
    parser.add_argument("--use_xt", action="store_true", help="Start DDIM sampling from ego VAE features.")
    parser.add_argument("--t0", type=int, default=0, help="Noise step for --use_xt initialization.")
    parser.add_argument("--early_stop", action="store_true", help="Reduce DDIM steps based on BEV confidence.")
    parser.add_argument("--min_conf", type=float, default=0.2)
    parser.add_argument("--max_conf", type=float, default=0.7)
    return parser.parse_args()


def resolve_path(path):
    if path is None or os.path.isabs(path) or os.path.exists(path):
        return path

    candidates = [
        os.path.join(project_path, path),
        os.path.join(root_path, path),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return path


def remove_ckpt_path(cfg):
    if isinstance(cfg, dict) or OmegaConf.is_dict(cfg):
        keys_to_remove = []
        for key, value in cfg.items():
            if key == "ckpt_path":
                keys_to_remove.append(key)
            else:
                remove_ckpt_path(value)
        for key in keys_to_remove:
            del cfg[key]
    elif isinstance(cfg, list) or OmegaConf.is_list(cfg):
        for item in cfg:
            remove_ckpt_path(item)


def load_model_from_config(config, ckpt, device, verbose=False):
    print(f"Loading LDM model from {ckpt}")
    checkpoint = torch.load(ckpt, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)

    model = instantiate_from_config(config.model)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if verbose and missing:
        print("missing keys:")
        print(missing)
    if verbose and unexpected:
        print("unexpected keys:")
        print(unexpected)

    model.to(device)
    model.eval()
    return model


def build_data_loader(hypes, split, batch_size, num_workers):
    if split == "train":
        dataset = build_dataset(hypes, visualize=True, train=True, validate=False)
    else:
        hypes["validate_dir"] = os.path.join(
            os.path.dirname(hypes["validate_dir"]),
            "validate" if split == "val" else "test",
        )
        dataset = build_dataset(hypes, visualize=True, train=False, validate=True)

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=dataset.collate_batch,
        shuffle=False,
        pin_memory=False,
        drop_last=False,
    )
    return dataset, data_loader


def add_noise(x, t0, model):
    t = torch.full((x.shape[0],), t0, device=x.device, dtype=torch.long)
    return model.q_sample(x_start=x, t=t, noise=torch.randn_like(x))


def get_condition_batch_size(conditioning, fallback):
    if isinstance(conditioning, list):
        return conditioning[0].shape[0]
    if isinstance(conditioning, dict):
        first_value = next(iter(conditioning.values()))
        return first_value[0].shape[0] if isinstance(first_value, list) else first_value.shape[0]
    return conditioning.shape[0] if conditioning is not None else fallback


def compute_need_steps(opt, output_dict):
    if not opt.early_stop:
        return opt.ddim_steps
    if "confidence" not in output_dict:
        return opt.ddim_steps

    confidence = output_dict["confidence"][0, 0].detach().float()
    denom = max(opt.max_conf - opt.min_conf, 1e-6)
    scaled = 1 - (confidence - opt.min_conf) / denom
    return int(torch.clamp(torch.ceil(opt.ddim_steps * scaled), min=2, max=opt.ddim_steps).item())


def convert_samples_to_label(samples):
    if samples.dim() == 3:
        samples = samples.unsqueeze(0)
    max_channel_indices = torch.argmax(samples, dim=1, keepdim=True)
    mapper = torch.tensor([2, 1, 0], dtype=max_channel_indices.dtype, device=samples.device)
    return mapper[max_channel_indices].squeeze(1)


def to_cpu(inputs):
    if isinstance(inputs, list):
        return [to_cpu(item) for item in inputs]
    if isinstance(inputs, dict):
        return {key: to_cpu(value) for key, value in inputs.items()}
    if torch.is_tensor(inputs):
        return inputs.detach().cpu()
    return inputs


def main():
    opt = parse_args()
    config = OmegaConf.load(resolve_path(opt.config_path))
    remove_ckpt_path(config)

    data_config_name = opt.dataset_config or config.data.params.data_config_name
    hypes = yaml_utils.load_yaml(resolve_path(data_config_name))

    print("Dataset Building")
    _, data_loader = build_data_loader(
        hypes,
        opt.split,
        opt.batch_size,
        opt.num_workers,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("DDIMSampler in this codebase expects CUDA tensors.")
    device = torch.device("cuda")

    print("Creating Model")
    model = load_model_from_config(config, resolve_path(opt.ldm_ckpt), device)
    sampler = DDIMSampler(model)

    outdir = opt.outdir or os.path.dirname(resolve_path(opt.ldm_ckpt))
    ckpt_name = os.path.splitext(os.path.basename(opt.ldm_ckpt))[0]
    sample_path = os.path.join(outdir, f"samples_{opt.split}_{ckpt_name}")
    os.makedirs(sample_path, exist_ok=True)

    channels = config.model.params.channels
    image_size = config.model.params.image_size
    shape = (channels, image_size, image_size)
    evaluator = OPV2VSegEvaluator(hypes, None, sample_path)

    iou_file_path = os.path.join(sample_path, "iou.txt")
    base_count = 0
    with open(iou_file_path, "w") as iou_file:
        with torch.no_grad():
            with model.ema_scope():
                for batch_id, batch_data in enumerate(tqdm(data_loader, desc="Sampling")):
                    if batch_id % opt.sample_freq != 0:
                        continue

                    batch_data = train_utils.to_device(batch_data, device)
                    conditioning, output_dict, ego_feat = model.cond_stage_model(batch_data["ego"])
                    need_steps = compute_need_steps(opt, output_dict)

                    x_T = None
                    if opt.use_xt:
                        x_T = add_noise(ego_feat, opt.t0, model) if opt.t0 != 0 else ego_feat

                    samples, _ = sampler.sample(
                        S=opt.ddim_steps,
                        conditioning=conditioning,
                        batch_size=get_condition_batch_size(conditioning, opt.batch_size),
                        shape=shape,
                        verbose=False,
                        eta=opt.ddim_eta,
                        x_T=x_T,
                        quantize_x0=opt.qd,
                        need_steps=need_steps,
                    )

                    decoded = model.decode_first_stage(samples)
                    static_map = convert_samples_to_label(decoded)
                    output_dict.update(
                        {
                            "static_map": static_map.unsqueeze(1),
                            "dynamic_map": torch.zeros_like(static_map).unsqueeze(1),
                        }
                    )

                    evaluator.update_statistic(output_dict, batch_data)
                    evaluator.visualize(
                        to_cpu(batch_data),
                        to_cpu(output_dict),
                        base_count,
                        0,
                        split="val_ldm",
                    )
                    base_count += 1

        evaluator.log_statistic(ckpt_name, iou_file)

    print(f"LDM inference results saved to: {sample_path}")


if __name__ == "__main__":
    main()
