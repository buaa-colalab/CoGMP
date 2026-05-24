<div align="center">

<h1>Generative Map Priors for Collaborative BEV Semantic Segmentation</h1>

<div>
    Jiahui Fu<sup>1</sup>&emsp;
    Yue Gong<sup>1</sup>&emsp;
    Luting Wang<sup>1</sup>&emsp;
    Shifeng Zhang<sup>2</sup>&emsp;
    Xu Zhou<sup>2</sup>&emsp;
    Si Liu<sup>1</sup>
</div>
<div>
    <sup>1</sup>Institute of Artificial Intelligence, Beihang University&emsp;
    <sup>2</sup>Sangfor Technologies Inc.
</div>

<div>
    <strong>CVPR 2025</strong>
</div>

<div>
    <h4 align="center">
        <a href="https://openaccess.thecvf.com/content/CVPR2025/papers/Fu_Generative_Map_Priors_for_Collaborative_BEV_Semantic_Segmentation_CVPR_2025_paper.pdf" target="_blank">
        <img src="https://img.shields.io/badge/Paper-CVPR%202025-b31b1b.svg">
        </a>
        <a href="https://buaa-colalab.github.io/cogmp_page/" target="_blank">
        <img src="https://img.shields.io/badge/Project-Page-green">
        </a>
        <a href="#citation">
        <img src="https://img.shields.io/badge/Cite-BibTeX-blue">
        </a>
    </h4>
</div>

<strong>Official implementation of CoGMP for collaborative BEV semantic segmentation.</strong>

<div style="text-align:center">
<img src="assets/teaser.png"  width="100%" height="100%">
</div>

</div>

## Highlights

* CoGMP leverages generative map priors for compact communication and robust fusion.
* EFFC compresses BEV maps into discrete element indices, and SGFF fuses them with conditional diffusion.
* Experiments on OPV2V show a strong performance-communication trade-off.

## Installation

We recommend using `conda` for environment management. The code follows the OPV2V track setup from CoBEVT.

```bash
cd opv2v

conda create -y --name cogmp python=3.7
conda activate cogmp

conda install pytorch==1.11.0 torchvision==0.12.0 cudatoolkit=11.3 -c pytorch
pip install -r requirements.txt

python opencood/utils/setup.py build_ext --inplace
python setup.py develop
```

## Data Preparation

1. Download the original OPV2V dataset and organize it following the [OpenCOOD data tutorial](https://opencood.readthedocs.io/en/latest/md_files/data_intro.html).
2. Download `additional.zip` from the [CoBEVT data folder](https://drive.google.com/drive/folders/1dkDeHlwOVbmgXcDazZvO6TFEZ6V_7WUu?usp=sharing). It contains the BEV semantic segmentation labels that are not included in the original OPV2V release.
3. Unzip `additional.zip` and merge the `additional` folder into the original OPV2V dataset. The folder structure matches the original OPV2V structure.
4. Remove `opv2v/train/2021_09_09_13_20_58`, since this scenario has known camera data issues.
5. Set `OPV2V_DATA_ROOT` to the OPV2V dataset root before training or evaluation:

```bash
export OPV2V_DATA_ROOT=/path/to/opv2v
```

The configs use `${OPV2V_DATA_ROOT}/train` and `${OPV2V_DATA_ROOT}/validate`, so the environment variable must point to the directory that contains `train/` and `validate/`.

## Training

All commands below should be run from `opv2v`. Set `OPV2V_DATA_ROOT` first, and fill the paths listed before each command.

### Train VAE

Before training, choose an output directory:

* `<VAE_LOG_DIR>`: directory for VAE logs and checkpoints.

```bash
python opencood/tools/main.py --base opencood/hypes_yaml/ldm/vae.yaml -t --logdir <VAE_LOG_DIR>
```

The trained VAE checkpoint will be used as `<VAE_CKPT>` in the next stages.

### Train Single-Agent BEV Model

Before training, fill:

* `opencood/hypes_yaml/opcamera/corpbevt_static_vq.yaml`: set `model.args.vae.checkpoint_path` to `<VAE_CKPT>`.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node=4 --use_env opencood/tools/train_camera.py --hypes_yaml ./opencood/hypes_yaml/opcamera/corpbevt_static_vq.yaml
```

The trained BEV model directory will be used as `<BEV_LOG_DIR>` in the next stage.

### Train Multi-Agent CoGMP

Before training, fill:

* `model.params.first_stage_config.params.ckpt_path`: trained VAE checkpoint.
* `model.params.cond_stage_config.params.bev_config_name`: `<BEV_LOG_DIR>/config.yaml`.
* `model.params.cond_stage_config.params.bev_ckpt_path`: `<BEV_LOG_DIR>`.
* `<LDM_LOG_DIR>`: directory for CoGMP/LDM logs and checkpoints.

These fields are in `opencood/hypes_yaml/ldm/ldm.yaml`.

```bash
python opencood/tools/main.py --base opencood/hypes_yaml/ldm/ldm.yaml -t --logdir <LDM_LOG_DIR> --log_type tensorboard
```

## Evaluation

Run inference with the trained LDM config and checkpoint:

```bash
python opencood/tools/inference_ldm.py --config_path <CONFIG_PATH> --ldm_ckpt <LDM_CKPT>
```

Before evaluation, set `OPV2V_DATA_ROOT`. Fill `<CONFIG_PATH>` with the saved CoGMP/LDM config and `<LDM_CKPT>` with the trained diffusion checkpoint.

## Citation

If you find this work useful, please consider citing our paper:

```bibtex
@INPROCEEDINGS{CoGMP,
  author={Fu, Jiahui and Gong, Yue and Wang, Luting and Zhang, Shifeng and Zhou, Xu and Liu, Si},
  title={Generative Map Priors for Collaborative BEV Semantic Segmentation},
  booktitle={CVPR},
  year={2025},
}
```

## License

This project is licensed under the Apache-2.0 License. See [LICENSE](./LICENSE) for more information.

## Acknowledgement

This codebase builds on [CoBEVT](https://github.com/DerrickXuNu/CoBEVT) and [latent-diffusion](https://github.com/CompVis/latent-diffusion). We sincerely thank the authors for their valuable contributions to the community.
