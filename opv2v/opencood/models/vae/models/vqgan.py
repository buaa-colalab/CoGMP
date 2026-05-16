import torch
import torch.nn.functional as F
import pytorch_lightning as pl

from opencood.models.vae.modules.diffusionmodules.model import Encoder, Decoder
from opencood.models.vae.modules.vqvae.quantize import VectorQuantizer2 as VectorQuantizer


def instantiate_from_config(config):
    if "target" not in config:
        raise KeyError("Expected key `target` to instantiate.")
    module, cls = config["target"].rsplit(".", 1)
    return getattr(__import__(module, fromlist=[cls]), cls)(**config.get("params", dict()))


class VQSegmentationModel(pl.LightningModule):
    def __init__(
        self,
        ddconfig,
        lossconfig,
        n_embed,
        embed_dim,
        n_labels,
        ckpt_path=None,
        ignore_keys=[],
        image_key="image",
        monitor=None,
        remap=None,
        sane_index_shape=False,
    ):
        super().__init__()
        self.image_key = image_key
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.loss = instantiate_from_config(lossconfig)
        self.quantize = VectorQuantizer(
            n_embed,
            embed_dim,
            beta=0.25,
            remap=remap,
            sane_index_shape=sane_index_shape,
        )
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.register_buffer("colorize", torch.randn(3, n_labels, 1, 1))
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        if monitor is not None:
            self.monitor = monitor

    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for key in keys:
            for ignore_key in ignore_keys:
                if key.startswith(ignore_key):
                    print("Deleting key {} from state_dict.".format(key))
                    del sd[key]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        quant, emb_loss, info = self.quantize(h)
        return quant, emb_loss, info

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        return self.decoder(quant)

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff

    def get_input(self, batch, key):
        x = batch[key]
        if len(x.shape) == 3:
            x = x[..., None]
        if x.shape[-1] == self.colorize.shape[1]:
            x = x.permute(0, 3, 1, 2)
        return x.to(memory_format=torch.contiguous_format).float()

    def configure_optimizers(self):
        lr = self.learning_rate
        return torch.optim.Adam(
            list(self.encoder.parameters())
            + list(self.decoder.parameters())
            + list(self.quantize.parameters())
            + list(self.quant_conv.parameters())
            + list(self.post_quant_conv.parameters()),
            lr=lr,
            betas=(0.5, 0.9),
        )

    def training_step(self, batch, batch_idx):
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        loss, log_dict = self.loss(qloss, x, xrec, split="train")
        self.log_dict(log_dict, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        loss, log_dict = self.loss(qloss, x, xrec, split="val")
        total_loss = log_dict["val/total_loss"]
        log_dict = {k: v for k, v in log_dict.items() if k != "val/total_loss"}
        self.log_dict(log_dict, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        self.log("val/total_loss", total_loss, prog_bar=True, logger=True,
                 on_step=True, on_epoch=True, sync_dist=True)
        return loss

    @torch.no_grad()
    def log_images(self, batch, **kwargs):
        x = self.get_input(batch, self.image_key).to(self.device)
        xrec, _ = self(x)
        if x.shape[1] > 3:
            xrec = torch.argmax(xrec, dim=1, keepdim=True)
            xrec = F.one_hot(xrec, num_classes=x.shape[1])
            xrec = xrec.squeeze(1).permute(0, 3, 1, 2).float()
            x = self.to_rgb(x)
            xrec = self.to_rgb(xrec)
        return {"inputs": x, "reconstructions": xrec}

    def to_rgb(self, x):
        x = F.conv2d(x, weight=self.colorize)
        return 2.0 * (x - x.min()) / (x.max() - x.min()) - 1.0
