"""Frozen NDAC, with the same conditional U-Net trained in either geometry."""

import copy
import math
import time
from pathlib import Path

import pytorch_lightning as pl
import soundfile as sf
import torch
import torch.nn.functional as F

from .ablation_models import BandSplitVelocity, real_ncsnpp
from .codec import BLOCK_SAMPLES, CODEBOOKS, SAMPLE_RATE, FlowCodec, flowdec_backbone
from .cyfm_unet import CylindricalUNet
from .data import matched_seed
from .jamendo_ablation import wsd_factor
from .metrics import si_sdr, spectral_loss
from .phase_geometry import PHASE_FLOOR, matched_draw, noise_scale, phase_weight, warped_disk_bridge


HIGHBANDS_HZ = ((1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000))
HIGHBAND_MAGNITUDE_FLOOR = 0.03


class Postfilter(pl.LightningModule):
    def __init__(self, config, geometry, seed=0, provenance=None):
        super().__init__()
        if geometry == "disk":
            geometry = "cartesian"
        if geometry not in {"cartesian", "cylindrical", "warped-disk"}:
            raise ValueError(f"Unknown bridge geometry: {geometry}")
        self.save_hyperparameters()
        self.jamendo = config.get("dataset") == "jamendo"
        self.flowdec_multirate = config.get("flowdec_multirate", False)
        self.flowdec_budget = self.flowdec_multirate or config.get("flowdec_budget", False)
        self.backbone_name = config.get("backbone", "cyfm")
        self.optimizer_recipe = config.get("optimizer_recipe", self.backbone_name)
        self.polar_state = geometry == "cylindrical"
        self.phase_loss = config.get("phase_loss", "unit")
        self.tau_multiplier = config.get("tau_multiplier", 1.0)
        if not math.isfinite(self.tau_multiplier) or self.tau_multiplier <= 0:
            raise ValueError("tau_multiplier must be positive and finite")
        if self.phase_loss not in {"unit", "disk", "state-weighted"}:
            raise ValueError(f"Unknown phase loss: {self.phase_loss}")
        if self.phase_loss != "unit" and not self.polar_state:
            raise ValueError("A separate phase loss requires cylindrical velocity coordinates")
        if (self.phase_loss != "unit" or geometry == "warped-disk") and not self.jamendo:
            raise ValueError("The disk experiments use the Jamendo noise and crop protocol")
        self.codec = FlowCodec(config["checkpoints"], load_backbone=False, configured_noise=self.jamendo)
        self.codec.requires_grad_(False)
        self.highband_loss_weight = config.get("highband_loss_weight", 0.0)
        self.monitor_highbands = config.get("schedule") == "wsd-long"
        if self.highband_loss_weight and (not self.jamendo or not self.polar_state):
            raise ValueError("The high-band endpoint loss requires a cylindrical Jamendo bridge")
        if self.monitor_highbands or self.highband_loss_weight:
            stft = self.codec.features.complex_stft
            self.highband_bins = tuple(slice(math.ceil(low * stft.n_fft / SAMPLE_RATE),
                                             math.ceil(high * stft.n_fft / SAMPLE_RATE))
                                       for low, high in HIGHBANDS_HZ)
        self.register_buffer("start_sigma", self.ablation_sigma(config, seed, provenance), persistent=False)
        if self.phase_loss == "state-weighted":
            calibration = config["phase_calibration"]
            self.phase_weight_mean = calibration["mean_q"]
            if (calibration["version"] != 1 or calibration["codebooks"] != config["codebooks"]
                    or calibration["codec"] != self.codec.identity or calibration["floor"] != PHASE_FLOOR
                    or calibration["tau_multiplier"] != self.tau_multiplier
                    or not PHASE_FLOOR <= self.phase_weight_mean <= 1
                    or (provenance and calibration["manifest_sha256"] != provenance["manifest_sha256"])):
                raise ValueError("Phase calibration does not match this codec, manifest or weight definition")
        channels = 3 if self.polar_state else 2
        architecture = config.get("architecture", "unet")
        # State + coarse condition: [B, 4 or 6, 768, padded_frames].
        if self.backbone_name == "flowdec":
            if geometry != "cartesian":
                raise ValueError("The original FlowDec backbone requires Cartesian inputs")
            self.network = flowdec_backbone()
        elif architecture == "ncsnpp":
            self.network = real_ncsnpp(2 * channels)
        elif architecture == "ncsnpp-full":
            self.network = real_ncsnpp(2 * channels, reduced=False)
        elif architecture in {"band-tcn", "band-attention"}:
            self.network = BandSplitVelocity(2 * channels, attention=architecture == "band-attention",
                                             width=config.get("band_width", 256))
        else:
            self.network = CylindricalUNet(base_channels=config["width"], in_channels=2 * channels,
                                           out_channels=2, velocity_bound=None,
                                           time_embedding_dim=config.get("time_embedding_dim"),
                                           variant=architecture)
        self.ema_network = copy.deepcopy(self.network).requires_grad_(False) if config.get("ema", False) else None
        self.register_buffer("ema_updates", torch.zeros((), dtype=torch.long) if self.ema_network is not None else None)
        if not 0 < config.get("ema_decay", 0.999) < 1:
            raise ValueError("ema_decay must be between zero and one")
        self.rate_index = CODEBOOKS.index(config["codebooks"])
        self.fit_seconds = 0.0
        self.started = None

    def ablation_sigma(self, config, seed, provenance):
        noise = config.get("start_noise", "original")
        sigma = self.codec.sigma
        if noise == "original":
            return None
        if noise == "flat-rms":
            value = sigma.square().mean().sqrt().expand_as(sigma).clone()
        elif noise.startswith("scale:"):
            value = sigma * float(noise.split(":")[1])
        elif noise.startswith("flat:"):
            value = torch.full_like(sigma, float(noise.split(":")[1]))
        elif noise in {"jamendo-raw", "jamendo-matched"}:
            calibration = config["noise_calibration"]
            if (calibration.get("version") != 1 or calibration["codec"] != self.codec.identity
                    or calibration["seed"] != seed or calibration["codebooks"] != config["codebooks"]
                    or (provenance and calibration["manifest_sha256"] != provenance["manifest_sha256"])):
                raise ValueError("Start-noise calibration does not match the training data and codec")
            value = torch.tensor(calibration[noise.removeprefix("jamendo-")], dtype=sigma.dtype)[:, None]
        else:
            raise ValueError(f"Unknown start noise: {noise}")
        if value.shape != sigma.shape or not torch.isfinite(value).all() or (value <= 0).any():
            raise ValueError("Expected a positive finite start-noise scale for each frequency")
        return value

    def train(self, mode=True):
        super().train(mode)
        self.codec.eval()
        if self.ema_network is not None:
            self.ema_network.eval()
        return self

    @torch.no_grad()
    def coarse_audio(self, audio, rates=None):
        # Keep the frozen codec and complex STFT in float32 under mixed precision.
        with torch.autocast(device_type=audio.device.type, enabled=False):
            samples = audio.shape[-1] if self.jamendo else BLOCK_SAMPLES
            _, codes = self.codec.encode(audio.float(), samples)
            if rates is not None:
                return self.codec.coarse_at_rates(codes, rates, samples)
            coarse, _ = self.codec.coarse(codes, CODEBOOKS[self.rate_index], samples)
        return coarse

    @torch.no_grad()
    def prepare(self, audio, coarse=None):
        if coarse is None:
            coarse = self.coarse_audio(audio)
        with torch.autocast(device_type=audio.device.type, enabled=False):
            condition, target, info = self.codec.preprocess(coarse, audio.float())
        return coarse, condition, target, info

    def coordinates(self, value):
        if not self.polar_state:
            return torch.cat((value.real, value.imag), dim=1)
        return torch.cat((value.abs(), value.angle()), dim=1)

    def embedding(self, state):
        if not self.polar_state:
            return state
        amplitude, phase = state[:, :1], state[:, 1:]
        return torch.cat((amplitude, phase.cos(), phase.sin()), dim=1)

    def velocity(self, state, condition, time_value):
        network = self.ema_network if self.ema_network is not None and not self.training else self.network
        if self.backbone_name == "flowdec":
            state = torch.complex(state[:, :1], state[:, 1:])
            condition = torch.complex(condition[:, :1], condition[:, 1:])
            return self.coordinates(network(state, condition, time_value))
        value = torch.cat((self.embedding(state), condition), dim=1)
        return network(value, time_value).float()  # [B, 2, F, T]

    def start(self, condition, seed=None):
        generator = None if seed is None else torch.Generator(device=condition.device).manual_seed(seed)
        noise = torch.randn(condition.shape, dtype=condition.dtype, device=condition.device, generator=generator)
        sigma = self.codec.sigma if self.start_sigma is None else self.start_sigma
        return self.coordinates(condition + sigma * noise), generator

    def matched_start(self, condition, seeds):
        sigma = self.codec.sigma if self.start_sigma is None else self.start_sigma
        start, times = matched_draw(condition, sigma, seeds)
        return self.coordinates(start), times

    def highband_errors(self, estimate_magnitude, reference_magnitude):
        """Per-crop, per-band log-magnitude error in the compressed STFT."""
        delta = ((estimate_magnitude / HIGHBAND_MAGNITUDE_FLOOR).log1p()
                 - (reference_magnitude / HIGHBAND_MAGNITUDE_FLOOR).log1p()).abs()
        return torch.stack([delta[:, :, bins, :].mean((1, 2, 3)) for bins in self.highband_bins], dim=1)

    def velocity_errors(self, condition, target, frames, seed=None, example_seeds=None, include_highband=False):
        if example_seeds is None:
            start, generator = self.start(condition, seed)
            time_value = torch.rand(len(start), device=start.device, generator=generator)
        else:
            start, time_value = self.matched_start(condition, example_seeds)
        t = time_value[:, None, None, None]
        if self.hparams.geometry == "warped-disk":
            state, velocity = warped_disk_bridge(torch.complex(start[:, :1], start[:, 1:]), target, t,
                                                 noise_scale(self.codec.sigma, self.tau_multiplier))
            state, velocity = self.coordinates(state), self.coordinates(velocity)
        else:
            velocity = self.coordinates(target) - start
            if self.polar_state:
                difference = velocity[:, 1:]
                velocity = torch.cat((velocity[:, :1], torch.atan2(difference.sin(), difference.cos())), 1)
            state = start + t * velocity
        prediction = self.velocity(state, self.embedding(self.coordinates(condition)), time_value)
        # Match the original FlowDec reduction in all five Jamendo runs.
        if not self.jamendo:
            prediction, velocity = prediction[..., :frames], velocity[..., :frames]
        errors = (prediction - velocity).square()
        if self.phase_loss != "unit":
            amplitude = state[:, :1] if self.flowdec_budget else state[:, :1, :, :frames]
            if self.phase_loss == "disk":
                weight = amplitude.square()
            else:
                tau = noise_scale(self.codec.sigma, self.tau_multiplier)
                weight = phase_weight(amplitude, tau) / self.phase_weight_mean
            weight = F.pad(weight, (0, errors.shape[-1] - weight.shape[-1]), value=1.0)
            errors = torch.cat((errors[:, :1], errors[:, 1:] * weight), dim=1)
        errors = errors.mean((2, 3))
        if include_highband:
            # The cylindrical bridge is linear in magnitude. Predict its clean endpoint
            # using the remaining time and the same magnitude velocity from flow matching.
            endpoint = state[:, :1, :, :frames] + (1 - t) * prediction[:, :1, :, :frames]
            highband = self.highband_errors(endpoint.clamp_min(0), target[..., :frames].abs()).mean(1)
            return errors, highband
        return errors

    def flow_loss(self, condition, target, frames, seed=None):
        errors = self.velocity_errors(condition, target, frames, seed)
        return errors.sum(1).mean(), errors.mean(0)

    @torch.no_grad()
    def enhance(self, coarse, nfe, seed=0, solver="midpoint"):
        if nfe < 1 or solver not in {"euler", "midpoint"}:
            raise ValueError("Use positive NFE and euler or midpoint")
        # NFE=1 is Euler for both arms; midpoint otherwise needs an even budget.
        midpoint = solver == "midpoint" and nfe != 1
        if midpoint and nfe % 2:
            raise ValueError("Midpoint needs even NFE, except the one-call Euler case")
        with torch.autocast(device_type=coarse.device.type, enabled=False):
            condition, _, (scale, frames, length) = self.codec.preprocess(coarse.float())
            if self.jamendo:
                state, _ = self.matched_start(condition, [seed] * len(coarse))
            else:
                state, _ = self.start(condition, seed)
            embedded = self.embedding(self.coordinates(condition))
            steps = nfe // 2 if midpoint else nfe
            dt = 1.0 / steps
            for index in range(steps):
                t = torch.full((len(state),), index * dt, device=state.device)
                first = self.velocity(state, embedded, t)
                if midpoint:
                    middle = state + 0.5 * dt * first
                    if self.polar_state:
                        middle = torch.cat((middle[:, :1].clamp_min(0), middle[:, 1:]), 1)
                    first = self.velocity(middle, embedded, t + 0.5 * dt)
                state = state + dt * first
                if self.polar_state:
                    phase = state[:, 1:]
                    state = torch.cat((state[:, :1].clamp_min(0), torch.atan2(phase.sin(), phase.cos())), 1)
            if not self.polar_state:
                spectrum = torch.complex(state[:, :1], state[:, 1:])
            else:
                spectrum = torch.polar(state[:, :1], state[:, 1:])
            waveform = self.codec.features.invert(spectrum[..., :frames], orig_length=length) * scale
        if not torch.isfinite(waveform).all():
            raise FloatingPointError("Non-finite postfilter reconstruction")
        return waveform

    def training_step(self, audio, batch_idx):
        if self.jamendo:
            if len(audio) == 3:
                audio, coarse, seeds = audio
            else:
                audio, seeds = audio
                coarse = None
            example_seeds = seeds.tolist()
            if self.flowdec_multirate:
                rates = [matched_seed("flowdec-codebooks", seed) % len(CODEBOOKS) for seed in example_seeds]
                coarse = self.coarse_audio(audio, torch.tensor(rates, device=audio.device))
            _, condition, target, info = self.prepare(audio, coarse)
            result = self.velocity_errors(condition, target, info[1], example_seeds=example_seeds,
                                          include_highband=bool(self.highband_loss_weight))
            errors, highband = result if self.highband_loss_weight else (result, None)
            flow_sum = errors.masked_fill(seeds[:, None] < 0, 0).sum()
            loader = self.trainer.train_dataloader
            accumulate = self.trainer.accumulate_grad_batches
            window, microbatch = divmod(batch_idx, accumulate)
            world_size = self.trainer.world_size
            window_size = loader.batch_size * accumulate * world_size
            count = window_size
            if not self.flowdec_budget:
                count = min(window_size, len(loader.dataset) - window * window_size)
            if microbatch == 0:
                self.update_loss_sum = flow_sum.detach().clone()
            else:
                self.update_loss_sum += flow_sum.detach()
            if microbatch == accumulate - 1:
                self.log("train/flow_loss", self.update_loss_sum * (world_size / count),
                         on_step=True, on_epoch=False, sync_dist=True, batch_size=1)
            loss_sum = flow_sum
            if highband is not None:
                highband_sum = highband.masked_fill(seeds < 0, 0).sum()
                if microbatch == 0:
                    self.update_highband_sum = highband_sum.detach().clone()
                else:
                    self.update_highband_sum += highband_sum.detach()
                if microbatch == accumulate - 1:
                    self.log("train/highband_endpoint", self.update_highband_sum * (world_size / count),
                             on_step=True, on_epoch=False, sync_dist=True, batch_size=1)
                loss_sum = flow_sum + self.highband_loss_weight * highband_sum
            # Lightning divides by accumulate and DDP averages across ranks.
            # Every real crop in an update gets equal weight, including the epoch tail.
            return loss_sum * (world_size * accumulate / count)
        _, condition, target, info = self.prepare(audio)
        # Separate RNG from model initialisation; both geometries see matched draws.
        seed = self.hparams.seed + self.current_epoch * 10000019 + batch_idx * self.trainer.world_size + self.global_rank
        loss, components = self.flow_loss(condition, target, info[1], seed)
        self.log("train/flow_loss", loss, on_step=True, on_epoch=True, sync_dist=True, batch_size=len(audio))
        for index, value in enumerate(components):
            self.log(f"train/coordinate_{index}_mse", value, on_epoch=True, sync_dist=True, batch_size=len(audio))
        return loss

    def validation_step(self, audio, batch_idx):
        if self.jamendo:
            self.jamendo_validation_step(audio, batch_idx)
            return
        coarse, condition, target, info = self.prepare(audio)
        if batch_idx == 0 and self.started is not None:
            elapsed = self.fit_seconds + time.monotonic() - self.started
            self.log("timing/fit_seconds", elapsed, sync_dist=True, batch_size=1)
        seed = 1000000 + self.hparams.seed + batch_idx * self.trainer.world_size + self.global_rank
        loss, _ = self.flow_loss(condition, target, info[1], seed)
        self.log("val/flow_loss", loss, sync_dist=True, batch_size=len(audio))
        if batch_idx >= self.hparams.config["metric_batches"]:
            return
        self.log("val/ndac_spectral", spectral_loss(audio, coarse).mean(), sync_dist=True, batch_size=len(audio))
        for nfe in self.hparams.config["validation_nfe"]:
            output = self.enhance(coarse, nfe, seed, self.hparams.config["solver"])
            distortion = spectral_loss(audio, output).mean()
            self.log(f"val/spectral_nfe{nfe}", distortion, sync_dist=True, batch_size=len(audio))
            self.log(f"val/si_sdr_nfe{nfe}", si_sdr(audio, output).mean(), sync_dist=True, batch_size=len(audio))
            if nfe == self.hparams.config["checkpoint_nfe"]:
                self.log("val/spectral", distortion, sync_dist=True, batch_size=len(audio))
            if batch_idx == 0 and not self.trainer.sanity_checking:
                self.log_audio(audio, coarse, output, "val", nfe)

    def on_validation_epoch_start(self):
        if self.jamendo:
            self.validation_totals = torch.zeros(
                (1 + len(self.hparams.config["validation_nfe"]), 2), device=self.device, dtype=torch.float64
            )
            if self.monitor_highbands:
                self.validation_highbands = torch.zeros(
                    (1 + len(self.hparams.config["validation_nfe"]), len(HIGHBANDS_HZ)),
                    device=self.device, dtype=torch.float64,
                )

    def jamendo_validation_step(self, batch, batch_idx):
        config = self.hparams.config
        audio, tracks = batch
        track = tracks[0]
        if not track or self.global_step % config["validate_every"]:
            return
        coarse = self.coarse_audio(audio)
        self.validation_totals[0, 0] += spectral_loss(audio, coarse).sum()
        self.validation_totals[0, 1] += 1
        if self.monitor_highbands:
            with torch.autocast(device_type=audio.device.type, enabled=False):
                coarse_stft, reference, (scale, frames, _) = self.codec.preprocess(coarse, audio.float())
                reference_magnitude = reference[..., :frames].abs()
                self.validation_highbands[0] += self.highband_errors(
                    coarse_stft[..., :frames].abs(), reference_magnitude
                ).sum(0)
        for index, nfe in enumerate(config["validation_nfe"], start=1):
            for sample_seed in config["evaluation_seeds"]:
                seed = matched_seed("evaluation", track, sample_seed)
                output = self.enhance(coarse, nfe, seed, config["solver"])
                self.validation_totals[index, 0] += spectral_loss(audio, output).sum()
                self.validation_totals[index, 1] += si_sdr(audio, output).sum()
                if self.monitor_highbands:
                    with torch.autocast(device_type=audio.device.type, enabled=False):
                        estimate = self.codec.features(output.float() / scale).abs()
                        self.validation_highbands[index] += self.highband_errors(
                            estimate, reference_magnitude
                        ).sum(0)
                if batch_idx == 0 and nfe == config["checkpoint_nfe"] and sample_seed == config["evaluation_seeds"][0]:
                    self.log_audio(audio, coarse, output, "val", nfe)

    def on_validation_epoch_end(self):
        config = self.hparams.config
        if not self.jamendo or self.global_step % config["validate_every"]:
            return
        totals = self.trainer.strategy.reduce(self.validation_totals, reduce_op="sum")
        self.log("val/ndac_spectral", totals[0, 0] / totals[0, 1])
        if self.hparams.config.get("ablation_arm"):
            self.log("val/crop_slots", float(self.global_step * self.hparams.config["effective_batch"]))
        count = totals[0, 1] * len(config["evaluation_seeds"])
        if self.monitor_highbands:
            highbands = self.trainer.strategy.reduce(self.validation_highbands, reduce_op="sum")
            for (low, high), error in zip(HIGHBANDS_HZ, highbands[0] / totals[0, 1]):
                self.log(f"val/ndac_highband_{low}_{high}hz", error)
            for nfe, per_band in zip(config["validation_nfe"], highbands[1:] / count):
                for (low, high), error in zip(HIGHBANDS_HZ, per_band):
                    self.log(f"val/highband_{low}_{high}hz_nfe{nfe}", error)
        for index, nfe in enumerate(config["validation_nfe"], start=1):
            spectral, sdr = totals[index] / count
            self.log(f"val/spectral_nfe{nfe}", spectral)
            self.log(f"val/si_sdr_nfe{nfe}", sdr)
            if nfe == config["checkpoint_nfe"]:
                self.log("val/spectral", spectral)

    def log_audio(self, original, coarse, output, stage, nfe):
        if self.global_rank != 0:
            return
        import wandb
        directory = Path(self.trainer.default_root_dir) / "audio" / f"{stage}_{self.global_step:08d}"
        directory.mkdir(parents=True, exist_ok=True)
        examples = {}
        for label, value in (("original", original), ("ndac", coarse), (f"nfe{nfe}", output)):
            waveform = value[0, 0].float().cpu().numpy()
            sf.write(directory / f"{label}.wav", waveform, SAMPLE_RATE, subtype="FLOAT")
            examples[f"audio/{stage}/{label}"] = wandb.Audio(waveform, sample_rate=SAMPLE_RATE)
        if self.logger:
            self.logger.experiment.log({**examples, "trainer/global_step": self.global_step})

    def test_step(self, audio, batch_idx):
        if audio.shape[-1] % BLOCK_SAMPLES:
            raise ValueError("Test audio must contain whole two-second blocks")
        coarse_blocks = [self.prepare(block)[0] for block in audio.split(BLOCK_SAMPLES, dim=-1)]
        coarse = torch.cat(coarse_blocks, dim=-1)
        self.log("test/ndac_spectral", spectral_loss(audio, coarse).mean(), sync_dist=True, batch_size=len(audio))
        for nfe in self.hparams.config["evaluation_nfe"]:
            seed = 2000000 + self.hparams.seed + batch_idx * self.trainer.world_size + self.global_rank
            output = torch.cat([self.enhance(block, nfe, seed + index * 10007, self.hparams.config["solver"])
                                for index, block in enumerate(coarse_blocks)], dim=-1)
            self.log(f"test/spectral_nfe{nfe}", spectral_loss(audio, output).mean(), sync_dist=True, batch_size=len(audio))
            self.log(f"test/si_sdr_nfe{nfe}", si_sdr(audio, output).mean(), sync_dist=True, batch_size=len(audio))
            if batch_idx == 0:
                self.log_audio(audio, coarse, output, "test", nfe)

    def on_train_epoch_end(self):
        peak = torch.cuda.max_memory_allocated(self.device) / 1024 ** 3
        self.log("gpu/peak_allocated_gb", peak, sync_dist=True, reduce_fx="max", batch_size=1)
        if self.ema_updates is not None:
            self.log("ema/updates", self.ema_updates.float(), sync_dist=True, batch_size=1)
        if self.hparams.config.get("smoke"):
            print(f"Smoke rank {self.global_rank}: peak allocated {peak:.2f} GiB", flush=True)

    def on_test_epoch_end(self):
        peak = torch.cuda.max_memory_allocated(self.device) / 1024 ** 3
        self.log("test/gpu_peak_allocated_gb", peak, sync_dist=True, reduce_fx="max", batch_size=1)

    @property
    def trainable_parameters(self):
        return sum(p.numel() for p in self.network.parameters() if p.requires_grad)

    def configure_optimizers(self):
        if self.optimizer_recipe == "flowdec":
            return torch.optim.Adam(self.network.parameters(), lr=1e-4)
        if self.jamendo:
            optimizer = torch.optim.AdamW(self.network.parameters(), lr=2e-4, weight_decay=1e-4)
            schedule = self.hparams.config.get("schedule")
            if schedule in {"wsd", "wsd-long"}:
                batch = self.hparams.config["effective_batch"]
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: wsd_factor(step, batch, schedule))
                return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.hparams.config["max_epochs"], eta_min=1e-6
            )
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
        return torch.optim.AdamW(self.network.parameters(), lr=self.hparams.config["lr"], weight_decay=0)

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        if self.ema_network is not None:
            # Update after the optimizer and before checkpoint callbacks run.
            decay = self.hparams.config.get("ema_decay", 0.999)
            with torch.no_grad():
                for averaged, current in zip(self.ema_network.parameters(), self.network.parameters()):
                    averaged.lerp_(current.detach(), 1 - decay)
                for averaged, current in zip(self.ema_network.buffers(), self.network.buffers()):
                    averaged.copy_(current)
                self.ema_updates.add_(1)

    def on_fit_start(self):
        self.started = time.monotonic()
        torch.cuda.reset_peak_memory_stats(self.device)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["source_codec"] = self.codec.identity
        checkpoint["trainable_parameters"] = self.trainable_parameters
        checkpoint["evaluation_weights"] = "ema" if self.ema_network is not None else "raw"
        checkpoint["fit_seconds"] = self.fit_seconds + (time.monotonic() - self.started if self.started else 0)

    def on_load_checkpoint(self, checkpoint):
        if checkpoint["source_codec"] != self.codec.identity:
            raise ValueError("NDAC or source feature/noise checkpoint changed")
        if checkpoint["hyper_parameters"].get("provenance") != self.hparams.provenance:
            raise ValueError("Training data or experiment settings changed while resuming")
        self.fit_seconds = checkpoint.get("fit_seconds", 0.0)
        self.checkpoint_step = checkpoint.get("global_step")
