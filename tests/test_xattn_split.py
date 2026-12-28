"""xattn_boost when a DIFFUSION_MODEL wrapper splits the CFG batch, on a tiny Anima (CPU)."""

import types
import unittest
from unittest.mock import patch

from test_native_moss_spectrum import (
    Patcher, Sampling, WrappersMP, spectrum, torch,
)

import comfy.ops
from comfy.ldm.anima.model import Anima


def tiny_anima():
    torch.manual_seed(0)
    dit = Anima(
        max_img_h=16, max_img_w=16, max_frames=1, in_channels=4, out_channels=4,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=False, model_channels=64,
        num_blocks=2, num_heads=4, crossattn_emb_channels=1024, pos_emb_cls="rope3d",
        use_adaln_lora=True, adaln_lora_dim=8, dtype=torch.float32, device="cpu",
        operations=comfy.ops.manual_cast,
    ).eval()
    with torch.no_grad():
        for p in dit.parameters():
            p.normal_(0, 0.1)
    return dit


def split_wrapper(executor, x, timesteps, context, *args, **kwargs):
    """One forward per conditioning with sliced options, as SnapRef does."""
    options = kwargs["transformer_options"]
    tags = options["cond_or_uncond"]
    n = x.shape[0] // len(tags)
    out = []
    for i, tag in enumerate(tags):
        sl = slice(i * n, (i + 1) * n)
        part = {**options, "cond_or_uncond": [tag], "uuids": [options["uuids"][i]]}
        out.append(executor(x[sl], timesteps[sl], context[sl], *args,
                            **{**kwargs, "transformer_options": part}))
    return torch.cat(out)


class Base:
    def __init__(self, dit):
        self.diffusion_model = dit
        self.model_sampling = Sampling(types.SimpleNamespace(
            sampling_settings={"shift": 3.0, "multiplier": 1.0}))

    def apply_model(self, x, sigma, c_crossattn, transformer_options):
        out = self.diffusion_model(x, self.model_sampling.timestep(sigma).float(),
                                   c_crossattn, transformer_options=transformer_options)
        return self.model_sampling.calculate_denoised(sigma, out, x)


SIGMAS = (1.0, 0.95, 0.9, 0.6, 0.5)  # the last two are below the boost band


def render(dit, batch, boost, renorm="img", split=False, reference_free=None, cfg1=False):
    """Every model output of a short run through ``spectrum_sample``."""
    model = Patcher(Base(dit))
    model.load_device = torch.device("cpu")
    if split:
        model.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "split", split_wrapper)
    tags = [0] if cfg1 else [0, 1]
    generator = torch.Generator().manual_seed(1)
    noise = torch.randn(batch, 4, 1, 8, 8, generator=generator)
    text = {t: torch.randn(1, 6, 1024, generator=generator) for t in (0, 1)}
    uuids = {0: "positive", 1: "negative"}
    main, extra = [], []

    def fake_sample(m, *args, **kwargs):
        wrapper = m.model_options["model_function_wrapper"]
        base = m.model_options["transformer_options"]

        def call(branches, shown, sigma, **flags):
            rows = batch * len(branches)
            return wrapper(m.model.apply_model, dict(
                input=noise.repeat(len(branches), 1, 1, 1, 1),
                timestep=torch.full((rows,), sigma), cond_or_uncond=shown,
                c=dict(c_crossattn=torch.cat([text[b].expand(batch, -1, -1) for b in branches]),
                       transformer_options={**base, **flags, "cond_or_uncond": shown,
                                            "uuids": [uuids[b] for b in branches]})))

        for sigma in SIGMAS:
            main.append(call(tags, tags, sigma))
            if reference_free is not None:
                # calc_cond_batch([cond]) tags its only conditioning 0
                extra.append(call([reference_free], [0], sigma, snapref_off=True))
        return noise

    with torch.no_grad(), \
            patch.object(spectrum.comfy.sample, "sample", fake_sample), \
            patch.object(spectrum.comfy.sample, "prepare_noise", lambda *a: noise), \
            patch.object(spectrum.comfy.sample, "fix_empty_latent_channels", lambda m, x, *a: x), \
            patch.object(spectrum.latent_preview, "prepare_callback", lambda *a: None):
        spectrum.spectrum_sample(
            model, 0, len(SIGMAS), 1.0 if cfg1 else 4.0, "euler", "simple", [], [],
            {"samples": noise}, 1.0, 2.0, 0.0, len(SIGMAS), 0.3, 1, 0.1,
            dcw_mode="off", xattn_boost=boost, xattn_boost_renorm=renorm,
        )
    return torch.stack(main), (torch.stack(extra) if extra else None)


class XattnSplitTests(unittest.TestCase):
    def test_split_batch_is_boosted_like_a_full_one(self):
        for batch in (1, 2, 3):
            for renorm in ("img", "tok", "off"):
                with self.subTest(batch=batch, renorm=renorm):
                    dit = tiny_anima()
                    plain, _ = render(dit, batch, 1.0)
                    full, _ = render(dit, batch, 2.0, renorm)
                    split, _ = render(dit, batch, 2.0, renorm, split=True)
                    torch.testing.assert_close(split, full, rtol=1e-4, atol=1e-5)
                    # cond rows are boosted at high sigma, uncond rows never
                    moved = (split - plain).abs().amax(dim=(2, 3, 4, 5))
                    self.assertGreater(moved[:3, :batch].min().item(), 1e-3)
                    self.assertLess(moved[:3, batch:].max().item(), 1e-5)
                    self.assertLess(moved[3:].max().item(), 1e-5)

    def test_reference_free_call_is_boosted_as_its_own_branch(self):
        for batch in (1, 2):
            for split in (False, True):
                with self.subTest(batch=batch, split=split):
                    dit = tiny_anima()
                    plain, _ = render(dit, batch, 1.0)
                    main, extra = render(dit, batch, 2.0, split=split, reference_free=1)
                    torch.testing.assert_close(extra, plain[:, batch:], rtol=1e-4, atol=1e-5)
                    # CFG 1: the extra call is the positive one, boosted like the main call
                    main, extra = render(dit, batch, 2.0, split=split, reference_free=0, cfg1=True)
                    torch.testing.assert_close(extra, main, rtol=1e-4, atol=1e-5)

    def test_gain_is_neutral_after_the_run(self):
        dit = tiny_anima()
        render(dit, 2, 2.0, split=True)
        for block in dit.blocks:
            self.assertEqual(block._xattn_gain.shape, (1, 1, 1, 1, 1))
            self.assertEqual(block._xattn_gain.item(), 1.0)
            self.assertEqual(block.cross_attn._xattn_gain.item(), 1.0)
            self.assertFalse(block._xattn_renorm)
