"""Exercise the DiT patch on CPU, without checkpoints or third-party nodes."""

import types
import unittest
from unittest.mock import patch

from test_native_moss_spectrum import Patcher, spectrum, torch


def make_wrapper(layer):
    dit = types.SimpleNamespace(
        final_layer=layer, t_embedder=None, t_embedding_norm=None, unpatchify=None
    )
    sampling = types.SimpleNamespace(
        timestep=lambda t: t, calculate_denoised=lambda t, noise, x: noise
    )
    model = Patcher(types.SimpleNamespace(diffusion_model=dit, model_sampling=sampling))
    patched = spectrum.apply_dit_spectrum_patch(
        model, steps=10, warmup_steps=3, cheby_degree=1, flex_window=0,
        window_size=2, tail_actual_steps=0,
    )
    return patched.model_options["model_function_wrapper"]


def run_steps(batch, split=False, guidance=False, incomplete=False):
    # One apply_model may run the DiT once per branch, then reassemble the
    # results in input order. Give every image and branch a distinct feature.
    layer = torch.nn.Identity()
    wrapper = make_wrapper(layer)
    cond = [0] if guidance else [0, 1]
    x = torch.arange(1, 1 + batch * len(cond), dtype=torch.float32).view(-1, 1, 1, 1)
    calls, outputs = [], []

    def apply_model(x, t, transformer_options):
        off = transformer_options.get("snapref_off", False)
        calls.append(off)
        if off:
            return layer(-x)
        if incomplete:
            layer(x[:batch])
            return x
        if split:
            return torch.cat([layer(part) for part in x.chunk(len(cond))])
        return layer(x)

    with patch.object(spectrum, "_spectrum_fast_forward", lambda dit, t, feat: layer(feat)), \
            patch.object(spectrum.SpectrumState, "apply_low_hold", lambda self, result, keys: result):
        for sigma in (1.0, 0.9, 0.8, 0.7):
            options = {"uuids": ["positive", "negative"][:len(cond)]}
            args = dict(input=x, timestep=torch.full((len(x),), sigma),
                        cond_or_uncond=cond, c={"transformer_options": options})
            outputs.append(wrapper(apply_model, args))
            if guidance:
                # At CFG 1 the auxiliary evaluation reuses the positive UUID.
                options["snapref_off"] = True
                outputs.append(wrapper(apply_model, args))
    return calls, outputs


class SplitForecastTests(unittest.TestCase):
    def test_split_matches_single_forward_on_first_cached_step(self):
        for batch in (1, 2):
            with self.subTest(batch=batch):
                calls, expected = run_steps(batch)
                self.assertEqual(calls, [False] * 3)
                actual_calls, actual = run_steps(batch, split=True)
                self.assertEqual(actual_calls, calls)
                torch.testing.assert_close(actual[-1], expected[-1])

    def test_incomplete_but_divisible_batch_is_never_forecast(self):
        calls, _ = run_steps(2, incomplete=True)
        self.assertEqual(calls, [False] * 4)

    def test_no_reference_guidance_cannot_train_or_reuse_positive_history(self):
        calls, actual = run_steps(1, guidance=True)
        self.assertEqual(calls, [False, True] * 3 + [True])
        torch.testing.assert_close(actual[-1], -torch.ones_like(actual[-1]))
        self.assertGreater(actual[-2].item(), 0)

    def test_failed_forward_releases_capture_on_shared_layer(self):
        layer = torch.nn.Identity()
        wrapper = make_wrapper(layer)

        def fail(x, t):
            layer(x[:1])
            raise RuntimeError("interrupted")

        args = dict(input=torch.ones(2, 1), timestep=torch.ones(2),
                    cond_or_uncond=[0, 1], c={})
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            wrapper(fail, args)
        self.assertIsNone(spectrum._DIT_CAPTURE.get())
