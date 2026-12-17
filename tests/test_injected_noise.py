"""er_sde_cns reports the injected noise its latent holds, and a cached step drops it."""
import types
import unittest

import test_native_moss_spectrum as native
from test_native_moss_spectrum import Sampling, spectrum, torch

cns = native.importlib.import_module(f"{native.PACKAGE}.cns")
STEPS, CACHED = 12, {6, 8, 9}


class Model:
    """x0 set by the step alone; the "DiT feature" of a call is its velocity."""

    def __init__(self, state=None):
        sampling = Sampling(
            types.SimpleNamespace(sampling_settings={"shift": 3.0, "multiplier": 1.0})
        )
        patcher = types.SimpleNamespace(get_model_object=lambda name: sampling)
        self.inner_model = types.SimpleNamespace(model_patcher=patcher)
        torch.manual_seed(0)
        self.x0 = [torch.randn(1, 16, 1, 16, 16) * 0.1 + 1 for _ in range(STEPS)]
        self.state, self.step, self.seen, self.out = state, -1, [], {}

    def __call__(self, x, sigma, **kwargs):
        self.step += 1
        i, s = self.step, float(sigma[0])
        self.seen.append((x, cns.injected_noise()))
        if self.state is None:
            return self.x0[i]
        state, keys = self.state, [0, 1]
        state.step_idx = i
        batch = torch.cat([x, x])
        if i not in CACHED:
            feat = torch.cat([(x - self.x0[i]) / s] * 2)
            spectrum._update_forecasters_from_feature(
                state, feat, batch, keys, True, "test", s
            )
            return self.x0[i]
        v = torch.cat([state.forecasters[k].predict(float(i)) for k in keys])
        out = state.remove_injected_noise(batch - s * v, keys, batch, s)
        self.out[i] = out
        return self.x0[i]


def sample(model, s_noise):
    sampling = model.inner_model.model_patcher.get_model_object("model_sampling")
    t = torch.linspace(1, 0, STEPS + 1)
    sigmas = 3 * t / (1 + 2 * t)
    start = torch.randn(1, 16, 1, 16, 16, generator=torch.Generator().manual_seed(1))
    assert isinstance(sampling, Sampling)
    cns.sample_er_sde_cns(
        model, start, sigmas, extra_args={"seed": 3}, disable=True, s_noise=s_noise
    )
    return model


class InjectedNoiseTest(unittest.TestCase):
    def setUp(self):
        spec = types.SimpleNamespace(recolor=lambda white, sigma: white)
        self.patches = [
            native.patch.object(cns, "_make_recolorer", lambda **kw: spec),
            native.patch.object(cns, "_gamma_family", lambda model: "anima"),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def test_reported_noise_is_the_latents_difference(self):
        noisy, clean = sample(Model(), 1.0), sample(Model(), 0.0)
        self.assertIsNone(noisy.seen[0][1])
        self.assertIsNone(cns.injected_noise())
        for (a, e), (b, none) in list(zip(noisy.seen, clean.seen))[1:]:
            self.assertIsNone(none)
            torch.testing.assert_close(a - b, e, rtol=0, atol=2e-5)

    def test_cached_x0_holds_no_injected_noise(self):
        def state():
            # fp32 history: the bf16 rounding is not what this reads
            return spectrum.SpectrumState(2.0, 0.25, 6, 0.3, 3, 0.1, STEPS)

        keep = native.patch.object(spectrum, "history_feature", lambda h: h)
        with keep:
            noisy, clean = sample(Model(state()), 1.0), sample(Model(state()), 0.0)
        for i in CACHED:
            s = float(3 * (1 - i / STEPS) / (1 + 2 * (1 - i / STEPS)))
            gap = (noisy.out[i] - clean.out[i]).abs().max()
            held = (noisy.seen[i][0] - clean.seen[i][0]).abs().max()
            # the blend's weights sum to about 0.97, which noise_error normalises
            self.assertLess(float(gap), 0.06 * float(held) + 0.06 * s)

    def test_stock_er_sde_is_recorded_and_unchanged(self):
        import comfy.k_diffusion.sampling as kds
        import comfy.samplers
        from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers

        options = {}
        cns.record_er_sde_noise(options)
        wrappers = get_all_wrappers(WrappersMP.OUTER_SAMPLE, options, is_model_options=True)
        t = torch.linspace(1, 0, STEPS + 1)
        sigmas = 3 * t / (1 + 2 * t)
        start = torch.randn(1, 16, 1, 16, 16, generator=torch.Generator().manual_seed(1))

        def run(record, **extra):
            model = Model()

            def outer(noise, latent_image, sampler, sigmas):
                return sampler.sampler_function(
                    model, noise, sigmas, extra_args={"seed": 3}, disable=True,
                    **sampler.extra_options,
                )

            sampler = comfy.samplers.ksampler("er_sde", extra)
            executor = WrapperExecutor.new_executor(outer, wrappers if record else [])
            out = executor.execute(start, None, sampler, sigmas)
            self.assertIs(sampler.sampler_function, kds.sample_er_sde)
            return model, out

        eta = {"noise_scaler": lambda lam: lam * ((lam ** 0.3).exp() + 10.0) ** 0.6, "s_noise": 0.8, "max_stage": 2}
        for extra in ({}, eta):
            (plain, a), (noisy, b) = run(False, **extra), run(True, **extra)
            clean, _ = run(True, **{**extra, "s_noise": 0.0})
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertTrue(all(e is None for _, e in plain.seen + clean.seen))
            self.assertIsNone(noisy.seen[0][1])
            for (x, e), (y, _) in list(zip(noisy.seen, clean.seen))[1:]:
                torch.testing.assert_close(x - y, e, rtol=0, atol=2e-5)
            self.assertIsNone(cns.injected_noise())

    def test_cropped_conditioning_is_left_alone(self):
        token = cns._INJECTED_NOISE.set(torch.ones(1, 16, 1, 16, 16))
        self.addCleanup(cns._INJECTED_NOISE.reset, token)
        self.assertIsNone(spectrum._injected_share(torch.ones(2, 16, 1, 8, 16), 2))
        self.assertIsNotNone(spectrum._injected_share(torch.ones(2, 16, 1, 16, 16), 2))


if __name__ == "__main__":
    unittest.main()
