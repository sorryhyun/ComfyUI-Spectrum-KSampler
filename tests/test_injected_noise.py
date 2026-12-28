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
            spectrum._update_forecasters_from_features(
                state, [feat], batch, keys, True, "test", s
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

    def test_moss_paths_remove_the_noise_and_hold_the_packed_low_band(self):
        import test_moss_forecast_reuse as custom

        feature_forecast = native.importlib.import_module(f"{native.PACKAGE}.feature_forecast")
        noise = torch.randn(1, 4, 2, 3, generator=torch.Generator().manual_seed(2))
        low_band = feature_forecast.moss_low_band
        x, low = torch.randn(1, 4, 2, 3), torch.randn(1, 4, 2, 3)
        torch.testing.assert_close(low_band(x, low, 1.0), low)
        grid = cns._unpatchify(low_band(x, low, 0.5))
        torch.testing.assert_close(
            spectrum.replace_low_band(grid, cns._unpatchify(low), 0.5), grid
        )

        calls = []
        def seen_remove(state, denoised, keys, input_x, sigma):
            out = remove(state, denoised, keys, input_x, sigma)
            calls.append(("remove", float((out - denoised).abs().max())))
            return out

        def seen_hold(state, denoised, keys):
            self.assertEqual(state.low_band.__name__, "moss_low_band")
            out = hold(state, denoised, keys)
            calls.append(("hold", float((out - denoised).abs().max())))
            return out

        def custom_run():
            model = custom.moss.apply_moss_spectrum_patch(
                custom.ToyPatcher(), steps=8, warmup_steps=3, tail_actual_steps=2,
                cheby_degree=1, history_size=8, window_size=10, flex_window=0, compile=False,
            )
            with torch.inference_mode():
                for sigma in (1.0, 0.9, 0.8, 0.7):
                    custom.run_step(model, sigma)
            return model

        def native_run():
            model = native.accelerated()
            native.run_sample(
                model, body=lambda: [native.run_step(model, s) for s in (1.0, 0.9, 0.8, 0.7)]
            )
            return model

        from comfy.patcher_extension import WrappersMP

        for run, shape in ((custom_run, noise), (native_run, noise.repeat(1, 2, 1, 1))):
            module = custom.spectrum if run is custom_run else spectrum
            module_cns = custom.cns if run is custom_run else cns
            # each package copy's own functions: they read that copy's noise
            remove = module.SpectrumState.remove_injected_noise
            hold = module.SpectrumState.apply_low_hold
            token = module_cns._INJECTED_NOISE.set(shape)
            calls.clear()
            try:
                with native.patch.object(module.SpectrumState, "remove_injected_noise", seen_remove), \
                     native.patch.object(module.SpectrumState, "apply_low_hold", seen_hold):
                    model = run()
            finally:
                module_cns._INJECTED_NOISE.reset(token)
            self.assertEqual([name for name, _ in calls], ["remove", "hold"])
            self.assertTrue(all(change > 1e-4 for _, change in calls), calls)
            wrappers = model.model_options["transformer_options"]["wrappers"]
            self.assertIn("spectrum_record_er_sde", wrappers[WrappersMP.OUTER_SAMPLE])

    def test_cropped_conditioning_is_left_alone(self):
        token = cns._INJECTED_NOISE.set(torch.ones(1, 16, 1, 16, 16))
        self.addCleanup(cns._INJECTED_NOISE.reset, token)
        self.assertIsNone(spectrum._injected_share(torch.ones(2, 16, 1, 8, 16), 2))
        self.assertIsNotNone(spectrum._injected_share(torch.ones(2, 16, 1, 16, 16), 2))


if __name__ == "__main__":
    unittest.main()
