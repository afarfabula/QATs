"""CPU coverage for the OFQ rounding curriculum and its launcher wiring."""

import importlib
import importlib.util
import io
import math
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
OFQ_SRC = ROOT / "third_party" / "OFQ" / "src"


def setUpModule():
    # Point package imports at the real quantizers without registering OFQ's model zoo.
    packages = {}
    for name, path in (("src", OFQ_SRC), ("src.quantization", OFQ_SRC / "quantization")):
        package = ModuleType(name)
        package.__path__ = [str(path)]
        packages[name] = package
    imports = patch.dict(sys.modules, packages)
    imports.start()
    unittest.addModuleCleanup(imports.stop)
    global curriculum, lsq, statsq
    curriculum = importlib.import_module("src.quantization.subgrid_staircase")
    lsq = importlib.import_module("src.quantization.quantizer.lsq")
    statsq = importlib.import_module("src.quantization.quantizer.statsq")


def load_launcher():
    if importlib.util.find_spec("timm") is not None:
        return importlib.import_module("qat_launch")

    # These imports are only used outside the CLI/config paths under test.
    timm_modules = {"timm": ModuleType("timm")}
    for name, symbols in {
        "data": "AugMixDataset FastCollateMixup Mixup create_dataset create_loader resolve_data_config",
        "loss": "JsdCrossEntropy LabelSmoothingCrossEntropy SoftTargetCrossEntropy",
        "models": "create_model load_checkpoint model_parameters safe_model_name",
        "utils": "AverageMeter NativeScaler accuracy dispatch_clip_grad get_state_dict random_seed reduce_tensor setup_default_logging",
    }.items():
        module = ModuleType(f"timm.{name}")
        for symbol in symbols.split():
            setattr(module, symbol, Mock(side_effect=AssertionError(f"unexpected timm call: {symbol}")))
        timm_modules[module.__name__] = module
    with patch.dict(sys.modules, timm_modules):
        return importlib.import_module("qat_launch")


def initialized_lsq(cls, bit=2, all_positive=False, per_channel=False, scales=(0.5,)):
    # Model the state after OFQ's CUDA-only LSQ calibration.
    quantizer = cls(bit, all_positive=all_positive, per_channel=per_channel)
    quantizer.s = nn.Parameter(torch.tensor(scales))
    quantizer.initialized_alpha = True
    return quantizer


def reference_lsq(quantizer, x, scale):
    x = x / scale
    if quantizer.bit == 1 and not quantizer.all_positive:
        x = x.clamp(quantizer.thd_neg, quantizer.thd_pos)
        signed = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
        return ((signed - x).detach() + x) * scale
    x = x.clamp(quantizer.thd_neg, quantizer.thd_pos)
    return ((x.round() - x).detach() + x) * scale


def statsq_scaled(weights, *, four_dim=False, scale_ratio=1.0):
    magnitudes = weights.detach().abs()
    if four_dim:
        scale = 2 * magnitudes.mean(dim=3, keepdim=True).mean(dim=1, keepdim=True).mean(dim=0, keepdim=True)
    elif weights.ndim == 3:
        scale = 2 * magnitudes.mean(dim=-1, keepdim=True).mean(dim=0, keepdim=True)
    else:
        scale = 2 * magnitudes.mean(dim=1, keepdim=True)
    scale = scale * scale_ratio
    return scale, (weights.detach() / scale).clamp(-1.0, 1.0 - 1e-6)


def reference_statsq(weights, bit, *, four_dim=False, cga=False, scale_ratio=1.0):
    scale, clipped = statsq_scaled(weights, four_dim=four_dim, scale_ratio=scale_ratio)
    if bit == 0 and not (four_dim or cga):
        rounded = clipped.round()
    else:
        n = float(2 ** (bit - 1))
        rounded = ((clipped * n - 0.5).round() + 0.5) / n
    return scale * rounded - weights.detach() + weights


class SubgridStaircaseTest(unittest.TestCase):
    def assertExact(self, actual, expected):
        self.assertEqual((actual - expected).abs().max().item(), 0.0)

    def activation_inputs(self):
        values = torch.linspace(-0.92, 0.93, 24)
        for cls in (lsq.LsqQuantizer, lsq.LsqQuantizer4v):
            for bit in (0, 1, 2, 3):
                for positive in (False, True):
                    quantizer = initialized_lsq(cls, bit, positive)
                    yield quantizer, values.reshape(2, 3, 4), quantizer.s
        head_input = initialized_lsq(lsq.LsqQuantizer4head_input)
        yield head_input, values.reshape(2, 2, 3, 2), head_input.s
        for cls in (lsq.LsqQuantizer4img, lsq.LsqQuantizer_only_headwise):
            quantizer = initialized_lsq(cls, per_channel=True, scales=(0.5, 0.375))
            yield quantizer, values.reshape(2, 2, 3, 2), quantizer.s.view(1, 2, 1, 1)

    def weight_inputs(self):
        values = torch.linspace(-0.91, 0.93, 48)
        for cls, shapes in (
            (statsq.StatsQuantizer, ((6, 8), (2, 3, 8))),
            (statsq.StatsQuantizer_4d, ((2, 2, 3, 4),)),
            (statsq.StatsQuantizer_specific_4_qkreparam_cga, ((6, 8), (2, 3, 8))),
        ):
            for bit in (0, 2, 3, 4):
                quantizer = cls(bit, False)
                quantizer.aoq_scale_ratio = 0.8
                for shape in shapes:
                    yield quantizer, values.reshape(shape)

    def test_strict_identity(self):
        strict = curriculum.compute_round_curriculum_state(0, 60, "none")
        self.assertEqual(strict, curriculum.RoundCurriculumState(False, "none", -1, 1, 1, 0.0, 1.0))
        for quantizer, x, scale in self.activation_inputs():
            with self.subTest(quantizer=type(quantizer).__name__, bit=quantizer.bit, positive=quantizer.all_positive):
                curriculum.set_model_round_curriculum_state(quantizer, strict)
                actual = quantizer(x)
                self.assertExact(actual, reference_lsq(quantizer, x, scale))
        for quantizer, weight in self.weight_inputs():
            with self.subTest(quantizer=type(quantizer).__name__, bit=quantizer.num_bits, shape=weight.shape):
                curriculum.set_model_round_curriculum_state(quantizer, strict)
                self.assertExact(quantizer(weight), reference_statsq(
                    weight, quantizer.num_bits,
                    four_dim=isinstance(quantizer, statsq.StatsQuantizer_4d),
                    cga=isinstance(quantizer, statsq.StatsQuantizer_specific_4_qkreparam_cga),
                    scale_ratio=quantizer.aoq_scale_ratio,
                ))

    def test_statsq_bit_exact_subgrids(self):
        weight = torch.linspace(-1.0, 1.1, 240).reshape(3, 4, 20)
        scale, clipped = statsq_scaled(weight)
        for cls in (statsq.StatsQuantizer, statsq.StatsQuantizer_specific_4_qkreparam_cga):
            target = cls(2, False)
            for div, bit in ((4, 4), (2, 3), (1, 2), (None, None)):
                with self.subTest(quantizer=cls.__name__, div=div):
                    target.set_round_curriculum_state(True, high_div=div, high_prob=1.0)
                    if bit is None:
                        self.assertLess((target(weight) - scale * clipped).abs().max().item(), 1e-6)
                    else:
                        self.assertExact(target(weight), cls(bit, False)(weight))
                    self.assertExact(target.s, scale.squeeze())

    def test_eval_is_strict(self):
        pairs = [(quantizer, x) for quantizer, x, _ in self.activation_inputs()]
        pairs.extend(self.weight_inputs())
        for quantizer, x in pairs:
            with self.subTest(quantizer=type(quantizer).__name__):
                quantizer.eval()
                expected = quantizer(x)
                quantizer.set_round_curriculum_state(True, high_div=None, low_div=4, high_prob=0.99)
                with patch("torch.rand", side_effect=AssertionError("eval must not sample")):
                    self.assertExact(quantizer(x), expected)
                self.assertTrue(quantizer._curriculum_enabled)

    def test_scope_isolation(self):
        acts = [cls(2) for cls in (
            lsq.LsqQuantizer, lsq.LsqQuantizer4v, lsq.LsqQuantizer4img,
            lsq.LsqQuantizer4head_input, lsq.LsqQuantizer_only_headwise,
        )]
        weights = [cls(2, False) for cls in (
            statsq.StatsQuantizer, statsq.StatsQuantizer_4d, statsq.StatsQuantizer_specific_4_qkreparam_cga,
        )]
        excluded = [cls(2) for cls in (
            lsq.LsqQuantizerWeight, lsq.LsqQuantizerWeight_iterative_freezing, lsq.LsqQuantizer4Conv2d,
        )]
        model = nn.Sequential(nn.ModuleList(acts), nn.ModuleList(weights), *excluded)
        state = curriculum.compute_round_curriculum_state(0, 60, "direct")
        for scope, matched in (("all", acts + weights), ("act", acts), ("weight", weights), ("all", acts + weights)):
            self.assertEqual(curriculum.set_model_round_curriculum_state(model, state, scope), len(matched))
            self.assertEqual([q for q in acts + weights if q._curriculum_enabled], matched)
            self.assertTrue(all(q._curriculum_high_prob == 0 for q in acts + weights if q not in matched))
        self.assertTrue(all(not hasattr(q, "set_round_curriculum_state") for q in excluded))
        self.assertEqual(curriculum.disable_model_round_curriculum(model), 8)
        self.assertFalse(any(q._curriculum_enabled for q in acts + weights))

    def test_sixty_epoch_schedule_and_boundaries(self):
        for raw, expected in (("fp,4,2,1", (None, 4, 2, 1)), ("4,2,1", (4, 2, 1)), (" INF, 1 ", (None, 1)), ("none,1", (None, 1))):
            self.assertEqual(curriculum.parse_subgrid_stages(raw), expected)
        for raw in ("1", "fp,2", "fp,0,1", "4,8,1", "2,fp,1", "4,,1"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                curriculum.parse_subgrid_stages(raw)

        for mode in ("direct", "staircase", "staircase_fp_mix"):
            states = [curriculum.compute_round_curriculum_state(epoch, 60, mode) for epoch in range(60)]
            self.assertEqual(states[0].high_prob, 0.99)
            self.assertTrue(all(s.enabled for s in states[:24]))
            for state in states[24:]:
                self.assertEqual(state, curriculum.RoundCurriculumState(False, mode, -1, 1, 1, 0.0, 1.0))
            if mode in {"direct", "staircase_fp_mix"}:
                self.assertTrue(all(left.high_prob > right.high_prob for left, right in zip(states[:23], states[1:24])))
                self.assertTrue(all(s.high_div is None for s in states[:24]))
                expected = [1] * 24 if mode == "direct" else [4] * 8 + [2] * 8 + [1] * 8
                self.assertEqual([s.low_div for s in states[:24]], expected)

        weight = torch.linspace(-1.0, 1.1, 48).reshape(3, 16)
        activation = initialized_lsq(lsq.LsqQuantizer)
        quantizer = statsq.StatsQuantizer(2, False)
        for epoch, div in ((8, 4), (16, 2), (24, 1)):
            before = curriculum.compute_round_curriculum_state(epoch - 1, 60, "staircase", batch_fraction=1.0 - 1e-8)
            after = curriculum.compute_round_curriculum_state(epoch, 60, "staircase")
            self.assertEqual((before.low_div, before.high_prob), (div, 0.0))
            self.assertEqual((after.high_div, after.high_prob), (div, 1.0 if epoch < 24 else 0.0))
            for module in (activation, quantizer):
                curriculum.set_model_round_curriculum_state(module, before)
                expected = module(weight)
                curriculum.set_model_round_curriculum_state(module, after)
                self.assertExact(module(weight), expected)

    def test_ste_gradients_and_stochastic_mask(self):
        torch.manual_seed(42)
        for div, prob in ((None, 1.0), (4, 1.0), (2, 1.0), (1, 1.0), (None, 0.5), (None, 0.99)):
            with self.subTest(div=div, prob=prob):
                # Both clipped and interior values keep the FP scale gradient nonzero.
                x = torch.tensor([-1.8, 0.13, 0.23, 0.71], requires_grad=True)
                quantizer = initialized_lsq(lsq.LsqQuantizer)
                quantizer.set_round_curriculum_state(True, high_div=div, high_prob=prob)
                quantizer(x).sum().backward()
                weight = x.detach().reshape(1, -1).clone().requires_grad_()
                weight_quantizer = statsq.StatsQuantizer(2, False)
                weight_quantizer.set_round_curriculum_state(True, high_div=div, high_prob=prob)
                weight_quantizer(weight).sum().backward()
                for grad in (x.grad, quantizer.s.grad, weight.grad):
                    self.assertTrue(grad.isfinite().all().item())
                    self.assertGreater(grad.abs().sum().item(), 0.0)

        x = torch.full((2, 3), 0.375, dtype=torch.bfloat16)
        draws = torch.tensor([[0.1, 0.6, 0.2], [0.8, 0.3, 0.7]])
        cases = (
            (initialized_lsq(lsq.LsqQuantizer)._lsq_round_with_curriculum, ()),
            (statsq.StatsQuantizer(2, False)._statsq_quant_with_curriculum, (2.0,)),
            (statsq.StatsQuantizer_specific_4_qkreparam_cga(2, False)._statsq_cga_round_b4_with_curriculum, ()),
        )
        for round_fn, args in cases:
            quantizer = round_fn.__self__
            strict = round_fn(x, *args)
            quantizer.set_round_curriculum_state(True, high_div=None, high_prob=0.5)
            with patch("torch.rand", side_effect=(draws, 1.0 - draws)) as rand:
                self.assertExact(round_fn(x, *args), torch.where(draws < 0.5, x, strict))
                self.assertExact(round_fn(x, *args), torch.where(draws > 0.5, x, strict))
            self.assertEqual(rand.call_count, 2)
            rand.assert_called_with(x.shape, device=x.device, dtype=torch.float32)

    def test_original_checkpoint_keys_load_strictly(self):
        for quantizer, original in (
            (statsq.StatsQuantizer(2, False), {"clip_val": torch.tensor([2.0])}),
            (initialized_lsq(lsq.LsqQuantizer), {"s": torch.tensor([0.625])}),
        ):
            quantizer.set_round_curriculum_state(True, high_div=None, high_prob=0.99)
            checkpoint = io.BytesIO()
            torch.save(original, checkpoint)
            checkpoint.seek(0)
            quantizer.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
            saved = quantizer.state_dict()
            self.assertEqual(set(saved), set(original))
            for name, value in original.items():
                self.assertExact(saved[name], value)

    def test_launcher_cli_and_config_dry_run(self):
        launcher = load_launcher()
        base = [
            "qat_launch.py", "--method", "ofq", "--data", "unused", "--dry-run", "--epochs", "60",
            "--model", "deit_tiny_distilled_patch16_224", "--wbits", "2", "--abits", "2",
            "--devices", "4,5,6,7", "--num-aug-repeats", "0",
        ]
        with patch.object(sys, "argv", base):
            default_args = launcher.parse_args()
        command, _, _ = launcher.build_ofq(default_args)
        self.assertFalse(any(flag.startswith("--round-curriculum-") for flag in command))
        defaults = launcher.build_ofq_runtime_config(default_args)
        self.assertEqual(defaults.round_curriculum_mode, "none")
        self.assertEqual(defaults.round_curriculum_scope, "all")
        self.assertEqual(defaults.round_curriculum_granularity, "epoch")
        self.assertEqual(defaults.round_curriculum_stages, (None, 4, 2, 1))
        for mode in ("none", "direct", "staircase", "staircase_fp_mix"):
            options = {
                "mode": mode, "scope": "weight", "init_prob": 0.75, "final_prob": 0.125,
                "end_epoch_ratio": 0.5, "stages": "8,4,2,1", "granularity": "step",
            }
            flags = [token for key, value in options.items() for token in (f"--round-curriculum-{key.replace('_', '-')}", str(value))]
            with self.subTest(mode=mode), patch.object(sys, "argv", base + flags):
                args = launcher.parse_args()
                command, _, _ = launcher.build_ofq(args)
                overrides = launcher.build_ofq_runtime_overrides(flags)
                self.assertEqual(
                    {key: value for key, value in overrides.items() if key.startswith("round_curriculum_")},
                    {f"round_curriculum_{key}": value for key, value in options.items()},
                )
                runtime = launcher.build_ofq_runtime_config(args)
                for flag, value in zip(flags[::2], flags[1::2]):
                    self.assertEqual(command[command.index(flag) + 1], value)
                for key, value in options.items():
                    self.assertEqual(getattr(runtime, f"round_curriculum_{key}"), (8, 4, 2, 1) if key == "stages" else value)
                self.assertEqual(runtime.round_curriculum_stages_raw, "8,4,2,1")
                runtime.rank = 0
                quantizer = statsq.StatsQuantizer(2, False)
                launcher.apply_ofq_round_curriculum(quantizer, runtime, 0, batch_fraction=0.5)
                self.assertEqual(quantizer._curriculum_enabled, mode != "none")
        for key, value in (
            ("mode", "bad"), ("scope", "bad"), ("granularity", "bad"), ("init_prob", math.nan),
            ("final_prob", 1.01), ("end_epoch_ratio", 0.0), ("stages", "fp,2"),
        ):
            with self.subTest(invalid=key), self.assertRaises(ValueError):
                with patch.object(default_args, f"round_curriculum_{key}", value):
                    launcher.build_ofq_runtime_config(default_args)

        quantizer = statsq.StatsQuantizer(2, False)
        quantizer.set_round_curriculum_state(True, high_div=None, high_prob=0.99)

        def fail_validation(model, *_):
            self.assertFalse(model._curriculum_enabled)
            model.set_round_curriculum_state(True, high_div=None, high_prob=0.99)
            raise RuntimeError("validation interrupted")

        with patch.object(launcher, "_validate_ofq_strict", side_effect=fail_validation):
            with self.assertRaisesRegex(RuntimeError, "validation interrupted"):
                launcher.validate_ofq(quantizer, None, None, defaults, None)
        self.assertFalse(quantizer._curriculum_enabled)



    def test_lsq_binary_signed_has_ste_and_curriculum(self):
        q = initialized_lsq(lsq.LsqQuantizer, bit=1, all_positive=False, per_channel=False, scales=(0.5,))
        q.train()
        x = torch.tensor([[-0.8, -0.1, 0.0, 0.2, 0.9]], requires_grad=True)
        # Strict 1-bit: outputs strictly in {-s, +s} and non-zero STE grad inside [-s, s]
        q.set_round_curriculum_state(False)
        y = q(x)
        expected = torch.tensor([[-0.5, -0.5, 0.5, 0.5, 0.5]])
        self.assertExact(y, expected)
        y.sum().backward()
        self.assertGreater(x.grad.abs().sum().item(), 0.0)
        # Inside (-s, s) grad is 1, outside (-s, s) grad is 0 due to clamp
        self.assertAlmostEqual(x.grad[0, 1].item(), 1.0, places=5)
        self.assertAlmostEqual(x.grad[0, 0].item(), 0.0, places=5)
        # Direct SEEQ bypass (div=None, prob=1.0): preserves clamp box [-s, s], skips sign
        x2 = torch.tensor([[-0.8, -0.1, 0.2, 0.9]], requires_grad=True)
        q.set_round_curriculum_state(True, high_div=None, low_div=1, high_prob=1.0)
        y2 = q(x2)
        self.assertExact(y2, torch.tensor([[-0.5, -0.1, 0.2, 0.5]]))

    def test_bit_aware_curriculum_anchor_first(self):
        model = nn.Sequential(
            initialized_lsq(lsq.LsqQuantizer, bit=3),
            initialized_lsq(lsq.LsqQuantizer, bit=2),
            initialized_lsq(lsq.LsqQuantizer, bit=1),
            initialized_lsq(lsq.LsqQuantizer, bit=8),
        )
        ratios = curriculum.parse_bit_end_ratios("3:0.15,2:0.30,1:0.45")
        # At epoch 10 of 60: 3-bit (end=9) & 8-bit locked; 2-bit (end=18) & 1-bit (end=27) active
        matched, summary = curriculum.set_model_round_curriculum_by_bit(
            model, 10, 60, mode="direct", bit_end_ratios=ratios, scope="all"
        )
        self.assertEqual(matched, 4)
        self.assertFalse(summary[3][1].enabled)
        self.assertFalse(summary[8][1].enabled)
        self.assertTrue(summary[2][1].enabled)
        self.assertTrue(summary[1][1].enabled)
        self.assertGreater(summary[1][1].high_prob, summary[2][1].high_prob)
        # At epoch 20 of 60: 3,2,8 locked; only 1-bit active
        _, summary2 = curriculum.set_model_round_curriculum_by_bit(
            model, 20, 60, mode="direct", bit_end_ratios=ratios, scope="all"
        )
        self.assertFalse(summary2[2][1].enabled)
        self.assertTrue(summary2[1][1].enabled)
        # At epoch 27 of 60: all locked
        _, summary3 = curriculum.set_model_round_curriculum_by_bit(
            model, 27, 60, mode="direct", bit_end_ratios=ratios, scope="all"
        )
        self.assertFalse(summary3[1][1].enabled)

    def test_warmup_cosine_cooldown_scheduler(self):
        launcher = load_launcher()
        p = nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([p], lr=5e-4)
        sched = launcher.WarmupCosineScheduler(
            opt, base_lr=5e-4, min_lr=1e-5, warmup_updates=50, total_updates=500,
            cooldown_min_lr=1e-6, cooldown_updates=100,
        )
        sched.step_update(50)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 5e-4, places=8)
        sched.step_update(500)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-5, places=8)
        sched.step_update(550)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 5.5e-6, places=8)
        sched.step_update(600)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-6, places=8)


    def test_statsq_1bit_strict_two_levels(self):
        # Regression test for StatsQuantizer(num_bits=1) illegal -1.5 level when scaled_weights <= -1.0
        for dtype in (torch.float32, torch.bfloat16):
            w = torch.tensor(
                [[-10.0, -3.0, -1.0, -0.2, 0.0, 0.2, 1.0, 5.0],
                 [-8.0, -1.5, -0.5, -0.01, 0.01, 0.5, 1.5, 8.0]],
                dtype=dtype,
            )
            q1 = statsq.StatsQuantizer(num_bits=1, clip_learnable=False)
            q1.eval()
            out1 = q1(w)
            scale = 2.0 * w.abs().mean(dim=1, keepdim=True)
            unscaled = (out1.float() / scale.float()).round(decimals=2)
            uniq = sorted(set(unscaled.flatten().tolist()))
            self.assertEqual(uniq, [-0.5, 0.5], f"dtype={dtype} got levels {uniq}")

            q2 = statsq.StatsQuantizer(num_bits=2, clip_learnable=False)
            q2.eval()
            out2 = q2(w)
            u2 = set((out2.float() / scale.float()).round(decimals=2).flatten().tolist())
            self.assertTrue(u2.issubset({-0.75, -0.25, 0.25, 0.75}), f"dtype={dtype} got 2-bit levels {u2}")

        # Also verify StatsQuantizer_4d num_bits=1
        w4 = torch.randn(2, 3, 4, 8)
        w4[0, 0, 0, 0] = -100.0
        q4d = statsq.StatsQuantizer_4d(num_bits=1, clip_learnable=False)
        q4d.eval()
        out4 = q4d(w4)
        s4 = 2.0 * w4.abs().mean(dim=3, keepdim=True).mean(dim=1, keepdim=True).mean(dim=0, keepdim=True)
        u4 = set((out4 / s4).round(decimals=3).flatten().tolist())
        self.assertTrue(u4.issubset({-0.5, 0.5}), f"StatsQuantizer_4d 1-bit got {u4}")

if __name__ == "__main__":
    unittest.main()
