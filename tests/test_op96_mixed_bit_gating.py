"""CPU unit tests for StatsQ 1-bit fix, OFQ AdamW no_weight_decay grouping, and 96-dim op96 triple-budget search."""

import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "third_party/OFQ"))

import torch
import src.deit_vision_transformer  # noqa: F401 - registers OFQ DeiT with qqkkvv
from timm.models import create_model
import qat_launch as launcher
import mixed_bit_gating as mbg
from src.quantization import subgrid_staircase as curriculum
from src.quantization.quantizer import statsq


def _build_deit_tiny_qat_args():
    qmodules = [f"blocks.{i}.attn" for i in range(12)] + [f"blocks.{i}.mlp" for i in range(12)]
    return types.SimpleNamespace(
        model_type="deit",
        quantized=True,
        qmodules=qmodules,
        wq_enable=True,
        aq_enable=True,
        wq_bitw=2,
        aq_bitw=2,
        wq_mode="statsq",
        aq_mode="lsq",
        wq_asym=False,
        wq_per_channel=True,
        wq_clip_learnable=True,
        aq_per_channel=True,
        aq_clip_learnable=True,
        apply_q_attn_dropout=False,
        act_layer="gelu",
        qk_reparam=True,
        qk_reparam_type=0,
        boundaryRange=0.005,
        pretrained_initialized=False,
        replace_ln_by_bn=False,
        local_rank=0,
        distributed=False,
        depth_weight_bit_profile=(),
        depth_act_bit_profile=(),
        opt="adamw",
        lr=5e-4,
        weight_decay=0.05,
        opt_betas=(0.9, 0.999),
        quant_lr_multiplier=1.0,
        mixed_bit_gate_enable=True,
        mixed_bit_granularity="op96",
        mixed_bit_candidates="1,2,3",
        mixed_bit_init_logits=(0.0, 1.5, 0.0),
        mixed_bit_gate_lr=0.005,
        mixed_bit_target_bits=2.0,
        mixed_bit_target_bitops=1.0,
        mixed_bit_target_wbits=2.0,
        mixed_bit_target_abits=2.0,
        mixed_bit_budget_margin=0.005,
    )


class Op96MixedBitGatingTest(unittest.TestCase):
    def test_statsq_1bit_zero_illegal_levels(self):
        for dtype in (torch.float32, torch.bfloat16):
            w = torch.tensor([[-10.0, -3.0, -1.0, -0.2, 0.0, 0.2, 1.0, 5.0]], dtype=dtype)
            q1 = statsq.StatsQuantizer(num_bits=1, clip_learnable=False)
            q1.eval()
            out1 = q1(w)
            scale = 2.0 * w.abs().mean(dim=1, keepdim=True)
            uniq = sorted(set((out1.float() / scale.float()).round(decimals=2).flatten().tolist()))
            self.assertEqual(uniq, [-0.5, 0.5])

    def test_create_ofq_optimizer_no_weight_decay_groups(self):
        args = _build_deit_tiny_qat_args()
        m = create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False)
        qm = launcher.get_ofq_qat_model(m, args)
        mbg.install_mixed_bit_gating(qm, args)
        opt = launcher.create_ofq_optimizer(args, qm)

        wd_by_id = {}
        for grp in opt.param_groups:
            for p in grp["params"]:
                wd_by_id[id(p)] = grp["weight_decay"]

        decay_cnt = 0
        no_decay_cnt = 0
        for name, p in qm.named_parameters():
            if not p.requires_grad:
                continue
            wd = wd_by_id[id(p)]
            if (
                name in {"pos_embed", "cls_token", "dist_token"}
                or p.ndim <= 1
                or name.endswith(".bias")
                or launcher.is_quant_or_shift_parameter(name)
                or mbg.is_mixed_bit_gate_parameter(name)
            ):
                self.assertEqual(wd, 0.0, f"Expected wd=0.0 for {name}, got {wd}")
                no_decay_cnt += 1
            else:
                self.assertAlmostEqual(wd, 0.05, places=6, msg=f"Expected wd=0.05 for {name}, got {wd}")
                decay_cnt += 1
        self.assertGreater(decay_cnt, 50)
        self.assertGreater(no_decay_cnt, 200)

    def test_op96_install_bitops_seeq_and_triple_budget_freeze(self):
        args = _build_deit_tiny_qat_args()
        m = create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False)
        qm = launcher.get_ofq_qat_model(m, args)
        wrapped = mbg.install_mixed_bit_gating(qm, args)
        owners = mbg.iter_gate_owners(qm)
        self.assertEqual(len(owners), 96)
        self.assertEqual(wrapped, 144)

        # Verify SEEQ reaches all 144 * 3 = 432 branch quantizers
        st = curriculum.compute_round_curriculum_state(0, 10, mode="direct", end_epoch_ratio=0.4)
        matched = curriculum.set_model_round_curriculum_state(qm, st, scope="all")
        self.assertGreaterEqual(matched, 432)

        # Verify centered 2-bit gives exact W2A2 baseline ratios = 1.0000 and AvgBit = 2.0000
        loss0, m0 = mbg.compute_mixed_bit_budget_loss_detailed(qm, args, tau=1.0, bit_weight=20.0, use_hard=False)
        self.assertAlmostEqual(m0["soft_lin_bitops_ratio"], 1.0, places=5)
        self.assertGreater(m0["soft_full_bitops_ratio"], 1.0)  # exact E[b^2] > (E[b])^2
        self.assertAlmostEqual(m0["hard_full_bitops_ratio"], 1.0, places=5)
        self.assertAlmostEqual(m0["hard_lin_bitops_ratio"], 1.0, places=5)
        self.assertAlmostEqual(m0["hard_w_avg"], 2.0, places=5)
        self.assertAlmostEqual(m0["hard_a_avg_mac"], 2.0, places=5)
        self.assertAlmostEqual(m0["hard_a_avg_lin"], 2.0, places=5)

        # Perturb all 96 gates upward toward 3-bit, verify budget loss + gradients + strict freeze
        g = torch.Generator().manual_seed(123)
        with torch.no_grad():
            for _name, owner in owners:
                noise = torch.randn(3, generator=g)
                owner.mixed_bit_alpha.copy_(torch.tensor([-0.5, 0.5, 1.8]) + 0.4 * noise)

        loss1, m1 = mbg.compute_mixed_bit_budget_loss_detailed(qm, args, tau=0.4, bit_weight=20.0, use_hard=True)
        self.assertGreater(m1["hard_full_bitops_ratio"], 1.5)
        self.assertGreater(loss1.item(), 1.0)
        loss1.backward()
        for name, owner in owners:
            self.assertIsNotNone(owner.mixed_bit_alpha.grad, f"Missing grad on {name}")
            self.assertGreater(owner.mixed_bit_alpha.grad.abs().sum().item(), 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            hard_mean, choice_map = mbg.freeze_mixed_bit_gate(qm, args, output_dir=tmpdir)
            self.assertEqual(len(choice_map), 96)
            fm = args._mixed_bit_frozen_metrics
            self.assertLessEqual(fm["full_bitops_ratio"], 1.0)
            self.assertLessEqual(fm["lin_bitops_ratio"], 1.0)
            self.assertLessEqual(fm["w_avg"], 2.0)
            self.assertLessEqual(fm["a_avg_mac"], 2.0)
            self.assertLessEqual(fm["a_avg_lin"], 2.0)
            self.assertGreaterEqual(max(fm["full_bitops_ratio"], fm["w_avg"] / 2.0, fm["a_avg_mac"] / 2.0), 0.97)
            prof_path = Path(tmpdir) / "frozen_op_bit_profile.json"
            self.assertTrue(prof_path.exists())

            # Reload statically into fresh model and verify identical metrics
            m_fresh = create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False)
            qm_fresh = launcher.get_ofq_qat_model(m_fresh, args)
            loaded = mbg.apply_static_op_bit_profile(qm_fresh, prof_path, runtime_args=args)
            self.assertEqual(loaded["num_gates"], 96)
            self.assertEqual(loaded["replaced_quantizers"], 144)
            self.assertAlmostEqual(loaded["full_bitops_ratio"], fm["full_bitops_ratio"], places=6)
            self.assertAlmostEqual(loaded["lin_bitops_ratio"], fm["lin_bitops_ratio"], places=6)
            self.assertAlmostEqual(loaded["w_avg"], fm["w_avg"], places=6)
            self.assertAlmostEqual(loaded["a_avg_mac"], fm["a_avg_mac"], places=6)
            self.assertAlmostEqual(loaded["a_avg_lin"], fm["a_avg_lin"], places=6)


    def test_v2_smooth_exp_step_schedule_floor_and_entropy(self):
        args = _build_deit_tiny_qat_args()
        args.mixed_bit_search_start_epoch = 2
        args.mixed_bit_hard_start_epoch = 8
        args.mixed_bit_freeze_epoch = 8
        args.mixed_bit_weight_ramp_epochs = 1
        args.mixed_bit_budget_weight = 20.0
        args.mixed_bit_tau_start = 1.0
        args.mixed_bit_tau_end = 0.10
        args.mixed_bit_tau_anneal_mode = "exp"
        args.mixed_bit_entropy_weight = 0.15
        args.mixed_bit_budget_floor_bitops = 0.97
        args.mixed_bit_budget_floor_bits = 1.80

        # Warmup Ep 0..1
        s1 = mbg.mixed_bit_schedule_for_step(1, 0.99, args)
        self.assertEqual(s1["phase"], "warmup")
        self.assertFalse(s1["gate_active"])
        self.assertEqual(s1["bit_weight"], 0.0)

        # Continuous Ep 2.0 -> 8.0 (zero jump at Ep 3.0 boundary!)
        s2_start = mbg.mixed_bit_schedule_for_step(2, 0.0, args)
        s2_end = mbg.mixed_bit_schedule_for_step(2, 1.0, args)
        s3_start = mbg.mixed_bit_schedule_for_step(3, 0.0, args)
        s7_end = mbg.mixed_bit_schedule_for_step(7, 0.9999, args)
        self.assertEqual(s2_start["phase"], "soft")
        self.assertAlmostEqual(s2_start["tau"], 1.0, places=5)
        self.assertAlmostEqual(s2_end["tau"], s3_start["tau"], places=6)
        self.assertAlmostEqual(s2_end["bit_weight"], 20.0, places=5)
        self.assertAlmostEqual(s7_end["tau"], 0.10, places=3)
        self.assertAlmostEqual(s7_end["entropy_weight"], 0.15, places=3)

        # Verify lower-bound anti-collapse floor & entropy reg gradients
        m = create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False)
        qm = launcher.get_ofq_qat_model(m, args)
        mbg.install_mixed_bit_gating(qm, args)
        owners = mbg.iter_gate_owners(qm)
        with torch.no_grad():
            for _n, owner in owners:
                owner.mixed_bit_alpha.copy_(torch.tensor([2.0, 0.0, 0.0]))  # collapsed to 1-bit (~0.25x BitOPs!)
        loss_lo, m_lo = mbg.compute_mixed_bit_budget_loss_detailed(
            qm, args, tau=0.2, bit_weight=20.0, use_hard=False, entropy_weight=0.15
        )
        self.assertLess(m_lo["soft_full_bitops_ratio"], 0.5)
        self.assertGreater(m_lo["budget_loss"], 10.0)
        loss_lo.backward()
        # Gradient on alpha[0] (1-bit) must be positive (pushing 1-bit DOWN) and on alpha[2] (3-bit) negative (pushing UP)
        g0 = owners[0][1].mixed_bit_alpha.grad
        self.assertGreater(g0[0].item(), 0.0)
        self.assertLess(g0[2].item(), 0.0)

if __name__ == "__main__":
    unittest.main()
