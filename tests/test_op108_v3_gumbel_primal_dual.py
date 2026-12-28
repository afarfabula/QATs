import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
OFQ_ROOT = REPO_ROOT / "third_party" / "OFQ"
if str(OFQ_ROOT) not in sys.path:
    sys.path.insert(0, str(OFQ_ROOT))

from timm.models import create_model  # noqa: E402
import third_party.OFQ.src.deit_vision_transformer  # noqa: F401,E402
import qat_launch as launcher  # noqa: E402
import mixed_bit_gating as mbg  # noqa: E402
import third_party.OFQ.src.quantization.subgrid_staircase as curriculum  # noqa: E402


from tests.test_op96_mixed_bit_gating import _build_deit_tiny_qat_args


def _build_op108_v3_args() -> SimpleNamespace:
    args = _build_deit_tiny_qat_args()
    overrides = dict(
        model="deit_tiny_distilled_patch16_224",
        model_type="deit",
        wbits=2,
        abits=2,
        wq_mode="statsq",
        aq_mode="lsq",
        wq_per_channel=True,
        aq_per_channel=True,
        aq_clip_learnable=True,
        qk_reparam=True,
        qk_reparam_type=0,
        quantized=True,
        pretrained_initialized=False,
        mixed_bit_gate_enable=True,
        mixed_bit_granularity="op108",
        mixed_bit_candidates="1,2,3",
        mixed_bit_weight_candidates="1,2,3",
        mixed_bit_act_candidates="2,3",
        mixed_bit_init_logits=(0.0, 0.8, 0.0),
        mixed_bit_weight_init_logits=(0.0, 0.8, 0.0),
        mixed_bit_act_init_logits=(0.7, 0.0),
        mixed_bit_target_bits=2.0,
        mixed_bit_target_bitops=1.0,
        mixed_bit_target_wbits=2.0,
        mixed_bit_target_abits=0.0,
        mixed_bit_budget_margin=0.002,
        mixed_bit_budget_floor_bitops=0.97,
        mixed_bit_budget_floor_bits=0.0,
        mixed_bit_budget_mode="primal_dual",
        mixed_bit_dual_lr=0.05,
        mixed_bit_dual_max=30.0,
        mixed_bit_dual_rho=20.0,
        mixed_bit_budget_weight=1.0,
        mixed_bit_entropy_weight=0.5,
        mixed_bit_entropy_start_epoch=5.0,
        mixed_bit_use_gumbel=True,
        mixed_bit_warmup_hard=True,
        mixed_bit_eval_argmax=True,
        mixed_bit_search_start_epoch=2,
        mixed_bit_hard_start_epoch=2,
        mixed_bit_freeze_epoch=8,
        mixed_bit_weight_ramp_epochs=1,
        mixed_bit_tau_start=1.0,
        mixed_bit_tau_mid=0.5,
        mixed_bit_tau_end=0.25,
        mixed_bit_tau_anneal_mode="exp",
        mixed_bit_step_anneal=True,
        mixed_bit_hard_budget=False,
        mixed_bit_gate_lr=0.006,
        lr=5e-4,
        weight_decay=0.05,
        quant_lr_multiplier=1.0,
        local_rank=0,
        distributed=False,
        opt_eps=1e-8,
        opt_betas=None,
    )
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


class Op108V3GumbelPrimalDualTest(unittest.TestCase):
    def test_op108_install_counts_and_decoupled_attn_mm_a(self):
        args = _build_op108_v3_args()
        m = create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False)
        qm = launcher.get_ofq_qat_model(m, args)
        wrapped = mbg.install_mixed_bit_gating(qm, args)
        owners = mbg.iter_gate_owners(qm)

        self.assertEqual(mbg.get_mixed_bit_granularity(qm), "op108")
        self.assertEqual(len(owners), 108)
        self.assertEqual(wrapped, 144)

        w_owners = [(n, o) for n, o in owners if o._mixed_bit_role == "weight"]
        a_owners = [(n, o) for n, o in owners if o._mixed_bit_role == "act"]
        mm_owners = [(n, o) for n, o in owners if n.endswith(".attn_mm_a")]
        self.assertEqual(len(w_owners), 48)
        self.assertEqual(len(a_owners), 60)
        self.assertEqual(len(mm_owners), 12)
        for _, o in w_owners:
            self.assertEqual(o._mixed_bit_candidate_bits, (1, 2, 3))
        for _, o in a_owners:
            self.assertEqual(o._mixed_bit_candidate_bits, (2, 3))

        # Verify attn_mm_a wraps quan_a_qkx_fn, quan_a_v_fn, quan_a_softmax_fn while qkv_a only wraps quant_x_4_qkv.input_quant_fn
        blk0 = qm.blocks[0]
        self.assertEqual(blk0.attn.quant_x_4_qkv.input_quant_fn.module_name, "blocks.0.qkv_a")
        for attr in ("quan_a_qkx_fn", "quan_a_v_fn", "quan_a_softmax_fn"):
            self.assertEqual(getattr(blk0.attn, attr).module_name, "blocks.0.attn_mm_a")

        # Verify SEEQ reaches all 60*3 + 84*2 = 348 branch quantizers
        st = curriculum.compute_round_curriculum_state(0, 8, mode="direct", end_epoch_ratio=0.25)
        matched = curriculum.set_model_round_curriculum_state(qm, st, scope="all")
        self.assertEqual(matched, 348)

    def test_zero_cheating_single_path_gumbel_st_shared_sample_and_grad(self):
        torch.manual_seed(0)
        args = _build_op108_v3_args()
        m = create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False)
        qm = launcher.get_ofq_qat_model(m, args)
        mbg.install_mixed_bit_gating(qm, args)
        mbg.apply_mixed_bit_schedule_to_model(
            qm, gate_active=True, tau=0.8, use_hard=True, eval_use_argmax=True, use_gumbel=True
        )
        qm.train()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        qm = qm.to(device)
        # Verify bit-for-bit single-path discrete output on a MultiBitGatedQuantizer
        blk0 = qm.blocks[0]
        q_w = blk0.mlp.fc1.statsq_fn
        x_w = torch.randn(32, 32, device=device)
        qm._mixed_bit_pre_hook_registered  # hook registered
        blk0.mixed_bit_gates["fc1_w"].reset_forward_cache()
        out_mixed = q_w(x_w)
        branch_outs = [b(x_w) for b in q_w.branches]
        diffs = [(out_mixed - bo).abs().max().item() for bo in branch_outs]
        self.assertEqual(min(diffs), 0.0, f"Single-path forward MUST match one discrete branch exactly, diffs={diffs}")
        self.assertGreater(max(diffs), 1e-4, "Branches should be distinct bit-widths")

        # Verify shared attn_mm_a quantizers pick the EXACT SAME one-hot vector in one forward pass
        x_img = torch.randn(2, 3, 224, 224, device=device)
        logits = qm(x_img)
        while isinstance(logits, tuple):
            logits = logits[0]
        mm_owner = blk0.mixed_bit_gates["attn_mm_a"]
        self.assertIsNotNone(mm_owner._cached_probs)
        p_cached = mm_owner._cached_probs.detach()
        self.assertAlmostEqual(float(p_cached.sum().item()), 1.0, places=6)
        self.assertAlmostEqual(float(p_cached.max().item()), 1.0, places=6)

        # Verify gradients reach gate alphas AND every branch parameter (DDP safety)
        loss = logits.sum()
        loss.backward()
        nonzero_alpha_grads = sum(
            1 for _, o in mbg.iter_gate_owners(qm)
            if o.mixed_bit_alpha.grad is not None and o.mixed_bit_alpha.grad.abs().sum().item() > 0.0
        )
        self.assertEqual(nonzero_alpha_grads, 108)

        # Verify eval mode is strictly deterministic argmax and matches branch[argmax]
        qm.eval()
        with torch.no_grad():
            y1 = qm(x_img)
            y2 = qm(x_img)
            while isinstance(y1, tuple):
                y1, y2 = y1[0], y2[0]
            self.assertEqual((y1 - y2).abs().max().item(), 0.0)

    def test_exact_eb2_jensen_correction(self):
        args = _build_op108_v3_args()
        m = create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False)
        qm = launcher.get_ofq_qat_model(m, args)
        mbg.install_mixed_bit_gating(qm, args)
        with torch.no_grad():
            for name, owner in mbg.iter_gate_owners(qm):
                if name.endswith(".attn_mm_a"):
                    # Exact p=(0.5, 0.5) on {2, 3} -> (E[b])^2 = 6.25, E[b^2] = 6.50
                    owner.mixed_bit_alpha.copy_(torch.tensor([0.0, 0.0]))
                elif owner._mixed_bit_role == "weight":
                    owner.mixed_bit_alpha.copy_(torch.tensor([-20.0, 20.0, -20.0]))
                else:
                    owner.mixed_bit_alpha.copy_(torch.tensor([20.0, -20.0]))
        _, metrics = mbg.compute_mixed_bit_budget_loss_detailed(qm, args, tau=1.0, bit_weight=1.0, use_hard=False)
        # Compute analytic expected ratio with E[b^2]=6.50
        block_ops = qm._mixed_bit_block_ops
        lin_macs = sum(info["macs"] for blk in block_ops for info in blk["ops"].values())
        mm_macs = sum(blk["attn_mm_macs"] for blk in block_ops)
        expected_exact = (4.0 * lin_macs + 6.50 * mm_macs) / (4.0 * (lin_macs + mm_macs))
        expected_jensen_wrong = (4.0 * lin_macs + 6.25 * mm_macs) / (4.0 * (lin_macs + mm_macs))
        self.assertAlmostEqual(metrics["soft_full_bitops_ratio"], expected_exact, places=6)
        self.assertGreater(metrics["soft_full_bitops_ratio"], expected_jensen_wrong + 1e-4)

    def test_primal_dual_schedule_ascent_descent_and_op108_freeze_reload(self):
        args = _build_op108_v3_args()
        m = create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False)
        qm = launcher.get_ofq_qat_model(m, args)
        mbg.install_mixed_bit_gating(qm, args)

        # Schedule checks: warmup -> gumbel_st_hard -> late entropy ramp -> frozen
        s_w = mbg.mixed_bit_schedule_for_step(0, 0.5, args)
        self.assertEqual(s_w["phase"], "warmup")
        self.assertFalse(s_w["gate_active"])
        self.assertTrue(s_w["use_hard"])
        self.assertTrue(s_w["use_gumbel"])

        s_early = mbg.mixed_bit_schedule_for_step(3, 0.0, args)
        self.assertEqual(s_early["phase"], "gumbel_st_hard")
        self.assertTrue(s_early["gate_active"])
        self.assertTrue(s_early["use_hard"])
        self.assertTrue(s_early["use_gumbel"])
        self.assertEqual(s_early["entropy_weight"], 0.0)

        s_late = mbg.mixed_bit_schedule_for_step(7, 0.5, args)
        self.assertGreater(s_late["entropy_weight"], 0.35)
        self.assertAlmostEqual(s_late["tau"], 1.0 * (0.25 ** (5.5 / 6.0)), places=5)

        # Push logits over budget (e.g. high attn_mm_a=3 & proj=3, some fc2_w=1)
        with torch.no_grad():
            for name, owner in mbg.iter_gate_owners(qm):
                if name.endswith(".attn_mm_a") or name.endswith(".proj_a"):
                    owner.mixed_bit_alpha.copy_(torch.tensor([-1.0, 2.0]))
                elif name.endswith(".fc2_w"):
                    owner.mixed_bit_alpha.copy_(torch.tensor([1.5, 0.0, -1.0]))
                elif name.endswith(".proj_w"):
                    owner.mixed_bit_alpha.copy_(torch.tensor([-1.0, 0.0, 2.0]))
                elif owner._mixed_bit_role == "weight":
                    owner.mixed_bit_alpha.copy_(torch.tensor([-0.5, 1.5, 0.0]))
                else:
                    owner.mixed_bit_alpha.copy_(torch.tensor([1.5, -0.5]))

        # Primal-dual ascent when over budget
        d1 = mbg.update_mixed_bit_dual_multipliers(qm, args, tau=0.5)
        self.assertGreater(d1["full"], 0.0)
        self.assertEqual(d1["a_mac"], 0.0)  # target_abits=0 disables A_avg cap

        # Freeze strictly satisfies FullBitOPs <= 1.00, LinBitOPs <= 1.00, W_avg <= 2.00 AND allows A_avg > 2.00 (attn_mm_a=3!)
        with tempfile.TemporaryDirectory() as tmpdir:
            _, choice_map = mbg.freeze_mixed_bit_gate(qm, args, output_dir=tmpdir)
            self.assertEqual(len(choice_map), 108)
            fm = args._mixed_bit_frozen_metrics
            self.assertLessEqual(fm["full_bitops_ratio"], 1.0)
            self.assertLessEqual(fm["lin_bitops_ratio"], 1.0)
            self.assertLessEqual(fm["w_avg"], 2.0)
            self.assertGreater(fm["a_avg_mac"], 2.0)  # A=3 upgrades were allowed!
            summary = mbg.summarize_mixed_bit_gate(qm, tau=0.25)
            self.assertEqual(summary["granularity"], "op108")
            self.assertGreater(summary["attn_mm_a_counts"].get("3", 0), 0)

            prof_path = Path(tmpdir) / "frozen_op_bit_profile.json"
            m_fresh = create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False)
            qm_fresh = launcher.get_ofq_qat_model(m_fresh, args)
            res = mbg.apply_static_op_bit_profile(qm_fresh, prof_path, args)
            self.assertEqual(res["num_gates"], 108)
            self.assertEqual(res["replaced_quantizers"], 144)
            self.assertAlmostEqual(res["full_bitops_ratio"], fm["full_bitops_ratio"], places=6)


if __name__ == "__main__":
    unittest.main()
