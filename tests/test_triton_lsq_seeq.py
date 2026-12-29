import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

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
from src.quantization.quantizer.lsq import LsqQuantizer, LsqQuantizer4v  # noqa: E402
from third_party.OFQ.src.quantization.subgrid_staircase import (  # noqa: E402
    RoundCurriculumState,
    set_model_round_curriculum_state,
)
from tests.test_op96_mixed_bit_gating import _build_deit_tiny_qat_args  # noqa: E402
from triton_lsq_seeq import fused_bias_lsq_seeq_bias, patch_model_triton_lsq_seeq  # noqa: E402


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton tests")
class TritonLsqSeeqParityTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")

    def _run_case(
        self,
        shape,
        bit,
        all_pos,
        *,
        s_per_col=False,
        with_bias=True,
        bias_row_mod=1,
        high_div=None,
        low_div=1,
        prob=0.0,
        dtype=torch.float32,
        detach_s=False,
        training=True,
        ds_rel_tol=1e-3,
    ):
        torch.manual_seed(123)
        x0 = torch.randn(*shape, device=self.device, dtype=dtype) * 0.7
        if all_pos:
            x0 = x0.abs()
        x_ref = x0.clone().requires_grad_(True)
        x_tri = x0.clone().requires_grad_(True)

        b_dim = bias_row_mod * shape[-1]
        if with_bias:
            b4_0 = torch.randn(b_dim, device=self.device, dtype=torch.float32) * 0.05
            aft_0 = torch.randn(b_dim, device=self.device, dtype=torch.float32) * 0.05
            b4_ref, b4_tri = b4_0.clone().requires_grad_(True), b4_0.clone().requires_grad_(True)
            aft_ref, aft_tri = aft_0.clone().requires_grad_(True), aft_0.clone().requires_grad_(True)
        else:
            b4_ref = b4_tri = aft_ref = aft_tri = None

        qcls = LsqQuantizer4v if s_per_col else LsqQuantizer
        q = qcls(bit=bit, all_positive=all_pos, per_channel=True, learnable=True).to(self.device)
        q.train(training)
        with torch.no_grad():
            xin_init = x0.float()
            if with_bias:
                if bias_row_mod == 1:
                    xin_init = xin_init + b4_0
                else:
                    xin_init = (xin_init.reshape(shape[0], -1, bias_row_mod * shape[-1]) + b4_0).reshape(*shape)
            q.init_from(xin_init)
            s0 = q.s.detach().clone().clamp_min(0.05)
            q.s.data.copy_(s0)

        enabled = training and (prob > 0.0 or low_div != 1 or high_div != 1)
        q.set_round_curriculum_state(enabled=enabled, high_div=high_div, low_div=low_div, high_prob=prob)

        def _apply_b4(t, b):
            if not with_bias:
                return t
            if bias_row_mod == 1:
                return t + b
            return (t.reshape(shape[0], -1, bias_row_mod * shape[-1]) + b).reshape(*shape)

        if detach_s:
            s_tri = s0.clone().requires_grad_(False)
            y_ref = q.forward_detached_scale(_apply_b4(x_ref, b4_ref))
        else:
            s_tri = s0.clone().requires_grad_(True)
            y_ref = q(_apply_b4(x_ref, b4_ref))
        y_ref = _apply_b4(y_ref, aft_ref)

        y_tri = fused_bias_lsq_seeq_bias(
            x_tri, s_tri, b4_tri, aft_tri,
            per_channel=True, s_per_col=s_per_col, bias_row_mod=bias_row_mod,
            thd_neg=float(q.thd_neg), thd_pos=float(q.thd_pos), eps=1e-5,
            is_binary=(bit == 1 and not all_pos),
            training=training, curriculum_enabled=q._curriculum_enabled,
            high_div=high_div, low_div=low_div, prob=prob,
        )

        dy = torch.randn_like(y_ref) * 0.1
        y_ref.backward(dy)
        y_tri.backward(dy)

        if 0.0 < prob < 1.0 and training:
            self.assertLess(abs(y_ref.mean().item() - y_tri.mean().item()), 0.01)
            self.assertLess(abs(y_ref.std().item() - y_tri.std().item()), 0.01)
            ds_std_ref = q.s.grad.std().item()
            ds_std_tri = s_tri.grad.std().item()
            self.assertLess(abs(q.s.grad.mean().item() - s_tri.grad.mean().item()) / max(ds_std_ref, 1e-8), 0.5)
            self.assertLess(abs(ds_std_ref - ds_std_tri) / max(ds_std_ref, 1e-8), 0.15)
            return

        tol = 1e-4 if dtype == torch.float32 else 2e-2
        self.assertLess((y_ref - y_tri).abs().max().item(), tol)
        self.assertLess((x_ref.grad - x_tri.grad).abs().max().item(), tol)
        if detach_s:
            self.assertIsNone(s_tri.grad)
        else:
            ds_rel = ((q.s.grad - s_tri.grad).norm() / q.s.grad.norm().clamp_min(1e-8)).item()
            self.assertLess(ds_rel, ds_rel_tol if dtype == torch.float32 else 2e-2)
        if with_bias:
            self.assertLess((b4_ref.grad - b4_tri.grad).abs().max().item(), tol * 20)
            self.assertLess((aft_ref.grad - aft_tri.grad).abs().max().item(), tol * 20)

    def test_deterministic_shapes_and_modes(self):
        self._run_case((16, 198, 768), 2, False, prob=0.0)
        self._run_case((16, 198, 768), 3, False, prob=0.0)
        self._run_case((16, 198, 768), 2, False, prob=1.0, high_div=None)
        # Allow tiny 1-in-2.43M exact half-integer rint tie on subgrid d=4
        self._run_case((16, 198, 768), 2, False, prob=1.0, high_div=4, ds_rel_tol=2e-3)
        self._run_case((16, 198, 768), 2, False, prob=0.0, dtype=torch.bfloat16)
        self._run_case((8, 594, 192), 2, False, bias_row_mod=3, prob=0.0)
        self._run_case((8, 594, 192), 3, False, bias_row_mod=3, prob=1.0)
        self._run_case((8, 3, 198, 198), 2, True, with_bias=False, prob=0.0)
        self._run_case((8, 3, 198, 198), 3, True, with_bias=False, prob=0.0)
        self._run_case((8, 3, 198, 198), 2, True, with_bias=False, prob=0.0, detach_s=True)
        self._run_case((16, 198, 192), 2, False, s_per_col=True, prob=0.0)
        self._run_case((16, 198, 192), 3, False, s_per_col=True, prob=0.0)
        self._run_case((16, 198, 192), 1, False, prob=0.0)
        self._run_case((16, 198, 192), 1, False, prob=1.0, high_div=4)
        self._run_case((16, 198, 192), 0, False, prob=0.0)
        # Eval mode must disable SEEQ even if prob=0.5
        self._run_case((8, 198, 768), 2, False, prob=0.5, high_div=None, training=False)

    def test_seeq_stochastic_statistical_parity(self):
        self._run_case((16, 198, 768), 2, False, prob=0.50, high_div=None)
        self._run_case((8, 3, 198, 198), 2, True, with_bias=False, prob=0.50, high_div=None)
        self._run_case((8, 594, 192), 2, False, bias_row_mod=3, prob=0.35, high_div=None)
        self._run_case((16, 198, 192), 2, False, s_per_col=True, prob=0.70, high_div=None)

    def test_qkx_softmax_zero_sum_bias_invariance(self):
        torch.manual_seed(0)
        B, N, H, C = 16, 198, 3, 192
        x = torch.randn(B, N * H, C, device=self.device, dtype=torch.float32) * 0.5
        s = torch.ones(N * H, device=self.device, dtype=torch.float32) * 0.4
        b4 = torch.randn(H * C, device=self.device, dtype=torch.float32) * 0.05
        aft = torch.randn(H * C, device=self.device, dtype=torch.float32) * 0.05
        dy_sm = torch.randn(B, N, H, C, device=self.device, dtype=torch.float32) * 1e-4
        dy_sm = dy_sm - dy_sm.mean(dim=1, keepdim=True)

        xr, xt = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        b4r, b4t = b4.clone().requires_grad_(True), b4.clone().requires_grad_(True)
        aftr, aftt = aft.clone().requires_grad_(True), aft.clone().requires_grad_(True)

        yr = (((xr.reshape(B, N, H * C) + b4r).reshape(B, N * H, C) / s.view(1, N * H, 1)).clamp(-2, 1) * s.view(1, N * H, 1)).reshape(B, N, H * C) + aftr
        yr.backward(dy_sm.reshape(B, N, H * C))
        yt = fused_bias_lsq_seeq_bias(
            xt, s, b4t, aftt,
            per_channel=True, s_per_col=False, bias_row_mod=H,
            thd_neg=-2.0, thd_pos=1.0, eps=1e-5, is_binary=False,
            training=True, curriculum_enabled=False,
        )
        yt.backward(dy_sm.reshape(B, N * H, C))
        self.assertLess((aftr.grad - aftt.grad).abs().max().item(), 1e-6)
        self.assertGreater(F.cosine_similarity(b4r.grad, b4t.grad, dim=0).item(), 0.999999)

    def test_full_model_patch_state_dict_and_parity(self):
        args = _build_deit_tiny_qat_args()
        args.model = "deit_tiny_distilled_patch16_224"
        args.model_type = "deit"
        args.wbits = 2
        args.abits = 2
        args.wq_mode = "statsq"
        args.aq_mode = "lsq"
        args.wq_per_channel = True
        args.aq_per_channel = True
        args.aq_clip_learnable = True
        args.qk_reparam = True
        args.qk_reparam_type = 0
        args.quantized = True
        args.pretrained_initialized = False

        torch.manual_seed(7)
        x = torch.randn(8, 3, 224, 224, device=self.device)
        m_e = launcher.get_ofq_qat_model(
            create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False),
            args,
        ).to(self.device).train()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = m_e(x)
        keys_before = set(m_e.state_dict().keys())

        m_t = launcher.get_ofq_qat_model(
            create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False),
            args,
        ).to(self.device).train()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = m_t(x)
        m_t.load_state_dict(m_e.state_dict())

        stats = patch_model_triton_lsq_seeq(m_t, out_dtype=torch.bfloat16)
        self.assertEqual(stats, {"qlinear": 36, "lsq_input": 12, "qattn_qkreparam": 12, "softmax_lsq": 12})
        self.assertEqual(keys_before, set(m_t.state_dict().keys()))

        # Also test cold-start alpha init directly on patched model (catches qkx bias_row_mod=3 init_from)
        m_cold = launcher.get_ofq_qat_model(
            create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False),
            args,
        ).to(self.device).train()
        patch_model_triton_lsq_seeq(m_cold, out_dtype=torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = m_cold(x)

        # Ensure deterministic prob=0.0 matches eager closely
        st0 = RoundCurriculumState(True, "direct", 0, None, 1, 0.0, 1.0)
        set_model_round_curriculum_state(m_e, st0, scope="all")
        set_model_round_curriculum_state(m_t, st0, scope="all")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            oe = m_e(x)
            ot = m_t(x)
        ce = oe[0][0] if isinstance(oe[0], tuple) else oe[0]
        ct = ot[0][0] if isinstance(ot[0], tuple) else ot[0]
        self.assertLess((ce - ct).abs().max().item(), 1e-4)

        # Ensure resume/state_dict round-trip works in eval mode
        m_e.eval()
        m_t.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            oe_ev = m_e(x)
            ot_ev = m_t(x)
        ce_ev = oe_ev[0][0] if isinstance(oe_ev[0], tuple) else oe_ev[0]
        ct_ev = ot_ev[0][0] if isinstance(ot_ev[0], tuple) else ot_ev[0]
        self.assertLess((ce_ev - ct_ev).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
