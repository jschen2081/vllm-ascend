#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for MoonEP auto-derivation of num_layers / layer_dtypes."""

from types import SimpleNamespace
from unittest.mock import patch

from vllm.config import VllmConfig

from tests.ut.base import TestBase
from vllm_ascend.ascend_config import (
    MoonEPConfig,
    clear_ascend_config,
    init_ascend_config,
    resolve_moonep_layer_dtypes,
    resolve_moonep_num_layers,
)
from vllm_ascend.utils import clear_enable_sp


def _hf_config(
    num_hidden_layers,
    mlp_layer_types=None,
    first_k_dense_replace=None,
    num_nextn_predict_layers=None,
    moe_layer_freq=None,
):
    ns = SimpleNamespace(num_hidden_layers=num_hidden_layers)
    if mlp_layer_types is not None:
        ns.mlp_layer_types = mlp_layer_types
    if first_k_dense_replace is not None:
        ns.first_k_dense_replace = first_k_dense_replace
    if num_nextn_predict_layers is not None:
        ns.num_nextn_predict_layers = num_nextn_predict_layers
    if moe_layer_freq is not None:
        ns.moe_layer_freq = moe_layer_freq
    return ns


def _quant_config(layer_qtypes):
    desc = {}
    for layer_idx, qtype in layer_qtypes.items():
        desc[f"model.layers.{layer_idx}.mlp.experts.0.down_proj.weight"] = qtype
    return SimpleNamespace(quant_description=desc)


def _fake_vllm_config(hf_text_config, layer_qtypes=None, is_moe=True, speculative_config=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(is_moe=is_moe, hf_text_config=hf_text_config),
        quant_config=None if layer_qtypes is None else _quant_config(layer_qtypes),
        speculative_config=speculative_config,
    )


def _mtp_spec(num_speculative_tokens=3, method="mtp"):
    return SimpleNamespace(method=method, num_speculative_tokens=num_speculative_tokens)


def _glm53_like(speculative_config=None):
    """GLM-5.3 shape: 78 backbone layers (3 dense + 75 MoE) + 1 MTP layer 78."""
    hf = _hf_config(
        78,
        mlp_layer_types=["dense"] * 3 + ["sparse"] * 75,
        first_k_dense_replace=3,
        num_nextn_predict_layers=1,
    )
    # quant_description includes the MTP layer at index 78 (not a backbone layer)
    lq = {i: "W8A8_DYNAMIC" for i in range(3, 79)}
    return _fake_vllm_config(hf, lq, speculative_config=speculative_config)


class TestMoonEPConfigValidation(TestBase):
    def test_defaults_allow_auto_derivation(self):
        cfg = MoonEPConfig(enable=True)
        self.assertIsNone(cfg.num_layers)
        self.assertIsNone(cfg.layer_dtypes)
        # prefetch_layers defaults to 2; must not fail while num_layers is auto
        self.assertEqual(cfg.prefetch_layers, 2)

    def test_explicit_zero_still_rejects_prefetch_layers(self):
        with self.assertRaisesRegex(ValueError, "requires num_layers > 0"):
            MoonEPConfig(enable=True, num_layers=0, prefetch_layers=2)

    def test_explicit_num_layers_lt_prefetch_layers_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be <= num_layers"):
            MoonEPConfig(enable=True, num_layers=2, prefetch_layers=3)

    def test_explicit_layer_dtypes_length_checked_against_explicit_num_layers(self):
        with self.assertRaisesRegex(ValueError, "layer_dtypes len 3 != num_layers 2"):
            MoonEPConfig(enable=True, num_layers=2, layer_dtypes=["w8a8", "bf16", "w8a8"])

    def test_layer_dtypes_length_not_checked_when_num_layers_auto(self):
        cfg = MoonEPConfig(enable=True, layer_dtypes=["w8a8", "bf16"])
        self.assertEqual(cfg.num_layers, None)
        self.assertEqual(len(cfg.layer_dtypes), 2)


class TestMoonEPAutoDerivation(TestBase):
    def test_glm53_excludes_mtp_layer_without_speculative(self):
        vc = _glm53_like()
        self.assertEqual(resolve_moonep_num_layers(vc), 75)
        dtypes = resolve_moonep_layer_dtypes(vc, 75)
        self.assertEqual(dtypes, ["w8a8"] * 75)

    def test_glm53_mtp_spec_includes_draft_layer(self):
        vc = _glm53_like(speculative_config=_mtp_spec())
        self.assertEqual(resolve_moonep_num_layers(vc), 76)
        self.assertEqual(resolve_moonep_layer_dtypes(vc, 76), ["w8a8"] * 76)

    def test_deepseek_mtp_alias_includes_draft_layer(self):
        vc = _glm53_like(speculative_config=_mtp_spec(method="deepseek_mtp"))
        self.assertEqual(resolve_moonep_num_layers(vc), 76)
        self.assertEqual(resolve_moonep_layer_dtypes(vc, 76), ["w8a8"] * 76)

    def test_non_mtp_speculative_keeps_backbone_only(self):
        for method in ("ngram", "eagle", "eagle3", "draft_model"):
            vc = _glm53_like(speculative_config=_mtp_spec(method=method))
            self.assertEqual(resolve_moonep_num_layers(vc), 75, method)
            self.assertEqual(resolve_moonep_layer_dtypes(vc, 75), ["w8a8"] * 75, method)

    def test_multiple_mtp_layers_order_and_mixed_dtypes(self):
        hf = _hf_config(4, first_k_dense_replace=1, num_nextn_predict_layers=2)
        lq = {1: "W8A8_DYNAMIC", 2: "W8A8_DYNAMIC", 3: "W8A8_DYNAMIC",
              4: "W8A8_DYNAMIC", 5: "FLOAT"}
        vc = _fake_vllm_config(hf, lq, speculative_config=_mtp_spec())
        self.assertEqual(resolve_moonep_num_layers(vc), 5)
        self.assertEqual(
            resolve_moonep_layer_dtypes(vc, 5),
            ["w8a8"] * 4 + ["bf16"],
        )

    def test_mtp_spec_without_quant_config_derives_bf16(self):
        hf = _hf_config(4, first_k_dense_replace=1, num_nextn_predict_layers=1)
        vc = _fake_vllm_config(hf, None, speculative_config=_mtp_spec())
        self.assertEqual(resolve_moonep_num_layers(vc), 4)
        self.assertEqual(resolve_moonep_layer_dtypes(vc, 4), ["bf16"] * 4)

    def test_mtp_spec_missing_draft_layer_in_quant_description_raises(self):
        hf = _hf_config(4, first_k_dense_replace=1, num_nextn_predict_layers=1)
        lq = {1: "W8A8_DYNAMIC", 2: "W8A8_DYNAMIC", 3: "W8A8_DYNAMIC"}  # missing 4
        vc = _fake_vllm_config(hf, lq, speculative_config=_mtp_spec())
        with self.assertRaisesRegex(ValueError, "disagree between the model config"):
            resolve_moonep_num_layers(vc)

    def test_mtp_layer_count_falls_back_to_draft_config(self):
        hf = _hf_config(4, first_k_dense_replace=1)  # target omits num_nextn
        draft_hf = SimpleNamespace(num_nextn_predict_layers=1)
        spec = SimpleNamespace(
            method="mtp",
            num_speculative_tokens=3,
            draft_model_config=SimpleNamespace(hf_config=draft_hf),
        )
        lq = {1: "W8A8_DYNAMIC", 2: "W8A8_DYNAMIC", 3: "W8A8_DYNAMIC", 4: "W8A8_DYNAMIC"}
        vc = _fake_vllm_config(hf, lq, speculative_config=spec)
        self.assertEqual(resolve_moonep_num_layers(vc), 4)
        self.assertEqual(resolve_moonep_layer_dtypes(vc, 4), ["w8a8"] * 4)

    def test_mlp_layer_types_wins_over_first_k_dense_replace(self):
        # Interleaved dense/sparse per-layer type must be honored verbatim.
        types = ["dense", "sparse", "dense", "sparse", "sparse"]
        hf = _hf_config(5, mlp_layer_types=types, first_k_dense_replace=1)
        vc = _fake_vllm_config(hf, {1: "W8A8_DYNAMIC", 3: "FLOAT", 4: "W8A8_DYNAMIC"})
        self.assertEqual(resolve_moonep_num_layers(vc), 3)
        self.assertEqual(resolve_moonep_layer_dtypes(vc, 3), ["w8a8", "bf16", "w8a8"])

    def test_first_k_dense_replace_without_mlp_layer_types(self):
        # DeepSeek-style: 78 layers, 3 dense prefix, MTP layer 78 in quant desc.
        hf = _hf_config(78, first_k_dense_replace=3)
        lq = {i: "W8A8_DYNAMIC" for i in range(3, 79)}
        lq[20] = "FLOAT"
        vc = _fake_vllm_config(hf, lq)
        self.assertEqual(resolve_moonep_num_layers(vc), 75)
        dtypes = resolve_moonep_layer_dtypes(vc, 75)
        self.assertEqual(len(dtypes), 75)
        self.assertEqual(dtypes[20 - 3], "bf16")
        self.assertEqual(sum(1 for d in dtypes if d == "w8a8"), 74)

    def test_qwen3_moe_bf16_all_layers(self):
        hf = _hf_config(48)
        vc = _fake_vllm_config(hf, None)
        self.assertEqual(resolve_moonep_num_layers(vc), 48)
        self.assertEqual(resolve_moonep_layer_dtypes(vc, 48), ["bf16"] * 48)

    def test_qwen3_235b_style(self):
        vc = _fake_vllm_config(_hf_config(94), None)
        self.assertEqual(resolve_moonep_num_layers(vc), 94)
        self.assertEqual(resolve_moonep_layer_dtypes(vc, 94), ["bf16"] * 94)

    def test_float_layer_is_bf16_and_shared_experts_ignored(self):
        hf = _hf_config(4, first_k_dense_replace=1)
        lq = {1: "W8A8_DYNAMIC", 2: "FLOAT", 3: "W8A8_DYNAMIC"}
        vc = _fake_vllm_config(hf, lq)
        desc = vc.quant_config.quant_description
        desc["model.layers.1.mlp.shared_experts.gate_proj.weight"] = "W8A8_DYNAMIC"
        desc["model.layers.2.mlp.experts.0.down_proj.bias"] = "W8A8_DYNAMIC"
        self.assertEqual(resolve_moonep_layer_dtypes(vc, 3), ["w8a8", "bf16", "w8a8"])

    def test_mtp_filter_keeps_only_backbone_layers(self):
        hf = _hf_config(4, first_k_dense_replace=1)
        lq = {i: "W8A8_DYNAMIC" for i in range(1, 5)}  # 1..3 + MTP 4
        vc = _fake_vllm_config(hf, lq)
        self.assertEqual(resolve_moonep_num_layers(vc), 3)
        self.assertEqual(resolve_moonep_layer_dtypes(vc, 3), ["w8a8"] * 3)

    def test_hf_vs_quant_description_mismatch_raises(self):
        hf = _hf_config(10, first_k_dense_replace=2)  # expects layers 2..9
        lq = {i: "W8A8_DYNAMIC" for i in range(2, 9)}  # misses layer 9
        vc = _fake_vllm_config(hf, lq)
        with self.assertRaisesRegex(ValueError, "disagree between the model config"):
            resolve_moonep_num_layers(vc)

    def test_non_moe_model_raises(self):
        vc = _fake_vllm_config(_hf_config(4), None, is_moe=False)
        with self.assertRaisesRegex(ValueError, "no backbone MoE layers"):
            resolve_moonep_num_layers(vc)

    def test_unparseable_model_config_raises(self):
        vc = SimpleNamespace(model_config=None, quant_config=None)
        with self.assertRaisesRegex(ValueError, "could not be derived"):
            resolve_moonep_num_layers(vc)

    def test_unsupported_quant_type_raises(self):
        hf = _hf_config(3, first_k_dense_replace=1)
        vc = _fake_vllm_config(hf, {1: "W8A8", 2: "W8A8_DYNAMIC"})
        with self.assertRaisesRegex(NotImplementedError, "W8A8_DYNAMIC only"):
            resolve_moonep_layer_dtypes(vc, 2)

    def test_explicit_num_layers_mismatch_with_model_raises(self):
        vc = _glm53_like()
        with self.assertRaisesRegex(ValueError, "moonep.num_layers=3"):
            resolve_moonep_layer_dtypes(vc, 3)

    def test_quant_description_with_unparseable_experts_raises(self):
        hf = _hf_config(2, first_k_dense_replace=0)
        vc = SimpleNamespace(
            model_config=SimpleNamespace(is_moe=True, hf_text_config=hf),
            quant_config=SimpleNamespace(
                quant_description={"language_model.layers_x.mlp.experts.0.w.weight": "W8A8_DYNAMIC"}
            ),
        )
        with self.assertRaisesRegex(ValueError, "could not parse MoE expert entries"):
            resolve_moonep_layer_dtypes(vc, 2)


class TestMoonEPAscendConfigDerive(TestBase):
    @staticmethod
    def _clean_up_ascend_config(func):
        def wrapper(*args, **kwargs):
            clear_ascend_config()
            clear_enable_sp()
            try:
                func(*args, **kwargs)
            finally:
                clear_ascend_config()
                clear_enable_sp()

        return wrapper

    @staticmethod
    def _make_vllm_config(moonep: dict):
        hf = _hf_config(
            78,
            mlp_layer_types=["dense"] * 3 + ["sparse"] * 75,
            first_k_dense_replace=3,
        )
        vc = VllmConfig()
        vc.model_config = SimpleNamespace(
            is_moe=True,
            is_deepseek_mla=False,
            use_mla=False,
            enforce_eager=True,
            architectures=[],
            hf_text_config=hf,
            model_arch_config=SimpleNamespace(total_num_attention_heads=64),
            get_total_num_kv_heads=lambda: 64,
        )
        vc.quant_config = _quant_config({i: "W8A8_DYNAMIC" for i in range(3, 79)})
        vc.additional_config = {"moonep": dict(moonep)}
        return vc

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_derive_auto_num_layers_and_layer_dtypes(self, _mock):
        vc = self._make_vllm_config({"enable": True})
        cfg = init_ascend_config(vc)
        self.assertEqual(cfg.moonep.num_layers, 75)
        self.assertEqual(cfg.moonep.layer_dtypes, ["w8a8"] * 75)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_derive_explicit_num_layers_fills_layer_dtypes(self, _mock):
        vc = self._make_vllm_config({"enable": True, "num_layers": 75})
        cfg = init_ascend_config(vc)
        self.assertEqual(cfg.moonep.num_layers, 75)
        self.assertEqual(cfg.moonep.layer_dtypes, ["w8a8"] * 75)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_derive_explicit_layer_dtypes_preserved(self, _mock):
        dtypes = ["w8a8"] * 74 + ["bf16"]
        vc = self._make_vllm_config({"enable": True, "layer_dtypes": dtypes})
        cfg = init_ascend_config(vc)
        self.assertEqual(cfg.moonep.num_layers, 75)
        self.assertEqual(cfg.moonep.layer_dtypes, dtypes)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_derive_prefetch_layers_exceeds_derived_num_layers_rejected(self, _mock):
        vc = self._make_vllm_config({"enable": True, "prefetch_layers": 76})
        with self.assertRaisesRegex(ValueError, "must be <= num_layers"):
            init_ascend_config(vc)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_apply_moonep_config_policy_mirrors_resolved_fields(self, _mock):
        from vllm_ascend.platform import _apply_moonep_config_policy

        vc = self._make_vllm_config({"enable": True})
        cfg = init_ascend_config(vc)
        _apply_moonep_config_policy(vc, cfg)
        self.assertEqual(vc.additional_config["moonep"]["num_layers"], 75)
        self.assertEqual(vc.additional_config["moonep"]["layer_dtypes"], ["w8a8"] * 75)

    @_clean_up_ascend_config
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_derive_with_mtp_spec_includes_draft_layer(self, _mock):
        vc = self._make_vllm_config({"enable": True})
        vc.model_config.hf_text_config.num_nextn_predict_layers = 1
        vc.speculative_config = _mtp_spec()
        cfg = init_ascend_config(vc)
        self.assertEqual(cfg.moonep.num_layers, 76)
        self.assertEqual(cfg.moonep.layer_dtypes, ["w8a8"] * 76)

    def test_runtime_resolve_layer_dtypes_delegates(self):
        from vllm_ascend.ops.fused_moe.moonep_runtime import MoonEPRuntime

        vc = _glm53_like()
        with patch("vllm.config.get_current_vllm_config_or_none", return_value=vc):
            dtypes = MoonEPRuntime._resolve_layer_dtypes(SimpleNamespace(layer_dtypes=None), 75)
        self.assertEqual(dtypes, ["w8a8"] * 75)
        with patch("vllm.config.get_current_vllm_config_or_none", return_value=None):
            self.assertEqual(
                MoonEPRuntime._resolve_layer_dtypes(SimpleNamespace(layer_dtypes=None), 3),
                ["bf16"] * 3,
            )


class TestMoonEPDraftSelection(TestBase):
    @staticmethod
    def _vllm_config():
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                enable_eplb=False,
                eplb_config=SimpleNamespace(num_redundant_experts=0),
            ),
            speculative_config=_mtp_spec(),
        )

    @staticmethod
    def _ascend_config(num_layers, enable=True):
        return SimpleNamespace(moonep=SimpleNamespace(enable=enable, num_layers=num_layers))

    def test_inference_layout_selects_mtp_draft_layer(self):
        from vllm_ascend.ascend_forward_context import _moonep_selected

        with patch(
            "vllm_ascend.ascend_forward_context.get_ascend_config",
            return_value=self._ascend_config(76),
        ):
            self.assertTrue(_moonep_selected(self._vllm_config(), 1, 512, True))
            self.assertTrue(_moonep_selected(self._vllm_config(), 8, 512, False))

    def test_training_layout_keeps_draft_on_regular_path(self):
        from vllm_ascend.ascend_forward_context import _moonep_selected

        with patch(
            "vllm_ascend.ascend_forward_context.get_ascend_config",
            return_value=self._ascend_config(0),
        ):
            self.assertFalse(_moonep_selected(self._vllm_config(), 8, 512, True))
            self.assertFalse(_moonep_selected(self._vllm_config(), 512, 512, False))
            self.assertTrue(_moonep_selected(self._vllm_config(), 513, 512, False))

    def test_disabled_moonep_never_selects(self):
        from vllm_ascend.ascend_forward_context import _moonep_selected

        with patch(
            "vllm_ascend.ascend_forward_context.get_ascend_config",
            return_value=self._ascend_config(76, enable=False),
        ):
            self.assertFalse(_moonep_selected(self._vllm_config(), 8, 512, True))
            self.assertFalse(_moonep_selected(self._vllm_config(), 8, 512, False))
