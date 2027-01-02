"""Named iso-FLOP recipes for pilot ablation and final Minigolfo training."""
from __future__ import annotations

from .configuration_dpc_kan_picaro import DPCKanPicaroConfig


def get_recipe(name: str) -> tuple[DPCKanPicaroConfig, dict]:
    """Return (model_config, train_kwargs) for a named recipe."""
    common_train = dict(
        batch=32,
        micro=32,
        lr_muon=0.010,
        lr_tokens=0.007,
        lr_pairs=0.006,
        lr_head=0.0014,
        lr_spline=0.003,
        lr_dpc_aux=0.002,
        lr_scalar=0.008,
        wd_muon=0.02,
        wd_tokens=0.0,
        wd_pairs=0.0,
        wd_head=0.1,
        ns_iters=5,
        normuon_power=0.25,
        decay_frac=0.25,
        decay_shape="sqrt",
        floor=0.03,
        ema_rate=0.005,
        cautious_wd=True,
        lang_alpha=0.45,
        byte_lang_beta=0.35,
        wiki_boost=1.30,
        lang_ramp_frac=0.55,
        seed=101,
    )

    if name == "anchor_picaro":
        cfg = DPCKanPicaroConfig(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2560,
            head_dim=64,
            num_kv_heads=5,
            dpc_layers=(),
            trigram_layers=(),
            ffn_act="xielu",
            pointer_heads=1,
        )
        return cfg, common_train

    if name == "dpc1_kan_rosa":
        cfg = DPCKanPicaroConfig(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2496,
            head_dim=64,
            num_kv_heads=5,
            dpc_layers=(0,),
            trigram_layers=(0,),
            trigram_window=1000,
            trigram_cap=0.5,
            trigram_intra_doc=True,
            ffn_act="spline7",
            pointer_heads=1,
        )
        return cfg, common_train

    if name == "dpc2_kan_rosa":
        cfg = DPCKanPicaroConfig(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2432,
            head_dim=64,
            num_kv_heads=5,
            dpc_layers=(0, 8),
            trigram_layers=(0,),
            trigram_window=1000,
            trigram_cap=0.5,
            trigram_intra_doc=True,
            ffn_act="spline7",
            pointer_heads=1,
        )
        return cfg, common_train

    if name == "dpc4_kan_rosa":
        cfg = DPCKanPicaroConfig(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2304,
            head_dim=64,
            num_kv_heads=5,
            dpc_layers=(0, 4, 8, 12),
            trigram_layers=(0,),
            trigram_window=1000,
            trigram_cap=0.5,
            trigram_intra_doc=True,
            ffn_act="spline7",
            pointer_heads=1,
        )
        return cfg, common_train

    if name == "dpc2_kan_rosa_2h":
        cfg = DPCKanPicaroConfig(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2432,
            head_dim=64,
            num_kv_heads=5,
            dpc_layers=(0, 8),
            trigram_layers=(0,),
            trigram_window=1000,
            trigram_cap=0.5,
            trigram_intra_doc=True,
            ffn_act="spline7",
            pointer_heads=2,
        )
        return cfg, common_train

    if name == "dpc4_kan_rosa_2h":
        cfg = DPCKanPicaroConfig(
            hidden_size=640,
            num_hidden_layers=16,
            intermediate_size=2304,
            head_dim=64,
            num_kv_heads=5,
            dpc_layers=(0, 4, 8, 12),
            trigram_layers=(0,),
            trigram_window=1000,
            trigram_cap=0.5,
            trigram_intra_doc=True,
            ffn_act="spline7",
            pointer_heads=2,
        )
        return cfg, common_train

    raise ValueError(f"Unknown recipe: {name}")


PILOT_RECIPES = ("anchor_picaro", "dpc1_kan_rosa", "dpc2_kan_rosa", "dpc4_kan_rosa", "dpc2_kan_rosa_2h")
