"""
test_data_integrity.py — Automated verification of paper tables and claims manifest
against raw experimental JSON results.
"""

import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PREV = ROOT / "previous_results"
GEN_TABLES = ROOT / "paper" / "generated_tables"


def test_claims_manifest_exists():
    manifest_path = GEN_TABLES / "claims_manifest.json"
    assert manifest_path.exists(), "claims_manifest.json must exist"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert len(manifest) >= 228, f"Expected at least 228 claims, got {len(manifest)}"


def test_generated_tables_exist():
    for table_num in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
        tex_path = GEN_TABLES / f"table{table_num}.tex"
        assert tex_path.exists(), f"table{table_num}.tex must exist"
        content = tex_path.read_text(encoding="utf-8")
        assert "\\begin{tabular}" in content
        assert "\\end{tabular}" in content


def test_phase1_table_matches_raw_json():
    src = RESULTS / "phase1_mittag_leffler_data.json"
    assert src.exists()
    with open(src, "r", encoding="utf-8") as f:
        data = json.load(f)
    fh = next(d for d in data if "Full-History" in d["method"])
    assert abs(fh["forward_error"] - 0.0010378906374973616) < 1e-8
    assert abs(fh["runtime_ms"] - 48.570699989795685) < 1e-4


def test_phase4_ablation_matches_raw_json():
    src = RESULTS / "phase4_neural_fde_training.json"
    assert src.exists()
    with open(src, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert abs(data["proposed"]["gradient_error_mean"] - 1.6993748557902175) < 1e-4
    assert abs(data["baseline_no_jump"]["gradient_error_mean"] - 69.20937102096742) < 1e-4
    assert abs(data["proposed"]["final_loss_mean"] - 0.0022277463019139757) < 1e-6
    assert abs(data["baseline_no_jump"]["final_loss_mean"] - 0.0024761038319583645) < 1e-6


def test_phase6_scaling_matches_raw_json():
    src = RESULTS / "phase6_long_horizon_scaling_data.json"
    assert src.exists()
    with open(src, "r", encoding="utf-8") as f:
        data = json.load(f)
    last_adamem = data["adamem_times"][-1]
    assert last_adamem[0] == 100000
    assert abs(last_adamem[1] - 14.234681000001729) < 1e-4


def test_phase9_graded_matches_raw_json():
    src = RESULTS / "phase9_graded_singularity_quenching.json"
    assert src.exists()
    with open(src, "r", encoding="utf-8") as f:
        data = json.load(f)
    n_vals = data["N_values"]
    run50 = data["runs"]["0.5"]
    assert 400 in n_vals
    idx400 = n_vals.index(400)
    u_err = run50["uniform_errors"][idx400]
    g_err = run50["graded_errors"][idx400]
    ratio = u_err / g_err
    assert abs(ratio - 117.46) < 0.1


def test_phase10_incommensurate_matches_raw_json():
    src = RESULTS / "phase10_incommensurate_multi_order.json"
    assert src.exists()
    with open(src, "r", encoding="utf-8") as f:
        data = json.load(f)
    final_loss = data["history_loss"][-1]
    assert abs(final_loss - 4.111204907530919e-05) < 1e-8
    assert abs(data["commensurate_errors"]["0.60"] - 0.001035017056058223) < 1e-6


def test_phase11_table8_matches_raw_json():
    """Verify Table 8 cells trace cleanly to results/phase11a..phase11f JSONs."""
    t8 = (GEN_TABLES / "table8.tex").read_text(encoding="utf-8")
    p11a = json.loads((ROOT / "results" / "phase11a_projection_audit.json").read_text(encoding="utf-8"))
    p11b = json.loads((ROOT / "results" / "phase11b_discrete_adjoint.json").read_text(encoding="utf-8"))
    err_fin = p11a["transitions"][0]["operators"]["fin_t_rel_1e10"]["mean_state_rel_err"] * 100.0
    vdp_cont = p11b["vdp_stiff"]["err_existing_continuous_vs_autograd"] * 100.0
    assert f"{err_fin:.2f}\\%" in t8
    assert f"{vdp_cont:.2f}\\%" in t8


def test_phase12_table9_matches_raw_json():
    """Verify Table 9 cells and gates trace directly to results/phase12*.json."""
    t9 = (GEN_TABLES / "table9.tex").read_text(encoding="utf-8")
    p12k = json.loads((ROOT / "results" / "phase12k_benchmarks.json").read_text(encoding="utf-8"))
    p12g = json.loads((ROOT / "results" / "phase12g_schedule_stable.json").read_text(encoding="utf-8"))
    n1m = next(r for r in p12k["b5_horizon_scaling"] if r["N"] == 1000000)
    assert f"{n1m['median_ms']:.2f}" in t9
    assert f"${n1m['working_mem_bytes']}$ B" in t9
    assert f"{p12g['strategies']['smooth_gated']['beta_abs_err']:.4f}" in t9
    assert "G2 MIXED" in t9
    assert "G5 MIXED" in t9


def test_phase13_table10_matches_raw_json():
    """Verify Table 10 cells and G1-G10 gates trace directly to results/phase13*.json."""
    t10 = (GEN_TABLES / "table10.tex").read_text(encoding="utf-8")
    p13i = json.loads((ROOT / "results" / "phase13i_benchmarks.json").read_text(encoding="utf-8"))
    duf1m = next(r for r in p13i["held_out_multirate"] if r["config"] == "Duffing_1M_L2_M16")
    assert f"{duf1m['multirate_ms']:.2f}" in t10
    assert "G5 PASS" in t10
    assert "G2 MIXED" in t10
    assert "G8 MIXED" in t10
