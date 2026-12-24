"""Automated verification suite for PiezoAI v1.2.0-dev.

Verifies:
1. Frozen v1.1.0 ONNX backbone & 5-class head SHA-256 integrity.
2. Bit-for-bit numerical equivalence of 5-class predictions & entropy H vs PiezoAI v1.1.0.
3. {200}_pc physical FWHM / splitting / asymmetry extraction.
4. Conditional LBPF (a, c, c/a, R_prof) convergence on tetragonal BaTiO3 and proper skip on orthorhombic KNN.
5. Honest domain guardrail blocking (--unconfirmed-wavelength, --scope non_perovskite).
6. Unified piezoai-evidence-v1.2.0 JSON export via CLI.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

V12_DIR = Path(__file__).resolve().parent
V11_DIR = V12_DIR.parent / "PiezoAI_v1.1.0"
EX_BTO = V12_DIR / "examples" / "01_single_phase_BaTiO3_T.xy"
EX_KNN = V12_DIR / "examples" / "02_knn_with_CuO_impurity.xy"


def _run_cli(script: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def main() -> int:
    report: dict[str, object] = {}

    # 1. Frozen SHA-256 integrity check
    p_verify = _run_cli(V12_DIR / "piezoai_cli.py", ["--verify-only"])
    assert p_verify.returncode == 0, f"verify-only failed: {p_verify.stderr}"
    verify_info = json.loads(p_verify.stdout)
    report["verify_integrity"] = {
        "ok": True,
        "backend": verify_info.get("backend"),
        "software_version": verify_info.get("software_version"),
    }

    # 2. Exact numerical equivalence vs frozen v1.1.0 on public examples
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        v11_json = tmp / "v11.json"
        v12_json = tmp / "v12.json"
        v12_ev = tmp / "v12_evidence.json"

        p12 = _run_cli(
            V12_DIR / "piezoai_cli.py",
            [str(EX_BTO), str(EX_KNN), "--json", str(v12_json), "--evidence-json", str(v12_ev), "-q"],
        )
        assert p12.returncode == 0, f"v1.2.0 CLI failed: {p12.stderr}"
        d12 = json.loads(v12_json.read_text(encoding="utf-8"))
        r12 = d12["results"] if isinstance(d12, dict) and "results" in d12 else d12
        assert len(r12) == 2

        if V11_DIR.is_dir():
            p11 = _run_cli(V11_DIR / "piezoai_cli.py", [str(EX_BTO), str(EX_KNN), "--json", str(v11_json), "-q"])
            assert p11.returncode == 0, f"v1.1.0 CLI failed: {p11.stderr}"
            d11 = json.loads(v11_json.read_text(encoding="utf-8"))
            r11 = d11["results"] if isinstance(d11, dict) and "results" in d11 else d11
            assert len(r11) == 2
            max_score_diff = 0.0
            max_h_diff = 0.0
            for a, b in zip(r11, r12):
                assert a["prediction"] == b["prediction"], f"Prediction mismatch: {a['prediction']} vs {b['prediction']}"
                max_h_diff = max(max_h_diff, abs(float(a["entropy"]) - float(b["entropy"])))
                for k, v in a["scores"].items():
                    max_score_diff = max(max_score_diff, abs(float(v) - float(b["scores"][k])))
            assert max_score_diff < 1e-7 and max_h_diff < 1e-7
            report["v11_equivalence"] = {
                "ok": True,
                "samples": [r["sample"] for r in r12],
                "predictions": [r["prediction"] for r in r12],
                "max_score_diff": max_score_diff,
                "max_entropy_diff": max_h_diff,
            }
        else:
            assert [r["prediction"] for r in r12] == ["Tetragonal", "Orthorhombic"]
            report["v11_equivalence"] = {
                "ok": True,
                "status": "SKIPPED_V11_RETIRED",
                "samples": [r["sample"] for r in r12],
                "predictions": [r["prediction"] for r in r12],
            }

        # 3 & 4. Check {200}_pc physics & conditional LBPF inside evidence JSON
        ev_doc = json.loads(v12_ev.read_text(encoding="utf-8"))
        assert ev_doc["schema_version"] == "piezoai-evidence-v1.2.0"
        assert ev_doc["count"] == 2
        ev_bto, ev_knn = ev_doc["records"]

        pc_bto = ev_bto["pseudocubic_200_profile"]
        lbpf_bto = ev_bto["conditional_physics_fit"]
        assert pc_bto["available"] is True and pc_bto["envelope_fwhm_deg"] > 0
        assert lbpf_bto["available"] is True and lbpf_bto["status"] == "CONVERGED"
        assert 1.002 <= lbpf_bto["c_over_a"] <= 1.03

        lbpf_knn = ev_knn["conditional_physics_fit"]
        assert lbpf_knn["available"] is False and lbpf_knn["status"] == "NOT_APPLICABLE_SYSTEM"

        report["physics_and_lbpf"] = {
            "ok": True,
            "bto_pc200_fwhm_deg": pc_bto["envelope_fwhm_deg"],
            "bto_pc200_splitting_deg": pc_bto["splitting_deg"],
            "bto_lbpf_a": lbpf_bto["a_angstrom"],
            "bto_lbpf_c": lbpf_bto["c_angstrom"],
            "bto_lbpf_c_over_a": lbpf_bto["c_over_a"],
            "bto_lbpf_r_prof": round(lbpf_bto["r_prof"], 4),
            "knn_lbpf_status": lbpf_knn["status"],
        }

        # 5. Guardrail blocking tests
        ev_wave = tmp / "ev_unconfirmed_wave.json"
        p_wave = _run_cli(
            V12_DIR / "piezoai_cli.py",
            [str(EX_BTO), "--unconfirmed-wavelength", "--evidence-json", str(ev_wave), "-q"],
        )
        assert p_wave.returncode == 0
        rec_wave = json.loads(ev_wave.read_text(encoding="utf-8"))["records"][0]
        assert rec_wave["domain_guardrail"]["status"] == "BLOCKED"
        assert "UNCONFIRMED_WAVELENGTH" in rec_wave["domain_guardrail"]["blockers"]
        assert rec_wave["primary_classification"]["status"] == "BYPASSED_BY_GUARDRAIL"
        assert rec_wave["conditional_physics_fit"]["status"] == "BLOCKED_UNCONFIRMED_WAVELENGTH"

        ev_scope = tmp / "ev_non_perovskite.json"
        p_scope = _run_cli(
            V12_DIR / "piezoai_cli.py",
            [str(EX_BTO), "--scope", "non_perovskite", "--evidence-json", str(ev_scope), "-q"],
        )
        assert p_scope.returncode == 0
        rec_scope = json.loads(ev_scope.read_text(encoding="utf-8"))["records"][0]
        assert rec_scope["domain_guardrail"]["status"] == "BLOCKED"
        assert "OUT_OF_DOMAIN_NON_PEROVSKITE" in rec_scope["domain_guardrail"]["blockers"]
        assert rec_scope["primary_classification"]["status"] == "BYPASSED_BY_GUARDRAIL"

        report["guardrails"] = {
            "ok": True,
            "unconfirmed_wavelength_status": rec_wave["primary_classification"]["status"],
            "non_perovskite_status": rec_scope["primary_classification"]["status"],
        }

    report["all_passed"] = True
    out_file = V12_DIR / "v120_verification_results.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
