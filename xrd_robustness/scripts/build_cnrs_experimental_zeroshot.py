"""Freeze a unified experimental-domain zero-shot CNRS candidate, without scoring."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from audit_opxrd_cnrs_expansion import CLASSES, mapped_window
from audit_opxrd_cnrs_7cs import numeric_sequence
from verify_cnrs_expansion import reshape_fixture
from cnrs_expansion_references import sha, csv_rows

NAME = "CNRS-experimental-zeroshot-v1"
MEASURED_DUPLICATES = {"confirmed_raw_file", "confirmed_identical_spectrum", "confirmed_scaled_spectrum"}
ROOT = Path(__file__).resolve().parents[1]
OLD_RELEASE = ROOT / "manifests/cnrs_layered_v1_release.json"

def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")

def digest(data):
    return hashlib.sha256(data).hexdigest()

def flag(row, key):
    if row[key] not in ("True", "False"):
        raise ValueError(f"Invalid boolean {key}: {row[key]}")
    return row[key] == "True"

def source_reasons(row, measured_duplicates):
    """Only measurement validity, label and actual spectrum duplication are gates."""
    reasons = []
    if row["source_kind"] != "experimental_opXRD_v11_CNRS" or not flag(row, "valid_raw"):
        reasons.append("invalid_experimental_measurement")
    if row["phase_count"] != "1" or row["crystal_system"] not in CLASSES or row["structure_error"]:
        reasons.append("untrusted_single_phase_label")
    if not flag(row, "duplicate_representative"):
        reasons.append("duplicate_spectrum_file")
    if flag(row, "duplicate_conflict"):
        reasons.append("duplicate_label_conflict")
    if row["scan_id"] in measured_duplicates:
        reasons.append("duplicate_external_measured_spectrum")
    if not row["mapped_points"] or not row["primary_wavelength"]:
        reasons.append("wavelength_or_physical_axis_unresolved")
    return reasons

def geometry_reasons(g):
    reasons = []
    if g["mapped_min"] > 10 + 1e-9:
        reasons.append("missing_low_angle")
    if g["mapped_max"] < 80 - 1e-9:
        reasons.append("missing_high_angle")
    if g["max_gap_10_80"] > .100001:
        reasons.append("interior_gap_or_coarse_grid")
    return reasons

def csv_bytes(rows, fields):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")

def build(audit, raw):
    old = json.loads(OLD_RELEASE.read_bytes())
    source_hash = sha(audit / "freeze.json")
    if source_hash != old["freeze_sha256"]:
        raise ValueError("Historical source freeze does not match tracked release")
    frozen = json.loads((audit / "freeze.json").read_bytes())
    if frozen["status"] != "FROZEN_SOURCE_ONLY" or frozen["raw_predictions_run"] is not False:
        raise ValueError("Invalid frozen source")
    for name, expected in frozen["artifacts"].items():
        if Path(name).name != name or sha(audit / name) != expected:
            raise ValueError(f"Historical artifact changed: {name}")
    scans = list(csv_rows(audit / "scan_manifest.csv"))
    if len(scans) != 1052 or len({r["scan_id"] for r in scans}) != 1052:
        raise ValueError("Unexpected source membership")
    if sum(flag(r, "historical_frozen_member") for r in scans) != 318:
        raise ValueError("Historical CNRS-318 overlay changed")
    raw_hashes = {r["source_member"]:r["source_sha256"] for r in csv_rows(audit / "raw_manifest.csv")}
    if len(raw_hashes) != len(scans):
        raise ValueError("Raw inventory mismatch")
    # No new structure matching. Ignore structural overlap; keep actual measured duplicates.
    overlaps = list(csv_rows(audit / "reference_overlap.csv"))
    measured_duplicates = set()
    for r in overlaps:
        if r["kind"] in MEASURED_DUPLICATES and "rruff" in r["domain"].lower():
            measured_duplicates.add(r["scan_id"])
    records, arrays = [], []
    for row in sorted(scans,key=lambda r:int(r["scan_id"].split("_")[-1])):
        p = raw / (row["scan_id"] + ".json")
        actual = sha(p)
        if actual != row["file_sha256"] or actual != raw_hashes[row["source_member"]]:
            raise ValueError(f"Raw hash changed: {p.name}")
        reasons = source_reasons(row, measured_duplicates)
        status, array_index = "excluded", ""
        if not reasons:
            v = json.loads(p.read_bytes())
            theta = numeric_sequence(v["two_theta_values"])
            intensity = numeric_sequence(v["intensities"])
            wave = float(row["primary_wavelength"])
            g = mapped_window(theta, intensity, wave)
            if not g:
                reasons = ["wavelength_or_physical_axis_unresolved"]
            elif not g["strict_v11_geometry"]:
                status, reasons = "adaptation_needed", geometry_reasons(g)
                if not reasons:
                    raise ValueError(f"Unknown geometry failure: {p.name}")
            else:
                try:
                    array = reshape_fixture(theta, intensity, wave)
                except ValueError:
                    status, reasons = "excluded", ["invalid_v11_input_normalization"]
                else:
                    status, array_index = "direct", len(arrays)
                    arrays.append(array)
        records.append(dict(scan_id=row["scan_id"], crystal_system=row["crystal_system"],
            source_member=row["source_member"], raw_sha256=actual,
            spectrum_normalized_sha256=row["spectrum_normalized_sha256"],
            wavelength=row["primary_wavelength"], mapped_min=row["mapped_min"],
            mapped_max=row["mapped_max"], max_gap_10_80=row["max_gap_10_80"],
            previous_tier=row["tier"], historical_318=row["historical_frozen_member"],
            status=status, reasons=";".join(reasons), array_index=array_index))
    direct = [r for r in records if r["status"] == "direct"]
    adaptation = [r for r in records if r["status"] == "adaptation_needed"]
    excluded = [r for r in records if r["status"] == "excluded"]
    eligible = direct + adaptation
    hashes = [r["spectrum_normalized_sha256"] for r in eligible]
    if not all(hashes) or len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate candidate normalized spectrum")
    if any(r["previous_tier"] == "A" and r["status"] != "direct" for r in records):
        raise ValueError("Historical directly compatible scan regression")
    def distribution(rows):
        c = Counter(r["crystal_system"] for r in rows)
        return {k:c[k] for k in sorted(CLASSES)}
    def reasons_count(rows):
        return dict(Counter(reason for r in rows for reason in r["reasons"].split(";") if reason))
    fields = list(records[0])
    buf = io.BytesIO()
    np.save(buf, np.stack(arrays), allow_pickle=False)
    files = {"eligibility.csv":csv_bytes(records,fields),
             "direct_manifest.csv":csv_bytes(direct,fields),
             "adaptation_manifest.csv":csv_bytes(adaptation,fields),
             "direct_inputs.npy":buf.getvalue()}
    summary = dict(name=NAME, status="FROZEN_SOURCE_ONLY", source_freeze_sha256=source_hash,
        raw_count=len(records), direct_count=len(direct), adaptation_count=len(adaptation),
        excluded_count=len(excluded), candidate_count=len(eligible),
        restored_count=sum(r["previous_tier"]=="C" for r in eligible),
        restored_direct_count=sum(r["previous_tier"]=="C" for r in direct),
        restored_adaptation_count=sum(r["previous_tier"]=="C" for r in adaptation),
        direct_distribution=distribution(direct), adaptation_distribution=distribution(adaptation),
        candidate_distribution=distribution(eligible),
        adaptation_reasons=reasons_count(adaptation), exclusion_reasons=reasons_count(excluded),
        historical_318_in_direct=sum(r["historical_318"]=="True" for r in direct),
        input_bins=3501, input_dtype="float32", no_extrapolation=True,
        predictions_run=False, formal_scoring_authorized=False,
        raw_hashes_verified=len(records), historical_artifacts_verified=len(frozen["artifacts"]),
        note="Experimental-domain transfer candidate; structure overlap allowed. Reason counts may overlap.",
        artifact_sha256={k:digest(v) for k,v in files.items()})
    files["release.json"] = json_bytes(summary)
    return files, summary

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit",type=Path, required=True)
    p.add_argument("--raw",type=Path, required=True)
    p.add_argument("--output",type=Path, required=True)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    files, summary=build(a.audit,a.raw)
    if a.verify:
        for name, data in files.items():
            if (a.output/name).read_bytes() != data:
                raise ValueError(f"Readback mismatch: {name}")
        tracked=ROOT / "manifests/cnrs_experimental_zeroshot_v1_release.json"
        if tracked.exists() and tracked.read_bytes() != files["release.json"]:
            raise ValueError("Tracked release differs from source replay")
    else:
        a.output.mkdir(parents=True, exist_ok=False)
        for name, data in files.items():
            (a.output/name).write_bytes(data)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("PASS: deterministic readback" if a.verify else "PASS: source-only freeze")

if __name__ == "__main__":
    main()
