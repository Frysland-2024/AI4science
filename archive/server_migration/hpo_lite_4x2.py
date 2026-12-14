"""Pure CPU planner for the owner-selected V11 HPO-Lite 4x2 screen."""
from math import isfinite

ARCHES = ("A0", "A1", "A2", "A3")
ANCHOR = 25.7305
HPO_EPOCHS = 180
RUNGS = (10, 20, 50)


def next_stage(history):
    """Plan jobs from committed results. The caller verifies receipt identities."""
    config = {f"{a}-{label}": (a, weight)
              for a in ARCHES for label, weight in (("anchor", ANCHOR), ("lambda12", 12))}
    by = {target: {} for target in RUNGS}
    for row in history:
        if not isinstance(row, dict):
            raise ValueError("invalid completion")
        candidate, target = row.get("candidate"), row.get("target")
        score, checkpoint = row.get("score"), row.get("checkpoint")
        if (not isinstance(candidate, str) or candidate not in config
                or type(target) is not int or target not in by
                or type(score) not in (int, float) or not isfinite(score)
                or not 0 <= score <= 1 or not isinstance(checkpoint, str)
                or not checkpoint.strip() or candidate in by[target]):
            raise ValueError("invalid or duplicate completion")
        by[target][candidate] = row
    selected, start, charged = sorted(config), 0, 0
    for phase, target, count in zip(("screen10", "promote20", "promote50"), RUNGS, (4, 2, 1)):
        if set(by[target]) - set(selected):
            raise ValueError("completion is not from an eligible candidate")
        jobs = []
        for candidate in selected:
            if candidate in by[target]:
                row = by[target][candidate]
                if type(row.get("start")) is not int or row["start"] != start:
                    raise ValueError("incorrect starting exposure")
                charged += target - start
            else:
                arch, weight = config[candidate]
                jobs.append(dict(candidate=candidate, architecture=arch, weight=weight,
                                 start=start, target=target,
                                 resume=by[start][candidate]["checkpoint"] if start else None))
        if jobs:
            if any(by[t] for t in RUNGS if t > target):
                raise ValueError("future rung recorded before present rung completed")
            return dict(phase=phase, jobs=jobs, charged=charged, winner=None)
        selected = sorted(selected, key=lambda c: (-by[target][c]["score"], c))[:count]
        start = target
    if charged != HPO_EPOCHS:
        raise ValueError("unexpected HPO epoch total")
    return dict(phase="complete", jobs=[], charged=charged, winner=selected[0])
