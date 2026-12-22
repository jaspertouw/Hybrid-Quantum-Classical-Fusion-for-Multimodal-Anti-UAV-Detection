"""Frame-independent box choice on every two-candidate frame."""
import numpy as np

from .features import transform_features
from .metrics import edtc_by_sequence, evaluation_data


def evaluate(rows, features, predictors, *, heldout=False, keep_predictions=True):
    """Predict using only detector features, then score against native annotations."""
    rgb, thermal = (evaluation_data(rows, s, heldout=heldout) for s in ("rgb", "thermal"))
    group = rgb["inverse"]
    nseq = len(rgb["sequences"])

    def counts(values):
        return np.bincount(group, weights=values, minlength=nseq).tolist()

    r, t = rgb["available"], thermal["available"]
    both, emitted = r & t, r | t
    ri, ti = rgb["iou"], thermal["iou"]
    informative = both & (ri != ti)
    rgb_wins = ri > ti
    present = rgb["label"]
    fixed = r & (~t | (rgb["spatial"] < thermal["spatial"]))
    x = transform_features(rows, features, heldout=heldout)[1][both]
    support = {"frames": counts(np.ones(len(rows))), "none": counts(~emitted),
               "rgb_only": counts(r & ~t), "thermal_only": counts(t & ~r), "both": counts(both),
               "informative": counts(informative), "rgb_better": counts(informative & rgb_wins),
               "present": counts(present), "false_positives": counts(emitted & ~present)}
    arrays = {}
    if keep_predictions:
        arrays.update(keys=rgb["ids"], sequence_index=group, present=present,
                      rgb_available=r, thermal_available=t, rgb_iou=ri, thermal_iou=ti)
    methods = {}
    for name in ("spatial_rule", *predictors):
        choice = fixed.copy()
        stats = {}
        if name in predictors:
            scores = np.asarray(predictors[name](x)) if both.any() else np.empty(0)
            if (scores.shape != (len(x),) or not np.isfinite(scores).all()
                    or np.any((scores < 0) | (scores > 1))):
                raise ValueError(f"Invalid RGB probabilities from {name}")
            choice[both] = (scores > .5) | ((scores == .5) & fixed[both])
            if keep_predictions:
                arrays["p_" + name] = scores
            error = np.zeros(len(rows))
            error[both] = (scores - rgb_wins[both]) ** 2
            stats["squared_error"] = counts(error * informative)
        selected = np.where(choice, ri, ti)
        if keep_predictions:
            arrays["rgb_" + name] = choice
        stats.update(correct=counts(informative & (choice == rgb_wins)),
                     two_box_iou=counts(both * selected), present_iou=counts(present * selected),
                     edtc=edtc_by_sequence(rgb, selected, emitted).tolist())
        methods[name] = stats
    tags = {row["sequence"]: row["attributes"] for row in rows}
    return {"sequences": rgb["sequences"].tolist(), "attributes": tags,
            "support": support, "methods": methods}, arrays
