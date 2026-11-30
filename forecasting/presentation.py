"""Select exact precomputed intervals without training or interpolating predictions."""
import pandas as pd
from forecasting.intervals import frame_alpha,comparison_signature


def remember(runs,bundle):
    if not bundle.get('predictions'):return
    signature=comparison_signature(bundle)
    if signature:runs[(signature,round(frame_alpha(pd.DataFrame(bundle['predictions'])),8))]=bundle


def available_results(runs,base):
    if not base.get('predictions'):return {}
    signature=comparison_signature(base)
    options={alpha:b for (s,alpha),b in runs.items() if signature is not None and s==signature}
    options[round(frame_alpha(pd.DataFrame(base['predictions'])),8)]=base
    return options


def select_result(options,alpha):
    return options.get(round(float(alpha),8),{})
