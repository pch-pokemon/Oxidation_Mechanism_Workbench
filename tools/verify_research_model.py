"""Offline check of the supplied research weights; never invokes external LLM services."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import core
from app.candidate_generation import generate_candidates


def verify():
    # Same default input as the existing joint prediction form. This is a specified
    # composition state, not an experimentally measured alloy record.
    sample = dict.fromkeys(core.FEATURES, 0.0)
    sample.update(Co=55, Al=10, Ni=25, Cr=7, W=3, solu_temp=1200,
                  solu_time=12, aging_temp=900, aging_time=100,
                  Temperature=900, E_Time=100, sample_id='CASE-A',
                  Ref_source_num='USER', alloy_id='USER-ALLOY', condition_id='900C_100h')
    d, y, v, meta = core.predict(pd.DataFrame([sample]))
    cases = core.retrieve(d, v, 'real')
    refs = core.references('real', meta['embedding_dim'])
    counts = {str(ch): len(frame) for ch, (frame, _) in refs.items()}
    raw, generation = generate_candidates(180, 42)
    candidates, ky, kv, _ = core.predict(raw)
    screened = core.screen(candidates, ky, kv, 'real', kinetic=.05,
                           divergence=.60, prescreen=.10, cross_source=True)
    report = {
        'software_version': 'V1.0',
        'model_metadata': meta,
        'training_reference_counts': counts,
        'training_reference_total': sum(counts.values()),
        'case_A': {'input': sample, 'lgkp_pred': float(y[0]),
                   'retrieved_per_channel': {str(c['channel']): len(c['neighbors']) for c in cases[0]['channels']}},
        'case_B': {'counts': screened['counts'], 'thresholds': screened['thresholds'],
                   'candidate_generation': generation, 'pairs': screened['pairs']},
    }
    # Optional stored historical data; validate each composition before prediction.
    test_path = ROOT / 'data/manual/test.csv'
    archive_path = ROOT / 'models/kinetics/prediction.csv'
    if test_path.is_file() and archive_path.is_file():
        test = pd.read_csv(test_path, dtype={k: str for k in core.KEYS})
        totals = test[core.ELEMENTS].sum(axis=1)
        keep = (totals - 100).abs() <= .2 + 1e-9
        test_valid, ty, _, _ = core.predict(test.loc[keep].copy())
        stored = pd.read_csv(archive_path, dtype={k: str for k in core.KEYS})
        stored = stored.loc[stored['split'] == 'test']
        current = test_valid[core.KEYS].copy()
        current['new_prediction'] = ty
        joined = current.merge(stored, on=core.KEYS, validate='one_to_one')
        report['historical_test_reproduction'] = {
            'original_rows': len(test), 'validated_rows': len(test_valid),
            'excluded_out_of_tolerance': test.loc[~keep, core.KEYS].assign(composition_total=totals[~keep]).to_dict('records'),
            'matched_stored_predictions': len(joined),
            'max_abs_prediction_difference': float(np.max(np.abs(joined.new_prediction-joined.lgkp_pred))) if len(joined) else None,
            'R2_validated_subset': float(r2_score(test_valid.lgkp, ty)),
            'MAE_validated_subset': float(mean_absolute_error(test_valid.lgkp, ty)),
            'RMSE_validated_subset': float(np.sqrt(mean_squared_error(test_valid.lgkp, ty))),
            'note': 'Metrics on accepted subset only; not a new independent test or the original 127-row metric. No source data modified.'
        }
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    report = verify()
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('training_reference_total','case_A','historical_test_reproduction') if k in report}, ensure_ascii=False, indent=2))
    print('Case B:', json.dumps(report['case_B']['counts'], ensure_ascii=False))
