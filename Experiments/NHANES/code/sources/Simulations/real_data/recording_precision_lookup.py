"""Literal and recording-precision matches, observed Housing/NHANES only.

This is a descriptive lookup, not an identification-risk estimator or a new
statistical test. Categories must match exactly. Numerical tolerances are
specified from the public recording grids before searching generated records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.datasets import fetch_california_housing

from .observed_memorization_w1 import ROOT, arrays, read_csv, write_csv

NHANES = Path(__file__).parents[1] / 'nhanes_design'
OUTPUT = ROOT / 'observed_recording_precision_lookup'
PROFILES = {'half_primary_radius': .5, 'primary': 1., 'double_primary_radius': 2.}
SOURCES = {
    'interval_matching': 'https://www.tdp.cat/issues21/tdp.a425a21.pdf',
    'holdout_comparison': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8276128/',
    'housing_loader': 'https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_california_housing.py',
    'bmi_early': 'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/BMX_E.htm',
    'bmi_later': 'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.htm',
    'waist': 'https://wwwn.cdc.gov/nchs/data/nhanes/public/2015/manuals/2016_Anthropometry_Procedures_Manual.pdf',
    'hdl': 'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/HDL_J.htm',
    'sbp': 'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BPX_J.htm',
    'demographics': 'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm',
    'alcohol': 'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/ALQ_J.htm',
    'activity': 'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/PAQ_J.htm',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def physical(values, dataset, outcome):
    """Undo experiment scaling; activity returns to derived MET-minutes/week.

    Undoing clipping recovers only the clipped value, not the pre-clipping value.
    Categories are copied without rounding, thresholding, or decoding.
    """
    result = np.array(values, dtype=float, copy=True)
    if dataset == 'housing':
        transform = json.loads((ROOT / 'z_transform.json').read_text())
        lo, hi = np.array(transform['minimum']), np.array(transform['maximum'])
        result[:, 1] *= 100000  # sklearn stores the target in $100,000 units.
        result[:, 2:5] = result[:, 2:5] * (hi - lo) + lo
    else:
        scaling = json.loads((NHANES / 'cohort_manifest.json').read_text())['scaling']
        loc, scale = np.array(scaling['xy_location']), np.array(scaling['xy_scale'])
        which = [0, 1, 2 if outcome == 'hdl' else 3]
        result[:, :3] = result[:, :3] * scale[which] + loc[which]
        lo, hi = np.array(scaling['z_cont_min']), np.array(scaling['z_cont_max'])
        result[:, 3:7] = result[:, 3:7] * (hi - lo) + lo
        result[:, 6] = np.expm1(result[:, 6]) * 60
    if not np.isfinite(result).all():
        raise ValueError('nonfinite inverse transformation')
    return result


def radii(dataset, outcome, category=None):
    if dataset == 'housing':
        # Finest common public grids, including $14999/$500001 price codes.
        return np.array([.00005, .5, .005, .005, .5])
    # The exact cycle contrasts are the last five of the fourteen categories.
    # Baseline=2007; first contrast=2009; last four=2011 and later.
    early = not np.any(np.asarray(category)[-4:] == 1)
    return np.array([.005 if early else .05, .05,
                     .5 if outcome == 'hdl' else 1/6, .5, .005, .5, 2.])


def literal_mask(reference, queries):
    # Tuple equality implements numeric float equality, including +0 == -0.
    members = set(map(tuple, reference))
    return np.fromiter((tuple(row) in members for row in queries), bool, len(queries))


def interval_mask(reference, queries, dataset, outcome, factor=1., price_radius=None):
    """At least one SAME reference row must meet EVERY numeric/category condition."""
    d = 5 if dataset == 'housing' else 7
    result = np.zeros(len(queries), dtype=bool)
    categories = np.unique(reference[:, d:], axis=0) if dataset == 'nhanes' else [np.empty(0)]
    for category in categories:
        ti = np.all(reference[:, d:] == category, axis=1)
        qi = np.all(queries[:, d:] == category, axis=1)
        if not qi.any():
            continue
        radius = radii(dataset, outcome, category) * factor
        if price_radius is not None:
            assert dataset == 'housing'
            radius[1] = price_radius
        origin = reference[ti, :d].mean(axis=0)
        a = (reference[ti, :d] - origin) / radius
        b = (queries[qi, :d] - origin) / radius
        distance, _ = cKDTree(a).query(b, k=1, p=np.inf, workers=1)
        # Only floating-point arithmetic guard; no data-dependent substantive radius.
        guard = 128 * np.finfo(float).eps * max(1., np.max(np.abs(a)), np.max(np.abs(b)))
        result[qi] = distance <= 1. + guard
    return result


def grid_error(values, step):
    units = values / step
    return float(np.max(np.abs(units - np.rint(units))))


def audit_recording_grids():
    """Check the public data, not model outputs, against the stated grids."""
    records = []
    frame = fetch_california_housing(as_frame=True).frame
    for name, step in [('MedInc', .0001), ('MedHouseVal', .00001),
                       ('Latitude', .01), ('Longitude', .01), ('HouseAge', 1.)]:
        error = grid_error(frame[name].to_numpy(), step)
        assert error < 1e-7
        records.append(dict(source='sklearn public Housing', column=name,
                            step_in_stored_units=step, grid_error_in_steps=error))
    # Full raw files establish the cycles' actual released decimal grids.
    specifications = [('BMX', [('BMXBMI', None), ('BMXWAIST', .1)]),
                      ('HDL', [('LBDHDD', 1.)]),
                      ('BPX', [('BPXSY1', 2.), ('BPXSY2', 2.), ('BPXSY3', 2.)]),
                      ('DEMO', [('RIDAGEYR', 1.), ('INDFMPIR', .01)]),
                      ('ALQ', [('ALQ130', 1.)]),
                      ('PAQ', [(c, 1.) for c in ('PAQ655', 'PAD660', 'PAQ670', 'PAD675')])]
    raw = NHANES / 'public_raw'
    for component, specs in specifications:
        paths = sorted(raw.glob(component + '_*.xpt'))
        assert len(paths) == 6
        for path in paths:
            data = pd.read_sas(path, format='xport')
            for name, step in specs:
                if step is None:
                    step = .01 if path.stem[-1] in 'EF' else .1
                error = grid_error(data[name].dropna().to_numpy(), step)
                assert error < 1e-7, (path, name, error)
                records.append(dict(source=str(path), source_sha256=digest(path), column=name,
                                    step_in_stored_units=step, grid_error_in_steps=error))
    with np.load(NHANES / 'cohort.npz') as cohort:
        for outcome in ('hdl', 'sbp'):
            data = physical(np.column_stack([cohort['x'], cohort['y'][:, 0 if outcome == 'hdl' else 1], cohort['z']]), 'nhanes', outcome)
            for j, step in [(2, 1. if outcome == 'hdl' else 1/3), (6, 4.)]:
                error = grid_error(data[:, j], step)
                assert error < 1e-7
                records.append(dict(source='frozen full NHANES cohort', outcome=outcome,
                                    column='outcome' if j == 2 else 'derived MET-minutes/week',
                                    step_in_stored_units=step, grid_error_in_steps=error))
    return records


def validate_search():
    """Known copied/jittered records and an independent all-pairs calculation."""
    checked = 0
    for dataset, outcome in [('housing', 'medhouseval'), ('nhanes', 'hdl'), ('nhanes', 'sbp')]:
        train, test, generated, _, _ = arrays(dataset, outcome, 500, 0)
        t, p, q = [physical(a, dataset, outcome) for a in (train, test, generated)]
        d = 5 if dataset == 'housing' else 7
        assert interval_mask(t, t, dataset, outcome).all()
        jittered = t.copy()
        for i in range(len(t)):
            jittered[i, :d] += .9 * radii(dataset, outcome, t[i, d:])
        assert interval_mask(t, jittered, dataset, outcome).all()
        # Isolated targets: just inside/outside EACH numeric bound, and category mismatches.
        for source in t[:3]:
            for j in range(d):
                inside, outside = source.copy(), source.copy()
                radius = radii(dataset, outcome, source[d:])[j]
                inside[j] += .999 * radius
                outside[j] += 1.001 * radius
                assert interval_mask(source[None], inside[None], dataset, outcome)[0]
                assert not interval_mask(source[None], outside[None], dataset, outcome)[0]
                checked += 2
            if dataset == 'nhanes':
                wrong = source.copy(); wrong[d] = 1 - wrong[d]
                assert not interval_mask(source[None], wrong[None], dataset, outcome)[0]
                tiny = source.copy(); tiny[d] += 1e-12
                assert not interval_mask(source[None], tiny[None], dataset, outcome)[0]
        # Real and deliberately close queries, including duplicate references.
        small = np.concatenate([t[:100], t[:2]])
        queries = np.concatenate([q[:100], p[:100], jittered[:100], t[:100]])
        for factor in PROFILES.values():
            brute = []
            for row in queries:
                radius = radii(dataset, outcome, row[d:]) * factor
                cat = np.all(small[:, d:] == row[d:], axis=1)
                close = np.all(np.abs(small[:, :d] - row[:d]) <= radius, axis=1)
                brute.append(np.any(cat & close))
            np.testing.assert_array_equal(interval_mask(small, queries, dataset, outcome, factor), brute)
        # Nonfinite records cannot silently produce a reassuring count.
        assert not literal_mask(train, train + 1e-6).any()
    return dict(identity_and_jitter_controls=True, inside_outside_bound_checks=checked,
                exact_categories_including_tiny_category_changes=True,
                independent_all_pairs_crosschecks=9, duplicate_references_checked=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args(); root = args.output
    root.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    config = dict(scope='Original observed Housing and NHANES only; beta_hat_real comparison',
                  models=270, generated_records_per_model=20000,
                  primary_rule='Every noncategorical coordinate within half its public recording-grid increment of the SAME training row; every categorical coordinate exactly equal.',
                  category_rule='All 14 NHANES contrast coordinates exactly equal; no tolerance, rounding, or thresholding. Housing has no categorical coordinates.',
                  units='Undo frozen experiment scaling; undo log1p for derived activity. Use clipped values where the original representation clips.',
                  housing_primary_radii=dict(MedInc=.00005, house_value_USD=.5, latitude_degrees=.005, longitude_degrees=.005, house_age_years=.5),
                  nhanes_primary_radii=dict(BMI_2007_2010=.005, BMI_2011_2018=.05, waist_cm=.05, HDL_mg_dL=.5, mean_SBP_mmHg=1/6, age_years=.5, poverty_income_ratio=.005, alcohol_quantity=.5, derived_leisure_MET_minutes_week=2.),
                  housing_price_note='Finest common dollar grid is $1 because of $14999 and $500001 codes; all other values are $100 multiples. Separate $50-price-radius sensitivity does not alter other radii.',
                  derived_sbp_note='Readings are even mmHg. Means of 1, 2 or 3 readings lie on a common 1/3-mmHg grid; half that increment is 1/6. This is arithmetic storage precision, not clinical measurement accuracy.',
                  derived_activity_note='Integer days and minutes, weights 8 and 4, imply a 4-MET-minute grid; radius 2 after inverse log transformation.',
                  profiles=PROFILES, sources=SOURCES,
                  literature_limit='Hornby and Hu (2021), sections 2.2-2.3, support coordinatewise interval matching and allow absolute variable-specific radii. They do NOT prescribe half-recording-increment radii. This operational precision choice is ours, not a published universal memorization cutoff. We report matching counts, not their partially-synthetic-data identification-risk statistic.',
                  interpretation='Zero matches rules out only matches under the stated narrow intervals, not memorization or privacy risk. No acceptable memorization rate is asserted.',
                  heldout_baseline='All saved independent heldout records searched against the same training set. NHANES uses both saved 2000-record heldout blocks (4000 total). Housing uses the saved 4096-record test set. Compare rates because counts differ.',
                  rounding='No records are rounded or modified. Literal equality is computed on original released arrays, before inverse transformations.',
                  original_metrics_sha256=digest(ROOT/'observed_memorization_four_metrics'/'summary.csv'))
    (root/'config.json').write_text(json.dumps(config, indent=2))
    (root/'recording_grid_audit.json').write_text(json.dumps(audit_recording_grids(), indent=2))
    controls = validate_search()
    rows, manifest = [], []
    for dataset, outcome in [('housing', 'medhouseval'), ('nhanes', 'hdl'), ('nhanes', 'sbp')]:
        for n in (500, 2000, 8000):
            for rep in range(30):
                train, test, generated, other, path = arrays(dataset, outcome, n, rep)
                if dataset == 'nhanes':
                    test = np.concatenate([test, other])
                assert len(train) == n and len(generated) == 20000
                assert all(np.isfinite(a).all() for a in (train, test, generated))
                literal = int(literal_mask(train, generated).sum())
                literal_test = int(literal_mask(train, test).sum())
                t, p, q = [physical(a, dataset, outcome) for a in (train, test, generated)]
                primary = None
                for profile, factor in PROFILES.items():
                    qm = interval_mask(t, q, dataset, outcome, factor)
                    pm = interval_mask(t, p, dataset, outcome, factor)
                    row = dict(dataset=dataset, outcome=outcome, n=n, replication=rep, profile=profile,
                               numeric_radius_multiplier=factor, training_records=n,
                               generated_records=len(q), generated_matches=int(qm.sum()),
                               generated_match_rate=float(qm.mean()), heldout_records=len(p),
                               heldout_matches=int(pm.sum()), heldout_match_rate=float(pm.mean()),
                               literal_exact_matches_no_rounding=literal, heldout_literal_matches=literal_test)
                    rows.append(row)
                    if profile == 'primary':
                        primary = (qm, pm)
                if dataset == 'housing':
                    qm = interval_mask(t, q, dataset, outcome, price_radius=50.)
                    pm = interval_mask(t, p, dataset, outcome, price_radius=50.)
                    rows.append(dict(row, profile='housing_price_radius_50_USD', numeric_radius_multiplier=1.,
                                     generated_matches=int(qm.sum()), generated_match_rate=float(qm.mean()),
                                     heldout_matches=int(pm.sum()), heldout_match_rate=float(pm.mean())))
                assert primary is not None
                for tag, mask in [('generated', primary[0]), ('heldout', primary[1])]:
                    if mask.any():
                        np.save(root/f'{dataset}_{outcome}_n{n}_rep{rep}_{tag}_primary_hit_indices.npy', np.flatnonzero(mask))
                manifest.append(dict(dataset=dataset, outcome=outcome, n=n, replication=rep,
                                     source_path=str(path.resolve()), source_sha256=digest(path)))
            print(f'{dataset}/{outcome}/n{n}: {len(manifest)} models finished', flush=True)
    write_csv(root/'models.csv', rows)
    (root/'source_manifest.json').write_text(json.dumps(manifest, indent=2))
    summary = []
    for dataset, outcome in [('housing', 'medhouseval'), ('nhanes', 'hdl'), ('nhanes', 'sbp')]:
        for n in (500, 2000, 8000):
            for profile in [*PROFILES, *(['housing_price_radius_50_USD'] if dataset == 'housing' else [])]:
                group = [r for r in rows if (r['dataset'], r['outcome'], r['n'], r['profile']) == (dataset, outcome, n, profile)]
                assert len(group) == 30
                total = {k: sum(r[k] for r in group) for k in ('generated_records', 'generated_matches', 'heldout_records', 'heldout_matches', 'literal_exact_matches_no_rounding', 'heldout_literal_matches')}
                summary.append(dict(dataset=dataset, outcome=outcome, n=n, profile=profile, fitted_models=30,
                                    **total, generated_match_rate=total['generated_matches']/total['generated_records'],
                                    heldout_match_rate=total['heldout_matches']/total['heldout_records']))
    write_csv(root/'summary.csv', summary)
    original = read_csv(ROOT/'observed_memorization_four_metrics'/'summary.csv')
    combined = []
    for old in original:
        row = dict(old)
        value = row.pop('exact_copies', row.get('literal_exact_matches_no_rounding', None))
        row['literal_exact_matches_no_rounding'] = value
        current = next(r for r in summary if (r['dataset'], r['outcome'], str(r['n']), r['profile']) == (old['dataset'], old['outcome'], old['n'], 'primary'))
        assert int(value) == current['literal_exact_matches_no_rounding']
        row.update(recording_precision_matches=current['generated_matches'],
                   heldout_recording_precision_matches=current['heldout_matches'],
                   heldout_records_searched=current['heldout_records'])
        combined.append(row)
    write_csv(root/'four_metrics_with_precision_lookup.csv', combined)
    report = ['Observed Housing and NHANES: literal and recording-precision lookup', '',
              '30 original models per row; 20000 generated rows per model. No models fitted or samples regenerated.',
              'Categories must match exactly. Numerical intervals apply jointly to the SAME training row.',
              'Primary radius = half the public recording-grid increment, in original units; derived activity is inverted before matching.',
              'This precision convention is an operational choice, not a published universal cutoff or a hypothesis test.', '',
              'dataset / outcome / n / profile / literal exact matches--no rounding / precision matches / generated searched / heldout matches / heldout searched']
    for r in summary:
        report.append(' / '.join(str(r[k]) for k in ('dataset', 'outcome', 'n', 'profile', 'literal_exact_matches_no_rounding', 'generated_matches', 'generated_records', 'heldout_matches', 'heldout_records')))
    report += ['', 'Half/double radius profiles assess sensitivity; they are not selected using generated-match counts.',
               'The additional Housing $50 price radius addresses its $100 interior grid; $14999/$500001 special codes motivate the finer primary $0.50 radius.',
               'A heldout match can occur by chance or because different people/blocks share the released variables. Counts are not estimates of memorization rates.',
               'Zero precision matches does not contradict negative C_T or a train/test MSE gap: this lookup detects only very close full-row reproduction.',
               'MSE, W1, C_T and literal-copy numerical results in the four-metric table are preserved.', '',
               'Changes: exact copies -> Literal exact matches--no rounding; added separate recording-precision counts, sensitivity counts, heldout comparison, sources and validation.']
    (root/'report.txt').write_text('\n'.join(report)+'\n')
    assert len(manifest) == 270 and len(rows) == 900
    audit = dict(status='passed', models=270, unique_models=len({(r['dataset'],r['outcome'],r['n'],r['replication']) for r in manifest}),
                 generated_records_searched=5400000, profiles_evaluated=len(rows),
                 **controls, seconds=time.perf_counter()-start)
    (root/'audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__':
    main()
