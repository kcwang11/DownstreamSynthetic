"""Normalize legacy Housing comparison records without changing frozen fit code."""
import time
import Simulations.housing_nn.launch
from Simulations.groupsort_pilot import run
from Simulations.nhanes_design.context import atomic_json


def normalize(releases):
    normalized = []
    for source in releases:
        meta = dict(source)
        if meta['dataset'] == 'housing':
            raw = meta['comparison_estimates']
            meta['comparison_estimates'] = dict(
                ordinary=[float(raw['beta_no_remedy'])],
                conditional=[float(raw['beta_remedy1'])],
                calibrated=[float(raw['beta_calibrated'])],
                constrained=[float(raw['beta_constrained'])],
                previous_nn=[float(raw['previous_nn'])],
                frozen_relu=raw['frozen_relu'])
        normalized.append(meta)
    return normalized


def main():
    releases = normalize([run.read(p) for p in sorted((run.RUN / 'releases').glob('*.json'))])
    assert len(releases) == 6
    run.report(releases)
    atomic_json(run.RUN / 'report_adapter.json', dict(
        reason='Legacy Housing baseline contains CSV string metadata alongside estimates; extract the coefficient fields explicitly.',
        fitting_code_changed=False, selections_changed=False, fits_repeated=False,
        adapter_sha256=run.sha(__file__), report_unix=time.time()))
    run.status('complete', cells=6, fitted_restarts=160, report_adapter=True)


if __name__ == '__main__':
    main()
