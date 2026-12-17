"""Independent checkpoint/release/OOF audit after the pilot finishes."""
import json
from pathlib import Path
import numpy as np
import Simulations.housing_nn.launch
import torch
from threadpoolctl import threadpool_limits
from Simulations.groupsort_pilot.model import Network, certificate, predict
from Simulations.groupsort_pilot.run import RUN, SIM, H, sha, array_sha, read
from Simulations.nhanes_design.context import atomic_json
from Simulations.real_data.data import load_california_housing_split


def main():
    torch.set_num_threads(1)
    limits = threadpool_limits(limits=1)
    assert read(RUN / 'report.json')['status'] == 'complete'
    protocol = read(RUN / 'protocol.json')
    assert all(sha(p) == h for p, h in protocol['source_sha256'].items())
    selections = read(RUN / 'selections_frozen.json')
    assert selections['coefficient_results_used'] is False
    assert selections['protocol_sha256'] == sha(RUN / 'protocol.json')
    reserve = read(H / 'nn_remedy_v2_corrected/protocol.json')['reserve_by_replication']['rep0']
    original_indices = np.load(H / 'original_ddpm_heldout/evaluation_indices.npz')
    full_housing = load_california_housing_split(save_artifacts=False).full.matrix_xy_z()
    housing_overlaps = {}
    for n in [500, 8000]:
        context = torch.load(H / 'remedy1_ar_full/contexts' / f'observed_n{n}_rep0.pt', map_location='cpu', weights_only=False)
        ids = original_indices[f'train_n{n}_rep0']
        assert np.array_equal(full_housing[ids], context['real'].matrix_xy_z())
        housing_overlaps[str(n)] = len(np.intersect1d(ids, reserve))
        assert housing_overlaps[str(n)] == 0
    cohort = np.load(SIM / 'nhanes_design/cohort.npz')
    assert not len(np.intersect1d(cohort['construction'], cohort['pool']))
    assert not len(np.intersect1d(cohort['construction'], cohort['holdout']))
    checkpoints, maximum_difference, maximum_gradient_ratio = [], 0., 0.
    for path in sorted((RUN / 'evaluation_fits').glob('*.json')):
        row = read(path)
        meta = read(RUN / 'releases' / f'{row["name"]}.json')
        matrix = np.load(RUN / 'releases' / f'{row["name"]}.npy', mmap_mode='r')
        weights_file = RUN / 'models' / f'{path.stem}.pt'
        prediction_file = path.with_suffix('.npz')
        assert row['selection_sha256'] == sha(RUN / 'selections_frozen.json')
        assert row['model_sha256'] == sha(weights_file)
        assert row['predictions_sha256'] == sha(prediction_file)
        stored = torch.load(weights_file, map_location='cpu', weights_only=True)
        net = Network(stored['input_dimension'], stored['config'], stored['seed'])
        net.load_state_dict(stored['state'])
        net.eval()
        cert = certificate(net)
        assert cert['certified_lipschitz'] <= cert['L'] + 1e-6
        assert np.allclose(cert['row_norms'], row['diagnostics']['row_norms'], atol=1e-12, rtol=1e-12)
        p = np.load(prediction_file)
        ix = np.unique(np.r_[np.arange(min(64, len(p['indices']))), np.arange(max(0, len(p['indices']) - 64), len(p['indices']))])
        z = np.array(matrix[p['indices'][ix], meta['targets']:])
        actual = predict(net, z)
        difference = float(np.max(np.abs(actual - p['predictions'][ix])))
        maximum_difference = max(maximum_difference, difference)
        assert np.allclose(actual, p['predictions'][ix], atol=2e-5, rtol=1e-5), (path, difference)
        query = torch.tensor(z[:32], dtype=torch.float32, requires_grad=True)
        gradient = torch.autograd.grad(net(query).sum(), query)[0]
        gradient_ratio = float(torch.linalg.vector_norm(gradient, dim=1).max()) / cert['L']
        maximum_gradient_ratio = max(maximum_gradient_ratio, gradient_ratio)
        assert gradient_ratio <= 1 + 1e-5
        checkpoints.append(dict(name=path.stem, prediction_max_difference=difference,
                                maximum_gradient_to_L_ratio=gradient_ratio))
    assert len(checkpoints) == 160
    for path in (RUN / 'cells').glob('*.json'):
        cell = read(path)
        meta = read(RUN / 'releases' / f'{cell["name"]}.json')
        assert array_sha(np.load(RUN / 'releases' / f'{cell["name"]}.npy', mmap_mode='r')) == meta['release_sha256']
        assert all(sha(p) == h for p, h in meta['source_sha256'].items())
        assert selections['frozen_unix'] < path.stat().st_mtime
        for fit in cell['fit_diagnostics']:
            assert fit['training_mse'][fit['selected_start']] == min(fit['training_mse'])
    atomic_json(RUN / 'audit.json', dict(status='passed', checkpoints_verified=len(checkpoints),
                all_source_hashes_verified=True, all_release_hashes_verified=True,
                housing_development_training_overlap=housing_overlaps,
                nhanes_development_training_overlap=0, selection_used_training_loss_only=True,
                maximum_reloaded_prediction_difference=maximum_difference,
                maximum_gradient_to_L_ratio=maximum_gradient_ratio, checkpoints=checkpoints))
    print(json.dumps(dict(status='passed', checkpoints=len(checkpoints),
                         max_prediction_difference=maximum_difference, max_gradient_to_L_ratio=maximum_gradient_ratio)))


if __name__ == '__main__':
    main()
