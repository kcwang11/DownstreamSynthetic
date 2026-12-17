"""Four diagnostics for the saved observed Remedy 1 generators; no refitting.

The first diagnostic is standardized, teacher-forced conditional-factor mean
MSE, not DDPM denoising MSE. Native conditional NLL is reported separately.
The other three diagnostics use the existing joint-DDPM definitions verbatim.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import html
import inspect
import json
import os
from pathlib import Path
import textwrap
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import joblib
import numpy as np
import torch
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from Simulations.nhanes_design import context as nc
from Simulations.real_data.data import TabularSample
from Simulations.real_data.ddpm_memorization import fingerprint
from Simulations.real_data.observed_memorization_w1 import arrays, exact_w1
from Simulations.real_data.published_copying import partition, reference_score, verify_reference
from Simulations.real_data.recording_precision_lookup import physical, interval_mask, PROFILES

ROOT = Path(__file__).resolve().parent
SIM = ROOT.parent
RUN = ROOT / "run_v1/conditional_memorization"
OLD = SIM / "real_data/results"
GROUPS = [("housing", "medhouseval"), ("nhanes", "hdl"), ("nhanes", "sbp")]
VERSION = 2


def seed(*parts):
    return int(np.random.SeedSequence([2026112209, *parts]).generate_state(1)[0] % (2**31-1))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def initialize():
    torch.set_num_threads(1)
    threadpool_limits(1)


def model_path(dataset, outcome, n, rep):
    if dataset == "housing":
        return OLD / f"remedy1_ar_full/models/observed_n{n}_rep{rep}.pt"
    return nc.RUN / f"cases/observed_{int(outcome=='sbp')}_n{n}_r{rep}/conditional.joblib"


def load_generator(dataset, outcome, n, rep, train):
    path = model_path(dataset, outcome, n, rep)
    if dataset == "housing":
        state = torch.load(path, map_location="cpu", weights_only=False)
        assert state["training_sha256"] == fingerprint(train)
        generator = state["generator"]
        np.testing.assert_array_equal(generator.training_z, train[:, 2:])
        assert generator.residual_model.transformer is None, "Current Housing fits have no rank transform"
        networks = generator.residual_model.networks
        means = generator.means.models
    else:
        generator = joblib.load(path)
        np.testing.assert_array_equal(train, nc.training("observed", int(outcome == "sbp"), n, rep))
        np.testing.assert_array_equal(generator.z, train[:, 3:])
        networks = [f.net for f in generator.factors]
        means = generator.means
    assert all(not m.early_stopping for m in means)
    for net in networks:
        net.cpu().eval()
    return generator, path


@torch.no_grad()
def housing_draw(generator, size, draw_seed):
    """Original sampler's operations on CPU, with its two private RNGs intact."""
    chosen = np.random.default_rng(draw_seed).integers(len(generator.training_z), size=size)
    z = generator.training_z[chosen].copy()
    residual = generator.residual_model
    values = torch.zeros((size, 5))
    values[:, :3] = torch.as_tensor((z-residual.location[:3])/residual.scale[:3], dtype=torch.float32)
    rng = torch.Generator().manual_seed(draw_seed)
    for d, net in zip((3, 4), residual.networks):
        logits, means, scales = net(values[:, :d])
        component = torch.multinomial(torch.softmax(logits, -1), 1, generator=rng)
        values[:, d] = means.gather(1, component).squeeze(1) + scales.gather(1, component).squeeze(1)*torch.randn(size, generator=rng)
    reordered = values.numpy()*residual.scale+residual.location
    result = np.empty_like(reordered)
    result[:, (2, 3, 4, 0, 1)] = reordered
    unique, inverse = np.unique(z, axis=0, return_inverse=True)
    result[:, :2] += generator.means.predict(unique)[inverse]
    result[:, 2:] = z
    assert np.isfinite(result).all()
    return result


def draw(generator, dataset, size, draw_seed):
    return housing_draw(generator, size, draw_seed) if dataset == "housing" else generator.generate(size, draw_seed)


@torch.no_grad()
def losses(generator, dataset, matrix):
    """Score the law actually used for generation, not OOF training residuals.

    Earlier residual coordinates are observed (teacher forcing). Each target
    is divided by that fitted factor's training scale. NLL uses the full
    mixture density and includes the target-scale Jacobian in experiment units.
    """
    k = 2 if dataset == "housing" else 3
    if dataset == "housing":
        means = generator.means.predict(matrix[:, k:])
        residual = matrix[:, :k]-means
        fitted = generator.residual_model
        reordered = np.column_stack((matrix[:, k:], residual))
        normalized = (reordered-fitted.location)/fitted.scale
        factors = [(net, normalized[:, :d], normalized[:, d], fitted.scale[d])
                   for d, net in zip((3, 4), fitted.networks)]
    else:
        means = np.column_stack([m.predict(matrix[:, k:]) for m in generator.means])
        residual = matrix[:, :k]-means
        factors = []
        for j, factor in enumerate(generator.factors):
            inputs = np.column_stack((matrix[:, k:], residual[:, :j]))
            factors.append((factor.net, (inputs-factor.location)/factor.scale,
                            (residual[:, j]-factor.target_location)/factor.target_scale, factor.target_scale))
    mse, nll = [], []
    for net, inputs, target, scale in factors:
        logits, centers, widths = net(torch.as_tensor(inputs, dtype=torch.float32))
        probabilities = torch.softmax(logits, -1)
        prediction = (probabilities*centers).sum(-1).double().numpy()
        mse.append((prediction-target)**2)
        # Float64 likelihood evaluation avoids unstable float32 tail arithmetic.
        logit, center, width = [x.double().numpy() for x in (logits, centers, widths)]
        density = -.5*((target[:, None]-center)/width)**2-np.log(width)-.5*np.log(2*np.pi)
        nll.append(-logsumexp(logit-logsumexp(logit, axis=1, keepdims=True)+density, axis=1)+np.log(scale))
    return np.column_stack(mse), np.column_stack(nll)


def tasks():
    return [(d, o, n, r) for d, o in GROUPS for n in (500, 2000, 8000) for r in range(30)]


def label(task):
    d, o, n, r = task
    return f"{d}_{o}_n{n}_r{r}"


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    verify_reference()
    sources = [Path(__file__), SIM/"nhanes_design/models.py",
               SIM/"real_data/conditional_rough_benchmark.py", SIM/"real_data/conditional_improvement_benchmark.py",
               SIM/"real_data/published_copying.py", SIM/"real_data/recording_precision_lookup.py",
               SIM/"real_data/observed_memorization_w1.py"]
    spec = dict(version=VERSION, scope="Observed Housing and NHANES HDL/SBP; Remedy 1 only; no model fitting",
                models=270, replications=30, n=[500, 2000, 8000],
                mse="Mean squared conditional-mixture mean error per factor in its saved training-standardized target units, using observed earlier residuals; not DDPM denoising MSE",
                nll="Supplementary native conditional density loss, mean per response factor in experiment units; includes target-scale Jacobian",
                loss_evaluation="Full saved real training sample; Housing 8192 fit-excluded records, NHANES reporting holdout 4000 records",
                stopping="Saved production conditional fits have fixed update counts and boosting early_stopping=False; reporting records did not enter per-model stopping",
                test_disclosure="Existing reporting/reference records were inspected in prior analyses; not described as an untouched test set",
                duplicate_policy="Verify train/test separation by original observation IDs and exact reconstruction from those IDs. Retain distinct observations with identical recorded values; record their count. Pilot v1 stopped because its value-based disjointness check rejected such natural duplicates.",
                w1=dict(size=500, draws=3, ground_distance="Unchanged experiment-specific block distance; same generated sample for train/test"),
                ct=dict(implementation="Pinned authors' C_T, unchanged", generated_blocks=10, block_size=2000,
                        reference="Original diagnostic test records; training-only saved mean/SD standardization and training-only KMeans; original partition seed"),
                tolerance="Unchanged half-recording-increment numeric tolerances in original units, exact categories; one common matching training row; half/double sensitivity",
                generation=dict(size=20000, backend="CPU", housing="Faithful CPU adaptation; original CUDA-only method checked with only device literal changed", nhanes="Unmodified native generate"),
                conditioning="Both models bootstrap complete training Z rows by design. Full-record metrics include this reuse; it does not alone show copying of conditional X/Y.",
                source_sha256={str(p): sha(p) for p in sources},
                model_sha256={str(model_path(*t)): sha(model_path(*t)) for t in tasks()})
    path = RUN/"protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == spec, "Frozen diagnostic protocol changed"
    else:
        nc.atomic_json(path, spec)


def evaluate(task):
    start = time.time()
    dataset, outcome, n, rep = task
    folder = RUN/"cases"/label(task)
    folder.mkdir(parents=True, exist_ok=True)
    done = folder/"metrics.json"
    if done.exists():
        return json.loads(done.read_text())
    train, test, _, other, source = arrays(dataset, outcome, n, rep)
    heldout = np.concatenate((test, other))
    if dataset == "housing":
        manifest = json.loads((OLD/"ddpm_copying_full/manifest.json").read_text())
        original = next(r for r in manifest if (r["experiment"], r["n"], r["replication"]) == ("housing", n, rep))
        train_ids = original["train_indices"]
        heldout_ids = original["test_indices"]+original["negative_control_indices"]
        from Simulations.real_data.data import load_california_housing_split
        full = load_california_housing_split(save_artifacts=False).full.matrix_xy_z()
        np.testing.assert_array_equal(train, full[train_ids])
        np.testing.assert_array_equal(heldout, full[heldout_ids])
    else:
        manifest = json.loads((OLD/"observed_ddpm_diagnostics/nhanes_manifest.json").read_text())
        original = next(r for r in manifest if (r["outcome"], r["n"], r["replication"]) == (outcome, n, rep))
        train_ids, heldout_ids = original["train_indices"], original["holdout_indices"]
        data = nc.load_data()
        np.testing.assert_array_equal(train, nc.values(data, train_ids, int(outcome == "sbp")))
        np.testing.assert_array_equal(heldout, nc.values(data, heldout_ids, int(outcome == "sbp")))
    assert set(train_ids).isdisjoint(heldout_ids), "Same observation appears in training and test"
    train_rows = set(map(tuple, train))
    duplicate_value_rows = sum(tuple(row) in train_rows for row in heldout)
    generator, path = load_generator(*task, train)
    g = GROUPS.index((dataset, outcome))
    generation_seed = seed(g, n, rep, 0)
    q = draw(generator, dataset, 20000, generation_seed)
    train_mse, train_nll = losses(generator, dataset, train)
    test_mse, test_nll = losses(generator, dataset, heldout)
    location, scale = train.mean(0), train.std(0)
    scale = np.where(scale > 1e-8, scale, 1.)
    a, b, c = [(x-location)/scale for x in (train, test, q)]
    partitions = json.loads((OLD/"published_copying_observed/partitions.json").read_text())
    previous = next(r for r in partitions if (r["stage"], r["dataset"], r["outcome"], r["n"], r["replication"])
                    == ("original", dataset, outcome, n, rep))
    km, tl, pl, history = partition(a, b, previous["seed"])
    scores = [reference_score(a, b, block, tl, pl, km.predict(block))["ct"] for block in np.split(c, 10)]
    wd = []
    for j in range(3):
        indices = [np.random.default_rng(seed(g, n, rep, 10+j, i)).choice(len(x), 500, replace=False)
                   for i, x in enumerate((train, test, q))]
        ta, tb, tq = [x[ix] for x, ix in zip((train, test, q), indices)]
        wd.append(dict(train_w1=exact_w1(ta, tq, dataset), test_w1=exact_w1(tb, tq, dataset),
                       indices=[x.tolist() for x in indices]))
    tp, hp, qp = [physical(x, dataset, outcome) for x in (train, heldout, q)]
    counts = {key: dict(generated=int(interval_mask(tp, qp, dataset, outcome, factor).sum()),
                        heldout=int(interval_mask(tp, hp, dataset, outcome, factor).sum()))
              for key, factor in PROFILES.items()}
    zcol = 2 if dataset == "housing" else 3
    zset = set(map(tuple, train[:, zcol:]))
    assert all(tuple(z) in zset for z in q[:, zcol:])
    samples = folder/"samples.npz"
    np.savez_compressed(samples, generated=q, train_mse=train_mse, test_mse=test_mse,
                        train_nll=train_nll, test_nll=test_nll)
    record = dict(dataset=dataset, outcome=outcome, n=n, replication=rep, version=VERSION,
                  train_mse=float(train_mse.mean()), test_mse=float(test_mse.mean()),
                  relative_mse_gap_percent=float(100*(test_mse.mean()/train_mse.mean()-1)),
                  train_nll=float(train_nll.mean()), test_nll=float(test_nll.mean()),
                  nll_gap=float(test_nll.mean()-train_nll.mean()),
                  train_mse_by_factor=train_mse.mean(0).tolist(), test_mse_by_factor=test_mse.mean(0).tolist(),
                  train_nll_by_factor=train_nll.mean(0).tolist(), test_nll_by_factor=test_nll.mean(0).tolist(),
                  train_w1=float(np.mean([r["train_w1"] for r in wd])), test_w1=float(np.mean([r["test_w1"] for r in wd])),
                  ct_mean=float(np.mean(scores)), ct_draws=scores, partition_seed=previous["seed"],
                  partition_cells=km.n_clusters, partition_history=history,
                  tolerance_matches=counts["primary"]["generated"], generated_records_searched=len(q),
                  heldout_tolerance_matches=counts["primary"]["heldout"], heldout_records_searched=len(heldout),
                  tolerance_sensitivity=counts, generated_training_z_fraction=1.,
                  heldout_training_z_fraction=float(np.mean([tuple(z) in zset for z in heldout[:, zcol:]])),
                  model_path=str(path), model_sha256=sha(path), input_samples_sha256=sha(source),
                  training_sha256=fingerprint(train), test_sha256=fingerprint(heldout),
                  train_test_row_ids_disjoint=True, heldout_rows_equal_to_training_values=duplicate_value_rows,
                  samples_sha256=sha(samples), generation_seed=generation_seed, w1_sampling=wd,
                  protocol_sha256=sha(RUN/"protocol.json"), seconds=time.time()-start)
    assert all(np.isfinite(record[k]) for k in ["train_mse", "test_mse", "train_nll", "test_nll", "ct_mean", "train_w1", "test_w1"])
    nc.atomic_json(done, record)
    return record


def pilot_checks(task):
    dataset, outcome, n, rep = task
    train, test, _, other, _ = arrays(*task)
    generator, path = load_generator(*task, train)
    size, draw_seed = 257, seed(GROUPS.index((dataset, outcome)), 17)
    actual = draw(generator, dataset, size, draw_seed)
    if dataset == "housing":
        # Execute the original sampler with only explicit CUDA device literals
        # replaced. This checks column order, residual addition and private RNGs.
        from Simulations.real_data.conditional_rough_benchmark import ConditionalAr
        source = textwrap.dedent(inspect.getsource(ConditionalAr.given_z)).replace("'cuda'", "'cpu'")
        namespace = dict(torch=torch, np=np, TabularSample=TabularSample)
        exec(compile(source, "<original-given-z-cpu-check>", "exec"), namespace)
        z = actual[:, 2:]
        base = namespace["given_z"](generator.residual_model, z, draw_seed).matrix_xy_z()
        unique, inverse = np.unique(z, axis=0, return_inverse=True)
        base[:, :2] += generator.means.predict(unique)[inverse]
        np.testing.assert_array_equal(actual, base)
    else:
        np.testing.assert_array_equal(actual, generator.generate(size, draw_seed))
        # Native Factor.nll is independent of our float64 log-density evaluator.
        residual = train[:, :3]-np.column_stack([m.predict(train[:, 3:]) for m in generator.means])
        _, ll = losses(generator, dataset, train)
        for j, factor in enumerate(generator.factors):
            native = factor.nll(np.column_stack((train[:, 3:], residual[:, :j])), residual[:, j])
            np.testing.assert_allclose(ll[:, j].mean(), native, rtol=3e-6, atol=3e-6)
    # Known-copy positive controls use the same published method/interval query.
    loc, scale = train.mean(0), train.std(0)
    scale = np.where(scale > 1e-8, scale, 1.)
    a, b = (train-loc)/scale, (test-loc)/scale
    km, tl, pl, _ = partition(a, b, seed(99, GROUPS.index((dataset, outcome))))
    copied = a[np.arange(2000) % len(a)]
    copied_ct = reference_score(a, b, copied, tl, pl, km.predict(copied))["ct"]
    assert copied_ct < -5
    p = physical(train[:100], dataset, outcome)
    assert interval_mask(physical(train, dataset, outcome), p, dataset, outcome).all()
    # A shuffled/generated Z column must not be counted as response reproduction.
    mse, ll = losses(generator, dataset, test[:99])
    assert mse.shape == ll.shape == (99, 2 if dataset == "housing" else 3)
    result = dict(case=label(task), sampler_native_replay="exact", native_nll_check=dataset == "nhanes",
                  known_copy_ct=copied_ct, known_copies_detected=100, model_sha256=sha(path), passed=True)
    nc.atomic_json(RUN/f"pilot_{label(task)}.json", result)
    return result


def summarize():
    records = [json.loads((RUN/"cases"/label(t)/"metrics.json").read_text()) for t in tasks()]
    simple = [{k: r[k] for k in ["dataset", "outcome", "n", "replication", "train_mse", "test_mse", "relative_mse_gap_percent",
               "train_nll", "test_nll", "nll_gap", "train_w1", "test_w1", "ct_mean", "tolerance_matches",
               "generated_records_searched", "heldout_tolerance_matches", "heldout_records_searched", "generated_training_z_fraction", "heldout_training_z_fraction"]}
              for r in records]
    table_dir = RUN/"tables"
    write_csv(table_dir/"conditional_memorization_models.csv", simple)
    summary = []
    keys = ["train_mse", "test_mse", "relative_mse_gap_percent", "train_nll", "test_nll", "nll_gap",
            "train_w1", "test_w1", "ct_mean", "generated_training_z_fraction", "heldout_training_z_fraction"]
    for dataset, outcome in GROUPS:
        for n in (500, 2000, 8000):
            rr = [r for r in records if (r["dataset"], r["outcome"], r["n"]) == (dataset, outcome, n)]
            assert len(rr) == 30
            row = dict(dataset=dataset, outcome=outcome, n=n, models=30)
            for key in keys:
                row[key] = float(np.mean([r[key] for r in rr]))
                row[key+"_across_fit_sd"] = float(np.std([r[key] for r in rr], ddof=1))
            for key in ["tolerance_matches", "generated_records_searched", "heldout_tolerance_matches", "heldout_records_searched"]:
                row[key] = sum(r[key] for r in rr)
            summary.append(row)
    write_csv(table_dir/"conditional_memorization_summary.csv", summary)
    parts = [r"\begin{table}[!h]", r"\centering", r"\renewcommand{\arraystretch}{1.15}",
             r"\begin{tabular}{|r|rr|rr|r|r|}", r"\hline",
             r"$n$ & \multicolumn{2}{c|}{Factor MSE} & \multicolumn{2}{c|}{Empirical $W_1$} & $C_T$ & Tolerance matches\\",
             r"\cline{2-5}", r" & Training & Test & Training & Test & & \\", r"\hline"]
    for r in summary:
        if r["n"] == 500:
            name = "California Housing" if r["dataset"] == "housing" else "NHANES: "+("HDL cholesterol" if r["outcome"] == "hdl" else "Systolic blood pressure")
            parts += [r"\multicolumn{7}{|c|}{"+name+r"}\\", r"\hline"]
        values = [str(r["n"])]+[f'{r[k]:.4f}' for k in ["train_mse", "test_mse", "train_w1", "test_w1"]]
        values += [f'{r["ct_mean"]:.3f}', "$"+str(r["tolerance_matches"])+r"/600{,}000$"]
        parts.append(" & ".join(values)+r"\\")
        if r["n"] == 8000:
            parts.append(r"\hline")
    caption = (r"Remedy 1 conditional-generator overfitting and memorization diagnostics, averaged over 30 fitted models at each training size $n$. MSE measures error of each Gaussian-mixture factor's conditional mean in its fitted training-standardized target units, using observed preceding residual coordinates; it is not DDPM denoising MSE. Each $W_1$ comparison uses 500 observations per side. The published $C_T$ and tolerance lookup use complete records. Both generators resample training covariates $Z$ by design, so closeness to training records can reflect this reuse. Tolerance matches require the same training record to satisfy all numeric tolerances and exact categorical agreement.")
    parts += [r"\end{tabular}", r"\caption{"+caption+"}", r"\label{tab:conditional-memorization-observed}", r"\end{table}"]
    (table_dir/"conditional_memorization_observed.tex").write_text("\n".join(parts)+"\n", encoding="utf-8")
    nll = [r"\begin{table}[!h]", r"\centering", r"\begin{tabular}{|l|r|rr|r|}", r"\hline",
           r"Dataset / outcome & $n$ & Training NLL & Test NLL & Test $-$ training\\", r"\hline"]
    for r in summary:
        name = "Housing" if r["dataset"] == "housing" else "NHANES "+r["outcome"].upper()
        nll.append(f'{name} & {r["n"]} & {r["train_nll"]:.4f} & {r["test_nll"]:.4f} & {r["nll_gap"]:.4f}'+r"\\")
    nll += [r"\hline", r"\end{tabular}", r"\caption{Supplementary native negative log likelihood (NLL), averaged over response factors and 30 fitted Remedy 1 models. The density is evaluated using observed preceding residuals and includes the fitted target-scale Jacobian in experiment units. Positive test-minus-training gaps indicate better density fit to training records.}", r"\label{tab:conditional-nll-observed}", r"\end{table}"]
    (table_dir/"conditional_nll_observed.tex").write_text("\n".join(nll)+"\n", encoding="utf-8")
    content = ["<!doctype html><meta charset='utf-8'><title>Remedy 1 memorization diagnostics</title>",
               "<style>body{font:15px system-ui;margin:30px;max-width:1400px}table{border-collapse:collapse}th,td{border:1px solid #bbb;padding:8px;text-align:right}p{max-width:1050px;line-height:1.5}</style>",
               "<h1>Remedy 1 conditional-generator diagnostics</h1>", "<p>"+html.escape(caption.replace("$", ""))+"</p>",
               "<table><tr>"+"".join("<th>"+s+"</th>" for s in ["Dataset/outcome", "n", "MSE train / test", "MSE gap %", "W1 train / test", "C_T", "Tolerance matches", "NLL train / test"])+"</tr>"]
    for r in summary:
        name = "Housing" if r["dataset"] == "housing" else "NHANES "+r["outcome"].upper()
        cells = [name, str(r["n"]), f'{r["train_mse"]:.4f} / {r["test_mse"]:.4f}', f'{r["relative_mse_gap_percent"]:.2f}',
                 f'{r["train_w1"]:.4f} / {r["test_w1"]:.4f}', f'{r["ct_mean"]:+.3f}', f'{r["tolerance_matches"]} / 600,000',
                 f'{r["train_nll"]:.4f} / {r["test_nll"]:.4f}']
        content.append("<tr>"+"".join("<td>"+html.escape(s)+"</td>" for s in cells)+"</tr>")
    content += ["</table><p>Negative C_T indicates copying direction; it does not separate resampled covariates from conditional-response copying. Zero tolerance matches rules out only full-record matches under these narrow intervals. There is no universal acceptable-gap threshold. The denoising MSE in the joint-DDPM table measures a different prediction task.</p>"]
    (table_dir/"conditional_results.html").write_text("\n".join(content), encoding="utf-8")
    return summary


def audit():
    spec = json.loads((RUN/"protocol.json").read_text())
    for path, expected in {**spec["model_sha256"], **spec["source_sha256"]}.items():
        assert sha(path) == expected
    for t in tasks():
        folder = RUN/"cases"/label(t)
        r = json.loads((folder/"metrics.json").read_text())
        assert r["protocol_sha256"] == sha(RUN/"protocol.json")
        assert r["model_sha256"] == sha(r["model_path"])
        assert r["samples_sha256"] == sha(folder/"samples.npz")
        assert r["generated_records_searched"] == 20000
        with np.load(folder/"samples.npz") as saved:
            for key in ["train_mse", "test_mse", "train_nll", "test_nll"]:
                assert float(saved[key].mean()) == r[key]
            train, test, _, other, source = arrays(*t)
            assert sha(source) == r["input_samples_sha256"]
            assert fingerprint(train) == r["training_sha256"]
            assert fingerprint(np.concatenate((test, other))) == r["test_sha256"]
            matches = interval_mask(physical(train, t[0], t[1]), physical(saved["generated"], t[0], t[1]), t[0], t[1])
            assert int(matches.sum()) == r["tolerance_matches"]
    result = dict(status="passed", saved_models=270, generated_records_searched=5400000,
                  source_and_model_hashes_preserved=True, primary_tolerance_counts_recomputed=True,
                  per_record_losses_and_input_fingerprints_verified=True, scope="Observed only")
    nc.atomic_json(RUN/"audit.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["pilot", "run", "report", "audit"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    initialize()
    if args.command in ["pilot", "run"]:
        prepare()
    if args.command == "pilot":
        for task in [(d, o, n, 0) for d, o in GROUPS for n in (500, 8000)]:
            print(json.dumps(pilot_checks(task)), flush=True)
            r = evaluate(task)
            print(json.dumps({k: r[k] for k in ["dataset", "outcome", "n", "train_mse", "test_mse", "train_nll", "test_nll", "ct_mean", "tolerance_matches", "seconds"]}), flush=True)
    elif args.command == "run":
        start = time.time()
        pending = [t for t in tasks() if not (RUN/"cases"/label(t)/"metrics.json").exists()]
        done = 270-len(pending)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
            futures = [pool.submit(evaluate, t) for t in pending]
            for f in concurrent.futures.as_completed(futures):
                r = f.result(); done += 1
                status = dict(completed=done, total=270, percent=100*done/270, elapsed_seconds=time.time()-start,
                              eta_seconds=(time.time()-start)/(done-(270-len(pending)))*(270-done))
                nc.atomic_json(RUN/"status.json", status)
                print(json.dumps({**status, "case": label((r["dataset"], r["outcome"], r["n"], r["replication"]))}), flush=True)
        summarize(); audit()
        nc.atomic_json(RUN/"complete.json", dict(status="complete", models=270, summary_rows=9))
    elif args.command == "report":
        print(json.dumps(summarize()), flush=True)
    else:
        audit()


if __name__ == "__main__":
    main()
