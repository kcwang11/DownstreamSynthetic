"""Numerical searches used by the tuning entry point in this folder."""
from itertools import product
import numpy as np
from tuning_support import DATA, DESIGN, RESULTS, ROOT, VERIFY, archived, read, write


def boosting(g, n):
    from sklearn.ensemble import HistGradientBoostingRegressor
    key = f"g{g}_n{n}"
    grid = read(DESIGN / "boosting_grid.json")[key]
    k = 2 if g == 0 else 3
    scores = np.empty((len(grid), 3, k))
    for c, config in enumerate(grid):
        for split in range(3):
            with np.load(DATA / f"dev_{key}_s{split}.npz") as a:
                train, valid = a["train"], a["valid"]
            seed = int(np.random.SeedSequence([2026112247,2026112249,5,g,n,split]).generate_state(1)[0] % (2**31-1))
            for j in range(k):
                model = HistGradientBoostingRegressor(**config, early_stopping=False, random_state=(seed+171+j)%2147483647)
                model.fit(train[:,k:], train[:,j])
                err = (model.predict(valid[:,k:])-valid[:,j])/train[:,:k].std(0)[j]
                scores[c,split,j] = np.mean(err**2)
            if VERIFY:
                ref = archived("conditional_boosting_candidates",f"{key}_s{split}_c{14+c}/complete.json")
                np.testing.assert_allclose(scores[c,split],ref["validation_mse"],rtol=1e-11,atol=1e-12)
    selected = np.argmin(scores.mean(1),axis=0).tolist()
    if VERIFY:
        ref = read(ROOT / "Remedy 1/Logs/conditional" / ("nhanes" if g else "housing") / "selections_frozen.json")
        assert selected == ref["means"]["choices"][key]["boosted"]["candidates"]
    write(RESULTS / "boosting" / (key+".json"),dict(selected=selected,validation_scores=scores.tolist()))
    print(f"{key} boosting candidates {selected}",flush=True)
