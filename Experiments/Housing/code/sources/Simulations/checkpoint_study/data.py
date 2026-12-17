from pathlib import Path
import json
import joblib
import numpy as np
import torch
from Simulations.nhanes_design.context import RUN as NHANES,seed,training,development,values,load_data,population_draw
from Simulations.real_data.data import RESULTS_DIRECTORY as HOUSING,load_california_housing_split,draw_training_sample
from Simulations.real_data import within_sample_kernel as k

RUN=Path(__file__).parent/'run_v1'
CHECKPOINTS=[0,20000,80000]


def contexts():
    return [dict(dataset=d,experiment=e,outcome=o) for d in ['housing','nhanes']
            for e in ['observed','semisynthetic'] for o in ([0] if d=='housing' else [0,1])]


def cases():return [dict(**c,replication=r) for c in contexts() for r in range(10)]


def key(c):return f"{c['dataset']}_{c['experiment']}_o{c['outcome']}_r{c['replication']}"


def context_key(c):return f"{c['dataset']}_{c['experiment']}_o{c['outcome']}"


def selection_key(c):return key(c) if c['dataset']=='housing' and c['experiment']=='observed' else context_key(c)


def source_path(c):
    if c['dataset']=='nhanes':return NHANES/'cases'/f"{c['experiment']}_{c['outcome']}_n8000_r{c['replication']}"/'joint.joblib'
    return HOUSING/('within_sample_ddpm_models' if c['experiment']=='observed' else 'semisynthetic_ddpm_full/models')/f"n8000_rep{c['replication']}.pt"


def population_housing(count,draw_seed):
    pop=torch.load(HOUSING/'semisynthetic_housing_pilot/population.pt',weights_only=False,map_location='cpu')
    return pop.generate(count,draw_seed).matrix_xy_z()


def train(c):
    if c['dataset']=='nhanes':return training(c['experiment'],c['outcome'],8000,c['replication'])
    if c['experiment']=='semisynthetic':
        context=torch.load(HOUSING/'semisynthetic_ddpm_full/contexts'/f"n8000_rep{c['replication']}.pt",weights_only=False,map_location='cpu')
        return context.real.matrix_xy_z()
    split=load_california_housing_split(save_artifacts=False)
    return draw_training_sample(split.full,8000,np.random.default_rng(k._seed(k.BASE_SEED,8000,c['replication'],1))).matrix_xy_z()


def housing_partition(c):
    split=load_california_housing_split(save_artifacts=False)
    sample=draw_training_sample(split.full,8000,np.random.default_rng(k._seed(k.BASE_SEED,8000,c['replication'],1)))
    remaining=np.setdiff1d(np.arange(len(split.full.x)),sample.row_indices)
    order=np.random.default_rng(seed(1200,c['replication'])).permutation(remaining)
    reserve,test=order[:4000],order[4000:]
    assert not set(reserve)&set(sample.row_indices) and not set(test)&set(sample.row_indices) and not set(reserve)&set(test)
    return split.full.matrix_xy_z(),reserve,test,sample.row_indices


def dev(c,split_seed):
    if c['dataset']=='nhanes':return development(c['experiment'],c['outcome'],split_seed)
    if c['experiment']=='semisynthetic':
        matrix=population_housing(4000,seed(1201,split_seed))
    else:
        full,reserve,_,_=housing_partition(c)
        order=np.random.default_rng(seed(1202,split_seed)).permutation(reserve)
        matrix=full[order]
    return matrix[:3000],matrix[3000:]


def test(c):
    if c['dataset']=='nhanes':
        if c['experiment']=='observed':
            d=load_data();return values(d,d['holdout'],c['outcome'])
        return population_draw(8000,seed(1203,c['replication']),c['outcome'])
    if c['experiment']=='semisynthetic':return population_housing(8000,seed(1204,c['replication']))
    full,_,indices,_=housing_partition(c);return full[indices]


def plain_configs(c):
    if c['dataset']=='nhanes':
        p=NHANES.parent/'run_nn_v1/selections_frozen.json'
        return json.loads(p.read_text())['contexts'][f"{c['experiment']}_{c['outcome']}"]['selected']
    p=HOUSING/'nn_remedy_v1/selections_frozen.json'
    return json.loads(p.read_text())['contexts'][c['experiment']]['selected']


def ordinary_configs(c):
    if c['dataset']=='nhanes':return json.loads((NHANES/'selection'/f"{c['experiment']}_{c['outcome']}.json").read_text())['means']
    from Simulations.real_data.nuisance import PRIMARY_NUISANCE_SETTINGS as s
    cfg=dict(learning_rate=s.hgb_learning_rate,max_iter=s.hgb_max_iter,max_leaf_nodes=s.hgb_max_leaf_nodes,
             min_samples_leaf=s.hgb_min_samples_leaf,l2_regularization=s.hgb_l2_regularization)
    return [cfg,cfg]
