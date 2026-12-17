"""Score unchanged Housing DDPMs on the new development-excluded references."""
from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import torch

RUN=Path(__file__).with_name('conditional_structure_revision')/'run_v1'
SIM=Path(__file__).resolve().parent.parent


def compute():
    executable=Path('C:/Users/Mapache/.conda/envs/downstream-sims/python.exe')
    subprocess.run([str(executable),'-u','-m','Simulations.current_results.conditional_structure_reporting_loss'],check=True,cwd=SIM.parent)


def main():
    from Simulations.real_data.ddpm_memorization import epsilon_losses
    target=RUN/'ddpm_reporting_mse';target.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    for n in [500,2000,8000]:
        for r in range(30):
            path=target/f'n{n}_r{r}.json'
            if path.exists():continue
            d=np.load(RUN/f'data/final_g0_n{n}_r{r}.npz');held=np.concatenate((d['test'],d['other']))
            source=SIM/f'real_data/results/within_sample_ddpm_models/n{n}_rep{r}.pt'
            generator=torch.load(source,map_location='cuda',weights_only=False)['generator']
            random_seed=int(np.random.SeedSequence([2026112250,n,r]).generate_state(1)[0]%(2**31-1))
            loss=epsilon_losses(generator.model,held,generator.location,generator.scale,generator.alpha_bars,draws=4,seed=random_seed)
            np.savez_compressed(path.with_suffix('.npz'),per_record=loss.mean((0,1)),per_timestep=loss.mean((0,2)))
            import hashlib
            value=dict(n=n,replication=r,test_mse=float(loss.astype(float).mean()),seed=random_seed,draws=4,timesteps=200,records=len(held),
                source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),backend='cuda',torch=torch.__version__)
            temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)
            print(json.dumps(value),flush=True)


if __name__=='__main__':main()
