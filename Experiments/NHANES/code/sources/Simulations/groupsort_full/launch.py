import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import Simulations.housing_nn.launch

if __name__ == '__main__':
    from .run import main
    main()
