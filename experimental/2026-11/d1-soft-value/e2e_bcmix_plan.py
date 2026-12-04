"""e2e_bceta_plan.py with B–c reweighted by the mixture family q_1 = (1 - eta) p_0 + eta pi*_0, its (eta, log Z) the
joint maximum-likelihood fit of the etafit run for that (class, N, r, pool); file tags end in _me_old or _me_tb.
Stages, grid, seeds and eval as in e2e_bceta_plan.py.
Usage: python e2e_bcmix_plan.py --root <run root> --run <S1-run root> --prev <e2e root> --stage <stage> --task i
"""
from e2e_bceta_plan import main

if __name__ == '__main__':
    main('mixture')
