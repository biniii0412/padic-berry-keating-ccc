# Conditional Inverse Spectral Theory on Conformal Cyclic Boundaries and a Unitary p-Adic Berry–Keating Model

Python scripts reproducing the numerical results in Section 8 of the paper:
- `1_low_lying_zeros_mae.py`: Reproduces Table 1 (MAE for $n = 1 \dots 20$ Riemann zeros at cutoffs $p^k \le 30$ and $p^k \le 50$).
- `2_gue_level_spacings.py`: Reproduces Section 8.2 GUE Wigner surmise level-spacing statistics ($n = 50 \dots 450$, $\sigma_s \approx 0.415$).
- `3_matrix_diagonalization.py`: Direct Hermitian matrix diagonalization verifying strict self-adjointness ($\|T - T^\dagger\| < 10^{-15}$) and dynamical level shifts.

## Usage

bash pip install -r requirements.txt python 1_low_lying_zeros_mae.py
