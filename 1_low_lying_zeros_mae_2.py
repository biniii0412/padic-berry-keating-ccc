import numpy as np
from scipy.optimize import brentq
import mpmath as mp

# 1. 처음 20개의 실제 비자명 리만 영점 허수부
mp.mp.dps = 25
true_zeros = np.array([float(mp.im(mp.zetazero(n))) for n in range(1, 21)])

# 2. 매끄러운 바일 배경 방정식
def smooth_weyl_eq(lam, n):
    return (lam / (2.0 * np.pi)) * np.log(lam / (2.0 * np.pi * np.e)) + 7.0 / 8.0 - (n - 0.5)

weyl_zeros = np.array([brentq(smooth_weyl_eq, 10.0, 100.0, args=(n,)) for n in range(1, 21)])
mae_weyl = np.mean(np.abs(weyl_zeros - true_zeros))

# 3. p^k <= 50 인 소수 거듭제곱 쌍 생성
MAX_P = 50
primes_50 = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
pp_50 = [(p, k) for p in primes_50 for k in range(1, 7) if p**k <= MAX_P]

def delta_prime(lam, filter_type="lanczos_norm"):
    total = 0.0
    for p, k in pp_50:
        term = (np.log(p) / (k * (p ** (k / 2.0)))) * np.sin(k * lam * np.log(p))
        x = (k * np.log(p)) / (2.0 * np.log(MAX_P))
        if filter_type == "lanczos_norm":
            w = np.sin(np.pi * x) / (np.pi * x)
        else:
            w = np.sin(x) / x
        total += w * term
    return 2.0 * total

def full_quant_eq(lam, n, filter_type):
    return smooth_weyl_eq(lam, n) - (1.0 / (2.0 * np.pi)) * delta_prime(lam, filter_type)

tree_zeros_norm = np.array([
    brentq(full_quant_eq, weyl_zeros[n - 1] - 3.0, weyl_zeros[n - 1] + 3.0, args=(n, "lanczos_norm"))
    for n in range(1, 21)
])
mae_norm = np.mean(np.abs(tree_zeros_norm - true_zeros))
reduction = (mae_weyl - mae_norm) / mae_weyl * 100.0

print(f"Smooth Weyl MAE (n=1..20)     : {mae_weyl:.4f}")
print(f"p-Adic Tree (Lanczos sinc_pi) : {mae_norm:.4f}")
print(f"Error Reduction               : {reduction:.1f}%")