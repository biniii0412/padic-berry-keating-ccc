import numpy as np
from scipy.optimize import brentq

# 1. 절단 기준 P_max = 120 이하의 모든 소수 거듭제곱 (p, k) 생성
P_MAX = 120.0

def get_prime_powers(limit):
    limit_int = int(limit)
    is_prime = [True] * (limit_int + 1)
    is_prime[0] = is_prime[1] = False
    for i in range(2, int(limit_int**0.5) + 1):
        if is_prime[i]:
            for j in range(i * i, limit_int + 1, i):
                is_prime[j] = False
    primes = [i for i, flag in enumerate(is_prime) if flag]

    pp_list = []
    for p in primes:
        k = 1
        while p**k <= limit_int:
            pp_list.append((p, k))
            k += 1
    return pp_list

pp_120 = get_prime_powers(P_MAX)
ln_p = np.array([np.log(p) for p, k in pp_120])
k_arr = np.array([k for p, k in pp_120], dtype=float)
p_arr = np.array([p for p, k in pp_120], dtype=float)

# 정규화 Lanczos \sigma-인자: sinc_\pi(x) = sin(\pi x) / (\pi x), x = (k ln p) / (2 ln 120)
x_arg = (k_arr * ln_p) / (2.0 * np.log(P_MAX))
lanczos_weights = np.sin(np.pi * x_arg) / (np.pi * x_arg)
amplitudes = lanczos_weights * (ln_p / (k_arr * (p_arr ** (k_arr / 2.0))))
freqs = k_arr * ln_p

# 2. 비선형 양자화 방정식 (식 (38), 절단 p^k <= 120)
def smooth_weyl(lam, n):
    return (lam / (2.0 * np.pi)) * np.log(lam / (2.0 * np.pi * np.e)) + 7.0 / 8.0 - (n - 0.5)

def quant_eq_120(lam, n):
    delta_prime = 2.0 * np.sum(amplitudes * np.sin(freqs * lam))
    return smooth_weyl(lam, n) - (1.0 / (2.0 * np.pi)) * delta_prime

# 3. n = 50 ... 450 (총 401개 준위) 근찾기
def find_root_safely(func, center, n, step=0.5, max_width=20.0):
    width = step
    while width <= max_width:
        a, b = center - width, center + width
        if func(a, n) * func(b, n) < 0:
            return brentq(func, a, b, args=(n,))
        width += step
    raise ValueError(f"n={n}에서 부호가 바뀌는 구간을 찾지 못했습니다.")

n_levels = np.arange(50, 451)
weyl_120 = np.array([brentq(smooth_weyl, 100.0, 800.0, args=(n,)) for n in n_levels])
eigenvalues = np.array([
    find_root_safely(quant_eq_120, weyl_120[idx], n)
    for idx, n in enumerate(n_levels)
])

# 4. 평균 상태 밀도 \bar{\rho}(\lambda)를 이용한 스펙트럼 펼침(Unfolding)
def rho_bar(lam):
    return (1.0 / (2.0 * np.pi)) * np.log(lam / (2.0 * np.pi))

midpoints = 0.5 * (eigenvalues[:-1] + eigenvalues[1:])
spacings_unperturbed = (weyl_120[1:] - weyl_120[:-1]) * rho_bar(0.5 * (weyl_120[:-1] + weyl_120[1:]))
spacings_coupled = (eigenvalues[1:] - eigenvalues[:-1]) * rho_bar(midpoints)

# 5. 표준편차 \sigma_s 및 점근 GUE 한계 \sigma_GUE 비교
sigma_unperturbed = np.std(spacings_unperturbed, ddof=1)
sigma_coupled = np.std(spacings_coupled, ddof=1)
sigma_gue = np.sqrt((3.0 * np.pi - 8.0) / 8.0)

# 6. GUE Wigner surmise 확률밀도함수 (식 (39))
def p_gue(s):
    return (32.0 / (np.pi**2)) * (s**2) * np.exp(-4.0 * (s**2) / np.pi)

print(f"Total levels (n=50..450)       : {len(eigenvalues)}")
print(f"Spectral range [min, max]      : [{eigenvalues[0]:.1f}, {eigenvalues[-1]:.1f}]")
print(f"Mean unfolded spacing <s>      : {np.mean(spacings_coupled):.4f}")
print(f"Unperturbed dispersion sigma_0 : {sigma_unperturbed:.4f}")
print(f"Coupled p-adic tree sigma_s    : {sigma_coupled:.3f}")
print(f"Asymptotic GUE limit sigma_GUE : {sigma_gue:.3f}")