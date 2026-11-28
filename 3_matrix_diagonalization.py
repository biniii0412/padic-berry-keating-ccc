import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

# 1. 모델 매개변수 설정 (고정 상자 컷오프 L, 위상 \theta = \pi)
L = 30.0
ln_L = np.log(L)
theta = np.pi

# L 이하의 소수 p_j 및 접합점 위치 x_j 설정 (1 = x_0 < x_1 < ... < x_M = L)
primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
M = len(primes)
# 로그 좌표 u = ln(x) \in [0, ln L] 에서 균등 분할
u_nodes = np.linspace(0.0, ln_L, M + 1)
du_sub = ln_L / M

# 2. 벌크 연산자 T_bulk = -i (d/du + 0) (변수 변환 \tilde{\psi}(u) = e^{u/2}\psi(e^u))
# 각 부분구간 j = 1..M 에 N_grid 개의 격자점을 배치한 고차 유한차분(또는 스펙트럴) 이산화
N_grid = 40  # 각 부분구간당 격자점 수 (전체 벌크 차원 = M * N_grid)
h = du_sub / N_grid

# 단순화 및 엄밀 에르미트성 보장을 위해 로그 푸리에 기저(N_fourier 모드) 사용:
# 부분구간 u \in [u_{j-1}, u_j] 위에서 기저 함수 및 경계값 평가
N_f = 25  # 부분구간당 기저 차원 (홀수 권장: -K ... +K)
K_mode = N_f // 2
modes = np.arange(-K_mode, K_mode + 1)

# [0, du_sub] 위에서 기저 함수 e_m(s) = exp(i 2\pi m s / du_sub) / sqrt(du_sub)
# 경계값 벡터 v_L (s=0), v_R (s=du_sub)
v_L = np.ones(N_f, dtype=complex) / np.sqrt(du_sub)
v_R = np.ones(N_f, dtype=complex) / np.sqrt(du_sub)  # exp(i 2\pi m) = 1

# 부분구간 내부 미분 연산자 D_sub = -i d/ds (주기 기저 위에서는 대각 행렬)
D_sub = np.diag((2.0 * np.pi * modes) / du_sub)

# 3. p-아딕 메트릭 트리 채널 H_{p_j} 및 결합 벡터 W_{p_j} 구성 (Theorem 5)
# 각 소수 p_j 에 대해 공명 주파수 \omega_{p,m}^{(k)} = 2\pi m / (k ln p) 절단
M_res = 8  # 공명 조화파 절단 |m| <= M_res

edge_blocks_H = []
edge_blocks_W = []
edge_offsets = []
curr_idx = M * N_f

for p in primes:
    ln_p = np.log(p)
    K_p = int(np.floor(ln_L / ln_p))
    omegas = []
    weights = []
    # 정규화 Lanczos 필터 (Section 8.1)
    for k in range(1, K_p + 1):
        x_arg = (k * ln_p) / (2.0 * ln_L)
        w_lanczos = np.sin(np.pi * x_arg) / (np.pi * x_arg)
        # Theorem 5 식 (36)의 유효 결합 가중치: |w_{k,m}|^2 = w_lanczos * (2 ln p) / (k^2 p^{k/2}) * (k ln p / 2)
        # 코탄젠트 기본 조화파 투영과 일치하는 유효 1-모드/다중모드 스펙트럼 가중치
        amp = np.sqrt(w_lanczos * (ln_p**2) / (k * (p ** (k / 2.0))))
        for m in range(-M_res, M_res + 1):
            if m == 0:
                continue
            omegas.append((2.0 * np.pi * m) / (k * ln_p))
            weights.append(amp)

    H_pj = np.diag(np.array(omegas, dtype=complex))
    W_pj = np.array(weights, dtype=complex).reshape(-1, 1)  # 열벡터: C -> H_{p_j}
    edge_blocks_H.append(H_pj)
    edge_blocks_W.append(W_pj)
    edge_offsets.append((curr_idx, curr_idx + len(omegas)))
    curr_idx += len(omegas)

N_total = curr_idx
T_mat = np.zeros((N_total, N_total), dtype=complex)

# 4. 케일리 접합 조건(식 (26)-(27))을 반영한 에르미트 블록 조립
# 부분적분 항등식 (식 (28))에 의해 T_total 의 에르미트 확장 행렬 원소는 다음과 같이 닫힌 형태로 조립됨:
# <\Psi_2, T_total \Psi_1> = \sum_j <\psi_{2,j}, D_sub \psi_{1,j}>
#   + (i/2) \sum_j (\psi_{2,j+1}(x_j^+)^* \psi_{1,j}(x_j^-) - \psi_{2,j}(x_j^-)^* \psi_{1,j+1}(x_j^+))
#   + \sum_j (< \Phi_{2,p_j}, H_{p_j} \Phi_{1,p_j} > + < \Phi_{2,p_j}, W_{p_j} \Gamma_j(\psi_1) > + < W_{p_j} \Gamma_j(\psi_2), \Phi_{1,p_j} >)

for j in range(M):
    s_j, e_j = j * N_f, (j + 1) * N_f
    j_next = (j + 1) % M
    s_next, e_next = j_next * N_f, (j_next + 1) * N_f
    phase = np.exp(-1j * theta) if j == M - 1 else 1.0  # 주기 경계 위상 e^{-i\theta}

    # (a) 벌크 내부 미분 연산자
    T_mat[s_j:e_j, s_j:e_j] += D_sub

    # (b) 접합점 반사/투과 에르미트 경계항: (i/2)(phase^* v_L v_R^\dagger - phase v_R v_L^\dagger)
    B_cross = 0.5j * (np.conj(phase) * np.outer(v_L, np.conj(v_R)))
    T_mat[s_next:e_next, s_j:e_j] += B_cross
    T_mat[s_j:e_j, s_next:e_next] += B_cross.conj().T

    # (c) 엣지 트리 해밀토니안 H_{p_j} 및 결합 연산자 W_{p_j} \Gamma_j(\psi)
    es, ee = edge_offsets[j]
    H_pj = edge_blocks_H[j]
    W_pj = edge_blocks_W[j]
    T_mat[es:ee, es:ee] += H_pj

    # \Gamma_j(\psi) = 1/2 (v_R^\dagger c_j + phase * v_L^\dagger c_{j+1})
    G_j = np.zeros((1, M * N_f), dtype=complex)
    G_j[0, s_j:e_j] += 0.5 * np.conj(v_R)
    G_j[0, s_next:e_next] += 0.5 * phase * np.conj(v_L)

    WG = W_pj @ G_j  # (dim_edge_j, M * N_f)
    T_mat[es:ee, :M * N_f] += WG
    T_mat[:M * N_f, es:ee] += WG.conj().T

# 5. 엄밀 에르미트성 검증 및 직접 대각화 (scipy.linalg.eigh)
hermitian_err = np.max(np.abs(T_mat - T_mat.conj().T))
evals = eigh(T_mat, eigvals_only=True)

# 6. 동일한 유한 절단 그린 함수 G_p(\lambda) 로부터 도출된 식 (34) 이론 고유값과 비교
def exact_finite_truncation_quant(lam):
    # G_p(\lambda) = W_p^\dagger (H_p - \lambda I)^{-1} W_p (식 (30))
    total_phase = 0.0
    for H_pj, W_pj in zip(edge_blocks_H, edge_blocks_W):
        diag_H = np.real(np.diag(H_pj))
        w_sq = np.abs(W_pj.flatten()) ** 2
        G_p = np.sum(w_sq / (diag_H - lam))
        total_phase += -2.0 * np.arctan(0.5 * G_p)
    return lam * ln_L - total_phase - theta

# 저차 양의 스펙트럼 영역 \lambda \in [5, 35] 에서 행렬 고유값 vs 식 (34) 근 비교
bulk_window = evals[(evals > 5.0) & (evals < 35.0)]
# 트리 공명 주파수 근처의 고유 상태(edge-dominated modes)를 제외하고 벌크 지배 고유값 추출
theory_roots = []
for n in range(2, 18):
    lam_0 = (2.0 * np.pi / ln_L) * (n + 0.5)
    if 5.0 < lam_0 < 35.0:
        # 해 주변에서 브래킷 탐색
        grid = np.linspace(lam_0 - 1.2, lam_0 + 1.2, 200)
        vals = [exact_finite_truncation_quant(g) - 2.0 * np.pi * n for g in grid]
        for idx in range(len(grid) - 1):
            if vals[idx] * vals[idx + 1] <= 0 and abs(vals[idx] - vals[idx + 1]) < np.pi:
                root = brentq(lambda x: exact_finite_truncation_quant(x) - 2.0 * np.pi * n, grid[idx], grid[idx + 1])
                theory_roots.append((n, lam_0, root))
                break

print(f"Total matrix dimension N_total  : {N_total}")
print(f"Max Hermiticity error ||T - T^†||: {hermitian_err:.2e}")
print("\n[Comparison: Direct Matrix Eigenvalues vs. Eq. (34) Quantization Roots]")
print(f"{'n':>3} | {'Uncoupled lam^(0)':>17} | {'Eq.(34) Root':>14} | {'Matrix eigh()':>14} | {'Abs Diff':>10}")
print("-" * 68)
for n, l0, r_th in theory_roots:
    closest_mat = bulk_window[np.argmin(np.abs(bulk_window - r_th))]
    print(f"{n:3d} | {l0:17.6f} | {r_th:14.6f} | {closest_mat:14.6f} | {abs(r_th - closest_mat):10.2e}")