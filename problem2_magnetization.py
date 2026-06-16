# -*- coding: utf-8 -*-
"""
====================================================================
[문제 2] Total Magnetization — 교과서 Prob. 8.28 기반
====================================================================
요구사항 정리

  1. 교과서 그림 8.8의 pseudocode program을 수정하여, "각 iteration 단계마다"
     total magnetization (모든 s 값의 합, M = sum(s_i))을 계산한다.
                          -> common.py 의 IsingLattice.flip()에서 M을 O(1)로
                             갱신해 두고, 이 파일에서 매 iteration마다 읽는다.
  2. 가능한 total magnetization 값들이 얼마나 자주 나오는지를 histogram으로
     그린다.
  3. 본인에게 할당된 "가장 작은" 격자 크기에 대하여(이번 그룹에서는 L = 20),
     온도 T를 4에서 1까지 0.2 간격으로 줄여가며 시뮬레이션을 실행한다.
  4. 가장 발생할 확률이 높은(최빈, most probable) magnetization 값을 온도 T의
     함수로 그래프로 그린다.
  5. [물리적 의미 분석 2] 고온과 저온에서 magnetization histogram의 모양
     (peak의 위치와 분포)이 어떻게 달라지는지, 고온에서의 thermal fluctuation과
     저온에서 dipole 사이의 interaction energy 우위를 비교하여, 이 시스템에서
     강자성 phase transition이 어떻게 일어나는지 물리적으로 설명한다.
====================================================================
"""

import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
plt.rcParams["font.family"] = "AppleGothic"  # 그래프의 한글(축 제목 등)이 깨지지 않도록 설정
plt.rcParams["axes.unicode_minus"] = False   # 한글 폰트 사용 시 마이너스(-) 기호 깨짐 방지

from common import IsingLattice, metropolis_step, temperature_list

# --------------------------------------------------------------
# 시뮬레이션 설정값
# --------------------------------------------------------------
L = 20                       # [요구사항 3] 할당된 그룹(3,4,5,6)의 가장 작은 격자
ITERATIONS_PER_SPIN = 1000   # 문제 1과 동일하게 dipole 1개당 최소 1000회
SEED = 2026
# histogram을 직접 보여줄 대표 온도 3개: 고온 / 임계온도(T_c≈2.269) 근처 / 저온
REPRESENTATIVE_TEMPERATURES = [4.0, 2.2, 1.0]

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def run_temperature_sweep(size: int, temperatures: list[float]):
    """
    하나의 격자(size)에 대해 온도를 높은 곳에서 낮은 곳으로 훑으면서, 각
    온도에서 "매 iteration마다의 total magnetization 값"을 모두 기록한다.

    문제 1의 run_one_lattice()와 거의 같은 구조이지만(같은 lattice 객체를
    재사용해 cooling 하는 부분도 동일), 평균 에너지 대신 magnetization
    histogram(딕셔너리 {M값: 등장 횟수})을 모아 두는 점이 다르다.
    """
    lattice = IsingLattice(size, seed=SEED)
    sweep_results = []

    for T in temperatures:
        n_iterations = ITERATIONS_PER_SPIN * lattice.N
        histogram: dict[int, int] = {}

        for _ in range(n_iterations):
            metropolis_step(lattice, T)
            # [요구사항 1] flip 성공/거절과 관계없이 "매 iteration"마다
            # 현재 총 magnetization(lattice.M)을 집계한다.
            histogram[lattice.M] = histogram.get(lattice.M, 0) + 1

        most_probable_M = max(histogram, key=histogram.get)  # 등장 횟수가 가장 많은 M
        sweep_results.append({"T": T, "histogram": histogram, "most_probable_M": most_probable_M})
        print(f"  L={size}, T={T:4.1f}  ->  최빈 M = {most_probable_M:5d}  (M/N = {most_probable_M / lattice.N:+.3f})")

    return sweep_results


def main():
    temperatures = temperature_list(t_high=4.0, t_low=1.0, step=0.2)
    print(f"--- L = {L} (N = {L * L}) 시뮬레이션 시작 ---")
    sweep_results = run_temperature_sweep(L, temperatures)
    N = L * L

    # ---------------------------------------------------------
    # [요구사항 4] 최빈 magnetization 값 vs 온도 T 그래프
    # ---------------------------------------------------------
    csv_path = RESULTS_DIR / f"problem2_L{L}_most_probable_M.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["T", "most_probable_M", "most_probable_M_per_spin"])
        for r in sweep_results:
            writer.writerow([r["T"], r["most_probable_M"], r["most_probable_M"] / N])
    print("csv 저장:", csv_path)

    Ts = [r["T"] for r in sweep_results]
    m_per_spin = [r["most_probable_M"] / N for r in sweep_results]
    plt.figure(figsize=(7, 5))
    plt.plot(Ts, m_per_spin, marker="o")
    plt.xlabel("온도 T (단위: J/k)")
    plt.ylabel("최빈 magnetization (스핀당), M*/N")
    plt.title(f"2D Ising 모델 (L={L}): 최빈 magnetization vs 온도")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fig_path = RESULTS_DIR / f"problem2_L{L}_most_probable_M_vs_T.png"
    plt.savefig(fig_path, dpi=150)
    print("그래프 저장:", fig_path)

    # ---------------------------------------------------------
    # [요구사항 2] 대표 온도 몇 개에서 magnetization histogram
    #
    # [개선] 처음 버전은 각 subplot이 "그 온도에서 실제로 등장한 M 값의
    # 범위"에만 맞춰 x축을 자동으로 잡았다. 그러면 분포가 아주 좁은
    # (거의 한 점인) T=1.0과, 넓게 퍼진 T=4.0이 그림 상으로는 "비슷한
    # 너비"처럼 보여서, 실제로 분포가 얼마나 좁아지는지 직관적으로
    # 비교하기 어려웠다. 이를 해결하기 위해 모든 subplot에 M의 전체
    # 가능 범위(-N ~ N, bin 폭 2 — N이 짝수이므로 M은 항상 짝수)를
    # 공통 x축으로 고정해서, 분포의 "진짜 폭"을 그대로 비교할 수 있게
    # 했다.
    # ---------------------------------------------------------
    by_T = {r["T"]: r for r in sweep_results}
    M_grid = np.arange(-N, N + 1, 2)  # 모든 온도에서 공통으로 쓰는 bin (M은 항상 짝수)
    AXIS_MARGIN = 100  # 그래프 가장자리 막대가 잘려 보이지 않도록 양쪽에 여유를 둔다
    xlim = (-N - AXIS_MARGIN, N + AXIS_MARGIN)

    fig, axes = plt.subplots(1, len(REPRESENTATIVE_TEMPERATURES),
                              figsize=(5 * len(REPRESENTATIVE_TEMPERATURES), 4),
                              sharex=True)
    for ax, T_target in zip(axes, REPRESENTATIVE_TEMPERATURES):
        # 0.2 간격 grid 중 가장 가까운 온도를 찾는다 (T_target=2.2는 grid에 정확히 있음)
        T_actual = min(by_T.keys(), key=lambda t: abs(t - T_target))
        histogram = by_T[T_actual]["histogram"]
        total_count = sum(histogram.values())
        probabilities = [histogram.get(m, 0) / total_count for m in M_grid]
        ax.bar(M_grid, probabilities, width=1.8)
        ax.set_title(f"T = {T_actual}")
        ax.set_xlabel("Total magnetization M")
        ax.set_xlim(*xlim)
    axes[0].set_ylabel("P(M)")
    fig.suptitle(f"2D Ising 모델 (L={L}): Magnetization Histogram (공통 x축: M ∈ [-{N}, {N}])")
    fig.tight_layout()
    hist_fig_path = RESULTS_DIR / f"problem2_L{L}_histograms.png"
    fig.savefig(hist_fig_path, dpi=150)
    print("히스토그램 그래프 저장:", hist_fig_path)

    # ---------------------------------------------------------
    # [추가] "ensemble" 비교 그래프
    #
    # 위 3개의 histogram을 따로따로 보는 대신, 시뮬레이션에서 다룬 16개
    # 온도(T=4.0~1.0)의 분포를 모두 같은 좌표축 위에 겹쳐 그렸다. 온도를
    # 색(고온=파란색 -> 저온=빨간색)으로 표현하면, 분포의 중심과 폭이
    # 온도에 따라 어떻게 "연속적으로" 변하는지(상자성 -> 강자성 전이)를
    # 한 장의 그래프에서 바로 확인할 수 있다. (과제가 명시적으로 요구하는
    # histogram은 위 그림으로 이미 충족했고, 이 그림은 그 결과를 더
    # 직관적으로 보여주기 위한 보충 자료이다.)
    # ---------------------------------------------------------
    cmap = plt.cm.coolwarm_r  # 고온 -> 파란색, 저온 -> 빨간색
    norm = Normalize(vmin=min(temperatures), vmax=max(temperatures))

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    for r in sweep_results:
        histogram = r["histogram"]
        total_count = sum(histogram.values())
        probabilities = [histogram.get(m, 0) / total_count for m in M_grid]
        ax2.plot(M_grid, probabilities, color=cmap(norm(r["T"])), alpha=0.85, lw=1.5)
    ax2.set_xlim(*xlim)
    ax2.set_xlabel("Total magnetization M")
    ax2.set_ylabel("P(M)")
    ax2.set_title(f"2D Ising 모델 (L={L}): 온도별 magnetization 분포 비교 (ensemble)")
    mappable = ScalarMappable(cmap=cmap, norm=norm)
    mappable.set_array([])
    fig2.colorbar(mappable, ax=ax2, label="온도 T")
    fig2.tight_layout()
    ensemble_fig_path = RESULTS_DIR / f"problem2_L{L}_histograms_ensemble.png"
    fig2.savefig(ensemble_fig_path, dpi=150)
    print("ensemble 비교 그래프 저장:", ensemble_fig_path)


if __name__ == "__main__":
    main()


