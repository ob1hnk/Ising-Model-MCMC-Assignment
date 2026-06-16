# -*- coding: utf-8 -*-
"""
====================================================================
[문제 1] Average Energy — 교과서 Prob. 8.27 기반
====================================================================
요구사항 정리

  1. 교과서 그림 8.8의 pseudocode program을 수정하여, iteration이 끝난 후
     시스템의 평균 에너지를 계산한다.
  2. 이를 위해 initialize subroutine에 격자의 "초기 에너지"를 계산하는 코드를
     추가한다.            -> common.py 의 IsingLattice.initialize()
  3. dipole이 flip할 때마다 "변화한 에너지 값"을 계산해서 반영해야 한다.
                          -> common.py 의 delta_u(), flip()
  4. 평균 에너지를 계산할 때는 flip이 "실제로 일어난" iteration뿐 아니라,
     flip이 거절되어 상태가 변화하지 않은 iteration까지 *모두* 포함해서
     평균을 내야 한다.
  5. 학번 끝자리 3, 4, 5, 6 그룹 -> 격자 크기 L = 20, 40, 80
     (총 dipole 수 N = L^2 = 400, 1600, 6400) 에 대해 각각 시뮬레이션한다.
  6. 온도 T를 4에서 1까지 0.2 간격으로 줄여가며 실행한다.
  7. 각 온도에서 dipole 1개당 "최소 1000번"의 iteration을 수행한다
     (= 총 1000 * N 번 이상).
  8. (힌트) 매 온도마다 무작위로 새로 초기화하는 대신, 이전 온도에서 만들어진
     "최종 상태"를 다음 온도의 "초기 상태"로 재사용하면 시간을 절약할 수 있다.
  9. 평균 에너지 값을 온도 T의 함수로 그래프로 그린다.
 10. [물리적 의미 분석 1] 평균 에너지를 계산할 때 flip이 거절된 iteration도
     모두 포함해야 하는 물리적 이유를, 통계역학적 ensemble과 Metropolis
     algorithm의 원리를 바탕으로 본인의 언어로 3~5줄로 서술한다.
====================================================================
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 화면 없는 환경에서도 그래프 파일을 저장할 수 있도록 설정
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "AppleGothic"  # 그래프의 한글(축 제목 등)이 깨지지 않도록 설정
plt.rcParams["axes.unicode_minus"] = False   # 한글 폰트 사용 시 마이너스(-) 기호 깨짐 방지

from common import IsingLattice, metropolis_step, temperature_list

# --------------------------------------------------------------
# 시뮬레이션 설정값
# --------------------------------------------------------------
LATTICE_SIZES = [20, 40, 80]    # 학번 끝자리 3,4,5,6 그룹에 할당된 격자 크기
ITERATIONS_PER_SPIN = 1000      # [요구사항 7] dipole 1개당 최소 1000회
SEED = 2026                     # 재현 가능하도록 난수 시드를 고정

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def run_one_lattice(size: int, temperatures: list[float]) -> list[tuple[float, float]]:
    """
    하나의 격자 크기(size)에 대해, temperatures에 있는 온도들을 순서대로(높은
    온도 -> 낮은 온도) 훑으면서 각 온도에서의 평균 에너지를 구한다.

    [요구사항 8 반영] lattice 객체를 for문 바깥에서 딱 한 번만 만들고, 온도가
    바뀔 때마다 다시 만들지 않는다. 그래서 한 온도에서 시뮬레이션이 끝난
    "마지막 상태"가 자동으로 다음(더 낮은) 온도의 "시작 상태"가 된다.
    """
    lattice = IsingLattice(size, seed=SEED)  # 생성과 동시에 initialize() 수행 (요구사항 2)
    results = []

    for T in temperatures:
        n_iterations = ITERATIONS_PER_SPIN * lattice.N  # 총 iteration 수 = 1000 * N

        energy_sum = 0.0
        for _ in range(n_iterations):
            metropolis_step(lattice, T)
            # [요구사항 4] flip 성공/거절 여부와 관계없이, "매 iteration"마다
            # 현재 에너지(lattice.E)를 그대로 누적한다.
            energy_sum += lattice.E

        average_energy_per_spin = energy_sum / n_iterations / lattice.N
        results.append((T, average_energy_per_spin))
        print(f"  L={size:>3d}, T={T:4.1f}  ->  <E>/N = {average_energy_per_spin:8.4f}")

    return results


def main():
    temperatures = temperature_list(t_high=4.0, t_low=1.0, step=0.2)  # [요구사항 6]

    plt.figure(figsize=(7, 5))
    for size in LATTICE_SIZES:
        print(f"--- L = {size} (N = {size * size}) 시뮬레이션 시작 ---")
        results = run_one_lattice(size, temperatures)

        # 결과를 csv로 저장 (보고서에 표/그래프로 활용)
        csv_path = RESULTS_DIR / f"problem1_L{size}.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["T", "average_energy_per_spin"])
            writer.writerows(results)
        print(f"  -> {csv_path} 저장 완료")

        Ts = [row[0] for row in results]
        Es = [row[1] for row in results]
        plt.plot(Ts, Es, marker="o", label=f"L={size} (N={size * size})")

    # [요구사항 9] 평균 에너지를 온도 T의 함수로 그래프로 그린다.
    plt.xlabel("온도 T (단위: J/k)")
    plt.ylabel("스핀당 평균 에너지  <E> / N")
    plt.title("2D Ising 모델: 온도에 따른 평균 에너지 (Problem 1)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fig_path = RESULTS_DIR / "problem1_energy_vs_T.png"
    plt.savefig(fig_path, dpi=150)
    print("그래프 저장:", fig_path)


if __name__ == "__main__":
    main()
