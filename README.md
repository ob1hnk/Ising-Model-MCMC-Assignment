# 2D Ising Model — Metropolis Monte Carlo Simulation

열및통계물리학 II 기말 과제. Schroeder, *An Introduction to Thermal Physics* 의
**Problem 8.27**(평균 에너지)과 **Problem 8.28**(총 자화)을 2D Ising 모델 Metropolis
알고리즘으로 시뮬레이션한다. 과제 전체에 대한 정식 보고서는 [보고서.pdf](보고서.pdf)에 있으며,
이 문서는 그 내용을 코드 저장소 관점에서 요약한 것이다.

## 1. 문제 설명

L×L 격자 위에 놓인 dipole(스핀) 각각이 +1 또는 -1 값을 가지며, 주기적 경계조건(periodic
boundary condition) 하에서 가장 가까운 4개의 이웃과만 강자성 상호작용
(E = -J Σ sᵢsⱼ, J = 1)을 한다. Metropolis 알고리즘으로 온도 T에서의 열평형 분포를
샘플링한다.

**Problem 8.27 — Average Energy**
교재 Fig. 8.8 pseudocode의 `initialize`에 초기 에너지 계산을 추가하고, dipole이 flip할
때마다 에너지 변화량을 반영하도록 수정한다. 평균 에너지는 flip이 실제로 일어난
iteration뿐 아니라 거절된 iteration까지 전부 포함해서 계산해야 한다. L = 20, 40, 80
격자에 대해 T = 4.0 → 1.0 (0.2 간격), dipole당 최소 1000 iteration씩 시뮬레이션하여
⟨E⟩ vs T 그래프를 그린다.

**Problem 8.28 — Total Magnetization**
매 iteration마다 총 자화 M = Σsᵢ를 계산하고, 가능한 M 값들의 등장 빈도를 histogram으로
기록한다. L = 20 격자에 대해 동일한 온도 스윕을 수행하고, 최빈(most probable) M 값을
온도의 함수로 그린다.

## 2. 코드 구조

```
common.py                      # 두 문제가 공유하는 IsingLattice 클래스 + Metropolis 루틴
problem1_average_energy.py     # Problem 8.27 — 평균 에너지 vs T
problem2_magnetization.py      # Problem 8.28 — 자화 histogram, 최빈 M vs T
results/                       # 시뮬레이션 결과 csv·그래프 (스크립트가 자동 생성)
보고서.pdf                      # 정식 보고서 (AI 사용 정책 포함)
```

`common.py`는 교재 Fig. 8.8의 pseudocode 구조를 그대로 따른다.

| 교재 pseudocode | 대응 코드 |
|---|---|
| 전역 변수 `size`, `T`, `s(i,j)` | `IsingLattice`의 속성 `size`, `s` |
| `subroutine initialize` | `IsingLattice.initialize()` |
| `subroutine deltaU(i,j,Ediff)` | `IsingLattice.delta_u(i, j)` |
| `flip` | `IsingLattice.flip(i, j, e_diff)` |
| 메인 for 루프 1회 | `metropolis_step(lattice, T)` |

`IsingLattice`는 매번 전체 격자를 다시 훑지 않고 에너지(`E`)와 자화(`M`)를 flip이 일어날
때마다 O(1)로 갱신한다. `initialize()`에서 단 한 번만 O(N) 비용으로 전체 에너지를 계산하고
(`_compute_total_energy`), 그 이후로는 `delta_u`로 계산한 변화량만 누적하는 식이다. 두
problem 스크립트는 같은 `IsingLattice` 객체를 온도가 바뀔 때마다 재사용해서, 이전 온도에서
수렴한 상태를 다음(더 낮은) 온도의 초기 상태로 그대로 이어받는다 — 매번 무작위로
초기화하는 것보다 열평형 도달 시간을 줄일 수 있다.

### 실행 방법

```bash
pip install numpy matplotlib
python problem1_average_energy.py
python problem2_magnetization.py
```

각 스크립트는 `results/`에 csv와 png를 저장한다.

## 3. 결과

### Problem 1 — 평균 에너지

![Average energy vs T](results/problem1_energy_vs_T.png)

L = 20, 40, 80 세 격자 모두 고온(T = 4.0)에서 스핀당 평균 에너지 ⟨E⟩/N ≈ -0.55에서
출발해, 온도가 낮아질수록 단조 감소하여 저온(T = 1.0)에서는 완전히 정렬된 상태의 최소
에너지인 -2에 가까운 값에 도달한다. 세 곡선이 거의 겹치는 것은 ⟨E⟩/N이 시스템 크기에
무관한 intensive quantity이기 때문이다. 곡선의 기울기는 T ≈ 2.2~2.4 부근에서 가장
급격한데, 이는 2D Ising 모델의 이론적 임계온도 T_c ≈ 2.269 J/k와 잘 맞아떨어지며, 이
부근에서 비열이 최대가 되는 상전이가 일어나고 있음을 보여준다.

### Problem 2 — 총 자화

![Most probable M vs T](results/problem2_L20_most_probable_M_vs_T.png)

![Magnetization histograms at T=4.0, 2.2, 1.0](results/problem2_L20_histograms.png)

![Magnetization distribution ensemble across all temperatures](results/problem2_L20_histograms_ensemble.png)

고온(T = 4.0)에서는 histogram이 M = 0 근처를 중심으로 넓고 대칭적인 단일 peak 형태를
보인다. 임계온도 근처(T ≈ 2.2)에서는 분포가 한쪽으로 치우치며 최빈 M 값이 run마다
부호를 바꾸는 큰 요동을 보이고, 저온(T ≤ 2.0)에서는 분포가 ±N 근처의 매우 좁은 한 점으로
수렴한다(이 시뮬레이션에서는 +N 쪽으로 수렴). 세 번째 그래프는 전체 16개 온도의 분포를
하나의 좌표축 위에 색으로 겹쳐 그린 것으로, 상자성 → 강자성 전이가 연속적으로 일어나는
과정을 한눈에 보여준다 (이 그래프는 과제가 요구하는 histogram을 보충하는 추가 자료다).

## 4. 결론 및 해석

- **평균 에너지(Problem 1)**: flip이 거절된 iteration도 시스템이 그 configuration에
  머무는 시간을 반영하므로 평균에서 빠뜨리면 안 된다. 시간 평균이 ensemble 평균과
  같아지려면 거절된 iteration까지 전부 포함해야 한다. 이렇게 계산한 ⟨E⟩/N은 크기에
  무관하게 격자 크기와 상관없이 같은 곡선을 그리며, 곡선의 변곡점이 이론적 임계온도와
  일치한다.
- **자화(Problem 2)**: 고온에서는 thermal fluctuation이 상호작용 에너지보다 우세해서
  각 dipole이 독립적으로 행동하고, 중심극한정리에 따라 M = 0 중심의 넓은 분포(상자성)가
  된다. 저온에서는 강자성 상호작용이 우세해져 이웃 스핀들이 같은 방향으로 정렬되고, M은
  ±N 근처로 수렴한다(강자성). 임계온도 부근에서 histogram이 넓어지고 비대칭해지며 최빈
  M이 크게 요동하는 것은, 계가 아직 정렬 방향을 결정하지 못한 채 두 방향이 경쟁하는
  critical fluctuation의 신호다. 온도가 낮아짐에 따라 계는 spontaneous symmetry
  breaking을 통해 무질서한 상자성 상태에서 정렬된 강자성 상태로 상전이를 일으킨다.

AI 도구 사용 내역(프롬프트, 직접 작성한 부분과 AI에 위임한 부분의 구분 등)은
[보고서.pdf](보고서.pdf)의 4장에 정리되어 있다.
