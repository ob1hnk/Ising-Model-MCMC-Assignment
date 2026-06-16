# -*- coding: utf-8 -*-
"""
====================================================================
공통 모듈 (common.py)
====================================================================
problem1_average_energy.py 와 problem2_magnetization.py 두 파일이 함께
사용하는 공통 코드이다. 교과서 그림 8.8의 pseudocode 구조를 그대로 따른다.

교과서 pseudocode                    이 파일의 대응 코드
--------------------------------    --------------------------------
전역 변수 size, T, s(i,j)       ->   IsingLattice 클래스의 속성(size, s)
subroutine initialize           ->   IsingLattice.initialize()
subroutine deltaU(i,j,Ediff)     ->   IsingLattice.delta_u(i, j)
flip                             ->   IsingLattice.flip(i, j, e_diff)
메인 for 루프 한 번(=1 iteration) ->   metropolis_step(lattice, T)

BASIC 스타일 pseudocode는 size, s(i,j) 같은 변수를 전역(global)으로 쓰지만,
이 과제에서는 L = 20, 40, 80 처럼 여러 격자 크기를 동시에 다뤄야 하므로,
전역 변수 대신 하나의 격자 상태를 통째로 담는 클래스(IsingLattice)로 묶었다.
"""

import numpy as np


class IsingLattice:
    """
    2D Ising 모델의 상태(L×L 격자, 주기적 경계조건)를 담는 클래스.

    속성
    ----
    size : 격자의 한 변의 길이 (교과서의 size 변수, 곧 L)
    N    : 전체 dipole(스핀) 개수, N = size * size
    s    : (size, size) 크기의 numpy 배열. 각 원소는 +1 또는 -1
    E    : 현재 격자 전체의 총 에너지 (매번 다시 계산하지 않고 O(1)로 갱신됨)
    M    : 현재 격자 전체의 총 자화(= 모든 s 값의 합), 마찬가지로 O(1)로 갱신됨
    """

    def __init__(self, size: int, J: float = 1.0, seed: int | None = None):
        self.size = size
        self.N = size * size
        self.J = J  # 상호작용 강도. 이 과제에서는 J=1 (교과서 단위계 epsilon=1과 동일)
        self.rng = np.random.default_rng(seed)
        self.initialize()

    def initialize(self):
        """
        [교과서 subroutine initialize]
        모든 격자점을 +1 또는 -1로 무작위로 채운다 (원본 pseudocode의
        "if rand < .5 then s(i,j)=1 else s(i,j)=-1" 부분).

        ---
        [문제 1 요구사항 반영]
        "initialize subroutine에 격자의 초기 에너지를 계산하는 code를 추가하라"는
        요구사항에 따라, 여기서 초기 총 에너지(E)와 총 자화(M)를 한 번(O(N))
        계산해서 저장해 둔다. 이후에는 deltaU로 계산한 변화량만 더해주는 방식
        (O(1))으로 E, M을 갱신하므로, 전체 시뮬레이션이 초기화 O(N) + iteration마다
        O(1) 만큼만 걸리게 된다.
        """
        size = self.size
        # np.random.choice보다 빠른 Generator.choice 사용. 각 칸이 +1/-1을 50:50으로 가짐
        self.s = self.rng.choice([-1, 1], size=(size, size))
        self.E = self._compute_total_energy()
        self.M = int(np.sum(self.s))

    def _compute_total_energy(self) -> float:
        """
        격자 전체의 에너지를 "처음부터 다시" 계산한다 (O(N) 비용).
        initialize에서 딱 한 번만 호출되고, 시뮬레이션이 도는 동안에는
        절대 다시 호출하지 않는다 (느려지기 때문).

        에너지 공식: E = -J * sum_{이웃한 (x,y) 쌍} s(x,y) * s(이웃)

        각 칸의 "오른쪽 이웃", "아래쪽 이웃"하고만 곱해서 더하면, 모든
        이웃 쌍(bond)을 정확히 한 번씩만 세게 된다. (왼쪽/위쪽 이웃까지
        더하면 같은 bond를 두 번씩 세어 중복되므로 주의)

        np.roll(s, -1, axis=1)은 모든 열을 왼쪽으로 한 칸씩 옮기는 것과
        같아서, 결과적으로 각 칸에 "자신의 오른쪽 이웃" 값을 넣어준다.
        배열의 끝에서는 자동으로 반대편 끝과 이어지므로, 이 자체로
        주기적 경계조건(periodic boundary condition)이 구현된다.
        """
        s = self.s
        right_neighbor = np.roll(s, -1, axis=1)  # 오른쪽 이웃 (열 방향으로 -1 shift)
        down_neighbor = np.roll(s, -1, axis=0)   # 아래쪽 이웃 (행 방향으로 -1 shift)
        return -self.J * float(np.sum(s * (right_neighbor + down_neighbor)))

    def delta_u(self, i: int, j: int) -> float:
        """
        [교과서 subroutine deltaU(i,j,Ediff)]
        (i, j) 위치의 spin을 "만약 뒤집는다면" 에너지가 얼마나 변하는지(Ediff)를
        계산한다. 아직 실제로 뒤집지는 않는다 (flip()에서 따로 처리).

        전체 에너지를 다시 계산하면 O(N)이 걸리지만, 실제로 영향을 받는 것은
        (i,j)와 그 4개의 이웃뿐이므로 O(1)만에 계산할 수 있다. 이것이
        Metropolis 알고리즘이 큰 격자에서도 빠르게 도는 핵심 이유다.

        주기적 경계조건: i 또는 j가 격자의 끝(0 또는 size-1)에 있으면 반대편
        끝과 연결되어야 한다. 교과서 pseudocode는 이를
            "if i=1 then top=s(size,j) else top=s(i-1,j)"
        처럼 if문으로 처리하지만, 파이썬에서는 나머지 연산자(%)를 쓰면
        i=0일 때 (i-1) % size = size-1 이 자동으로 계산되어 더 간결하다.
        """
        size = self.size
        top = self.s[(i - 1) % size, j]
        bottom = self.s[(i + 1) % size, j]
        left = self.s[i, (j - 1) % size]
        right = self.s[i, (j + 1) % size]
        neighbor_sum = top + bottom + left + right
        # flip 전 이 4개 이웃과의 상호작용 에너지는 -J * s(i,j) * neighbor_sum.
        # flip 후에는 s(i,j)의 부호만 반대로 바뀌므로, 에너지 변화량은
        # 정확히 그 값의 2배가 된다 (부호 반전).
        return 2.0 * self.J * self.s[i, j] * neighbor_sum

    def flip(self, i: int, j: int, e_diff: float) -> None:
        """
        (i, j) 위치의 spin을 실제로 뒤집고, E와 M을 O(1)로 갱신한다.

        [문제 1 요구사항 반영] "dipole이 flip할 때마다 변화한 에너지 값을
        계산해야 한다" -> e_diff(=delta_u의 결과)를 그대로 더해서 E를 갱신한다.

        [문제 2 요구사항 반영] "각 iteration마다 total magnetization을 계산"
        해야 하므로, M도 매번 다시 sum()을 하는 대신 O(1)로 갱신해 둔다.
        spin이 old_s 에서 -old_s 로 바뀌면 자화의 변화량은
            (-old_s) - old_s = -2 * old_s
        이다.
        """
        old_s = self.s[i, j]
        self.s[i, j] = -old_s
        self.E += e_diff
        self.M += -2 * int(old_s)


def metropolis_step(lattice: IsingLattice, T: float) -> None:
    """
    [교과서 메인 for 루프의 한 번 = 1 iteration]

    1) 무작위로 격자점 (i, j)를 하나 고른다.
    2) deltaU로 그 자리를 뒤집었을 때의 에너지 변화량(Ediff)을 구한다.
    3) Ediff <= 0 이면 (에너지가 낮아지거나 그대로면) 무조건 flip 한다.
       Ediff > 0 이면 (에너지가 높아지면) Boltzmann factor exp(-Ediff/T)
       확률로만 flip 한다 (= rand() < exp(-Ediff/T) 일 때만).

    온도 T가 높을수록 exp(-Ediff/T)가 1에 가까워져서 에너지가 높아지는
    flip도 잘 허용되므로 계가 무질서해지고, T가 낮을수록 에너지가 높아지는
    flip은 거의 거절되어 계가 점점 정렬된 상태(낮은 에너지)로 향한다.

    주의: flip을 하지 않고 거절(reject)하더라도 그 자체로 1번의 iteration이
    끝난 것이다. 평균을 낼 때는 이 거절된 iteration도 반드시 포함해야 한다
    (문제 1의 [물리적 의미 분석 1] 참고). 그래서 이 함수는 따로 값을
    반환하지 않고, 호출한 쪽에서 매번 lattice.E, lattice.M을 읽어서
    통계를 누적하도록 설계했다.
    """
    i = lattice.rng.integers(0, lattice.size)
    j = lattice.rng.integers(0, lattice.size)
    e_diff = lattice.delta_u(i, j)
    if e_diff <= 0:
        # 에너지가 낮아지는(또는 그대로인) flip은 항상 받아들인다.
        lattice.flip(i, j, e_diff)
    else:
        # 에너지가 높아지는 flip은 Boltzmann factor 확률로만 받아들인다.
        if lattice.rng.random() < np.exp(-e_diff / T):
            lattice.flip(i, j, e_diff)


def temperature_list(t_high: float = 4.0, t_low: float = 1.0, step: float = 0.2) -> list[float]:
    """T = 4.0, 3.8, 3.6, ..., 1.0 처럼 step 간격으로 내려가는 온도 리스트를 만든다.
    부동소수점 오차로 3.7999999... 같은 값이 나오는 것을 막기 위해 round() 처리한다."""
    n = round((t_high - t_low) / step) + 1
    return [round(t_high - k * step, 4) for k in range(n)]
