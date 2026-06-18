# 11. RNN - 자연어 처리 (Spring 2026)

## 1. Sequence Model

### Sequence Data
- 이전 시점들의 정보가 주어질 때 다음을 예측하는 문제
- 예시: Time series(주가), Video, Text, Audio

### Sequence Model의 4가지 유형
| 유형 | 설명 | 활용 예시 |
|---|---|---|
| One-to-one | 일반적인 신경망(Vanilla NN), 입력값에 독립적으로 실행 | 이진 분류 |
| Many-to-one | 여러 입력 시퀀스를 받아 하나의 결과 출력 | 감성 분석, 스팸 메일 분류 |
| One-to-many | 하나의 입력으로 여러 출력 시퀀스 생성 | 이미지 캡셔닝 |
| Many-to-many | 여러 입력을 받아 여러 출력 생성 (1) 모두 읽은 후 출력 시작 (Seq2Seq, 기계번역) (2) 입력과 동시에 출력 (NER, 비디오 프레임 분류) | 기계 번역, NER |

---

## 2. RNN

### Sequence Data 처리 방식
- **일반 신경망**: $o_t = f(x_t)$ — 각 입력을 독립적으로 처리, 문맥/순서 정보 반영 못함
- **RNN**: $o_t = f(x_t, h_{t-1})$ — 과거 데이터의 정보(hidden state)를 반영

### Hidden State
- $h_t = f_W(x_t, h_{t-1})$
  - $h_t$: 현재 hidden state
  - $f_W$: weight $W$를 갖는 비선형 함수 (tanh, sigmoid 등)
  - $x_t$: 현재 입력
  - $h_{t-1}$: 이전 시점의 hidden state (past memory)

### tanh 함수
- ReLU: 출력값이 발산하여 Normalization 필요
- tanh: Gradient Vanishing 문제 해결에 사용 (시그모이드, 하이퍼볼릭탄젠트, 렐루 비교)

### 순전파 (Forward Propagation)
- **Update Hidden State**: $h_t = \tanh(h_{t-1}W_{hh} + x_tW_{xh})$
- **Output Vector**: $o_t = h_tW_{ho}$
- Input Vector: $x_t$

### RNN 모델 - 가중치 공유 (Weight Sharing)
- 매 시간 단계마다 동일한 weight matrices($W_{hh}$, $W_{xh}$, $W_{ho}$)를 재사용
- 모든 타임 스텝에서 동일한 Cell을 재사용하기 때문

---

## 3. Predict Sequence of Character

### 설계 예시: "hello" 다음 글자 예측
- 입력: h, e, l, l → 예측: o
- One-hot encoding: {'h':0, 'e':1, 'l':2, 'o':3}
  - h = [1,0,0,0], e = [0,1,0,0], l = [0,0,1,0], o = [0,0,0,1]
- hidden layer는 1층의 RNN 사용

### 계산 과정 (t=1, 입력 'h')
1. $h_0$ (initial hidden state) = 영행렬 $(0\ 0\ 0)$
2. $h_0 W_{hh} = (0\ 0\ 0)$
3. $x_1 W_{xh} = (1\ 0\ 0\ 0) \times W_{xh} = (0.2973\ 0.2766\ 0.7974)$
4. $h_1 = \tanh(h_0 W_{hh} + x_1 W_{xh}) = \tanh((0.2973\ 0.2766\ 0.7974)) = (0.2889\ 0.2698\ 0.6626)$
5. $O_1 = h_1 W_{ho} = (0.1866\ 0.9446\ 0.4106\ 0.9213)$
6. softmax($O_1$) = (0.1546, 0.3298, 0.1934, 0.3222) → argmax = index 1 → **'e'** (정답)

### 계산 과정 (t=2, 입력 'e')
1. $x_2 W_{xh} = (0\ 1\ 0\ 0) \times W_{xh} = (0.3869\ 0.9170\ 0.4125)$
2. $h_1 W_{hh} = (0.8176\ 0.5368\ 0.9591)$ ($W_{hh}$, $W_{xh}$는 Weight Sharing으로 고정)
3. $h_2 = \tanh(h_1 W_{hh} + x_2 W_{xh}) = \tanh((1.2045\ 1.4538\ 1.3716)) = (0.8350\ 0.8964\ 0.8791)$
4. $O_2 = h_2 W_{ho} = (0.4056\ 1.8696\ 0.7877\ 1.8910)$
5. softmax($O_2$) = (0.0892, 0.3858, 0.1308, 0.3942) → argmax = index 3 → **'o'**
   - ⚠️ **잘못된 예측**: 정답은 'l'(index 2)이어야 하나 'o'(index 3)로 예측됨 (학습 전 random weight이므로)

### 손실 함수 (Loss)
- loss는 각 시점마다 계산됨: $\ell_0, \ell_1, \ell_2, ..., \ell_t$
- 전체 손실 $L$ = 모든 시점의 loss 합

### Backpropagation Through Time (BPTT)
- **순전파**: 각 timestep마다 Loss를 모두 계산
- **역전파**: 마지막 오차부터 시간을 역순으로 거슬러 올라가며 기울기 전달
- **Weight 업데이트**: $W_{hh}$, $W_{xh}$, $W_{ho}$를 모두 업데이트, 각 시점에서 계산된 기울기들을 합산(Sum)하여 한꺼번에 업데이트

#### BPTT의 한계 (기울기 소실 문제)
- 시퀀스가 너무 길어지면 과거 정보의 기울기가 사라져 학습이 제대로 안 됨
- **해결책**: Truncated BPTT (일정 길이만큼만 끊어서 역전파)

#### Truncated BPTT 특징
- **효율성**: 시퀀스를 일정 단위로 잘라 계산 → 메모리/연산 부담 감소
- **연속성**: 역전파는 끊겨도 은닉 상태는 전달되어 맥락 정보 유지
- **안정성**: 역전파 길이 제한으로 기울기 소실/폭주 문제 방지

### RNN의 장단점

**장점**
- 유연한 입력 길이: 어떤 길이의 시퀀스든 처리 가능
- 장기 의존성 활용 가능 (이론적으로)
- 일관된 모델 크기: context 길이가 길어져도 파라미터 수 일정

**단점**
- 느린 연산 속도: 순차적 처리로 병렬화 어려움 → **Transformer**로 해결
- 정보 접근의 한계: 기울기 소실 등으로 과거 정보 유지 어려움 → **LSTM, GRU**로 해결

### Short-term Memory 문제
- Gate를 추가하여 선택적으로 정보를 기억하도록 개선
  - **LSTM** (Long Short Term Memory) [Hochreiter, 1997][Gers, 2000]
  - **GRU** (Gated Recurrent Unit) [Cho, 2014]

---

## 4. 다양한 형태의 RNN

### Multi-layer RNNs (Stacked RNN)
- **가로 방향(시간 축)**: 문장이 길어질수록 옆으로 펼쳐지는 깊이
- **세로 방향(계층 축)**: 복잡한 특징 추출을 위해 위로 층을 쌓는 깊이
- RNN을 여러 겹 쌓은 구조 (RNN layer 1, 2, 3...)

### Bidirectional RNNs
- **정방향(Forward)**: 왼쪽 → 오른쪽, 과거 정보 전달
- **역방향(Backward)**: 오른쪽 → 왼쪽, 미래 정보 전달
- 과거와 미래 맥락을 모두 고려 → 문맥 파악 능력 향상
- 예: "terribly"의 경우 left context "the movie was" + right context "exciting !"

**수식**
- $\vec{h}_t = f_1(\vec{h}_{t-1}, x_t)$, $t=1,2,...,n$ (정방향)
- $\overleftarrow{h}_t = f_2(\overleftarrow{h}_{t-1}, x_t)$, $t=n,n-1,...,1$ (역방향)
- $h_t = [\vec{h}_t; \overleftarrow{h}_t] \in \mathbb{R}^{2h}$ (concatenate)

**활용**
- Sequence tagging (품사 태깅)
- Text classification
- Sentence encoding

---

## 5. LSTM (Long Short-Term Memory)

### RNN의 vanishing gradient problem
- Short term memory: 오래된 정보를 기억하지 못함
- 학습의 불균형: 가까운 정보에 의해서만 가중치 업데이트 → 진정한 시계열 학습이 어려움

### LSTM의 핵심 아이디어
- **곱셈 연산 → 덧셈 연산**으로 변경하여 미분값을 더 멀리까지 전달
- **Gate**: 정보를 얼마나 더하거나 지울지 결정
- **Cell State ($c_t$)**: 장기적인 정보를 저장하는 별도의 통로 (Erase/Write 연산)

### LSTM 게이트 구조

| 게이트 | 역할 | 수식 |
|---|---|---|
| **망각 게이트 (Forget Gate, $f_t$)** | 무엇을 잊을 것인가 (0=차단, 1=유지) | $f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$ |
| **입력 게이트 (Input Gate, $i_t$)** | 무엇을 기억할 것인가 | $i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$ |
| **Cell Candidate ($\tilde{C}_t$)** | 새롭게 저장할 정보 (과거+현재 조합) | $\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)$ |
| **출력 게이트 (Output Gate, $o_t$)** | 무엇을 밖으로 내보낼 것인가 | $o_t = \sigma(W_o[h_{t-1}, x_t] + b_o)$ |

### Cell State 갱신
$$C_t = f_t * C_{t-1} + i_t * \tilde{C}_t$$
- $f_t * C_{t-1}$: 이전 정보 중 불필요한 정보 삭제
- $i_t * \tilde{C}_t$: 현재 정보 중 필요한 정보 추가
- 덧셈(+) 연산으로 기울기 소실 문제 완화

### 최종 은닉 상태
$$h_t = o_t * \tanh(C_t)$$

### LSTM 통합 수식 정리
- Input gate: $i_t = \sigma(W^i h_{t-1} + U^i x_t + b^i)$
- Forget gate: $f_t = \sigma(W^f h_{t-1} + U^f x_t + b^f)$
- Output gate: $o_t = \sigma(W^o h_{t-1} + U^o x_t + b^o)$
- New memory cell: $g_t = \tanh(W^g h_{t-1} + U^g x_t + b^g)$
- Final memory cell: $c_t = c_{t-1} \odot f_t + g_t \odot i_t$
- Final hidden cell: $h_t = \tanh(c_t) \odot o_t$

### Long-term Dependency 문제 완화
- Cell State($c_t$) 통로를 통해 그래디언트가 전 시퀀스에 걸쳐 안정적으로 흐름 (Uninterrupted gradient flow)
- 덧셈 연산으로 정보 왜곡 및 손실 최소화

---

## 6. GRU (Gated Recurrent Units)

### LSTM의 문제점과 GRU의 개선
- **LSTM 문제**: 복잡성, 연산 효율성 — 3개 게이트(Forget, Input, Output) + 셀 상태($C_t$), 은닉 상태($h_t$) 관리 필요
- **GRU의 구조 단순화**
  - 게이트 개수 축소: Update Gate, Reset Gate (2개)
  - 상태 통합: 셀 상태 + 은닉 상태 → 은닉 상태($h_t$)만 사용
- **효과**: 파라미터 수 감소, 과적합 완화, 빠른 수렴

> 출처: "Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation" (Cho et al., 2014)

### GRU 수식
- **Reset gate**: $r_t = \sigma(W^r h_{t-1} + U^r x_t + b^r)$
- **Update gate**: $z_t = \sigma(W^z h_{t-1} + U^z x_t + b^z)$
- **New hidden state (candidate)**: $\tilde{h}_t = \tanh(W(r_t \odot h_{t-1}) + Ux_t + b)$
- **Final hidden state**: $h_t = (1-z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$

### 모델 구조 비교
| 모델 | 출력/상태 |
|---|---|
| Feedforward NNs | $h$ |
| Simple RNNs | $h_t$ (입력: $h_{t-1}, x_t$) |
| LSTMs | $c_t, h_t$ (입력: $c_{t-1}, h_{t-1}, x_t$) |
| GRUs | $h_t$ (입력: $h_{t-1}, x_t$) |
