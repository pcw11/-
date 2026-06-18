# 12. Seq2Seq (자연어 처리)

## 목차
1. 기계 번역 (Machine Translation)
2. Seq2Seq with RNN
3. Seq2Seq with Attention

---

## 1. 기계 번역 (Machine Translation)

### 기계 번역의 의의
- 단순 기능이 아니라 AI의 궁극적 지향점 중 하나
- 사회적 가치: 언어 장벽 해소를 통한 전 지구적 소통 기여
- 현실적 한계: 영어-한국어처럼 데이터가 많은 언어는 잘 되지만, 데이터가 적은 **Low-resource languages**에 대한 연구가 핵심 과제

### 언어 간 차이 예시
- **영어 ↔ 독일어**: 단어 순서와 구조가 거의 1:1 대응
  - I like apples ↔ ich mag Äpfel
  - I(나)→ich, like(좋아한다)→mag, apples(사과들)→Äpfel
- **영어 ↔ 프랑스어**: 관사 추가 및 어순 재배치(reordering)
  - apples → les pommes (관사 추가)
  - red apples (형용사+명사) → pommes rouges (명사+형용사)

### 기계 번역의 본질
- 단순한 단어 치환이 아님
- **언어적 차이(Linguistic Divergence)**: 어순 변화, 관사 유무, 성별/수 일치 등 복잡한 문법 규칙을 모델이 이해해야 함
- 많은 데이터가 필요

### 목표와 알고리즘
- **목표**: Source 언어(입력) → Target 언어(출력) 문장으로 번역
- **최적화 문제**: 단순 변환이 아니라 수많은 가능성 중 가장 확률 높은 답을 찾는 과정
- **필요한 알고리즘**
  - Learning algorithm: 데이터를 통해 소스/타겟 문장 학습
  - Decoding algorithm: 학습한 모델로 실제 답을 출력

### 기계 번역의 어려움
| 어려움 | 설명 | 예시 |
|---|---|---|
| 단어 대응 불일치 (1:N Mapping) | 단일 단어가 여러 단어 조합으로 번역됨 | I like apples → J'aime les pommes |
| 어순의 재구성 (Reordering) | 언어마다 형용사/동사/목적어 위치가 다름 | Red Apples → Pommes Rouges |
| 문맥에 따른 결정 (Contextual Dependency) | 주변 단어와의 문맥을 파악해야 정확한 번역 가능 | 관사 유무·형태가 명사 종류에 따라 결정 |

### 기계 번역의 평가

#### 평가 기준
| 기준 | 질문 | 초점 |
|---|---|---|
| Adequacy (적절성) | 원문의 의미가 잘 전달되었는가? | 내용의 정확성 (Meaning) |
| Fluency (유창성) | 읽기에 자연스러운 문장인가? | 형태의 자연스러움 (Grammar) |

> 예시 (Ground truth: "나는 점심으로 김치찌개를 먹었다")
> - "김치찌개는 점심을 나로 먹었다" → Adequate? Fluent?
> - "나 김치찌개 먹는다" → Adequate? Fluent?
> - "점심으로 나는 김치찌개를 먹었다" → Adequate? Fluent?

#### 평가 방법
- **Manual Evaluation**
  - 원어민이 직접 적절성·유창성 판단
  - 장점: 신뢰도 가장 높고 정확함
  - 단점: 속도가 느리고 인건비가 비쌈 (Scalability 부족)

- **Automated Metrics**
  - **BLEU (Bilingual Evaluation Understudy)**
    - 핵심 지표: n-gram Precision
    - 모델 예측 단어(묶음) 중 몇 개가 정답에 포함되는지 측정
    - 계산이 빠르고 효율적이며 인간 판단과 상당히 유사한 경향
    - Human Judgments와의 상관관계: Adequacy R²=88.0%, Fluency R²=90.2%
  - **METEOR**
    - Weighted F-measure (Precision과 Recall을 모두 고려하되 Recall에 더 높은 가중치)
  - **Translation Error Rate (TER)**
    - 예측값과 정답 사이의 편집 거리(Edit distance)
    - "오답을 사람이 최소 몇 번 수정해야 정답이 되는가"를 측정

---

## 2. Seq2Seq with RNN

### Seq2Seq의 필요성
- 문서 분류는 출력이 하나지만, 번역은 단어를 순차적으로 생성해야 함
- 언어에 대한 깊은 이해가 필요 → 문서 요약 등 다른 분야로 활용 용이

### Encoder-Decoder 구조
- **Encoder**: 입력 시퀀스(영어 문장 등)의 정보를 축적
- **Context**: Encoder의 정보를 압축한 벡터
- **Decoder**: 축적된 정보를 이용해 출력 단어(한글 등)를 하나씩 순서대로 예측

```
Input Sequence → [Encoder] → [Context] → [Decoder] → Output Sequence
```

### LSTM 기반 Seq2Seq 예시 (영어 → 한국어)
- Encoder 입력: I, study, math, hard → LSTM 4개 연결 → Context
- Decoder 입력: `<sos>`, 나는, 수학을, 열심히, 공부한다
- Decoder 출력: 나는, 수학을, 열심히, 공부한다, `<eos>`

### Encoder: Context Vector
- 입력 토큰 x1, x2, …, xt에 대해 t시점에서의 LSTM hidden state 값 → **h_t**
- 마지막 hidden state가 Context로 전달됨

### Decoder
- Encoder와 Decoder는 **파라미터를 공유하지 않음**
- 서로 다른 모델 → Encoder는 입력 시퀀스 도메인, Decoder는 출력 시퀀스 도메인을 각각 학습
- 토큰: `<sos>` (시작), `<eos>` (끝)

### Bottleneck Problem
- 전체 문장의 문맥 정보를 하나의 은닉노드(고정 크기 벡터)에 축적해야 함
- 긴 문장의 경우, 하나의 은닉노드로부터 긴 번역문을 순차적으로 풀어내기 어려움
- → **Attention** 등장의 배경

### 학습: End-to-End
- Encoder와 Decoder를 따로 학습하지 않고, 전체를 하나의 큰 신경망처럼 연결하여 동시에 학습

### Decoder의 두 가지 학습/추론 방식

#### Teacher Forcing (학습 시 사용)
- 이전 시점의 정답 토큰(ground truth)을 다음 입력으로 사용
- **장점**: 학습이 훨씬 빠름, 안정적으로 loss 감소, 긴 문장 학습에 유리
- **단점**: 실제 추론 환경과 다름, 성능 저하 가능

#### Autoregressive (추론 시 사용)
- 모델 자신의 예측(prediction)을 다시 입력으로 사용
- **장점**: 실제 추론(inference) 상황을 잘 반영
- **단점**: 초반에 틀리면 오류가 누적, 학습이 느리고 불안정함

### Decoding 전략

#### Greedy Decoding
- 디코더의 매 단계마다 argmax를 계산하여 단어 생성
- 예: P(The cat is) = 0.6×0.5 = 0.30, P(The red fox) = 0.4×0.9 = 0.36
  - → Greedy는 각 단계 최댓값만 선택하므로 전체 확률 최대값을 놓칠 수 있음

#### Beam Search
- 매 step마다 가장 좋은 후보 문장 k개(beam width)를 유지하며 다음 단어 탐색
- Greedy decoding보다 더 좋은 문장을 찾을 가능성이 높음
- 전체 문장 확률을 더 고려할 수 있음
- 계산량은 Greedy보다 큼
- K=2인 경우: 매 단계 상위 2개의 후보 경로를 유지하며 탐색 진행

---

## 3. Seq2Seq with Attention

### Attention의 등장 배경
- Decoder의 두 번째 셀(이후)에 넣을 Context Vector를 어떻게 구할 것인가?
- **해결책**: Bottleneck Problem 해결을 위해 Context Vector 정보를 Decoder의 셀마다 추가

### Attention의 핵심 개념
- 디코더에서 단어를 생성할 때마다, 그 단어에 직접적인 영향을 미치는 **원문 단어 정보**를 사용
- 예: "I went to school yesterday" → "나는 어제 학교에 갔다"
  - '나는' ← I, '어제' ← yesterday (직접적인 영향)
- 어텐션 = 원문 단어와 번역문 단어를 **직접 매칭**하기 위한 방법

### Attention의 효과
- **병목 현상(Bottleneck) 해결**: 고정 크기 벡터에 모든 정보를 담는 대신, 필요할 때마다 인코더 정보를 직접 참조
- **정렬(Alignment)의 자동 학습**: "현재 단어를 번역할 때 원문의 어느 단어가 가장 중요한가?"를 모델이 스스로 판단
  - 예: '사과' 출력 시 원문의 'Apple'에 높은 가중치 부여
- **작동 원리**
  - 입력: 디코더의 현재 상태(h_t) + 인코더의 모든 상태(h_i)
  - 출력: 인코더 각 단어에 대한 확률 분포 (Attention Weight)
  - 결과: 중요한 단어들의 정보를 가중 합산하여 번역에 활용

### 어텐션 직관적 예시
- "hello world" → "bonjour" 생성 시, bonjour는 hello의 영향을 가장 많이 받음
- Context Vector: 현재 디코더 시점에서 필요한 입력 정보만 모아 만든 **동적인 벡터**
- 어텐션 = "중요한 단어에 더 집중하자!"
- 다음 단어를 생성할 때마다 원문 단어에 대한 어텐션(가중치)이 달라짐

### Attention 계산 과정

#### 1) Attention Score (e^t)
- Encoder Hidden States: h_1, …, h_N ∈ ℝ^h
- t시점 decoder hidden state: s_t ∈ ℝ^h
- 계산식 (dot product):

$$e^t = [s_t^T h_1, \ldots, s_t^T h_N] \in \mathbb{R}^N$$

#### 2) Attention Score를 구하는 다양한 방법
| 이름 | 스코어 함수 | 제안자 |
|---|---|---|
| dot | score(s_t, h_i) = s_t^T h_i | Luong et al. (2015) |
| scaled dot | score(s_t, h_i) = s_t^T h_i / √n | Vaswani et al. (2017) |
| general | score(s_t, h_i) = s_t^T W_a h_i (W_a는 학습 가능한 가중치 행렬) | Luong et al. (2015) |
| concat | score(s_t, h_i) = W_a^T tanh(W_b[s_t; h_i]) | Bahdanau et al. (2015) |
| location-base | α_t = softmax(W_a s_t) (s_t만 사용) | Luong et al. (2015) |

#### 3) Attention Distribution (α^t)
- Attention Score에 softmax 적용 → 확률 분포로 변환 (합이 1)

$$\alpha^t = \text{softmax}(e^t) \in \mathbb{R}^N$$

- 예: Decoder가 첫 번째 단어를 생성할 때, 입력 텍스트의 첫 번째 단어 정보가 중요하다고 판단되면 해당 위치의 attention distribution 값이 커짐

#### 4) Attention Output (a_t)
- Attention distribution과 encoder hidden state의 **가중 합(Weighted sum)**

$$a_t = \sum_{i=1}^{N} \alpha_i^t h_i \in \mathbb{R}^h$$

- → 현재 번역할 단어에 가장 필요한 인코더 정보가 강조됨

#### 5) 최종 예측
- Attention Output(a_t)과 Decoder hidden state(s_t)를 concatenate

$$[a_t; s_t] \in \mathbb{R}^{2h}$$

- 이 벡터를 이용해 일반적인 Seq2Seq 모델처럼 예측값 계산
- Attention Output을 이전 셀의 예측값과 함께 입력으로 사용하기도 함

### 전체 Attention 계산 요약
1. Encoder Hidden States: h_1, …, h_N ∈ ℝ^h
2. t시점 decoder hidden state: s_t ∈ ℝ^h
3. Attention score 계산: e^t = [s_t^T h_1, …, s_t^T h_N]
4. Softmax로 attention distribution 계산: α^t = softmax(e^t)
5. Weighted sum으로 attention output 계산: a_t = Σ α_i^t h_i
6. a_t와 s_t를 concatenate한 뒤 일반 Seq2Seq처럼 처리: [a_t; s_t]

### Attention Map
- x축: 원문 단어 (source), y축: 번역 결과 단어
- 색이 진할수록(attention weight가 클수록) 해당 원문 단어가 번역 단어 생성에 큰 영향을 줌
- 예: "heart"(원문) ↔ "it"(번역) 사이에 높은 attention weight
