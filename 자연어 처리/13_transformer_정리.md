# 13. Transformer

자연어 처리 (Spring Semester 2026)

---

## 1. Transformer

### Seq2Seq (Encoder-Decoder Model)
- 인코더가 입력 시퀀스를 받아 Context(문맥 벡터)로 압축
- 디코더가 Context를 받아 출력 시퀀스를 생성
- 예시: 기계 번역 (LSTM 기반 Encoder → Context → Decoder)

### Attention
- Seq2Seq의 한계를 보완하기 위해 등장
- Decoder가 출력을 생성할 때, Encoder의 모든 hidden state를 참고
- Attention Score → Attention Distribution → Attention Output 계산

### RNN의 한계
- **정보 손실**: Recurrent connection이 정보 손실을 유발
- **학습 어려움**: Vanishing gradients 문제
- **병렬처리 불가**: Sequential 처리로 인해 학습 속도 저하

### Transformer 등장
- 논문: *Attention Is All You Need* (Vaswani et al., 2017, Google)
- 흐름: RNNs/LSTMs → Seq2Seq → Seq2Seq + Attention → **Attention Only (Transformer)**

#### RNN 한계 극복
- 순환 연결 구조(Recurrent Connection) 완전 제거
- 병렬 처리 불가, 정보 손실 문제 해결

#### Self-Attention 기반 구조
- 문장 내 모든 단어 간 관계를 동시에 학습
- 장거리 의존성(Long-Term Dependency) 효과적으로 처리

#### 장점
- 긴 문장 처리에 강함
- 병렬 연산으로 학습 효율 우수
- 높은 성능과 표현력

#### 한계
- Attention 계산량이 시퀀스 길이에 따라 크게 증가
- 긴 입력에서 메모리 사용량 증가

### Transformer 전체 구조
- 인코더(Encoders) → 디코더(Decoders) 구조
- 논문에서는 인코더, 디코더 각각 **6개씩** 사용 (N=6)
- 입력: I am a student → 출력: je suis étudiant

#### 전체 아키텍처 (한 층 기준)
**Encoder**
- Input Embedding + Positional Encoding
- Multi-Head Attention → Add & Norm
- Feed Forward → Add & Norm
- (N번 반복)

**Decoder**
- Output Embedding + Positional Encoding
- Masked Multi-Head Attention → Add & Norm
- Multi-Head Attention (Cross-Attention) → Add & Norm
- Feed Forward → Add & Norm
- Linear → Softmax → Output Probabilities

---

## 2. Encoder

### Transformer Encoder 구조 (아래에서 위로)
1. Input Embedding
2. Positional Encoding
3. Transformer Encoder Layer × N

각 Encoder Layer는 2개의 sub-layer로 구성:
- Multi-Head Attention Layer
- Feed-Forward Layer

### Positional Encoding

**필요성**
- 자연어는 단어의 순서(sequence)가 중요함 (같은 단어도 위치에 따라 의미 다름)
- RNN은 순서대로 처리하여 위치 정보를 자연스럽게 반영하지만, Long-Term Dependency와 병렬 처리 불가 문제 발생
- Transformer는 모든 단어를 동시에 입력 → 병렬 처리 가능하지만 순서 정보를 알 수 없음
- 따라서 입력 = 단어 임베딩 + 위치 정보

**Positional Encoding 방법들**

1. **Index 사용**: 단순히 인덱스를 위치 값으로 사용
   - 문제: 입력 길이가 길어지면 값이 너무 커짐 (예: index=512 → [1,512] 범위)

2. **Index 정규화**: 인덱스를 시퀀스 길이로 나누어 [0,1] 범위 사용
   - 문제: 시퀀스 길이가 다르면 같은 상대 위치라도 값이 달라짐 (일관성 부족)

3. **Binary Representation**: 인덱스를 이진수로 표현, bit별로 표기
   - 문제: 낭비되는 bit가 많고 dot-product attention에 부적합

4. **Sinusoidal Positional Encoding** (논문에서 사용)
   - sin과 cos의 서로 다른 주기를 이용해 위치 정보 표현

   $$
   p_i = \begin{pmatrix}
   \sin(i/10000^{2 \cdot 1/d}) \\
   \cos(i/10000^{2 \cdot 1/d}) \\
   \vdots \\
   \sin(i/10000^{2 \cdot (d/2)/d}) \\
   \cos(i/10000^{2 \cdot (d/2)/d})
   \end{pmatrix}
   $$

   - 특징:
     - 각 차원마다 서로 다른 주파수 사용
     - 가까운 위치는 비슷한 encoding 생성
     - 긴 시퀀스에도 일반화 가능
     - 학습 없이 수식으로 바로 계산 가능

### Self-Attention

- RNN의 한계(recurrent connection) 제거를 위해 등장
- 일반 Attention: query가 target sequence를 참조
- **Self-Attention**: query가 input(자기 자신) 간의 관계를 참조
- 입력의 각 항목을 처리할 때 자기 자신을 포함한 모든 입력을 참고

#### 핵심 개념: Query, Key, Value
- **Query (Q)**: 현재 주목하는 입력. "무엇에 집중할 것인가"
- **Key (K)**: Query와 비교되는 기준 정보. "관련성을 판단하는 기준"
- **Value (V)**: 실제 출력에 반영되는 정보. "최종적으로 전달되는 내용"

#### Self-Attention 동작 방식
1. 각 단어를 Q, K, V 벡터로 변환
2. 현재 단어의 Q와 다른 단어들의 K 간의 관련도(내적) 계산 → Attention Score
3. Softmax를 통해 Attention Distribution(확률 분포) 생성
4. 중요도(weight)에 따라 Value를 가중합 → Self-Attention Output

#### 수식
- $q_i = W^Q x_i$, $\ k_i = W^K x_i$, $\ v_i = W^V x_i$
- Attention Score: $e_{ij} = q_i \cdot k_j$
- Softmax: $\alpha_{ij} = \text{softmax}(e_{ij}) = \dfrac{\exp(e_{ij})}{\sum_k \exp(e_{ik})}$
- 출력: $\text{Output}_i = \sum_j \alpha_{ij} v_j$

행렬 형태:
$$
Q = XW^Q,\quad K = XW^K,\quad V = XW^V
$$
$$
\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_K}}\right)V
$$

#### 계산 예시 (단어 임베딩 차원 d=4, 단어 3개)

입력:
$$
X = \begin{bmatrix} 1&0&1&0 \\ 0&2&0&2 \\ 1&1&1&1 \end{bmatrix}
$$

- $Q = X W_Q$, $K = X W_K$, $V = X W_V$ 결과:
$$
Q = \begin{bmatrix}1&0&2\\2&2&2\\2&1&3\end{bmatrix},\quad
K = \begin{bmatrix}0&1&1\\4&4&0\\2&3&1\end{bmatrix},\quad
V = \begin{bmatrix}1&2&3\\2&8&0\\2&6&3\end{bmatrix}
$$

- 첫 번째 단어($h_1$) 계산:
  - $QK^T = [2, 4, 4]$
  - $\text{softmax}(QK^T/\sqrt{3}) = [0.13613, 0.43194, 0.43194]$
  - $h_1 = [1.8639, 6.3194, 1.7042]$

- 두 번째 단어($h_2$):
  - $QK^T = [4, 16, 12]$
  - softmax = $[0.00089, 0.90884, 0.09027]$
  - $h_2 = [1.9991, 7.8141, 0.2735]$

- 세 번째 단어($h_3$):
  - $QK^T = [4, 12, 10]$
  - softmax = $[0.00744, 0.75471, 0.23785]$
  - $h_3 = [1.9926, 7.4796, 0.7359]$

### Multi-Head Attention

- 여러 개의 Attention을 **동시에 병렬로 수행**
- 각 Head가 문장의 서로 다른 단어 관계 및 위치 정보를 학습
- 다양한 문맥 정보를 동시에, 효과적으로 학습 가능
- 논문에서는 8개의 attention head 사용

**과정**
1. 입력 X에 대해 각 head별로 $W_i^Q, W_i^K, W_i^V$를 적용해 $Q_i, K_i, V_i$ 생성
2. 각 head별로 Attention 수행 → $H_0, H_1, ..., H_7$
3. 결과를 concatenate
4. Output Projection Matrix $W^O$를 적용하여 최종 출력 생성
   - 여러 head 정보를 통합/결합

### Feed Forward Layer

- Attention 결과에 비선형 변환을 추가하는 layer
- 두 개의 Linear layer + ReLU로 구성

$$
FFN(x_i) = \text{ReLU}(x_i W_1 + b_1) W_2 + b_2
$$

- $d_{model} = 512$ (입출력 차원), $d_{ff} = 2048$ (중간 차원)
- 각 단어(토큰) 위치마다 동일한 FFN을 독립적으로 적용

### Residual Connection
- 입력 정보를 출력에 직접 더하는 구조: $F(x) + x$
- 효과:
  - 입력 정보의 손실 방지
  - 깊은 네트워크 학습 안정화
  - Gradient Vanishing 문제 완화
  - (ResNet 실험에서 56-layer가 더 안정적으로 학습됨을 보여줌)

### Layer Normalization
- 각 layer마다 값의 크기가 변하면 학습이 불안정해짐
- 각 layer의 hidden vector 값을 정규화 (평균 0, 분산 1)
- 학습 속도와 안정성 향상

$$
\mu = \frac{1}{d_h}\sum_{i=1}^{d_h} x_i, \quad
\sigma = \sqrt{\frac{1}{d_h}\sum_{i=1}^{d_h}(x_i-\mu)^2}
$$
$$
\hat{x} = \frac{x-\mu}{\sigma}
$$

---

## 3. Decoder

### Transformer Decoder 구조 (아래에서 위로)
1. Output Embedding
2. Positional Encoding
3. Transformer Decoder Layer × N
4. Linear + Softmax Layer

각 Decoder Layer는 3개의 sub-layer로 구성:
- Masked Multi-Head Attention Layer
- Multi-Head Cross-Attention Layer
- Feed-Forward Layer

### Masked Self-Attention

- 일반 Self-Attention은 전체 입력을 모두 참고하여 Attention Score 계산
- Decoder에서는 **미래 정보(future tokens)를 참조하면 안 됨** (n번째 출력 시 n-1번째까지만 사용)
- 이를 위해 Masking 적용:
  - 미래 위치의 Attention Score를 $-\infty$로 설정
  - Softmax 적용 시 미래 단어의 Attention Weight → 0
  - 현재 시점 이전 정보만 활용 가능 (causal/triangular mask)

```python
dot = torch.bmm(queries, keys.transpose(1, 2))

indices = torch.triu_indices(t, t, offset=1)
dot[:, indices[0], indices[1]] = float('-inf')

dot = F.softmax(dot, dim=2)
```

### Multi-Head Cross-Attention

- Self-Attention: 같은 입력으로부터의 Q, K, V만 고려
- **Cross-Attention**: Encoder-Decoder 구조에서 서로 다른 입력의 Q, K, V를 사용

| 구성 | Self-Attention | Cross-Attention |
|---|---|---|
| Query (Q) | 자기 자신 | Decoder hidden states |
| Key (K) | 자기 자신 | Encoder outputs |
| Value (V) | 자기 자신 | Encoder outputs |

- Encoder의 마지막 출력(K, V)이 모든 Decoder layer에 전달되어 Cross-Attention에 사용됨

### Transformer 실험 결과 (Vaswani et al., 2017)

| Model | BLEU (EN-DE) | BLEU (EN-FR) | Training Cost (FLOPs) |
|---|---|---|---|
| ByteNet | 23.75 | - | - |
| GNMT + RL | 24.6 | 39.92 | $2.3\times10^{19}$ / $1.4\times10^{20}$ |
| ConvS2S | 25.16 | 40.46 | $9.6\times10^{18}$ / $1.5\times10^{20}$ |
| MoE | 26.03 | 40.56 | $2.0\times10^{19}$ / $1.2\times10^{20}$ |
| **Transformer (base)** | **27.3** | **38.1** | **$3.3\times10^{18}$** |
| **Transformer (big)** | **28.4** | **41.0** | **$2.3\times10^{19}$** |

→ Transformer는 적은 학습 비용(FLOPs)으로도 기존 모델 대비 높은 BLEU 점수 달성

### 전체 Transformer 아키텍처 요약

- **Encoder ($N_{enc}=6$)**: Input Embedding + Positional Encoding → [Multi-Head Attention → Add & Norm → Feed Forward → Add & Norm] × 6
- **Decoder ($N_{dec}=6$)**: Output Embedding + Positional Encoding → [Masked Multi-Head Attention → Add & Norm → Multi-Head (Cross) Attention → Add & Norm → Feed Forward → Add & Norm] × 6 → Linear → Softmax → Output Probabilities
