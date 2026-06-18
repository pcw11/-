# 15. GPT — 자연어 처리 강의 정리
> Spring Semester 2026 | 동양미래대학교

---

## 목차
1. [DistilBERT](#1-distilbert)
2. [Text-to-Text Models (T5)](#2-text-to-text-models-t5)
3. [Self-Supervised Learning](#3-self-supervised-learning)
4. [GPTs](#4-gpts)
5. [After GPT-3](#5-after-gpt-3)
6. [Prompt Engineering](#6-prompt-engineering)

---

## NLP 사전 훈련(Pre-Training) 개요

사전학습의 3가지 흐름:

| 구조 | 모델 계열 | 특징 |
|------|----------|------|
| Transformer Encoder | Masked Language Models (BERT 계열) | 양방향 문맥 이해 |
| Transformer Decoder | Autoregressive Language Models (GPT 계열) | 텍스트 생성 |
| Transformer Encoder-Decoder | Text-to-Text Models (T5) | 이해 + 생성 |

---

## 1. DistilBERT

**출시:** 2019년 10월

BERT를 더 작고 빠르게 만든 **경량 언어 모델**로, **지식 증류(Knowledge Distillation)** 기법을 사용한다.

### Knowledge Distillation

큰 모델(Teacher)의 지식을 작은 모델(Student)이 학습하는 방법.

- **Hard label:** 정답을 맞추도록 학습
- **Soft label:** Teacher 모델이 만든 확률 분포를 학습

**Student 모델의 학습 손실:**
```
Loss = supervised loss + distillation loss (KL divergence)
```

---

## 2. Text-to-Text Models (T5)

**출시:** 2019년 10월

### 세 가지 모델 구조 비교

| 모델 | 구조 | 장점 | 단점 |
|------|------|------|------|
| BERT (2018.10) | Encoder-only | 양방향 문맥 이해 | 텍스트 생성 불가 |
| GPT (2018.06) | Decoder-only | 자연스러운 텍스트 생성 | 단방향(left-to-right)만 가능 |
| T5 (2019.10) | Encoder-Decoder | 이해 + 생성 모두 가능 | — |

### T5: Text-to-Text Transfer Transformer

- 모든 NLP 태스크를 **"텍스트 입력 → 텍스트 출력"** 형식으로 통일
- 번역, 요약, 질문응답, 분류 등 모든 태스크를 하나의 모델로 처리
- 태스크마다 구조를 바꾸지 않고 동일한 모델 사용

### Span Corruption (사전학습 방식)

- span(구간) 단위로 마스킹
- 해당 span을 하나의 special token으로 대체
- 모델은 사라진 span 전체를 생성하여 복원

```
원본:  Thank you for inviting me to your party last week.
입력:  Thank you <X> me to your party <Y> week.   ← encoder
정답:  <X> for inviting <Y> last <Z>              ← decoder
```

---

## 3. Self-Supervised Learning

### 배경

- 지도학습(Supervised Learning)은 많은 라벨링 비용 필요
- 인터넷에는 정답이 없는 텍스트가 방대하게 존재
- Self-Supervised Learning은 이러한 대규모 텍스트를 효과적으로 활용

### 핵심 개념

데이터 자체로부터 정답(Label)을 **자동 생성**하여 학습하는 방법.

- 별도의 사람이 만든 정답 데이터 불필요
- 대규모 비정형 텍스트로 언어 지식 학습 가능
- 현대 사전학습 언어 모델의 공통 기반 기술

**장점:**
- 대규모 비라벨 데이터 활용 가능
- 언어의 문법, 의미, 문맥 정보 학습
- 다양한 NLP 태스크로 전이(Transfer Learning) 가능

### 모델별 학습 목표

| 모델 계열 | 학습 목표 |
|----------|----------|
| GPT | 다음 단어 예측 (Next Token Prediction) |
| BERT | 가려진 단어 예측 (Masked Language Modeling) |
| ELECTRA | 교체된 단어 탐지 (Replaced Token Detection) |

---

## 4. GPTs

### GPT 모델 파라미터 비교

| | GPT-1 | GPT-2 | GPT-3 | GPT-3.5 | GPT-4 |
|--|-------|-------|-------|---------|-------|
| 파라미터 수 | 1억 1,700만 | 15억 | 1,750억 | ? | 1조 8천억(추정) |
| 디코더 층 | 12 | 48 | 96 | ? | ? |
| 처리 가능 토큰 | 512 | 1,024 | 2,048 | ? | 128,000 |
| 은닉층 크기 | 768 | 1,600 | 1,228 | — | — |

---

### GPT-1 (2018.06)

**학습 데이터:** 7,000개 책 데이터 + 1B Word Benchmark

**목적:** Unsupervised pre-training이 supervised learning을 향상시킬 수 있음을 증명 → **Pre-training → Fine-tuning 패러다임 제시**

**특징:**
- Transformer Decoder-only 구조
- Causal Language Modeling
- 생성형(Generative) 언어 모델 가능성 시연

#### Pre-training → Fine-tuning 패러다임

- **Pre-training:** 대규모 텍스트 데이터로 언어 모델 학습 (문법, 의미, 문맥 습득)
- **Fine-tuning:** 특정 태스크 데이터로 추가 학습 (분류, QA, NLI 등)
- 기존 NLP 대비 범용 언어 모델 학습이라는 새로운 패러다임 제시

#### Causal Language Modeling

```
P(w_t | w_1, w_2, ..., w_{t-1})
```

- 이전 단어들을 기반으로 다음 단어 예측
- 미래 단어 정보는 사용 불가
- 자기회귀(Autoregressive) 방식으로 문장 생성

| 항목 | GPT | BERT |
|------|-----|------|
| 모델 종류 | Causal LM | Masked LM |
| 학습 목표 | 다음 단어 예측 | 마스킹 단어 예측 |
| 문맥 사용 | 왼쪽만 | 양방향 |
| 생성 능력 | 매우 강함 | 약함 |
| 대표 태스크 | 생성 | 이해 |

---

### GPT-2 (2019.02)

**목적:** Fine-tuning 없이도 다양한 NLP 태스크 수행 가능성 탐구 → **Zero-Shot Learning**

**특징:**
- Transformer Decoder-only 구조 유지
- 모델 규모 대폭 확대 (117M → 1.5B 파라미터)
- WebText 데이터셋 + 약 800만 웹페이지 ≈ 40GB 텍스트
- Zero-Shot Learning 가능
- Pre-LN(Pre-LayerNorm) 도입으로 안정적 학습

#### Zero-Shot Learning

- 하나의 언어 모델로 다양한 NLP 태스크 수행
- Fine-tuning 없이 태스크 수행 가능
- 자연어 지시(Prompt)를 통해 여러 작업 수행
- 모델 크기가 커질수록 대부분의 태스크에서 성능 향상

---

### GPT-3 (2020.05)

**논문:** *Language Models are Few-Shot Learners*

**목적:** Fine-tuning 없이 다양한 태스크 수행, **In-Context Learning** 능력 탐구

**특징:**
- 초거대 언어 모델 (175B 파라미터)
- Decoder-only Transformer + Causal Language Modeling
- Few-Shot Learning

#### GPT-3 이전의 한계 (Fine-tuning 중심)

- 태스크마다 별도의 학습 데이터 필요
- 모델 크기가 커질수록 Fine-tuning 비용 급증
- 대규모 데이터셋 구축 비용 발생

#### In-Context Learning (ICL)

모델의 파라미터를 업데이트하지 않고, **프롬프트 안에 주어진 정보만으로** 새로운 작업을 수행하는 능력.

| 종류 | 설명 |
|------|------|
| Zero-Shot | 예시 없이 태스크 설명만으로 수행 |
| One-Shot | 예시 1개 제공 |
| Few-Shot | 소수의 예시(2~수십 개) 제공 |

- GPT-2: Zero-Shot 가능성 입증 (성능 제한)
- GPT-3: Few-Shot Learning에서 강력한 성능 달성

#### Few-Shot Learning

- 프롬프트 안에 태스크 설명과 예시(Context) 제공
- 모델이 Context 속 패턴을 추론
- **파라미터를 변경하지 않고** 문제 해결
- Outer Loop: 사전학습(Pre-training) / Inner Loop: In-Context Learning

---

## 5. After GPT-3

### ChatGPT (2022.11)

**GPT-3 기반 대화형 AI 서비스**

- 자연어 + 코드 데이터 추가 학습
- Supervised Instruction Tuning
- RLHF (Reinforcement Learning from Human Feedback)

**목표:** HHH (Helpful, Honest, Harmless) 향상

#### InstructGPT와 RLHF

RLHF는 3단계로 구성된다.

**1단계: Supervised Fine-Tuning (SFT)**
- 사람이 작성한 고품질 질문-답변 데이터 수집
- GPT-3.5 기반 모델에 지도학습 수행
- AI가 기본적으로 명령에 답하는 법을 학습

**2단계: Reward Model 학습**
- SFT 모델이 하나의 질문에 대해 여러 답변(4~9개) 생성
- 인간 Labeler가 답변을 best~worst 순위로 평가
- 인간의 선호도를 학습하여 답변 품질을 점수로 평가하는 Reward Model 구축

**3단계: Reinforcement Learning (PPO)**
- Reward Model이 높은 점수를 주는 방향으로 모델 개선
- PPO 알고리즘을 이용한 강화학습으로 인간이 선호하는 답변 생성

#### DPO (Direct Preference Optimization, 2023.05)

RLHF의 복잡성을 해소하는 대안.

| | RLHF | DPO |
|-|------|-----|
| 구조 | Reward Model + PPO 별도 학습 | 하나의 학습 단계 |
| 복잡도 | 복잡 | 간단 |
| 계산 비용 | 높음 | 낮음 |
| 성능 | 우수 | 우수 |

- 인간 선호 데이터(답변A > 답변B)로 직접 학습
- 모델이 A를 B보다 더 높은 확률로 생성하도록 직접 최적화

> **ChatGPT = InstructGPT + Dialogue Data**

---

### Meta LLaMA (2023.02)

- 모델 크기보다 **데이터 효율성(Data Efficiency)** 에 집중
- LLaMA-13B → GPT-3(175B)에 필적하는 성능
- 오픈소스 공개로 LLM 생태계 확장 (1.4T Tokens 학습)

#### Stanford Alpaca (2023.03)

- Self-instruct로 생성한 데이터셋으로 LLaMA 7B Fine-tuning
- text-davinci-003과 유사한 성능 달성 → Distillation Ceiling 현상 확인

---

### GPT-4 (2023.03)

- 텍스트 + 이미지를 이해하는 **멀티모달(Multimodal)** 언어 모델
- 강력한 추론(Reasoning) 및 문제 해결 능력
- 최대 32K Context Window 지원
- 파라미터, 학습 데이터 규모 등은 비공개

---

## 6. Prompt Engineering

### In-Context Learning 활용

추가 학습 없이 forward pass만으로 동작하며, 모델 파라미터는 업데이트되지 않는다.

```
Translate English to French:
sea otter => loutre de mer      ← example 1
peppermint => menthe poivrée    ← example 2
cheese =>                       ← query (모델이 완성)
```

### Prompt Engineering이란

LLM 규모 증가로 Fine-tuning 비용이 급증함에 따라, **모델을 바꾸지 않고 입력(prompt)을 최적화**하여 더 좋은 출력을 유도하는 방식.

포함 기법: Few-shot, Instruction design, Formatting 등

---

### RAG (Retrieval-Augmented Generation)

**검색 증강 생성** — 질의와 관련된 외부 문서를 검색하여 활용하는 생성 방식.

**동작 순서:**
1. **(Retrieve)** 질의를 임베딩 → 벡터 DB에서 관련 문서 검색
2. **(Augment)** 검색된 문서(Context)를 프롬프트에 포함
3. **(Generate)** LLM이 Context를 기반으로 답변 생성

**특징:**
- 외부 지식(knowledge base) 활용 가능
- 최신 정보 및 사실 기반 답변 강화
- Hallucination 완화 효과

---

### Chain-of-Thought (CoT) Prompting

LLM이 최종 답에 도달하기까지의 **중간 추론 과정(step-by-step reasoning)** 을 생성하도록 유도하는 기법.

#### 1. Manual Few-Shot CoT

- 사람이 직접 CoT 예시를 작성하여 프롬프트에 포함
- 모델이 중간 reasoning step을 모방
- 데이터 구축 비용이 높고 확장성이 낮음

```
Q: A juggler can juggle 16 balls. Half are golf balls, half of those are blue.
   How many blue golf balls?

A: There are 16 balls. Half are golf balls → 8 golf balls.
   Half of golf balls are blue → 4 blue golf balls. The answer is 4. ✓
```

#### 2. Zero-Shot CoT: "Let's think step by step"

- 예시 없이 단 하나의 instruction만 추가
- 모델이 스스로 단계적 추론을 시작하도록 유도

```
Q: ...How many blue golf balls are there?
A: Let's think step by step.
→ (모델이 스스로 추론 과정 생성)
```

#### 3. Self-Consistency with CoT

CoT의 불안정성을 줄이기 위해, **같은 질문에 대해 CoT를 여러 번 생성**한 뒤 가장 일관된 답을 선택.

- 정확도 향상
- Reasoning 안정성 증가
- Hallucination 감소
