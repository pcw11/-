# 14. BERT — 자연어 처리 강의 정리

---

## 목차
1. [사전훈련 언어모델](#1-사전훈련-언어모델)
2. [BERT](#2-bert)
3. [BERT 기반 모델](#3-bert-기반-모델)

---

## 1. 사전훈련 언어모델

### 워드 임베딩의 한계

기존 워드 임베딩(Word2Vec, FastText, GloVe)은 **하나의 단어 = 하나의 벡터**로 표현하여 문맥을 반영하지 못한다.

- "사과를 먹었다" → 사과 = apple
- "실수를 사과했다" → 사과 = apology

→ 다의어·동음이의어 구분 불가

### 언어 모델 (Language Model)

단어 시퀀스에 확률을 부여하는 모델로, 다음 단어를 예측하는 것이 목표.

$$P(w_t \mid w_1, w_2, \ldots, w_{t-1})$$

학습 과정에서 문법, 의미, 상식, 단어 간 관계를 학습 → **언어 자체를 학습**

### 기존 학습 방법: From Scratch Learning

태스크별로 모델 가중치를 랜덤 초기화 후 처음부터 학습. 모든 모델이 언어를 반복해서 새로 배우는 비효율이 발생.

### 사전학습 언어모델 패러다임

```
대규모 텍스트 → 언어 모델 학습(Pre-training) → Fine-tuning → 다양한 태스크 적용
```

| 단계 | 설명 |
|------|------|
| **사전학습 (Pre-training)** | 레이블 없는 대량 텍스트로 언어의 문법·의미·문맥 정보 학습 |
| **미세조정 (Fine-tuning)** | 태스크별 레이블 데이터로 추가 학습, 기존 언어 지식 유지 |

### 사전학습 언어모델의 발전

| 연도 | 모델 | 특징 |
|------|------|------|
| 2015 | Semi-Supervised Seq Learning | LSTM 기반 사전학습, 전이학습 가능성 제시 |
| 2017 | **ELMo** | 순방향+역방향 LSTM biLM, 문맥 기반 임베딩, 다의어 문제 해결 |
| 2018 | **GPT-1** | Transformer 디코더 기반, Pre-training + Fine-tuning 패러다임 확립 |
| 2018 | **BERT** | Transformer 인코더 기반, 양방향 문맥 활용 |

### 사전학습의 3가지 흐름

- **Transformer Encoder** → Masked Language Models (BERT, RoBERTa, ALBERT, DistilBERT)
- **Transformer Decoder** → Autoregressive Language Models (GPT, GPT-2, XLNet)
- **Transformer Encoder-Decoder** → Text-to-text Models (T5)

---

## 2. BERT

### 개요

**BERT** = **B**idirectional **E**ncoder **R**epresentations from **T**ransformers

- 2018년 구글이 공개한 Transformer 인코더 기반 사전학습 언어 모델
- 위키피디아(25억 단어) + BooksCorpus(8억 단어)로 사전학습
- 양방향 문맥을 활용하여 다양한 NLP 태스크에서 SOTA 달성
- 이후 NLP의 표준 패러다임: **Pre-training + Fine-tuning**

### 모델 크기

| 모델 | L (Encoder 수) | D (Hidden Size) | A (Attention Heads) | 파라미터 수 |
|------|:--------------:|:---------------:|:-------------------:|:-----------:|
| BERT-Base | 12 | 768 | 12 | 110M |
| BERT-Large | 24 | 1024 | 16 | 340M |

### 입력 임베딩

BERT는 **3가지 임베딩을 합산**하여 최종 입력 벡터를 생성한다.

```
최종 입력 = WordPiece Embedding + Position Embedding + Segment Embedding
```

| 임베딩 | 설명 | 크기 |
|--------|------|------|
| **WordPiece Embedding** | 실제 단어(서브워드) 표현 | 어휘 크기 약 30,522개 |
| **Position Embedding** | 단어의 위치 정보 | 최대 512 위치 벡터 |
| **Segment Embedding** | 두 문장 구분 (A=0, B=1) | 2가지 |

### 특수 토큰

- **[CLS]**: 문장 맨 앞에 추가, Self-Attention을 통해 문장 전체 정보를 대표 → 문장 분류에 활용
- **[SEP]**: 문장 구분자 토큰
- 예: `[CLS] 나는 자연어처리를 공부한다. [SEP]`

### 서브워드 토크나이저: WordPiece

OOV(Out-Of-Vocabulary) 문제를 완화하고 희귀 단어도 서브워드 조합으로 표현.

```
embeddings → em ##bed ##ding ##s
```

### BERT vs GPT 비교

| 구분 | GPT | BERT |
|------|-----|------|
| 구조 | Transformer Decoder | Transformer Encoder |
| 언어 모델 방식 | 단방향 (Left-to-Right) | 양방향 (Bidirectional) |
| 학습 방식 | 이전 단어로 다음 단어 예측 | 문장 내 Masked token 예측 |
| 문맥 활용 | 앞쪽 문맥만 | 앞 + 뒤 문맥 모두 |
| 주요 목적 | 텍스트 생성 | 문장 이해 |
| 대표 활용 | 글쓰기, 대화, 코드 생성 | 분류, QA, 검색 |

---

### 사전학습 태스크

#### 1. MLM (Masked Language Modeling)

입력 문장의 **15%** 단어를 가리고 원래 단어를 예측. 양방향 문맥을 활용.

선택된 15% 토큰 처리 방식:

| 비율 | 처리 방법 |
|:----:|-----------|
| 80% | `[MASK]`로 변경 후 예측 |
| 10% | 랜덤 단어로 변경 후 예측 |
| 10% | 원래 단어 유지 후 예측 |

> [MASK]만 사용하면 pre-training과 fine-tuning 간 불일치(mismatch) 발생 → 이를 완화하기 위해 세 가지 방식을 혼합.

**예측 방법**: 마스킹된 위치의 출력 벡터 → Dense Layer → Softmax → 가장 높은 확률의 단어 선택

#### 2. NSP (Next Sentence Prediction)

두 문장이 실제로 이어지는 관계인지 예측. `[CLS]` 토큰의 출력 벡터로 이진 분류(IsNext / NotNext).

- **50%**: 실제 연속된 문장 쌍 (IsNextSentence)
- **50%**: 무작위로 연결한 문장 쌍 (NotNextSentence)

```
[CLS] 문장 A [SEP] 문장 B [SEP]
```

---

### BERT Fine-tuning

BERT는 출력 부분에 태스크별 레이어를 추가하는 방식으로 다양한 태스크에 적용된다.

#### (a) 단일 문장 분류 (Single Text Classification)
- [CLS] 출력 벡터 → Dense → Softmax → 클래스 예측
- 예: 감성 분석, 뉴스 카테고리 분류

#### (b) 문장 쌍 분류 (Text Pair Classification)
- 두 문장을 [SEP]로 구분하여 입력
- Segment Embedding으로 문장 A/B 구분
- 예: 자연어 추론(NLI) — Entailment / Contradiction / Neutral

#### (c) 태깅 (Tagging)
- 각 토큰의 출력 벡터 → Dense → 토큰별 분류
- 예: 품사 태깅(POS), 개체명 인식(NER)

#### (d) 질의 응답 (Question Answering)
- 질문과 본문을 [SEP]로 구분하여 입력
- 본문 내 정답의 **시작 위치(Start)** 와 **끝 위치(End)** 를 예측
- 예: SQuAD v1.1

```
[CLS] 질문 [SEP] 본문 [SEP]
```

---

## 3. BERT 기반 모델

### ALBERT (A Lite BERT)

**문제**: BERT 대형 모델의 메모리 부족, 긴 학습 시간, 모델 크기로 인한 성능 저하

**해결 방법 3가지:**

#### 1. Cross-layer Parameter Sharing
- Transformer 레이어 간 동일한 가중치 공유
- 효과: 모델 크기 대폭 감소

#### 2. Factorized Embedding Parameterization
- 큰 임베딩 행렬을 두 개의 작은 행렬로 분해
- Embedding 차원(E) < Hidden Size(H)로 설정
- BERT: V×H 행렬 → ALBERT: V×E + E×H 행렬
- 효과: 임베딩 파라미터 수 대폭 감소

#### 3. Sentence Order Prediction (SOP)
- 기존 NSP 대체: 단순한 NSP는 너무 쉬운 문제라 학습 효과가 낮음
- 실제 연속된 두 문장의 **순서가 맞는지** 판단
  - Positive: 원래 순서
  - Negative: 순서를 뒤집은 문장
- 효과: 문장 간 관계 학습 성능 향상

---

### RoBERTa (Robustly Optimized BERT Pretraining Approach)

**문제**: BERT는 학습이 충분하지 않다 (under-training)

**개선 방법 4가지:**

#### 1. Dynamic + Multi-sample Masking
| | BERT | RoBERTa |
|--|------|---------|
| 마스킹 방식 | 한 번 고정(Static) | 에폭마다 다른 마스킹(Dynamic) |
| 데이터 활용 | 동일 데이터 반복 | 동일 문장을 여러 복사본으로 다르게 마스킹 |
| 효과 | 다양성 부족 | 일반화 성능 향상 |

#### 2. NSP 제거
- NSP 없이도 성능 유지 또는 향상됨을 실험으로 확인
- MLM(Masked Language Model)에 집중

#### 3. 더 많은 데이터와 큰 배치 사용
| 항목 | BERT | RoBERTa |
|------|------|---------|
| 학습 데이터 | 약 16GB | 약 160GB (10배) |
| 데이터 구성 | BookCorpus + Wikipedia | + CC-News, OpenWebText, Stories |
| 미니배치 크기 | 256 | 8,000 |

#### 4. 바이트 단위 BPE (BBPE)
- 문자(character) 대신 바이트(byte) 단위로 토크나이징
- 한글, 영어, 특수문자 등 다양한 문자셋 처리 가능

---

### ELECTRA (Efficiently Learning an Encoder that Classifies Token Replacements Accurately)

**문제**: BERT MLM의 비효율성
- 전체 토큰의 15%만 학습에 사용
- [MASK] 토큰이 실제 사용 환경에서는 등장하지 않음 (pretrain-finetune mismatch)

**해결 방법: RTD (Replaced Token Detection)**

```
원문: I love NLP
변형: I enjoy NLP  ← Generator가 생성
판별: enjoy = replaced / 나머지 = original  ← Discriminator가 판별
```

| 구성 요소 | 역할 |
|-----------|------|
| **Generator** (소형 MLM) | 일부 토큰을 [MASK]로 바꾸고 적절한 단어로 대체 |
| **Discriminator** (ELECTRA 본체) | 각 토큰이 원래 토큰인지 대체된 토큰인지 분류 |

**효과:**
- **모든 토큰**이 학습에 기여 → 학습 효율 대폭 증가
- [MASK] 제거 → pretrain-finetune mismatch 감소
- 적은 자원으로도 BERT 이상의 성능 달성

---

## 모델 비교 요약

| 모델 | 핵심 아이디어 | 개선점 |
|------|--------------|--------|
| **BERT** | MLM + NSP, 양방향 Transformer Encoder | 기준 모델 |
| **ALBERT** | 파라미터 공유, 임베딩 분해, SOP | 경량화, 효율성 |
| **RoBERTa** | Dynamic masking, NSP 제거, 대용량 데이터 | 학습 최적화 |
| **ELECTRA** | RTD (Generator + Discriminator) | 학습 효율, 모든 토큰 활용 |
