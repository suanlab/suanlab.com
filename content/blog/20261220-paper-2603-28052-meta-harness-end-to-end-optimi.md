---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2603.28052"
    url: "https://arxiv.org/abs/2603.28052"
    title: "Meta-Harness: End-to-End Optimization of Model Harnesses"
    authors:
      - "Yoonho Lee"
      - "Roshen Nair"
      - "Qizheng Zhang"
      - "Kangwook Lee"
      - "Omar Khattab"
      - "Chelsea Finn"
    sha256: 7d9b90f53a9f4801a090f1a4acb843340cde81e4f865f97d53fff2a6a570eb73
title: "[논문 리뷰] Meta-Harness: End-to-End Optimization of Model Harnesses"
subtitle: "실패 기록을 다시 읽고 에이전트의 실행 코드를 고치는 Meta-Harness"
date: "2026-12-20"
excerpt: "Meta-Harness는 언어 모델에 보여 줄 자료를 고르는 코드를 탐색합니다. 후보별 소스와 실행 기록을 남겨 다음 제안자가 실패 원인을 직접 찾아볼 수 있게 한 점이 특징입니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.AI"
  - "AI 에이전트"
  - "검색 증강"
thumbnail: /assets/images/blog/20261220-paper-2603-28052-meta-harness-end-to-end-optimi.jpg
---
# [논문 리뷰] Meta-Harness: End-to-End Optimization of Model Harnesses

## TL;DR

Meta-Harness는 언어 모델에 보여 줄 자료를 고르는 코드를 탐색합니다. 후보별 소스와 실행 기록을 남겨 다음 제안자가 실패 원인을 직접 찾아볼 수 있게 한 점이 특징입니다.

## 연구 배경

고객 문의를 자동으로 분류하는 시스템을 떠올려 봅시다. “환불 신청 취소”를 일반 환불로 잘못 분류했다면 먼저 원인을 찾아야 합니다. 관련 예시를 검색하지 못했을 수도 있고, 검색에는 성공했지만 길이 제한 때문에 예시가 잘렸을 수도 있습니다. 평균 정확도만 보면 두 상황은 똑같은 오답입니다.

## 제안 방법론

모델 주변에서 무엇을 저장하고 검색하며 어떤 순서로 보여 줄지 결정하는 프로그램을 **하네스**라고 부릅니다. Meta-Harness는 이 프로그램을 수정하는 바깥쪽 반복 절차를 둡니다.

1. 후보 코드를 평가하고 점수와 실행 과정을 파일에 보관합니다.
2. 제안 에이전트가 이전 후보들 중 필요한 기록을 골라 읽습니다.
3. 새 코드를 작성하고 같은 기준으로 평가해 이력을 늘립니다.

앞의 사례에서 검색 결과에는 정답 예시가 있는데 최종 입력에서만 사라졌다면, 다음 후보는 문맥을 자르는 순서를 바꿔 볼 수 있습니다.

## 실험 결과 분석

온라인 텍스트 분류에서 저자들은 ACE 대비 점수가 7.7점 높고 문맥 토큰 사용량은 약 4분의 1이라고 보고했습니다. 수학 검색 실험에서는 탐색으로 얻은 하네스 하나를 탐색에 쓰지 않은 모델 다섯 개에 적용했습니다. 국제수학올림피아드 수준의 200문제에서 평균 정확도는 4.7%포인트 올랐습니다.

## 비판적 평가와 적용

운영 중 입력 토큰을 줄이는 효과와 좋은 코드를 찾기 위해 미리 지불한 탐색 비용을 구분해야 합니다. 탐색에 100만 토큰을 쓰고 요청마다 500토큰을 아낀다고 가정하면 같은 단가에서 약 2,000건을 처리해야 비용을 회수합니다. 실제 도입을 검토할 때는 평가에 반복 사용한 문제와 마지막에 딱 한 번 풀어 볼 문제도 분리해야 합니다.

## 참고 자료

- Yoonho Lee 외 5인 (2026). [Meta-Harness: End-to-End Optimization of Model Harnesses](https://arxiv.org/abs/2603.28052). arXiv:2603.28052.
- [리뷰에 사용한 원문 PDF · 2603.28052v1 · 과제별 비교 결과](https://arxiv.org/pdf/2603.28052v1#page=3)
