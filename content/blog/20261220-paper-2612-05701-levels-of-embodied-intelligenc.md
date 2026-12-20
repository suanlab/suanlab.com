---
provenance:
  method: ai-assisted
  generatedAt: "2026-12-20T12:48:38+00:00"
  review:
    status: pending
  source:
    kind: arxiv
    identifier: "2612.05701"
    url: "https://arxiv.org/abs/2612.05701"
    title: "Levels of Embodied Intelligence: A Vision and Roadmap toward Self-Evolving Robots"
    authors:
      - "Shiyu Huang"
      - "Junjie He"
      - "Lianrui Fan"
      - "Qize Yu"
      - "Zetian Song"
      - "Wenxuan Song"
      - "Ieng Hou U"
      - "Peiyan Li"
      - "Yifan Xie"
      - "Jinkun Liu"
      - "Wen-Tse Chen"
      - "Ji Xie"
      - "Yue Chen"
      - "Yuran Wang"
      - "Kaixuan Wang"
      - "Hongming Chen"
      - "Jiadi You"
      - "Yiming Qin"
      - "Bowen Ping"
      - "Qiao Sun"
      - "Weijie Wang"
      - "Wenbo Zhang"
      - "Feng Chen"
      - "Akide Liu"
      - "Biao Wu"
      - "Haoxiao Wang"
      - "Chenyangguang Zhang"
      - "Feng Tian"
      - "Huichi Zhou"
      - "Yuxuan Huang"
      - "Lihui Niu"
      - "Jiangyou Zhu"
      - "Junjia Xu"
      - "Shuai Chen"
      - "Hanwu Liu"
      - "Jiaqi Zhang"
      - "Zeyu Zhang"
      - "Chang Liu"
      - "Zexi Li"
      - "Yifei Sun"
      - "Zizhe Xu"
      - "Jie Hu"
      - "Donny Y. Chen"
      - "Jiawang Bian"
      - "Chenjia Bai"
      - "Mengdi Xu"
      - "Yan Huang"
      - "Bin Fang"
      - "Yao Mu"
      - "Zhongyu Li"
      - "Xinhu Zheng"
      - "Haoang Li"
      - "Hongsheng Li"
      - "Jeff Schneider"
      - "Wenbo Ding"
      - "Ping Luo"
      - "Baoqiu Cui"
    sha256: 7b1d93df48e31b8c8020a40ed1bcbcece0f47b92a81f66219fe7cb3d3fff746e
title: "[논문 리뷰] Levels of Embodied Intelligence: A Vision and Roadmap toward Self-Evolving Robots"
subtitle: "배달 로봇이 어제보다 나아졌다는 사실을 어떻게 확인할까"
date: "2026-12-20"
excerpt: "로봇이 처음 보는 일을 잘하는 능력과 일하면서 배운 것을 오래 유지하는 능력은 다릅니다. LoEI는 제어 규칙을 실행하는 단계부터 학습 절차 자체를 개선하는 단계까지 구분하고, 현장에서 그 차이를 측정하는 방법을 제안합니다."
category: Paper Review
tags:
  - "Paper Review"
  - "cs.RO"
  - "cs.AI"
  - "로봇공학"
  - "지속 학습"
thumbnail: /assets/images/blog/20261220-paper-2612-05701-levels-of-embodied-intelligenc.jpg
---
# [논문 리뷰] Levels of Embodied Intelligence: A Vision and Roadmap toward Self-Evolving Robots

## TL;DR

로봇이 처음 보는 일을 잘하는 능력과 일하면서 배운 것을 오래 유지하는 능력은 다릅니다. LoEI는 제어 규칙을 실행하는 단계부터 학습 절차 자체를 개선하는 단계까지 구분하고, 현장에서 그 차이를 측정하는 방법을 제안합니다.

## 연구 배경

배달 로봇이 오늘 처음으로 유리문을 통과했습니다. 처음부터 다양한 문을 인식하는 모델이었을까요? 어제 실패한 뒤 우회 동작을 기억했을까요? 관제 담당자가 잠시 원격조종했을 수도 있습니다. 성공 영상 한 편으로는 세 경우를 가리기 어렵습니다.

## 제안하는 여섯 단계

| 단계 | 확인할 능력 |
|---|---|
| L0 | 미리 작성한 제어 규칙을 실행한다 |
| L1 | 학습된 특정 작업용 정책을 쓴다 |
| L2 | 보유한 능력으로 새로운 상황까지 처리한다 |
| L3 | 운용 중 얻은 개선을 다음에도 유지한다 |
| L4 | 스스로 학습을 시작하고 이전 기술도 보존한다 |
| L5 | 학습하는 방법 자체를 개선한다 |

가중치를 고정해도 새로 저장한 동작이나 장기 기억이 다음 작업을 바꿀 수 있습니다. 저자들은 어느 부분이 갱신됐는지와 수행 가능한 작업의 폭을 함께 기록하자고 제안합니다.

## 평가 예제

유리문을 연습한 로봇의 경험 저장소를 복제합니다. 한 조건에서는 새 기억을 유지하고 다른 조건에서는 연습 전 상태를 사용합니다. 연습에 쓰지 않은 출입구에서 같은 시간과 도움을 제공하고 성공률을 비교합니다. 다음 주에는 같은 시험에 예전부터 잘하던 경사로 배달도 넣어 보존 여부를 측정합니다.

## 공개 근거와 한계

연구진이 선정한 24개 시스템의 공개 자료 중 지속적인 자율 개선에 필요한 조건을 모두 입증한 사례는 없었습니다. 실물 운용 기간이 짧거나 비교 조건이 빠진 경우가 많았습니다. 공개 자료로 판단할 수 있는 범위에 관한 결과입니다. 로봇을 다시 출발점에 놓고 고장을 복구한 사람의 시간까지 기록해야 자율성에 드는 비용도 드러납니다.

## 참고 자료

- Shiyu Huang 외 56인 (2026). [Levels of Embodied Intelligence: A Vision and Roadmap toward Self-Evolving Robots](https://arxiv.org/abs/2612.05701). arXiv:2612.05701.
- [리뷰에 사용한 원문 PDF · 2612.05701v2 · 그림 1의 여섯 단계](https://arxiv.org/pdf/2612.05701v2#page=1)
