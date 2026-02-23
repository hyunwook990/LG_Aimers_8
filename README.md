**IGNORE**
- 첫 블록 + 마지막 블록만 보호 -> 성능 향상
- 첫블록 + 마지막 블록 + 마지막 -1 보호 -> 성능 하락
- 첫 2개 블록 + 마지막 2개 블록을 추가예정--> 오히려 첫번째 case보다 성능 하락

**하이퍼파라미터 (성능 가장 좋음)**
- DAMPENING_FRAC = 0.02
- BLOCK_SIZE = 128
- MAX_SEQUENCE_LENGTH = 768
- CALIB = 19

**GPTQ 양자화**
- damp=0.2
- block=128

**calibration 데이터**
- 0.594: take(half)로 96개만 가져옴
- MANTA-1M:EXAONE 계열 학습용 데이터셋
- WikiText-2:위키 기반 일반 텍스트

- seed=42 일때가 가장 최고 성능 (7로 했을때 오히려 점수 하락 0.5788585387)

**결과 도출**
- seed=42 가 최적의 샘플셋조합
- NUM_CALIBRATION_SAMPLES=192

**실험 예정**
- 1) MAX_SEQUENCE_LENGTH = 640 으로 바꾸기(지금 최고 점수 나온 코드에) --> 윤진 진행완료 24일 올릴 예정) 
  2) MAX_SEQUENCE_LENGTH: 512 으로 바꾸기(지금 최고 점수 나온 코드에)
  3) MAX_SEQUENCE_LENGTH=640 & NUM_CALIBRATION_SAMPLES: 160 으로 바꾸기(지금 최고 점수 나온 코드에)
  4) SEED in [21, 33, 42, 77, 101, 202, 303, 404, 777] 으로 바꿔서 해보기 (시간 소요들지만 가장 가능성이 높아 보임 -> 이것도 역시 지금 최고 점수 나온 코드에)





