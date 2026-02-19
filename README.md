**IGNORE**
- 첫 블록 + 마지막 블록만 보호 -> 성능 향상
- 첫블록 + 마지막 블록 + 마지막 -1 보호 -> 성능 하락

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



