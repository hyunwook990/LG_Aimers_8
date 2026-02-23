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

**내일 예정 02/20**
- calibration 샘플 만들어서 저장해서 사용 (진행해서 현재 로컬에 다운받음 submit.zip)
-  현재 보다 더 경량화 진행 ( W4A16 -> W3A16으로 진행할 예정) 
- W4A16 + IGNORE 정교화 진행 ( 내일 예정, 타겟 수정) 






