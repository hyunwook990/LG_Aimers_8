# 정현욱 branch
### baseline
- ```NUM_CALIBRATION_SAMPLES = 256```
- ```MAX_SEQUENCE_LENGTH = 512```
- score: 0.58713
- 위의 변수들을 늘리는건 성능이 오히려 하락

### 윤진 코드 수정
- score: 0.5040033892
- ```float16```으로 양자화를 진행하지 않았던 레이어들을 ```8bit```로 양자화 진행 (lm_head는 양자화 진행하지 않음)
- 오히려 점수 하락 -> 경량화는 성능 하락하는 듯함...

### 진행 예정 사항
- ```pruning``` 진행 후, 학습 진행
- 최고 성능 코드에서 추가학습 진행
- 학습 데이터셋은 강의자료에서 나온 ```GSM8k, GSM8k-refined, 일반QA```로 진행, 가능하다면 ```Curriculum Learning```으로 진행