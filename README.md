# 김수민 제출내역
- 20260216 | lgaimers8_baseline.ipynb | 0.58462
  - Linear만 W4A16 양자화, embed_tokens, lm_head는 제외
 - 20260218 | quant_2.py | 제출 오류
   - W4A16 FP16, TARGETS=["Linear"], IGNORE=["embed_tokens", "lm_head", "q_proj", "k_proj"]
   - qkv는 같은 비트여야 되는데 qk는 16비트로 유지, v는 4비트로 양자화해서 제출 오류 남
 - 20260219 | quant_3.py | 0.4790385025
   - W4A16 FP16, TARGETS=["Linear"], IGNORE=["embed_tokens", "lm_head", "q_proj", "k_proj", 'v_proj", last 10 layers (20~29) MLP gate/up]
 - 20260222 | quant_4.py | 제출 오료(time over)
   - calibration data: manta-1M + wikiText-2, fp8 후 lora
