# diffusion-cats

DDPM(Denoising Diffusion Probabilistic Model)을 PyTorch로 처음부터 직접 만들어 보는 학습 프로젝트.
목표: CIFAR-10 고양이 5000장으로 학습해 순수 노이즈에서 32×32 새 고양이 이미지를 생성.

## 파일
| 파일 | 설명 |
|---|---|
| `diffusion01.py` | 첫 버전. 영상 보며 직접 작성한 DDPM + U-Net (63.1M 파라미터). 버그 수정본 |
| `train01.py` | `diffusion01.py`용 학습 스크립트. CIFAR-10 전체 또는 임의 이미지 폴더, 체크포인트 이어학습 |
| `cat_diffusion.py` | 고양이 전용 단독 파일. 작은 U-Net(15.8M) + GroupNorm + EMA, `--gen`, `--check` 지원 |

## 사용법
```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt

python cat_diffusion.py --epochs 300     # 학습 (같은 명령 재실행 = 이어서 학습)
python cat_diffusion.py --gen 64         # 64장 생성 -> runs/cat/gen_64.png
python cat_diffusion.py --check          # 생성 이미지 vs 가장 가까운 학습 고양이 (암기 여부 확인)
```
Apple Silicon(mps) / CUDA / CPU 자동 선택.

## 기록
### 1. `diffusion01.py` 수정 (실행 불가 -> 실행 가능)
- `Block`에 `conv2`, `bnorm1/2`, `relu` 누락, `rele` 오타
- `sample()`: `device` 미정의, `return`/`model.train()`이 for 루프 안에 있어 1스텝만 실행
- 학습 루프 없음 -> `train01.py` 추가
- 파라미터 수 63.1M (가장 깊은 512->1024 블록이 31.2M, 전체의 약 절반 + 대응 up 블록 16.1M)
- 속도(M-series mps, CIFAR-10 전체): 에폭(781스텝) 약 4.5분, 스텝당 약 0.34초, 샘플 16장 약 24초
- 200스텝 학습 결과: 색 얼룩 (정상, loss 0.21 -> 0.066)

### 2. `cat_diffusion.py` (고양이 5000장)
- 채널 (64,128,256,512), 15.8M 파라미터. 5000장에 63M은 과하다고 판단해 축소
- BatchNorm -> GroupNorm, EMA(0.999) 추가, 시간 단계 0~999 통일
- 에폭 78스텝, 에폭당 약 15초, 샘플 16장 약 12초
- 학습 진행 (loss는 0.033 근처에서 일찍 평평해져 품질 지표로 부적합):
  - ep50: 과포화 색 얼룩 / ep150: 털 질감 + 귀/눈 보이는 고양이 일부 / ep300: 다양한 배경과 털색
- **300에폭 결과** (`images/cat_gen64_ep300.png`): 절반 정도는 윤곽이 보이는 고양이, 나머지는 고양이 질감의 덩어리. 얼굴 세부는 거의 없음
- **암기 검사** (`--check`): 생성 이미지 -> 최근접 학습 이미지 픽셀 L2 거리 평균 약 10.5,
  기준(처음 보는 test 고양이 -> 학습 이미지) 10.2. 비슷하므로 학습 이미지를 외우지 않고 새 이미지를 생성
- 300에폭 이후 600에폭까지 이어서 학습 중 (결과는 아래에 추가 예정)

## 배운 점
- 무조건부(unconditional) 모델이라 "무엇을 그려라" 지정 불가. 학습 데이터 분포에서 샘플링
- 한 장만 학습하면 그 그림을 외움. 여러 장을 봐야 새 이미지를 생성
- diffusion loss는 일찍 평평해져도 샘플 품질은 계속 좋아질 수 있음
