# diffusion-cats

DDPM(Denoising Diffusion Probabilistic Model)을 PyTorch로 처음부터 직접 만들어 보는 학습 프로젝트.
목표: CIFAR-10 고양이 5000장으로 학습해 순수 노이즈에서 32×32 새 고양이 이미지를 생성.

## 파일
| 파일 | 설명 |
|---|---|
| `diffusion01.py` | 첫 버전. 영상 보며 직접 작성한 DDPM + U-Net (63.1M 파라미터). 버그 수정본 |
| `train01.py` | `diffusion01.py`용 학습 스크립트. CIFAR-10 전체 또는 임의 이미지 폴더, 체크포인트 이어학습 |
| `cat_diffusion.py` | 고양이 전용 단독 파일. 작은 U-Net(15.8M) + GroupNorm + EMA, `--gen`, `--check` 지원 |
| `cat_diffusion2.py` | v2. residual + self-attention U-Net(20.9M), 2단계 학습(동물 6종 사전학습 -> 고양이 미세조정) |
| `colab_diffusion.ipynb` | v2를 Google Colab(GPU)에서 돌리는 노트북. 체크포인트는 Google Drive에 저장, 끊겨도 이어학습 |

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
- **600에폭 결과** (`images/cat_compare_300_600.png`, 왼쪽 300 / 오른쪽 600): 털 질감과 귀, 몸 윤곽이 있는 고양이가 조금 늘었지만 눈에 띄는 큰 개선은 아님.
  loss는 0.031~0.033 그대로. 같은 설정으로 에폭만 늘리는 것은 수익이 작다고 판단 -> v2로 데이터/구조 변경
- 600에폭 암기 검사: 생성 -> 최근접 학습 이미지 거리 7.2~12.1, 평균 약 10.2 (기준 10.2). 여전히 학습 이미지를 외우지 않음

### 3. v2 (`cat_diffusion2.py`) - Colab T4 학습 결과
v1 고양이 결과가 300~600에폭에서도 선명해지지 않아(loss는 0.031~0.033에서 정체) 데이터와 구조를 바꿈.
- 구조: residual 블록 + 16x16/8x8/최저해상도 self-attention (v1에는 없었음. 전체 형태 인식 목적), SiLU, dropout 0.1. 20.9M 파라미터
- 데이터: 고양이 5000장만 쓰던 것을 CIFAR-10 동물 6종(새, 고양이, 사슴, 개, 개구리, 말) 3만 장으로 먼저 학습, 이후 고양이로 미세조정 (DDPM 논문에는 없는 방식, 직접 시도해 본 가설)
- 학습: lr warmup, gradient clipping, EMA warmup, `--amp`(CUDA fp16)

**실제 학습 (Google Colab 무료 T4)**
- 사전학습: 에폭당 약 130초. 계획은 40에폭이었지만 런타임이 끊겨 **25에폭**에서 멈춘 체크포인트를 사용 (loss 약 0.033)
- 미세조정: 에폭당 약 20~25초. 런타임이 한 번 더 끊겼지만 Drive 체크포인트로 이어서 **150에폭** 완료 (loss 0.028~0.032, 마지막 0.0301)
- 코드와 CIFAR 데이터, 체크포인트를 모두 Drive에 두면 끊겨도 마운트 후 같은 셀만 다시 실행하면 이어짐

**결과** (`images/cat_v2_gen64.png`): v1(600에폭)이 고양이 질감 덩어리였던 것에 비해, 얼굴, 눈, 귀, 털 무늬가 구분되는 고양이가 확실히 늘었다. 털색(줄무늬, 흰색, 갈색, 검정)과 자세, 배경도 다양함. 여전히 형태가 뭉개진 샘플이 섞여 있음 (32x32, 학습 데이터 5000장의 한계로 추정).
사전학습 단계가 얼마나 기여했는지는 사전학습 없는 v2와 따로 비교하지 않아 분리해서 말할 수 없음.

**암기 검사** (`images/cat_v2_check.png`, 위: 생성 / 아래: 가장 가까운 학습 고양이): 생성 16장 -> 최근접 학습 이미지 거리 7.5~12.5, 평균 약 10.2.
기준(처음 보는 test 고양이 -> 학습 이미지) 10.2와 같으므로 학습 이미지를 외우지 않고 새 이미지를 생성함 (v1과 동일한 결론).

**64장 전체 암기 검사** (`images/cat_v2_check64.png`, 2줄이 한 쌍: 위 생성 / 아래 최근접 학습 고양이): 저장된 `gen_64.png`의 64장을 CIFAR 고양이 5000장(train)과 픽셀 L2로 비교.
- 생성 -> 최근접 학습: 평균 10.39, 중앙값 10.35, 최소 6.01, 최대 15.70
- 기준(test 고양이 1000장 -> 학습): 평균 10.19, 중앙값 10.13, 최소 3.83, 최대 17.36
- 기준 최솟값(3.83)보다 가까운 생성 이미지 0장, 기준 하위 5%(6.71)보다 가까운 것 1장. 눈으로 봐도 같은 사진으로 보이는 쌍은 없고 털색, 배경색, 자세만 비슷함 -> 외운 게 아님
- 한계: 픽셀 거리라 좌우 반전이나 이동한 복사본은 못 잡음

![v2 64장 암기 검사](images/cat_v2_check64.png)

![v2 64장](images/cat_v2_gen64.png)
![v2 암기 검사](images/cat_v2_check.png)

```bash
python cat_diffusion2.py --stage pretrain --amp
python cat_diffusion2.py --stage finetune --amp
python cat_diffusion2.py --stage finetune --gen 64
python cat_diffusion2.py --stage finetune --check
```

### 4. v3 (`cat_diffusion3.py`) - 64x64 고양이 (Oxford-IIIT Pet)
CIFAR 32x32와 5000장이 병목이라고 판단해 해상도와 데이터를 바꿈.
- 데이터: Oxford-IIIT Pet 고양이 12품종 2371장 -> 정사각형 중앙 크롭 후 64x64 (`prep_pets.py`). train 2134 / 검증 237. 개 사진은 사용하지 않음
- 모델: v2와 같은 residual + attention U-Net을 `img=64`로 사용 (64/32/16/8 해상도, attention은 16x16과 8x8). 고양이 전용 단일 단계 학습
- 학습: 에폭당 33스텝, 600에폭 약 2만 스텝 (`colab_diffusion3.ipynb`, 코드/데이터/체크포인트 모두 Drive)
- 참고: 검증 고양이 중 학습 고양이와 거의 같은 사진(거리 0.21)이 있어 Pet 데이터에는 중복에 가까운 사진이 섞여 있음 -> 암기 검사 기준값을 볼 때 평균과 최솟값을 같이 봐야 함

```bash
python prep_pets.py --data-dir data/pets            # images.tar.gz + annotations.tar.gz 필요 (옥스퍼드 VGG 공식 배포처)
python cat_diffusion3.py --epochs 600 --amp
python cat_diffusion3.py --gen 64
python cat_diffusion3.py --check 64
```

## 배운 점
- 무조건부(unconditional) 모델이라 "무엇을 그려라" 지정 불가. 학습 데이터 분포에서 샘플링
- 한 장만 학습하면 그 그림을 외움. 여러 장을 봐야 새 이미지를 생성
- DDPM 논문의 CIFAR-10 모델은 10개 클래스 전체를 한 모델로 학습(클래스 구분 없는 무조건부). 고양이만은 LSUN Cat(256x256)에서 별도 모델
- diffusion loss는 일찍 평평해져도 샘플 품질은 계속 좋아질 수 있음
