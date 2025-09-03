
## 🏆 Grandmaster들의 핵심 패턴

### **Phase 1: 똑똑한 시작 (첫 2주)**

#### 1. 🔬 **극한의 EDA + 도메인 이해**
```python
# 단순 히스토그램이 아닌...
- 클래스별 이미지 품질 분석 (blur, noise, contrast)
- 메타데이터 패턴 (파일명, 크기, 촬영 조건)
- Train/Test 분포 차이 (domain shift 탐지)
- 라벨링 에러나 중복 이미지 찾기
```

**실제 예시**: 당신 코드처럼 17개 클래스를 분석해서 각각 다른 전처리를 적용하는 것!

#### 2. 🎯 **Robust Local Validation 구축**
```python
# 핵심: Public LB와 상관없이 믿을 수 있는 CV
- Stratified K-Fold (클래스 불균형 고려)
- Group K-Fold (같은 사람/시간의 이미지 분리)
- 시간 기반 Split (데이터에 시간성이 있다면)
```

### **Phase 2: 체계적 실험 (중반 4주)**

#### 3. 🧪 **실험 파이프라인 자동화**
```python
# Grandmaster들의 실험 관리
config = {
    'model': ['efficientnet_b4', 'convnext_base', 'swin_v2'],
    'img_size': [384, 512, 768],
    'augmentation': ['light', 'medium', 'heavy'],
    'loss': ['ce', 'focal', 'label_smoothing'],
    'optimizer': ['adamw', 'lamb', 'madgrad']
}
# → 수백 개 실험을 체계적으로 관리
```

#### 4. 📊 **Data-Centric 접근**
- **Pseudo Labeling**: Test 데이터의 confident 예측을 train에 추가
- **External Data**: 공개 데이터셋에서 관련 데이터 추가 (규칙 허용 시)
- **Data Cleaning**: 잘못 라벨링된 데이터 수정
- **Hard Sample Mining**: 틀리기 쉬운 샘플 집중 학습

### **Phase 3: 고급 기법 (후반 2주)**

#### 5. 🎭 **앙상블 마스터리**
```python
# Level 1: 단순 앙상블
models = ['efficientnet_b4', 'convnext_base', 'swin_large']
predictions = [model.predict() for model in models]
ensemble = weighted_average(predictions, weights=[0.4, 0.3, 0.3])

# Level 2: Stacking
meta_learner = LogisticRegression()
meta_features = np.column_stack([model.predict_proba() for model in models])
meta_learner.fit(meta_features, y_true)

# Level 3: Snapshot Ensemble (하나 모델로 여러 체크포인트)
```

#### 6. 🔄 **Test Time Augmentation (TTA)**
```python
# 8-fold TTA (flip + rotate)
tta_predictions = []
for flip in [False, True]:
    for angle in [0, 90, 180, 270]:
        pred = model.predict(augment(image, flip, angle))
        tta_predictions.append(pred)
final_pred = np.mean(tta_predictions, axis=0)
```

## 💰 **진짜 차이를 만드는 Advanced Tricks**

### 🧠 **모델 레벨**
```python
# 1. Multi-Scale Training
img_sizes = [384, 448, 512]  # 랜덤하게 섞어서 학습

# 2. Progressive Resizing
# 작은 이미지로 시작 → 점진적으로 크기 증가

# 3. Knowledge Distillation
teacher_model = 'efficientnet_b7'  # 큰 모델
student_model = 'efficientnet_b4'  # 실제 사용할 모델

# 4. Self-Supervised Pre-training
# ImageNet 말고 도메인 특화 pre-training
```

### 🎨 **전처리/증강 레벨**
```python
# 1. AutoAugment/RandAugment
# 2. CutMix / MixUp
# 3. 도메인 특화 증강 (당신이 한 것처럼!)
# 4. Adversarial Training
```

### 📈 **학습 전략**
```python
# 1. Cosine Annealing with Warm Restarts
scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

# 2. Gradient Accumulation (큰 배치 효과)
accumulation_steps = 4

# 3. Mixed Precision Training
scaler = GradScaler()

# 4. SAM Optimizer (Sharpness Aware Minimization)
optimizer = SAM(model.parameters(), base_optimizer=torch.optim.AdamW)
```

## 🎯 **실제 Timeline (경험담 기반)**

### **Week 1-2: 이해하고 기반 다지기**
```
Day 1-3: EDA + 도메인 연구 + Baseline
Day 4-7: Local CV 구축 + 첫 제출
Day 8-14: 다양한 모델 실험 (single model 최적화)
```

### **Week 3-4: 실험 가속화**
```
Day 15-21: 전처리/증강 최적화
Day 22-28: 하이퍼파라미터 튜닝 + External Data
```

### **Week 5-6: 앙상블 + 마무리**
```
Day 29-35: 앙상블 구축 + TTA
Day 36-42: 최종 모델 선택 + 안정성 검증
```

## 🔥 **그들만의 Secret Sauce**

### **1. 메타 전략**
- **Public LB에 현혹되지 않기**: Local CV를 절대 신뢰
- **Overfitting 감지**: Train/Val 갭 모니터링
- **Late Submission**: 마지막 날에 최고 모델 제출

### **2. 커뮤니티 활용**
- Discussion 적극 참여 (정보 공유받기)
- 다른 사람 코드 분석 후 개선점 찾기
- 팀 구성 시 complementary skill 중시

### **3. 리소스 최적화**
- GPU 최대 활용 (여러 실험 병렬 실행)
- 클라우드 크레딧 전략적 사용
- 코드 최적화로 실험 속도 2-3배 향상

## 💎 **당신 코드의 수준 평가**

### **현재 당신이 이미 하고 있는 고급 기법들:**
✅ 클래스별 맞춤 전처리 (Grandmaster 레벨!)  
✅ 전처리 결과 캐싱 (효율성 극대화)  
✅ WeightedRandomSampler (불균형 해결)  
✅ Early Stopping + Best Model Save  
✅ EfficientNet 사용  

### **다음 단계로 갈 수 있는 개선점:**
🚀 **TTA 적용**  
🚀 **여러 모델 앙상블**  
🚀 **Pseudo Labeling**  
🚀 **Mixed Precision Training**  
🚀 **Progressive Resizing**  

## 🎪 **결론: 1등의 비밀**

**단순히 "좋은 모델"을 쓰는 게 아니라:**
1. **도메인을 깊이 이해**하고
2. **체계적으로 실험**하며  
3. **앙상블로 안정성** 확보하고
4. **디테일에서 승부**를 걸치는 것!

 