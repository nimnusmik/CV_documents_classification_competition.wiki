# 🔥 WandB 연동 완벽 가이드 - 단계별 구현

## 🎯 1단계: WandB 계정 설정 및 설치

### 1.1 WandB 계정 생성
```bash
# 1. https://wandb.ai/signup 에서 계정 생성
# 2. 팀 프로젝트 생성 (권장)
```

### 1.2 라이브러리 설치
```python
# 코랩/주피터 환경
!pip install wandb

# 로컬 환경
pip install wandb
```

### 1.3 API 키 설정
```python
import wandb

# 첫 로그인 (한 번만 실행)
wandb.login()
# 또는 API 키 직접 입력
# wandb.login(key="your-api-key-here")
```

---

## 🛠️ 2단계: 기본 WandB 코드 추가

### 2.1 Import 및 기본 설정 추가
```python
# 기존 import 뒤에 추가
import wandb
from datetime import datetime
import os

# 기존 SEED 설정 뒤에 추가
# WandB 설정
PROJECT_NAME = "document-classification-team"
ENTITY = "your-team-name"  # 팀명 또는 개인명
```

### 2.2 Config 설정 (하이퍼파라미터 정의 부분에 추가)
```python
# 기존 하이퍼파라미터 정의 뒤에 추가
config = {
    # Model config
    "model_name": model_name,
    "img_size": img_size,
    "num_classes": 17,
    
    # Training config  
    "lr": LR,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "num_workers": num_workers,
    
    # K-Fold config
    "n_folds": N_FOLDS,
    "seed": SEED,
    
    # Augmentation
    "mixup_alpha": 1.0,
    "cutmix_prob": 0.3,
    "label_smoothing": 0.2,
    
    # TTA config
    "tta_transforms": len(essential_tta_transforms),
    
    # Other
    "device": str(device),
    "architecture": "EfficientNet-B3",
}
```

---

## 📊 3단계: K-Fold CV에 WandB 연동

### 3.1 Main Run 초기화 (K-Fold 시작 전)
```python
# K-Fold 시작 전에 추가
# 메인 실험 run 초기화
main_run = wandb.init(
    project=PROJECT_NAME,
    entity=ENTITY,
    name=f"5fold-cv-{model_name}-{datetime.now().strftime('%m%d-%H%M')}",
    config=config,
    tags=["k-fold-cv", "ensemble", model_name, "baseline"],
    group="k-fold-experiment",
    job_type="cross-validation"
)

print(f"Starting {N_FOLDS}-Fold Cross Validation...")
print(f"WandB Run: {main_run.url}")
```

### 3.2 각 Fold에 Child Run 생성
```python
# K-Fold 루프 시작 부분을 다음과 같이 수정
for fold, (train_idx, val_idx) in enumerate(skf.split(train_df, train_df['target'])):
    print(f"\n{'='*50}")
    print(f"FOLD {fold + 1}/{N_FOLDS}")
    print(f"{'='*50}")
    
    # 🔥 각 fold별 child run 생성
    fold_run = wandb.init(
        project=PROJECT_NAME,
        entity=ENTITY,
        name=f"fold-{fold+1}-{model_name}",
        config=config,
        tags=["fold", f"fold-{fold+1}", model_name],
        group="k-fold-experiment",
        job_type=f"fold-{fold+1}",
        reinit=True  # 새로운 run 시작 허용
    )
    
    current_model = model_name
    
    # 데이터 분할 정보 로깅
    wandb.log({
        "fold": fold + 1,
        "train_samples": len(train_idx), 
        "val_samples": len(val_idx),
        "train_ratio": len(train_idx) / len(train_df),
        "val_ratio": len(val_idx) / len(train_df)
    })
```

### 3.3 학습 과정 로깅 (train_one_epoch 수정)
```python
# train_one_epoch 함수 수정 - 리턴 부분에 step 추가
def train_one_epoch(loader, model, optimizer, loss_fn, device, epoch=None):
    scaler = GradScaler()
    model.train()
    train_loss = 0
    preds_list = []
    targets_list = []

    pbar = tqdm(loader)
    batch_count = 0
    
    for image, targets in pbar:
        image = image.to(device)
        targets = targets.to(device)
        
        # Cutmix/Mixup 적용 (30% 확률)
        mixup_applied = False
        if random.random() < 0.3:
            mixed_x, y_a, y_b, lam = mixup_data(image, targets, alpha=1.0)
            with autocast(): preds = model(mixed_x)
            loss = lam * loss_fn(preds, y_a) + (1 - lam) * loss_fn(preds, y_b)
            mixup_applied = True
        else:
            with autocast(): preds = model(image)
            loss = loss_fn(preds, targets)

        model.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()
        preds_list.extend(preds.argmax(dim=1).detach().cpu().numpy())
        targets_list.extend(targets.detach().cpu().numpy())

        # 🔥 배치별 상세 로깅 (선택적)
        if batch_count % 50 == 0:  # 50 배치마다 로깅
            wandb.log({
                f"train/batch_loss": loss.item(),
                f"train/mixup_applied": mixup_applied,
                f"train/step": epoch * len(loader) + batch_count if epoch else batch_count
            })
        
        batch_count += 1
        pbar.set_description(f"Loss: {loss.item():.4f}")

    train_loss /= len(loader)
    train_acc = accuracy_score(targets_list, preds_list)
    train_f1 = f1_score(targets_list, preds_list, average='macro')

    ret = {
        "train_loss": train_loss,
        "train_acc": train_acc,
        "train_f1": train_f1,
    }

    return ret
```

### 3.4 Validation 로깅 (validate_one_epoch 수정)
```python
# validate_one_epoch 함수에도 클래스별 성능 추가
def validate_one_epoch(loader, model, loss_fn, device, epoch=None, log_confusion=False):
    model.eval()
    val_loss = 0
    preds_list = []
    targets_list = []
    
    with torch.no_grad():
        pbar = tqdm(loader, desc="Validating")
        for image, targets in pbar:
            image = image.to(device)
            targets = targets.to(device)
            
            preds = model(image)
            loss = loss_fn(preds, targets)
            
            val_loss += loss.item()
            preds_list.extend(preds.argmax(dim=1).detach().cpu().numpy())
            targets_list.extend(targets.detach().cpu().numpy())
            
            pbar.set_description(f"Val Loss: {loss.item():.4f}")
    
    val_loss /= len(loader)
    val_acc = accuracy_score(targets_list, preds_list)
    val_f1 = f1_score(targets_list, preds_list, average='macro')
    
    # 🔥 Confusion Matrix 로깅 (마지막 epoch에만)
    if log_confusion:
        cm = confusion_matrix(targets_list, preds_list)
        wandb.log({
            "confusion_matrix": wandb.plot.confusion_matrix(
                probs=None,
                y_true=targets_list,
                preds=preds_list,
                class_names=[str(i) for i in range(17)]
            )
        })
        
        # 클래스별 F1 스코어
        class_f1 = f1_score(targets_list, preds_list, average=None)
        for i, f1_score_class in enumerate(class_f1):
            wandb.log({f"class_{i}_f1": f1_score_class})
    
    ret = {
        "val_loss": val_loss,
        "val_acc": val_acc,  
        "val_f1": val_f1,
    }
    
    return ret
```

---

## 🎯 4단계: 학습 루프에 로깅 추가

### 4.1 에폭별 로깅 (각 fold 학습 루프 수정)
```python
# 각 fold 학습 루프를 다음과 같이 수정
for epoch in range(EPOCHS):
    # Training
    train_ret = train_one_epoch(trn_loader, model, optimizer, loss_fn, device, epoch)
    
    # Validation  
    val_ret = validate_one_epoch(
        val_loader, model, loss_fn, device, epoch,
        log_confusion=(epoch == EPOCHS-1)  # 마지막 epoch에만 confusion matrix
    )
    
    # Learning rate 로깅
    current_lr = optimizer.param_groups[0]['lr']
    
    # 🔥 WandB에 metrics 로깅
    wandb.log({
        "epoch": epoch + 1,
        "train/loss": train_ret['train_loss'],
        "train/accuracy": train_ret['train_acc'], 
        "train/f1": train_ret['train_f1'],
        "val/loss": val_ret['val_loss'],
        "val/accuracy": val_ret['val_acc'],
        "val/f1": val_ret['val_f1'],
        "learning_rate": current_lr,
        "fold": fold + 1
    })
    
    # Scheduler step
    scheduler.step()
    
    print(f"Epoch {epoch+1:2d} | "
          f"Train Loss: {train_ret['train_loss']:.4f} | "
          f"Train F1: {train_ret['train_f1']:.4f} | "
          f"Val Loss: {val_ret['val_loss']:.4f} | "
          f"Val F1: {val_ret['val_f1']:.4f}")
    
    # 최고 성능 모델 저장
    if val_ret['val_f1'] > best_val_f1:
        best_val_f1 = val_ret['val_f1']
        best_model = copy.deepcopy(model.state_dict())
        
        # 🔥 최고 성능 모델 아티팩트로 저장
        torch.save(best_model, f'best_model_fold_{fold+1}.pth')
        wandb.save(f'best_model_fold_{fold+1}.pth')
```

### 4.2 Fold 완료 후 정리
```python
# 각 fold 완료 후 (fold_results.append 뒤에 추가)
fold_results.append({
    'fold': fold + 1,
    'best_val_f1': best_val_f1,
    'train_samples': len(trn_dataset),
    'val_samples': len(val_dataset)
})

fold_models.append(best_model)

# 🔥 Fold 요약 로깅
wandb.log({
    f"fold_{fold+1}/best_val_f1": best_val_f1,
    f"fold_{fold+1}/final_train_f1": train_ret['train_f1'],
    f"fold_{fold+1}/train_samples": len(trn_dataset),
    f"fold_{fold+1}/val_samples": len(val_dataset)
})

print(f"Fold {fold + 1} Best Validation F1: {best_val_f1:.4f}")

# 🔥 Fold run 종료
wandb.finish()
```

---

## 📈 5단계: Cross-Validation 결과 요약

### 5.1 전체 CV 결과 로깅
```python
# K-Fold 결과 요약 부분을 다음과 같이 수정
print(f"\n{'='*60}")
print("K-FOLD CROSS VALIDATION RESULTS") 
print(f"{'='*60}")

val_f1_scores = [result['best_val_f1'] for result in fold_results]
mean_f1 = np.mean(val_f1_scores)
std_f1 = np.std(val_f1_scores)

# 🔥 CV 요약 테이블 생성
fold_table = wandb.Table(columns=["Fold", "Best_Val_F1", "Train_Samples", "Val_Samples"])
for result in fold_results:
    fold_table.add_data(
        result['fold'], 
        result['best_val_f1'], 
        result['train_samples'], 
        result['val_samples']
    )

# 🔥 메인 run에 최종 결과 로깅
main_run.log({
    "cv_results/mean_f1": mean_f1,
    "cv_results/std_f1": std_f1,
    "cv_results/best_fold_f1": max(val_f1_scores),
    "cv_results/worst_fold_f1": min(val_f1_scores),
    "cv_results/fold_results_table": fold_table,
    "cv_results/n_folds": N_FOLDS
})

# Fold별 성능 바차트 생성
fold_performance_data = [[f"Fold {i+1}", score] for i, score in enumerate(val_f1_scores)]
main_run.log({
    "cv_results/fold_performance_chart": wandb.plot.bar(
        wandb.Table(data=fold_performance_data, columns=["Fold", "F1_Score"]),
        "Fold", "F1_Score", 
        title="K-Fold Cross Validation Performance"
    )
})

for result in fold_results:
    print(f"Fold {result['fold']}: {result['best_val_f1']:.4f}")

print(f"\nMean CV F1: {mean_f1:.4f} ± {std_f1:.4f}")
print(f"Best single fold: {max(val_f1_scores):.4f}")
```

---

## 🎯 6단계: TTA 및 앙상블 추론 로깅

### 6.1 TTA 추론 로깅
```python
# 앙상블 TTA 함수 수정
def ensemble_tta_inference_with_logging(models, loader, transforms, confidence_threshold=0.9):
    """5-Fold 모델 앙상블 + TTA 추론 with WandB 로깅"""
    all_predictions = []
    all_confidences = []
    
    # 🔥 TTA 진행상황 로깅을 위한 테이블
    tta_progress = wandb.Table(columns=["Batch", "Avg_Confidence", "Low_Conf_Count"])
    
    for batch_idx, (images_list, _) in enumerate(tqdm(loader, desc="Ensemble TTA")):
        batch_size = images_list[0].size(0)
        ensemble_probs = torch.zeros(batch_size, 17).to(device)
        
        # 각 fold 모델별 예측
        for model_idx, model in enumerate(models):
            with torch.no_grad():
                # 각 TTA 변형별 예측
                for tta_idx, images in enumerate(images_list):
                    images = images.to(device)
                    preds = model(images)
                    probs = torch.softmax(preds, dim=1)
                    ensemble_probs += probs / (len(models) * len(images_list))
        
        # 신뢰도 계산
        max_probs = torch.max(ensemble_probs, dim=1)[0]
        batch_confidences = max_probs.cpu().numpy()
        all_confidences.extend(batch_confidences)
        
        final_preds = torch.argmax(ensemble_probs, dim=1)
        all_predictions.extend(final_preds.cpu().numpy())
        
        # 🔥 배치별 신뢰도 로깅 (10배치마다)
        if batch_idx % 10 == 0:
            avg_confidence = np.mean(batch_confidences)
            low_conf_count = np.sum(batch_confidences < confidence_threshold)
            
            tta_progress.add_data(batch_idx, avg_confidence, low_conf_count)
            
            wandb.log({
                "tta/batch": batch_idx,
                "tta/avg_confidence": avg_confidence,
                "tta/low_confidence_count": low_conf_count,
            })
    
    # 🔥 TTA 최종 결과 로깅
    final_avg_confidence = np.mean(all_confidences)
    confidence_std = np.std(all_confidences)
    
    wandb.log({
        "tta/final_avg_confidence": final_avg_confidence,
        "tta/confidence_std": confidence_std,
        "tta/total_predictions": len(all_predictions),
        "tta/confidence_histogram": wandb.Histogram(all_confidences),
        "tta/progress_table": tta_progress
    })
    
    return all_predictions, all_confidences

# 앙상블 TTA 실행 (기존 코드 대체)
print("Starting Ensemble TTA inference...")
tta_predictions, confidences = ensemble_tta_inference_with_logging(
    models=ensemble_models, 
    loader=tta_loader, 
    transforms=essential_tta_transforms,
    confidence_threshold=0.9
)
```

### 6.2 최종 결과 저장 및 로깅
```python
# TTA 결과 저장 (기존 코드 유지하되 로깅 추가)
tta_pred_df = pd.DataFrame(tta_dataset.df, columns=['ID', 'target'])
tta_pred_df['target'] = tta_predictions

sample_submission_df = pd.read_csv("../data/sample_submission.csv")
assert (sample_submission_df['ID'] == tta_pred_df['ID']).all()

# 🔥 예측 분포 분석
pred_distribution = tta_pred_df['target'].value_counts().sort_index()
pred_table = wandb.Table(columns=["Class", "Count", "Percentage"])
for class_id in range(17):
    count = pred_distribution.get(class_id, 0)
    percentage = count / len(tta_pred_df) * 100
    pred_table.add_data(class_id, count, percentage)

# 🔥 최종 결과 로깅
main_run.log({
    "final_results/total_predictions": len(tta_predictions),
    "final_results/unique_classes_predicted": len(np.unique(tta_predictions)),
    "final_results/prediction_distribution": pred_table,
    "final_results/avg_confidence": np.mean(confidences),
    "final_results/confidence_distribution": wandb.Histogram(confidences)
})

# 결과 저장
tta_pred_df.to_csv("../output/choice.csv", index=False)
wandb.save("../output/choice.csv")  # 🔥 결과 파일도 아티팩트로 저장

print("TTA predictions saved to '../output/choice.csv'")
print("TTA Prediction sample:")
print(tta_pred_df.head())

# 🔥 메인 run 종료
main_run.finish()
```

---

## ✨ 7단계: 팀원용 간단 버전

### 7.1 팀원용 설정 파일 (config.py)
```python
# config.py - 팀원들이 쉽게 설정할 수 있도록
import os

# WandB 설정
WANDB_CONFIG = {
    "project": "document-classification-team",
    "entity": "your-team-name",  # 팀명으로 변경
    "enabled": True,  # False로 하면 wandb 비활성화
    "mode": "online",  # "offline"으로 하면 로컬에만 저장
}

# 실험 설정
EXPERIMENT_CONFIG = {
    "name_prefix": "exp",  # 실험명 접두사
    "tags": ["baseline", "efficientnet"],  # 기본 태그
    "notes": "",  # 실험 설명
}

def get_wandb_config(user_name="unknown", experiment_type="baseline"):
    """팀원별 wandb config 생성"""
    return {
        **WANDB_CONFIG,
        "name": f"{user_name}-{experiment_type}-{datetime.now().strftime('%m%d-%H%M')}",
        "tags": EXPERIMENT_CONFIG["tags"] + [user_name, experiment_type],
        "notes": EXPERIMENT_CONFIG["notes"]
    }
```

### 7.2 간단 로깅 함수
```python
# utils.py - 간단한 로깅 유틸리티
import wandb

def log_metrics(metrics_dict, step=None, prefix=""):
    """간단한 메트릭 로깅 함수"""
    if wandb.run is not None:
        log_dict = {}
        for key, value in metrics_dict.items():
            log_key = f"{prefix}/{key}" if prefix else key
            log_dict[log_key] = value
        
        if step is not None:
            log_dict["step"] = step
        
        wandb.log(log_dict)

def save_model(model, filename, metadata=None):
    """모델 저장 및 wandb 업로드"""
    torch.save(model.state_dict(), filename)
    if wandb.run is not None:
        wandb.save(filename, metadata=metadata)

def log_confusion_matrix(y_true, y_pred, class_names=None):
    """Confusion matrix 로깅"""
    if wandb.run is not None:
        if class_names is None:
            class_names = [str(i) for i in range(len(np.unique(y_true)))]
        
        wandb.log({
            "confusion_matrix": wandb.plot.confusion_matrix(
                probs=None,
                y_true=y_true,
                preds=y_pred, 
                class_names=class_names
            )
        })
```

---

## 🔧 추가 팁

### GPU 메모리 모니터링
```python
# GPU 사용량 로깅 (선택적)
if torch.cuda.is_available():
    gpu_memory = torch.cuda.get_device_properties(0).total_memory
    gpu_memory_used = torch.cuda.memory_allocated(0)
    
    wandb.log({
        "system/gpu_memory_total_gb": gpu_memory / 1e9,
        "system/gpu_memory_used_gb": gpu_memory_used / 1e9,
        "system/gpu_utilization": gpu_memory_used / gpu_memory * 100
    })
```

### 실험 비교를 위한 태그 전략
```python
# 태그 사용 예시
tags = [
    "efficientnet-b3",  # 모델명
    "384px",           # 이미지 크기  
    "5fold",           # CV 방법
    "tta-5x",          # TTA 설정
    "baseline",        # 실험 타입
    "team-leader",     # 담당자
    f"lr-{LR}",        # 학습률
]
```
