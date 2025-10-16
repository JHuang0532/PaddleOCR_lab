# PP-OCRv5 Server 蒸餾訓練指南

## 📋 概述

本專案提供了兩個 PP-OCRv5 Server 模型的知識蒸餾設定檔，實現「Server 蒸餾 Server」的訓練策略。透過讓已訓練好的強力 Server 模型作為老師，指導一個相同架構的新 Server 模型學習，以達到更穩定的訓練效果和更好的泛化能力。

## 📁 檔案結構

```
configs/
├── det/
│   └── PP-OCRv5/
│       ├── PP-OCRv5_server_det_distillation.yml    # Server檢測模型蒸餾設定
│       └── PP-OCRv5_mobile_det_distillation.yml    # Mobile檢測模型蒸餾設定
└── rec/
    └── PP-OCRv5/
        ├── PP-OCRv5_server_rec_distillation.yml    # Server識別模型蒸餾設定
        └── PP-OCRv5_mobile_rec_distillation.yml    # Mobile識別模型蒸餾設定
```

## 🔧 核心參數說明

### Server 版本蒸餾 (Server → Server)

#### **檢測模型蒸餾 (`PP-OCRv5_server_det_distillation.yml`)**

##### **架構設定**
- **老師模型**: PP-OCRv5 Server 檢測模型 (PPHGNetV2_B4 + LKPAN + PFHeadLocal)
- **學生模型**: 相同的 PP-OCRv5 Server 架構
- **凍結設定**: `Teacher.freeze_params: true`, `Student.freeze_params: false`

##### **損失函數配置**
```yaml
Loss:
  name: CombinedLoss
  loss_config_list:
  - DistillationDilaDBLoss:
      weight: 1.0          # 蒸餾損失權重
  - DistillationDBLoss:
      weight: 1.0          # 基礎檢測損失權重
```

##### **關鍵訓練參數**
- **學習率**: `0.001`
- **批次大小**: `8` per GPU
- **訓練輪數**: `500` epochs
- **優化器**: Adam with Cosine LR Schedule
- **預熱輪數**: `2` epochs

#### **識別模型蒸餾 (`PP-OCRv5_server_rec_distillation.yml`)**

##### **架構設定**
- **老師模型**: PP-OCRv5 Server 識別模型 (PPHGNetV2_B4 + MultiHead)
- **學生模型**: 相同的 PP-OCRv5 Server 架構
- **多頭設計**: 同時支援 CTC 和 Attention 解碼

##### **損失函數配置**
```yaml
Loss:
  name: CombinedLoss
  loss_config_list:
  - DistillationDKDLoss:
      weight: 0.1          # 解耦知識蒸餾損失
  - DistillationCTCLoss:
      weight: 1.0          # CTC 損失
  - DistillationNRTRLoss:
      weight: 1.0          # Attention 損失
  - DistillCTCLogits:
      weight: 1.0          # CTC logits 蒸餾損失
```

##### **關鍵訓練參數**
- **學習率**: `0.001`
- **批次大小**: `128` per GPU
- **訓練輪數**: `200` epochs
- **多尺度訓練**: 支援 [320x32], [320x48], [320x64] 三種尺度

### Mobile 版本蒸餾 (Server → Mobile)

#### **檢測模型蒸餾 (`PP-OCRv5_mobile_det_distillation.yml`)**

##### **架構設定**
- **老師模型**: PP-OCRv5 Server 檢測模型 (PPHGNetV2_B4 + LKPAN + PFHeadLocal)
- **學生模型**: PP-OCRv5 Mobile 檢測模型 (PPLCNetV3 + RSEFPN + DBHead)
- **蒸餾策略**: 使用強力 Server 模型指導輕量化 Mobile 模型

##### **損失函數配置**
```yaml
Loss:
  name: CombinedLoss
  loss_config_list:
  - DistillationDilaDBLoss:
      weight: 1.0          # Server→Mobile 蒸餾損失
  - DistillationDBLoss:
      weight: 1.0          # Mobile模型基礎損失
```

##### **關鍵訓練參數**
- **學習率**: `0.001`
- **批次大小**: `8` per GPU
- **訓練輪數**: `500` epochs
- **正則化**: `5.0e-05` (適合輕量化模型)

#### **識別模型蒸餾 (`PP-OCRv5_mobile_rec_distillation.yml`)**

##### **架構設定**
- **老師模型**: PP-OCRv5 Server 識別模型 (PPHGNetV2_B4 + MultiHead)
- **學生模型**: PP-OCRv5 Mobile 識別模型 (PPLCNetV3 + MultiHead)
- **知識傳遞**: Server 模型的豐富知識傳遞給輕量化 Mobile 模型

##### **損失函數配置**
```yaml
Loss:
  name: CombinedLoss
  loss_config_list:
  - DistillationDKDLoss:
      weight: 0.1          # Server→Mobile 知識蒸餾
  - DistillationCTCLoss:
      weight: 1.0          # Mobile CTC 損失
  - DistillationNRTRLoss:
      weight: 1.0          # Mobile Attention 損失
  - DistillCTCLogits:
      weight: 1.0          # Logits 蒸餾損失
```

##### **關鍵訓練參數**
- **學習率**: `0.001`
- **批次大小**: `128` per GPU
- **訓練輪數**: `200` epochs
- **預熱輪數**: `5` epochs (Mobile模型需要更長預熱)
- **資料增強**: 包含 RecConAug 提升輕量化模型泛化能力

## 🚀 訓練指令

### 1. 準備工作

#### **設定老師模型權重路徑**
```yaml
# 在設定檔中修改 Teacher.pretrained 參數
pretrained: ./output/your_best_v5_server_model/best_accuracy
```

#### **準備訓練資料**
```bash
# 資料目錄結構
train_data/
├── train_list.txt              # 訓練資料列表
├── val_list.txt               # 驗證資料列表
├── images/                    # 圖片資料夾
└── labels/                    # 標註資料夾 (如需要)
```

### 2. 開始訓練

#### **Server 版本蒸餾 (Server → Server)**

##### **檢測模型蒸餾**
```bash
# 單卡訓練
python tools/train.py -c configs/det/PP-OCRv5/PP-OCRv5_server_det_distillation.yml

# 多卡分散式訓練
python -m paddle.distributed.launch --gpus '0,1,2,3' tools/train.py \
    -c configs/det/PP-OCRv5/PP-OCRv5_server_det_distillation.yml
```

##### **識別模型蒸餾**
```bash
# 單卡訓練
python tools/train.py -c configs/rec/PP-OCRv5/PP-OCRv5_server_rec_distillation.yml

# 多卡分散式訓練
python -m paddle.distributed.launch --gpus '0,1,2,3' tools/train.py \
    -c configs/rec/PP-OCRv5/PP-OCRv5_server_rec_distillation.yml
```

#### **Mobile 版本蒸餾 (Server → Mobile)**

##### **檢測模型蒸餾**
```bash
# 單卡訓練
python tools/train.py -c configs/det/PP-OCRv5/PP-OCRv5_mobile_det_distillation.yml

# 多卡分散式訓練
python -m paddle.distributed.launch --gpus '0,1,2,3' tools/train.py \
    -c configs/det/PP-OCRv5/PP-OCRv5_mobile_det_distillation.yml
```

##### **識別模型蒸餾**
```bash
# 單卡訓練
python tools/train.py -c configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec_distillation.yml

# 多卡分散式訓練
python -m paddle.distributed.launch --gpus '0,1,2,3' tools/train.py \
    -c configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec_distillation.yml
```

### 3. 恢復訓練
```bash
# Server版本 - 從檢查點恢復訓練
python tools/train.py -c configs/det/PP-OCRv5/PP-OCRv5_server_det_distillation.yml \
    -o Global.checkpoints=./output/PP-OCRv5_server_det_distillation/iter_10000

# Mobile版本 - 從檢查點恢復訓練  
python tools/train.py -c configs/det/PP-OCRv5/PP-OCRv5_mobile_det_distillation.yml \
    -o Global.checkpoints=./output/PP-OCRv5_mobile_det_distillation/iter_10000
```

### 4. 模型評估

#### **Server 版本評估**
```bash
# 評估Server檢測模型
python tools/eval.py -c configs/det/PP-OCRv5/PP-OCRv5_server_det_distillation.yml \
    -o Global.pretrained_model=./output/PP-OCRv5_server_det_distillation/best_accuracy

# 評估Server識別模型
python tools/eval.py -c configs/rec/PP-OCRv5/PP-OCRv5_server_rec_distillation.yml \
    -o Global.pretrained_model=./output/PP-OCRv5_server_rec_distillation/best_accuracy
```

#### **Mobile 版本評估**
```bash
# 評估Mobile檢測模型
python tools/eval.py -c configs/det/PP-OCRv5/PP-OCRv5_mobile_det_distillation.yml \
    -o Global.pretrained_model=./output/PP-OCRv5_mobile_det_distillation/best_accuracy

# 評估Mobile識別模型
python tools/eval.py -c configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec_distillation.yml \
    -o Global.pretrained_model=./output/PP-OCRv5_mobile_rec_distillation/best_accuracy
```

## 🎯 效果調優建議

### 當模型效果不佳時的參數調整策略

#### **1. 損失函數權重調整**

**Server 版本檢測模型**:
```yaml
# 如果學生模型過於依賴標籤，增加蒸餾損失權重
- DistillationDilaDBLoss:
    weight: 1.2  # 原本 1.0，增加蒸餾指導
- DistillationDBLoss:
    weight: 0.8  # 原本 1.0，減少基礎損失
```

**Mobile 版本檢測模型**:
```yaml
# Mobile模型需要更強的蒸餾指導
- DistillationDilaDBLoss:
    weight: 1.5  # 原本 1.0，Mobile模型需要更多Server指導
- DistillationDBLoss:
    weight: 0.8  # 降低基礎損失，讓Mobile專注學習Server知識
```

**Server 版本識別模型**:
```yaml
# 如果模型在困難樣本上表現差，增加 DKD 蒸餾權重
- DistillationDKDLoss:
    weight: 0.2  # 原本 0.1，增強知識蒸餾
    alpha: 2.0   # 原本 1.0，增強類別間知識傳遞
    beta: 4.0    # 原本 2.0，增強類別內知識傳遞
```

**Mobile 版本識別模型**:
```yaml
# Mobile模型需要更細緻的知識蒸餾調整
- DistillationDKDLoss:
    weight: 0.15 # 原本 0.1，適中增加以平衡Mobile模型容量
    alpha: 1.5   # 適度增強類別間知識
    beta: 3.0    # 適度增強類別內知識
```

#### **2. 學習率策略調整**

```yaml
# 學習率過高時的調整
lr:
  name: Cosine
  learning_rate: 0.0005  # 從 0.001 降低到 0.0005
  warmup_epoch: 5        # 增加預熱期到 5 epochs

# 學習率過低時的調整  
lr:
  name: Cosine
  learning_rate: 0.002   # 提高到 0.002
  warmup_epoch: 1        # 減少預熱期
```

#### **3. 資料增強調整**

**檢測模型**:
```yaml
# 當過度擬合時，增強資料增強
- IaaAugment:
    augmenter_args:
    - type: Fliplr
      args:
        p: 0.7          # 原本 0.5，增加翻轉概率
    - type: Affine
      args:
        rotate: [-15, 15]  # 原本 [-10, 10]，增加旋轉範圍
```

**識別模型**:
```yaml
# 調整多尺度採樣策略
sampler:
  name: MultiScaleSampler
  scales: [[320, 32], [320, 48], [320, 64], [320, 80]]  # 增加更大尺度
  first_bs: 96         # 原本 128，減少批次大小以適應更大圖片
```

#### **4. 批次大小調整**

**Server 版本**:
```yaml
# 記憶體不足或訓練不穩定時
loader:
  batch_size_per_card: 4   # 檢測: 從 8 減少到 4
  # 或
  batch_size_per_card: 64  # 識別: 從 128 減少到 64
  
# 訓練過慢時 (需要更多 GPU 記憶體)
loader:
  batch_size_per_card: 16  # 檢測: 從 8 增加到 16
  # 或  
  batch_size_per_card: 256 # 識別: 從 128 增加到 256
```

**Mobile 版本**:
```yaml
# Mobile模型相對輕量，可使用較大批次
loader:
  batch_size_per_card: 12  # 檢測: 從 8 增加到 12
  # 或
  batch_size_per_card: 160 # 識別: 從 128 增加到 160

# 如果記憶體仍然不足
loader:
  batch_size_per_card: 6   # 檢測: 適中減少
  # 或
  batch_size_per_card: 96  # 識別: 適中減少
```

#### **5. 正則化參數調整**

```yaml
# 過度擬合時，增加正則化
regularizer:
  name: L2
  factor: 5.0e-05  # 檢測: 從 1e-6 增加到 5e-5
  # 或
  factor: 5.0e-05  # 識別: 從 3e-5 增加到 5e-5

# 欠擬合時，減少正則化  
regularizer:
  name: L2
  factor: 1.0e-06  # 減少正則化強度
```

## 📊 資料迭代策略

### 推薦的增量學習流程

#### **第 0 次訓練 (建立最強老師 v1.0)**
```
目標: 訓練通用 Server 模型
資料: 100% 官方資料集 (D_official)
產出: Teacher_v1.0
```

#### **第 1 次訓練 (增量學習 v1.1)**
```yaml
# 資料配置範例
Train:
  dataset:
    label_file_list:
    - ./train_data/core_set_train_list.txt      # 核心集 (20萬張)
    - ./train_data/new_data_v1_train_list.txt   # 第一批新資料 (20萬張)
    ratio_list: [1.0, 1.0]                     # 5:5 比例
```

#### **第 2 次訓練 (增量學習 v1.2)**
```yaml
# 資料配置範例
Train:
  dataset:
    label_file_list:
    - ./train_data/core_set_train_list.txt        # 核心集 (20萬張)
    - ./train_data/new_data_v1_sampled_list.txt   # 第一批新資料抽樣 (10萬張)
    - ./train_data/new_data_v2_train_list.txt     # 第二批新資料 (20萬張)
    ratio_list: [1.0, 0.5, 1.0]                  # 4:2:4 比例
```

#### **第 N 次訓練 (通用範式)**
```yaml
# 保持健康的資料比例
# 核心集 : 歷史新資料 : 最新資料 = 4:2:4 或 5:2:3
# 核心集比例不應低於 40%
```

### 資料混合策略建議

1. **固定核心集**: 從官方資料中選擇代表性樣本，每次訓練都使用
2. **歷史資料抽樣**: 對過往新資料進行均勻或加權抽樣
3. **最新資料全量**: 使用全部的最新資料保證新知識學習
4. **比例控制**: 維持合理的資料比例，避免災難性遺忘

## 📈 監控指標

### 檢測模型關鍵指標
- **Precision**: 檢測精確率
- **Recall**: 檢測召回率  
- **F1-Score (hmean)**: 主要評估指標
- **FPS**: 推理速度

### 識別模型關鍵指標
- **Accuracy**: 字符識別準確率 (主要指標)
- **Edit Distance**: 編輯距離
- **BLEU Score**: 序列匹配評分
- **CTC Loss**: CTC 分支損失
- **Attention Loss**: Attention 分支損失

## 🔍 故障排除

### 常見問題與解決方案

1. **記憶體不足 (OOM)**
   - 減少 `batch_size_per_card`
   - 降低 `num_workers`
   - 使用梯度累積

2. **訓練不收斂**
   - 檢查老師模型權重路徑
   - 降低學習率
   - 增加預熱期

3. **過度擬合**
   - 增加正則化係數
   - 加強資料增強
   - 早停策略

4. **災難性遺忘**
   - 增加核心集比例
   - 降低學習率
   - 調整蒸餾損失權重

## 🎯 蒸餾策略建議

### Server → Server (同等級蒸餾)
- **目標**: 知識傳承和穩定訓練
- **策略**: 使用相同架構，重點在知識保持和新資料適應
- **權重比例**: 蒸餾損失與基礎損失 1:1 平衡
- **適用場景**: 模型迭代升級、新資料增量學習

### Server → Mobile (跨等級蒸餾)  
- **目標**: 將Server模型的強大能力壓縮到Mobile模型
- **策略**: 增強蒸餾損失權重，讓Mobile專注學習Server知識
- **權重比例**: 適度提高蒸餾損失權重 (1.2-1.5倍)
- **適用場景**: 部署到資源受限環境、需要高速推理的場景

### 訓練階段建議

#### **階段1: 基礎蒸餾 (前30%訓練)**
- 使用較高的蒸餾損失權重
- 較長的預熱期 (5-10 epochs)
- 專注讓學生模型學會老師的基本特徵表示

#### **階段2: 平衡訓練 (中間40%訓練)**  
- 逐漸平衡蒸餾損失和基礎損失
- 加入更多資料增強
- 讓學生模型在老師指導下學習複雜模式

#### **階段3: 精調優化 (最後30%訓練)**
- 適度降低蒸餾損失權重
- 讓學生模型發展自己的特色
- 針對特定任務進行精細調整

## 💡 最佳實踐

### 通用最佳實踐
1. **監控訓練過程**: 使用 VisualDL 或 TensorBoard 監控損失曲線
2. **定期評估**: 在驗證集上定期評估模型性能
3. **保存檢查點**: 定期保存訓練檢查點，避免訓練中斷
4. **A/B 測試**: 對比蒸餾前後的模型效果
5. **資源管理**: 合理分配 GPU 資源，避免記憶體浪費

### Server 版本特定建議
- **重點關注**: 知識保持、新舊資料平衡
- **評估指標**: 在舊測試集上不能有顯著下降
- **訓練策略**: 較保守的學習率和權重調整

### Mobile 版本特定建議  
- **重點關注**: 效率與精度的平衡
- **評估指標**: FPS、模型大小、記憶體占用
- **訓練策略**: 更強的蒸餾指導、更豐富的資料增強
- **部署優化**: 考慮量化、剪枝等後處理優化

### 模型選擇指南
- **高精度需求**: 使用 Server → Server 蒸餾
- **平衡需求**: 使用 Server → Mobile 蒸餾  
- **高速度需求**: 先蒸餾後結合量化、剪枝等技術
- **資源極限**: 考慮更輕量的基礎架構

---

**作者**: PaddleOCR Team  
**版本**: v2.0  
**更新日期**: 2025年10月16日  
**新增內容**: PP-OCRv5 Mobile 版本蒸餾設定及優化策略