## Catastrophic Forgetting 災難性遺忘
當我們用B領域的資料搭配A領域的預訓練模型,模型會重新調整權重來符合B領域的知識,而對A領域的知識或是資料遺忘或是不準確,`這就是災難性遺忘`

## 效果有限的調整
- 降低lr到0.00005甚至更低
- 新舊資料混合(舊8新2)
- 凍結骨幹網路（Freezing Backbone）:
	- 模型的骨幹網路（Backbone）學習到的是通用特徵（如邊緣、紋理），而頸部（Neck）和頭部（Head）則學習更針對特定任務的特徵。災難性遺忘通常發生在通用特徵被新資料「污染」時。
- 縮短或移除預熱 (warmup_epoch): 
	- 預熱（Warmup）是為了在訓練初期穩定模型，但在微調時，模型已經處於一個很好的初始狀態。可以將 warmup_epoch 設為 0 或 1，避免在初期用較大的學習率破壞預訓練權重。
- 增加 L2 正規化因子 (factor): 
	- L2 正規化會懲罰較大的權重，有助於讓模型權重保持在接近原始預訓練權重的範圍內。您可以嘗試將 factor 值稍微提高，例如從 5.0e-05 提高到 1.0e-04 或 5.0e-04，以增強對權重變化的約束。


## 準備icdar2015資料集
- [icdar2015 DataSet](https://www.kaggle.com/code/trngsnnguynvn/icdar2015)
- [將icdar DataSet轉換成PaddleOCR Label及訓練](https://blog.csdn.net/jiagym/article/details/142874758?utm_medium=distribute.pc_relevant.none-task-blog-2~default~baidujs_baidulandingword~default-8-142874758-blog-110427385.235^v43^pc_blog_bottom_relevance_base3&spm=1001.2101.3001.4242.5&utm_relevant_index=11)
- 
## 設定檔的設定
- 多筆dataSet可以設定在清單內,並且設定他們的讀取比例
``` python
 label_file_list:
      - ./train_data/icdar2015/text_localization/train_icdar2015_label.txt  # 80% ICDAR資料
      - ./train_data/custom/my_custom_train_data_label.txt                   # 20% 您的自訂資料
    ratio_list: [0.8, 0.2]  # 可選：設定每個資料集的採樣比例
```
- 建議資料集放置的目錄架構
```
train_data/
├── icdar2015/
│   └── text_localization/
│       ├── images/
│       └── train_icdar2015_label.txt
└── custom/
    ├── images/
    └── my_custom_train_data_label.txt
```


## 開始訓練

