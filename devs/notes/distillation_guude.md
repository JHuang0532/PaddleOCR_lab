# 蒸餾觀念

有一個能力強大的 老師模型 (Teacher Model)，它的權重是固定不變的。您訓練的是一個 學生模型 (Student Model)。學生模型不僅要學習真實標籤 (Hard Label)，更重要的是要學習模仿老師模型的輸出 (Soft Label)。

* 為了避免`災難性遺忘`,在進行蒸餾的時候也務必要用`混合資料集`(80%舊+20%新),不然學生模型也是會對舊資料能力下降
* 老師模型這個強大的「穩定器」存在,蒸餾訓練過程通常比直接微調(fine-tune)要穩定得多。
* 老師模型的輸出為學生模型的學習提供了一個非常明確且一致的方向，大大降低了學生模型在學習新知識時「跑偏」的風險。
* 蒸餾的lr雖然不需要到增量微調 0.00001 那麼低,只需降低到0.0001即可,也可以降低`災難性遺忘`風險

# 蒸餾的副作用
- 知識的天花板,學生繼承了老師的優點，同時也繼承了老師的「知識盲點」。
- 可能「過擬合」於老師的偏見




## 蒸餾訓練方式
[小数据量在paddleocrv4/5训练精度不高的原因探讨](https://blog.csdn.net/qq_37533306/article/details/148959774?ops_request_misc=%257B%2522request%255Fid%2522%253A%252223b04a49fced4c3af6fe42478f565d26%2522%252C%2522scm%2522%253A%252220140713.130102334.pc%255Fall.%2522%257D&request_id=23b04a49fced4c3af6fe42478f565d26&biz_id=0&utm_medium=distribute.pc_search_result.none-task-blog-2~all~first_rank_ecpm_v1~rank_v31_ecpm-10-148959774-null-null.142%5Ev102%5Epc_search_result_base5&utm_term=PaddleOCR%E6%A8%A1%E5%9E%8B%E5%BE%AE%E8%B0%83%E8%BF%87%E6%8B%9F%E5%90%88&spm=1018.2226.3001.4187)

[PaddleOCR知识蒸馏：小模型训练技巧](https://blog.csdn.net/gitblog_00943/article/details/151007507?ops_request_misc=&request_id=&biz_id=102&utm_term=PaddleOCR%E6%A8%A1%E5%9E%8B%E5%BE%AE%E8%B0%83%E8%BF%87%E6%8B%9F%E5%90%88&utm_medium=distribute.pc_search_result.none-task-blog-2~all~sobaiduweb~default-7-151007507.142^v102^pc_search_result_base5&spm=1018.2226.3001.4187)

[2024年最新新手掌握PaddleOCR使用（训练自己数据集与知识蒸馏)](https://blog.csdn.net/m0_66579097/article/details/142152793)