from paddleocr import PaddleOCR
import cv2
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont
import json

# 初始化 PaddleOCR 執行個體，載入自訓練偵測模型
ocr = PaddleOCR(use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,)

def draw_ocr_results(image_path, ocr_result, output_dir="output"):
    """
    在圖片上繪製 OCR 結果
    """
    # 讀取原始圖片
    image = cv2.imread(image_path)
    if image is None:
        print(f"無法讀取圖片: {image_path}")
        return None
    
    # 複製圖片用於繪製
    result_image = image.copy()
    
    # 設定繪製參數
    box_color = (0, 255, 0)  # 綠色框線
    text_color = (255, 0, 0)  # 藍色文字
    conf_color = (0, 0, 255)  # 紅色信心度
    line_thickness = 2
    font_scale = 0.6
    
    # 創建輸出目錄
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n=== 處理圖片: {os.path.basename(image_path)} ===")
    
    # 解析 OCR 結果
    for res in ocr_result:
        if hasattr(res, 'res') and 'rec_texts' in res.res:
            texts = res.res['rec_texts']
            scores = res.res['rec_scores']
            polys = res.res['rec_polys']
            
            print(f"偵測到 {len(texts)} 個文字區域:")
            
            for i, (text, score, poly) in enumerate(zip(texts, scores, polys)):
                # 繪製邊界框
                pts = np.array(poly, np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.polylines(result_image, [pts], True, box_color, line_thickness)
                
                # 計算文字位置（在框的上方）
                x_min = int(np.min(poly[:, 0]))
                y_min = int(np.min(poly[:, 1]))
                
                # 繪製辨識文字
                text_info = f"{text}"
                conf_info = f"conf: {score:.3f}"
                
                # 文字背景
                (text_width, text_height), baseline = cv2.getTextSize(
                    text_info, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                (conf_width, conf_height), _ = cv2.getTextSize(
                    conf_info, cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.8, 1)
                
                # 繪製文字背景
                cv2.rectangle(result_image, 
                            (x_min, y_min - text_height - conf_height - 10),
                            (x_min + max(text_width, conf_width) + 10, y_min),
                            (255, 255, 255), -1)
                
                # 繪製文字
                cv2.putText(result_image, text_info,
                           (x_min + 2, y_min - conf_height - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1)
                
                # 繪製信心度
                cv2.putText(result_image, conf_info,
                           (x_min + 2, y_min - 2),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.8, conf_color, 1)
                
                print(f"  [{i+1}] 文字: '{text}' | 信心度: {score:.3f} | 座標: {poly.tolist()}")
    
    # 保存結果圖片
    input_filename = os.path.splitext(os.path.basename(image_path))[0]
    output_path = os.path.join(output_dir, f"{input_filename}_ocr_result.jpg")
    cv2.imwrite(output_path, result_image)
    
    print(f"結果圖片已保存至: {output_path}")
    return output_path

# 對範例圖片執行 OCR 推論
image_path = r"c:\Users\curti\Documents\threeparty_resp\RapidOCR\debug_images\tbb08\300_recive_address_1_conf0.96_line1.jpg"

print("開始 OCR 辨識...")
result = ocr.predict(input=image_path)

# 將結果視覺化並儲存為 JSON
for res in result:
    res.print()
    res.save_to_img("output")
    res.save_to_json("output")

# 繪製 OCR 結果到圖片上
result_image_path = draw_ocr_results(image_path, result, "output")

print(f"\n處理完成！")
print(f"- JSON 結果: output/ 目錄")
print(f"- 視覺化圖片: {result_image_path}")