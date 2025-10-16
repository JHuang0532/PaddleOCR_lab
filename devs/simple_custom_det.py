import os
import glob
from paddleocr import PaddleOCR

def load_custom_det_model():
    """
    載入自訓練的文字偵測模型 (簡化版本)
    """
    # 自訓練模型路徑
    custom_det_model_dir = r"c:\Users\curti\Documents\threeparty_resp\PaddleOCR\best_model"
    
    # 檢查模型檔案是否存在
    model_files = ['model.pdparams']
    missing_files = []
    
    for file in model_files:
        file_path = os.path.join(custom_det_model_dir, file)
        if not os.path.exists(file_path):
            missing_files.append(file)
    
    if missing_files:
        print(f"警告: 缺少模型檔案: {missing_files}")
        print("將使用預設模型...")
        return PaddleOCR()
    
    print(f"載入自訓練偵測模型: {custom_det_model_dir}")
    
    try:
        # 初始化 PaddleOCR 使用自訓練的偵測模型 - 簡化參數
        ocr = PaddleOCR(text_detection_model_dir=custom_det_model_dir)
        return ocr
    except Exception as e:
        print(f"載入自訓練模型失敗: {e}")
        print("使用預設模型...")
        return PaddleOCR()

def process_images_with_custom_det(image_dir, confidence_threshold=0.5):
    """
    使用自訓練偵測模型處理圖片 (簡化版本)
    """
    # 載入自訓練模型
    ocr = load_custom_det_model()
    
    # 支援的圖片格式
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    
    # 獲取所有圖片檔案
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(image_dir, ext)))
    
    if not image_files:
        print(f"在目錄 {image_dir} 中沒有找到圖片檔案")
        return
    
    print(f"使用自訓練偵測模型處理 {len(image_files)} 個圖片檔案")
    print("=" * 80)
    
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] 處理圖片: {os.path.basename(image_path)}")
        
        # 從檔案名稱提取預期文字內容
        filename = os.path.splitext(os.path.basename(image_path))[0]
        expected_text = filename
        
        try:
            # 執行 OCR (包含偵測和識別)
            result = ocr.predict(image_path)
            
            print(f"預期文字內容（從檔名）: {expected_text}")
            print("自訓練模型偵測結果:")
            
            if result and result[0]:
                for j, line in enumerate(result[0]):
                    # line 格式: [coordinates, (text, confidence)]
                    if len(line) >= 2:
                        coordinates = line[0]
                        text_info = line[1]
                        
                        # 檢查座標格式
                        if not isinstance(coordinates, list) or len(coordinates) == 0:
                            print(f"  區域 {j+1}: 座標格式錯誤 - {type(coordinates)}: {coordinates}")
                            continue
                        
                        # 檢查座標點格式
                        try:
                            # 確保每個座標點都是包含兩個數值的列表
                            valid_coords = True
                            for point in coordinates:
                                if not isinstance(point, (list, tuple)) or len(point) < 2:
                                    valid_coords = False
                                    break
                            
                            if not valid_coords:
                                print(f"  區域 {j+1}: 座標點格式錯誤 - {coordinates}")
                                continue
                        except Exception as e:
                            print(f"  區域 {j+1}: 座標驗證錯誤 - {e}")
                            continue
                        
                        if isinstance(text_info, tuple) and len(text_info) >= 2:
                            detected_text = text_info[0]
                            confidence = text_info[1]
                        else:
                            detected_text = str(text_info)
                            confidence = 1.0
                        
                        # 根據置信度過濾
                        if confidence >= confidence_threshold:
                            # 計算邊界框
                            try:
                                x_coords = [float(point[0]) for point in coordinates]
                                y_coords = [float(point[1]) for point in coordinates]
                                x_coords = [float(point[0]) for point in coordinates]
                                y_coords = [float(point[1]) for point in coordinates]
                                x_min, x_max = min(x_coords), max(x_coords)
                                y_min, y_max = min(y_coords), max(y_coords)
                                
                                print(f"  區域 {j+1}:")
                                print(f"    偵測文字: '{detected_text}'")
                                print(f"    置信度: {confidence:.3f}")
                                print(f"    四角座標: {coordinates}")
                                print(f"    邊界框: ({x_min:.1f}, {y_min:.1f}) -> ({x_max:.1f}, {y_max:.1f})")
                                print(f"    尺寸: 寬{x_max - x_min:.1f} x 高{y_max - y_min:.1f}")
                                
                                # 比較偵測文字與預期文字
                                if detected_text in expected_text or expected_text in detected_text:
                                    print(f"    ✓ 文字匹配: 偵測文字包含預期內容")
                                else:
                                    print(f"    ✗ 文字不匹配: 偵測 '{detected_text}' vs 預期 '{expected_text}'")
                            except Exception as coord_error:
                                print(f"  區域 {j+1}: 座標計算錯誤 - {coord_error}")
                                print(f"    原始座標資料: {coordinates}")
                                print(f"    偵測文字: '{detected_text}' (置信度: {confidence:.3f})")
                        else:
                            print(f"  區域 {j+1} 置信度過低 ({confidence:.3f}) - 已過濾")
                
                # 統計有效偵測
                valid_count = sum(1 for line in result[0] 
                                if len(line) >= 2 and 
                                (line[1][1] if isinstance(line[1], tuple) else 1.0) >= confidence_threshold)
                print(f"\n  總結: 共偵測到 {valid_count} 個有效文字區域")
            else:
                print("  未偵測到任何文字區域")
            
        except Exception as e:
            print(f"  處理圖片時發生錯誤: {str(e)}")
            import traceback
            traceback.print_exc()
        
        print("-" * 80)

def detect_only_demo(image_path):
    """
    僅偵測模式示範 (不進行文字識別)
    """
    print(f"僅偵測模式測試: {os.path.basename(image_path)}")
    print("=" * 60)
    
    try:
        # 載入自訓練模型
        ocr = load_custom_det_model()
        
        # 執行完整 OCR
        result = ocr.predict(image_path)
        
        if result and result[0]:
            print(f"偵測到 {len(result[0])} 個文字區域:")
            
            for i, line in enumerate(result[0]):
                if len(line) >= 1:
                    coordinates = line[0]
                    
                    # 計算邊界框
                    x_coords = [point[0] for point in coordinates]
                    y_coords = [point[1] for point in coordinates]
                    x_min, x_max = min(x_coords), max(x_coords)
                    y_min, y_max = min(y_coords), max(y_coords)
                    
                    print(f"\n  文字區域 {i+1}:")
                    print(f"    座標: {coordinates}")
                    print(f"    邊界框: ({x_min:.1f}, {y_min:.1f}) -> ({x_max:.1f}, {y_max:.1f})")
                    print(f"    尺寸: {x_max - x_min:.1f} x {y_max - y_min:.1f}")
                    
                    if len(line) >= 2:
                        text_info = line[1]
                        if isinstance(text_info, tuple):
                            text, conf = text_info
                            print(f"    識別文字: '{text}' (置信度: {conf:.3f})")
        else:
            print("未偵測到任何文字區域")
            
    except Exception as e:
        print(f"處理失敗: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # 設定圖片目錄
    image_directory = r"c:\Users\curti\Documents\threeparty_resp\PaddleOCR\output"
    
    print("PaddleOCR 自訓練偵測模型測試 (簡化版)")
    print("=" * 80)
    
    # 檢查目錄是否存在
    if not os.path.exists(image_directory):
        print(f"圖片目錄不存在: {image_directory}")
        print("請確認圖片目錄路徑或將測試圖片放入該目錄")
    else:
        # 處理目錄中的圖片
        process_images_with_custom_det(image_directory, confidence_threshold=0.3)
        
        # 測試單張圖片的偵測效果
        image_files = glob.glob(os.path.join(image_directory, "*.jpg")) + \
                     glob.glob(os.path.join(image_directory, "*.png"))
        
        if image_files:
            print(f"\n\n單張圖片偵測測試:")
            detect_only_demo(image_files[0])
