import os
import sys
import base64
from io import BytesIO
from PIL import Image
import numpy as np
import cv2

# 添加 PaddleOCR 路徑
sys.path.insert(0, os.path.dirname(__file__))

try:
    from paddleocr import PaddleOCR
    print("✅ PaddleOCR 導入成功")
except ImportError as e:
    print(f"❌ PaddleOCR 導入失敗: {e}")
    sys.exit(1)

def process_base64_image(base64_data):
    """處理 base64 圖片數據"""
    try:
        # 移除 data:image/png;base64, 前綴
        if base64_data.startswith('data:image'):
            base64_data = base64_data.split(',')[1]
        
        # 解碼 base64
        image_bytes = base64.b64decode(base64_data)
        
        # 轉換為 PIL Image
        image = Image.open(BytesIO(image_bytes))
        
        # 轉換為 numpy array
        image_np = np.array(image)
        
        # 如果是 RGBA，轉換為 RGB
        if len(image_np.shape) == 3 and image_np.shape[2] == 4:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)
        
        return image_np
    except Exception as e:
        print(f"❌ 圖片處理失敗: {e}")
        return None

def test_ocr_with_base64():
    """測試 OCR 與 base64 圖片"""
    
    # 您上傳的圖片的 base64 數據（這裡是示例，需要替換為實際數據）
    base64_image = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
    
    print("🔄 正在初始化 PaddleOCR...")
    try:
        ocr = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            lang='ch'
        )
        print("✅ PaddleOCR 初始化成功")
    except Exception as e:
        print(f"❌ PaddleOCR 初始化失敗: {e}")
        return
    
    print("🔄 正在處理 base64 圖片...")
    image_np = process_base64_image(f"data:image/png;base64,{base64_image}")
    
    if image_np is None:
        print("❌ 無法處理圖片數據")
        return
    
    print(f"✅ 圖片處理成功，尺寸: {image_np.shape}")
    
    print("🔄 正在執行 OCR...")
    try:
        # 執行 OCR
        results = ocr.predict(input=image_np)
        
        print("✅ OCR 執行成功")
        print("=" * 60)
        
        # 解析結果
        for i, res in enumerate(results):
            print(f"結果 {i+1}:")
            if hasattr(res, 'res') and 'rec_texts' in res.res:
                texts = res.res['rec_texts']
                scores = res.res['rec_scores']
                polys = res.res['rec_polys']
                
                print(f"  偵測到 {len(texts)} 個文字區域:")
                
                for j, (text, score, poly) in enumerate(zip(texts, scores, polys)):
                    print(f"    [{j+1}] 文字: '{text}'")
                    print(f"        信心度: {score:.3f}")
                    print(f"        座標: {poly.tolist() if hasattr(poly, 'tolist') else poly}")
                    print()
            else:
                print("  未偵測到文字或結果格式異常")
                print(f"  原始結果: {res}")
        
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ OCR 執行失敗: {e}")
        import traceback
        traceback.print_exc()

def test_ocr_with_file():
    """測試 OCR 與本地圖片檔案"""
    
    # 測試用的圖片路徑
    test_images = [
        r"c:\Users\curti\Documents\repository\yolov7-segmentation\output\yolov7-seg_tbb_resize1280_09134\tbb14_300\bbox\benrficiary_6_conf0.95.jpg",
        r"c:\Users\curti\Documents\threeparty_resp\PaddleOCR\output"
    ]
    
    # 找到有效的圖片
    valid_image = None
    for img_path in test_images:
        if os.path.exists(img_path):
            if os.path.isfile(img_path):
                valid_image = img_path
                break
            elif os.path.isdir(img_path):
                # 搜尋目錄中的圖片
                for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
                    import glob
                    files = glob.glob(os.path.join(img_path, ext))
                    if files:
                        valid_image = files[0]
                        break
                if valid_image:
                    break
    
    if not valid_image:
        print("❌ 找不到測試圖片")
        return
    
    print(f"🔄 使用測試圖片: {valid_image}")
    
    print("🔄 正在初始化 PaddleOCR...")
    try:
        ocr = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            lang='ch'
        )
        print("✅ PaddleOCR 初始化成功")
    except Exception as e:
        print(f"❌ PaddleOCR 初始化失敗: {e}")
        return
    
    print("🔄 正在執行 OCR...")
    try:
        # 執行 OCR
        results = ocr.predict(input=valid_image)
        
        print("✅ OCR 執行成功")
        print("=" * 60)
        
        # 解析結果
        for i, res in enumerate(results):
            print(f"結果 {i+1}:")
            if hasattr(res, 'res') and 'rec_texts' in res.res:
                texts = res.res['rec_texts']
                scores = res.res['rec_scores']
                polys = res.res['rec_polys']
                
                print(f"  偵測到 {len(texts)} 個文字區域:")
                
                for j, (text, score, poly) in enumerate(zip(texts, scores, polys)):
                    print(f"    [{j+1}] 文字: '{text}'")
                    print(f"        信心度: {score:.3f}")
                    print(f"        座標: {poly.tolist() if hasattr(poly, 'tolist') else poly}")
                    print()
            else:
                print("  未偵測到文字或結果格式異常")
                print(f"  原始結果: {res}")
        
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ OCR 執行失敗: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("🚀 PaddleOCR 直接測試")
    print("=" * 60)
    
    print("\n1️⃣ 測試本地圖片檔案:")
    test_ocr_with_file()
    
    print("\n2️⃣ 測試 base64 圖片數據:")
    test_ocr_with_base64()