from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Dict, Any
import base64
import io
from PIL import Image
import tempfile
import os
import uuid

router = APIRouter()

# Pydantic 模型定義
class ImageData(BaseModel):
    file_name: str
    imgb64: str

class OCRRequest(BaseModel):
    tk: str
    imgs: List[ImageData]

class OCRResponse(BaseModel):
    tk: str
    results: List[Dict[str, Any]]
    status: str = "success"

def get_ocr_model():
    """從主應用程式獲取 OCR 模型實例"""
    import sys
    import os
    
    # 添加專案根目錄到 Python 路徑
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    
    try:
        from main import get_ocr_model as _get_ocr_model
        model = _get_ocr_model()
        if model is None:
            raise HTTPException(status_code=500, detail="OCR 模型尚未初始化")
        return model
    except ImportError:
        raise HTTPException(status_code=500, detail="無法導入 OCR 模型")

def decode_base64_image(base64_string: str) -> str:
    """解碼 base64 圖片並儲存為臨時檔案"""
    try:
        # 移除 base64 前綴（如果存在）
        if base64_string.startswith('data:image'):
            base64_string = base64_string.split(',')[1]
        
        # 解碼 base64
        image_data = base64.b64decode(base64_string)
        
        # 創建臨時檔案
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
        temp_file.write(image_data)
        temp_file.close()
        
        return temp_file.name
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"無法解碼圖片: {str(e)}")

@router.post("/ocr", response_model=OCRResponse)
async def perform_ocr(request: OCRRequest, ocr_model = Depends(get_ocr_model)):
    """
    執行 OCR 文字識別
    
    Args:
        request: 包含 token 和圖片列表的請求
        
    Returns:
        OCR 識別結果
    """
    try:
        results = []
        temp_files = []
        
        for img_data in request.imgs:
            # 解碼 base64 圖片
            temp_image_path = decode_base64_image(img_data.imgb64)
            temp_files.append(temp_image_path)
            
            try:
                print(f"🔍 開始處理圖片: {img_data.file_name}")
                print(f"📁 臨時檔案路徑: {temp_image_path}")
                
                # 執行 OCR
                print("🚀 正在執行 OCR 辨識...")
                ocr_result = ocr_model.predict(input=temp_image_path)
                
                print("=" * 60)
                print(f"📋 OCR 原始結果 (檔案: {img_data.file_name}):")
                print("=" * 60)
                
                # 打印原始 OCR 結果
                for i, res in enumerate(ocr_result):
                    print(f"📄 結果 {i+1}:")
                    print(f"類型: {type(res)}")
                    
                    # 處理字典格式的結果 (新版 PaddleOCR)
                    if isinstance(res, dict):
                        print("📋 字典格式結果:")
                        
                        # 提取文字和信心度
                        rec_texts = res.get('rec_texts', [])
                        rec_scores = res.get('rec_scores', [])
                        rec_polys = res.get('rec_polys', [])
                        
                        print(f"📝 辨識到 {len(rec_texts)} 個文字區域:")
                        for j, (text, score) in enumerate(zip(rec_texts, rec_scores)):
                            poly = rec_polys[j] if j < len(rec_polys) else "無座標"
                            print(f"  {j+1}. 文字: '{text}' | 信心度: {score:.3f}")
                            if hasattr(poly, 'tolist'):
                                print(f"      座標: {poly.tolist()}")
                            else:
                                print(f"      座標: {poly}")
                        
                        # 顯示完整文字
                        full_text = " ".join(rec_texts)
                        print(f"📄 完整文字: {full_text}")
                    
                    # 處理列表格式的結果 (標準 PaddleOCR 輸出)
                    elif isinstance(res, list):
                        print(f"📝 辨識到 {len(res)} 個文字區域:")
                        for j, text_item in enumerate(res):
                            if len(text_item) >= 2:
                                bbox = text_item[0] if len(text_item) > 0 else "無座標"
                                text_info = text_item[1] if len(text_item) > 1 else "無文字"
                                if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                                    text = text_info[0]
                                    confidence = text_info[1]
                                    print(f"  {j+1}. 文字: '{text}' | 信心度: {confidence:.3f} | 座標: {bbox}")
                                else:
                                    print(f"  {j+1}. 原始資料: {text_item}")
                            else:
                                print(f"  {j+1}. 原始資料: {text_item}")
                    
                    # 其他格式
                    else:
                        print(f"內容: {res}")
                        if hasattr(res, '__dict__'):
                            print(f"屬性: {vars(res)}")
                
                print("=" * 60)
                
                # 處理結果
                processed_result = {
                    "file_name": img_data.file_name,
                    "ocr_results": []
                }
                
                for res in ocr_result:
                    # 處理字典格式的結果 (新版 PaddleOCR)
                    if isinstance(res, dict):
                        ocr_data = {
                            "text_regions": [],
                            "full_text": ""
                        }
                        
                        # 提取文字、信心度和座標
                        rec_texts = res.get('rec_texts', [])
                        rec_scores = res.get('rec_scores', [])
                        rec_polys = res.get('rec_polys', [])
                        
                        for i, text in enumerate(rec_texts):
                            confidence = rec_scores[i] if i < len(rec_scores) else 0.0
                            poly = rec_polys[i] if i < len(rec_polys) else []
                            
                            # 轉換座標格式
                            bbox = poly.tolist() if hasattr(poly, 'tolist') else poly
                            
                            region_data = {
                                "text": text,
                                "confidence": float(confidence),
                                "bbox": bbox
                            }
                            ocr_data["text_regions"].append(region_data)
                        
                        ocr_data["full_text"] = " ".join(rec_texts)
                        processed_result["ocr_results"].append(ocr_data)
                        
                        print(f"✅ 處理完成，共識別出 {len(rec_texts)} 個文字區域")
                        print(f"📄 完整文字: {ocr_data['full_text']}")
                    
                    # 標準 PaddleOCR 結果格式處理
                    elif isinstance(res, list):
                        ocr_data = {
                            "text_regions": [],
                            "full_text": ""
                        }
                        
                        full_text_parts = []
                        for text_item in res:
                            if len(text_item) >= 2:
                                bbox = text_item[0]
                                text_info = text_item[1]
                                
                                if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                                    text = text_info[0]
                                    confidence = float(text_info[1])
                                    
                                    region_data = {
                                        "text": text,
                                        "confidence": confidence,
                                        "bbox": bbox
                                    }
                                    ocr_data["text_regions"].append(region_data)
                                    full_text_parts.append(text)
                        
                        ocr_data["full_text"] = " ".join(full_text_parts)
                        processed_result["ocr_results"].append(ocr_data)
                        
                        print(f"✅ 處理完成，共識別出 {len(full_text_parts)} 個文字區域")
                        print(f"📄 完整文字: {ocr_data['full_text']}")
                    
                    else:
                        # 其他格式的處理 (保留原來的邏輯)
                        ocr_data = {
                            "text_regions": [],
                            "full_text": ""
                        }
                        
                        # 提取文字區域和內容
                        if hasattr(res, 'text_regions') and res.text_regions:
                            full_text_parts = []
                            for region in res.text_regions:
                                region_data = {
                                    "text": region.text,
                                    "confidence": float(region.confidence),
                                    "bbox": region.bbox.tolist() if hasattr(region.bbox, 'tolist') else region.bbox
                                }
                                ocr_data["text_regions"].append(region_data)
                                full_text_parts.append(region.text)
                            
                            ocr_data["full_text"] = " ".join(full_text_parts)
                        
                        processed_result["ocr_results"].append(ocr_data)
                
                results.append(processed_result)
                
            except Exception as e:
                print(f"❌ OCR 處理失敗: {str(e)}")
                results.append({
                    "file_name": img_data.file_name,
                    "error": f"OCR 處理失敗: {str(e)}"
                })
        
        return OCRResponse(
            tk=request.tk,
            results=results
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"處理請求時發生錯誤: {str(e)}")
    
    finally:
        # 清理臨時檔案
        for temp_file in temp_files:
            try:
                if os.path.exists(temp_file):
                    os.unlink(temp_file)
            except Exception:
                pass

@router.get("/health")
async def health_check():
    """健康檢查端點"""
    return {"status": "healthy", "service": "PaddleOCR API"}

@router.get("/info")
async def get_info(ocr_model = Depends(get_ocr_model)):
    """獲取模型資訊"""
    return {
        "model_type": "PaddleOCR",
        "language": "ch",  # 已更改為中文
        "features": {
            "doc_orientation_classify": False,
            "doc_unwarping": False,
            "textline_orientation": False
        }
    }
