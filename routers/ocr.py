from fastapi import APIRouter, File, UploadFile, Form, HTTPException, status
from fastapi.responses import JSONResponse
from typing import Optional, Dict, List
from functools import lru_cache
from paddleocr import PaddleOCR
from PIL import Image
from urllib.request import Request, urlopen
from io import BytesIO
from pdf2image import convert_from_bytes
import os
import time
import tempfile
from rich import print


router = APIRouter()


@lru_cache(maxsize=1)
def load_ocr_model():
    ocr = PaddleOCR(
        lang = "korean",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False)

    return ocr


def extract_text_from_json(result_json: Dict, include_bbox: bool = False) -> Dict:
    """
    Trích xuất văn bản và tùy chọn hộp giới hạn từ kết quả OCR.

    Args:
        result_json: Cấu trúc JSON từ res.json.
        include_bbox: Liệu có bao gồm thông tin hộp giới hạn hay không.

    Returns:
        Dữ liệu văn bản đã trích xuất với các hộp giới hạn tùy chọn.
    """
    ocr_data = result_json.get('res', {})

    rec_texts = ocr_data.get('rec_texts', [])
    rec_scores = ocr_data.get('rec_scores', [])
    rec_boxes = ocr_data.get('rec_boxes', []) if include_bbox else []

    clean_texts = []
    text_regions = []

    for i, (text, score) in enumerate(zip(rec_texts, rec_scores)):
        if text and text.strip() and score > 0.3:
            clean_text = text.strip()
            clean_texts.append(clean_text)

            if include_bbox and i < len(rec_boxes):
                box = rec_boxes[i]
                if len(box) >= 4:
                    x1, y1, x2, y2 = box[:4]
                    text_regions.append({
                        "text": clean_text,
                        "bbox": {
                            "x1": int(x1), "y1": int(y1),
                            "x2": int(x2), "y2": int(y2),
                            "width": int(x2 - x1), "height": int(y2 - y1)
                        },
                        "confidence": round(float(score), 3)
                    })

    simple_output = {
        "extracted_text": " ".join(clean_texts),
        "text_count": len(clean_texts),
        "avg_confidence": round(sum(rec_scores) / len(rec_scores), 2) if rec_scores else 0
    }

    if include_bbox:
        simple_output["text_regions"] = text_regions

    return simple_output


def invoke_ocr(doc: Image.Image, content_type: str, include_bbox: bool = False, debug: bool = False):
    """
    Thực hiện nhận dạng văn bản (OCR) trên một hình ảnh.

    Args:
        doc: Đối tượng PIL Image để xử lý.
        content_type: Kiểu MIME của hình ảnh.
        include_bbox: Liệu có bao gồm tọa độ hộp giới hạn hay không.
        debug: Liệu có lưu output để gỡ lỗi hay không.

    Returns:
        Tuple chứa (kết quả OCR, thời gian xử lý).
    """
    worker_pid = os.getpid()
    print(f"[INFO] Xử lý yêu cầu OCR với PID của worker: {worker_pid}")
    start_time = time.time()

    ocr = load_ocr_model()

    file_suffix = ".png" if content_type == "image/png" else ".jpg"
    format_img = "PNG" if content_type == "image/png" else "JPEG"

    with tempfile.NamedTemporaryFile(suffix=file_suffix, delete=False) as temp_file:
        temp_path = temp_file.name
        doc.save(temp_path, format=format_img)

    try:
        result = ocr.predict(temp_path)

        ocr_results = []
        for res in result:
            result_json = res.json

            if debug:
                res.save_to_img("output")

            simple_text = extract_text_from_json(result_json, include_bbox)
            ocr_results.append(simple_text)

        end_time = time.time()
        processing_time = end_time - start_time
        print(f"[SUCCESS] Xử lý OCR hoàn tất trong {processing_time:.2f}s, PID của worker: {worker_pid}")

        return ocr_results, processing_time

    finally:
        try:
            os.unlink(temp_path)
            print(f"[INFO] Tệp tạm thời {temp_path} đã được dọn dẹp thành công")
        except OSError as e:
            print(f"[WARNING] Lỗi khi dọn dẹp tệp tạm thời {temp_path}: {e}")


@router.post("/inference")
async def inference(file: UploadFile = File(None),
                    image_url: Optional[str] = Form(None),
                    include_bbox: Optional[bool] = Form(False),
                    debug: Optional[bool] = Form(False)):
    """
    Endpoint cho việc nhận dạng OCR.

    Args:
        file: Tệp tải lên (hình ảnh hoặc PDF).
        image_url: URL đến hình ảnh hoặc PDF.
        include_bbox: Liệu có bao gồm tọa độ hộp giới hạn cho mỗi vùng văn bản hay không.
        debug: Liệu có lưu hình ảnh output với các hộp giới hạn hay không.

    Returns:
        Phản hồi JSON với kết quả OCR.
    """
    result = None
    processing_time = 0
    source_identifier = None

    try:
        if file:
            source_identifier = file.filename
            content_type = file.content_type
            if content_type in ["image/jpeg", "image/jpg", "image/png"]:
                doc = Image.open(BytesIO(await file.read()))
            elif content_type == "application/pdf":
                pdf_bytes = await file.read()
                pages = convert_from_bytes(pdf_bytes, 300)
                doc = pages[0]
            else:
                raise HTTPException(status_code=400, detail="Loại tệp không hợp lệ. Chỉ cho phép ảnh JPG/PNG và PDF.")
            
            result, processing_time = invoke_ocr(doc, content_type, include_bbox, debug)

        elif image_url:
            source_identifier = image_url
            headers = {"User-Agent": "Mozilla/5.0"}
            req = Request(image_url, headers=headers)
            with urlopen(req) as response:
                content_type = response.info().get_content_type()
                if content_type in ["image/jpeg", "image/jpg", "image/png"]:
                    doc = Image.open(BytesIO(response.read()))
                elif content_type in ["application/pdf", "application/octet-stream"]:
                    pdf_bytes = response.read()
                    pages = convert_from_bytes(pdf_bytes, 300)
                    doc = pages[0]
                else:
                    raise HTTPException(status_code=400, detail="Loại nội dung URL không hợp lệ. Chỉ cho phép ảnh JPG/PNG và PDF.")
                
                result, processing_time = invoke_ocr(doc, content_type, include_bbox, debug)
        else:
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={"info": "Không có đầu vào. Vui lòng tải lên một tệp hoặc cung cấp một URL hình ảnh."}
            )

        if result is None:
            raise HTTPException(status_code=400, detail="Không thể xử lý đầu vào.")

        response_data = result
        if isinstance(response_data, list) and len(response_data) > 0:
            response_data[0]['processing_info'] = {
                'imagepath': source_identifier,
                'processing_time_seconds': processing_time,
                'worker_pid': os.getpid()
            }

        return JSONResponse(status_code=status.HTTP_200_OK, content=response_data)

    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        print(f"[ERROR] Lỗi không mong muốn trong quá trình xử lý OCR: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Lỗi máy chủ nội bộ trong quá trình xử lý OCR: {str(e)}")
