from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import tempfile
import cv2
import easyocr
import os

app = FastAPI()

# =========================
# OCR reader（延迟初始化但放在全局）
# =========================
reader = None

# =========================
# 启动时加载模型（关键修复）
# =========================
@app.on_event("startup")
def load_model():
    global reader
    print("Loading EasyOCR model...")
    reader = easyocr.Reader(['ch_sim', 'en'])
    print("EasyOCR model loaded successfully.")

# =========================
# 示例题库
# =========================
QUESTION_BANK = {
    "1": {"answer": "42"},
    "2": {"answer": "你好"},
}

# =========================
# API
# =========================
@app.post("/process-image")
async def process_image(file: UploadFile = File(...)):
    global reader

    # 防御性检查
    if reader is None:
        return JSONResponse(
            content={"error": "OCR model not ready"},
            status_code=500
        )

    # 保存临时文件
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    # 读取图片
    img = cv2.imread(tmp_path)
    if img is None:
        os.unlink(tmp_path)
        return JSONResponse(
            content={"error": "Unable to read image"},
            status_code=400
        )

    # 预处理
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # OCR识别
    results = reader.readtext(thresh, detail=0)
    recognized_text = " ".join(results)

    # 判题逻辑
    correct_results = []
    for q_id, q_data in QUESTION_BANK.items():
        if recognized_text.strip() == q_data["answer"]:
            correct_results.append({
                "question_id": int(q_id),
                "correct": True,
                "feedback": "答案匹配！"
            })
        else:
            correct_results.append({
                "question_id": int(q_id),
                "correct": False,
                "feedback": "答案不匹配"
            })

    # 清理临时文件
    os.unlink(tmp_path)

    return JSONResponse(content={"results": correct_results})