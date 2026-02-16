import os

from PIL import Image
import pytesseract


_TROCR_PROCESSOR = None
_TROCR_MODEL = None


def _ensure_trocr_model(model_name: str = "microsoft/trocr-large-handwritten"):
    global _TROCR_PROCESSOR, _TROCR_MODEL

    if _TROCR_PROCESSOR is not None and _TROCR_MODEL is not None:
        return _TROCR_PROCESSOR, _TROCR_MODEL

    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    _TROCR_PROCESSOR = TrOCRProcessor.from_pretrained(model_name)
    _TROCR_MODEL = VisionEncoderDecoderModel.from_pretrained(model_name)
    return _TROCR_PROCESSOR, _TROCR_MODEL


def ocr_inpage_printed(page_image: Image.Image, language: str = "por") -> str:
    if not isinstance(page_image, Image.Image):
        raise TypeError("page_image deve ser uma instancia de PIL.Image.Image")

    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    try:
        return pytesseract.image_to_string(page_image, lang=language).strip()
    except Exception as e:
        raise ValueError(f"Erro ao realizar OCR na pagina: {e}")


def ocr_inpage_handwritten(page_image: Image.Image) -> str:
    if not isinstance(page_image, Image.Image):
        raise TypeError("page_image deve ser uma instancia de PIL.Image.Image")

    try:
        processor, model = _ensure_trocr_model()
        image = page_image.convert("RGB")
        pixel_values = processor(images=image, return_tensors="pt").pixel_values
        generated_ids = model.generate(pixel_values)
        return processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    except Exception as e:
        raise ValueError(f"Erro ao realizar OCR manuscrito (TrOCR): {e}")


def ocr_inpage(page_image: Image.Image, language: str = "por", mode: str = "hybrid") -> str:
    if mode not in {"printed", "handwritten", "hybrid"}:
        raise ValueError("mode deve ser 'printed', 'handwritten' ou 'hybrid'")

    if mode == "printed":
        return ocr_inpage_printed(page_image=page_image, language=language)

    if mode == "handwritten":
        return ocr_inpage_handwritten(page_image=page_image)

    try:
        printed_text = ocr_inpage_printed(page_image=page_image, language=language)
    except Exception as e:
        printed_text = f"[Tesseract indisponivel nesta execucao: {e}]"

    try:
        handwritten_text = ocr_inpage_handwritten(page_image=page_image)
    except Exception as e:
        handwritten_text = f"[TrOCR indisponivel nesta execucao: {e}]"

    return (
        "### TEXTO IMPRESSO (TESSERACT)\n"
        f"{printed_text}\n\n"
        "### TEXTO MANUSCRITO (TROCR)\n"
        f"{handwritten_text}"
    )
