from utils.pdf2img import convert_pdf2img
from utils.ocr import ocr_inpage


if __name__ == "__main__":
    PDF_FOLDER_PATH = "./data/08663.pdf"
    OUTPUT_TEXT_PATH = "./data/08663_ocr.txt"
    OCR_MODE = "hybrid"
    pages = convert_pdf2img(pdf_file_folder_path=PDF_FOLDER_PATH, dpi=300)

    ocr_pages = []
    for index, page in enumerate(pages, start=1):
        page_text = ocr_inpage(page, mode=OCR_MODE)
        ocr_pages.append(f"=== PAGINA {index} ===\n{page_text}")

    full_text = "\n\n".join(ocr_pages)
    with open(OUTPUT_TEXT_PATH, "w", encoding="utf-8") as file:
        file.write(full_text)

    print(f"OCR concluido para {len(pages)} pagina(s) no modo '{OCR_MODE}'.")
    print(f"Resultado salvo em: {OUTPUT_TEXT_PATH}")
