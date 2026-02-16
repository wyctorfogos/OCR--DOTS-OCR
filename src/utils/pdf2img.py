import pdf2image

def convert_pdf2img(pdf_file_folder_path:str, dpi:int = 400)->list:
    try:
        results = pdf2image.convert_from_path(pdf_path=pdf_file_folder_path, dpi=dpi)
        return results
    except Exception as e:
        raise ValueError(f"Erro converter o pdf em imagens: {e}")