from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import sys
import os
import json

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from converter import kroneDocConverter, kroneSheetConverter, kroneSlideConverter
from llm import SohAegisWrapper

router = APIRouter(prefix="/api/office", tags=["office"])
llm_engine = SohAegisWrapper()

class ConvertPayload(BaseModel):
    kronedoc_json: str
    target_format: str

class ConvertDocxPayload(BaseModel):
    file_path: str
    kronedoc_json: str = ""

class ConvertXlsxPayload(BaseModel):
    file_path: str
    kronesheet_json: str = ""

class ConvertPptxPayload(BaseModel):
    file_path: str
    kroneslide_json: str = ""

class ChartPayload(BaseModel):
    grid_data: dict
    prompt: str

class FormulaGenPayload(BaseModel):
    prompt: str

class SmartFillPayload(BaseModel):
    column_data: dict
    target_cells: list

class InsightsPayload(BaseModel):
    grid_data: dict

class DeckGenPayload(BaseModel):
    prompt: str

class PolishPayload(BaseModel):
    text: str
    action: str

class LayoutPayload(BaseModel):
    elements: list

class SpeakerNotesPayload(BaseModel):
    text: str

class TonePayload(BaseModel):
    text: str
    tone: str

class SummarizePayload(BaseModel):
    text: str

class SuggestPayload(BaseModel):
    text: str
    context: str

class GrammarPayload(BaseModel):
    text: str

class AutoFormatPayload(BaseModel):
    selected_text: str

class DocumentChatPayload(BaseModel):
    document_text: str
    message: str

@router.post("/convert")
def convert_document(payload: ConvertPayload):
    if payload.target_format == "markdown":
        md = kroneDocConverter.kronedoc_to_markdown(payload.kronedoc_json)
        return {"status": "success", "content": md}
    return {"status": "error", "message": "Unsupported format"}

@router.post("/docx/import")
def import_docx(payload: ConvertDocxPayload):
    kronedoc = kroneDocConverter.docx_to_kronedoc(payload.file_path)
    return {"status": "success", "content": kronedoc}

@router.post("/docx/export")
def export_docx(payload: ConvertDocxPayload):
    success = kroneDocConverter.kronedoc_to_docx(payload.kronedoc_json, payload.file_path)
    if success:
        return {"status": "success"}
    return {"status": "error", "message": "Failed to export docx"}

@router.post("/xlsx/import")
def import_xlsx(payload: ConvertXlsxPayload):
    kronesheet = kroneSheetConverter.xlsx_to_kronesheet(payload.file_path)
    return {"status": "success", "content": kronesheet}

@router.post("/xlsx/export")
def export_xlsx(payload: ConvertXlsxPayload):
    success = kroneSheetConverter.kronesheet_to_xlsx(payload.kronesheet_json, payload.file_path)
    if success:
        return {"status": "success"}
    return {"status": "error", "message": "Failed to export xlsx"}

@router.post("/pptx/import")
def import_pptx(payload: ConvertPptxPayload):
    kroneslide = kroneSlideConverter.pptx_to_kroneslide(payload.file_path)
    return {"status": "success", "content": kroneslide}

@router.post("/pptx/export")
def export_pptx(payload: ConvertPptxPayload):
    success = kroneSlideConverter.kroneslide_to_pptx(payload.kroneslide_json, payload.file_path)
    if success:
        return {"status": "success"}
    return {"status": "error", "message": "Failed to export pptx"}

@router.post("/polish")
def office_polish(payload: PolishPayload):
    prompt = f"Please polish the following text by improving its {payload.action}:\n\n{payload.text}"
    messages = [{"role": "user", "content": prompt}]
    response = llm_engine.swarm_llm.chat_completion(messages, temperature=0.5)
    return {"status": "success", "data": response}

@router.post("/summarize")
def office_summarize(payload: SummarizePayload):
    prompt = f"Summarize the following text comprehensively:\n\n{payload.text}"
    messages = [{"role": "user", "content": prompt}]
    response = llm_engine.swarm_llm.chat_completion(messages, temperature=0.3)
    return {"status": "success", "data": response}

@router.post("/suggest")
def office_suggest(payload: SuggestPayload):
    prompt = f"Given the context: '{payload.context}', suggest improvements or logical continuations for:\n\n{payload.text}"
    messages = [{"role": "user", "content": prompt}]
    response = llm_engine.swarm_llm.chat_completion(messages, temperature=0.7)
    return {"status": "success", "data": response}
