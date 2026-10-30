import json
import logging
from typing import Dict, List, Any

try:
    from docx import Document
except ImportError:
    pass

logger = logging.getLogger("Converter")

class kroneDocConverter:
    """
    Core Converter Module for the krone Office Suite.
    Handles transformation between the proprietary .kronedoc format (Tiptap JSON AST)
    and standard industry formats (Markdown, HTML, etc.).
    """
    
    @staticmethod
    def _parse_node(node: Dict[str, Any]) -> str:
        node_type = node.get("type", "")
        if node_type == "text":
            text = node.get("text", "")
            marks = node.get("marks", [])
            for mark in marks:
                m_type = mark.get("type")
                if m_type == "bold":
                    text = f"**{text}**"
                elif m_type == "italic":
                    text = f"*{text}*"
            return text
        elif node_type == "paragraph":
            return "\n"
        return ""

    @staticmethod
    def docx_to_kronedoc(file_path: str) -> str:
        try:
            doc = Document(file_path)
            content: List[Dict[str, Any]] = []
            
            for para in doc.paragraphs:
                para_content: List[Dict[str, Any]] = []
                for run in para.runs:
                    marks: List[Dict[str, str]] = []
                    if run.bold: marks.append({"type": "bold"})
                    if run.italic: marks.append({"type": "italic"})
                    if run.underline: marks.append({"type": "underline"})
                    
                    text_node: Dict[str, Any] = {"type": "text", "text": run.text}
                    if marks: text_node["marks"] = marks
                    
                    if run.text:
                        para_content.append(text_node)
                
                style_name = para.style.name.lower()
                if 'heading' in style_name:
                    level = 1
                    if '2' in style_name: level = 2
                    if '3' in style_name: level = 3
                    content.append({"type": "heading", "attrs": {"level": level}, "content": para_content})
                elif para_content:
                    content.append({"type": "paragraph", "content": para_content})

            return json.dumps({"type": "doc", "content": content})
        except Exception as e:
            logger.error(f"Error reading docx: {e}", exc_info=True)
            raise ValueError(f"Failed to parse DOCX into KroneDoc AST: {e}") from e

    @staticmethod
    def kronedoc_to_docx(json_str: str, file_path: str) -> bool:
        try:
            doc = Document()
            data: Dict[str, Any] = json.loads(json_str)
            
            def process_node(node: Dict[str, Any]) -> None:
                node_type = node.get("type", "")
                if node_type == "paragraph":
                    p = doc.add_paragraph()
                    for child in node.get("content", []):
                        if child.get("type") == "text":
                            run = p.add_run(child.get("text", ""))
                            marks = child.get("marks", [])
                            for m in marks:
                                if m.get("type") == "bold": run.bold = True
                                if m.get("type") == "italic": run.italic = True
                                if m.get("type") == "underline": run.underline = True
                elif node_type == "heading":
                    level = node.get("attrs", {}).get("level", 1)
                    p = doc.add_heading(level=level)
                    for child in node.get("content", []):
                        if child.get("type") == "text":
                            p.add_run(child.get("text", ""))
                else:
                    for child in node.get("content", []):
                        process_node(child)

            for child in data.get("content", []):
                process_node(child)
                
            doc.save(file_path)
            return True
        except Exception as e:
            logger.error(f"Error saving docx: {e}", exc_info=True)
            raise ValueError(f"Failed to write KroneDoc AST to DOCX: {e}") from e

class kroneSheetConverter:
    @staticmethod
    def xlsx_to_kronesheet(file_path: str) -> str:
        try:
            import openpyxl
            from openpyxl.utils import get_column_letter
            wb = openpyxl.load_workbook(file_path, data_only=False)
            sheets_data: List[Dict[str, Any]] = []
            
            for idx, sheetname in enumerate(wb.sheetnames):
                ws = wb[sheetname]
                data: Dict[str, Any] = {}
                max_r = ws.max_row if ws.max_row > 20 else 20
                max_c = ws.max_column if ws.max_column > 10 else 10
                
                for row in ws.iter_rows():
                    for cell in row:
                        if cell.value is not None:
                            coord = f"{get_column_letter(cell.column)}{cell.row}"
                            val = str(cell.value)
                            data[coord] = val
                
                sheets_data.append({
                    "id": idx + 1000,
                    "name": sheetname,
                    "data": data,
                    "numRows": max_r,
                    "numCols": max_c
                })
            return json.dumps(sheets_data)
        except Exception as e:
            logger.error(f"Error reading xlsx: {e}", exc_info=True)
            raise ValueError(f"Failed to parse XLSX into KroneSheet: {e}") from e

    @staticmethod
    def kronesheet_to_xlsx(json_str: str, file_path: str) -> bool:
        try:
            import openpyxl
            wb = openpyxl.Workbook()
            wb.remove(wb.active)
            
            sheets_data: List[Dict[str, Any]] = json.loads(json_str)
            for sheet_info in sheets_data:
                ws = wb.create_sheet(title=sheet_info.get("name", "Sheet"))
                data = sheet_info.get("data", {})
                for coord, val in data.items():
                    if str(val).startswith('='):
                        ws[coord] = val
                    else:
                        try:
                            ws[coord] = float(val) if '.' in str(val) else int(val)
                        except ValueError:
                            ws[coord] = val
            wb.save(file_path)
            return True
        except Exception as e:
            logger.error(f"Error saving xlsx: {e}", exc_info=True)
            raise ValueError(f"Failed to write KroneSheet to XLSX: {e}") from e

class kroneSlideConverter:
    @staticmethod
    def pptx_to_kroneslide(file_path: str) -> str:
        try:
            from pptx import Presentation
            import time
            prs = Presentation(file_path)
            slides_data: List[Dict[str, Any]] = []
            
            canvas_w = prs.slide_width if prs.slide_width else 9144000
            canvas_h = prs.slide_height if prs.slide_height else 5143500

            for slide in prs.slides:
                elements: List[Dict[str, Any]] = []
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        elements.append({
                            "id": f"el-{int(time.time()*1000)}-{len(elements)}",
                            "type": "text",
                            "content": shape.text,
                            "x": shape.left if shape.left else 0,
                            "y": shape.top if shape.top else 0,
                            "width": shape.width if shape.width else 2000000,
                            "height": shape.height if shape.height else 500000,
                            "fontSize": 24,
                            "color": "#ffffff",
                            "bold": False
                        })
                slides_data.append({
                    "id": f"slide-{int(time.time()*1000)}-{len(slides_data)}",
                    "elements": elements
                })
            
            if not slides_data:
                slides_data.append({"id": "default-1", "elements": []})
                
            return json.dumps({
                "canvas_width": canvas_w,
                "canvas_height": canvas_h,
                "slides": slides_data
            })
        except Exception as e:
            logger.error(f"Error reading pptx: {e}", exc_info=True)
            raise ValueError(f"Failed to parse PPTX into KroneSlide: {e}") from e

    @staticmethod
    def kroneslide_to_pptx(json_str: str, file_path: str) -> bool:
        try:
            from pptx import Presentation
            from pptx.util import Pt
            from pptx.dml.color import RGBColor
            
            data: Dict[str, Any] = json.loads(json_str)
            prs = Presentation()
            prs.slide_width = data.get("canvas_width", 9144000)
            prs.slide_height = data.get("canvas_height", 5143500)
            
            slides_data = data.get("slides", [])
            if not isinstance(slides_data, list):
                slides_data = data if isinstance(data, list) else []

            blank_slide_layout = prs.slide_layouts[6]
            
            for s_data in slides_data:
                slide = prs.slides.add_slide(blank_slide_layout)
                background = slide.background
                fill = background.fill
                fill.solid()
                fill.fore_color.rgb = RGBColor(0, 0, 0)
                
                for el in s_data.get("elements", []):
                    if el.get("type") == "text":
                        left = int(el.get("x", 0))
                        top = int(el.get("y", 0))
                        width = int(el.get("width", 2000000))
                        height = int(el.get("height", 500000))
                        
                        txBox = slide.shapes.add_textbox(left, top, width, height)
                        tf = txBox.text_frame
                        p = tf.add_paragraph()
                        p.text = el.get("content", "")
                        
                        font = p.font
                        font.size = Pt(el.get("fontSize", 24))
                        font.bold = el.get("bold", False)
                        
                        color_hex = str(el.get("color", "#ffffff")).lstrip('#')
                        if len(color_hex) == 6:
                            font.color.rgb = RGBColor(int(color_hex[0:2], 16), int(color_hex[2:4], 16), int(color_hex[4:6], 16))
                            
            prs.save(file_path)
            return True
        except Exception as e:
            logger.error(f"Error saving pptx: {e}", exc_info=True)
            raise ValueError(f"Failed to write KroneSlide to PPTX: {e}") from e
