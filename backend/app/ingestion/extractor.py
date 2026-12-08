"""Structure-preserving extraction for heterogeneous project files."""

import ast
import configparser
import csv
import json
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Tuple
from xml.etree import ElementTree

import docx
import pypdf


class _VisibleHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.hidden = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1
        elif not self.hidden and tag in {"p", "div", "br", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


class DocumentExtractor:
    """Extract searchable text and metadata without discarding code/data structure."""

    TEXT_EXTENSIONS = {
        ".txt", ".md", ".log", ".py", ".js", ".jsx", ".ts", ".tsx",
        ".java", ".c", ".h", ".cpp", ".hpp", ".css", ".yaml", ".yml",
    }
    SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {
        ".pdf", ".docx", ".csv", ".xlsx", ".json", ".html", ".htm",
        ".xml", ".ini", ".cfg", ".conf",
    }

    @staticmethod
    def clean_text(text: str) -> str:
        if not text:
            return ""
        text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        return re.sub(r"\n{4,}", "\n\n\n", text).strip()

    @staticmethod
    def _meta(path: Path, kind: str, text: str, **extra) -> Dict[str, Any]:
        return {"source_type": kind, "file_name": path.name, "char_count": len(text),
                "word_count": len(text.split()), **extra}

    @classmethod
    def extract_txt(cls, path: Path) -> Tuple[str, Dict[str, Any]]:
        content = ""
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                content = path.read_text(encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        text = cls.clean_text(content)
        return text, cls._meta(path, path.suffix.lstrip(".") or "txt", text)

    @classmethod
    def extract_pdf(cls, path: Path) -> Tuple[str, Dict[str, Any]]:
        reader = pypdf.PdfReader(str(path))
        pages = []
        for number, page in enumerate(reader.pages, 1):
            content = cls.clean_text(page.extract_text() or "")
            if content:
                pages.append(f"[Page {number}]\n{content}")
        text = "\n\n".join(pages)
        return text, cls._meta(path, "pdf", text, page_count=len(reader.pages))

    @classmethod
    def extract_docx(cls, path: Path) -> Tuple[str, Dict[str, Any]]:
        document = docx.Document(str(path))
        blocks = [p.text for p in document.paragraphs if p.text.strip()]
        for number, table in enumerate(document.tables, 1):
            blocks.append(f"[Table {number}]")
            blocks.extend(" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows)
        text = cls.clean_text("\n\n".join(blocks))
        return text, cls._meta(path, "docx", text, paragraph_count=len(document.paragraphs),
                               table_count=len(document.tables))

    @classmethod
    def extract_csv(cls, path: Path) -> Tuple[str, Dict[str, Any]]:
        raw, _ = cls.extract_txt(path)
        rows = list(csv.reader(raw.splitlines()))
        if not rows:
            return "", cls._meta(path, "csv", "", row_count=0, columns=[])
        columns = rows[0]
        lines = [f"CSV schema ({len(columns)} columns): " + ", ".join(columns)]
        for row_number, row in enumerate(rows[1:], 1):
            values = [f"{columns[i] if i < len(columns) else f'column_{i + 1}'}={value}"
                      for i, value in enumerate(row)]
            lines.append(f"Row {row_number}: " + "; ".join(values))
        text = cls.clean_text("\n".join(lines))
        return text, cls._meta(path, "csv", text, row_count=len(rows) - 1, columns=columns)

    @classmethod
    def extract_json(cls, path: Path) -> Tuple[str, Dict[str, Any]]:
        raw, _ = cls.extract_txt(path)
        value, lines = json.loads(raw), []

        def flatten(item, prefix="root"):
            if isinstance(item, dict):
                for key, child in item.items():
                    flatten(child, f"{prefix}.{key}")
            elif isinstance(item, list):
                for index, child in enumerate(item):
                    flatten(child, f"{prefix}[{index}]")
            else:
                lines.append(f"{prefix} = {json.dumps(item, ensure_ascii=False)}")

        flatten(value)
        text = cls.clean_text("\n".join(lines))
        return text, cls._meta(path, "json", text, root_type=type(value).__name__)

    @classmethod
    def extract_html(cls, path: Path) -> Tuple[str, Dict[str, Any]]:
        raw, _ = cls.extract_txt(path)
        parser = _VisibleHTMLParser()
        parser.feed(raw)
        text = cls.clean_text("".join(parser.parts))
        return text, cls._meta(path, "html", text)

    @classmethod
    def extract_xml(cls, path: Path) -> Tuple[str, Dict[str, Any]]:
        root, lines = ElementTree.parse(path).getroot(), []

        def walk(node, prefix=""):
            current = f"{prefix}/{node.tag}"
            if node.attrib:
                lines.append(f"{current} attributes: " + ", ".join(f"{k}={v}" for k, v in node.attrib.items()))
            if node.text and node.text.strip():
                lines.append(f"{current} = {node.text.strip()}")
            for child in node:
                walk(child, current)

        walk(root)
        text = cls.clean_text("\n".join(lines))
        return text, cls._meta(path, "xml", text, root_element=root.tag)

    @classmethod
    def extract_ini(cls, path: Path) -> Tuple[str, Dict[str, Any]]:
        parser = configparser.ConfigParser(interpolation=None)
        parser.read(path, encoding="utf-8")
        text = cls.clean_text("\n".join(
            f"[{section}] {key} = {value}" for section in parser.sections() for key, value in parser.items(section)
        ))
        return text, cls._meta(path, "ini", text, sections=parser.sections())

    @classmethod
    def extract_python(cls, path: Path) -> Tuple[str, Dict[str, Any]]:
        raw, _ = cls.extract_txt(path)
        symbols = []
        try:
            for node in ast.walk(ast.parse(raw)):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    kind = "class" if isinstance(node, ast.ClassDef) else "function"
                    symbols.append(f"{kind} {node.name} (lines {node.lineno}-{getattr(node, 'end_lineno', node.lineno)})")
        except SyntaxError:
            pass
        text = cls.clean_text(f"File: {path.name}\nLanguage: Python\nSymbols:\n" +
                              "\n".join(symbols) + f"\n\nSource code:\n{raw}")
        return text, cls._meta(path, "python", text, symbol_count=len(symbols))

    @classmethod
    def extract_xlsx(cls, path: Path) -> Tuple[str, Dict[str, Any]]:
        """Read ordinary XLSX values directly from the OpenXML package."""
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
              "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
        with zipfile.ZipFile(path) as archive:
            shared = []
            if "xl/sharedStrings.xml" in archive.namelist():
                root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
                shared = ["".join(t.text or "" for t in si.findall(".//m:t", ns)) for si in root.findall("m:si", ns)]
            workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
            rels = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
            targets = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
            lines, sheet_count = [], 0
            for sheet in workbook.findall("m:sheets/m:sheet", ns):
                sheet_count += 1
                lines.append(f"[Worksheet: {sheet.attrib.get('name', f'Sheet{sheet_count}')}] ")
                rel_id = sheet.attrib.get(f"{{{ns['r']}}}id")
                target = targets[rel_id].lstrip("/")
                target = target if target.startswith("xl/") else f"xl/{target}"
                sheet_root = ElementTree.fromstring(archive.read(target))
                for row_number, row in enumerate(sheet_root.findall(".//m:sheetData/m:row", ns), 1):
                    cells = []
                    for cell in row.findall("m:c", ns):
                        node = cell.find("m:v", ns)
                        value = node.text if node is not None else ""
                        if cell.attrib.get("t") == "s" and value:
                            value = shared[int(value)]
                        cells.append(f"{cell.attrib.get('r', '')}={value}")
                    lines.append(f"Row {row_number}: " + "; ".join(cells))
        text = cls.clean_text("\n".join(lines))
        return text, cls._meta(path, "xlsx", text, sheet_count=sheet_count)

    @classmethod
    def extract(cls, path: Path) -> Tuple[str, Dict[str, Any]]:
        ext = path.suffix.lower()
        if ext not in cls.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type '{ext or '(none)'}'.")
        dispatch = {
            ".pdf": cls.extract_pdf, ".docx": cls.extract_docx, ".csv": cls.extract_csv,
            ".xlsx": cls.extract_xlsx, ".json": cls.extract_json, ".html": cls.extract_html,
            ".htm": cls.extract_html, ".xml": cls.extract_xml, ".ini": cls.extract_ini,
            ".cfg": cls.extract_ini, ".conf": cls.extract_ini, ".py": cls.extract_python,
        }
        return dispatch.get(ext, cls.extract_txt)(path)
