"""Write read-only analytical tables as portable OOXML without an Excel runtime."""

import math
import re
from xml.sax.saxutils import escape, quoteattr
from zipfile import ZIP_DEFLATED, ZipFile

from ..dataset import dumps

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
RELS = "http://schemas.openxmlformats.org/package/2006/relationships"
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
CONTENT = "http://schemas.openxmlformats.org/package/2006/content-types"
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
INVALID = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
EXCEL_ESCAPE = re.compile(r"_x[0-9a-fA-F]{4}_")
TRUNCATED = " … [Excel 한도 초과 · analysis_results.json에서 원문 확인]"

STYLES = f"""<styleSheet xmlns="{MAIN}">
<fonts count="3"><font><sz val="11"/><name val="Malgun Gothic"/><color rgb="FF233B50"/></font>
<font><b/><sz val="11"/><name val="Malgun Gothic"/><color rgb="FF233B50"/></font>
<font><b/><sz val="16"/><name val="Malgun Gothic"/><color rgb="FF233B50"/></font></fonts>
<fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFE8EFF5"/><bgColor indexed="64"/></patternFill></fill></fills>
<borders count="2"><border><left/><right/><top/><bottom/><diagonal/></border>
<border><left/><right/><top/><bottom style="thin"><color rgb="FFB2C7D7"/></bottom><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="5"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyAlignment="1">
<alignment horizontal="center" vertical="center" wrapText="1"/></xf>
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1">
<alignment vertical="top" wrapText="1"/></xf>
<xf numFmtId="0" fontId="2" fillId="0" borderId="1" xfId="0"/>
<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0"/></cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>"""


def _column(n):
    result = ""
    while n:
        n, remainder = divmod(n - 1, 26)
        result = chr(65 + remainder) + result
    return result


def _as_text(value):
    if value is None:
        return "N/A"
    if isinstance(value, (dict, list, tuple)):
        return dumps(value)
    return str(value)


def _text(value):
    value = EXCEL_ESCAPE.sub(lambda m: "_x005F_" + m[0][1:], INVALID.sub("\ufffd", _as_text(value)))
    data = value.encode("utf-16-le")
    if len(data) > 65_534:
        keep = 65_534 - len(TRUNCATED.encode("utf-16-le"))
        value = data[:keep].decode("utf-16-le", "ignore") + TRUNCATED
    return escape(value).replace("\r", "&#13;")


def _cell(ref, value, style=0):
    if type(value) is bool:
        return f'<c r="{ref}" s="{style}" t="b"><v>{int(value)}</v></c>'
    if type(value) is int or type(value) is float and math.isfinite(value):
        return f'<c r="{ref}" s="{style}"><v>{value}</v></c>'
    return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{_text(value)}</t></is></c>'


def _sheet(name, rows, status):
    headings = list(dict.fromkeys(k for row in rows for k in row)) or ["status"]
    rows = rows or [{"status": "N/A"}]
    last_col = _column(len(headings) + 1)
    columns = ['<col min="1" max="1" width="2.83" customWidth="1"/>']
    for i, field in enumerate(headings, 2):
        sample = [_as_text(row.get(field)) for row in rows[:120]]
        width = max(13, min(62, max(len(field) + 3, *(len(s) + 2 for s in sample))))
        columns.append(f'<col min="{i}" max="{i}" width="{width}" customWidth="1"/>')
    yield f'{XML}<worksheet xmlns="{MAIN}"><sheetViews><sheetView showGridLines="0" workbookViewId="0">'
    yield '<pane ySplit="5" topLeftCell="B6" activePane="bottomLeft" state="frozen"/>'
    yield '<selection pane="bottomLeft" activeCell="B6" sqref="B6"/></sheetView></sheetViews>'
    yield f'<sheetFormatPr defaultRowHeight="16"/><cols>{"".join(columns)}</cols><sheetData>'
    yield f'<row r="2" ht="25" customHeight="1">{_cell("A2", "x")}{_cell("B2", name, 3)}'
    yield "".join(f'<c r="{_column(i)}2" s="4"/>' for i in range(3, len(headings) + 2)) + "</row>"
    yield f'<row r="3">{_cell("B3", status)}</row>'
    yield '<row r="5" ht="31" customHeight="1">'
    yield "".join(_cell(_column(i) + "5", v, 1) for i, v in enumerate(headings, 2)) + "</row>"
    for n, row in enumerate(rows, 6):
        values = [row.get(k) for k in headings]
        long = max((len(v) + 62 * v.count("\n") for v in values if isinstance(v, str)), default=0)
        height = min(105, 16 * max(1, math.ceil(long / 58)))
        yield f'<row r="{n}" ht="{height}" customHeight="1">'
        yield "".join(_cell(_column(i) + str(n), v, 2 if isinstance(v, (str, dict, list, tuple)) else 0)
                      for i, v in enumerate(values, 2))
        yield "</row>"
    yield f'</sheetData><autoFilter ref="B5:{last_col}{len(rows) + 5}"/></worksheet>'


def write_xlsx(path, sheets, status):
    entries = list(enumerate(sheets.items(), 1))
    workbook_sheets = "".join(f'<sheet name={quoteattr(name)} sheetId="{i}" r:id="rId{i}"/>'
                              for i, (name, _) in entries)
    relationships = "".join(f'<Relationship Id="rId{i}" Type="{OFFICE}/worksheet" Target="worksheets/sheet{i}.xml"/>'
                            for i, _ in entries)
    ctypes = "".join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.'
                     'openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i, _ in entries)
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as book:
        book.writestr("[Content_Types].xml", f'{XML}<Types xmlns="{CONTENT}">'
                      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                      '<Default Extension="xml" ContentType="application/xml"/>'
                      '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.'
                      'spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.'
                      f'openxmlformats-officedocument.spreadsheetml.styles+xml"/>{ctypes}</Types>')
        book.writestr("_rels/.rels", f'{XML}<Relationships xmlns="{RELS}">'
                      f'<Relationship Id="rId1" Type="{OFFICE}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        book.writestr("xl/workbook.xml", f'{XML}<workbook xmlns="{MAIN}" xmlns:r="{OFFICE}">'
                      f'<bookViews><workbookView/></bookViews><sheets>{workbook_sheets}</sheets></workbook>')
        book.writestr("xl/_rels/workbook.xml.rels", f'{XML}<Relationships xmlns="{RELS}">{relationships}'
                      f'<Relationship Id="rId{len(entries) + 1}" Type="{OFFICE}/styles" Target="styles.xml"/></Relationships>')
        book.writestr("xl/styles.xml", XML + STYLES)
        for i, (name, rows) in entries:
            with book.open(f"xl/worksheets/sheet{i}.xml", "w") as sheet:
                for part in _sheet(name, rows, status):
                    sheet.write(part.encode("utf-8"))
