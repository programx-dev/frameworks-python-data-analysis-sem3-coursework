"""Оформление сравнительных таблиц для отчёта."""

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo


def sheet(book, name, title, note, data, columns, fixed=1, prefix="RR"):
    """Столбцы заданы в порядке вывода. Числа сохраняются без округления."""
    ws = book.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0 if len(data) > 40 else 1
    ws.print_title_rows = "1:4"
    ws.freeze_panes = f"{get_column_letter(fixed + 1)}5"
    ws.sheet_properties.tabColor = "127760" if len(book.sheetnames) <= 3 else "23587A"
    for r, value, bg, fg, height in [(1, title, "15334D", "FFFFFF", 32),
                                     (2, note, "E5F2F1", "124436", 34)]:
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=len(columns))
        cell = ws.cell(r, 1, value)
        cell.font = Font(name="Calibri", bold=r == 1, size=15 if r == 1 else 11, color=fg)
        cell.fill = PatternFill("solid", fgColor=bg)
        cell.alignment = Alignment(vertical="center", wrap_text=True, indent=1)
        ws.row_dimensions[r].height = height
    ws.row_dimensions[3].height = 6
    ws.row_dimensions[4].height = 38
    for j, (field, label, width, fmt) in enumerate(columns, 1):
        col = get_column_letter(j)
        ws.column_dimensions[col].width = width
        head = ws.cell(4, j, label)
        head.font = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
        head.fill = PatternFill("solid", fgColor="20516C")
        head.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for i, value in enumerate(data[field].tolist(), 5):
            if pd.isna(value):
                raise ValueError(f"{name}, {field}, строка {i} без значения")
            cell = ws.cell(i, j, value)
            cell.font = Font(name="Calibri", bold=j <= fixed, size=11, color="17374D")
            cell.alignment = Alignment(horizontal="right" if fmt else "left", vertical="center", indent=1)
            if fmt:
                cell.number_format = fmt
            ws.row_dimensions[i].height = 21
    area = f"A4:{get_column_letter(len(columns))}{len(data) + 4}"
    table = Table(displayName=f"{prefix}_{len(book.sheetnames)}", ref=area)
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    ws.add_table(table)
