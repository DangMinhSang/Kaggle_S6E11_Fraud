# Báo cáo môn học

`report.tex` là báo cáo LaTeX, dựng lại đúng định dạng của
`Mẫu báo cáo đồ án.pdf` (A4, một cột, lề 2 cm, font New Computer Modern —
cùng họ Computer Modern mà bản mẫu dùng, cỡ chữ 16/12/11/10 pt, tiêu đề hình
và bảng đặt dưới, nhãn `Hình N` / `Bảng N` in đậm).

## Biên dịch

**Bắt buộc dùng XeLaTeX hoặc LuaLaTeX** (pdfLaTeX không xử lý được tiếng Việt
với font OTF):

```bash
cd report
xelatex report.tex
xelatex report.tex        # lần hai để hyperref và số trang ổn định
```

Trên **Overleaf**: Menu → Compiler → **XeLaTeX**.

Không có TeX cài sẵn? Dùng `tectonic` (một binary tự chứa, tự tải gói cần thiết):

```bash
tectonic -X compile report.tex
```

## Cấu trúc

| tệp | nội dung |
|---|---|
| `report.tex` | toàn bộ báo cáo |
| `figures/*.png` | 7 hình, sinh bằng `make_figures.py` |
| `make_figures.py` | sinh lại toàn bộ hình từ `data/train.csv` |
| `make_numbers.py` | tính lại `numbers.json` (mọi con số trong báo cáo) |
| `numbers.json` | số liệu đã đo: vùng 0-fraud, tương quan đặc trưng, bảng điểm |
| `Mẫu báo cáo đồ án.pdf` | bản mẫu của giảng viên |

## Sinh lại số liệu và hình

```bash
py -3 -X utf8 report/make_numbers.py    # -> report/numbers.json
py -3 -X utf8 report/make_figures.py    # -> report/figures/*.png
```

Mọi con số trong báo cáo đều lấy từ `numbers.json`, nên nếu dữ liệu thay đổi
chỉ cần chạy lại hai script trên rồi biên dịch lại.

## Việc cần làm trước khi nộp

Trong `report.tex`, mục có nhãn `TODO — THAY THÔNG TIN NHÓM` ở phần khai báo
`\newcommand`: tên thành viên, mã số sinh viên, email, giảng viên hướng dẫn,
tên nhóm. Hiện đang để thông tin của nhóm 11 (chép từ bản mẫu) làm chỗ dự phòng.
