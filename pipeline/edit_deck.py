#!/usr/bin/env python
"""Правка презентации по замечаниям к промежуточной презентации НИР 3.
Источник — бекап (17 слайдов), результат — presentation.pdf (21 слайд).
Запуск с --dry только печатает раскладку; нужен PyMuPDF 2.x (pymupdf) и рисунок
results/pres/fig_transfer_ladder_slide.png (pipeline/fig_transfer_ladder.py).
Скрипт каждый раз собирает презентацию заново из бекапа: правки, сделанные в
presentation.pdf после 23.12.2026, нужно вносить и сюда, иначе они пропадут.
"""
import sys, re, pymupdf

ROOT = "/Users/fedor/Documents/projects/mipt/thesis/bio/"
SRC = ROOT + "presentation_backup_before_nir3_revision.pdf"
DST = ROOT + "presentation.pdf"
FIG_SLIDE = ROOT + "results/pres/fig_transfer_ladder_slide.png"
GH = "https://github.com/f-kravchenko/cftr-masters-thesis/blob/main/"
DRY = "--dry" in sys.argv
AR = "/System/Library/Fonts/Supplemental/"
FONT = {"reg": pymupdf.Font(fontfile=AR + "Arial.ttf"),
        "bold": pymupdf.Font(fontfile=AR + "Arial Bold.ttf"),
        "ital": pymupdf.Font(fontfile=AR + "Arial Italic.ttf"),
        "bi": pymupdf.Font(fontfile=AR + "Arial Bold Italic.ttf")}
BLUE = (0.0706, 0.1922, 0.5804)
INK = (0.102, 0.102, 0.102)
BLACK = (0.0, 0.0, 0.0)
WHITE = (1.0, 1.0, 1.0)
NEWCHARS = {}      # гарнитура -> множество записанных символов

def face_of(name):
    n = name.lower()
    if "bold" in n and "italic" in n: return "bi"
    if "bold" in n: return "bold"
    if "italic" in n: return "ital"
    return "reg"

class Pen:
    """Строки одного цвета на одной странице; записываются одним TextWriter."""
    def __init__(self, page, color, max_x=676.0):
        self.page, self.max_x, self.log = page, max_x, []
        self.tw = pymupdf.TextWriter(page.rect, color=color)
    def text(self, x, y, s, face="reg", size=15, max_x=None):
        s = re.sub(r"(\d),(\d)", r"\1.\2", s)      # десятичная точка — как в слайдах автора
        w = FONT[face].text_length(s, size)
        right = x + w
        assert right <= (max_x or self.max_x) + 0.5, ("широкая строка", s, round(right, 1))
        assert y <= 345.5, ("низко", s, y)
        self.log.append((y, x, round(right, 1), face, size, s))
        self.tw.append((x, y), s, font=FONT[face], fontsize=size)
        NEWCHARS.setdefault(face, set()).update(s)
    def wrap(self, x, y, s, face="reg", size=15, pitch=None, indent=0.0, max_x=None):
        """Перенос по пробелам. Возвращает (следующая базовая линия, число строк)."""
        pitch = pitch or round(size * 1.35, 1)
        limit = (max_x or self.max_x) - x
        lines = []
        for part in s.split("\n"):
            cur = ""
            for word in part.split(" "):
                t = (cur + " " + word) if cur else word
                if FONT[face].text_length(t, size) <= limit - (indent if lines else 0):
                    cur = t
                else:
                    assert cur, ("слово шире колонки", word)
                    lines.append(cur); cur = word
            lines.append(cur)
        for i, ln in enumerate(lines):
            self.text(x + (indent if i else 0), y + i * pitch, ln, face, size, max_x)
        return y + len(lines) * pitch, len(lines)
    def flush(self):
        if DRY:
            for y, x, r, face, size, s in sorted(self.log):
                print(f"    y={y:6.1f} x={x:5.1f}–{r:5.1f} {face:4s} {size:4.1f} | {s}")
            return
        self.tw.write_text(self.page)

def redact(page, rect):
    if DRY: return
    page.add_redact_annot(pymupdf.Rect(rect), fill=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)

def rebuild_tounicode(doc, xref, face):
    """Собственная таблица символов: код глифа -> Unicode для записанных символов."""
    f = FONT[face]
    items = {}
    for c in sorted(NEWCHARS[face]):
        g = f.has_glyph(ord(c))
        assert g, ("нет глифа", c)
        items.setdefault(g, ord(c))
    items = sorted(items.items())
    lines = ["/CIDInit /ProcSet findresource begin", "12 dict begin", "begincmap",
             "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
             "/CMapName /Adobe-Identity-UCS def", "/CMapType 2 def", "/WMode 0 def",
             "1 begincodespacerange", "<0000> <FFFF>", "endcodespacerange"]
    for i in range(0, len(items), 100):
        ch = items[i:i + 100]
        lines.append(f"{len(ch)} beginbfchar")
        lines += [f"<{g:04x}> <{cp:04x}>" for g, cp in ch]
        lines.append("endbfchar")
    lines += ["endcmap", "CMapName currentdict /CMap defineresource pop", "end", "end"]
    data = "\n".join(lines).encode("latin-1")
    old = doc.xref_get_key(xref, "ToUnicode")
    if old[0] == "xref":
        doc.update_stream(int(old[1].split()[0]), data)
    else:
        sx = doc.get_new_xref(); doc.update_object(sx, "<<>>"); doc.update_stream(sx, data)
        doc.xref_set_key(xref, "ToUnicode", f"{sx} 0 R")

doc = pymupdf.open(SRC)
src = pymupdf.open(SRC)
ORIG_FONTS = {f[0] for p in doc for f in p.get_fonts(full=True)}
TEMPLATE = 8                                   # страница «Задачи исследования» (белая, с логотипом)

# вставка четырёх новых слайдов (копия шаблона) — по возрастанию индексов
for start_at in [7, 12, 16, 17]:
    doc.insert_pdf(src, from_page=TEMPLATE, to_page=TEMPLATE, start_at=start_at)
assert len(doc) == 21
TITLES = ["Титул", "Контекст", "Схема", "Проблема и актуальность", "Проблема и новизна", "Вопрос",
          "Источники", "Теория", "Цель", "Задачи", "Гипотеза", "Методология", "Дизайн", "Данные",
          "Препараты", "Результаты", "Реальные данные", "Итоговая оценка", "Ограничения",
          "Ссылки", "Спасибо"]

def title(page, s):
    p = Pen(page, BLUE); p.text(36.2, 57.0, s, "bold", 28); p.flush()

def table(page, cols, header, rows, y0=112, rp=36, size=10.5, header_size=10.5, lh=12.8, bold_col0=True):
    """Таблица с волосяными линиями; cols — левые x столбцов (+ правая граница)."""
    hair = Pen(page, (0.80, 0.80, 0.80))
    hdr = Pen(page, BLACK)
    for i, h in enumerate(header):
        hdr.text(cols[i], y0, h, "bold", header_size, cols[i + 1] - 4)
    y = y0 + 6
    if not DRY:
        page.draw_line((cols[0], y), (cols[-1], y), color=(0.80, 0.80, 0.80), width=0.6)
    for r in rows:
        y += 13
        n_max = 1
        for i, cell in enumerate(r):
            body = Pen(page, BLACK)
            _, n = body.wrap(cols[i], y, cell, "bold" if (i == 0 and bold_col0) else "reg", size,
                             pitch=lh, max_x=cols[i + 1] - 4)
            body.flush()
            n_max = max(n_max, n)
        assert n_max <= 2, ("ячейка выше двух строк", r, n_max)
        y += rp - 13
        if not DRY and r is not rows[-1]:
            page.draw_line((cols[0], y), (cols[-1], y), color=(0.88, 0.88, 0.88), width=0.5)
    hdr.flush()
    return y

# ================= 5. Проблема и новизна =================
print("== слайд 5: новизна"); page = doc[4]
redact(page, (28, 150, 690, 233))
p = Pen(page, INK)
p.text(32.5, 165.6, "Новизна:", "bi", 15)
x0 = 32.5 + FONT["bi"].text_length("Новизна: ", 15)
ITEMS = ["1. Впервые измерена переносимость моделей readthrough на данные, которых не было в обучении: "
         "исключённый ген CFTR, новые препараты, независимые эксперименты. Показано, что точность лучшей "
         "модели TransStop (R² 0,94) воспроизводится формулой без последовательности (R² 0,83).",
         "2. Предложена многокомпонентная модель: сохранность мРНК, продолжение синтеза и функция белка "
         "оцениваются отдельно, а не только readthrough.",
         "3. Разработан протокол проверки без утечек и каталог (275 вариантов CFTR)."]
y = 165.6
for i, item in enumerate(ITEMS):
    y, n = p.wrap(x0 if i == 0 else 32.5, y, item, "ital", 15, pitch=19, indent=14)
    y += 8
p.flush()

# ================= 8. Теоретическая модель =================
print("== слайд 8: теория"); page = doc[7]
redact(page, (28, 28, 690, 345)); title(page, "Теория: три сомножителя результата")
p = Pen(page, BLUE); p.text(36.3, 92, "Результат = сохранность мРНК × продолжение синтеза × функция белка", "bold", 16); p.flush()
BOXES = [("1. Сохранность мРНК",
          "Стоп-кодон дальше 50–55 нуклеотидов от последнего стыка экзонов → мРНК разрушается (NMD). "
          "Без мРНК читать нечего.", "Сейчас: правило по аннотации транскрипта."),
         ("2. Продолжение синтеза",
          "У стоп-кодона рибосома выбирает: остановиться (фактор терминации) или вставить «почти подходящую» "
          "тРНК. Шанс второго зависит от типа стоп-кодона, соседних нуклеотидов и препарата.",
          "Сейчас: модель на репортёрных данных."),
         ("3. Функция белка",
          "Вместо стоп-кодона встаёт одна из 3–6 аминокислот. От того, какой именно, зависит, свернётся ли "
          "белок и будет ли работать.", "Сейчас: измеренные спектры вставок и функции, 9 вариантов.")]
for i, (head, body, now) in enumerate(BOXES):
    bx = [31, 248, 465][i]
    if not DRY:
        page.draw_rect(pymupdf.Rect(bx, 106, bx + 206, 272), color=(0.75, 0.82, 0.95), fill=(0.94, 0.965, 1.0), width=0.8)
    h = Pen(page, BLUE); h.text(bx + 8, 125, head, "bold", 13.5, bx + 200); h.flush()
    b = Pen(page, BLACK)
    y, _ = b.wrap(bx + 8, 143, body, "reg", 11.5, pitch=15.2, max_x=bx + 198)
    b.wrap(bx + 8, y + 3, now, "ital", 11.5, pitch=15.2, max_x=bx + 198)
    b.flush()
p = Pen(page, BLUE)
p.wrap(36.3, 293, "Модель, предсказывающая только продолжение синтеза, не предсказывает ответ пациента: "
     "только readthrough — ρ = 0,38, три сомножителя вместе — 0,74 (ответ 122 пациентов, Pranke 2018).",
     "bold", 12.5, pitch=16.5, max_x=676)
p.flush()
p = Pen(page, (0.0, 0.35, 0.8)); p.text(36.3, 340, "Подробно: docs/01_theoretical_analysis.md", "reg", 11.5); p.flush()

# ================= 9. Цель =================
print("== слайд 9: цель"); page = doc[8]
redact(page, (30, 95, 355, 282))
p = Pen(page, WHITE)
p.text(36.5, 116.3, "Цель:", "bold", 15)
x0 = 36.5 + FONT["bold"].text_length("Цель: ", 15)
p.wrap(x0, 116.3, "построить многокомпонентную модель — дообучить (файнтюнинг) модель readthrough и объединить "
      "её с оценкой сохранности мРНК и функции белка, — оценить переносимость предсказаний на новые "
      "варианты, гены, препараты и независимые экспериментальные данные и на её основе ранжировать варианты "
      "по ожидаемому эффекту (каталог).", "reg", 15, pitch=20.5, max_x=352)
p.flush()

# ================= 10. Задачи =================
print("== слайд 10: задачи"); page = doc[9]
redact(page, (28, 78, 690, 212))
TASKS = ["1. Систематизировать источники и собрать данные для обучения и независимой проверки.",
         "2. Построить лестницу моделей и воспроизвести TransStop из открытых весов.",
         "3. Провести файнтюнинг TransStop без CFTR-вариантов и проверить перенос.",
         "4. Измерить перенос без утечек и проверить предсказания на данных других лабораторий.",
         "5. Развить многокомпонентную модель: сохранность мРНК × readthrough × функция белка.",
         "6. Оценить итоговое качество и применимость модели, построить каталог CFTR."]
p = Pen(page, BLACK)
for i, t in enumerate(TASKS):
    p.text(36.3, 100 + i * 26.5, t, "reg", 14.5)
p.flush()

# ================= 11. Гипотеза =================
print("== слайд 11: гипотеза"); page = doc[10]
redact(page, (30, 80, 690, 345))
w = Pen(page, WHITE)
for y, s, face, size in [
    (100, "Главная гипотеза", "bold", 14),
    (123, "Модель, обученная без CFTR, предсказывает readthrough новых вариантов CFTR.", "reg", 13),
    (143, "Условия — должны выполниться оба (в скобках: что даёт самый простой способ):", "reg", 13),
    (163, "• совпадение предсказаний с экспериментом не ниже 0.55 (модель только на CFTR: 0.36);", "reg", 13),
    (183, "• лучший препарат угадан не реже чем в 55% случаев (правило «всегда DAP»: 43%).", "reg", 13),
    (217, "Новый препарат", "bold", 14),
    (237, "Условие для препарата, которого не было в обучении: не ниже 0.47 (75% от потолка 0.63).", "reg", 13),
    (271, "Частные гипотезы", "bold", 14),
    (291, "• Распад мРНК и функция белка: их учёт улучшает предсказание ответа органоидов и пациентов.", "reg", 13),
    (311, "• Новый препарат можно описать по химической структуре (условие: совпадение не ниже 0.42).", "reg", 13)]:
    w.text(64, y, s, face, size)
w.flush()

# ================= 13. Дизайн эксперимента =================
print("== слайд 13: дизайн"); page = doc[12]
redact(page, (28, 28, 690, 345)); title(page, "Дизайн эксперимента")
p = Pen(page, INK); p.text(36.3, 90, "Для каждой проверки: чего модель не видела в обучении, с чем её сравниваем и какой критерий.", "ital", 13); p.flush()
table(page, [31.5, 145, 300, 455, 676],
      ["Проверка", "Чего не было в обучении", "С чем сравниваем", "Критерий → результат"],
      [["Перенос на CFTR", "весь ген CFTR\n(76 вариантов)", "модель только на CFTR: 0,36\nправило «всегда DAP»: 43 %",
        "Spearman ≥ 0,55 и лучший препарат\n≥ 55 % → 0,63 и 59 % (p = 0,07)"],
       ["Перенос\nна новые гены", "целые гены\n(5 случайных делений)", "предел точности измерения\n0,88", "Spearman → 0,70 [0,70; 0,71]"],
       ["Новый препарат", "препарат целиком;\nкалибровка: 300 измерений", "без описания препарата: 0,47",
        "≥ 0,47 → 0,52 с калибровкой;\n0,14 без неё"],
       ["Другой эксперимент", "данные Mangkalaphiban 2024\nи Pranke 2018 целиком", "согласие двух экспериментов:\n0,79",
        "Spearman → 0,56; 0,39–0,57"],
       ["Многокомпонентная\nмодель", "10 вариантов, 122 пациента", "только readthrough: 0,38", "Spearman с ответом пациентов → 0,74"],
       ["Дообучение\nTransStop без CFTR", "ген CFTR", "готовая модель\nи наши модели", "запланировано"]],
      y0=112, rp=36)

# ================= 14. Данные =================
print("== слайд 14: данные"); page = doc[13]
redact(page, (28, 78, 690, 342))
DATA = ["Toledano 2024: 5 485 PTC × 8 препаратов — обучение и проверка",
        "Mangkalaphiban 2024: 13 CFTR-PTC, другой репортёр — внешняя проверка",
        "Pranke 2018: 15 PTC — readthrough, мРНК, функция канала, ответ пациентов",
        "Destoop 2026: 206 органоидов пациентов × ELX-02 — эндогенный ответ",
        "Thrasher 2026, Xue 2017, Premchandar 2024: спектры вставок и функция белка",
        "ClinVar и RefSeq NM_000492.4: панель нонсенс-вариантов CFTR и транскрипт",
        "GENCODE v47: признаки распада мРНК; TransStop (GitHub/HF): веса модели",
        "Все данные открытые; сборка — pipeline/build_dataset.py"]
p = Pen(page, BLACK)
y = 100.0
for d in DATA:
    p.text(38.2, y, "●", "reg", 16)
    y, n = p.wrap(65.2, y, d, "reg", 16, pitch=23, indent=27)
    y += 2.5
p.flush()

# ================= 17. Проверка на независимых данных =================
print("== слайд 17: реальные данные"); page = doc[16]
redact(page, (28, 28, 690, 345)); title(page, "Проверка на независимых данных")
p = Pen(page, INK); p.text(36.3, 90, "Модель обучена на данных Toledano 2024 без вариантов CFTR. Проверка — на данных других лабораторий.",
                         "ital", 12); p.flush()
table(page, [31.5, 300, 470, 676], ["Данные", "Что проверяем", "Результат"],
      [["Mangkalaphiban 2024: 13 вариантов CFTR, другой репортёр, G418", "порядок вариантов по readthrough",
        "ρ = 0,56; согласие самих двух экспериментов 0,79"],
       ["Pranke 2018: 15 вариантов CFTR, гентамицин", "порядок вариантов по readthrough",
        "для G418 ρ = 0,57 (p = 0,03);\nдля гентамицина ρ = 0,39 (p = 0,15)"],
       ["Pranke 2018: 122 пациента, 10 вариантов", "ответ на гентамицин и аталурен",
        "только readthrough: ρ = 0,38; три сомножителя: 0,74"],
       ["Destoop 2026: 206 органоидов пациентов, ELX-02", "эндогенный ответ по вариантам",
        "совпадения нет (−0,22; 7 вариантов)"],
       ["Linde 2007, Sanderlin 2022: уровни мРНК", "правило распада мРНК", "верно для 4 из 4 вариантов"]],
      y0=112, rp=38)
p = Pen(page, BLUE)
p.wrap(36.3, 318, "Вывод: продолжение синтеза модель предсказывает и в других экспериментах, но для ответа "
     "пациента нужны ещё сохранность мРНК и функция белка.", "bold", 12.5, pitch=16.5)
p.flush()

# ================= 18. Итоговая оценка =================
print("== слайд 18: итоговая оценка"); page = doc[17]
redact(page, (28, 28, 690, 345)); title(page, "Итоговая оценка качества модели")
if not DRY:
    page.insert_image(pymupdf.Rect(28, 84, 386, 335), filename=FIG_SLIDE)
X = 400.0
def block(y, head, items, size=10, pitch=12.8, gap=2.5):
    h = Pen(page, BLUE); h.text(X, y, head, "bold", 12, 676); h.flush()
    b = Pen(page, BLACK)
    y += 17
    for it in items:
        b.text(X, y, "●", "reg", size)
        y, n = b.wrap(X + 11, y, it, "reg", size, pitch=pitch, indent=11, max_x=676)
        assert n <= 2, ("пункт длиннее двух строк", it, n)
        y += gap
    b.flush()
    return y + 6
y = block(94, "Что модель умеет",
          ["ранжирует варианты нового гена: ρ = 0,63",
           "в двух других экспериментах с G418: 0,56 и 0,57",
           "лучший препарат: 70 % (правило «всегда DAP»: 43 %)\n(5 359 вариантов новых генов)",
           "в двух первых предсказаниях лучший препарат есть\nв 88 % случаев (у правила — 69 %)"])
y = block(y, "Чего модель не умеет",
          ["на 76 вариантах CFTR выбор препарата\nне лучше правила «всегда DAP» (p = 0,07)",
           "новый препарат без измерений: 0,14",
           "ответ пациента: одного readthrough мало"])
y = block(y, "Где применять",
          ["приоритизация вариантов и препаратов\nдля проверки в эксперименте",
           "не прогноз для пациента"])

# ================= 19. Ограничения =================
print("== слайд 19: ограничения"); page = doc[18]
redact(page, (28, 78, 690, 345))
p = Pen(page, BLACK)
y = 100.0
for t in ["● Одна репортёрная система (HEK293T); внешний тест — 13 вариантов: 0.555 при согласовании систем 0.786.",
          "● На органоидах (7 вариантов, ELX-02) репортёрный readthrough не предсказал ответ (−0.22).",
          "● 8 препаратов; ataluren и ELX-02 в данных отсутствуют.",
          "● Функция белка после readthrough известна для 9 вариантов; количественная оценка распада мРНК "
          "и дообучение TransStop без CFTR не сделаны."]:
    y, n = p.wrap(36.3, y, t, "reg", 15, pitch=20.5, indent=14)
    y += 7.5
p.wrap(36.3, 314, "Область обобщения: репортёрный readthrough в системах типа HEK293T — не клинический ответ.",
      "bold", 15, pitch=20.5)
p.flush()

# ================= 20. Ссылки =================
print("== слайд 20: ссылки"); page = doc[19]
redact(page, (28, 28, 708, 292))   # до правого края: точка 10-й ссылки стояла на x=694
REFS = ["1. Toledano I., Supek F., Lehner B. // Nature Genetics. 2024. 56(9):1914–1924.",
        "2. Haas N. et al. TransStop // bioRxiv 2025.08.29.672857 (preprint).",
        "3. Mangkalaphiban K. et al. // Nature Communications. 2024. 15:2486.",
        "4. Pranke I. et al. // ERJ Open Research. 2018. 4(1):00080-2017.",
        "5. Thrasher K. et al. // J. Cystic Fibrosis. 2026. 25(1):106–117.",
        "6. Destoop M. et al. // J. Cystic Fibrosis. 2026. doi:10.1016/j.jcf.2026.09.004",
        "7. Linde L. et al. // J. Clin. Invest. 2007. 117(3):683–692.",
        "8. Sanderlin E.J. et al. // Nature Communications. 2022. 13:2344.",
        "9. Veiner M. et al. NMDetective-AI // bioRxiv 2026.03.24.714003 (preprint).",
        "10. Konstan M.W. et al. // J. Cystic Fibros. 2020. 19(4):595–601 (ataluren).",
        "11. ClinVar (NCBI); RefSeq NM_000492.4 — панель нонсенс-вариантов CFTR."]
DOCS = ["Сверенный список источников (46): literature/29_bibliography_verified.md",
        "Теоретический анализ: docs/01_theoretical_analysis.md",
        "Описание доработок: docs/02_revision_after_intermediate_presentation.md"]
p = Pen(page, WHITE)
for i, r in enumerate(REFS):
    p.text(34, 44.8 + i * 18, r, "bold", 15, 690)
for i, r in enumerate(DOCS):
    p.text(34, 278.8 + i * 18, r, "bold", 14, 566)
p.flush()
if not DRY:
    for i, path in enumerate(["literature/29_bibliography_verified.md", "docs/01_theoretical_analysis.md",
                              "docs/02_revision_after_intermediate_presentation.md"]):
        r = pymupdf.Rect(34, 278.8 + i * 18 - 11, 34 + FONT["bold"].text_length(DOCS[i], 14), 278.8 + i * 18 + 3)
        page.insert_link({"kind": pymupdf.LINK_URI, "from": r, "uri": GH + path})

# ================= сохранение =================
if DRY:
    print("DRY RUN OK"); sys.exit(0)
doc.subset_fonts()
fixed = 0
for pg in doc:
    for f in pg.get_fonts(full=True):
        if f[0] in ORIG_FONTS:
            continue
        face = face_of(f[3])
        rebuild_tounicode(doc, f[0], face); fixed += 1
print("таблиц символов пересобрано:", fixed)
doc.save(DST, garbage=3, deflate=True)
doc.close()
chk = pymupdf.open(DST)
assert len(chk) == 21
for i, pg in enumerate(chk):
    t = pg.get_text()
    bad = [hex(ord(c)) for c in t if ord(c) in (0xA0, 0xAD, 0x37E)]
    assert not bad, (i + 1, bad)
print("OK ->", DST, len(chk), "страниц")
