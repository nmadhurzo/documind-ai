"""Build the evaluation corpus (evaluation/corpus/).

All documents are ORIGINAL and FICTIONAL (invented towns, organisations and
numbers). That's deliberate: the LLM cannot know these facts from training,
so a correct answer must come from retrieval, and faithfulness is measurable.

Two "distractor" documents reuse the same vocabulary with different numbers
(another town's water bulletin, another library's notice) to check that
retrieval picks the right document, not just the right topic.

Run from backend/:  python evaluation/build_corpus.py
"""

from pathlib import Path

import docx
import pymupdf
from docx.enum.text import WD_BREAK

CORPUS = Path(__file__).resolve().parent / "corpus"
BANGLA_FONT = Path("/System/Library/Fonts/KohinoorBangla.ttc")

RIVERBEND_PAGES = [
    "Riverbend Municipal Water Authority - Annual Report 2025\n\n"
    "Overview. The Riverbend Municipal Water Authority serves 182,000 residents across 14 districts. "
    "In 2025 the authority's main treatment plant at Kestrel Point processed an average of 4.2 million "
    "litres of water per day. The plant's maximum design capacity is 6 million litres per day.",
    "Water quality. Chlorine residual levels stayed between 0.2 and 0.5 mg/L in all 52 weekly samples, "
    "well below the national limit of 4 mg/L. Turbidity averaged 0.3 NTU. Two samples in August exceeded "
    "the iron guideline of 0.3 mg/L after heavy monsoon rains; both were resolved within 48 hours by "
    "flushing the mains in District 9.",
    "Infrastructure. The authority replaced 11.5 kilometres of cast-iron pipe in 2025, mostly in "
    "Districts 3 and 7. Non-revenue water, meaning water lost to leaks or unbilled use, fell from "
    "31 percent in 2024 to 24 percent in 2025. A new membrane filtration unit will be installed at "
    "Kestrel Point in March 2027 at an estimated cost of 12 million taka.",
    "Finance and customer service. Total operating revenue was 96 million taka and operating costs were "
    "88 million taka. The average household bill rose by 6 percent. The customer helpline received "
    "9,340 calls; the most common complaint was low water pressure in hillside areas. Chief Engineer "
    "Farhana Kabir will present the 2026 investment plan to the city council in June.",
]

HILLCREST_TXT = (
    "Hillcrest Water Board - Quarterly Bulletin\n\n"
    "Hillcrest serves 64,000 residents. Its treatment plant processed 1.1 million litres of water per day "
    "this quarter. Chlorine residual averaged 0.8 mg/L. A new filtration unit was installed in 2024 at a "
    "cost of 5 million taka. Leak losses were 29 percent. The board's helpline received 2,100 calls, "
    "mostly about billing errors."
)

HANDBOOK_PAGES = [
    "Nodi Tech Employee Handbook (2026 edition)\n\n"
    "Working hours. Standard working hours are 9:30 to 17:30, Sunday to Thursday. Employees may work "
    "from home up to two days per week after completing their three-month probation period. Core "
    "collaboration hours, when everyone must be reachable, are 11:00 to 15:00.",
    "Leave. Full-time employees receive 18 days of paid annual leave per year, plus 10 days of sick "
    "leave. Unused annual leave of up to 5 days can be carried over to the next year. Parental leave is "
    "16 weeks for the primary caregiver and 4 weeks for the secondary caregiver, fully paid.",
    "Equipment and security. Every employee receives a laptop, which must be encrypted with the "
    "company's disk encryption tool. Passwords must be at least 14 characters long and are rotated only "
    "after a suspected compromise. Lost devices must be reported to the IT desk within 2 hours. The "
    "annual learning budget is 40,000 taka per employee for courses, books and conferences.",
]

SOBUJPUR_PAGES = [
    "সবুজপুর কমিউনিটি স্বাস্থ্য কর্মসূচি: ২০২৫ সালের প্রতিবেদন\n\n"
    "সবুজপুর ইউনিয়নের ৯টি গ্রামে মোট ২৩,৫০০ জন মানুষ এই কর্মসূচির আওতায় আছেন। কর্মসূচিতে ৩৮ জন "
    "কমিউনিটি স্বাস্থ্যকর্মী কাজ করেন, যাঁরা প্রতি মাসে প্রতিটি পরিবারে অন্তত একবার যান। ২০২৫ সালে "
    "শিশুদের টিকাদানের হার ৮৮ শতাংশ থেকে বেড়ে ৯৪ শতাংশ হয়েছে।",
    "মাতৃস্বাস্থ্য বিভাগে ২০২৫ সালে ৬১২ জন গর্ভবতী নারী অন্তত চারবার প্রসবপূর্ব সেবা নিয়েছেন। "
    "স্বাস্থ্যকেন্দ্রে প্রসবের হার ৭১ শতাংশে পৌঁছেছে। কর্মসূচির বার্ষিক বাজেট ছিল ১ কোটি ৪০ লাখ টাকা, "
    "যার বেশিরভাগ এসেছে জেলা পরিষদ ও একটি স্থানীয় সমবায় থেকে। ২০২৬ সালে একটি ভ্রাম্যমাণ চক্ষু "
    "চিকিৎসা ক্যাম্প চালু করার পরিকল্পনা রয়েছে।",
]

MEGHNA_PAGES = [
    "মেঘনা পাবলিক লাইব্রেরি বার্ষিক বিবরণী ২০২৫। লাইব্রেরিটি ১৯৬৮ সালে প্রতিষ্ঠিত হয়। বর্তমানে "
    "সংগ্রহে ৪২,০০০টি বই আছে, যার মধ্যে ৯,৫০০টি ইংরেজি বই। লাইব্রেরি শনিবার থেকে বৃহস্পতিবার "
    "সকাল ৯টা থেকে রাত ৮টা পর্যন্ত খোলা থাকে এবং শুক্রবার বন্ধ থাকে।",
    "২০২৫ সালে নিবন্ধিত সদস্য সংখ্যা ছিল ৫,২০০ জন। বার্ষিক সদস্য ফি ৩০০ টাকা, তবে শিক্ষার্থীদের "
    "জন্য ফি ১০০ টাকা। লাইব্রেরির নতুন ডিজিটাল কর্নারে ২০টি কম্পিউটার আছে। প্রধান গ্রন্থাগারিক "
    "মাহমুদা আক্তার জানান, ২০২৬ সালে শিশুদের জন্য একটি আলাদা পাঠকক্ষ খোলা হবে।",
]

PADMA_NOTICE_TXT = (
    "পদ্মা পাঠাগার: সদস্যদের জন্য নোটিশ\n\n"
    "পদ্মা পাঠাগার শুক্রবারও খোলা থাকবে, সকাল ১০টা থেকে সন্ধ্যা ৬টা পর্যন্ত। বার্ষিক সদস্য ফি ৫০০ টাকা। "
    "পাঠাগারে ১২টি কম্পিউটার আছে।"
)


def english_pdf(path: Path, pages: list[str]) -> None:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(60, 60, 540, 780), text, fontsize=11, fontname="helv")
    document.save(path)


def bangla_pdf(path: Path, pages: list[str]) -> None:
    """Rendered with a font whose conjuncts lack Unicode mappings -> exercises OCR."""
    document = pymupdf.open()
    css = (
        f"@font-face {{font-family: bn; src: url('{BANGLA_FONT.name}');}} "
        "body {font-family: bn; font-size: 15px; line-height: 1.6;}"
    )
    archive = pymupdf.Archive(str(BANGLA_FONT.parent))
    for text in pages:
        page = document.new_page()
        page.insert_htmlbox(pymupdf.Rect(60, 60, 540, 780), f"<p>{text}</p>", css=css, archive=archive)
    document.save(path)


def word_document(path: Path, pages: list[str]) -> None:
    document = docx.Document()
    for i, text in enumerate(pages):
        for paragraph in text.split("\n\n"):
            document.add_paragraph(paragraph)
        if i < len(pages) - 1:
            document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    document.save(path)


if __name__ == "__main__":
    CORPUS.mkdir(exist_ok=True)
    english_pdf(CORPUS / "riverbend_water_report_2025.pdf", RIVERBEND_PAGES)
    (CORPUS / "hillcrest_water_bulletin.txt").write_text(HILLCREST_TXT, encoding="utf-8")
    word_document(CORPUS / "nodi_tech_employee_handbook.docx", HANDBOOK_PAGES)
    word_document(CORPUS / "sobujpur_health_report_bn.docx", SOBUJPUR_PAGES)
    bangla_pdf(CORPUS / "meghna_library_report_bn.pdf", MEGHNA_PAGES)
    (CORPUS / "padma_library_notice_bn.txt").write_text(PADMA_NOTICE_TXT, encoding="utf-8")
    for path in sorted(CORPUS.iterdir()):
        print(f"{path.name:40} {path.stat().st_size:>8,} bytes")
