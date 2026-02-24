from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.templating import Jinja2Templates
from transformers import pipeline
import fitz  # PyMuPDF
from docx import Document
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
import os

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Load summarization model
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")


# ---------------- TEXT EXTRACTION FUNCTIONS ----------------

def extract_text_from_pdf(file_path):
    text = ""
    pdf = fitz.open(file_path)
    for page in pdf:
        text += page.get_text()
    return text


def extract_text_from_docx(file_path):
    doc = Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs])


# ---------------- HOME ROUTE ----------------

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ---------------- SUMMARIZE ROUTE ----------------

@app.post("/summarize", response_class=HTMLResponse)
async def summarize(
    request: Request,
    file: UploadFile = File(...),
    length: str = Form(...),
    format_type: str = Form(...)
):
    try:
        file_location = f"temp_{file.filename}"

        # Save file temporarily
        with open(file_location, "wb") as f:
            f.write(await file.read())

        # Extract text
        if file.filename.endswith(".pdf"):
            text = extract_text_from_pdf(file_location)
        elif file.filename.endswith(".docx"):
            text = extract_text_from_docx(file_location)
        elif file.filename.endswith(".txt"):
            with open(file_location, "r", encoding="utf-8") as f:
                text = f.read()
        else:
            os.remove(file_location)
            return templates.TemplateResponse(
                "index.html",
                {"request": request, "summary": "Unsupported file format."}
            )

        os.remove(file_location)

        if not text.strip():
            return templates.TemplateResponse(
                "index.html",
                {"request": request, "summary": "File contains no readable text."}
            )

        # Word count (original text)
        original_word_count = len(text.split())

        # Length control
        if length == "short":
            max_len, min_len = 80, 30
        elif length == "medium":
            max_len, min_len = 150, 60
        else:
            max_len, min_len = 300, 100

        # Generate summary
        summary_output = summarizer(
            text[:2000],  # limit long input
            max_length=max_len,
            min_length=min_len,
            do_sample=False
        )

        summary = summary_output[0]["summary_text"]

        # Bullet format
        if format_type == "bullet":
            sentences = summary.split(". ")
            summary = "\n".join([f"• {s.strip()}" for s in sentences if s])

        # Word count (summary)
        summary_word_count = len(summary.split())

        # Simple compression-based accuracy score
        compression_ratio = summary_word_count / original_word_count
        accuracy_score = round((1 - compression_ratio) * 100, 2)

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "summary": summary,
                "original_wc": original_word_count,
                "summary_wc": summary_word_count,
                "accuracy": accuracy_score
            }
        )

    except Exception as e:
        return templates.TemplateResponse(
            "index.html",
            {"request": request, "summary": f"Error occurred: {str(e)}"}
        )


# ---------------- DOWNLOAD PDF ROUTE ----------------

@app.post("/download")
async def download_pdf(summary_text: str = Form(...)):
    file_path = "summary.pdf"
    doc = SimpleDocTemplate(file_path)
    styles = getSampleStyleSheet()
    elements = []

    paragraphs = summary_text.split("\n")

    for para in paragraphs:
        elements.append(Paragraph(para, styles["Normal"]))
        elements.append(Spacer(1, 0.2 * inch))

    doc.build(elements)

    return FileResponse(
        file_path,
        media_type='application/pdf',
        filename="summary.pdf"
    )