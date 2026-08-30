import io
import re
import csv
import json
import os
import base64
import requests
from datetime import datetime
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, StreamingResponse, Response
import numpy as np
import cv2
import easyocr
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

app = FastAPI(title="MetriScan AI - Universal Product Inspector")

print("Loading Fast Multi-Language EasyOCR Model...")
reader = easyocr.Reader(['en', 'hi'], gpu=False)
print("EasyOCR Loaded Successfully!")

HISTORY_FILE = "scan_history.json"

# Helper function: Convert Lat/Lng to Area & City Name
def get_area_name(lat: float, lng: float) -> str:
    try:
        url = f"https://nominatim.openstreetmap.org/reverse?lat={lat}&lon={lng}&format=json"
        headers = {'User-Agent': 'MetriScanAI/1.0'}
        response = requests.get(url, headers=headers, timeout=3)
        if response.status_code == 200:
            data = response.json()
            address = data.get("address", {})
            suburb = address.get("suburb") or address.get("neighbourhood") or address.get("residential") or address.get("road")
            city = address.get("city") or address.get("town") or address.get("village") or address.get("county")
            state = address.get("state")
            
            parts = [p for p in [suburb, city, state] if p]
            if parts:
                return ", ".join(parts)
    except Exception as e:
        print(f"Reverse geocoding error: {e}")
    return f"Lat: {lat:.4f}, Lng: {lng:.4f}"

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def save_history(history_data):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history_data, f, indent=4, ensure_ascii=False)

scan_history = load_history()

last_scan_data = {
    "score": 0,
    "is_expired": False,
    "details": {
        "MRP Declaration": False,
        "Net Quantity / Size": False,
        "Mfg / Pkd Date": False,
        "Customer Care Info": False,
        "Manufacturer / Importer Details": False
    },
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "fssai_no": "Not Applicable (General Product)",
    "location": "Nagpur, MH",
    "lat": 21.1458,
    "lng": 79.0882
}

def check_expiration_smart(full_text):
    current_date = datetime.now()
    current_year = current_date.year

    date_matches = re.findall(r'(\d{1,2})[\/\.\-](\d{1,2})[\/\.\-](\d{2}|\d{4})', full_text)
    for day_str, month_str, year_str in date_matches:
        exp_year = int("20" + year_str) if len(year_str) == 2 else int(year_str)
        exp_month = int(month_str)
        exp_day = int(day_str)

        if 1 <= exp_month <= 12 and 1 <= exp_day <= 31:
            if exp_year < current_year:
                return True
            elif exp_year == current_year:
                if current_date.month > exp_month:
                    return True
                elif current_date.month == exp_month and current_date.day > exp_day:
                    return True
    return False

@app.get("/", response_class=HTMLResponse)
def read_root():
    if os.path.exists("index.html"):
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>MetriScan AI Backend API Running</h1>"

@app.post("/scan")
async def scan_label(
    file: UploadFile = File(...),
    lat: float = Form(21.1458),
    lng: float = Form(79.0882),
    location_name: str = Form(None)
):
    global last_scan_data, scan_history
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return {"error": "Invalid image file uploaded"}

    # Resize image for fast execution
    h, w = img.shape[:2]
    target_w = 640
    scale = target_w / float(w)
    target_h = int(h * scale)
    fast_img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

    gray = cv2.cvtColor(fast_img, cv2.COLOR_BGR2GRAY)
    ocr_results = reader.readtext(gray, detail=0, paragraph=False)
    
    full_text = " ".join(ocr_results).lower()

    _, buffer = cv2.imencode('.jpg', fast_img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    # Universal Legal Metrology Parameter Detection
    has_mrp = bool(re.search(r'(mrp|rs|incl|price|usp|₹|tax|taxes|मूल्य|कीमत|\d+)', full_text))
    has_qty = bool(re.search(r'(net|qty|quantity|weight|wt|ml|gm|g|kg|l|litre|pouch|pack|size|units|pcs|n|dimension|cm|mm|m|मात्रा|वजन|ग्राम|लीटर)', full_text))
    has_date = bool(re.search(r'(mfg|exp|pkd|packed|use|by|date|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|\d{2}|\d{4}|तिथि|दिनांक|अवधि)', full_text))
    has_customer = bool(re.search(r'(care|customer|email|tel|phone|consumer|feedback|helpline|www|com|call|1800|toll|free|संपर्क|कस्टमर|\d{5,})', full_text))
    has_mfr = bool(re.search(r'(mfd|mfgr|manufactured|packed|marketed|imported|by|address|pvt|ltd|inc|co|corp|street|plot|road|area|ind|estate|nagar|haryana|maharashtra|delhi|mumbai|bengaluru|nagpur|india|origin|पता|निर्माता)', full_text))

    # Optional FSSAI Detection (Only for Food Products)
    fssai_match = re.search(r'(fssai|lic|licence|license)?[\s\:\#-]*(\d{14})', full_text)
    if fssai_match and len(fssai_match.group(2)) == 14:
        fssai_no = fssai_match.group(2)
    elif "fssai" in full_text:
        fssai_no = "Detected (Food Product)"
    else:
        fssai_no = "N/A (General Packaged Commodity)"

    is_expired = check_expiration_smart(full_text)

    # 5 Mandatory Parameters Scoring (20% each)
    score = 0
    if has_mrp: score += 20
    if has_qty: score += 20
    if has_date: score += 20
    if has_customer: score += 20
    if has_mfr: score += 20

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Dynamic Reverse Geocoding: Get Real Area Name
    if location_name and not location_name.startswith("Lat:"):
        current_location = location_name
    else:
        current_location = get_area_name(lat, lng)

    last_scan_data = {
        "score": score,
        "is_expired": is_expired,
        "fssai_no": fssai_no,
        "details": {
            "MRP Declaration": has_mrp,
            "Net Quantity / Size": has_qty,
            "Mfg / Pkd Date": has_date,
            "Customer Care Info": has_customer,
            "Manufacturer / Importer Details": has_mfr
        },
        "timestamp": timestamp,
        "location": current_location,
        "lat": lat,
        "lng": lng
    }

    status_text = "EXPIRED" if is_expired else ("COMPLIANT" if score == 100 else "NON-COMPLIANT")
    history_entry = {
        "id": len(scan_history) + 1,
        "timestamp": timestamp,
        "filename": file.filename if file.filename else "Live_Camera_Scan.jpg",
        "score": f"{score}%",
        "status": status_text,
        "fssai": fssai_no,
        "location": current_location,
        "lat": lat,
        "lng": lng
    }
    scan_history.insert(0, history_entry)
    save_history(scan_history)

    response_payload = dict(last_scan_data)
    response_payload["annotated_image"] = f"data:image/jpeg;base64,{img_base64}"
    response_payload["history"] = scan_history
    
    return response_payload

@app.get("/history")
def get_history():
    return {"history": scan_history}

@app.get("/download-report")
def download_report():
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    
    story = []

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Title'],
        fontName='Helvetica-Bold',
        fontSize=20,
        textColor=colors.HexColor('#0d1117'),
        alignment=0,
        spaceAfter=15
    )
    story.append(Paragraph("MetriScan AI — Packaged Commodity Audit Report", title_style))
    story.append(Spacer(1, 10))

    status_color = colors.HexColor('#2ea043') if last_scan_data['score'] == 100 else colors.HexColor('#da3633')
    status_str = "EXPIRED" if last_scan_data['is_expired'] else ("COMPLIANT (100%)" if last_scan_data['score'] == 100 else f"NON-COMPLIANT ({last_scan_data['score']}%)")

    meta_data = [
        [Paragraph("<b>Timestamp:</b>", styles['Normal']), Paragraph(last_scan_data['timestamp'], styles['Normal'])],
        [Paragraph("<b>Location / Area Name:</b>", styles['Normal']), Paragraph(f"{last_scan_data.get('location')} (Lat: {last_scan_data.get('lat')}, Lng: {last_scan_data.get('lng')})", styles['Normal'])],
        [Paragraph("<b>Legal Audit Status:</b>", styles['Normal']), Paragraph(f"<font color='{status_color.hexval()}'><b>{status_str}</b></font>", styles['Normal'])],
        [Paragraph("<b>FSSAI License (If Food):</b>", styles['Normal']), Paragraph(last_scan_data['fssai_no'], styles['Normal'])],
    ]
    meta_table = Table(meta_data, colWidths=[160, 340])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f6f8fa')),
        ('PADDING', (0,0), (-1,-1), 8),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#d0d7de')),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 20))

    story.append(Paragraph("<b>Legal Metrology Mandatory Declarations Checklist</b>", styles['Heading2']))
    story.append(Spacer(1, 10))

    breakdown_data = [["Rule / Parameter Name", "Audit Status"]]
    for param, result in last_scan_data['details'].items():
        res_label = "PASS (VERIFIED)" if result else "FAIL (MISSING)"
        res_color = "#2ea043" if result else "#da3633"
        breakdown_data.append([param, f"<font color='{res_color}'><b>{res_label}</b></font>"])

    breakdown_table_data = [[Paragraph(cell, styles['Normal']) for cell in row] for row in breakdown_data]
    breakdown_table = Table(breakdown_table_data, colWidths=[320, 180])
    breakdown_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1f6feb')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('PADDING', (0,0), (-1,-1), 8),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#d0d7de')),
    ]))
    story.append(breakdown_table)
    story.append(Spacer(1, 30))

    footer_text = Paragraph("<i>Report Automatically Generated by MetriScan AI Legal Metrology Audit System.</i>", styles['Italic'])
    story.append(footer_text)

    doc.build(story)
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="application/pdf", headers={"Content-Disposition": "attachment; filename=Legal_Metrology_Inspection_Report.pdf"})

@app.get("/download-csv")
def download_csv():
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Scan ID", "Timestamp", "Location / Area Name", "File Name", "Compliance Score", "Status", "FSSAI Info", "Latitude", "Longitude"])
    
    current_history = load_history()
    for row in current_history:
        writer.writerow([
            row["id"], 
            row["timestamp"], 
            row.get("location", "N/A"), 
            row["filename"], 
            row["score"], 
            row["status"], 
            row["fssai"],
            row.get("lat", 0.0),
            row.get("lng", 0.0)
        ])
        
    output.seek(0)
    return Response(content=output.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=MetriScan_Audit_History.csv"})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)