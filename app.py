# -*- coding: utf-8 -*-
"""
app.py — EBDA & Kobo Farm QA Audit Dashboard
Streamlit Cloud & Local Deployment Entry Point
Full Feature Set:
- Secure Login & Team Management (Mohamed, Mansy, Haidy, Islam)
- Live Kobo API & Airtable Integration with Secrets Auto-Detection
- Multi-Criteria Search & Filter (Farm ID, Name, Status, Validation, Reviewer, Gov)
- Automated Fair Work Distribution + Instant Farm Reassignment
- All-in-One Consolidated Farm Audit Dashboard
- Tree Counts (Engineer vs Perimeter Forecast vs AI Satellite Estimate)
- Satellite Boundary Image & Interactive Folium Map
- Full Kobo Photos Gallery with Individual Decisions (OK/Reject/Modify) and Comment Input
- PGS Rules Engine & Excel Export
"""

import os
import re
import datetime
from io import BytesIO
from typing import Dict, List, Any, Optional, Tuple

import openpyxl
import pandas as pd
import requests
from PIL import Image
import streamlit as st
from folium import Map, Polygon as FoliumPolygon, Marker, TileLayer, CircleMarker
from streamlit_folium import st_folium

import access_control
import sessions as session_store
import farm_qa_core as core
import pgs_rules as pgs
import team_store as store
import work_divider as wd

st.set_page_config(
    page_title="EBDA & Kobo — Farm QA Audit",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _st_version_tuple() -> tuple:
    try:
        parts = str(getattr(st, "__version__", "1.41.0")).split(".")
        return tuple(int(re.sub(r"\D.*", "", p) or 0) for p in parts[:2])
    except Exception:
        return (1, 41)


_USE_NEW_WIDTH_API = _st_version_tuple() >= (1, 50)
_STRETCH_KW: Dict[str, Any] = {"width": "stretch"} if _USE_NEW_WIDTH_API else {"use_container_width": True}

# Custom RTL & Modern Arabic Typography Styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Cairo', sans-serif;
        direction: rtl;
        text-align: right;
    }
    .stMetric {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 12px;
    }
    .login-box {
        max-width: 440px;
        margin: 60px auto;
        padding: 30px;
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 14px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    }
    .badge-approved { background-color: #10b981; color: white; padding: 3px 10px; border-radius: 6px; font-weight: bold; }
    .badge-conditional { background-color: #f59e0b; color: white; padding: 3px 10px; border-radius: 6px; font-weight: bold; }
    .badge-rejected { background-color: #ef4444; color: white; padding: 3px 10px; border-radius: 6px; font-weight: bold; }
    .badge-pending { background-color: #6b7280; color: white; padding: 3px 10px; border-radius: 6px; font-weight: bold; }
    div.block-container { padding-top: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def safe_image(img_or_url: Any, caption: Optional[str] = None):
    """
    Safely renders image in Streamlit across all versions without throwing
    TypeError on deprecated width kwargs or UnidentifiedImageError on corrupt payloads.
    """
    if img_or_url is None:
        return
    try:
        st.image(img_or_url, caption=caption, **_STRETCH_KW)
    except TypeError:
        try:
            st.image(img_or_url, caption=caption)
        except Exception as e:
            st.caption(f"تعذر عرض الصورة: {e}")
    except Exception as e:
        st.caption(f"تعذر عرض الصورة: {e}")


def get_secret(key: str, default: str = "") -> str:
    """
    Safely extracts credentials from st.secrets across all possible nesting patterns
    without throwing KeyError or AttributeError.
    """
    try:
        if not hasattr(st, "secrets"):
            return default
        if key in st.secrets:
            return str(st.secrets[key]).strip()
        low_key = key.lower()
        if low_key in st.secrets:
            return str(st.secrets[low_key]).strip()

        for section in st.secrets:
            sec_val = st.secrets[section]
            if isinstance(sec_val, dict):
                if key in sec_val:
                    return str(sec_val[key]).strip()
                if low_key in sec_val:
                    return str(sec_val[low_key]).strip()
                if "kobo" in section.lower() and "token" in sec_val:
                    if "TOKEN" in key:
                        return str(sec_val["token"]).strip()
                if "airtable" in section.lower():
                    if "KEY" in key and "api_key" in sec_val:
                        return str(sec_val["api_key"]).strip()
                    if "BASE" in key and "base_id" in sec_val:
                        return str(sec_val["base_id"]).strip()
                    if "TABLE" in key and "table_name" in sec_val:
                        return str(sec_val["table_name"]).strip()
    except Exception:
        pass
    return default


# Read Secrets
SECRET_KOBO_TOKEN = get_secret("KOBO_TOKEN")
SECRET_KOBO_SERVER = get_secret("KOBO_SERVER", "https://kf.kobotoolbox.org")
SECRET_KOBO_ASSET = get_secret("KOBO_ASSET_UID", "")
SECRET_AIRTABLE_KEY = get_secret("AIRTABLE_API_KEY") or get_secret("AIRTABLE_TOKEN")
SECRET_AIRTABLE_BASE = get_secret("AIRTABLE_BASE_ID")
SECRET_AIRTABLE_TABLE = get_secret("AIRTABLE_TABLE_NAME")


# -------------------------------------------------------------------
# Demo Fallback Seed Submissions (Used only if offline or no token)
# -------------------------------------------------------------------
# Demo submissions are shaped exactly like a real Kobo submission for this form: same groups
# (at_house, engineer_data, farm_details, basins, boundary_trees, soil_samples, crops_current,
# crops_prev, docs) and the same field codes the form uses, so they go through
# extract_farm_record exactly like live data and the page shows the same wording. Names and
# phones are fictional; polygons sit on real orchard parcels so the tree counter has something
# real to count. Tree counts below are what the detector finds in each polygon today.
DEMO_SUBMISSIONS: List[Dict[str, Any]] = [
    {
        "_id": 900001,
        "_submission_time": "2026-12-01T08:40:00Z",
        "_validation_status": {},
        "_submitted_by": "",
        "at_house": {
            "farm_id": "SLH-2201",
            "farm_name": "مزرعة الواحة الذهبية"
        },
        "engineer_data": {
            "engineer_name": "م. محمود عبد الرحمن",
            "__002": "الشرقية",
            "visit_date": "2026-12-01",
            "audit_type": "تفتيش سنوي PGS",
            "__010": "شتوي 2026/2027"
        },
        "farm_details": {
            "rep_name": "الحاج سيد أبو زيد",
            "rep_phone": "01000000021",
            "__009": "مملوكة لمالك واحد",
            "farm_area": "1.0",
            "gps_outline_of_farm": "30.627933 31.790228 18.0 3.2; 30.627933 31.790898 18.0 3.2; 30.627333 31.790898 18.0 3.2; 30.627333 31.790228 18.0 3.2; 30.627933 31.790228 18.0 3.2",
            "__047": "طينية طميية",
            "__048": "ري بالتنقيط المطور",
            "irrigation_amount_feddan_year": "2450"
        },
        "basins": [
            {
                "plot_owner": "الحاج سيد أبو زيد",
                "basin_area": "1.0",
                "farmer_phone": "01000000021"
            }
        ],
        "boundary_trees": [
            {
                "tree_type": "جازورين",
                "tree_number": "210",
                "boundary_photo": ""
            }
        ],
        "soil_samples": [
            {
                "sample_point": "30.627408 31.790429 18.0 3.1",
                "soil_photo": ""
            },
            {
                "sample_point": "30.627558 31.790697 18.0 3.1",
                "soil_photo": ""
            },
            {
                "sample_point": "30.627708 31.790429 18.0 3.1",
                "soil_photo": ""
            },
            {
                "sample_point": "30.627858 31.790697 18.0 3.1",
                "soil_photo": ""
            }
        ],
        "crops_current": [
            {
                "crop_name": "مانجو",
                "season_tag": "شتوي 2026/2027",
                "area_val": "1.0",
                "expected_yield": "6.5 طن/فدان",
                "crop_photo": ""
            }
        ],
        "crops_prev": [
            {
                "crop_name": "برسيم",
                "season_tag": "صيفي 2026",
                "area_val": "1.0",
                "prev_yield": "3.8 طن/فدان"
            }
        ],
        "docs": {
            "tenure_photo": "",
            "biodiversity_doc": "",
            "gmo_doc": ""
        }
    },
    {
        "_id": 900002,
        "_submission_time": "2026-12-03T08:40:00Z",
        "_validation_status": {},
        "_submitted_by": "",
        "at_house": {
            "farm_id": "SLH-2202",
            "farm_name": "مزرعة البركة للمانجو"
        },
        "engineer_data": {
            "engineer_name": "م. سارة فتحي",
            "__002": "الشرقية",
            "visit_date": "2026-12-03",
            "audit_type": "تفتيش سنوي PGS",
            "__010": "شتوي 2026/2027"
        },
        "farm_details": {
            "rep_name": "الحاج رجب الشافعي",
            "rep_phone": "01000000022",
            "__009": "مملوكة لمالك واحد",
            "farm_area": "1.0",
            "gps_outline_of_farm": "30.627933 31.790936 18.0 3.2; 30.627933 31.791596 18.0 3.2; 30.627333 31.791596 18.0 3.2; 30.627333 31.790936 18.0 3.2; 30.627933 31.790936 18.0 3.2",
            "__047": "رملية طميية",
            "__048": "ري بالتنقيط المطور",
            "irrigation_amount_feddan_year": "2450"
        },
        "basins": [
            {
                "plot_owner": "الحاج رجب الشافعي",
                "basin_area": "1.0",
                "farmer_phone": "01000000022"
            }
        ],
        "boundary_trees": [
            {
                "tree_type": "كافور",
                "tree_number": "85",
                "boundary_photo": ""
            }
        ],
        "soil_samples": [
            {
                "sample_point": "30.627408 31.791134 18.0 3.1",
                "soil_photo": ""
            },
            {
                "sample_point": "30.627558 31.791398 18.0 3.1",
                "soil_photo": ""
            },
            {
                "sample_point": "30.627708 31.791134 18.0 3.1",
                "soil_photo": ""
            },
            {
                "sample_point": "30.627858 31.791398 18.0 3.1",
                "soil_photo": ""
            }
        ],
        "crops_current": [
            {
                "crop_name": "مانجو",
                "season_tag": "شتوي 2026/2027",
                "area_val": "1.0",
                "expected_yield": "6.2 طن/فدان",
                "crop_photo": ""
            }
        ],
        "crops_prev": [
            {
                "crop_name": "فول بلدي",
                "season_tag": "صيفي 2026",
                "area_val": "1.0",
                "prev_yield": "3.8 طن/فدان"
            }
        ],
        "docs": {
            "tenure_photo": "",
            "biodiversity_doc": "",
            "gmo_doc": ""
        }
    },
    {
        "_id": 900003,
        "_submission_time": "2026-12-05T08:40:00Z",
        "_validation_status": {},
        "_submitted_by": "",
        "at_house": {
            "farm_id": "SLH-2203",
            "farm_name": "مزرعة الريف الأخضر"
        },
        "engineer_data": {
            "engineer_name": "م. أحمد طارق",
            "__002": "الشرقية",
            "visit_date": "2026-12-05",
            "audit_type": "تفتيش سنوي PGS",
            "__010": "شتوي 2026/2027"
        },
        "farm_details": {
            "rep_name": "الحاج فتحي عبد العال",
            "rep_phone": "01000000023",
            "__009": "مملوكة لمالك واحد",
            "farm_area": "1.0",
            "gps_outline_of_farm": "30.627933 31.791623 18.0 3.2; 30.627933 31.792266 18.0 3.2; 30.627333 31.792266 18.0 3.2; 30.627333 31.791623 18.0 3.2; 30.627933 31.791623 18.0 3.2",
            "__047": "طينية ثقيلة",
            "__048": "ري بالتنقيط المطور",
            "irrigation_amount_feddan_year": "2450"
        },
        "basins": [
            {
                "plot_owner": "الحاج فتحي عبد العال",
                "basin_area": "1.0",
                "farmer_phone": "01000000023"
            }
        ],
        "boundary_trees": [
            {
                "tree_type": "جازورين",
                "tree_number": "78",
                "boundary_photo": ""
            }
        ],
        "soil_samples": [
            {
                "sample_point": "30.627408 31.791816 18.0 3.1",
                "soil_photo": ""
            },
            {
                "sample_point": "30.627558 31.792073 18.0 3.1",
                "soil_photo": ""
            },
            {
                "sample_point": "30.627708 31.791816 18.0 3.1",
                "soil_photo": ""
            },
            {
                "sample_point": "30.627858 31.792073 18.0 3.1",
                "soil_photo": ""
            }
        ],
        "crops_current": [
            {
                "crop_name": "مانجو",
                "season_tag": "شتوي 2026/2027",
                "area_val": "1.0",
                "expected_yield": "6.0 طن/فدان",
                "crop_photo": ""
            }
        ],
        "crops_prev": [
            {
                "crop_name": "ذرة شامية",
                "season_tag": "صيفي 2026",
                "area_val": "1.0",
                "prev_yield": "3.8 طن/فدان"
            }
        ],
        "docs": {
            "tenure_photo": "",
            "biodiversity_doc": "",
            "gmo_doc": ""
        }
    }
]

DEMO_FARMS: List[Dict[str, Any]] = [
    core.extract_farm_record(sub, i) for i, sub in enumerate(DEMO_SUBMISSIONS)
]


@st.cache_data(ttl=300, max_entries=4)
def load_kobo_data(
    token: str, server_url: str, asset_uid: str
) -> Tuple[List[Dict[str, Any]], str]:
    """Returns (records, reason). A non-empty reason means live data could not be loaded."""
    if not token:
        return [], "missing_token"
    if not asset_uid:
        return [], "missing_asset"
    try:
        raw_list = store.fetch_kobo_submissions(server_url, asset_uid, token)
    except Exception as e:
        print(f"Kobo submissions fetch error: {e}")
        return [], "fetch_failed"
    if not raw_list:
        return [], "empty"
    try:
        schema_labels = store.fetch_kobo_asset_schema(server_url, asset_uid, token)
    except Exception:
        schema_labels = {}
    records: List[Dict[str, Any]] = []
    for idx, r in enumerate(raw_list):
        if not r or not isinstance(r, dict):
            continue
        try:
            rec = core.extract_farm_record(r, idx, schema_labels=schema_labels)
            if rec and isinstance(rec, dict):
                records.append(rec)
        except Exception as e:
            print(f"Error parsing farm record #{idx}: {e}")
            continue
    return records, "" if records else "unparsed"


@st.cache_data(ttl=3600, max_entries=80)
def fetch_authenticated_kobo_image(url: str, token: str) -> Optional[bytes]:
    """
    Downloads private KoboToolbox images using the Authorization header.
    """
    if not url:
        return None
    headers = {}
    if token:
        headers["Authorization"] = f"Token {token}"
    try:
        resp = requests.get(url, headers=headers, timeout=12)
        if resp.ok and len(resp.content) > 300:
            return resp.content
    except Exception:
        pass
    return None


@st.cache_data(ttl=180, max_entries=10)
def load_cached_airtable_reviews(key: str, base: str, table: str) -> Dict[str, Any]:
    if not key or not base or not table:
        return {}
    try:
        return store.fetch_airtable_reviews(key, base, table)
    except Exception:
        return {}


@st.cache_data(ttl=1800, max_entries=24, show_spinner=False)
def run_cached_satellite_canopy(
    farm_id: str,
    coords_tuple: tuple,
    perimeter_m: float,
    tree_type_str: str,
    area_feddan: float,
    kobo_trees: int,
    detection_mode: str,
    sensitivity: float,
) -> Dict[str, Any]:
    """Caches high-resolution satellite downloading & SAHI/YOLO CV analysis per farm/mode."""
    coords_list = [tuple(pt) for pt in coords_tuple] if coords_tuple else None
    res = core.analyze_farm_satellite_canopy(
        coords_list,
        perimeter_m,
        tree_type_str=tree_type_str,
        area_feddan=area_feddan,
        recorded_kobo_count=kobo_trees,
        detection_mode=detection_mode,
        sensitivity=round(float(sensitivity), 2),
        target_zoom=19,
        tile_overlap=0.20,
    )
    out = dict(res)
    for img_key in ("annotated_img", "clean_img"):
        pil_img = out.get(img_key)
        if pil_img is not None:
            buf = BytesIO()
            pil_img.save(buf, format="PNG", optimize=True)
            out[f"{img_key}_bytes"] = buf.getvalue()
        else:
            out[f"{img_key}_bytes"] = None
        out.pop(img_key, None)
    out.pop("pseudo_ndvi_heatmap_img", None)
    return out



# -------------------------------------------------------------------
# Session State Initialization
# -------------------------------------------------------------------
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "session_token" not in st.session_state:
    st.session_state.session_token = None

# A session must still be live on the server, not just in this browser tab.
if st.session_state.authenticated:
    _session_user = session_store.validate_session(store.DATA_DIR, st.session_state.session_token)
    if not _session_user:
        st.session_state.authenticated = False
        st.session_state.session_token = None
        st.session_state.session_expired = True
    else:
        st.session_state.current_user = _session_user

if "must_change_password" not in st.session_state:
    st.session_state.must_change_password = False

if "current_user" not in st.session_state:
    st.session_state.current_user = "mohamed"

if "all_reviews" not in st.session_state or not isinstance(st.session_state.all_reviews, dict):
    local_reviews = store.get_all_reviews()
    if not isinstance(local_reviews, dict):
        local_reviews = {}
    local_reviews.setdefault("master", {})
    local_reviews.setdefault("fields", {})
    local_reviews.setdefault("photos", {})
    if SECRET_AIRTABLE_KEY and SECRET_AIRTABLE_BASE and SECRET_AIRTABLE_TABLE:
        try:
            airtable_master = load_cached_airtable_reviews(
                SECRET_AIRTABLE_KEY, SECRET_AIRTABLE_BASE, SECRET_AIRTABLE_TABLE
            )
            for fid, rec in airtable_master.items():
                local_reviews["master"][fid] = rec
        except Exception:
            pass
    st.session_state.all_reviews = local_reviews

if "assignments" not in st.session_state or not isinstance(st.session_state.assignments, dict):
    st.session_state.assignments = store.get_assignments()


# -------------------------------------------------------------------
# SCREEN 1: LOGIN PAGE (واجهة الدخول باسم وكلمة سر)
# -------------------------------------------------------------------
if not st.session_state.authenticated:
    st.markdown("<br><br>", unsafe_allow_html=True)
    col_l1, col_l2, col_l3 = st.columns([1, 1.8, 1])

    with col_l2:
        st.markdown(
            """
            <div style="text-align: center; margin-bottom: 24px;">
                <h1 style="color: #10b981; font-size: 2.2rem; font-weight: 800; margin-bottom: 4px;">🌾 نظام تدقيق مزارع EBDA</h1>
                <p style="color: #94a3b8; font-size: 1.05rem;">الجمعية المصرية للزراعة الحيوية — التحقق الهندسي وتدقيق PGS</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.get("session_expired"):
            st.info("انتهت الجلسة أو تم تسجيل الخروج. سجّل الدخول مرة أخرى للمتابعة.")

        with st.form("login_form"):
            st.subheader("🔐 تسجيل الدخول إلى النظام")
            user_choice = st.selectbox(
                "اسم المراجع (المستخدم):",
                options=wd.TEAM_KEYS,
                format_func=lambda k: f"{wd.TEAM[k]['name']} ({wd.TEAM[k]['email']})",
            )
            user_pass = st.text_input(
                "كلمة المرور:",
                type="password",
                placeholder="أدخل كلمة المرور",
            )
            submit_login = st.form_submit_button("تسجيل الدخول", type="primary", **_STRETCH_KW)

            if submit_login:
                verified = store.verify_user(user_choice, user_pass)
                if verified:
                    st.session_state.session_token = session_store.create_session(
                        store.DATA_DIR, verified["key"]
                    )
                    st.session_state.session_expired = False
                    st.session_state.authenticated = True
                    st.session_state.current_user = verified["key"]
                    st.session_state.must_change_password = bool(verified.get("must_change_password"))
                    st.session_state.login_name = verified.get("name") or wd.display_name(user_choice)
                    st.rerun()
                else:
                    st.error("كلمة المرور غير صحيحة.")

    st.stop()


# -------------------------------------------------------------------
# SCREEN 1b: FORCED PASSWORD CHANGE (first login or after a reset)
# -------------------------------------------------------------------
if st.session_state.authenticated and st.session_state.must_change_password:
    st.markdown("<br><br>", unsafe_allow_html=True)
    col_p1, col_p2, col_p3 = st.columns([1, 1.8, 1])

    with col_p2:
        st.subheader("🔑 تعيين كلمة مرور خاصة بك")
        st.info(
            "كلمة المرور المؤقتة صالحة لمرة واحدة. اختر كلمة مرور جديدة قبل المتابعة "
            "(‏{0} أحرف على الأقل).".format(store.MIN_PASSWORD_LENGTH)
        )
        with st.form("force_password_form"):
            pw1 = st.text_input("كلمة المرور الجديدة:", type="password")
            pw2 = st.text_input("تأكيد كلمة المرور:", type="password")
            submit_pw = st.form_submit_button("حفظ ومتابعة", type="primary", **_STRETCH_KW)

            if submit_pw:
                if len(pw1) < store.MIN_PASSWORD_LENGTH:
                    st.error(
                        "كلمة المرور قصيرة: يجب أن تكون {0} أحرف على الأقل.".format(
                            store.MIN_PASSWORD_LENGTH
                        )
                    )
                elif pw1 != pw2:
                    st.error("كلمتا المرور غير متطابقتين.")
                elif store.update_password(st.session_state.current_user, pw1):
                    st.session_state.must_change_password = False
                    st.success("تم حفظ كلمة المرور الجديدة.")
                    st.rerun()
                else:
                    st.error("تعذّر حفظ كلمة المرور. جرّب كلمة مرور أخرى.")

    st.stop()


# -------------------------------------------------------------------
# SCREEN 2: MAIN DASHBOARD (لوحة التحكم الرئيسية بعد الدخول)
# -------------------------------------------------------------------

# Data Connection
token_to_use = SECRET_KOBO_TOKEN
server_to_use = SECRET_KOBO_SERVER
asset_to_use = SECRET_KOBO_ASSET

# Fetch live data, and say plainly why the page is showing demo data instead
live_farms: List[Dict[str, Any]] = []
kobo_problem = ""
if not token_to_use:
    kobo_problem = "KOBO_TOKEN غير مضبوط في إعدادات Streamlit (st.secrets)."
elif not asset_to_use:
    kobo_problem = "KOBO_ASSET_UID غير مضبوط في إعدادات Streamlit (st.secrets)."
else:
    with st.spinner("جاري سحب بيانات الاستمارات الحية من KoboToolbox..."):
        live_farms, kobo_reason = load_kobo_data(token_to_use, server_to_use, asset_to_use)
    if kobo_reason == "fetch_failed":
        kobo_problem = (
            "تم رفض الرمز (KOBO_TOKEN) أو كود المشروع (KOBO_ASSET_UID)، أو تعذّر الوصول إلى Kobo."
        )
    elif kobo_reason == "empty":
        kobo_problem = "استجاب Kobo بنجاح لكن لا توجد استمارات في هذا المشروع."
    elif kobo_reason == "unparsed":
        kobo_problem = "وصلت استمارات من Kobo لكن تعذّرت قراءة أي سجل منها (تحقق من كود النموذج)."
    elif kobo_reason:
        kobo_problem = f"تعذّر تحميل بيانات Kobo ({kobo_reason})."

if kobo_problem:
    st.warning("⚠️ " + kobo_problem + " تُعرض الآن بيانات تجريبية حتى يتم ضبط الاتصال.")

raw_farms = [f for f in (live_farms if live_farms else DEMO_FARMS) if f and isinstance(f, dict)]
if not raw_farms:
    raw_farms = DEMO_FARMS

# -------------------------------------------------------------------
# ACCESS CONTROL (reviewers see only their own work, admins see all)
# Applied here, before any count, filter, dataframe, dropdown or review
# screen reads raw_farms, so every surface shows the same set.
# -------------------------------------------------------------------
CURRENT_USER_KEY = str(st.session_state.get("current_user") or "").lower().strip()
IS_ADMIN_USER = store.is_admin(CURRENT_USER_KEY)

raw_farms, _ASSIGNED_TO_BY_SID, _FARM_ID_BY_SID = access_control.visible_farms(
    raw_farms,
    user_key=CURRENT_USER_KEY,
    is_admin=IS_ADMIN_USER,
    assignments=st.session_state.assignments,
    reviews_master=st.session_state.all_reviews.get("master", {}),
    team_keys=wd.TEAM_KEYS,
    display_name_of=wd.display_name,
)

if live_farms:
    data_source_badge = f"🟢 Kobo API حي ({len(raw_farms)} استمارة)"
else:
    data_source_badge = f"⚪ وضع تجريبي ({len(DEMO_FARMS)} مزارع)"

# Ensure default assignments for unassigned farms. Uses the resolution made
# over the full farm list, so a reviewer signing in can never hand their own
# farms to someone else just because the visible list is shorter.
saved_assigns = st.session_state.assignments
needs_save = False
for _sid, _reviewer in _ASSIGNED_TO_BY_SID.items():
    if _sid not in saved_assigns:
        saved_assigns[_sid] = {
            "to": _reviewer,
            "by": "auto",
            "at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "farm_id": _FARM_ID_BY_SID.get(_sid, f"FARM-{_sid}"),
        }
        needs_save = True
if needs_save:
    store.save_assignments(saved_assigns)
    st.session_state.assignments = saved_assigns


# -------------------------------------------------------------------
# Sidebar: Navigation & Controls
# -------------------------------------------------------------------
with st.sidebar:
    st.title("🌾 تدقيق المزارع PGS")
    st.write(f"المستخدم: **{wd.display_name(st.session_state.current_user)}**")
    st.caption(f"حالة المصدر: {data_source_badge}")

    if st.button("🚪 تسجيل الخروج", **_STRETCH_KW):
        session_store.revoke_session(store.DATA_DIR, st.session_state.get("session_token"))
        st.session_state.authenticated = False
        st.session_state.session_token = None
        st.session_state.session_expired = True
        st.session_state.must_change_password = False
        st.rerun()

    st.markdown("---")
    st.subheader("⚙️ إجراءات سريعة")

    if st.button("🔄 تحديث من Kobo و Airtable", **_STRETCH_KW):
        st.cache_data.clear()
        st.rerun()

    # Fair distribution button
    if IS_ADMIN_USER and st.button("⚡ تقسيم الشغل العادل على الفريق", type="primary", **_STRETCH_KW):
        unval = [
            {
                "subId": str(f.get("_id") or idx + 1),
                "farmCode": str(f.get("farm_id") or ""),
                "governorate": str(f.get("governorate") or "غير محدد"),
            }
            for idx, f in enumerate(raw_farms)
        ]
        div_res = wd.divide_work_fairly(unval, wd.TEAM_KEYS, max_gov_ratio=1.4)
        for worker, items in div_res["worker_farms"].items():
            for item in items:
                store.set_assignment(item["subId"], worker, by_user="auto_pipeline", farm_id=item["farmCode"])
        st.session_state.assignments = store.get_assignments()
        st.success("تم توزيع المزارع بالتساوي على الفريق ومراعاة المحافظات!")
        st.rerun()

    st.markdown("---")
    nav_choice = st.radio(
        "📌 التنقل بين الشاشات:",
        [
            "📋 قائمة وبحث وتوزيع المزارع",
            "🌾 فحص المزرعة الشامل والصور والأشجار",
            "📊 التقرير النهائي وتصدير Excel",
            "⚖️ موازنة محافظات الفريق",
        ],
    )


# -------------------------------------------------------------------
# VIEW 1: قائمة وبحث وتوزيع المزارع (Search, Filter & Allocation)
# -------------------------------------------------------------------
if nav_choice == "📋 قائمة وبحث وتوزيع المزارع":
    st.header("📋 قائمة وبحث المزارع وتوزيع المهام")
    st.caption("يمكنك البحث بالاسم أو كود المزرعة أو حالة الاعتماد وتعيين أي مزرعة لأي عضو في الفريق فوراً.")

    # Top Search Bar
    s_col1, s_col2 = st.columns([2.5, 1])
    with s_col1:
        search_query = st.text_input(
            "🔍 ابحث عن مزرعة (بالكود، الاسم، اسم المزارع، أو اسم المهندس):",
            placeholder="مثال: 001 أو الهدى أو رضوان أو أحمد...",
        ).strip().lower()

    # Quick Validation Counts
    val_counts = {
        "all": len(raw_farms),
        "approved": sum(1 for f in raw_farms if core.normalize_kobo_validation_status(f.get("_validation_status"))["code"] == "approved"),
        "not_approved": sum(1 for f in raw_farms if core.normalize_kobo_validation_status(f.get("_validation_status"))["code"] == "not_approved"),
        "on_hold": sum(1 for f in raw_farms if core.normalize_kobo_validation_status(f.get("_validation_status"))["code"] == "on_hold"),
        "unvalidated": sum(1 for f in raw_farms if core.normalize_kobo_validation_status(f.get("_validation_status"))["code"] == "unvalidated"),
    }

    st.markdown(
        f"""
        <div style="display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px;">
            <span style="background: rgba(255,255,255,0.06); padding: 4px 12px; border-radius: 16px; font-size: 0.85rem; border: 1px solid rgba(255,255,255,0.12);">📊 إجمالي المزارع: <b>{val_counts['all']}</b></span>
            <span style="background: rgba(16,185,129,0.15); color: #34d399; padding: 4px 12px; border-radius: 16px; font-size: 0.85rem; border: 1px solid rgba(16,185,129,0.3);">✅ Approved: <b>{val_counts['approved']}</b></span>
            <span style="background: rgba(239,68,68,0.15); color: #f87171; padding: 4px 12px; border-radius: 16px; font-size: 0.85rem; border: 1px solid rgba(239,68,68,0.3);">❌ Not approved: <b>{val_counts['not_approved']}</b></span>
            <span style="background: rgba(245,158,11,0.15); color: #fbbf24; padding: 4px 12px; border-radius: 16px; font-size: 0.85rem; border: 1px solid rgba(245,158,11,0.3);">⏳ On hold: <b>{val_counts['on_hold']}</b></span>
            <span style="background: rgba(148,163,184,0.15); color: #cbd5e1; padding: 4px 12px; border-radius: 16px; font-size: 0.85rem; border: 1px solid rgba(148,163,184,0.3);">⚪ غير محدد (-): <b>{val_counts['unvalidated']}</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Filters row
    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    with f_col1:
        filter_status = st.selectbox(
            "حالة المراجعة:",
            options=["الكل", "Approved Entire Form", "Conditional (Modifications Required)", "REJECTED ENTIRE FORM", "Pending Review"],
            format_func=lambda s: {
                "الكل": "جميع الحالات",
                "Approved Entire Form": "معتمدة (Approved)",
                "Conditional (Modifications Required)": "مشروطة (Conditional)",
                "REJECTED ENTIRE FORM": "مرفوضة (Rejected)",
                "Pending Review": "قيد المراجعة (Pending)",
            }.get(s, s),
        )
    with f_col2:
        filter_reviewer = st.selectbox(
            "المراجع المسند إليه:",
            options=["الكل"] + (wd.TEAM_KEYS if IS_ADMIN_USER else [CURRENT_USER_KEY]),
            format_func=lambda k: "جميع المراجعين" if k == "الكل" else wd.display_name(k),
        )
    with f_col3:
        govs = sorted(list(set(str(f.get("governorate") or "غير محدد") for f in raw_farms)))
        filter_gov = st.selectbox("المحافظة:", options=["الكل"] + govs)
    with f_col4:
        val_filter_choices = [
            "Show all",
            "Approved",
            "Not approved",
            "On hold",
            "-",
        ]
        val_display_map = {
            "Show all": f"Show all (عرض كل المزارع — {val_counts['all']})",
            "Approved": f"Approved (المعتمدة فقط — {val_counts['approved']})",
            "Not approved": f"Not approved (المرفوضة فقط — {val_counts['not_approved']})",
            "On hold": f"On hold (المعلقة فقط — {val_counts['on_hold']})",
            "-": f"- (غير المحددة — {val_counts['unvalidated']})",
        }
        filter_val = st.selectbox(
            "عمود اعتماد Kobo (Validation):",
            options=val_filter_choices,
            format_func=lambda v: val_display_map.get(v, v),
            index=0,
            key="kobo_validation_filter_box",
        )

    # Filter Logic
    matched_farms = []
    reviews_master = st.session_state.all_reviews.get("master", {})

    for idx, f in enumerate(raw_farms):
        sid = str(f.get("_id", idx + 1))
        fid = str(f.get("farm_id", f"FARM-{sid}"))
        fname = str(f.get("farm_name", ""))
        farmer = str(f.get("rep_name", ""))
        eng = str(f.get("engineer_name", ""))
        gov = str(f.get("governorate", ""))
        assigned_to = _ASSIGNED_TO_BY_SID.get(sid) or wd.TEAM_KEYS[idx % len(wd.TEAM_KEYS)]

        rev = reviews_master.get(fid, {})
        rev_status = rev.get("Form_Status", "Pending Review")

        val_info = core.normalize_kobo_validation_status(f.get("_validation_status"))
        val_code = val_info["code"]       # "approved", "not_approved", "on_hold", "unvalidated"
        val_label = val_info["label_en"]   # "Approved", "Not approved", "On hold", "-"

        # Apply search query
        if search_query:
            text_corpus = f"{fid} {fname} {farmer} {eng}".lower()
            if search_query not in text_corpus:
                continue

        # Apply filters
        if filter_status != "الكل" and rev_status != filter_status:
            continue
        if filter_reviewer != "الكل" and assigned_to != filter_reviewer:
            continue
        if filter_gov != "الكل" and gov != filter_gov:
            continue

        # Exact Kobo Validation filter
        if filter_val == "Approved" and val_code != "approved":
            continue
        elif filter_val == "Not approved" and val_code != "not_approved":
            continue
        elif filter_val == "On hold" and val_code != "on_hold":
            continue
        elif filter_val == "-" and val_code != "unvalidated":
            continue

        matched_farms.append({
            "idx": idx,
            "sub_id": sid,
            "farm_id": fid,
            "farm_name": fname,
            "farmer": farmer,
            "engineer": eng,
            "gov": gov,
            "area": f.get("farm_area", 0.0),
            "assigned_to": assigned_to,
            "status": rev_status,
            "val_status": val_label,
            "val_code": val_code,
            "raw": f,
        })

    if filter_val != "Show all":
        st.info(f"🔍 يتم الآن عرض المزارع بحالة Validation: **{filter_val}** فقط (العدد: **{len(matched_farms)}**)")
    else:
        st.write(f"تم العثور على **{len(matched_farms)}** مزرعة مطابقة لشروط البحث.")

    # Work table with inline quick assignment selector
    if matched_farms:
        display_data = []
        for m in matched_farms:
            display_data.append({
                "كود المزرعة": str(m.get("farm_id") or "—"),
                "اسم المزرعة": str(m.get("farm_name") or "—"),
                "المزارع": str(m.get("farmer") or "—"),
                "المهندس": str(m.get("engineer") or "—"),
                "المحافظة": str(m.get("gov") or "—"),
                "المساحة (فدان)": float(core.to_float(m.get("area")) or 0.0),
                "المراجع المسند": str(wd.display_name(m.get("assigned_to"))),
                "قرار المراجعة": str(m.get("status") or "Pending Review"),
                "Validation (اعتماد Kobo)": str(m.get("val_status") or "-"),
            })
        st.dataframe(pd.DataFrame(display_data), **_STRETCH_KW, hide_index=True)

        st.markdown("---")
        st.subheader("⚡ إسناد وتغيير مسؤول المزرعة يدوياً")
        assign_col1, assign_col2, assign_col3 = st.columns([2, 1.5, 1])

        with assign_col1:
            farm_to_reassign = st.selectbox(
                "اختر المزرعة لإعادة الإسناد:",
                options=[m["farm_id"] for m in matched_farms],
                format_func=lambda fid: f"{fid} — {next((m['farm_name'] for m in matched_farms if m['farm_id'] == fid), '')}",
            )
        with assign_col2:
            target_worker = st.selectbox(
                "تعيين المزرعة إلى:",
                options=wd.TEAM_KEYS,
                format_func=lambda k: wd.display_name(k),
            )
        with assign_col3:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("تحديث الإسناد", **_STRETCH_KW, type="primary"):
                target_m = next((m for m in matched_farms if m["farm_id"] == farm_to_reassign), None)
                if target_m:
                    store.set_assignment(
                        sub_id=target_m["sub_id"],
                        to_member=target_worker,
                        by_user=st.session_state.current_user,
                        farm_id=farm_to_reassign,
                    )
                    st.session_state.assignments = store.get_assignments()
                    st.success(f"تم إسناد مزرعة {farm_to_reassign} إلى {wd.display_name(target_worker)}!")
                    st.rerun()
    else:
        st.info("لا توجد مزارع تطابق كلمات البحث أو الفلاتر.")


# -------------------------------------------------------------------
# VIEW 2: فحص المزرعة الشامل والصور والأشجار (Consolidated Single View)
# -------------------------------------------------------------------
elif nav_choice == "🌾 فحص المزرعة الشامل والصور والأشجار":
    st.header("🌾 فحص المزرعة الشامل — القياسات، الأشجار، الصور وقواعد PGS")

    # 🔍 Search & Validation Filter for Farm Inspection
    s_col_v2_1, s_col_v2_2 = st.columns([3, 1.5])
    with s_col_v2_1:
        farm_search_query = st.text_input(
            "🔍 ابحث عن المزرعة للمعاينة والتدقيق (بالكود، الاسم، المحافظة، المزارع، المهندس):",
            placeholder="مثال: EG/308 أو Abou-Madawy أو البحيرة أو بشار...",
            key="v2_farm_search_input",
        ).strip().lower()
    with s_col_v2_2:
        val_filter_v2 = st.selectbox(
            "تصفية بحالة الاعتماد (Validation):",
            ["الكل (Show all)", "Approved (معتمد)", "On hold (معلق)", "Not approved (مرفوض)", "- (غير محدد)"],
            key="v2_val_filter_box",
        )

    # Filter raw_farms based on search query & validation status
    search_results = []
    for f in raw_farms:
        if not f or not isinstance(f, dict):
            continue
        fid = str(f.get("farm_id", ""))
        fname = str(f.get("farm_name", ""))
        gov = str(f.get("governorate", ""))
        farmer = str(f.get("rep_name", ""))
        eng = str(f.get("engineer_name", ""))

        v_info = core.normalize_kobo_validation_status(f.get("_validation_status"))
        v_code = v_info["code"]

        # Validation status filter
        if val_filter_v2 == "Approved (معتمد)" and v_code != "approved":
            continue
        elif val_filter_v2 == "On hold (معلق)" and v_code != "on_hold":
            continue
        elif val_filter_v2 == "Not approved (مرفوض)" and v_code != "not_approved":
            continue
        elif val_filter_v2 == "- (غير محدد)" and v_code != "unvalidated":
            continue

        # Search query check
        if farm_search_query:
            corpus = f"{fid} {fname} {gov} {farmer} {eng}".lower()
            if farm_search_query not in corpus:
                continue

        search_results.append(f)

    if not search_results:
        st.warning("⚠️ لا توجد مزارع مطابقة لكلمات البحث أو الفلتر المختار. يتم عرض جميع المزارع.")
        search_results = raw_farms

    # Construct farm choices with clear Validation status in every option
    farm_keys = {}
    for f_idx, f in enumerate(search_results):
        fid = str(f.get("farm_id") or "—")
        fname = str(f.get("farm_name") or "—")
        gov = str(f.get("governorate") or "—")
        v_info = core.normalize_kobo_validation_status(f.get("_validation_status"))
        if v_info["code"] == "approved":
            v_badge = "[Approved ✅]"
        elif v_info["code"] == "not_approved":
            v_badge = "[Not approved ❌]"
        elif v_info["code"] == "on_hold":
            v_badge = "[On hold ⏳]"
        else:
            v_badge = "[- ⚪]"

        display_label = f"{fid} — {fname} — {v_badge} ({gov})"
        if display_label in farm_keys:
            display_label = f"{display_label} #{f.get('_id', f_idx + 1)}"
        farm_keys[display_label] = f

    selected_farm_label = st.selectbox(
        "اختر المزرعة للمعاينة والتدقيق (من نتائج البحث):",
        options=list(farm_keys.keys()),
        help="تظهر حالة Validation المعتمدة في Kobo لكل مزرعة بجانب الكود والاسم.",
    )
    farm = farm_keys.get(selected_farm_label) or search_results[0]

    sub_id = str(farm.get("_id", ""))
    farm_id = farm.get("farm_id", "")
    reviews_master = st.session_state.all_reviews.get("master", {})
    existing_rev = reviews_master.get(farm_id, {})
    current_assign = st.session_state.assignments.get(sub_id, {}).get("to", "غير مسند")
    val_status_farm = core.normalize_kobo_validation_status(farm.get("_validation_status"))

    # Header Cards (6 Columns with dedicated Validation status card)
    h_col1, h_col2, h_col3, h_col4, h_col5, h_col6 = st.columns(6)
    with h_col1:
        st.metric("كود المزرعة", farm.get("farm_id", "—"))
    with h_col2:
        st.metric("المحافظة", farm.get("governorate", "—"))
    with h_col3:
        st.metric("المساحة المسجلة", f"{farm.get('farm_area', 0.0)} فدان")
    with h_col4:
        st.metric("مهندس المعاينة", farm.get("engineer_name", "—"))
    with h_col5:
        st.metric("المراجع المسند", wd.display_name(current_assign))
    with h_col6:
        st.metric("اعتماد Kobo (Validation)", val_status_farm["label_en"], val_status_farm["label_ar"])

    st.markdown("---")

    # Quick inline reassignment option
    reassign_exp = st.expander("👤 تغيير المراجع المسند لهذه المزرعة", expanded=False)
    with reassign_exp:
        r_c1, r_c2 = st.columns([3, 1])
        with r_c1:
            new_assignee = st.selectbox(
                "إسناد المزرعة إلى:",
                options=wd.TEAM_KEYS,
                index=wd.TEAM_KEYS.index(current_assign) if current_assign in wd.TEAM_KEYS else 0,
                format_func=lambda k: wd.display_name(k),
                key=f"reassign_{farm_id}",
            )
        with r_c2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("حفظ التعيين", key=f"btn_reassign_{farm_id}", **_STRETCH_KW):
                store.set_assignment(sub_id, new_assignee, by_user=st.session_state.current_user, farm_id=farm_id)
                st.session_state.assignments = store.get_assignments()
                st.success(f"تم إسناد المزرعة إلى {wd.display_name(new_assignee)}")
                st.rerun()

    # Geometry & Polygon
    poly_coords, is_repaired = core.parse_polygon_coords(farm.get("gps_polygon", ""))
    utm_metrics = core.calculate_utm_metrics(poly_coords) if poly_coords else {}
    area_gps_feddan = float(utm_metrics.get("area_feddan", 0.0) or 0.0)
    perimeter_m = float(utm_metrics.get("perimeter_m", 0.0) or 0.0)
    gps_quality = core.evaluate_gps_quality(poly_coords, utm_metrics.get("poly_utm"))
    farm["area_entered"] = float(core.to_float(farm.get("farm_area")) or 0.0)
    farm["area_gps"] = area_gps_feddan

    # Tabs for consolidated view
    # Tabs for consolidated view
    tab_trees, tab_photos, tab_qa, tab_pgs, tab_decision = st.tabs([
        "🌳 رصد وتعداد الأشجار وصورة القمر الصناعي",
        "📸 الأسئلة المصورة من استمارة Kobo",
        "📝 جميع أسئلة وأجوبة الاستمارة",
        "📜 تدقيق قواعد PGS",
        "⚖️ قرار الاعتماد والمزامنة السحابية",
    ])

    # 1. Trees & Satellite Visual Detection
    with tab_trees:
        st.subheader("🌳 رصد وتعداد الأشجار لكامل مساحة المزرعة (الحدود والأحواض الداخلية)")
        st.caption("يتم رصد وترقيم الأشجار تلقائياً عبر كامل مساحة مضلع المزرعة والحدود باستخدام المسافات الزراعية الثابتة بالنظام وبدون أي تدخل يدوي.")

        kobo_trees = int(farm.get("tree_number", 0) or 0)

        # Precision & Crop Carpet Rejection Controls
        prec_c1, prec_c2 = st.columns([2.2, 1.8])
        with prec_c1:
            detect_filter = st.radio(
                "🎯 نمط دقة الرصد البصري وعزل المحاصيل الحقلية والخضار:",
                [
                    "🎯 رصد الأشجار الحقيقية فائقة الدقة (عزل تام للمحاصيل والحدود العادية - المعتمد)",
                    "🛡️ مصدات الرياح وأشجار حزام الحدود الحقيقية فقط",
                    "🌳 كامل مساحة المزرعة (أشجار وبساتين ومصدات)",
                ],
                index=0,
                key=f"detect_filter_{farm_id}",
                help="يقوم بفحص التيجان الحقيقية بظلالها ثلاثية الأبعاد وعزل المحاصيل الزراعية والبرسيم وحواف الحقول والخطوط العادية."
            )
        with prec_c2:
            sens_val = st.slider(
                "🎚️ حساسية وتدقيق رصد التيجان (Detection Sensitivity):",
                min_value=0.15,
                max_value=0.90,
                value=0.50,
                step=0.05,
                key=f"tree_sens_{farm_id}",
                help="0.20-0.35: فائق الصرامة وعزل تام للمحاصيل والمسطحات | 0.50: المعيار الهندسي المتوازن | 0.65-0.85: زيادة الحساسية لرصد الشتلات والأشجار الصغيرة"
            )
            if sens_val < 0.40:
                st.caption("🛡️ **فائق الصرامة:** يشترط ظلالاً عميقة وقمماً معزولة بقوة (أشجار كبيرة وبساتين فقط).")
            elif sens_val > 0.65:
                st.caption("🔍 **عالي الحساسية:** يرصد الشتلات الحديثة والتيجان الأصغر حجماً والمجموعات الشجرية الكثيفة.")
            else:
                st.caption("⚖️ **معيار متوازن (PGS Standard):** توازن مثالي بين عزل المسطحات الخضراء ورصد الأشجار الحقيقية.")

        mode_code = "high_precision"
        if "مصدات الرياح" in detect_filter:
            mode_code = "boundary_only"
        elif "كامل مساحة" in detect_filter:
            mode_code = "all_trees"
        else:
            mode_code = "high_precision"

        # Compute full-parcel tree detection with Streamlit cache (prevents blocking UI WebSocket)
        coords_cache_key = tuple(tuple(p) for p in poly_coords) if poly_coords else ()
        with st.spinner("🛰️ جاري تحميل صور القمر الصناعي وتحليل الأشجار بدقة عالية..."):
            canopy_result = run_cached_satellite_canopy(
                farm_id=str(farm_id),
                coords_tuple=coords_cache_key,
                perimeter_m=float(perimeter_m),
                tree_type_str=str(farm.get("tree_type", "")),
                area_feddan=float(area_gps_feddan),
                kobo_trees=kobo_trees,
                detection_mode=mode_code,
                sensitivity=float(sens_val),
            )

        # Inject tree health metrics into farm record for PGS evaluation
        farm["tree_damaged_pct"] = canopy_result.get("damaged_pct", 0.0)
        farm["tree_healthy_pct"] = canopy_result.get("healthy_pct", 100.0)
        farm["parcel_veg_coverage_pct"] = canopy_result.get("veg_pct", 50.0)

        # Fixed agronomic system badge & satellite / AI Status
        tree_type_display = farm.get("tree_type", "بساتين عامة / شجر حدود")
        engine_name = canopy_result.get("engine_used", "OpenCV Precision Spectral Morphology")
        yolo_active = bool(canopy_result.get("yolo_model_loaded", False))
        has_sat_img = bool(canopy_result.get("has_satellite_imagery", True))
        tile_err = canopy_result.get("tile_error", "")

        if not poly_coords or len(poly_coords) < 3:
            st.warning("⚠️ لا توجد إحداثيات مضلع GPS صالحة في هذه الاستمارة لجلب صورة القمر الصناعي.")
        elif not has_sat_img:
            st.error(f"🛰️ تعذّر جلب صور القمر الصناعي: {tile_err or 'تحقق من اتصال الإنترنت ثم أعد المحاولة.'}")
            if st.button("🔄 إعادة محاولة جلب القمر الصناعي", key=f"retry_sat_{farm_id}"):
                run_cached_satellite_canopy.clear()
                st.rerun()
        elif tile_err:
            st.warning(f"⚠️ ملاحظة تحميل الأقمار الصناعية: {tile_err}")

        if yolo_active:
            st.success(
                f"🚀 **محرك الذكاء الاصطناعي YOLO جاهز:** تم تفعيل نموذج الأشجار تلقائياً! | 🧠 المحرك النشط: **{engine_name}** | 🌲 المسافة المعتمدة: **{canopy_result['spacing_m']} م** ({tree_type_display}) | 🛰️ القمر الصناعي: **{canopy_result['imagery_date']}**"
            )
        else:
            st.info(
                f"🌲 **نظام الرصد البصري الدقيق:** يتم تحليل كامل المزرعة بمسافة معتمدة **{canopy_result['spacing_m']} متر** لنوع ({tree_type_display}) | 🛰️ تاريخ القمر الصناعي: **{canopy_result['imagery_date']}** | 🔍 Zoom: **Z{canopy_result.get('zoom_used', 18)}** | 🧠 المحرك: **{engine_name}**"
            )

        with st.expander("🛠️ حقيبة تدريب وتخصيص نموذج الذكاء الاصطناعي YOLOv8 Nano (Google Colab & Scripts)", expanded=False):
            st.markdown("""
            **تم تجهيز خطة وبيئة التدريب بالكامل داخل مجلد التطبيق:**
            1. 📦 **ملف الأوزان المخصص (`tree` class):** يجب أن يحتوي ملف `best.pt` على فئة `tree` أو `palm` ليتم تفعيله للأشجار تلقائياً (وإلا يستخدم النظام محرك الرؤية الحاسوبية OpenCV عالي الدقة تلقائياً).
            2. 📓 **دفتر التدريب على Google Colab (`train_tree_yolov8.ipynb`):** يمكنك فتحه في Colab والتدريب مجاناً في أقل من 10 دقائق على GPU T4.
            3. 🐍 **سكريبت التدريب السريع (`train_yolo_tree_model.py`):** لتشغيل التدريب مباشرة عبر تيرمينال بضغطة زر.
            4. 📋 **ملف تعريف البيانات (`dataset/data.yaml`):** مجهز بفئة الأشجار `tree` والمجلدات الجاهزة للتوسيم والتدريب.
            """)

        # 1. Main Detection Metrics
        tr_c1, tr_c2, tr_c3, tr_c4 = st.columns(4)
        with tr_c1:
            st.metric(
                "الأشجار المرصودة (AI بكامل المساحة)",
                f"{canopy_result['ai_count']} شجرة",
                f"نطاق: {canopy_result['ai_low']} - {canopy_result['ai_high']}",
            )
        with tr_c2:
            st.metric("عدد المهندس بالاستمارة", f"{kobo_trees} شجرة")
        with tr_c3:
            st.metric("نسبة الغطاء النباتي للمزرعة", f"{canopy_result['veg_pct']}%")
        with tr_c4:
            st.metric("مسافة النظام الثابتة", f"{canopy_result['spacing_m']} متر")

        # 2. Tree Health Classification (Pseudo-NDVI RGB Canopy Health)
        st.markdown("##### 🩺 تصنيف الحالة الصحية للأشجار والمجموع الخضري (Pseudo-NDVI RGB):")
        h_c1, h_c2, h_c3, h_c4 = st.columns(4)
        with h_c1:
            st.metric(
                "🟢 أشجار سليمة ومورقة (Healthy)",
                f"{canopy_result.get('healthy_count', 0)} شجرة",
                f"{canopy_result.get('healthy_pct', 0.0)}% من الأشجار",
            )
        with h_c2:
            st.metric(
                "🟡 أشجار مجهدة (Stressed)",
                f"{canopy_result.get('stressed_count', 0)} شجرة",
                f"{canopy_result.get('stressed_pct', 0.0)}% من الأشجار",
            )
        with h_c3:
            st.metric(
                "🔴 أشجار ميتة أو تالفة (Damaged)",
                f"{canopy_result.get('damaged_count', 0)} شجرة",
                f"{canopy_result.get('damaged_pct', 0.0)}% من الأشجار",
            )
        with h_c4:
            st.metric(
                "🌿 كثافة التغطية الخضراء",
                f"{canopy_result.get('veg_pct', 0.0)}%",
                "مستوفٍ لمعايير PGS" if canopy_result.get('veg_pct', 0.0) >= 25.0 else "منخفض",
            )

        # 3. Logistic Shelterbelt Tree Requirement Analysis
        logis = canopy_result.get("logistic_analysis", {})
        if logis:
            with st.expander("📐 الحساب اللوجستي المعياري لعدد أشجار الحزام الشجري (PGS Logistics)", expanded=True):
                lg_c1, lg_c2, lg_c3, lg_c4 = st.columns(4)
                with lg_c1:
                    st.metric("محيط المزرعة", f"{logis.get('perimeter_m', perimeter_m):.1f} م")
                with lg_c2:
                    st.metric("المسافة البينية", f"{logis.get('spacing_m', canopy_result['spacing_m'])} م")
                with lg_c3:
                    st.metric("الأشجار المطلوبة هندسياً", f"{logis.get('total_required', 0)} شجرة", f"صف واحد (خصم {logis.get('gap_ratio_pct', 5)}% مداخل)")
                with lg_c4:
                    st.metric("المسجل بالاستمارة", f"{logis.get('recorded_kobo_count', kobo_trees)} شجرة", logis.get("kobo_compliance_status", ""))

                ai_trees = canopy_result["ai_count"]
                req_trees = logis.get("total_required", 0)
                if kobo_trees > 0:
                    diff = ai_trees - kobo_trees
                    if abs(diff) <= max(5, int(kobo_trees * 0.15)):
                        st.success(f"✅ **مطابقة ممتازة:** رصد الذكاء الاصطناعي لكامل المساحة ({ai_trees} شجرة) متطابق مع عدد المهندس بالاستمارة ({kobo_trees} شجرة).")
                    elif diff > 0:
                        st.info(f"ℹ️ **زيادة مرصودة:** تم رصد {ai_trees} شجرة بالقمر الصناعي بكامل مساحة المزرعة مقابل {kobo_trees} شجرة مسجلة بالاستمارة (زيادة {diff}+).")
                    else:
                        st.warning(f"⚠️ **عجز بالاستمارة:** تم رصد {ai_trees} شجرة بالقمر الصناعي بكامل المساحة مقابل {kobo_trees} شجرة مسجلة بالاستمارة (عجز {abs(diff)}-).")

        # 4. High-Resolution Satellite & Clean Tree Audit View
        st.markdown("---")
        st.markdown("##### 🛰️ استعراض صور القمر الصناعي وتدقيق الأشجار الحقيقي:")

        img_view_mode = st.radio(
            "اختر طريقة عرض صورة القمر الصناعي:",
            [
                "🌲 صورة القمر الصناعي مع رصد وترقيم وتصنيف الأشجار الحقيقي (AI)",
                "🛰️ صورة القمر الصناعي الطبيعية النقية (حدود المزرعة فقط بدون علامات)",
                "🔄 مقارنة جنباً إلى جنب (الصورة النقية vs رصد الأشجار الدقيق)",
            ],
            index=0,
            horizontal=True,
            key=f"img_view_mode_{farm_id}",
        )

        ann_bytes = canopy_result.get("annotated_img_bytes")
        clean_bytes = canopy_result.get("clean_img_bytes")
        has_annotated = ann_bytes is not None
        has_clean = clean_bytes is not None

        if img_view_mode == "🌲 صورة القمر الصناعي مع رصد وترقيم وتصنيف الأشجار الحقيقي (AI)":
            if has_annotated:
                safe_image(
                    ann_bytes,
                    caption=f"🌲 صورة القمر الصناعي مع رصد {canopy_result['ai_count']} شجرة حقيقية مرصودة (أخضر: سليمة 🟢 | أصفر: مجهدة 🟡 | أحمر: تالفة 🔴) مع الترقيم الدقيق وعزل كامل للمحاصيل والأراضي الزراعية",
                )
            else:
                st.info("جاري تجهيز الصورة الفضائية للمزرعة...")

        elif img_view_mode == "🛰️ صورة القمر الصناعي الطبيعية النقية (حدود المزرعة فقط بدون علامات)":
            if has_clean:
                safe_image(
                    clean_bytes,
                    caption="🛰️ صورة القمر الصناعي الطبيعية النقية — حدود مضلع المزرعة فقط بدون أي علامات شجر لفحص المعالم الطبيعية والأحواض بالعين المجردة",
                )
            elif has_annotated:
                safe_image(ann_bytes)
            else:
                st.info("جاري تجهيز الصورة الفضائية للمزرعة...")

        elif img_view_mode == "🔄 مقارنة جنباً إلى جنب (الصورة النقية vs رصد الأشجار الدقيق)":
            c_img1, c_img2 = st.columns(2)
            with c_img1:
                st.markdown("**🛰️ الصورة الطبيعية النقية (حدود المزرعة فقط):**")
                if has_clean:
                    safe_image(clean_bytes, caption="الصورة الأصلية مع حدود المزرعة فقط لفحص المعالم بالعين المجردة")
                else:
                    st.info("الصورة غير متاحة")
            with c_img2:
                st.markdown(f"**🌲 رصد وتصنيف الأشجار الحقيقي ({canopy_result['ai_count']} شجرة):**")
                if has_annotated:
                    safe_image(ann_bytes, caption="رصد الأشجار الحقيقية وتصنيف التيجان (🟢 🟡 🔴) بدون تشويش المحاصيل")
                else:
                    st.info("الصورة غير متاحة")

        # Interactive Tree Audit & Inspection Inspector
        t_points = canopy_result.get("tree_points") or []
        if t_points and len(t_points) > 0:
            with st.expander(f"📋 كشف وسجل تدقيق الأشجار المرصودة تفصيلياً ({len(t_points)} شجرة)", expanded=False):
                st.caption("يمكنك استعراض بيانات كل شجرة مرصودة، تصنيف صحتها، ومتوسط مؤشر Pseudo-NDVI (RGB) الخاص بكل تاج.")

                f_c1, f_c2 = st.columns([1.5, 1.5])
                with f_c1:
                    tree_filter_status = st.selectbox(
                        "تصفية حسب الحالة الصحية:",
                        ["الكل", "سليمة فقط (🟢)", "مجهدة فقط (🟡)", "تالفة أو جافة (🔴)"],
                        key=f"tree_filter_status_{farm_id}"
                    )
                with f_c2:
                    st.metric("إجمالي الأشجار المرصودة", f"{len(t_points)} شجرة")

                rows_to_show = []
                for tp in t_points:
                    st_code = tp.get("status", "healthy")
                    if tree_filter_status == "سليمة فقط (🟢)" and st_code != "healthy":
                        continue
                    if tree_filter_status == "مجهدة فقط (🟡)" and st_code != "stressed":
                        continue
                    if tree_filter_status == "تالفة أو جافة (🔴)" and st_code != "damaged":
                        continue

                    tid_val = tp.get("tree_id") or tp.get("id")
                    center_xy = tp.get("center") or tp.get("px") or (0, 0)
                    rows_to_show.append({
                        "رقم الشجرة (#)": f"#{tid_val}",
                        "الحالة الصحية": tp.get("status_ar", ""),
                        "مؤشر Pseudo-NDVI للتاج": tp.get("mean_pseudo_ndvi", 0.0),
                        "أقصى حيوية خضرية": tp.get("max_pseudo_ndvi", tp.get("mean_pseudo_ndvi", 0.0)),
                        "قطر التاج التقديري (بكسل)": tp.get("crown_radius", 4) * 2,
                        "إحداثيات المركز بالصورة": f"X:{center_xy[0]}, Y:{center_xy[1]}",
                    })

                if rows_to_show:
                    st.dataframe(pd.DataFrame(rows_to_show), **_STRETCH_KW, hide_index=True)
                else:
                    st.info("لا توجد أشجار مطابقة لشرط التصفية المحدد.")

        st.markdown("---")
        st.subheader("📐 مضلع GPS وخريطة المزرعة التفاعلية (مع نقاط الأشجار)")
        g_c1, g_c2, g_c3 = st.columns(3)
        with g_c1:
            st.metric("مساحة مضلع GPS", f"{area_gps_feddan:.2f} فدان")
            ent_area = float(farm.get("farm_area") or 0.0)
            diff_fed = abs(ent_area - area_gps_feddan)
            diff_pct = (diff_fed / max(ent_area, 0.01)) * 100
            if diff_pct <= 10:
                st.success(f"مطابقة ممتازة (الفارق: {diff_pct:.1f}%)")
            else:
                st.error(f"فارق ({diff_pct:.1f}%) بين المسجل ومضلع GPS!")
        with g_c2:
            st.metric("محيط المزرعة", f"{perimeter_m:.1f} متر")
        with g_c3:
            st.metric("جودة رفع GPS", f"{gps_quality['rating']} ({gps_quality['score']}/100)")

        if is_repaired:
            st.warning("⚠️ تم إصلاح وفك تقاطع ذاتي (Bowtie) في تسلسل نقاط GPS تلقائياً.")

        if poly_coords and len(poly_coords) >= 3:
            try:
                mean_lat = sum(p[1] for p in poly_coords) / len(poly_coords)
                mean_lon = sum(p[0] for p in poly_coords) / len(poly_coords)

                m = Map(location=[mean_lat, mean_lon], zoom_start=17, tiles=None)
                TileLayer(
                    tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
                    attr="Google Satellite",
                    name="Google Earth Satellite",
                    overlay=False,
                    control=True,
                ).add_to(m)
                TileLayer(
                    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                    attr="Esri World Imagery",
                    name="ArcGIS Satellite",
                    overlay=False,
                    control=True,
                ).add_to(m)

                folium_coords = [[p[1], p[0]] for p in poly_coords]
                FoliumPolygon(
                    locations=folium_coords,
                    color="#10b981",
                    weight=3,
                    fill=True,
                    fill_color="#10b981",
                    fill_opacity=0.25,
                    tooltip=f"مزرعة {farm.get('farm_name')}",
                ).add_to(m)

                # Add each individual detected tree point as an interactive green CircleMarker
                for tp in canopy_result.get("tree_points", []):
                    CircleMarker(
                        location=[tp["lat"], tp["lon"]],
                        radius=4,
                        color="#047857",
                        fill=True,
                        fill_color="#10b981",
                        fill_opacity=0.9,
                        tooltip=f"شجرة #{tp.get('id') or tp.get('tree_id')}",
                    ).add_to(m)

                Marker([mean_lat, mean_lon], tooltip=f"مركز {farm.get('farm_id')}").add_to(m)
                st_folium(
                    m,
                    height=420,
                    use_container_width=True,
                    key=f"farm_folium_map_{farm_id}",
                    returned_objects=[],
                )
            except Exception as map_err:
                st.warning(f"⚠️ تعذر تحميل الخريطة التفاعلية لهذه المزرعة: {map_err}")

        # GPS Coordinates Table for Detected Trees
        tree_pts = canopy_result.get("tree_points", [])
        if tree_pts:
            with st.expander(f"📋 جدول إحداثيات كل شجرة مرصودة ({len(tree_pts)} شجرة)", expanded=False):
                pts_df = pd.DataFrame([
                    {
                        "رقم الشجرة": int(p.get("id") or p.get("tree_id") or (p_i + 1)),
                        "خط العرض (Latitude)": f"{float(p.get('lat', 0.0)):.6f}",
                        "خط الطول (Longitude)": f"{float(p.get('lon', 0.0)):.6f}",
                    }
                    for p_i, p in enumerate(tree_pts)
                ])
                st.dataframe(pts_df, **_STRETCH_KW, height=220, hide_index=True)
                csv_bytes = pts_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="📥 تحميل إحداثيات الأشجار بصيغة CSV",
                    data=csv_bytes,
                    file_name=f"trees_{farm_id}.csv",
                    mime="text/csv",
                    key=f"dl_csv_{farm_id}",
                )

        # Custom AI Model Guide
        with st.expander("🧠 تعليم وتدريب نموذج ذكاء اصطناعي مخصص فائق الدقة (AI Custom Model Guide)", expanded=False):
            st.markdown(
                """
                **لرفع الدقة لأعلى مستوى ممكن بناءً على صور حقيقية من مزارعك:**
                1. **تجهيز الصور**: قم بتحميل لقطات عالية الدقة للتيجان ومحيط المزارع.
                2. **التعليم (Labeling)**: ارفع 20 - 30 صورة مجاناً على منصة [Roboflow](https://roboflow.com) وضع مربعات أو نقاط حول تيجان الأشجار تحت فئة `tree`.
                3. **التدريب (Training)**: اختر تدريب **YOLOv8 Nano** (سريع جداً وخفيف ولا يستهلك ذاكرة) في Google Colab في أقل من 10 دقائق.
                4. **الملف الجاهز**: عند وضع ملف الأوزان الناتج `best.pt` في مجلد التطبيق، سيتم تفعيله وقراءته تلقائياً!
                """
            )

    # 2. Questions with Photos (الأسئلة المصورة من Kobo)
    with tab_photos:
        st.subheader("📸 الأسئلة المصورة من استمارة Kobo مع فحص وقرار كل صورة")
        st.caption("عرض كافة الصور المرفوعة ميدانياً مع نص السؤال والإجابة، وإمكانية تحديد (مقبول / مرفوض) وكتابة سبب التعليق.")

        farm_photos = farm.get("photos", [])
        photo_decisions = store.get_photo_decisions(farm_id)

        if not farm_photos:
            st.info("لا توجد صور مرفقة في هذه الاستمارة حالياً.")
        else:
            for p_idx, p_item in enumerate(farm_photos):
                fn = p_item.get("filename", f"photo_{p_idx+1}")
                clean_fn = p_item.get("clean_filename") or (fn.split("/")[-1] if "/" in fn else fn)
                title = p_item.get("title") or f"صورة المعاينة الميدانية {p_idx+1}"
                field_key = p_item.get("field_key", "")
                section = p_item.get("section", "")
                url = p_item.get("url", "")
                existing_p_dec = photo_decisions.get(clean_fn, {}) or photo_decisions.get(fn, {})

                with st.container():
                    st.markdown(f"#### 📷 {p_idx+1}. {title}")
                    meta_badges = []
                    if section:
                        meta_badges.append(f"🏷️ **القسم:** {section}")
                    if field_key:
                        meta_badges.append(f"📌 **سؤال الاستمارة:** `{field_key}`")
                    meta_badges.append(f"📁 **اسم الملف:** `{clean_fn}`")
                    st.caption(" | ".join(meta_badges))

                    col_img, col_act = st.columns([1.5, 2])

                    with col_img:
                        if "kobotoolbox" in url or "kf.kobo" in url:
                            img_bytes = fetch_authenticated_kobo_image(url, token_to_use)
                            if img_bytes:
                                try:
                                    with Image.open(BytesIO(img_bytes)) as im_check:
                                        im_check.verify()
                                    safe_image(img_bytes, caption=f"{title}")
                                except Exception:
                                    st.caption("تعذر فك تشفير الصورة من Kobo. اضغط للفتح بالمتصفح:")
                                    st.markdown(f"[🔗 فتح الصورة ({clean_fn})]({url})")
                            else:
                                st.caption("تعذر تحميل الصورة مباشرة من Kobo. اضغط للفتح بالمتصفح:")
                                st.markdown(f"[🔗 فتح الصورة ({clean_fn})]({url})")
                        else:
                            safe_image(url, caption=f"{title}")

                    with col_act:
                        dec_options = ["مقبول", "مرفوض", "يحتاج تعديل", "استيضاح"]
                        curr_dec = existing_p_dec.get("decision", "مقبول")
                        dec_idx = dec_options.index(curr_dec) if curr_dec in dec_options else 0

                        p_choice = st.radio(
                            f"قرار الاعتماد ({title}):",
                            options=dec_options,
                            index=dec_idx,
                            horizontal=True,
                            key=f"p_dec_{farm_id}_{p_idx}",
                        )

                        p_comment = st.text_input(
                            f"سبب التعليق / الملاحظة على {title}:",
                            value=existing_p_dec.get("comment", ""),
                            placeholder="مثال: الصورة واضحة ومطابقة / تحتاج استيضاح / غير مطابقة...",
                            key=f"p_com_{farm_id}_{p_idx}",
                        )

                        if st.button(f"💾 حفظ قرار وتعليق الصورة {p_idx+1}", key=f"btn_save_p_{farm_id}_{p_idx}"):
                            store.save_photo_decision(farm_id, clean_fn, p_choice, p_comment)
                            store.save_photo_decision(farm_id, fn, p_choice, p_comment)
                            st.success(f"تم حفظ تعليق وقرار '{title}' بنجاح!")

                    st.markdown("<hr style='margin: 14px 0; border-color: rgba(255,255,255,0.08);'>", unsafe_allow_html=True)

    # 3. All Form Questions & Answers (جميع أسئلة وأجوبة استمارة Kobo)
    with tab_qa:
        st.subheader("📝 جميع أسئلة وأجوبة استمارة Kobo بالتفصيل")
        st.caption("استعراض وتدقيق كافة الأسئلة والأجوبة الواردة في استمارة المعاينة الميدانية.")

        all_qa_items = core.get_form_qa_items(farm.get("flat") or farm, farm.get("photos", []))

        qa_search_col1, qa_search_col2 = st.columns([2, 1.5])
        with qa_search_col1:
            qa_search = st.text_input("🔍 بحث في الأسئلة أو الأجوبة:", placeholder="اكتب للبحث في نص السؤال أو الإجابة...").strip().lower()

        sections = sorted(list(set(str(item.get("section") or "عام") for item in all_qa_items)))
        with qa_search_col2:
            section_filter = st.selectbox("تصفية حسب القسم / المحور:", options=["جميع الأقسام"] + sections)

        filtered_qa = []
        for item in all_qa_items:
            if qa_search:
                combined_txt = f"{item['title']} {item['answer']} {item['field_key']}".lower()
                if qa_search not in combined_txt:
                    continue
            if section_filter != "جميع الأقسام" and item["section"] != section_filter:
                continue
            filtered_qa.append(item)

        st.write(f"عرض **{len(filtered_qa)}** سؤال وإجابة:")

        # Render Q&A Accordion / Cards
        for q_idx, q_item in enumerate(filtered_qa):
            with st.expander(f"🔹 **{q_item['title']}** — ({q_item['section']})", expanded=True if q_idx < 4 else False):
                qa_c1, qa_c2 = st.columns([2.5, 1.5])
                with qa_c1:
                    st.markdown(f"**السؤال:** {q_item['title']}")
                    st.markdown(f"**مسار الحقل (Field):** `{q_item['field_key']}`")
                    st.markdown(f"**الإجابة المسجلة بالاستمارة:**")
                    st.info(q_item['answer'])

                    if q_item.get("photo_url"):
                        st.markdown("**📸 صورة مرفقة بهذا السؤال:**")
                        safe_image(q_item["photo_url"], caption=q_item.get("photo_filename"))

                with qa_c2:
                    st.markdown("**تدقيق المراجع:**")
                    item_decision = st.selectbox(
                        "قرار الحقل:",
                        options=["OK (سليم)", "Reject (مرفوض)", "Modify (يحتاج تعديل)", "Clarify (استيضاح)"],
                        key=f"item_dec_{farm_id}_{q_idx}",
                    )
                    item_note = st.text_input(
                        "ملاحظة / تصحيح مقترح:",
                        placeholder="اكتب ملاحظتك على هذا السؤال...",
                        key=f"item_note_{farm_id}_{q_idx}",
                    )


    # 4. PGS Rules
    rule_findings = []
    with tab_pgs:
        st.subheader("📜 تقرير محرك قواعد PGS الزراعية المصرية")
        flat_payload = farm.get("flat") or farm
        try:
            rule_findings = pgs.evaluate_pgs_rules(farm, flat_payload, poly_coords)
        except Exception as pgs_err:
            st.warning(f"⚠️ تعذر تقييم بعض قواعد PGS لهذه الاستمارة: {pgs_err}")
            rule_findings = []

        for finding in rule_findings:
            if finding["passed"]:
                st.success(f"✅ **{finding['rule']}**: {finding['message']}")
            elif finding["severity"] == "error":
                st.error(f"❌ **{finding['rule']}**: {finding['message']}")
            else:
                st.warning(f"⚠️ **{finding['rule']}**: {finding['message']}")

    # 5. Master Decision & Cloud Sync
    with tab_decision:
        st.subheader("⚖️ القرار النهائي للمزرعة والمزامنة مع Airtable و Kobo")

        status_options = [
            "Approved Entire Form",
            "Conditional (Modifications Required)",
            "REJECTED ENTIRE FORM",
            "Pending Review",
        ]
        curr_status = existing_rev.get("Form_Status", "Pending Review")
        status_idx = status_options.index(curr_status) if curr_status in status_options else 3

        selected_status = st.selectbox(
            "القرار الشامل للاستمارة:",
            options=status_options,
            index=status_idx,
            format_func=lambda s: {
                "Approved Entire Form": "✅ اعتماد كامل للاستمارة (Approved Entire Form)",
                "Conditional (Modifications Required)": "⚠️ اعتماد مشروط باستيفاء ملاحظات (Conditional)",
                "REJECTED ENTIRE FORM": "❌ رفض الاستمارة بالكامل (REJECTED ENTIRE FORM)",
                "Pending Review": "⏳ قيد المراجعة والتدقيق (Pending Review)",
            }.get(s, s),
        )

        auditor_notes = st.text_area(
            "الملاحظات العامة وتوصيات لجنة المراجعة:",
            value=existing_rev.get("General_Auditor_Note", ""),
            placeholder="اكتب التوصيات الفنية والملاحظات المطلوبة لتصحيح وضع المزرعة...",
            height=120,
        )

        btn_c1, btn_c2, btn_c3 = st.columns([1, 1, 1])

        with btn_c1:
            if st.button("💾 حفظ القرار محلياً", type="primary", **_STRETCH_KW):
                new_record = {
                    "Form_Status": selected_status,
                    "General_Auditor_Note": auditor_notes,
                    "Auditor_Name": wd.display_name(st.session_state.current_user),
                    "Auditor_Key": CURRENT_USER_KEY,
                    "Rejected_Items_Count": 0,
                    "Consolidated_Comments": "; ".join(f["message"] for f in rule_findings if not f.get("passed")),
                }
                store.save_master_review(farm_id, sub_id, new_record)
                st.session_state.all_reviews["master"][farm_id] = new_record
                st.success("تم حفظ قرار المراجعة محلياً بنجاح!")

        with btn_c2:
            if SECRET_AIRTABLE_KEY and st.button("☁️ إرسال ومزامنة مع Airtable", **_STRETCH_KW):
                new_record = {
                    "farm_id": farm_id,
                    "submission_id": sub_id,
                    "Form_Status": selected_status,
                    "General_Auditor_Note": auditor_notes,
                    "Auditor_Name": wd.display_name(st.session_state.current_user),
                    "Rejected_Items_Count": 0,
                    "Consolidated_Comments": "; ".join(f["message"] for f in rule_findings if not f.get("passed")),
                    "Reviewed_At": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                }
                air_res = store.sync_to_airtable(
                    SECRET_AIRTABLE_KEY,
                    SECRET_AIRTABLE_BASE,
                    SECRET_AIRTABLE_TABLE,
                    new_record,
                )
                if air_res.get("ok"):
                    st.success(air_res.get("message"))
                else:
                    st.error(air_res.get("message"))

        with btn_c3:
            if token_to_use and st.button("🌐 تحديث حالة استمارة Kobo", **_STRETCH_KW):
                status_map = {
                    "Approved Entire Form": "validation_status_approved",
                    "Conditional (Modifications Required)": "validation_status_on_hold",
                    "REJECTED ENTIRE FORM": "validation_status_not_approved",
                    "Pending Review": "validation_status_on_hold",
                }
                k_code = status_map.get(selected_status, "validation_status_on_hold")
                k_res = store.sync_to_kobo_validation(server_to_use, asset_to_use, token_to_use, sub_id, k_code)
                if k_res.get("ok"):
                    st.success("تم تحديث حالة الاستمارة في KoboToolbox مباشرة!")
                else:
                    st.warning(f"تعذر تحديث Kobo: {k_res.get('error', 'Status code failure')}")

        st.caption(
            f"آخر تحديث: {existing_rev.get('Reviewed_At', 'لم تُراجع بعد')} بواسطة {existing_rev.get('Auditor_Name', '—')}"
        )


# -------------------------------------------------------------------
# VIEW 3: التقرير النهائي وتصدير Excel (Audit Log & Export)
# -------------------------------------------------------------------
elif nav_choice == "📊 التقرير النهائي وتصدير Excel":
    st.header("📊 التقرير النهائي لتدقيق المزارع وتصدير Excel")
    st.caption("ملف إكسيل (.xlsx) شامل يحتوي على كافة المزارع، قرارات المراجعين، نتائج الأقمار الصناعية، وتعليقات الصور.")

    reviews_master = st.session_state.all_reviews.get("master", {})
    all_photo_decs = st.session_state.all_reviews.get("photos", {})
    report_rows = []

    def _clean_excel_str(val: Any) -> str:
        s = str(val if val is not None else "—")
        return re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]", " ", s)

    for f in raw_farms:
        fid = str(f.get("farm_id") or "")
        rev = reviews_master.get(fid, {})
        assign = st.session_state.assignments.get(str(f.get("_id")), {})
        f_photos = all_photo_decs.get(fid, {})

        # Summarize photo notes
        photo_summary = []
        for p_fn, p_dat in f_photos.items():
            if p_dat.get("decision") != "مقبول" or p_dat.get("comment"):
                photo_summary.append(f"{p_fn} [{p_dat.get('decision')}]: {p_dat.get('comment')}")

        report_rows.append(
            {
                "كود المزرعة": _clean_excel_str(fid),
                "اسم المزرعة": _clean_excel_str(f.get("farm_name", "—")),
                "المحافظة": _clean_excel_str(f.get("governorate", "—")),
                "المساحة المسجلة": float(core.to_float(f.get("farm_area")) or 0.0),
                "المهندس المراجع": _clean_excel_str(f.get("engineer_name", "—")),
                "المراجع المسند": _clean_excel_str(wd.display_name(assign.get("to"))),
                "قرار الاستمارة": _clean_excel_str(rev.get("Form_Status", "Pending Review")),
                "اسم المراجع المعتمد": _clean_excel_str(rev.get("Auditor_Name", "—")),
                "تاريخ المراجعة": _clean_excel_str(rev.get("Reviewed_At", "—")),
                "ملاحظات المراجع": _clean_excel_str(rev.get("General_Auditor_Note", "—")),
                "تعليقات الصور المرفقة": _clean_excel_str(" | ".join(photo_summary) if photo_summary else "كافة الصور مقبولة"),
            }
        )

    df_report = pd.DataFrame(report_rows)
    st.dataframe(df_report, **_STRETCH_KW, hide_index=True)

    try:
        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df_report.to_excel(writer, index=False, sheet_name="EBDA_Farm_Audit_Report")
        excel_data = output.getvalue()

        st.download_button(
            label="📥 تنزيل تقرير التدقيق بصيغة Excel (.xlsx)",
            data=excel_data,
            file_name=f"EBDA_Farm_QA_Report_{datetime.date.today()}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )
    except Exception as xl_err:
        st.warning(f"⚠️ تعذر إنشاء ملف Excel، يمكنك التحميل كـ CSV: {xl_err}")
        st.download_button(
            label="📥 تحميل التقرير بصيغة CSV",
            data=df_report.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"EBDA_Farm_QA_Report_{datetime.date.today()}.csv",
            mime="text/csv",
        )


# -------------------------------------------------------------------
# VIEW 4: موازنة محافظات الفريق (Fair Workload Distribution)
# -------------------------------------------------------------------
elif nav_choice == "⚖️ موازنة محافظات الفريق":
    st.header("⚖️ موازنة محافظات الفريق والتوزيع الإقليمي")
    st.write(
        "تقسيم المزارع بالتساوي على أعضاء الفريق الأربعة (Mohamed, Mansy, Haidy, Islam) مع الحفاظ على حزم المحافظات لتفادي تشتت المراجع."
    )

    unval_items = [
        {
            "subId": str(f.get("_id") or idx + 1),
            "farmCode": str(f.get("farm_id") or ""),
            "governorate": str(f.get("governorate") or "غير محدد"),
        }
        for idx, f in enumerate(raw_farms)
    ]

    div_result = wd.divide_work_fairly(unval_items, wd.TEAM_KEYS, max_gov_ratio=1.4)

    col_w1, col_w2, col_w3, col_w4 = st.columns(4)
    cols = [col_w1, col_w2, col_w3, col_w4]

    for idx, worker in enumerate(wd.TEAM_KEYS):
        farms_for_w = div_result["worker_farms"][worker]
        govs_for_w = div_result["worker_govs"][worker]
        with cols[idx]:
            st.metric(
                label=wd.display_name(worker),
                value=f"{len(farms_for_w)} مزارع",
                delta=f"المحافظات: {', '.join(govs_for_w) if govs_for_w else 'لا يوجد'}",
            )

    if st.button("🔄 تطبيق التوزيع العادل الآن", type="primary"):
        for worker, farms_list in div_result["worker_farms"].items():
            for farm_item in farms_list:
                store.set_assignment(
                    sub_id=farm_item["subId"],
                    to_member=worker,
                    by_user="pipeline",
                    farm_id=farm_item["farmCode"],
                )
        st.session_state.assignments = store.get_assignments()
        st.success("تم تحديث وحفظ توزيع المهام بنجاح!")
        st.rerun()

    with st.expander("📜 سجل خطوات التوزيع الحسابي (Logs):", expanded=False):
        for log_line in div_result["logs"]:
            st.text(log_line)
