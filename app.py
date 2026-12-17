from flask import Flask, render_template, request, redirect, url_for, session, flash
import sqlite3
import os
import uuid
import io
import re
import spacy
from werkzeug.utils import secure_filename
from pdfminer.pdfpage import PDFPage
from pdfminer.pdfinterp import PDFResourceManager, PDFPageInterpreter
from pdfminer.converter import TextConverter
from pdfminer.layout import LAParams
from nltk.corpus import stopwords
from main import predict, suggest_roles
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import ollama
import json
from collections import defaultdict
import re
import json
import re


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE = os.path.join(BASE_DIR, "students.db")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESUME_FOLDER = os.path.join(BASE_DIR, "static", "resumes")

app = Flask(__name__)
app.secret_key = os.environ.get(
    "7103",
    "change-this-secret-key-before-deployment"
)


EMOTION_MODEL_PATH = os.path.join(BASE_DIR, "model.h5")
emotion_model = None
EMOTION_CLASSES = ['anger', 'disgust', 'fear', 'happiness', 'neutrality', 'sadness', 'surprise']

if os.path.exists(EMOTION_MODEL_PATH):
    try:
        emotion_model = load_model(EMOTION_MODEL_PATH)
    except Exception as e:
        print(f"Error loading emotion model: {e}")
        
ALLOWED_PHOTO_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp"}
ALLOWED_RESUME_EXTENSIONS = {"pdf"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESUME_FOLDER"] = RESUME_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  


nlp = spacy.load('en_core_web_sm')
skills_list = []
skill_file_path = os.path.join(BASE_DIR, 'linkedin skill')
if not os.path.exists(skill_file_path):
    skill_file_path = os.path.join(BASE_DIR, 'linkedin skill(1)')
if os.path.exists(skill_file_path):
    with open(skill_file_path, encoding='utf-8') as f:
        for element in f:
            skills_list.append(element.strip().lower())

STOPWORDS = set(stopwords.words('english'))
EDUCATION = ['CSE', 'EEE.', 'ECE', 'IT', 'MCA']

def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn



def generate_student_skill_analysis(student_id):

    conn = get_db_connection()

    categories = [
        "technical",
        "coding",
        "aptitude",
        "communication"
    ]

    assessment_data = {}
    source_results = {}

    try:

        
        for category in categories:

            result = conn.execute("""
                SELECT *
                FROM test_results
                WHERE student_id = ?
                AND category = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 1
            """, (student_id, category)).fetchone()

            if not result:
                return None, categories

            answers = conn.execute("""
                SELECT
                    a.question_id,
                    a.category,
                    a.student_answer,
                    a.correct_answer,
                    a.marks_awarded,
                    a.max_marks,
                    a.ai_feedback,
                    q.question_text,
                    q.difficulty
                FROM student_test_answers a
                LEFT JOIN questions q ON q.id = a.question_id
                WHERE a.result_id = ?
            """, (result["id"],)).fetchall()

            percentage = round(
                (result["score"] / result["total_questions"]) * 100,
                2
            ) if result["total_questions"] else 0

            assessment_data[category] = {
                "score": result["score"],
                "total": result["total_questions"],
                "percentage": percentage,
                "answers": [dict(a) for a in answers]
            }

            source_results[category] = result["id"]

        
        student = conn.execute("""
            SELECT name, technical_skills, college_name
            FROM students
            WHERE id = ?
        """, (student_id,)).fetchone()

        if not student:
            raise ValueError("Student details not found")

        
        overall_score = round(
            sum(
                assessment_data[c]["percentage"]
                for c in categories
            ) / len(categories),
            2
        )

        
        compact_data = {}

        for category, data in assessment_data.items():

            compact_data[category] = {
                "score": data["score"],
                "total": data["total"],
                "percentage": data["percentage"],
                "answers": [
                    {
                        "question": a["question_text"],
                        "difficulty": a["difficulty"],
                        "student_answer": a["student_answer"],
                        "correct_answer": a["correct_answer"],
                        "marks": a["marks_awarded"],
                        "feedback": a["ai_feedback"]
                    }
                    for a in data["answers"]
                ]
            }

        
        prompt = f"""
You are an expert student performance analyst.

Analyze the student's actual assessment data.

Student:
{json.dumps(dict(student), ensure_ascii=False)}

Assessment:
{json.dumps(compact_data, ensure_ascii=False)}

Overall score calculated by Python: {overall_score}%

Rules:
- Use only the provided assessment evidence.
- Do not invent student skills or achievements.
- Identify strengths and weaknesses from actual answers.
- Explain weak concepts.
- Give practical improvement suggestions.
- Return valid JSON only.
- Keep every description short.
- Do not use Markdown.
- Do not repeat the complete questions.

Return this exact JSON structure:

{{
  "overall_summary": "Short performance summary",
  "overall_score": {overall_score},
  "strengths": ["Strength 1", "Strength 2"],
  "weaknesses": ["Weakness 1", "Weakness 2"],
  "category_analysis": {{
    "technical": {{
      "performance": "Short analysis",
      "strengths": ["Strength"],
      "weak_topics": ["Topic"],
      "improvements": ["Suggestion"]
    }},
    "coding": {{
      "performance": "Short analysis",
      "strengths": ["Strength"],
      "weak_topics": ["Topic"],
      "improvements": ["Suggestion"]
    }},
    "aptitude": {{
      "performance": "Short analysis",
      "strengths": ["Strength"],
      "weak_topics": ["Topic"],
      "improvements": ["Suggestion"]
    }},
    "communication": {{
      "performance": "Short analysis",
      "strengths": ["Strength"],
      "weak_topics": ["Topic"],
      "improvements": ["Suggestion"]
    }}
  }},
  "priority_skills": [
    {{
      "skill": "Skill name",
      "priority": "High",
      "reason": "Reason",
      "concepts_to_learn": ["Concept 1"]
    }}
  ],
  "learning_roadmap": [
    {{
      "week": "Week 1",
      "focus": "Learning focus",
      "topics": ["Topic 1"],
      "activities": ["Activity 1"]
    }}
  ],
  "daily_practice": ["Practice task 1"],
  "recommended_projects": [
    {{
      "project": "Project name",
      "skills": ["Python"],
      "purpose": "Project purpose"
    }}
  ],
  "next_assessment": ["Recommended assessment"]
}}
"""

        
        analysis = None

        for attempt in range(3):

            try:

                response = ollama.chat(
                    model="gemma3:4b",
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    format="json",
                    options={
                        "temperature": 0,
                        "num_predict": 4096,
                        "num_ctx": 8192
                    }
                )

                ai_response = response["message"]["content"].strip()

                app.logger.info(
                    "Skill AI response length: %s",
                    len(ai_response)
                )

                app.logger.info(
                    "Skill AI done reason: %s",
                    response.get("done_reason", "Unknown")
                )

                
                analysis = safe_json_parse(ai_response)

               
                required_keys = [
                    "overall_summary",
                    "overall_score",
                    "strengths",
                    "weaknesses",
                    "category_analysis",
                    "priority_skills",
                    "learning_roadmap",
                    "daily_practice",
                    "recommended_projects",
                    "next_assessment"
                ]

                for key in required_keys:
                    if key not in analysis:
                        raise ValueError(
                            f"Missing required key: {key}"
                        )

                for category in categories:
                    if category not in analysis["category_analysis"]:
                        raise ValueError(
                            f"Missing category: {category}"
                        )

                break

            except Exception as e:

                app.logger.exception(
                    "Skill analysis attempt %s failed: %s",
                    attempt + 1,
                    str(e)
                )

                analysis = None

        if analysis is None:
            raise ValueError(
                "AI could not generate valid JSON after 3 attempts."
            )

        
        analysis["overall_score"] = overall_score

        
        conn.execute("""
            INSERT INTO skill_analyses
            (student_id, analysis_json, source_results)
            VALUES (?, ?, ?)
        """, (
            student_id,
            json.dumps(analysis, ensure_ascii=False),
            json.dumps(source_results)
        ))

        conn.commit()

        return analysis, []

    except Exception as e:

        conn.rollback()

        app.logger.exception(
            "Student skill analysis generation failed: %s",
            str(e)
        )

        return None, []

    finally:
        conn.close()


def init_db():
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(RESUME_FOLDER, exist_ok=True)
    conn = get_db_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            age INTEGER NOT NULL,
            password TEXT NOT NULL,
            photo TEXT,
            phone TEXT DEFAULT '',
            address TEXT DEFAULT '',
            college_name TEXT DEFAULT '',
            technical_skills TEXT DEFAULT '',
            languages TEXT DEFAULT '',
            profile_summary TEXT DEFAULT '',
            resume_file TEXT DEFAULT '',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    student_columns = {
        row[1] for row in conn.execute("PRAGMA table_info(students)").fetchall()
    }
    profile_columns = {
        "phone": "TEXT DEFAULT ''",
        "address": "TEXT DEFAULT ''",
        "college_name": "TEXT DEFAULT ''",
        "technical_skills": "TEXT DEFAULT ''",
        "languages": "TEXT DEFAULT ''",
        "profile_summary": "TEXT DEFAULT ''",
        "resume_file": "TEXT DEFAULT ''"
    }
    for column_name, column_definition in profile_columns.items():
        if column_name not in student_columns:
            conn.execute(
                f"ALTER TABLE students ADD COLUMN {column_name} {column_definition}"
            )

    conn.execute("""
        CREATE TABLE IF NOT EXISTS teachers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password TEXT NOT NULL,
            photo TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS interview_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            score INTEGER NOT NULL,
            overall_emotion TEXT NOT NULL,
            emotions_breakdown TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (student_id) REFERENCES students (id)
        )
    """)

    existing_columns = [
        row[1]
        for row in conn.execute(
            "PRAGMA table_info(interview_results)"
        ).fetchall()
    ]

    required_columns = {
        "answers_json": "TEXT",
        "llm_feedback": "TEXT"
    }

    for column, datatype in required_columns.items():

        if column not in existing_columns:

            conn.execute(
                f"ALTER TABLE interview_results ADD COLUMN {column} {datatype}"
            )

    

    conn.execute("""
        CREATE TABLE IF NOT EXISTS questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            teacher_id INTEGER,
            category TEXT NOT NULL,
            difficulty TEXT,
            question_text TEXT NOT NULL,
            option_a TEXT,
            option_b TEXT,
            option_c TEXT,
            option_d TEXT,
            correct_answer TEXT,
            input_format TEXT,
            sample_input TEXT,
            sample_output TEXT,
            answer_text TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (teacher_id) REFERENCES teachers (id)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS student_test_answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            result_id INTEGER NOT NULL,
            student_id INTEGER NOT NULL,
            question_id INTEGER NOT NULL,
            category TEXT NOT NULL,
            student_answer TEXT DEFAULT '',
            correct_answer TEXT DEFAULT '',
            marks_awarded REAL DEFAULT 0,
            max_marks REAL DEFAULT 1,
            ai_feedback TEXT DEFAULT '',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (result_id) REFERENCES test_results(id),
            FOREIGN KEY (student_id) REFERENCES students(id),
            FOREIGN KEY (question_id) REFERENCES questions(id)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS skill_analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            analysis_json TEXT NOT NULL,
            source_results TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (student_id) REFERENCES students(id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS test_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            category TEXT NOT NULL,
            score INTEGER NOT NULL,
            total_questions INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (student_id) REFERENCES students (id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS job_descriptions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_name TEXT NOT NULL,
            role TEXT NOT NULL,
            skills TEXT NOT NULL,
            job_description TEXT NOT NULL,
            key_responsibilities TEXT DEFAULT '',
            educational_qualification TEXT DEFAULT '',
            preferred_skills TEXT DEFAULT '',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def allowed_file(filename, extensions):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in extensions

def extract_skill_1(resume_text):
    nlp_text = nlp(resume_text)
    tokens = [token.text for token in nlp_text if not token.is_stop]
    skillset = []
    for i in tokens:
        if i.lower() in skills_list: 
            skillset.append(i)
    for i in nlp_text.noun_chunks:
        i = i.text.lower().strip()
        if i in skills_list:
            skillset.append(i)
    return [word.capitalize() for word in set([word.lower() for word in skillset])]

def extract_education(resume_text):
    nlp_text = nlp(resume_text)
    nlp_text = [sent.text.strip() for sent in nlp_text.sents]
    edu = {}
    for index, text in enumerate(nlp_text):
        for tex in text.split():
            tex = re.sub(r'[?|$|.|!|,]', r'', tex)
            if tex.upper() in EDUCATION and tex not in STOPWORDS:
                edu[tex] = text + (nlp_text[index + 1] if index + 1 < len(nlp_text) else "")
    education = []
    for key in edu.keys():
        year = re.search(re.compile(r'(((20|19)(\d{2})))'), edu[key])
        if year:
            education.append((key, ''.join(year[0])))
        else:
            education.append(key)
    return education

def extract_marks(resume_text):
    nlp_text = nlp(resume_text)
    mark_patterns = [
        [{'POS': 'NUM'}, {'ORTH': '%'}],
        [{'LOWER': 'grade'}, {'IS_PUNCT': True, 'OP': '?'}, {'POS': 'NUM'}],
        [{'LOWER': 'cgpa'}, {'IS_PUNCT': True, 'OP': '?'}, {'POS': 'NUM'}],
        [{'LOWER': 'marks'}, {'IS_PUNCT': True, 'OP': '?'}, {'POS': 'NUM'}],
        [{'LOWER': 'percentage'}, {'IS_PUNCT': True, 'OP': '?'}, {'POS': 'NUM'}],
        [{'LOWER': 'percent'}, {'IS_PUNCT': True, 'OP': '?'}, {'POS': 'NUM'}],
        [{'POS': 'NUM'}, {'ORTH': '%'}]  
    ]
    matcher = spacy.matcher.Matcher(nlp.vocab)
    matcher.add('MARK_PATTERN', mark_patterns)
    matches = matcher(nlp_text)
    extracted_marks = []
    for match_id, start, end in matches:
        mark_span = nlp_text[start:end]
        extracted_marks.append(mark_span.text)
    return extracted_marks

def extract_skill(resume_text):
    nlp_text = nlp(resume_text)
    tokens = [token.text for token in nlp_text if not token.is_stop]
    basic_skills = ['python', 'machine learning', 'css', 'c++', 'data science',
                    'php', 'mysql', 'html', 'sql', 'tensorflow', 'deep learning',
                    'pandas', 'opencv', 'typescript', 'c#', 'data factory', 'ci/cd']
    skillset = []
    for i in tokens:
        if i.lower() in basic_skills:
            skillset.append(i)
    for i in nlp_text.noun_chunks:
        i = i.text.lower().strip()  
        if i in basic_skills:
            skillset.append(i)
    return [word.capitalize() for word in set([word.lower() for word in skillset])]

def extract_phone(text):
    phone_pattern = re.compile(r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}')
    match = phone_pattern.search(text)
    return match.group(0) if match else ""

def extract_college(text):
    nlp_text = nlp(text)
    for ent in nlp_text.ents:
        if ent.label_ == "ORG" and any(keyword in ent.text.lower() for keyword in ['college', 'university', 'institute', 'school', 'academy', 'iit', 'nit']):
            return ent.text.strip()
    return ""

def extract_location(text):
    nlp_text = nlp(text)
    for ent in nlp_text.ents:
        if ent.label_ in ["GPE", "LOC"]:
            return ent.text.strip()
    return ""

@app.route("/student/profile/parse-resume", methods=["POST"])
def parse_resume_to_profile():
    student_id = session.get("student_id")
    if not student_id:
        flash("Please log in first.", "error")
        return redirect(url_for("homepage", portal="student"))

    file = request.files.get("resume_file")
    if not file or file.filename == '':
        flash("Please select a valid PDF resume file.", "error")
        return redirect(url_for("student_profile"))

    if file and allowed_file(file.filename, ALLOWED_RESUME_EXTENSIONS):
        try:
            resMgr = PDFResourceManager()
            retData = io.StringIO()
            TxtConverter = TextConverter(resMgr, retData, laparams=LAParams())
            interpreter = PDFPageInterpreter(resMgr, TxtConverter)
            for page in PDFPage.get_pages(file):
                interpreter.process_page(page)
            resume_text = retData.getvalue()

            phone = extract_phone(resume_text)
            college = extract_college(resume_text)
            address = extract_location(resume_text)
            
            skills_detected = extract_skill(resume_text) + extract_skill_1(resume_text)
            unique_skills = ", ".join([s.capitalize() for s in set(skills_detected) if s and s.strip().lower() not in ['unknown', 'none', '']])
            
            nlp_doc = nlp(resume_text)
            sentences = [sent.text.strip() for sent in nlp_doc.sents if len(sent.text.strip()) > 15]
            profile_summary = " ".join(sentences[:3]) if sentences else "Motivated professional eager to build a career in technology."

            file.seek(0)
            resume_filename = f"resume_{student_id}_{uuid.uuid4().hex}.pdf"
            file.save(os.path.join(app.config["RESUME_FOLDER"], resume_filename))
            resume_path = f"resumes/{resume_filename}"

            conn = get_db_connection()
            old_resume = conn.execute("SELECT resume_file FROM students WHERE id = ?", (student_id,)).fetchone()
            conn.execute("""
                UPDATE students 
                SET phone = COALESCE(NULLIF(?, ''), phone),
                    college_name = COALESCE(NULLIF(?, ''), college_name),
                    address = COALESCE(NULLIF(?, ''), address),
                    technical_skills = COALESCE(NULLIF(?, ''), technical_skills),
                    profile_summary = COALESCE(NULLIF(?, ''), profile_summary),
                    resume_file = ?
                WHERE id = ?
            """, (phone, college, address, unique_skills, profile_summary, resume_path, student_id))
            conn.commit()
            conn.close()
            if old_resume and old_resume["resume_file"]:
                old_path = os.path.join(BASE_DIR, "static", old_resume["resume_file"])
                if os.path.isfile(old_path):
                    try:
                        os.remove(old_path)
                    except OSError:
                        pass

            flash("Profile successfully auto-filled and resume saved!", "success")
        except Exception as e:
            flash(f"Error parsing resume: {str(e)}", "error")
            
    return redirect(url_for("student_profile"))

@app.route("/")
def homepage():
    return render_template("homepage.html")

@app.route("/staff/register", methods=["POST"])
def staff_register():
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "").strip()
    photo = request.files.get("photo")

    if not name or not email or not password:
        flash("Please fill in all required fields.", "error")
        return redirect(url_for("homepage", portal="staff", mode="register"))

    if len(password) < 6:
        flash("Password must contain at least 6 characters.", "error")
        return redirect(url_for("homepage", portal="staff", mode="register"))

    if not photo or not photo.filename or not allowed_file(photo.filename, ALLOWED_PHOTO_EXTENSIONS):
        flash("Please upload a valid profile photo.", "error")
        return redirect(url_for("homepage", portal="staff", mode="register"))

    conn = get_db_connection()
    existing = conn.execute("SELECT id FROM teachers WHERE email = ?", (email,)).fetchone()
    if existing:
        conn.close()
        flash("This email is already registered. Please log in.", "error")
        return redirect(url_for("homepage", portal="staff"))

    filename = secure_filename(photo.filename)
    extension = filename.rsplit(".", 1)[1].lower()
    saved_filename = f"teacher_{uuid.uuid4().hex}.{extension}"
    photo.save(os.path.join(app.config["UPLOAD_FOLDER"], saved_filename))
    photo_path = f"uploads/{saved_filename}"

    try:
        conn.execute("INSERT INTO teachers (name, email, password, photo) VALUES (?, ?, ?, ?)",
                     (name, email, password, photo_path))
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        flash("This email is already registered.", "error")
        return redirect(url_for("homepage", portal="staff"))
    finally:
        conn.close()

    flash("Staff registration successful. Please log in.", "success")
    return redirect(url_for("homepage", portal="staff"))

@app.route("/staff/login", methods=["POST"])
def staff_login():
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "").strip()

    if not email or not password:
        flash("Please enter both email and password.", "error")
        return redirect(url_for("homepage", portal="staff"))

    conn = get_db_connection()
    teacher = conn.execute("SELECT * FROM teachers WHERE email = ?", (email,)).fetchone()
    conn.close()

    if teacher and teacher["password"] == password:
        session.clear()
        session["teacher_id"] = teacher["id"]
        return redirect(url_for("teacher_dashboard"))

    flash("Invalid email or password. Please try again.", "error")
    return redirect(url_for("homepage", portal="staff"))

@app.route("/staff/dashboard")
def teacher_dashboard():
    teacher_id = session.get("teacher_id")
    if not teacher_id:
        flash("Please log in to access the staff dashboard.", "error")
        return redirect(url_for("homepage", portal="staff"))

    conn = get_db_connection()
    teacher = conn.execute(
        "SELECT id, name, email, photo FROM teachers WHERE id = ?",
        (teacher_id,)
    ).fetchone()

    if teacher is None:
        conn.close()
        session.clear()
        flash("Staff account not found. Please log in again.", "error")
        return redirect(url_for("homepage", portal="staff"))

   
    students = conn.execute("""
        SELECT id, name, email, photo, college_name, created_at
        FROM students
        ORDER BY name COLLATE NOCASE
    """).fetchall()

    performance_rows = []
    category_names = ["technical", "coding", "aptitude", "communication"]
    total_test_submissions = conn.execute(
        "SELECT COUNT(*) FROM test_results"
    ).fetchone()[0]
    assessed_students = conn.execute(
        "SELECT COUNT(DISTINCT student_id) FROM test_results"
    ).fetchone()[0]

    for student in students:
        category_scores = {}
        available_scores = []

        for category in category_names:
            result = conn.execute("""
                SELECT score, total_questions, created_at
                FROM test_results
                WHERE student_id = ? AND LOWER(category) = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 1
            """, (student["id"], category)).fetchone()

            if result and float(result["total_questions"] or 0) > 0:
                percentage = round(
                    float(result["score"] or 0) /
                    float(result["total_questions"]) * 100, 1
                )
                category_scores[category] = percentage
                available_scores.append(percentage)
            else:
                category_scores[category] = None

        interview = conn.execute("""
            SELECT score, created_at
            FROM interview_results
            WHERE student_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 1
        """, (student["id"],)).fetchone()

        interview_score = None
        if interview is not None:
            interview_score = round(float(interview["score"] or 0), 1)
            available_scores.append(interview_score)

        overall = round(sum(available_scores) / len(available_scores), 1) if available_scores else None
        performance_rows.append({
            "id": student["id"],
            "name": student["name"],
            "email": student["email"],
            "photo": student["photo"],
            "college_name": student["college_name"],
            "created_at": student["created_at"],
            "scores": category_scores,
            "interview_score": interview_score,
            "overall": overall,
            "attempted_count": sum(v is not None for v in category_scores.values()) + (interview_score is not None)
        })

    recent_tests = conn.execute("""
        SELECT tr.id, tr.category, tr.score, tr.total_questions, tr.created_at,
               s.id AS student_id, s.name AS student_name
        FROM test_results tr
        JOIN students s ON s.id = tr.student_id
        ORDER BY tr.created_at DESC, tr.id DESC
        LIMIT 8
    """).fetchall()

    avg_values = [r["overall"] for r in performance_rows if r["overall"] is not None]
    average_performance = round(sum(avg_values) / len(avg_values), 1) if avg_values else 0
    total_students = len(students)
    conn.close()

    return render_template(
        "teacher_dashboard.html",
        teacher=teacher,
        students=performance_rows,
        total_students=total_students,
        assessed_students=assessed_students,
        total_test_submissions=total_test_submissions,
        average_performance=average_performance,
        recent_tests=recent_tests
    )


@app.route("/staff/student-details")
def teacher_student_details():
    teacher_id = session.get("teacher_id")
    if not teacher_id:
        flash("Please log in to view student details.", "error")
        return redirect(url_for("homepage", portal="staff"))

    conn = get_db_connection()
    teacher = conn.execute(
        "SELECT id, name, email, photo FROM teachers WHERE id = ?",
        (teacher_id,)
    ).fetchone()
    if teacher is None:
        conn.close()
        session.clear()
        return redirect(url_for("homepage", portal="staff"))

    student_rows = conn.execute("""
        SELECT s.id, s.name, s.email, s.phone, s.college_name, s.photo,
               s.created_at,
               COUNT(DISTINCT tr.id) AS test_attempts,
               MAX(tr.created_at) AS last_test_at
        FROM students s
        LEFT JOIN test_results tr ON tr.student_id = s.id
        GROUP BY s.id
        ORDER BY s.name COLLATE NOCASE
    """).fetchall()

    students = []
    for student in student_rows:
        percentages = []
        for category in ["technical", "coding", "aptitude", "communication"]:
            result = conn.execute("""
                SELECT score, total_questions
                FROM test_results
                WHERE student_id = ? AND LOWER(category) = ?
                ORDER BY created_at DESC, id DESC LIMIT 1
            """, (student["id"], category)).fetchone()
            if result and float(result["total_questions"] or 0) > 0:
                percentages.append(
                    round(float(result["score"] or 0) /
                          float(result["total_questions"]) * 100, 1)
                )
        interview = conn.execute("""
            SELECT score FROM interview_results
            WHERE student_id = ?
            ORDER BY created_at DESC, id DESC LIMIT 1
        """, (student["id"],)).fetchone()
        if interview:
            percentages.append(round(float(interview["score"] or 0), 1))
        students.append({
            **dict(student),
            "overall": round(sum(percentages) / len(percentages), 1) if percentages else None
        })

    conn.close()
    return render_template(
        "teacher_student_details.html",
        teacher=teacher,
        students=students
    )


@app.route("/staff/student/<int:student_id>/performance")
def teacher_student_performance(student_id):
    teacher_id = session.get("teacher_id")
    if not teacher_id:
        flash("Please log in to view student performance.", "error")
        return redirect(url_for("homepage", portal="staff"))

    conn = get_db_connection()
    teacher = conn.execute(
        "SELECT id, name, email, photo FROM teachers WHERE id = ?",
        (teacher_id,)
    ).fetchone()
    student = conn.execute("""
        SELECT id, name, email, phone, college_name, technical_skills,
               photo, created_at
        FROM students WHERE id = ?
    """, (student_id,)).fetchone()

    if teacher is None or student is None:
        conn.close()
        flash("Teacher or student record was not found.", "error")
        return redirect(url_for("teacher_student_details"))

    categories = [
        ("technical", "Technical Test"),
        ("coding", "Coding Exercises"),
        ("aptitude", "Aptitude Test"),
        ("communication", "Communication Test")
    ]
    results = []
    chart_labels = []
    chart_values = []
    for key, label in categories:
        result = conn.execute("""
            SELECT id, score, total_questions, created_at
            FROM test_results
            WHERE student_id = ? AND LOWER(category) = ?
            ORDER BY created_at DESC, id DESC LIMIT 1
        """, (student_id, key)).fetchone()
        if result and float(result["total_questions"] or 0) > 0:
            percentage = round(float(result["score"] or 0) /
                               float(result["total_questions"]) * 100, 1)
            results.append({
                "label": label, "score": result["score"],
                "total": result["total_questions"],
                "percentage": percentage, "created_at": result["created_at"],
                "attempted": True
            })
            chart_labels.append(label)
            chart_values.append(percentage)
        else:
            results.append({
                "label": label, "score": 0, "total": 0,
                "percentage": None, "created_at": None, "attempted": False
            })

    interview = conn.execute("""
        SELECT score, overall_emotion, created_at
        FROM interview_results
        WHERE student_id = ?
        ORDER BY created_at DESC, id DESC LIMIT 1
    """, (student_id,)).fetchone()
    if interview:
        interview_percentage = round(float(interview["score"] or 0), 1)
        results.append({
            "label": "Mock Interview", "score": interview["score"],
            "total": 100, "percentage": interview_percentage,
            "created_at": interview["created_at"], "attempted": True
        })
        chart_labels.append("Mock Interview")
        chart_values.append(interview_percentage)
    else:
        results.append({
            "label": "Mock Interview", "score": 0, "total": 100,
            "percentage": None, "created_at": None, "attempted": False
        })

    attempted = [r["percentage"] for r in results if r["attempted"]]
    overall = round(sum(attempted) / len(attempted), 1) if attempted else None
    conn.close()

    return render_template(
        "teacher_student_performance.html",
        teacher=teacher, student=student, results=results,
        overall=overall, chart_labels=chart_labels,
        chart_values=chart_values
    )


@app.route("/staff/manage-questions")
def manage_questions():
    teacher_id = session.get("teacher_id")
    if not teacher_id:
        flash("Please log in to access the staff dashboard.", "error")
        return redirect(url_for("homepage", portal="staff"))

    conn = get_db_connection()
    teacher = conn.execute("SELECT id, name, email, photo FROM teachers WHERE id = ?", (teacher_id,)).fetchone()
    category = request.args.get("category", "technical")
    questions = conn.execute("""
        SELECT * FROM questions
        WHERE category = ? AND (teacher_id = ? OR teacher_id IS NULL)
        ORDER BY id DESC
    """, (category, teacher_id)).fetchall()
    conn.close()

    if teacher is None:
        session.clear()
        flash("Staff account not found. Please log in again.", "error")
        return redirect(url_for("homepage", portal="staff"))

    return render_template("manage_questions.html", teacher=teacher, questions=questions, active_category=category)

@app.route("/staff/add-question", methods=["POST"])
def add_question():
    teacher_id = session.get("teacher_id")
    if not teacher_id:
        flash("Please log in first.", "error")
        return redirect(url_for("homepage", portal="staff"))

    category = request.form.get("category", "technical")
    difficulty = request.form.get("difficulty")
    question_text = request.form.get("question_text", "").strip()
    
    option_a = request.form.get("option_a")
    option_b = request.form.get("option_b")
    option_c = request.form.get("option_c")
    option_d = request.form.get("option_d")
    correct_answer = request.form.get("correct_answer")
    
    input_format = request.form.get("input_format")
    sample_input = request.form.get("sample_input")
    sample_output = request.form.get("sample_output")
    answer_text = request.form.get("answer_text")

    if not question_text:
        flash("Question text is required.", "error")
        return redirect(url_for("manage_questions", category=category))

    conn = get_db_connection()
    conn.execute("""
        INSERT INTO questions (teacher_id, category, difficulty, question_text, option_a, option_b, option_c, option_d, correct_answer, input_format, sample_input, sample_output, answer_text)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (teacher_id, category, difficulty, question_text, option_a, option_b, option_c, option_d, correct_answer, input_format, sample_input, sample_output, answer_text))
    conn.commit()
    conn.close()

    flash("Question added successfully!", "success")
    return redirect(url_for("manage_questions", category=category))

@app.route("/staff/edit-question/<int:q_id>", methods=["POST"])
def edit_question(q_id):
    teacher_id = session.get("teacher_id")
    if not teacher_id:
        flash("Please log in first.", "error")
        return redirect(url_for("homepage", portal="staff"))

    category = request.form.get("category", "technical")
    difficulty = request.form.get("difficulty")
    question_text = request.form.get("question_text", "").strip()
    
    option_a = request.form.get("option_a")
    option_b = request.form.get("option_b")
    option_c = request.form.get("option_c")
    option_d = request.form.get("option_d")
    correct_answer = request.form.get("correct_answer")
    
    input_format = request.form.get("input_format")
    sample_input = request.form.get("sample_input")
    sample_output = request.form.get("sample_output")
    answer_text = request.form.get("answer_text")

    if not question_text:
        flash("Question text is required.", "error")
        return redirect(url_for("manage_questions", category=category))

    conn = get_db_connection()
    conn.execute("""
        UPDATE questions 
        SET difficulty = ?, question_text = ?, option_a = ?, option_b = ?, option_c = ?, option_d = ?, correct_answer = ?, input_format = ?, sample_input = ?, sample_output = ?, answer_text = ?
        WHERE id = ? AND (teacher_id = ? OR teacher_id IS NULL)
    """, (difficulty, question_text, option_a, option_b, option_c, option_d, correct_answer, input_format, sample_input, sample_output, answer_text, q_id, teacher_id))
    conn.commit()
    conn.close()

    flash("Question updated successfully!", "success")
    return redirect(url_for("manage_questions", category=category))


@app.route("/staff/delete-question/<int:q_id>", methods=["POST"])
def delete_question(q_id):
    teacher_id = session.get("teacher_id")
    if not teacher_id:
        return redirect(url_for("homepage", portal="staff"))
    
    category = request.form.get("category", "technical")
    conn = get_db_connection()
    conn.execute(
        "DELETE FROM questions WHERE id = ? AND (teacher_id = ? OR teacher_id IS NULL)",
        (q_id, teacher_id)
    )
    conn.commit()
    conn.close()
    
    flash("Question deleted successfully.", "success")
    return redirect(url_for("manage_questions", category=category))


@app.route("/staff/logout")
def staff_logout():
    session.clear()
    flash("You have been logged out successfully.", "success")
    return redirect(url_for("homepage"))

@app.route("/admin/login", methods=["POST"])
def admin_login():
    admin_id = request.form.get("admin_id", "").strip()
    password = request.form.get("password", "").strip()

    if admin_id == "admin@123" and password == "admin":
        session.clear()
        session["is_admin"] = True
        return redirect(url_for("admin_dashboard"))

    flash("Invalid Admin ID or password. Please try again.", "error")
    return redirect(url_for("homepage", portal="admin"))

def admin_required():
    if not session.get("is_admin"):
        flash("Please log in as admin to access this page.", "error")
        return False
    return True


def build_admin_student_performance(conn, student_id):
    """Return only scores actually stored for this student."""
    tests = conn.execute("""
        SELECT id, category, score, total_questions, created_at
        FROM test_results
        WHERE student_id = ?
        ORDER BY created_at DESC, id DESC
    """, (student_id,)).fetchall()

    interviews = conn.execute("""
        SELECT id, score, overall_emotion, created_at
        FROM interview_results
        WHERE student_id = ?
        ORDER BY created_at DESC, id DESC
    """, (student_id,)).fetchall()

    categories = ["technical", "coding", "aptitude", "communication"]
    latest = {}
    all_percentages = []
    for row in tests:
        total = float(row["total_questions"] or 0)
        score = float(row["score"] or 0)
        percentage = round(score / total * 100, 2) if total else None
        category = (row["category"] or "").lower()
        if percentage is not None:
            all_percentages.append(percentage)
        if category in categories and category not in latest:
            latest[category] = {
                "score": score, "total": total, "percentage": percentage,
                "date": row["created_at"]
            }

    interview_scores = [float(r["score"]) for r in interviews if r["score"] is not None]
    all_percentages.extend(interview_scores)
    overall = round(sum(all_percentages) / len(all_percentages), 2) if all_percentages else None

    return {
        "latest": latest,
        "interviews": interviews,
        "overall": overall,
        "test_count": len(tests),
        "interview_count": len(interviews),
        "assessment_count": len(tests) + len(interviews),
        "test_history": tests
    }


@app.route("/admin/dashboard")
@app.route("/admin/students")
def admin_dashboard():
    if not admin_required():
        return redirect(url_for("homepage", portal="admin"))
    conn = get_db_connection()
    try:
        students = conn.execute("""
            SELECT id, name, email, age, photo, phone, college_name,
                   technical_skills, created_at
            FROM students ORDER BY id DESC
        """).fetchall()
        teachers_count = conn.execute("SELECT COUNT(*) FROM teachers").fetchone()[0]
        test_count = conn.execute("SELECT COUNT(*) FROM test_results").fetchone()[0]
        interview_count = conn.execute("SELECT COUNT(*) FROM interview_results").fetchone()[0]
        student_rows = []
        for student in students:
            perf = build_admin_student_performance(conn, student["id"])
            student_rows.append({"student": student, "performance": perf})
        return render_template(
            "admin_dashboard.html", active_page="students",
            students=student_rows, total_students=len(students),
            total_teachers=teachers_count, total_tests=test_count,
            total_interviews=interview_count
        )
    finally:
        conn.close()


@app.route("/admin/teachers")
@app.route("/admin/staff")
def admin_staff_details():
    if not admin_required():
        return redirect(url_for("homepage", portal="admin"))
    conn = get_db_connection()
    try:
        teachers = conn.execute("""
            SELECT id, name, email, photo, created_at
            FROM teachers ORDER BY id DESC
        """).fetchall()
        total_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        test_count = conn.execute("SELECT COUNT(*) FROM test_results").fetchone()[0]
        interview_count = conn.execute("SELECT COUNT(*) FROM interview_results").fetchone()[0]
        return render_template(
            "admin_dashboard.html", active_page="staff", teachers=teachers,
            total_students=total_students, total_teachers=len(teachers),
            total_tests=test_count, total_interviews=interview_count
        )
    finally:
        conn.close()


@app.route("/admin/student-performance")
def admin_student_performance():
    if not admin_required():
        return redirect(url_for("homepage", portal="admin"))
    conn = get_db_connection()
    try:
        students = conn.execute("""
            SELECT id, name, email, college_name
            FROM students ORDER BY name COLLATE NOCASE
        """).fetchall()
        rows = []
        for student in students:
            perf = build_admin_student_performance(conn, student["id"])
            rows.append({"student": student, "performance": perf})
        total_tests = conn.execute("SELECT COUNT(*) FROM test_results").fetchone()[0]
        total_interviews = conn.execute("SELECT COUNT(*) FROM interview_results").fetchone()[0]
        return render_template(
            "admin_dashboard.html", active_page="performance",
            performance_rows=rows, total_students=len(students),
            total_teachers=conn.execute("SELECT COUNT(*) FROM teachers").fetchone()[0],
            total_tests=total_tests, total_interviews=total_interviews
        )
    finally:
        conn.close()


@app.route("/admin/student/<int:student_id>")
def admin_student_detail(student_id):
    if not admin_required():
        return redirect(url_for("homepage", portal="admin"))
    conn = get_db_connection()
    try:
        student = conn.execute("""
            SELECT id, name, email, age, photo, phone, address, college_name,
                   technical_skills, languages, profile_summary, resume_file, created_at
            FROM students WHERE id = ?
        """, (student_id,)).fetchone()
        if not student:
            flash("Student record not found.", "error")
            return redirect(url_for("admin_dashboard"))
        performance = build_admin_student_performance(conn, student_id)
        return render_template(
            "admin_dashboard.html", active_page="student_detail",
            selected_student=student, performance=performance,
            total_students=conn.execute("SELECT COUNT(*) FROM students").fetchone()[0],
            total_teachers=conn.execute("SELECT COUNT(*) FROM teachers").fetchone()[0],
            total_tests=conn.execute("SELECT COUNT(*) FROM test_results").fetchone()[0],
            total_interviews=conn.execute("SELECT COUNT(*) FROM interview_results").fetchone()[0]
        )
    finally:
        conn.close()

@app.route("/admin/manage-job-descriptions")
def admin_manage_jobs():
    if not session.get("is_admin"):
        flash("Please log in as admin to access this page.", "error")
        return redirect(url_for("homepage", portal="admin"))
    
    conn = get_db_connection()
    jobs = conn.execute("SELECT * FROM job_descriptions ORDER BY id DESC").fetchall()
    conn.close()

    return render_template("admin_manage_jobs.html", jobs=jobs)

@app.route("/admin/add-job-description", methods=["POST"])
def add_job_description():
    if not session.get("is_admin"):
        return redirect(url_for("homepage", portal="admin"))

    company_name = request.form.get("company_name", "").strip()
    role = request.form.get("role", "").strip()
    skills = request.form.get("skills", "").strip()
    job_description = request.form.get("job_description", "").strip()
    key_responsibilities = request.form.get("key_responsibilities", "").strip()
    educational_qualification = request.form.get("educational_qualification", "").strip()
    preferred_skills = request.form.get("preferred_skills", "").strip()

    if not company_name or not role or not skills or not job_description:
        flash("Required fields (Company Name, Role, Skills, Description) must be filled.", "error")
        return redirect(url_for("admin_manage_jobs"))

    conn = get_db_connection()
    conn.execute("""
        INSERT INTO job_descriptions (company_name, role, skills, job_description, key_responsibilities, educational_qualification, preferred_skills)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (company_name, role, skills, job_description, key_responsibilities, educational_qualification, preferred_skills))
    conn.commit()
    conn.close()

    flash("Job description added successfully!", "success")
    return redirect(url_for("admin_manage_jobs"))

@app.route("/admin/edit-job-description/<int:job_id>", methods=["POST"])
def edit_job_description(job_id):
    if not session.get("is_admin"):
        return redirect(url_for("homepage", portal="admin"))

    company_name = request.form.get("company_name", "").strip()
    role = request.form.get("role", "").strip()
    skills = request.form.get("skills", "").strip()
    job_description = request.form.get("job_description", "").strip()
    key_responsibilities = request.form.get("key_responsibilities", "").strip()
    educational_qualification = request.form.get("educational_qualification", "").strip()
    preferred_skills = request.form.get("preferred_skills", "").strip()

    if not company_name or not role or not skills or not job_description:
        flash("Required fields cannot be empty.", "error")
        return redirect(url_for("admin_manage_jobs"))

    conn = get_db_connection()
    conn.execute("""
        UPDATE job_descriptions 
        SET company_name = ?, role = ?, skills = ?, job_description = ?, key_responsibilities = ?, educational_qualification = ?, preferred_skills = ?
        WHERE id = ?
    """, (company_name, role, skills, job_description, key_responsibilities, educational_qualification, preferred_skills, job_id))
    conn.commit()
    conn.close()

    flash("Job description updated successfully!", "success")
    return redirect(url_for("admin_manage_jobs"))

@app.route("/admin/delete-job-description/<int:job_id>", methods=["POST"])
def delete_job_description(job_id):
    if not session.get("is_admin"):
        return redirect(url_for("homepage", portal="admin"))

    conn = get_db_connection()
    conn.execute("DELETE FROM job_descriptions WHERE id = ?", (job_id,))
    conn.commit()
    conn.close()

    flash("Job description deleted successfully.", "success")
    return redirect(url_for("admin_manage_jobs"))


@app.route("/admin/logout")
def admin_logout():
    session.clear()
    flash("You have been logged out successfully.", "success")
    return redirect(url_for("homepage"))


@app.route("/student/register", methods=["POST"])
def student_register():
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip().lower()
    age_text = request.form.get("age", "").strip()
    password = request.form.get("password", "").strip()
    photo = request.files.get("photo")

    if not name or not email or not age_text or not password:
        flash("Please fill in all required fields.", "error")
        return redirect(url_for("homepage", portal="student", mode="register"))

    try:
        age = int(age_text)
        if age < 15 or age > 100:
            raise ValueError
    except ValueError:
        flash("Please enter a valid age between 15 and 100.", "error")
        return redirect(url_for("homepage", portal="student", mode="register"))

    if len(password) < 6:
        flash("Password must contain at least 6 characters.", "error")
        return redirect(url_for("homepage", portal="student", mode="register"))

    if not photo or not photo.filename or not allowed_file(photo.filename, ALLOWED_PHOTO_EXTENSIONS):
        flash("Please upload a valid profile photo.", "error")
        return redirect(url_for("homepage", portal="student", mode="register"))

    conn = get_db_connection()
    existing = conn.execute("SELECT id FROM students WHERE email = ?", (email,)).fetchone()
    if existing:
        conn.close()
        flash("This email is already registered. Please log in.", "error")
        return redirect(url_for("homepage", portal="student"))

    filename = secure_filename(photo.filename)
    extension = filename.rsplit(".", 1)[1].lower()
    saved_filename = f"student_{uuid.uuid4().hex}.{extension}"
    photo.save(os.path.join(app.config["UPLOAD_FOLDER"], saved_filename))
    photo_path = f"uploads/{saved_filename}"

    try:
        conn.execute("INSERT INTO students (name, email, age, password, photo) VALUES (?, ?, ?, ?, ?)",
                     (name, email, age, password, photo_path))
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        flash("This email is already registered.", "error")
        return redirect(url_for("homepage", portal="student"))
    finally:
        conn.close()

    flash("Registration successful. Please log in.", "success")
    return redirect(url_for("homepage", portal="student"))

@app.route("/student/login", methods=["POST"])
def student_login():
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "").strip()

    if not email or not password:
        flash("Please enter both email and password.", "error")
        return redirect(url_for("homepage", portal="student"))

    conn = get_db_connection()
    student = conn.execute("SELECT * FROM students WHERE email = ?", (email,)).fetchone()
    conn.close()

    if student and student["password"] == password:
        session.clear()
        session["student_id"] = student["id"]
        return redirect(url_for("student_dashboard"))

    flash("Invalid email or password. Please try again.", "error")
    return redirect(url_for("homepage", portal="student"))

@app.route("/student/dashboard")
def student_dashboard():
    student_id = session.get("student_id")
    if not student_id:
        flash("Please log in to access the student dashboard.", "error")
        return redirect(url_for("homepage", portal="student"))

    conn = get_db_connection()
    try:
        student = conn.execute("""
            SELECT id, name, email, age, photo, college_name, technical_skills
            FROM students WHERE id = ?
        """, (student_id,)).fetchone()

        if student is None:
            session.clear()
            flash("Student account not found. Please log in again.", "error")
            return redirect(url_for("homepage", portal="student"))

        
        test_rows = conn.execute("""
            SELECT category, score, total_questions, created_at
            FROM test_results
            WHERE student_id = ?
            ORDER BY created_at DESC, id DESC
        """, (student_id,)).fetchall()

        interview_rows = conn.execute("""
            SELECT score, overall_emotion, created_at
            FROM interview_results
            WHERE student_id = ?
            ORDER BY created_at DESC, id DESC
        """, (student_id,)).fetchall()

        categories = ["technical", "coding", "aptitude", "communication"]
        category_stats = []
        for category in categories:
            rows = [r for r in test_rows if (r["category"] or "").lower() == category]
            latest = rows[0] if rows else None
            pct = round((float(latest["score"] or 0) / float(latest["total_questions"])) * 100, 1) if latest and float(latest["total_questions"] or 0) > 0 else None
            category_stats.append({
                "name": category.title(),
                "attempts": len(rows),
                "latest_score": pct
            })

        test_percentages = [
            (float(r["score"] or 0) / float(r["total_questions"])) * 100
            for r in test_rows if float(r["total_questions"] or 0) > 0
        ]
        interview_scores = [float(r["score"] or 0) for r in interview_rows if r["score"] is not None]
        test_average = round(sum(test_percentages) / len(test_percentages), 1) if test_percentages else None
        interview_average = round(sum(interview_scores) / len(interview_scores), 1) if interview_scores else None

        
        all_scores = test_percentages + interview_scores
        overall_score = round(sum(all_scores) / len(all_scores), 1) if all_scores else None

        latest_interview_emotion = (
            interview_rows[0]["overall_emotion"]
            if interview_rows else None
        )
        recent_items = []
        for r in test_rows[:4]:
            total = float(r["total_questions"] or 0)
            score = round((float(r["score"] or 0) / total) * 100, 1) if total else 0
            recent_items.append({"title": (r["category"] or "Test").title() + " Test",
                                 "score": score, "date": r["created_at"]})
        for r in interview_rows[:4]:
            recent_items.append({"title": "Mock Interview",
                                 "score": float(r["score"] or 0), "date": r["created_at"]})
        recent_items.sort(key=lambda x: x["date"] or "", reverse=True)

        return render_template(
            "student_dashboard.html",
            student=student,
            test_count=len(test_rows),
            interview_count=len(interview_rows),
            test_average=test_average,
            interview_average=interview_average,
            overall_score=overall_score,
            category_stats=category_stats,
            latest_interview_emotion=latest_interview_emotion,
            recent_items=recent_items[:5]
        )
    finally:
        conn.close()

@app.route("/student/resume-analysis", methods=["POST"])
def resume_analysis():
    student_id = session.get("student_id")
    if not student_id:
        flash("Please log in first.", "error")
        return redirect(url_for("homepage", portal="student"))

    file = request.files.get("resume_file")
    if not file or file.filename == "":
        flash("Please select a resume PDF.", "error")
        return redirect(url_for("student_dashboard"))

    if not allowed_file(file.filename, ALLOWED_RESUME_EXTENSIONS):
        flash("Invalid file format. Please upload a PDF resume.", "error")
        return redirect(url_for("student_dashboard"))

    try:
        resMgr = PDFResourceManager()
        retData = io.StringIO()
        txt_converter = TextConverter(resMgr, retData, laparams=LAParams())
        interpreter = PDFPageInterpreter(resMgr, txt_converter)
        for page in PDFPage.get_pages(file):
            interpreter.process_page(page)
        resume_text = retData.getvalue()

        
        
        detected = extract_skill(resume_text) + extract_skill_1(resume_text)
        skills_detected = list(dict.fromkeys(
            skill.strip().capitalize()
            for skill in detected
            if skill and skill.strip()
        ))
        normalized_skills = [skill.lower() for skill in skills_detected]

        
        
        marks = extract_marks(resume_text)
        cgpa_values = []
        for item in marks:
            lowered = item.lower()
            if "cgpa" in lowered:
                numbers = re.findall(r"\d+(?:\.\d+)?", lowered)
                if numbers:
                    value = float(numbers[-1])
                    if 0 <= value <= 10:
                        cgpa_values.append(value)
        cgpa_value = max(cgpa_values) if cgpa_values else None

        
        
        model_skills = {
            "python", "css", "javascript", "php", "java",
            "sql", "ruby", "html", "bootstrap", "c"
        }
        supported_skills = list(dict.fromkeys(
            skill for skill in normalized_skills if skill in model_skills
        ))

        company_predictions = []
        for skill_name in supported_skills:
            predicted_companies = predict(cgpa_value, skill_name) 
            if predicted_companies:
                if isinstance(predicted_companies, list):
                    company_predictions.extend(predicted_companies)
                else:
                    company_predictions.append(predicted_companies)

        
        unique_companies = list(dict.fromkeys([c for c in company_predictions if c]))
        companies = unique_companies[:1]  

        
        role_text = suggest_roles(normalized_skills)
        job_roles = [
            role.strip() for role in role_text.split(",") 
            if role.strip() and role.strip().lower() != 'unknown role'
        ]
        job_roles = list(dict.fromkeys(job_roles))
        conn = get_db_connection()
        student = conn.execute(
            "SELECT id, name, email, age, photo FROM students WHERE id = ?",
            (student_id,)
        ).fetchone()
        conn.close()

        return render_template(
            "resume_analysis_result.html",
            student=student,
            companies=companies,
            job=job_roles,
            skills_detected=skills_detected
        )

    except Exception as e:
        app.logger.exception("Resume analysis failed")
        flash(f"Error processing resume: {str(e)}", "error")
        return redirect(url_for("student_dashboard"))

@app.route("/student/mock-interview")
def mock_interview():
    student_id = session.get("student_id")
    if not student_id:
        flash("Please log in to access the mock interview.", "error")
        return redirect(url_for("homepage", portal="student"))
    
    conn = get_db_connection()
    student = conn.execute("SELECT id, name, email, age, photo FROM students WHERE id = ?", (student_id,)).fetchone()
    conn.close()
    
    if not student:
        session.clear()
        return redirect(url_for("homepage", portal="student"))
        
    return render_template("mock_interview.html", student=student)

@app.route("/api/predict-emotion", methods=["POST"])
def predict_emotion():
    if not emotion_model:
        return {"error": "Emotion model not loaded on server."}, 500
    
    file = request.files.get("frame")
    if not file:
        return {"error": "No image frame provided."}, 400
        
    try:
        in_memory_file = io.BytesIO(file.read())
        file_bytes = np.asarray(bytearray(in_memory_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if img is None:
            return {"error": "Invalid image format."}, 400
            
        img_resized = cv2.resize(img, (224, 224))
        img_array = np.expand_dims(img_resized, axis=0) / 255.0
        
        predictions = emotion_model.predict(img_array)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]))
        detected_emotion = EMOTION_CLASSES[predicted_class_idx]
        
        return {"emotion": detected_emotion, "confidence": confidence}
    except Exception as e:
        return {"error": str(e)}, 500

@app.route("/student/submit-interview", methods=["POST"])
def submit_interview():

    student_id = session.get("student_id")

    if not student_id:
        return redirect(url_for("homepage", portal="student"))

    answers_json = request.form.get("answers", "[]")
    overall_emotion = request.form.get("overall_emotion", "Neutral")

    print("RECEIVED ANSWERS:", answers_json)
    print("FORM DATA:", request.form.to_dict())

    try:
        answers = json.loads(answers_json)

        if not isinstance(answers, list) or not answers:
            flash("Interview answers are missing.", "error")
            return redirect(url_for("student_dashboard"))

    except (json.JSONDecodeError, TypeError):
        flash("Invalid interview answers.", "error")
        return redirect(url_for("student_dashboard"))

    conn = get_db_connection()

    cursor = conn.execute("""
        INSERT INTO interview_results
        (
            student_id,
            score,
            overall_emotion,
            answers_json
        )
        VALUES (?, ?, ?, ?)
    """, (
        student_id,
        0,
        overall_emotion,
        json.dumps(answers)
    ))

    result_id = cursor.lastrowid

    conn.commit()
    conn.close()

    print("INTERVIEW RESULT ID:", result_id)

    return redirect(
        url_for("interview_result", result_id=result_id)
    )
@app.route("/student/interview-result/<int:result_id>")
def interview_result(result_id):


    student_id = session.get("student_id")

    print (student_id)

    if not student_id:
        return redirect(url_for("homepage", portal="student"))

    conn = get_db_connection()

    student = conn.execute("""
        SELECT id, name, email, age, photo
        FROM students
        WHERE id = ?
    """, (student_id,)).fetchone()

    result = conn.execute("""
        SELECT *
        FROM interview_results
        WHERE id = ? AND student_id = ?
    """, (result_id, student_id)).fetchone()

    conn.close()

    if not result:
        flash("Interview result not found.", "error")
        return redirect(url_for("student_dashboard"))

    result = dict(result)

    feedback = None

    if result.get("llm_feedback"):

        try:
            feedback = json.loads(result["llm_feedback"])

        except (json.JSONDecodeError, TypeError):
            feedback = None

    if feedback is None:

        try:

            answers = json.loads(
                result.get("answers_json") or "[]"
            )

            if not answers:
                flash(
                    "No interview answers available for AI evaluation.",
                    "error"
                )
                return redirect(url_for("student_dashboard"))

            feedback = generate_interview_feedback(answers)

            conn = get_db_connection()

            conn.execute("""
                UPDATE interview_results
                SET score = ?, llm_feedback = ?
                WHERE id = ? AND student_id = ?
            """, (
                feedback["overall_score"],
                json.dumps(feedback),
                result_id,
                student_id
            ))

            conn.commit()
            conn.close()

            print("AI FEEDBACK SAVED SUCCESSFULLY")


        except Exception as e:

            print("LLM Interview Evaluation Error:", e)

            flash(
                "AI evaluation failed. Please try again.",
                "error"
            )

            return redirect(url_for("student_dashboard"))

    result["score"] = feedback["overall_score"]

    return render_template(
        "mock_interview_result.html",
        student=student,
        result=result,
        feedback=feedback
    )

@app.route("/student/test/<category>")
def take_test(category):
    student_id = session.get("student_id")
    if not student_id:
        flash("Please log in first.", "error")
        return redirect(url_for("homepage", portal="student"))

    if category not in ['technical', 'coding', 'aptitude', 'communication']:
        flash("Invalid test category.", "error")
        return redirect(url_for("student_dashboard"))

    conn = get_db_connection()
    student = conn.execute("SELECT id, name, email, age, photo FROM students WHERE id = ?", (student_id,)).fetchone()
    questions = conn.execute("SELECT * FROM questions WHERE category = ?", (category,)).fetchall()
    conn.close()

    return render_template("take_test.html", student=student, questions=questions, category=category)


@app.route("/student/skill-recommendation")
def skill_recommendation():

    student_id = session.get("student_id")

    if not student_id:
        flash("Please log in first.", "error")
        return redirect(url_for("homepage", portal="student"))

    categories = [
        "technical",
        "coding",
        "aptitude",
        "communication"
    ]

    analysis = None
    analysis_error = None

    
    
    

    conn = get_db_connection()

    try:

        student = conn.execute("""
            SELECT id, name, email, photo
            FROM students
            WHERE id = ?
        """, (student_id,)).fetchone()

        if not student:
            flash("Student account not found.", "error")
            return redirect(url_for("homepage", portal="student"))

        results = {}

        for category in categories:

            result = conn.execute("""
                SELECT *
                FROM test_results
                WHERE student_id = ?
                AND category = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 1
            """, (student_id, category)).fetchone()

            results[category] = (
                dict(result) if result else None
            )

    finally:
        conn.close()

    
    
    

    completed = [
        category
        for category in categories
        if results[category] is not None
    ]

    missing = [
        category
        for category in categories
        if results[category] is None
    ]

    
    
    

    if not missing:

        source_ids = {
            category: results[category]["id"]
            for category in categories
        }

        try:

            conn = get_db_connection()

            try:

                latest_analysis = conn.execute("""
                    SELECT *
                    FROM skill_analyses
                    WHERE student_id = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT 1
                """, (student_id,)).fetchone()

            finally:
                conn.close()

            
            

            if latest_analysis:

                try:

                    saved_source_ids = json.loads(
                        latest_analysis["source_results"]
                    )

                    if saved_source_ids == source_ids:

                        analysis = json.loads(
                            latest_analysis["analysis_json"]
                        )

                except (json.JSONDecodeError, TypeError) as e:

                    app.logger.warning(
                        "Stored skill analysis JSON is invalid: %s",
                        str(e)
                    )

            
            

            if analysis is None:

                analysis, missing = generate_student_skill_analysis(
                    student_id
                )

                if analysis is None:

                    analysis_error = (
                        "Unable to generate skill recommendations. "
                        "Please try again."
                    )

        except Exception as e:

            app.logger.exception(
                "Skill recommendation generation failed"
            )

            analysis_error = (
                "Skill recommendation generation failed. "
                "Please try again."
            )

    
    
    

    scores = {}

    for category in categories:

        result = results[category]

        if result:

            total = result["total_questions"]

            percentage = round(
                (result["score"] / total) * 100,
                2
            ) if total else 0

            scores[category] = {
                "score": result["score"],
                "total": total,
                "percentage": percentage
            }

        else:

            scores[category] = None

    
    
    

    return render_template(
        "skill_recommendation.html",
        student=student,
        results=results,
        scores=scores,
        completed=completed,
        missing=missing,
        analysis=analysis,
        analysis_error=analysis_error
    )


def evaluate_open_answer(category, question, student_answer):

    if not student_answer.strip():
        return {
            "marks": 0,
            "feedback": "No answer provided."
        }

    prompt = f"""
You are an educational assessment evaluator.

Category: {category}

Question:
{question['question_text']}

Expected answer:
{question['answer_text'] or question['sample_output'] or 'Not provided'}

Student answer:
{student_answer[:5000]}

Evaluate the answer fairly.

For CODING:
- Check logical correctness.
- Compare with expected solution and sample output.
- Check edge cases where possible.
- Consider code readability.
- Do not claim code was executed.

For COMMUNICATION:
- Check relevance.
- Check grammar.
- Check sentence construction.
- Check clarity and vocabulary.

Give a score between 0 and 1.

Return ONLY JSON:
{{
    "marks": 0.0,
    "feedback": "Specific explanation",
    "strength": "What was good",
    "improvement": "What should improve"
}}
"""

    try:
        response = ollama.chat(
            model="gemma3:4b",
            messages=[{"role": "user", "content": prompt}],
            format="json"
        )

        data = json.loads(response["message"]["content"])

        marks = float(data.get("marks", 0))
        marks = max(0, min(1, marks))

        return {
            "marks": marks,
            "feedback": str(data.get("feedback", "")),
            "strength": str(data.get("strength", "")),
            "improvement": str(data.get("improvement", ""))
        }

    except Exception:
        app.logger.exception("Answer evaluation failed")

        return {
            "marks": 0,
            "feedback": "AI evaluation unavailable. Please review this answer manually."
        }

@app.route("/student/submit-test/<category>", methods=["POST"])
def submit_test(category):

    student_id = session.get("student_id")

    if not student_id:
        return redirect(url_for("homepage", portal="student"))

    allowed_categories = [
        "technical",
        "coding",
        "aptitude",
        "communication"
    ]

    if category not in allowed_categories:
        flash("Invalid test category.", "error")
        return redirect(url_for("student_dashboard"))

    conn = get_db_connection()

    questions = conn.execute(
        "SELECT * FROM questions WHERE category = ?",
        (category,)
    ).fetchall()

    if not questions:
        conn.close()
        flash("No questions available for this test.", "error")
        return redirect(url_for("student_dashboard"))

    total_marks = len(questions)
    obtained_marks = 0

    evaluated_answers = []

    try:

        for q in questions:

            q_id = q["id"]

            user_answer = request.form.get(
                f"q_{q_id}", ""
            ).strip()

            correct_answer = str(
                q["correct_answer"] or ""
            ).strip()

            feedback = ""

            
            if category in ["technical", "aptitude"]:

                is_correct = (
                    user_answer.casefold() ==
                    correct_answer.casefold()
                    and bool(user_answer)
                    and bool(correct_answer)
                )

                marks = 1.0 if is_correct else 0.0

                feedback = (
                    "Correct answer."
                    if is_correct
                    else f"Incorrect. Expected answer: {correct_answer}"
                )

            
            else:

                evaluation = evaluate_open_answer(
                    category,
                    q,
                    user_answer
                )

                marks = evaluation["marks"]
                feedback = evaluation["feedback"]

                if evaluation.get("strength"):
                    feedback += (
                        " Strength: " +
                        evaluation["strength"]
                    )

                if evaluation.get("improvement"):
                    feedback += (
                        " Improvement: " +
                        evaluation["improvement"]
                    )

            obtained_marks += marks

            evaluated_answers.append({
                "question_id": q_id,
                "answer": user_answer,
                "correct_answer": correct_answer,
                "marks": marks,
                "feedback": feedback
            })

        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO test_results
            (student_id, category, score, total_questions)
            VALUES (?, ?, ?, ?)
        """, (
            student_id,
            category,
            round(obtained_marks, 2),
            total_marks
        ))

        result_id = cursor.lastrowid

        for item in evaluated_answers:

            cursor.execute("""
                INSERT INTO student_test_answers
                (
                    result_id,
                    student_id,
                    question_id,
                    category,
                    student_answer,
                    correct_answer,
                    marks_awarded,
                    max_marks,
                    ai_feedback
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                result_id,
                student_id,
                item["question_id"],
                category,
                item["answer"],
                item["correct_answer"],
                item["marks"],
                1,
                item["feedback"]
            ))

        conn.commit()

    except Exception:

        conn.rollback()
        app.logger.exception("Test submission failed")

        flash("Error evaluating your test.", "error")
        return redirect(url_for("take_test", category=category))

    finally:
        conn.close()

    flash(
        f"Test submitted! Score: {obtained_marks:.2f}/{total_marks}",
        "success"
    )

    return redirect(
        url_for("test_result_summary", result_id=result_id)
    )

@app.route("/student/test-result/<int:result_id>")
def test_result_summary(result_id):
    student_id = session.get("student_id")
    if not student_id:
        flash("Please log in first.", "error")
        return redirect(url_for("homepage", portal="student"))

    conn = get_db_connection()
    student = conn.execute("SELECT id, name, email, age, photo FROM students WHERE id = ?", (student_id,)).fetchone()
    result = conn.execute("SELECT * FROM test_results WHERE id = ? AND student_id = ?", (result_id, student_id)).fetchone()
    conn.close()

    if not result:
        flash("Test result not found.", "error")
        return redirect(url_for("student_dashboard"))

    return render_template("test_result.html", student=student, result=result)

@app.route("/student/ats")
def student_ats():
    student_id = session.get("student_id")
    if not student_id:
        flash("Please log in first.", "error")
        return redirect(url_for("homepage", portal="student"))

    conn = get_db_connection()
    student = conn.execute("SELECT id, name, email, age, photo FROM students WHERE id = ?", (student_id,)).fetchone()
    jobs = conn.execute("SELECT * FROM job_descriptions ORDER BY id DESC").fetchall()
    conn.close()

    return render_template("student_ats.html", student=student, jobs=jobs)

ATS_SKILL_PATTERNS = {
    "Python": [r"\bpython\b"],
    "Java": [r"\bjava\b"],
    "JavaScript": [r"\bjavascript\b", r"\bjs\b"],
    "HTML": [r"\bhtml5?\b"],
    "CSS": [r"\bcss3?\b"],
    "SQL": [r"\bsql\b"],
    "MySQL": [r"\bmysql\b"],
    "PostgreSQL": [r"\bpostgresql\b"],
    "MongoDB": [r"\bmongodb\b"],
    "Flask": [r"\bflask\b"],
    "Django": [r"\bdjango\b"],
    "FastAPI": [r"\bfastapi\b"],
    "REST API": [r"\brest\s*api\b", r"\brestful\s*api\b"],
    "OOP": [
        r"\boop\b",
        r"\bobject[- ]oriented programming\b"
    ],
    "Data Structures and Algorithms": [
        r"\bdsa\b",
        r"\bdata structures and algorithms\b",
        r"\bdata structures\b",
        r"\balgorithms\b"
    ],
    "Machine Learning": [r"\bmachine learning\b"],
    "Deep Learning": [r"\bdeep learning\b"],
    "Artificial Intelligence": [
        r"\bartificial intelligence\b",
        r"\bai\b"
    ],
    "Pandas": [r"\bpandas\b"],
    "NumPy": [r"\bnumpy\b"],
    "TensorFlow": [r"\btensorflow\b"],
    "PyTorch": [r"\bpytorch\b"],
    "Git": [r"\bgit\b"],
    "GitHub": [r"\bgithub\b"],
    "Docker": [r"\bdocker\b"],
    "AWS": [r"\baws\b", r"\bamazon web services\b"],
    "Linux": [r"\blinux\b"],
    "C": [r"\bc programming\b"],
    "C++": [r"\bc\+\+\b"],
    "C#": [r"\bc#\b"],
    "Bootstrap": [r"\bbootstrap\b"],
    "React": [r"\breact(?:\.js)?\b"],
    "Node.js": [r"\bnode\.?js\b"],
    "PHP": [r"\bphp\b"],
    "Agile": [r"\bagile\b"],
    "Unit Testing": [r"\bunit testing\b"],
    "API Development": [r"\bapi development\b"],
    "Problem Solving": [r"\bproblem solving\b"]
}


def detect_ats_skills(text):

    text = text.lower()
    detected = []

    for skill, patterns in ATS_SKILL_PATTERNS.items():

        for pattern in patterns:

            if re.search(pattern, text, re.IGNORECASE):

                detected.append(skill)
                break

    return detected


def calculate_ats_score(resume_text, job):

    
    job_text = " ".join([
        str(job["role"] or ""),
        str(job["skills"] or ""),
        str(job["job_description"] or ""),
        str(job["key_responsibilities"] or ""),
        str(job["preferred_skills"] or "")
    ])

    
    resume_skills = detect_ats_skills(resume_text)
    required_skills = detect_ats_skills(job_text)

    
    resume_skills = list(dict.fromkeys(resume_skills))
    required_skills = list(dict.fromkeys(required_skills))

    matching_skills = [
        skill for skill in required_skills
        if skill in resume_skills
    ]

    missing_skills = [
        skill for skill in required_skills
        if skill not in resume_skills
    ]

    
    if required_skills:

        score = round(
            (len(matching_skills) / len(required_skills)) * 100
        )

    else:

        score = 0

    return {
        "score": score,
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "resume_skills": resume_skills,
        "required_skills": required_skills,
        "matched_count": len(matching_skills),
        "total_required": len(required_skills)
    }



@app.route("/student/ats-analyze", methods=["POST"])
def ats_analyze():

    student_id = session.get("student_id")

    if not student_id:
        flash("Please log in first.", "error")
        return redirect(url_for("homepage", portal="student"))

    job_id = request.form.get("job_id")
    file = request.files.get("resume_file")

    if not job_id or not file or not file.filename:

        flash("Select a job and upload your resume.", "error")
        return redirect(url_for("student_ats"))

    if not allowed_file(file.filename, ALLOWED_RESUME_EXTENSIONS):

        flash("Please upload a PDF resume.", "error")
        return redirect(url_for("student_ats"))

    try:

        
        
        

        resMgr = PDFResourceManager()
        retData = io.StringIO()

        txt_converter = TextConverter(
            resMgr,
            retData,
            laparams=LAParams()
        )

        interpreter = PDFPageInterpreter(
            resMgr,
            txt_converter
        )

        for page in PDFPage.get_pages(file):
            interpreter.process_page(page)

        resume_text = retData.getvalue()

        txt_converter.close()

        if not resume_text.strip():

            flash(
                "No readable text found. Please upload a text-based PDF.",
                "error"
            )

            return redirect(url_for("student_ats"))

        
        
        

        conn = get_db_connection()

        student = conn.execute(
            "SELECT * FROM students WHERE id = ?",
            (student_id,)
        ).fetchone()

        job = conn.execute(
            "SELECT * FROM job_descriptions WHERE id = ?",
            (job_id,)
        ).fetchone()

        conn.close()

        if not job:

            flash("Selected job not found.", "error")
            return redirect(url_for("student_ats"))

        
        
        

        ats_data = calculate_ats_score(
            resume_text,
            job
        )

        match_score = ats_data["score"]

        matching_skills = ats_data["matching_skills"]
        missing_skills = ats_data["missing_skills"]

        
        
        

        prompt = f"""
You are an experienced technical recruiter.

Analyze the candidate resume for the selected job.

JOB ROLE:
{job['role']}

COMPANY:
{job['company_name']}

JOB DESCRIPTION:
{job['job_description']}

REQUIRED SKILLS:
{job['skills']}

CANDIDATE RESUME:
{resume_text[:15000]}

PYTHON-CALCULATED ATS SCORE:
{match_score}%

MATCHING SKILLS:
{matching_skills}

MISSING SKILLS:
{missing_skills}

IMPORTANT:
Do not change or calculate another ATS score.
Use the provided Python-calculated score.

Return ONLY valid JSON in this format:

{{
    "key_points": [
        "Candidate strengths",
        "Job alignment",
        "Experience evaluation"
    ],
    "improvements": [
        "Specific resume improvement",
        "Technical improvement",
        "Project improvement"
    ],
    "professional_summary": "A revised professional summary based only on actual resume information.",
    "rewritten_bullets": [
        "Improved existing resume bullet point"
    ],
    "keywords": [
        "Relevant job keywords"
    ]
}}

Never invent experience, qualifications or technical skills.
"""

        ai_data = {}

        try:

            response = ollama.chat(
                model="gemma3:4b",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                format="json"
            )

            ai_output = response["message"]["content"]

            ai_data = json.loads(ai_output)

        except Exception as llm_error:

            app.logger.exception(
                "Ollama ATS analysis failed"
            )

            ai_data = {
                "key_points": [
                    "Resume text successfully extracted.",
                    f"{len(matching_skills)} required skills matched.",
                    "Technical skill comparison completed."
                ],
                "improvements": [
                    "Add relevant missing skills only if you genuinely possess them.",
                    "Include measurable achievements in project descriptions.",
                    "Describe your technical responsibilities clearly."
                ],
                "professional_summary": "",
                "rewritten_bullets": [],
                "keywords": []
            }

        
        
        

        key_points = ai_data.get("key_points", [])

        improvements = ai_data.get("improvements", [])

        professional_summary = ai_data.get(
            "professional_summary", ""
        )

        rewritten_bullets = ai_data.get(
            "rewritten_bullets", []
        )

        keywords = ai_data.get(
            "keywords", []
        )

        return render_template(
            "ats_result.html",

            student=student,
            job=job,

            match_score=match_score,

            matching_skills=matching_skills,
            missing_skills=missing_skills,

            key_points=key_points,
            improvements=improvements,

            professional_summary=professional_summary,
            rewritten_bullets=rewritten_bullets,
            keywords=keywords,

            resume_skills=ats_data["resume_skills"],
            required_skills=ats_data["required_skills"],

            matched_count=ats_data["matched_count"],
            total_required=ats_data["total_required"]
        )

    except Exception as e:

        app.logger.exception("ATS analysis failed")

        flash(
            f"Error processing ATS analysis: {str(e)}",
            "error"
        )

        return redirect(url_for("student_ats"))

def safe_json_parse(response):
    try:
        
        response = response.strip()
        response = re.sub(r"^```json\s*", "", response)
        response = re.sub(r"^```\s*", "", response)
        response = re.sub(r"\s*```$", "", response)

        
        start = response.find("{")
        end = response.rfind("}")

        if start == -1 or end == -1:
            raise ValueError("No valid JSON object found")

        response = response[start:end + 1]

        return json.loads(response)

    except (json.JSONDecodeError, ValueError) as e:
        app.logger.error("JSON parsing failed: %s", e)
        app.logger.error("AI response: %s", response)
        raise

@app.route("/student/profile", methods=["GET"])
def student_profile():
    student_id = session.get("student_id")
    if not student_id:
        flash("Please log in first.", "error")
        return redirect(url_for("homepage", portal="student"))

    conn = get_db_connection()
    student = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
    conn.close()

    if not student:
        session.clear()
        return redirect(url_for("homepage", portal="student"))

    return render_template("student_profile.html", student=student)

@app.route("/student/profile/update", methods=["POST"])
def update_student_profile():
    student_id = session.get("student_id")
    if not student_id:
        flash("Please log in first.", "error")
        return redirect(url_for("homepage", portal="student"))

    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip().lower()
    phone = request.form.get("phone", "").strip()
    college_name = request.form.get("college_name", "").strip()
    address = request.form.get("address", "").strip()
    technical_skills = request.form.get("technical_skills", "").strip()
    languages = request.form.get("languages", "").strip()  # Added Languages field
    profile_summary = request.form.get("profile_summary", "").strip()
    photo = request.files.get("photo")

    if not name or not email:
        flash("Name and Email are required fields.", "error")
        return redirect(url_for("student_profile"))

    conn = get_db_connection()
    student = conn.execute("SELECT photo, resume_file FROM students WHERE id = ?", (student_id,)).fetchone()
    photo_path = student["photo"] if student else None
    resume_path = student["resume_file"] if student and "resume_file" in student.keys() else ""
    old_resume_path = resume_path

    if photo and photo.filename:
        if not allowed_file(photo.filename, ALLOWED_PHOTO_EXTENSIONS):
            conn.close()
            flash("Please upload a valid profile photo (PNG, JPG, JPEG, GIF or WEBP).", "error")
            return redirect(url_for("student_profile"))
        filename = secure_filename(photo.filename)
        extension = filename.rsplit(".", 1)[1].lower()
        saved_filename = f"student_{uuid.uuid4().hex}.{extension}"
        photo.save(os.path.join(app.config["UPLOAD_FOLDER"], saved_filename))
        photo_path = f"uploads/{saved_filename}"

    resume_file = request.files.get("resume_file")
    if resume_file and resume_file.filename:
        if not allowed_file(resume_file.filename, ALLOWED_RESUME_EXTENSIONS):
            conn.close()
            flash("Please upload your resume in PDF format only.", "error")
            return redirect(url_for("student_profile"))
        resume_filename = f"resume_{student_id}_{uuid.uuid4().hex}.pdf"
        resume_file.save(os.path.join(app.config["RESUME_FOLDER"], resume_filename))
        resume_path = f"resumes/{resume_filename}"

    try:
        conn.execute("""
            UPDATE students
            SET name = ?, email = ?, phone = ?, college_name = ?, address = ?,
                technical_skills = ?, languages = ?, profile_summary = ?, photo = ?, resume_file = ?
            WHERE id = ?
        """, (name, email, phone, college_name, address, technical_skills,
              languages, profile_summary, photo_path, resume_path, student_id))
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        flash("This email address is already used by another account.", "error")
        return redirect(url_for("student_profile"))
    conn.close()

    if resume_path != old_resume_path and old_resume_path:
        old_file = os.path.join(BASE_DIR, "static", old_resume_path)
        if os.path.isfile(old_file):
            try:
                os.remove(old_file)
            except OSError:
                pass

    flash("Profile and resume updated successfully!" if resume_path != old_resume_path else "Profile updated successfully!", "success")
    return redirect(url_for("student_profile"))


def generate_interview_feedback(answers):

    import json

    prompt = f"""
You are an expert technical interviewer and Python developer.

Evaluate the student's five mock interview answers.

INTERVIEW ANSWERS:
{json.dumps(answers, indent=2)}

IMPORTANT EVALUATION RULES:

1. Evaluate each answer based on technical correctness.
2. Give a score between 0 and 10 for every answer.
3. Nonsense, irrelevant, or meaningless answers must receive very low scores.
4. Empty answers must receive 0.
5. Do not give fake praise.
6. Do not assume the student knows a topic without evidence.
7. Give technically correct improved answers.
8. Overall score must be calculated from the individual answer scores.
9. Overall score must be between 0 and 100.
10. Evaluate all five questions.

Return ONLY valid JSON.

Use EXACTLY this JSON structure:

{{
    "overall_score": 0,
    "performance_level": "Needs Improvement",
    "technical_knowledge": "Detailed technical evaluation",
    "communication": "Detailed communication evaluation",

    "answer_evaluations": [
        {{
            "question": "Original question",
            "student_answer": "Actual student answer",
            "score": 0,
            "status": "Incorrect",
            "mistakes": "Mistakes made by student",
            "correct_answer": "Technically correct improved answer",
            "improvement": "How to improve this answer"
        }}
    ],

    "strengths": [],
    "weaknesses": [],
    "study_recommendations": [],
    "improvement_plan": [],

    "final_recommendation": "Overall recommendation"
}}

Every key is mandatory.
Do not omit any key.
Return valid JSON only.
"""

    try:

        
        response = ollama.chat(
            model="gemma3:4b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional technical interview evaluator. "
                        "Evaluate answers honestly and return all mandatory "
                        "JSON keys. Never omit overall_score."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            format="json"
        )

        
        raw_feedback = response["message"]["content"]

        print("\n========== RAW OLLAMA RESPONSE ==========")
        print(raw_feedback)
        print("=========================================\n")

        
        if isinstance(raw_feedback, dict):
            feedback = raw_feedback
        else:
            feedback = json.loads(raw_feedback)

        if not isinstance(feedback, dict):
            raise ValueError("LLM response is not a JSON object.")

        
        
        

        overall_score = feedback.get("overall_score")

        
        if overall_score is None:
            overall_score = feedback.get("score")

        if overall_score is None:
            overall_score = feedback.get("overallScore")

        
        answer_evaluations = feedback.get("answer_evaluations", [])

        if not isinstance(answer_evaluations, list):
            answer_evaluations = []

        if overall_score is None:

            individual_scores = []

            for item in answer_evaluations:

                try:
                    score = float(item.get("score", 0))
                    individual_scores.append(max(0, min(10, score)))
                except (ValueError, TypeError, AttributeError):
                    individual_scores.append(0)

            if individual_scores:
                overall_score = round(
                    (sum(individual_scores) / len(individual_scores)) * 10
                )
            else:
                overall_score = 0

        try:
            overall_score = int(float(overall_score))
        except (ValueError, TypeError):
            overall_score = 0

        overall_score = max(0, min(100, overall_score))

        
        
        

        normalized_evaluations = []

        for index, answer_item in enumerate(answers):

            if not isinstance(answer_item, dict):
                answer_item = {}

            question = answer_item.get("question", "")
            student_answer = answer_item.get("answer", "")

            
            evaluation = (
                answer_evaluations[index]
                if index < len(answer_evaluations)
                and isinstance(answer_evaluations[index], dict)
                else {}
            )

            try:
                individual_score = int(
                    float(evaluation.get("score", 0))
                )
            except (ValueError, TypeError):
                individual_score = 0

            individual_score = max(0, min(10, individual_score))

            normalized_evaluations.append({

                "question": evaluation.get(
                    "question", question
                ),

                "student_answer": evaluation.get(
                    "student_answer", student_answer
                ),

                "score": individual_score,

                "status": evaluation.get(
                    "status",
                    "Incorrect" if individual_score < 5 else "Partially Correct"
                ),

                "mistakes": evaluation.get(
                    "mistakes",
                    "Evaluation details were not provided."
                ),

                "correct_answer": evaluation.get(
                    "correct_answer",
                    "A technically correct answer was not provided."
                ),

                "improvement": evaluation.get(
                    "improvement",
                    "Practice this question and improve your technical explanation."
                )

            })

        
        
        

        performance_level = feedback.get("performance_level")

        if not performance_level:

            if overall_score >= 85:
                performance_level = "Excellent"
            elif overall_score >= 70:
                performance_level = "Good"
            elif overall_score >= 50:
                performance_level = "Average"
            else:
                performance_level = "Needs Improvement"

        
        
        

        final_feedback = {

            "overall_score": overall_score,

            "performance_level": performance_level,

            "technical_knowledge": feedback.get(
                "technical_knowledge",
                "Technical evaluation was not provided."
            ),

            "communication": feedback.get(
                "communication",
                "Communication evaluation was not provided."
            ),

            "answer_evaluations": normalized_evaluations,

            "strengths": feedback.get(
                "strengths", []
            ),

            "weaknesses": feedback.get(
                "weaknesses", []
            ),

            "study_recommendations": feedback.get(
                "study_recommendations", []
            ),

            "improvement_plan": feedback.get(
                "improvement_plan", []
            ),

            "final_recommendation": feedback.get(
                "final_recommendation",
                "Continue practicing technical interview questions."
            )

        }

        print("\n========== FINAL EVALUATION ==========")
        print(json.dumps(final_feedback, indent=2))
        print("======================================\n")

        return final_feedback

    except Exception as e:

        print("Interview Feedback Generation Error:", str(e))

        raise



@app.route("/student/performance-analysis")
def student_performance_analysis():
    student_id = session.get("student_id")
    if not student_id:
        flash("Please log in to view performance analysis.", "error")
        return redirect(url_for("homepage", portal="student"))

    conn = get_db_connection()
    try:
        student = conn.execute("""
            SELECT id, name, email, photo
            FROM students
            WHERE id = ?
        """, (student_id,)).fetchone()

        if not student:
            session.clear()
            flash("Student account not found. Please log in again.", "error")
            return redirect(url_for("homepage", portal="student"))

        test_rows = conn.execute("""
            SELECT id, category, score, total_questions, created_at
            FROM test_results
            WHERE student_id = ?
            ORDER BY created_at ASC, id ASC
        """, (student_id,)).fetchall()

        interview_rows = conn.execute("""
            SELECT id, score, overall_emotion, emotions_breakdown,
                   llm_feedback, created_at
            FROM interview_results
            WHERE student_id = ?
            ORDER BY created_at ASC, id ASC
        """, (student_id,)).fetchall()

        
        categories = ["technical", "coding", "aptitude", "communication"]
        latest_by_category = {}
        test_history = []

        for row in test_rows:
            total = float(row["total_questions"] or 0)
            score = float(row["score"] or 0)
            percentage = round((score / total) * 100, 2) if total > 0 else 0
            category = (row["category"] or "").lower()

            test_history.append({
                "label": f"{category.title()} - {row['created_at']}",
                "category": category.title(),
                "percentage": percentage,
                "date": row["created_at"]
            })

            if category in categories:
                latest_by_category[category] = {
                    "score": score,
                    "total": total,
                    "percentage": percentage,
                    "date": row["created_at"]
                }

        category_labels = [c.title() for c in categories]
        category_scores = [
            latest_by_category.get(c, {}).get("percentage", 0)
            for c in categories
        ]
        category_attempt_counts = {
            c: sum(1 for row in test_rows if (row["category"] or "").lower() == c)
            for c in categories
        }

        interview_history = []
        emotion_counts = {}
        interview_strengths = []
        interview_weaknesses = []

        for row in interview_rows:
            interview_score = float(row["score"] or 0)
            interview_history.append({
                "label": f"Interview {row['id']}",
                "score": interview_score,
                "date": row["created_at"]
            })

            emotion = (row["overall_emotion"] or "").strip().title()
            if emotion:
                emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

            try:
                feedback = json.loads(row["llm_feedback"] or "{}")
                if isinstance(feedback, dict):
                    interview_strengths.extend(
                        x for x in feedback.get("strengths", [])
                        if isinstance(x, str) and x.strip()
                    )
                    interview_weaknesses.extend(
                        x for x in feedback.get("weaknesses", [])
                        if isinstance(x, str) and x.strip()
                    )
            except (json.JSONDecodeError, TypeError):
                pass

        
        assessment_percentages = [
            item["percentage"] for item in test_history
        ] + [
            item["score"] for item in interview_history
        ]
        overall_score = round(
            sum(assessment_percentages) / len(assessment_percentages), 2
        ) if assessment_percentages else 0

        test_count = len(test_rows)
        interview_count = len(interview_rows)
        total_assessments = test_count + interview_count

        
        recent_activity = []
        for item in test_history:
            recent_activity.append({
                "type": item["category"] + " Test",
                "score": item["percentage"],
                "date": item["date"]
            })
        for item in interview_history:
            recent_activity.append({
                "type": "Mock Interview",
                "score": item["score"],
                "date": item["date"]
            })
        recent_activity.sort(key=lambda x: x["date"] or "", reverse=True)
        recent_activity = recent_activity[:8]

        return render_template(
            "performance_analysis.html",
            student=student,
            overall_score=overall_score,
            total_assessments=total_assessments,
            test_count=test_count,
            interview_count=interview_count,
            category_labels=category_labels,
            category_scores=category_scores,
            category_attempt_counts=category_attempt_counts,
            test_history=test_history,
            interview_history=interview_history,
            emotion_labels=list(emotion_counts.keys()),
            emotion_values=list(emotion_counts.values()),
            emotion_counts=emotion_counts,
            strengths=list(dict.fromkeys(interview_strengths))[:6],
            weaknesses=list(dict.fromkeys(interview_weaknesses))[:6],
            recent_activity=recent_activity
        )
    except sqlite3.Error:
        app.logger.exception("Could not load student performance analysis")
        flash("Unable to load performance data right now.", "error")
        return redirect(url_for("student_dashboard"))
    finally:
        conn.close()


@app.route("/student/logout")
def student_logout():
    session.clear()
    flash("You have been logged out successfully.", "success")
    return redirect(url_for("homepage"))

init_db()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7103, debug=False)
