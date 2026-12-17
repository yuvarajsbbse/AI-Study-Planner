# app.py

from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import os
import re
import uuid
from datetime import datetime, timedelta, timezone

from config import SECRET_KEY, UPLOAD_FOLDER
from ai.pdf_reader import extract_text
from ai.topic_extractor import extract_topics, detect_units, is_metadata
from ai.planner import generate_study_plan
from database import init_db, ensure_chat_table, ensure_exam_table, migrate_schema
from gemini_service import generate_answer, GeminiError

app = Flask(__name__)

app.secret_key = SECRET_KEY
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

init_db()


# Safe schema upgrade for existing databases (adds file_id, removes
# rows left behind by the old subject-delete bug). Prints an honest
# report; never blocks startup.
_MIGRATION = migrate_schema(upload_folder=UPLOAD_FOLDER)

if _MIGRATION.get("error"):
    print("WARNING: schema migration issue:", _MIGRATION["error"])

if any(_MIGRATION.get(k) for k in (
        "file_id_added", "study_plan_backfilled", "progress_backfilled",
        "orphan_study_plan", "orphan_progress", "orphan_exams",
        "orphan_uploaded_files")):
    print("Schema migration applied:", _MIGRATION)


def get_db():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    # enforce foreign keys on every connection used by the app
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def calculate_percentage(plans):
    total = len(plans)

    if total == 0:
        return 0

    completed = sum(
        1 for plan in plans if plan["status"] == "Completed"
    )

    return round((completed / total) * 100)


def _create_plan_entries(conn, user_id, subject_id, start_date, end_date):
    """Generate plan rows for one subject and store them.

    Shared by the per-subject generation route and the planner hub,
    so both use the exact same generation logic (ai.planner).

    Returns (count, error). error is None on success, "subject"
    when the subject does not belong to the student, "nofile"
    when no syllabus was uploaded for it."""

    cur = conn.cursor()

    cur.execute(
        """
        SELECT * FROM subjects
        WHERE id=? AND user_id=?
        """,
        (
            subject_id,
            user_id
        )
    )

    subject = cur.fetchone()

    if subject is None:
        return 0, "subject"


    cur.execute(
        """
        SELECT id, file_name FROM uploaded_files
        WHERE subject_id=? AND user_id=?
        ORDER BY id DESC
        LIMIT 1
        """,
        (
            subject_id,
            user_id
        )
    )

    file = cur.fetchone()

    if file is None:
        return 0, "nofile"


    file_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        file["file_name"]
    )


    text = extract_text(file_path)


    topics = extract_topics(text)


    plan = generate_study_plan(
        topics,
        start_date,
        end_date
    )


    for item in plan:

        cur.execute(
            """
            INSERT INTO study_plan
            (user_id,subject_id,topic,study_date,status,file_id)

            VALUES(?,?,?,?,?,?)
            """,
            (
                user_id,
                subject_id,
                item["topic"],
                item["date"],
                item["status"],
                file["id"]
            )
        )


    conn.commit()

    return len(plan), None


def save_exam_date(conn, user_id, subject_id, exam_date):
    """Persist the Exam Date from the generation form (additive only).

    That field used to be ignored. It is now stored per student and
    subject so the dashboard countdown uses real saved dates.
    Invalid or empty values are skipped; the caller commits."""

    ensure_exam_table()

    exam_date = (exam_date or "").strip()

    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", exam_date):
        return

    try:
        datetime.strptime(exam_date, "%Y-%m-%d")
    except ValueError:
        return

    cur = conn.cursor()

    cur.execute(
        "UPDATE exams SET exam_date=? WHERE user_id=? AND subject_id=?",
        (exam_date, user_id, subject_id)
    )

    if cur.rowcount == 0:
        cur.execute(
            "INSERT INTO exams(user_id,subject_id,exam_date) VALUES(?,?,?)",
            (user_id, subject_id, exam_date)
        )


def get_exam_countdown(conn, user_id):
    """Days left to the nearest upcoming saved exam date.

    Returns (value, label) for the dashboard card, using the
    server's current date and the stored YYYY-MM-DD dates:
    future -> ("N", "Days Left"), today -> ("Today", "Exam day"),
    only past dates -> ("-", "No upcoming exams"),
    nothing saved -> ("-", "No exam scheduled")."""

    ensure_exam_table()

    today = datetime.now().date()

    cur = conn.cursor()

    cur.execute(
        "SELECT exam_date FROM exams WHERE user_id=? ORDER BY exam_date ASC",
        (user_id,)
    )

    saved = []

    for row in cur.fetchall():
        try:
            saved.append(
                datetime.strptime(
                    str(row[0])[:10], "%Y-%m-%d"
                ).date()
            )
        except (ValueError, TypeError, IndexError):
            continue

    upcoming = [day for day in saved if day >= today]

    if upcoming:
        days = (min(upcoming) - today).days

        if days == 0:
            return "Today", "Exam day"

        return str(days), "Days Left"

    if saved:
        return "-", "No upcoming exams"

    return "-", "No exam scheduled"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        name = request.form["name"].strip()
        email = request.form["email"].strip().lower()
        password = request.form["password"]

        conn = get_db()
        cur = conn.cursor()

        cur.execute(
            "SELECT id FROM users WHERE email=?",
            (email,)
        )

        if cur.fetchone():
            conn.close()
            flash("Email already exists")
            return redirect(url_for("signup"))

        hashed_password = generate_password_hash(password)

        cur.execute(
            """
            INSERT INTO users(name,email,password)
            VALUES(?,?,?)
            """,
            (name, email, hashed_password)
        )

        conn.commit()
        conn.close()

        flash("Registration Successful")
        return redirect(url_for("login"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form["email"].strip().lower()
        password = request.form["password"]

        conn = get_db()
        cur = conn.cursor()

        cur.execute(
            "SELECT * FROM users WHERE email=?",
            (email,)
        )

        user = cur.fetchone()

        conn.close()

        if user and check_password_hash(user["password"], password):

            session.clear()

            session["user_id"] = user["id"]
            session["name"] = user["name"]

            return redirect(url_for("dashboard"))

        flash("Invalid Email or Password")

    return render_template("login.html")


@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:
        return redirect(url_for("login"))


    conn = get_db()

    cur = conn.cursor()


    user_id = session["user_id"]


    cur.execute(
        """
        SELECT COUNT(*) AS total

        FROM subjects

        WHERE user_id=?

        """,
        (user_id,)
    )

    subjects_count = cur.fetchone()["total"]



    cur.execute(
        """
        SELECT COUNT(*) AS completed

        FROM progress

        WHERE user_id=? AND status='Completed'

        """,
        (user_id,)
    )

    completed_count = cur.fetchone()["completed"]



    cur.execute(
        """
        SELECT COUNT(*) AS pending

        FROM study_plan

        WHERE user_id=? AND status='Pending'

        """,
        (user_id,)
    )

    pending_count = cur.fetchone()["pending"]



    cur.execute(
        """
        SELECT SUM(score) AS score

        FROM progress

        WHERE user_id=?

        """,
        (user_id,)
    )

    score_result = cur.fetchone()["score"]


    score = score_result if score_result else 0


    exam_value, exam_label = get_exam_countdown(conn, user_id)


    conn.close()



    dashboard_data = {

        "subjects": subjects_count,

        "completed": completed_count,

        "pending": pending_count,

        "score": score,

        "exam_value": exam_value,

        "exam_label": exam_label

    }


    return render_template(
        "dashboard.html",
        name=session["name"],
        data=dashboard_data
    )

# app.py
# Add these routes before logout route


@app.route("/subjects")
def subjects():

    if "user_id" not in session:
        return redirect(url_for("login"))


    conn = get_db()

    cur = conn.cursor()


    cur.execute(
        """
        SELECT * FROM subjects
        WHERE user_id=?
        ORDER BY id DESC
        """,
        (session["user_id"],)
    )


    subjects = cur.fetchall()

    conn.close()


    return render_template(
        "subjects.html",
        subjects=subjects,
        name=session["name"]
    )



@app.route("/add_subject", methods=["POST"])
def add_subject():

    if "user_id" not in session:
        return redirect(url_for("login"))


    subject_name = request.form["subject_name"]


    conn = get_db()

    cur = conn.cursor()


    cur.execute(
        """
        INSERT INTO subjects(user_id,subject_name)

        VALUES(?,?)
        """,
        (
            session["user_id"],
            subject_name
        )
    )


    conn.commit()

    conn.close()


    return redirect(url_for("subjects"))



def _cleanup_file_storage(file_names):
    """Remove uploaded files from disk after their DB rows are gone.

    Safety rules: only names inside the configured upload folder are
    touched (path-traversal guard), and a file is only removed when no
    uploaded_files row references the stored name any more (several
    subjects can share one stored name). Returns (removed, failed)."""

    removed, failed = [], []

    base = os.path.realpath(app.config["UPLOAD_FOLDER"])

    for name in file_names:

        try:

            if not name or name != os.path.basename(name):
                failed.append(name)
                continue

            path = os.path.realpath(os.path.join(base, name))

            if os.path.commonpath([path, base]) != base:
                failed.append(name)
                continue

            if not os.path.exists(path):
                continue  # already gone, nothing to clean up

            check = get_db()

            still_used = check.execute(
                "SELECT COUNT(*) FROM uploaded_files WHERE file_name=?",
                (name,)
            ).fetchone()[0]

            check.close()

            if still_used:
                continue  # still referenced elsewhere, must stay

            os.remove(path)

            removed.append(name)

        except (OSError, ValueError):
            failed.append(name)

    return removed, failed


@app.route("/delete_subject/<int:id>", methods=["POST"])
def delete_subject(id):

    if "user_id" not in session:
        return redirect(url_for("login"))


    user_id = session["user_id"]

    conn = get_db()

    cur = conn.cursor()


    # ownership is verified on the server, never trusted from the page
    cur.execute(
        """
        SELECT id FROM subjects
        WHERE id=? AND user_id=?
        """,
        (
            id,
            user_id
        )
    )

    if cur.fetchone() is None:

        conn.close()

        flash("Subject not found.")

        return redirect(url_for("subjects"))


    cur.execute(
        """
        SELECT file_name FROM uploaded_files
        WHERE subject_id=? AND user_id=?
        """,
        (
            id,
            user_id
        )
    )

    file_names = [row["file_name"] for row in cur.fetchall()]


    # Children first, all inside one transaction: if anything fails the
    # whole delete rolls back and no partial data is left behind.
    # (FK constraints are ON; order satisfies them without relying on
    # implicit behaviour of the pre-existing schema.)
    try:

        cur.execute(
            "DELETE FROM progress WHERE subject_id=? AND user_id=?",
            (id, user_id)
        )
        progress_count = cur.rowcount

        cur.execute(
            "DELETE FROM study_plan WHERE subject_id=? AND user_id=?",
            (id, user_id)
        )
        plan_count = cur.rowcount

        cur.execute(
            "DELETE FROM exams WHERE subject_id=? AND user_id=?",
            (id, user_id)
        )

        cur.execute(
            "DELETE FROM uploaded_files WHERE subject_id=? AND user_id=?",
            (id, user_id)
        )
        file_count = cur.rowcount

        cur.execute(
            "DELETE FROM subjects WHERE id=? AND user_id=?",
            (id, user_id)
        )

        conn.commit()

    except sqlite3.Error:

        conn.rollback()

        conn.close()

        flash("Could not delete the subject. No changes were made.")

        return redirect(url_for("subjects"))


    conn.close()


    removed, failed = _cleanup_file_storage(file_names)

    message = (
        "Subject deleted with %d syllabus file(s), %d study task(s) "
        "and %d progress record(s)."
        % (file_count, plan_count, progress_count)
    )

    if failed:

        message += (
            " Warning: %d file(s) could not be removed from storage: %s"
            % (len(failed), ", ".join(failed))
        )

    elif removed:

        message += " Uploaded files were also removed from storage."

    flash(message)

    return redirect(url_for("subjects"))


@app.route("/delete_file/<int:file_id>", methods=["POST"])
def delete_file(file_id):

    if "user_id" not in session:
        return redirect(url_for("login"))


    user_id = session["user_id"]

    conn = get_db()

    cur = conn.cursor()


    # ownership verified on the server side
    cur.execute(
        """
        SELECT * FROM uploaded_files
        WHERE id=? AND user_id=?
        """,
        (
            file_id,
            user_id
        )
    )

    file_row = cur.fetchone()


    if file_row is None:

        conn.close()

        flash("Uploaded file not found.")

        return redirect(url_for("upload_select"))


    subject_id = file_row["subject_id"]

    file_name = file_row["file_name"]


    # Remove everything derived from THIS file only (file_id link),
    # in child-first order, inside one transaction. Tasks generated
    # from other files of the same subject are preserved.
    try:

        cur.execute(
            "DELETE FROM progress WHERE file_id=? AND user_id=?",
            (file_id, user_id)
        )
        progress_count = cur.rowcount

        cur.execute(
            "DELETE FROM study_plan WHERE file_id=? AND user_id=?",
            (file_id, user_id)
        )
        plan_count = cur.rowcount

        cur.execute(
            "DELETE FROM uploaded_files WHERE id=? AND user_id=?",
            (file_id, user_id)
        )

        conn.commit()

    except sqlite3.Error:

        conn.rollback()

        conn.close()

        flash("Could not delete the file. No changes were made.")

        return redirect(url_for("upload", subject_id=subject_id))


    conn.close()


    removed, failed = _cleanup_file_storage([file_name])

    message = (
        "File deleted with %d study task(s) and %d progress record(s)."
        % (plan_count, progress_count)
    )

    if failed:

        message += (
            " Warning: the file itself could not be removed from storage."
        )

    flash(message)

    return redirect(url_for("upload", subject_id=subject_id))

from werkzeug.utils import secure_filename
from config import ALLOWED_EXTENSIONS


def allowed_file(filename):

    return "." in filename and \
    filename.rsplit(".",1)[1].lower() in ALLOWED_EXTENSIONS



@app.route("/upload")
def upload_select():

    if "user_id" not in session:
        return redirect(url_for("login"))


    conn = get_db()

    cur = conn.cursor()


    cur.execute(
        """
        SELECT * FROM subjects
        WHERE user_id=?
        ORDER BY id DESC
        """,
        (session["user_id"],)
    )


    subjects = cur.fetchall()

    conn.close()


    return render_template(
        "upload_select.html",
        subjects=subjects,
        name=session["name"]
    )



@app.route("/upload/<int:subject_id>", methods=["GET","POST"])
def upload(subject_id):

    if "user_id" not in session:
        return redirect(url_for("login"))


    conn = get_db()

    cur = conn.cursor()


    cur.execute(
        """
        SELECT * FROM subjects
        WHERE id=? AND user_id=?
        """,
        (
            subject_id,
            session["user_id"]
        )
    )


    subject = cur.fetchone()


    if subject is None:

        conn.close()

        return redirect(url_for("subjects"))



    if request.method == "POST":


        file = request.files["file"]


        if file and allowed_file(file.filename):


            filename = secure_filename(file.filename)


            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )


            file.save(filepath)



            cur.execute(
                """
                INSERT INTO uploaded_files
                (user_id,subject_id,file_name)

                VALUES(?,?,?)
                """,
                (
                    session["user_id"],
                    subject_id,
                    filename
                )
            )


            conn.commit()


            conn.close()


            flash("Syllabus uploaded successfully")

            return redirect(
                url_for(
                    "extract_syllabus",
                    subject_id=subject_id
                )
            )


        conn.close()

        flash("Invalid file type. Please upload a PDF, DOCX or TXT file.")

        return redirect(
            url_for(
                "upload",
                subject_id=subject_id
            )
        )


    cur.execute(
        """
        SELECT * FROM uploaded_files
        WHERE subject_id=? AND user_id=?
        ORDER BY id DESC
        """,
        (
            subject_id,
            session["user_id"]
        )
    )


    files = cur.fetchall()


    conn.close()


    return render_template(
        "upload.html",
        subject=subject,
        files=files
    )

@app.route("/extract/<int:subject_id>")
def extract_syllabus(subject_id):

    if "user_id" not in session:
        return redirect(url_for("login"))


    conn = get_db()

    cur = conn.cursor()


    cur.execute(
        """
        SELECT * FROM uploaded_files
        WHERE subject_id=? AND user_id=?
        ORDER BY id DESC
        LIMIT 1
        """,
        (
            subject_id,
            session["user_id"]
        )
    )


    file = cur.fetchone()


    if file is None:

        conn.close()

        return redirect(url_for("subjects"))



    file_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        file["file_name"]
    )


    text = extract_text(file_path)


    topics = extract_topics(text)

    units = detect_units(text)


    return render_template(
        "syllabus.html",
        topics=topics,
        units=units
    )

@app.route("/generate_plan/<int:subject_id>", methods=["GET","POST"])
def generate_plan(subject_id):

    if "user_id" not in session:
        return redirect(url_for("login"))


    conn = get_db()

    cur = conn.cursor()


    cur.execute(
        """
        SELECT * FROM subjects
        WHERE id=? AND user_id=?
        """,
        (
            subject_id,
            session["user_id"]
        )
    )


    subject = cur.fetchone()


    if subject is None:

        conn.close()

        return redirect(url_for("subjects"))



    cur.execute(
        """
        SELECT id, file_name FROM uploaded_files
        WHERE subject_id=? AND user_id=?
        ORDER BY id DESC
        LIMIT 1
        """,
        (
            subject_id,
            session["user_id"]
        )
    )


    file = cur.fetchone()


    if file is None:

        conn.close()

        return redirect(url_for("subjects"))



    if request.method == "POST":


        start_date = request.form["start_date"]

        end_date = request.form["end_date"]


        file_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            file["file_name"]
        )


        text = extract_text(file_path)


        topics = extract_topics(text)



        plan = generate_study_plan(
            topics,
            start_date,
            end_date
        )


        for item in plan:


            cur.execute(
                """
                INSERT INTO study_plan
                (user_id,subject_id,topic,study_date,status,file_id)

                VALUES(?,?,?,?,?,?)
                """,
                (
                    session["user_id"],
                    subject_id,
                    item["topic"],
                    item["date"],
                    item["status"],
                    file["id"]
                )
            )


        conn.commit()

        save_exam_date(
            conn,
            session["user_id"],
            subject_id,
            request.form.get("exam_date", "")
        )

        conn.commit()

        conn.close()


        return redirect(
            url_for(
                "study_plan",
                subject_id=subject_id
            )
        )


    conn.close()


    return render_template(
        "generate_plan.html",
        subject=subject
    )

@app.route("/study_plan/<int:subject_id>")
def study_plan(subject_id):

    if "user_id" not in session:
        return redirect(url_for("login"))


    conn = get_db()

    cur = conn.cursor()


    cur.execute(
        """
        SELECT * FROM study_plan

        WHERE subject_id=? AND user_id=?

        ORDER BY study_date ASC

        """,
        (
            subject_id,
            session["user_id"]
        )
    )


    plans = cur.fetchall()


    conn.close()


    # show only real study topics (hide stored course metadata)
    plans = [
        plan for plan in plans
        if not is_metadata(plan["topic"])
    ]


    return render_template(
        "study_plan.html",
        plans=plans
    )

@app.route("/progress/<int:subject_id>")
def progress(subject_id):

    if "user_id" not in session:
        return redirect(url_for("login"))


    conn = get_db()

    cur = conn.cursor()


    cur.execute(
        """
        SELECT * FROM study_plan

        WHERE subject_id=? AND user_id=?

        ORDER BY study_date ASC

        """,
        (
            subject_id,
            session["user_id"]
        )
    )


    plans = cur.fetchall()


    conn.close()


    percentage = calculate_percentage(plans)


    return render_template(
        "progress.html",
        plans=plans,
        percentage=percentage
    )

@app.route("/update_progress/<int:id>", methods=["POST"])
def update_progress(id):

    if "user_id" not in session:
        return redirect(url_for("login"))


    conn = get_db()

    cur = conn.cursor()


    cur.execute(
        """
        SELECT * FROM study_plan

        WHERE id=? AND user_id=?

        """,
        (
            id,
            session["user_id"]
        )
    )


    topic = cur.fetchone()



    if topic:


        cur.execute(
            """
            UPDATE study_plan

            SET status='Completed'

            WHERE id=? AND user_id=?

            """,
            (
                id,
                session["user_id"]
            )
        )



        cur.execute(
            """
            INSERT INTO progress
            (
            user_id,
            subject_id,
            topic,
            status,
            score,
            file_id
            )

            VALUES(?,?,?,?,?,?)

            """,
            (
                session["user_id"],
                topic["subject_id"],
                topic["topic"],
                "Completed",
                10,
                topic["file_id"]
            )
        )



        conn.commit()



    conn.close()


    return redirect(request.referrer)

@app.route("/reports")
def reports():

    if "user_id" not in session:
        return redirect(url_for("login"))


    conn = get_db()

    cur = conn.cursor()


    user_id = session["user_id"]



    cur.execute(
        """
        SELECT COUNT(*) AS total_topics

        FROM study_plan

        WHERE user_id=?

        """,
        (user_id,)
    )

    total_topics = cur.fetchone()["total_topics"]



    cur.execute(
        """
        SELECT COUNT(*) AS completed_topics

        FROM progress

        WHERE user_id=? AND status='Completed'

        """,
        (user_id,)
    )

    completed_topics = cur.fetchone()["completed_topics"]



    pending_topics = total_topics - completed_topics



    if total_topics > 0:

        percentage = round(
            (completed_topics / total_topics) * 100
        )

    else:

        percentage = 0



    report_data = {

        "total_topics": total_topics,

        "completed_topics": completed_topics,

        "pending_topics": pending_topics,

        "percentage": percentage

    }



    conn.close()


    return render_template(
        "reports.html",
        data=report_data,
        name=session["name"]
    )

@app.route("/planner", methods=["GET", "POST"])
def planner():

    if "user_id" not in session:
        return redirect(url_for("login"))


    ensure_exam_table()


    conn = get_db()

    cur = conn.cursor()


    cur.execute(
        """
        SELECT * FROM subjects
        WHERE user_id=?
        ORDER BY id DESC
        """,
        (session["user_id"],)
    )


    subjects = cur.fetchall()


    if request.method == "POST":

        try:
            subject_id = int(request.form.get("subject_id", 0))
        except (TypeError, ValueError):
            subject_id = 0

        start_date = (request.form.get("start_date") or "").strip()

        end_date = (request.form.get("end_date") or "").strip()

        exam_date = (request.form.get("exam_date") or "").strip()

        daily_hours = (request.form.get("daily_hours") or "").strip()


        if not subject_id or not start_date or not end_date:

            conn.close()

            flash("Please choose a subject, start date and end date.")

            return redirect(url_for("planner"))


        count, error = _create_plan_entries(
            conn,
            session["user_id"],
            subject_id,
            start_date,
            end_date
        )


        if error == "subject":

            conn.close()

            flash("Subject not found.")

            return redirect(url_for("planner"))


        if error == "nofile":

            conn.close()

            flash("Please upload a syllabus for this subject first.")

            return redirect(url_for("planner"))


        save_exam_date(
            conn,
            session["user_id"],
            subject_id,
            exam_date
        )

        conn.commit()

        conn.close()


        hours_note = ""

        try:
            if float(daily_hours) > 0:
                hours_note = " at your pace of %s hour(s) per day" % daily_hours
        except ValueError:
            pass


        flash(
            "Study plan generated: %d scheduled topic(s)%s."
            % (count, hours_note)
        )

        return redirect(
            url_for(
                "study_plan",
                subject_id=subject_id
            )
        )


    conn.close()


    return render_template(
        "planner.html",
        subjects=subjects,
        name=session["name"]
    )



@app.route("/progress")
def all_progress():

    if "user_id" not in session:
        return redirect(url_for("login"))


    conn = get_db()

    cur = conn.cursor()


    cur.execute(
        """
        SELECT * FROM study_plan

        WHERE user_id=?

        ORDER BY study_date ASC
        """,
        (session["user_id"],)
    )


    plans = cur.fetchall()


    conn.close()


    percentage = calculate_percentage(plans)


    return render_template(
        "progress.html",
        plans=plans,
        percentage=percentage
    )

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# ---------------------------------------------------------------
# AI Chatbot (Google Gemini)
# ---------------------------------------------------------------


@app.route("/ai_chatbot")
def ai_chatbot():

    if "user_id" not in session:
        return redirect(url_for("login"))

    return render_template(
        "ai_chatbot.html",
        conversation_id=None,
        messages=[],
        name=session["name"]
    )


@app.route("/chat", methods=["POST"])
def chat():

    if "user_id" not in session:
        return jsonify({"error": "Please log in again."}), 401

    data = request.get_json(silent=True) or {}

    question = str(data.get("question") or "").strip()
    conversation_id = str(data.get("conversation_id") or "").strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    # a new conversation id is created unless the client
    # sends back a valid id of an existing conversation
    if not re.fullmatch(r"[0-9a-f]{32}", conversation_id):
        conversation_id = uuid.uuid4().hex

    user_id = session["user_id"]

    ensure_chat_table()

    conn = get_db()
    cur = conn.cursor()

    # a student can never continue somebody else's conversation
    cur.execute(
        "SELECT user_id FROM chat_history WHERE conversation_id=? LIMIT 1",
        (conversation_id,)
    )
    owner = cur.fetchone()

    if owner and owner["user_id"] != user_id:
        conn.close()
        return jsonify({"error": "Invalid conversation."}), 403

    # previous messages of this conversation = context for Gemini,
    # so old chats can be continued even days later
    cur.execute(
        """
        SELECT question, answer FROM chat_history
        WHERE user_id=? AND conversation_id=?
        ORDER BY id ASC
        """,
        (user_id, conversation_id)
    )

    history = []

    for row in cur.fetchall():
        history.append({"role": "user", "text": row["question"]})
        history.append({"role": "ai", "text": row["answer"]})

    conn.close()

    try:
        answer = generate_answer(question, history)
    except GeminiError as error:
        # friendly message instead of a crash, never the API key
        return jsonify({"error": str(error)})

    conn = get_db()

    conn.execute(
        """
        INSERT INTO chat_history(user_id, conversation_id, question, answer)
        VALUES(?,?,?,?)
        """,
        (user_id, conversation_id, question, answer)
    )

    conn.commit()
    conn.close()

    return jsonify({
        "conversation_id": conversation_id,
        "question": question,
        "answer": answer
    })


@app.route("/chat/<conversation_id>")
def open_chat(conversation_id):

    if "user_id" not in session:
        return redirect(url_for("login"))

    ensure_chat_table()

    conn = get_db()
    cur = conn.cursor()

    cur.execute(
        """
        SELECT question, answer FROM chat_history
        WHERE user_id=? AND conversation_id=?
        ORDER BY id ASC
        """,
        (session["user_id"], conversation_id)
    )

    rows = cur.fetchall()

    conn.close()

    if not rows:
        flash("Chat not found")
        return redirect(url_for("chat_history"))

    messages = []

    for row in rows:
        messages.append({"role": "user", "text": row["question"]})
        messages.append({"role": "ai", "text": row["answer"]})

    return render_template(
        "ai_chatbot.html",
        conversation_id=conversation_id,
        messages=messages,
        name=session["name"]
    )


@app.route("/chat_history")
def chat_history():

    if "user_id" not in session:
        return redirect(url_for("login"))

    search = str(request.args.get("q") or "").strip()

    ensure_chat_table()

    conn = get_db()
    cur = conn.cursor()

    # every student only ever sees their own rows
    cur.execute(
        """
        SELECT conversation_id, question, answer, created_at
        FROM chat_history
        WHERE user_id=?
        ORDER BY id ASC
        """,
        (session["user_id"],)
    )

    rows = cur.fetchall()

    conn.close()

    conversations = {}

    for row in rows:

        cid = row["conversation_id"]

        conv = conversations.get(cid)

        if conv is None:
            conv = {
                "conversation_id": cid,
                "title": row["question"],
                "count": 0,
                "last_at": row["created_at"],
                "pairs": []
            }
            conversations[cid] = conv

        conv["count"] += 1
        conv["last_at"] = row["created_at"]
        conv["pairs"].append((row["question"], row["answer"]))

    # search: keep only conversations matching the keyword
    if search:

        needle = search.lower()

        for conv in list(conversations.values()):

            matched_title = None

            for question, answer in conv["pairs"]:

                if (needle in question.lower()
                        or needle in answer.lower()):
                    matched_title = question
                    break

            if matched_title is None:
                conversations.pop(conv["conversation_id"], None)
            else:
                conv["title"] = matched_title

    today = datetime.now(timezone.utc).date()
    yesterday = today - timedelta(days=1)

    sections = {"Today": [], "Yesterday": [], "Older": []}

    for conv in conversations.values():

        conv["date"] = str(conv["last_at"])[:16]

        try:
            day = datetime.strptime(
                str(conv["last_at"])[:19],
                "%Y-%m-%d %H:%M:%S"
            ).date()
        except (ValueError, TypeError):
            day = today

        if day == today:
            sections["Today"].append(conv)
        elif day == yesterday:
            sections["Yesterday"].append(conv)
        else:
            sections["Older"].append(conv)

    ordered_sections = [
        (label,
         sorted(sections[label],
                key=lambda c: str(c["last_at"]),
                reverse=True))
        for label in ("Today", "Yesterday", "Older")
        if sections[label]
    ]

    return render_template(
        "chat_history.html",
        sections=ordered_sections,
        search=search,
        name=session["name"]
    )


@app.route("/delete_chat/<conversation_id>", methods=["POST"])
def delete_chat(conversation_id):

    if "user_id" not in session:
        return redirect(url_for("login"))

    ensure_chat_table()

    conn = get_db()

    # deletes only this student's selected conversation
    conn.execute(
        """
        DELETE FROM chat_history
        WHERE conversation_id=? AND user_id=?
        """,
        (conversation_id, session["user_id"])
    )

    conn.commit()
    conn.close()

    flash("Chat deleted")
    return redirect(url_for("chat_history"))


if __name__ == "__main__":
    app.run(debug=True)