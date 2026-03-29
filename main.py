from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from skills import SKILLS_DB


# ------------------ FILE READ ------------------
def read_file(filepath):
    with open(filepath, "r", encoding="utf-8") as file:
        return file.read().lower()


# ------------------ SKILL EXTRACTION ------------------
def extract_skills(text, skills_db):
    found_skills = []
    for skill in skills_db:
        if skill.lower() in text:
            found_skills.append(skill)
    return sorted(found_skills)


# ------------------ TEXT SIMILARITY ------------------
def calculate_match_score(resume_text, job_text):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([resume_text, job_text])
    similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    return round(similarity * 100, 2)


# ------------------ SKILL SCORE ------------------
def calculate_skill_score(matched_skills, job_skills):
    if len(job_skills) == 0:
        return 0
    score = (len(matched_skills) / len(job_skills)) * 100
    return round(score, 2)


# ------------------ MAIN PROGRAM ------------------
def main():
    print("=" * 50)
    print("AI Resume Analyzer + Job Match System")
    print("=" * 50)

    # Read files
    resume_text = read_file("sample_resume.txt")
    job_text = read_file("sample_job.txt")

    # Extract skills
    resume_skills = extract_skills(resume_text, SKILLS_DB)
    job_skills = extract_skills(job_text, SKILLS_DB)

    # Match & missing skills
    matched_skills = sorted(list(set(resume_skills) & set(job_skills)))
    missing_skills = sorted(list(set(job_skills) - set(resume_skills)))

    # Scores
    text_score = calculate_match_score(resume_text, job_text)
    skill_score = calculate_skill_score(matched_skills, job_skills)

    # Final score
    final_score = round((0.7 * skill_score) + (0.3 * text_score), 2)

    # ------------------ OUTPUT ------------------
    print("\nResume Skills Found:")
    print(resume_skills)

    print("\nJob Skills Required:")
    print(job_skills)

    print("\nMatched Skills:")
    print(matched_skills)

    print("\nMissing Skills:")
    print(missing_skills)

    print(f"\nText Similarity Score: {text_score}%")
    print(f"Skill Match Score: {skill_score}%")
    print(f"Final Combined Score: {final_score}%")

    # Decision
    if final_score >= 75:
        print("\n🔥 Strong match for this role.")
    elif final_score >= 50:
        print("\n⚡ Moderate match. Resume can be improved.")
    else:
        print("\n❌ Low match. Candidate needs more relevant skills.")


# ------------------ RUN ------------------
if __name__ == "__main__":
    main()