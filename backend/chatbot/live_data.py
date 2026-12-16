"""
Live Data Query Handlers for the Recruitment Assistant.
All numerical answers and candidate searches are computed at request time from AppState.
Never returns candidate_name or makes hiring decisions.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ai_module.sentence_bert import encode_single_resume
from ai_module.similarity import compute_cosine_similarity
from ai_module.skill_extraction import compute_skill_gap, extract_skills_from_text, parse_skills_field
from backend.chatbot.privacy import format_candidate_line
from backend.state import AppState
from ida_module.eda import get_recruitment_summary_data, get_source_analysis_data


def _extract_top_k(message: str, default_k: int = 5) -> int:
    m = re.search(r"\btop\s+(\d{1,2})\b", message, re.IGNORECASE)
    if m:
        return max(1, min(10, int(m.group(1))))
    return default_k


def _find_job_by_title(job_df: pd.DataFrame, query_text: str) -> Optional[Tuple[int, pd.Series]]:
    q = query_text.lower().strip()
    # Direct substring match on job_title
    titles = job_df["job_title"].fillna("").astype(str)
    for idx, title in titles.items():
        if title.lower() in q:
            return int(idx), job_df.loc[idx]

    # Try phrase after "for" / "role" / "position"
    m = re.search(r"(?:for|role|position|job)\s+(?:the\s+)?([a-zA-Z0-9\s\-\/]{3,50})", q)
    if m:
        phrase = re.sub(r"\b(candidates?|resumes?|matching|suitable|top\s+\d+)\b", "", m.group(1)).strip()
        if len(phrase) >= 3:
            matches = job_df[titles.str.lower().str.contains(re.escape(phrase), na=False)]
            if not matches.empty:
                idx = int(matches.index[0])
                return idx, matches.iloc[0]
    return None


def handle_live_query(
    message: str,
    state: AppState,
    context: Dict[str, Any],
) -> Optional[Tuple[str, str, List[str]]]:
    """
    Attempts to answer live-data questions using AppState.
    Returns (reply_text, intent, sources) or None if the question is general knowledge.
    """
    msg_lower = message.lower()

    # 1. Advisory-only / hiring decision refusal check (always runs before candidate lookup)
    if any(kw in msg_lower for kw in ["should we hire", "who should we hire", "hire or reject", "auto reject", "automatically reject"]):
        return (
            "As an **advisory-only** assistant, I cannot decide who should be hired or rejected. "
            "I can rank candidates by text similarity, compare their skills against a job description, "
            "and highlight missing skills as interview probing cues—while human recruiters make the final hiring decision.",
            "advisory_guardrail",
            ["Responsible AI Policy"],
        )

    # 2. Specific Candidate ID lookup (e.g. cand_06331)
    cand_match = re.search(r"\b(cand_\d+)\b", msg_lower)
    if cand_match:
        cand_id = cand_match.group(1)
        context["last_candidate_id"] = cand_id
        return _answer_candidate_lookup(cand_id, state, context)

    # Follow-up about last candidate ("why did they get", "their skills", "missing skills")
    if context.get("last_candidate_id") and any(
        kw in msg_lower for kw in ["this candidate", "that candidate", "their skills", "missing skills", "why did", "score"]
    ) and not any(kw in msg_lower for kw in ["roc", "auc", "model", "offer", "anomal"]):
        return _answer_candidate_lookup(str(context["last_candidate_id"]), state, context)

    # 3. Date anomalies / hiring velocity
    if any(kw in msg_lower for kw in ["anomal", "217", "bad date", "time to acceptance", "hiring speed", "duration"]):
        s = get_recruitment_summary_data(state.ida_df)
        reply = (
            f"**Live Recruitment Data Integrity & Velocity:**\n"
            f"- **Flagged Date Anomalies:** `{s['excluded_anomalies']}` offer records have `accepted_at < offered_at` "
            f"(an impossible timestamp where acceptance was logged before the offer was sent).\n"
            f"- **Valid Accepted Offers Used for Timing:** `{s['valid_tta_samples']}` (out of `{s['accepted_offers']}` accepted offers).\n"
            f"- **Average Time-to-Acceptance:** `{s['avg_time_to_acceptance_days']}` days (Median: `{s['median_time_to_acceptance_days']}` days).\n"
            f"- **Average Full Hire Duration:** `{s['avg_full_hire_duration_days']}` days (Median: `{s['median_full_hire_duration_days']}` days)."
        )
        return reply, "live_analytics_anomalies", ["IDA Cleaned Dataset (AppState)"]

    # 4. Offer acceptance / rejection stats
    if any(kw in msg_lower for kw in ["offer", "accepted", "declined", "rejected", "acceptance rate"]):
        if not any(kw in msg_lower for kw in ["roc", "auc", "f1", "model", "logistic", "forest", "tree", "baseline"]):
            s = get_recruitment_summary_data(state.ida_df)
            reply = (
                f"**Live Offer Outcomes (from {s['total_applications']:,} applications):**\n"
                f"- **Total Confirmed Offers:** `{s['total_offers']:,}`\n"
                f"- **Accepted Offers:** `{s['accepted_offers']:,}` (`{s['acceptance_rate_pct']}%`)\n"
                f"- **Declined Offers:** `{s['rejected_offers']:,}` (`{s['declined_rate_pct']}%`)"
            )
            return reply, "live_offer_stats", ["IDA Cleaned Dataset (AppState)"]

    # 5. Sourcing channels
    if any(kw in msg_lower for kw in ["source", "channel", "referral", "linkedin", "job board"]):
        sources = get_source_analysis_data(state.ida_df)
        lines = ["**Live Sourcing Channel Performance:**"]
        for row in sources:
            lines.append(
                f"- **{row['source']}:** `{row['total_applications']:,}` apps | "
                f"`{row['offers_received']}` offers | `{row['offers_accepted']}` accepted (`{row['acceptance_rate_pct']}%`)"
            )
        return "\n".join(lines), "live_source_stats", ["IDA Cleaned Dataset (AppState)"]

    # 6. Dataset counts (resumes, jobs, applications)
    if any(kw in msg_lower for kw in ["how many resume", "how many cv", "how many job", "how many application", "dataset size", "total resumes"]):
        s = get_recruitment_summary_data(state.ida_df)
        reply = (
            f"**Live Dataset Counts:**\n"
            f"- **Candidate Resumes (`cv.csv`):** `{len(state.cv_df):,}` (Embeddings shape: `{list(state.cv_embeddings.shape)}`)\n"
            f"- **Job Descriptions (`job.csv`):** `{len(state.job_df):,}` (Embeddings shape: `{list(state.job_embeddings.shape)}`)\n"
            f"- **Recruitment Applications (`ida_df`):** `{s['total_applications']:,}`\n"
            f"- **Confirmed Offers:** `{s['total_offers']:,}` (`{s['accepted_offers']:,}` accepted, `{s['rejected_offers']:,}` declined)"
        )
        return reply, "live_counts", ["AppState Datasets"]

    # 7. Model evaluation / ROC-AUC / comparison
    if any(kw in msg_lower for kw in ["roc", "auc", "f1", "accuracy", "precision", "recall", "which model", "best model", "evaluation", "confusion matrix"]):
        return _answer_model_evaluation(state)

    # 8. Candidate search by Job Title or Skills
    if any(kw in msg_lower for kw in ["find", "top", "suitable", "search", "candidates for", "rank", "who knows"]):
        top_k = _extract_top_k(message, default_k=5)
        job_match = _find_job_by_title(state.job_df, message)
        if job_match is not None:
            return _search_by_job(job_match[0], job_match[1], top_k, state, context)

        skills = extract_skills_from_text(message)
        if skills or any(kw in msg_lower for kw in ["candidates for", "find", "suitable"]):
            return _search_by_query_text(message, skills, top_k, state, context)

    return None


def _answer_candidate_lookup(cand_id: str, state: AppState, context: Dict[str, Any]) -> Tuple[str, str, List[str]]:
    active_count = len(state.cv_embeddings)
    active_df = state.cv_df.iloc[:active_count]
    matches = active_df[active_df["candidate_id"].astype(str) == cand_id]
    if matches.empty:
        return (
            f"Candidate `{cand_id}` was not found in the {active_count:,} indexed resumes.",
            "live_candidate_not_found",
            ["cv.csv (AppState)"],
        )

    idx = int(matches.index[0])
    cand = matches.iloc[0]
    cand_skills = cand.get("parsed_skills", []) or parse_skills_field(cand.get("clean_skills", []))
    years_exp = float(cand.get("years_experience", 0.0) or 0.0)
    role = str(cand.get("target_position", "Applicant") or "Applicant")

    job_id = context.get("last_job_id")
    if job_id:
        j_matches = state.job_df[state.job_df["job_id"].astype(str) == str(job_id)]
    else:
        j_matches = state.job_df.iloc[:1]

    job_row = j_matches.iloc[0]
    job_idx = int(job_row.name)
    job_emb = state.job_embeddings[job_idx]
    sim = float(compute_cosine_similarity(job_emb, state.cv_embeddings[idx : idx + 1])[0])
    job_skills = parse_skills_field(job_row.get("clean_skills", []))
    gap = compute_skill_gap(cand_skills, job_skills)

    matched_str = ", ".join(gap["matching_skills"][:10]) if gap["matching_skills"] else "None"
    missing_str = ", ".join(gap["missing_skills"][:10]) if gap["missing_skills"] else "None"

    reply = (
        f"**Candidate `{cand_id}` Profile (vs. Job `{job_row['job_id']}` – {job_row['job_title']}):**\n"
        f"- **Target Role:** {role} | **Experience:** `{years_exp:.1f} yrs`\n"
        f"- **Sentence-BERT Similarity:** `{sim:.4f}` (measures contextual text similarity, not hiring probability)\n"
        f"- **Skill Coverage:** `{gap['coverage_percentage']:.1f}%` (`{gap['match_count']}` of `{gap['required_count']}` required skills)\n"
        f"- **Matching Skills:** {matched_str}\n"
        f"- **Skills Not Mentioned in Resume:** {missing_str}\n"
        f"*Note: Unmentioned skills are interview probing cues, not proof that the candidate lacks them.*"
    )
    return reply, "live_candidate_detail", ["cv.csv & SBERT Embeddings (AppState)"]


def _search_by_job(
    job_idx: int,
    job_row: pd.Series,
    top_k: int,
    state: AppState,
    context: Dict[str, Any],
) -> Tuple[str, str, List[str]]:
    context["last_job_id"] = str(job_row["job_id"])
    job_emb = state.job_embeddings[job_idx]
    sims = compute_cosine_similarity(job_emb, state.cv_embeddings)
    top_indices = np.argsort(sims)[::-1][:top_k]
    job_skills = parse_skills_field(job_row.get("clean_skills", []))

    lines = [
        f"**Top {top_k} Candidates for `{job_row['job_title']}` (Job ID `{job_row['job_id']}` across {len(sims):,} resumes):**"
    ]
    for rank, idx in enumerate(top_indices, start=1):
        cand = state.cv_df.iloc[int(idx)]
        cand_id = str(cand["candidate_id"])
        if rank == 1:
            context["last_candidate_id"] = cand_id
        cand_skills = cand.get("parsed_skills", []) or parse_skills_field(cand.get("clean_skills", []))
        gap = compute_skill_gap(cand_skills, job_skills)
        lines.append(
            format_candidate_line(
                rank=rank,
                candidate_id=cand_id,
                similarity_score=float(sims[idx]),
                years_experience=float(cand.get("years_experience", 0.0) or 0.0),
                target_position=str(cand.get("target_position", "Applicant") or "Applicant"),
                matching_skills=gap["matching_skills"],
                missing_skills=gap["missing_skills"],
            )
        )
    return "\n".join(lines), "live_job_search", ["cv.csv, job.csv & SBERT Embeddings (AppState)"]


def _search_by_query_text(
    query: str,
    skills: List[str],
    top_k: int,
    state: AppState,
    context: Dict[str, Any],
) -> Tuple[str, str, List[str]]:
    query_emb = encode_single_resume(query)
    sims = compute_cosine_similarity(query_emb, state.cv_embeddings)
    top_indices = np.argsort(sims)[::-1][:top_k]

    skills_label = ", ".join(skills) if skills else query
    lines = [f"**Top {top_k} Candidates Matching `{skills_label}` (across {len(sims):,} resumes):**"]
    for rank, idx in enumerate(top_indices, start=1):
        cand = state.cv_df.iloc[int(idx)]
        cand_id = str(cand["candidate_id"])
        if rank == 1:
            context["last_candidate_id"] = cand_id
        cand_skills = cand.get("parsed_skills", []) or parse_skills_field(cand.get("clean_skills", []))
        if skills:
            gap = compute_skill_gap(cand_skills, skills)
            matched, missing = gap["matching_skills"], gap["missing_skills"]
        else:
            matched, missing = cand_skills[:6], []
        lines.append(
            format_candidate_line(
                rank=rank,
                candidate_id=cand_id,
                similarity_score=float(sims[idx]),
                years_experience=float(cand.get("years_experience", 0.0) or 0.0),
                target_position=str(cand.get("target_position", "Applicant") or "Applicant"),
                matching_skills=matched,
                missing_skills=missing,
            )
        )
    return "\n".join(lines), "live_skill_search", ["cv.csv & all-MiniLM-L6-v2 (AppState)"]


def _answer_model_evaluation(state: AppState) -> Tuple[str, str, List[str]]:
    ev = state.evaluation_results
    table = ev.get("metrics_table", [])
    cms = ev.get("confusion_matrices", {})
    if not table:
        return "Model evaluation results are currently unavailable.", "live_models_missing", []

    best_auc = max(table, key=lambda r: r.get("ROC-AUC", 0.0))
    best_acc = max(table, key=lambda r: r.get("Accuracy", 0.0))

    lines = [
        f"**Live Offer-Prediction Model Results (Test Set N={ev.get('test_sample_count', 'N/A')}):**",
        f"- **Highest ROC-AUC:** `{best_auc['Model']}` (`{best_auc['ROC-AUC']:.4f}`)",
        f"- **Highest Raw Accuracy:** `{best_acc['Model']}` (`{best_acc['Accuracy']:.4f}`)",
        "",
    ]
    for row in table:
        name = row["Model"]
        cm = cms.get(name)
        tn_info = f" | Declined Caught (TN): `{cm[0][0]}/{cm[0][0] + cm[0][1]}`" if cm else ""
        lines.append(
            f"- **{name}:** Acc `{row['Accuracy']:.3f}` | Prec `{row['Precision']:.3f}` | "
            f"Rec `{row['Recall']:.3f}` | F1 `{row['F1-Score']:.3f}` | ROC-AUC `{row['ROC-AUC']:.3f}`{tn_info}"
        )
    lines.append(
        "\n*Why Accuracy alone misleads:* Because ~74.5% of offers are accepted, the Majority-Class Baseline gets high accuracy "
        "by predicting Accepted for everyone—catching `0` declined offers (`TN=0`). Balanced ML models actively detect rejections."
    )
    return "\n".join(lines), "live_model_eval", ["evaluation_results.json (AppState)"]
