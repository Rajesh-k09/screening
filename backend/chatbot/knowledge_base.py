"""
Lightweight TF-IDF Retrieval Knowledge Base for General Project Questions.
Reads existing project documentation (README.md, docs/PROJECT_DOCUMENTATION.md)
and curated beginner/technical concept guides without using any external LLM.
"""

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ai_module.similarity import compute_cosine_similarity

CONCEPT_GUIDES: Dict[str, Dict[str, Any]] = {
    "tfidf": {
        "title": "Concept Guide: TF-IDF",
        "keywords": ["tf-idf", "tfidf", "term frequency", "inverse document frequency"],
        "short": (
            "TF-IDF scores how important an exact word or 2-word phrase is in a resume compared to all other resumes. "
            "In this project, it acts as a fast keyword-matching baseline alongside Sentence-BERT."
        ),
        "beginner": (
            "Think of **TF-IDF** as a smart keyword highlighter. **TF (Term Frequency)** counts how often a skill appears in one resume, "
            "while **IDF (Inverse Document Frequency)** lowers the score of common words like 'experience' and boosts rare, specific skills like 'Kubernetes'. "
            "However, it only matches exact words, so it misses synonyms."
        ),
        "example": (
            "**Recruitment Example:** Suppose a job asks for `'Docker'`. "
            "If Candidate A's resume mentions `'Docker'` 3 times and `'teamwork'` 5 times, TF-IDF gives `'Docker'` much higher weight "
            "because `'teamwork'` appears in almost every resume, whereas `'Docker'` is specific. "
            "However, if Candidate B wrote `'containerization'` instead of `'Docker'`, TF-IDF scores it `0` for that keyword."
        ),
        "steps": [
            "Clean the resume and job text while keeping symbols like `C++` and `.NET`.",
            "Split text into 1-word and 2-word phrases (`ngram_range=(1, 2)`), ignoring common English stop words.",
            "Count how often each phrase appears in a resume (**TF**) and down-weight phrases that appear in many resumes (**IDF**).",
            "Compare the job's TF-IDF vector against all resumes using cosine similarity to rank exact keyword matches.",
        ],
        "technical": (
            "`TfidfBaselineMatcher` in `ai_module/similarity.py` uses Scikit-learn `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english')` "
            "to produce sparse lexical vectors and compares them via cosine similarity as a traditional baseline."
        ),
    },
    "sentence_bert": {
        "title": "Concept Guide: Sentence-BERT & Embeddings",
        "keywords": ["sentence-bert", "sbert", "all-minilm", "embedding", "embeddings", "semantic"],
        "short": (
            "Sentence-BERT converts resumes and job descriptions into 384-number meaning vectors (embeddings) "
            "so the system can match candidates by context and synonyms, not just exact keywords."
        ),
        "beginner": (
            "An **embedding** is like a GPS coordinate for meaning. **Sentence-BERT (`all-MiniLM-L6-v2`)** reads a whole resume "
            "and turns its meaning into a list of **384 numbers**. Resumes and jobs with similar skills and responsibilities "
            "end up at nearby coordinates—even if they use different words (like `'ML engineer'` and `'machine learning developer'`)."
        ),
        "example": (
            "**Recruitment Example:** A job asks for `'cloud infrastructure automation'`. "
            "Candidate A writes `'Terraform and AWS provisioning'`. Even though the exact words don't match, "
            "Sentence-BERT places both texts in the same meaning neighborhood, giving a strong semantic match."
        ),
        "steps": [
            "Preprocess resume and job text to remove noise while keeping technical terms.",
            "Pass the text through the pretrained `sentence-transformers/all-MiniLM-L6-v2` model in batches.",
            "Obtain a **384-dimensional** vector and normalize it to unit length (`1.0`).",
            "Cache the embeddings in `outputs/embeddings/*.npy` so ranking across all 9,544 resumes is fast.",
        ],
        "technical": (
            "`ai_module/sentence_bert.py` encodes resumes and job descriptions with `sentence-transformers/all-MiniLM-L6-v2` "
            "(batch size 64, `normalize_embeddings=True`, 384 dimensions) and caches `.npy` matrices in `outputs/embeddings/`."
        ),
    },
    "cosine_similarity": {
        "title": "Concept Guide: Cosine Similarity",
        "keywords": ["cosine similarity", "cosine", "similarity score", "dot product"],
        "short": (
            "Cosine similarity measures how closely a resume vector and job vector point in the same direction "
            "(from -1 to 1), reflecting text relevance—not a hiring probability."
        ),
        "beginner": (
            "Imagine two arrows on a map: one represents a job description and one represents a resume. "
            "**Cosine similarity** measures the angle between those two arrows. "
            "If they point in nearly the same direction, the score is close to `1.0` (high text relevance); "
            "if they are unrelated, the score is near `0.0`. Importantly, it measures **text similarity**, not a probability of being hired."
        ),
        "example": (
            "**Recruitment Example:** Suppose `cand_06331` has a Cosine Similarity of `0.490` for a Finance Director role, "
            "while another candidate with unrelated retail experience scores `0.120`. "
            "A score of `0.490` does **not** mean a 49% chance of getting hired—it simply means `cand_06331`'s resume text aligns much more closely with the job description."
        ),
        "steps": [
            "Represent the job description as a normalized 384-number vector `A` and the candidate resume as vector `B`.",
            "Multiply matching positions and add them up (`A · B`, the dot product).",
            "Divide by the vector lengths (`||A|| * ||B||`). Because Sentence-BERT vectors are already unit length (`1.0`), this simplifies directly to the dot product.",
            "Clip the final score to `[-1.0, 1.0]` and rank candidates from highest to lowest.",
        ],
        "technical": (
            "`compute_cosine_similarity()` in `ai_module/similarity.py` computes `(A · B) / (||A|| * ||B||)` "
            "(using `np.clip(..., -1.0, 1.0)`) over normalized `float32` embeddings."
        ),
    },
    "spearman": {
        "title": "Concept Guide: Spearman Rank Correlation",
        "keywords": ["spearman", "rank correlation"],
        "short": (
            "Spearman correlation measures whether TF-IDF and Sentence-BERT put candidates in a similar ranked order (1st, 2nd, 3rd...) for a job."
        ),
        "beginner": (
            "**Spearman correlation** compares two ranked lists (from `-1` to `+1`) without caring about the exact raw scores. "
            "If both TF-IDF and Sentence-BERT put the same candidates near the top and the same ones near the bottom, "
            "Spearman is high (close to `+1`). If they order candidates very differently, Spearman is low."
        ),
        "example": (
            "**Recruitment Example:** For a Data Analyst job, suppose SBERT ranks `[cand_01, cand_02, cand_03]` as `#1, #2, #3` "
            "and TF-IDF ranks them `#1, #3, #2`. Even if their raw scores differ (`0.70` vs `0.25`), "
            "Spearman stays high because the **order** is almost the same."
        ),
        "steps": [
            "Rank all candidates from `#1` to `#N` using Sentence-BERT scores.",
            "Rank the same candidates from `#1` to `#N` using TF-IDF scores.",
            "Compare the rank differences (`d`) between the two lists to produce a value between `-1` and `+1`.",
        ],
        "technical": (
            "`compare_matching_models()` in `ai_module/similarity.py` computes `scipy.stats.spearmanr(sbert_scores, tfidf_scores)` "
            "across the candidate pool on the Method Comparison section of AI Resume Screening."
        ),
    },
    "pearson": {
        "title": "Concept Guide: Pearson Score Correlation",
        "keywords": ["pearson", "linear correlation"],
        "short": (
            "Pearson correlation measures whether Sentence-BERT and TF-IDF raw similarity scores rise and fall together in a straight-line relationship."
        ),
        "beginner": (
            "While Spearman checks **rank order**, **Pearson correlation** checks the **actual score values** (from `-1` to `+1`). "
            "A high Pearson score means when TF-IDF gives a candidate a higher number, Sentence-BERT also tends to give a proportionally higher number."
        ),
        "example": (
            "**Recruitment Example:** If candidates who match more Python/SQL keywords get both higher TF-IDF scores (`0.10 -> 0.30`) "
            "and proportionally higher SBERT scores (`0.35 -> 0.65`), Pearson correlation will be positive (e.g., `+0.60`), "
            "which you can visually inspect in the Method Comparison scatter plot."
        ),
        "steps": [
            "Collect each candidate's raw Sentence-BERT score and raw TF-IDF score for the selected job.",
            "Measure how tightly the points follow an upward straight line on the scatter plot.",
            "Output a value from `-1` (opposite) through `0` (no linear link) to `+1` (perfect linear agreement).",
        ],
        "technical": (
            "`compare_matching_models()` computes `scipy.stats.pearsonr(sbert_scores, tfidf_scores)` and feeds the 300-point scatter plot "
            "via `GET /api/screening/compare`."
        ),
    },
    "top_k_overlap": {
        "title": "Concept Guide: Top-K Overlap",
        "keywords": ["top-k", "top k", "topk", "overlap"],
        "short": (
            "Top-K overlap shows the percentage of the top K candidates that appear in both Sentence-BERT's shortlist and TF-IDF's shortlist."
        ),
        "beginner": (
            "**Top-K Overlap** answers a simple question: *If we ask both models for their Top 15 candidates, how many of the same candidates show up in both lists?* "
            "A moderate overlap is expected because TF-IDF rewards exact keywords while Sentence-BERT also catches meaning and synonyms."
        ),
        "example": (
            "**Recruitment Example:** Suppose `K = 10` for a Cloud Engineer role. "
            "Sentence-BERT picks 10 top candidates and TF-IDF picks 10 top candidates. "
            "If **6 candidates** appear in both shortlists, the Top-10 Overlap is `6 / 10 × 100 = 60%`."
        ),
        "steps": [
            "Take the top `K` candidate IDs ranked by Sentence-BERT.",
            "Take the top `K` candidate IDs ranked by TF-IDF.",
            "Count how many candidate IDs appear in **both** sets, divide by `K`, and multiply by `100`.",
        ],
        "technical": (
            "`compare_matching_models()` computes `|TopK(SBERT) ∩ TopK(TF-IDF)| / K * 100`, controlled by the `Top-N` slider on Page 2."
        ),
    },
    "logistic_regression": {
        "title": "Concept Guide: Logistic Regression",
        "keywords": ["logistic regression", "sigmoid", "class_weight"],
        "short": (
            "Logistic Regression is a clean linear baseline model that combines weighted recruitment features "
            "through an S-shaped sigmoid curve to estimate offer acceptance."
        ),
        "beginner": (
            "Think of **Logistic Regression** as a weighted scorecard. Each job or offer feature (like salary ratio or interview pass rate) "
            "gets a positive or negative weight. The model adds them up and passes the total through an S-curve (**sigmoid**) "
            "to output a score between `0` and `1` (declined vs. accepted offer)."
        ),
        "example": (
            "**Recruitment Example:** If an offer's salary is well above the role's midpoint (`salary_to_midpoint_ratio` is high), "
            "Logistic Regression gives that feature a positive weight toward `'Accepted'`. If a candidate's interview `pass_rate` was low, "
            "it nudges the prediction toward `'Declined'`."
        ),
        "steps": [
            "Scale numerical features with `StandardScaler` and encode categories with `OneHotEncoder` inside a Pipeline.",
            "Learn a weight (coefficient) for each feature using `class_weight='balanced'` so declined offers aren't ignored.",
            "Sum `weight × feature` and apply the sigmoid function `1 / (1 + e^-z)` to predict offer outcome.",
        ],
        "technical": (
            "`ida_module/model_training.py` trains `LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)` "
            "on 19 leakage-free pre-decision features using an 80/20 stratified split."
        ),
    },
    "decision_tree": {
        "title": "Concept Guide: Decision Tree",
        "keywords": ["decision tree", "gini", "tree model"],
        "short": (
            "A Decision Tree predicts offer acceptance by asking a flowchart of simple yes/no questions about pre-decision offer features."
        ),
        "beginner": (
            "A **Decision Tree** works like a recruitment flowchart. At each step, it asks one yes/no question—such as "
            "*'Is the salary ratio above 1.0?'*—to split offers into cleaner groups (using **Gini impurity**) until it reaches a prediction."
        ),
        "example": (
            "**Recruitment Example:** Branch 1: *Is `salary_to_midpoint_ratio >= 1.05`?* → Yes → "
            "Branch 2: *Is `company_size == 'Large'`?* → Yes → Predict `'Accepted Offer'`. "
            "It's easy to read, though a single tree can overfit if it grows too deep."
        ),
        "steps": [
            "Check all 19 pre-decision features to find the split that best separates accepted vs. declined offers (lowest Gini impurity).",
            "Repeat splitting up to `max_depth=5`, requiring at least `min_samples_leaf=10` offers in each final leaf.",
            "Predict the majority outcome inside the leaf a new offer lands in.",
        ],
        "technical": (
            "`ida_module/model_training.py` trains `DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, class_weight='balanced', random_state=42)`."
        ),
    },
    "random_forest": {
        "title": "Concept Guide: Random Forest",
        "keywords": ["random forest", "bagging", "100 trees", "ensemble"],
        "short": (
            "Random Forest combines 100 Decision Trees trained on random subsets of data and features, then averages their votes for a steadier prediction."
        ),
        "beginner": (
            "Instead of trusting **one** Decision Tree (which might overreact to quirks in the data), **Random Forest** builds a committee of **100 different trees**. "
            "Each tree sees a slightly different sample of offers and features, and they vote together—making the prediction more stable."
        ),
        "example": (
            "**Recruitment Example:** Suppose 72 out of 100 trees vote `'Accepted'` for a Senior Engineer offer while 28 vote `'Declined'`. "
            "The Random Forest outputs `'Accepted'` (`0.72` confidence score), smoothing out individual tree mistakes."
        ),
        "steps": [
            "Draw 100 random bootstrap samples from the training offers.",
            "Grow a Decision Tree (`max_depth=6`, `min_samples_leaf=5`) on each sample using random feature subsets.",
            "Combine all 100 trees' predictions by majority vote / averaged probability.",
        ],
        "technical": (
            "`ida_module/model_training.py` trains `RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=5, "
            "class_weight='balanced', random_state=42)`. You can inspect live metrics on the Model Comparison page."
        ),
    },
    "precision_recall_f1": {
        "title": "Concept Guide: Precision, Recall & F1-Score",
        "keywords": ["precision", "recall", "f1", "f1-score", "confusion matrix"],
        "short": (
            "Precision measures how often positive predictions are right, Recall measures how many real positives were caught, "
            "and F1-score balances both—especially useful when offer classes are imbalanced."
        ),
        "beginner": (
            "When predicting **Accepted vs. Declined offers**:\n"
            "- **Precision:** Out of all offers the model predicted as `'Accepted'`, how many were *actually* accepted?\n"
            "- **Recall:** Out of all offers that were *actually* accepted, how many did the model catch?\n"
            "- **F1-Score:** The harmonic mean (balance) of Precision and Recall—if either is very low, F1 drops."
        ),
        "example": (
            "**Recruitment Example:** Suppose 10 offers are tested: 8 accepted and 2 declined. "
            "If a lazy baseline predicts `'Accepted'` for all 10, it gets **80% Accuracy** and **100% Recall**, "
            "but it misses **100% of declined offers** (`TN = 0`). Looking at Precision, Recall, F1, and the Confusion Matrix exposes that blind spot."
        ),
        "steps": [
            "Build the 2×2 **Confusion Matrix**: True Positives (TP), True Negatives (TN), False Positives (FP), False Negatives (FN).",
            "Compute `Precision = TP / (TP + FP)`.",
            "Compute `Recall = TP / (TP + FN)`.",
            "Compute `F1 = 2 × (Precision × Recall) / (Precision + Recall)`.",
        ],
        "technical": (
            "`ida_module/evaluation.py` computes Accuracy, Precision, Recall, and F1-Score (`zero_division=0`) alongside full 2×2 confusion matrices "
            "for all four models on the held-out 20% stratified test set."
        ),
    },
    "roc_auc": {
        "title": "Concept Guide: ROC-AUC",
        "keywords": ["roc-auc", "roc auc", "roc curve", "auc"],
        "short": (
            "ROC-AUC (0.5 to 1.0) measures how well a model separates accepted offers from declined offers across all decision thresholds."
        ),
        "beginner": (
            "**ROC-AUC** tests ranking ability. Imagine picking one random **Accepted offer** and one random **Declined offer**. "
            "The ROC-AUC score is the chance that the model assigns a higher acceptance score to the actually accepted offer. "
            "`0.50` is pure coin-flipping (like the Majority-Class Baseline); closer to `1.0` means better separation."
        ),
        "example": (
            "**Recruitment Example:** A Majority-Class Baseline predicts the exact same label for everyone, so its ROC-AUC is **`0.500`** (diagonal coin-flip line). "
            "A trained model that scores higher than `0.500` actually distinguishes offer patterns instead of guessing the majority class."
        ),
        "steps": [
            "Sweep the decision threshold from `1.0` down to `0.0`.",
            "At each threshold, plot False Positive Rate (x-axis) vs. True Positive Rate / Recall (y-axis) to form the **ROC curve**.",
            "Calculate the **Area Under the Curve (AUC)**: `0.5` = random guessing, `1.0` = perfect separation.",
        ],
        "technical": (
            "`ida_module/evaluation.py` uses `roc_curve()` and `roc_auc_score()` on predicted probabilities (`predict_proba`) "
            "to populate the ROC Curves chart on the Model Comparison page. Ask `'Which ML model has the highest ROC-AUC?'` for live scores."
        ),
    },
}

CURATED_CONCEPTS: List[Tuple[str, str]] = [
    (
        "Project Overview & Architecture",
        "This project is the AI-Assisted Candidate Screening Pipeline with Recruitment Analytics. "
        "It connects two modules in one web app: (1) AI Resume Screening using Sentence-BERT (all-MiniLM-L6-v2) "
        "and TF-IDF to rank resumes, analyze skill gaps, and support PDF/DOCX uploads; and "
        "(2) IDA Recruitment Analytics & Offer Prediction using Logistic Regression, Decision Tree, and Random Forest "
        "compared against a Majority-Class Baseline. The frontend uses React 18, TypeScript, Vite, Tailwind CSS, and Recharts, "
        "talking to a Python FastAPI backend over /api/* endpoints.",
    ),
    (
        "Resume Preprocessing & Data Cleaning",
        "ai_module/resume_processing.py cleans raw resume and job text via clean_text(): it decodes HTML, removes URLs and emails, "
        "and strips decorative bullets while preserving technical symbols (+, #, ., -, /) so terms like C++, C#, .NET, and CI/CD stay intact. "
        "ida_module/preprocessing.py cleans the recruitment dataset, standardizes categories, preserves natural nulls for unreached stages, "
        "and flags timestamp anomalies where accepted_at < offered_at so they are excluded from duration averages.",
    ),
    (
        "Candidate Ranking, Skill Extraction & Active Learning",
        "skill_extraction.py uses a 68-skill taxonomy (with alias-to-canonical mapping like k8s -> kubernetes) plus regex for degrees and years of experience. "
        "Skill coverage % = (matched skills / required skills) * 100. Unmentioned skills are treated as interview probing cues, not proof of inability. "
        "Active Learning (identify_uncertain_candidates) flags borderline scores near 0.45 (+/- 0.05) or high SBERT/TF-IDF disagreement (>= 0.20 with SBERT >= 0.32) "
        "for human review in outputs/recruiter_feedback.csv without automatic retraining.",
    ),
    (
        "IDA Feature Engineering, Leakage Prevention & Pipelines",
        "ida_module/feature_engineering.py filters to confirmed offer records and builds 19 pre-decision features (13 numerical including pass_rate, "
        "salary_midpoint, salary_spread, salary_to_midpoint_ratio; 6 categorical including role_family, level, location_type, employment_type, industry, company_size). "
        "Post-decision dates (accepted_at, offered_at, time_to_acceptance_days) and PII/IDs (candidate_name, candidate_id, current_city) are excluded to prevent data leakage and bias. "
        "model_training.py uses an 80/20 stratified train-test split and wraps StandardScaler + OneHotEncoder inside Scikit-learn Pipelines so test statistics never leak into training.",
    ),
    (
        "Chatbot Architecture & Limitations",
        "This Recruitment Assistant is a local, retrieval-based and rule-routed assistant—not an external generative LLM. "
        "General questions retrieve relevant sections from the project documentation via TF-IDF, while numerical and candidate questions "
        "compute answers live from FastAPI AppState.",
    ),
]


def _detect_response_mode(question: str) -> str:
    """Detect whether the user asked for beginner, example, step-by-step, short, or technical style."""
    q = question.lower()
    if any(p in q for p in ["short answer", "briefly", "brief", "in one line", "tl;dr", "summarize", "quick summary"]):
        return "short"
    if any(p in q for p in ["step by step", "step-by-step", "steps", "walk me through"]):
        return "steps"
    if any(p in q for p in ["example", "for instance", "sample case", "real life", "real-life"]):
        return "example"
    if any(p in q for p in ["beginner", "simple", "simply", "eli5", "easy words", "plain english", "layman", "new to"]):
        return "beginner"
    if any(p in q for p in ["technical", "formula", "parameter", "hyperparameter", "implementation", "architecture", "in code"]):
        return "technical"
    return "balanced"


def _match_concept_keys(question: str) -> List[str]:
    """Match all concept keys referenced in the user question, preserving order."""
    q = question.lower()
    matched: List[str] = []
    for key, guide in CONCEPT_GUIDES.items():
        for kw in guide["keywords"]:
            if kw in q:
                matched.append(key)
                break
    return matched


def _format_multi_concept_comparison(keys: List[str], mode: str) -> str:
    """Format a clear side-by-side comparison when two concepts are asked together."""
    sections: List[str] = []
    for key in keys[:2]:
        guide = CONCEPT_GUIDES[key]
        title = guide["title"].replace("Concept Guide: ", "")
        if mode == "short":
            sections.append(f"**{title}:** {guide['short']}")
        elif mode == "technical":
            sections.append(f"**{title}:** {guide['technical']}")
        else:
            sections.append(f"**{title}**\n{guide['beginner']}\n\n{guide['example']}")
    return "\n\n---\n\n".join(sections)


def _format_concept_guide(key: str, mode: str) -> str:
    guide = CONCEPT_GUIDES[key]
    title = guide["title"].replace("Concept Guide: ", "")
    if mode == "short":
        return f"**{title} (Short Answer)**\n{guide['short']}"
    if mode == "steps":
        step_lines = "\n".join(f"- **Step {i + 1}:** {step}" for i, step in enumerate(guide["steps"]))
        return f"**{title} — Step by Step**\n{step_lines}"
    if mode == "example":
        return f"**{title} — Simple Recruitment Example**\n{guide['beginner']}\n\n{guide['example']}"
    if mode == "beginner":
        return f"**{title} (Beginner-Friendly)**\n{guide['beginner']}\n\n{guide['example']}"
    if mode == "technical":
        return f"**{title} — Technical Details**\n{guide['technical']}\n\n**Step-by-step:**\n" + "\n".join(
            f"- {step}" for step in guide["steps"]
        )
    # Default balanced answer: simple explanation + recruitment example + technical pointer
    return (
        f"**{title}**\n"
        f"{guide['beginner']}\n\n"
        f"{guide['example']}\n\n"
        f"**In This Project:** {guide['technical']}"
    )


def _deduplicate_sources(sources: List[str]) -> List[str]:
    seen = set()
    unique: List[str] = []
    for src in sources:
        clean = src.strip()
        if clean and clean not in seen:
            seen.add(clean)
            unique.append(clean)
    return unique


class ProjectKnowledgeBase:
    """TF-IDF index over curated concepts, beginner guides, and project Markdown docs."""

    def __init__(self) -> None:
        self.chunks: List[Tuple[str, str]] = list(CURATED_CONCEPTS)
        for guide in CONCEPT_GUIDES.values():
            combined = f"{guide['short']} {guide['beginner']} {guide['example']} {guide['technical']}"
            self.chunks.append((guide["title"], combined))

        self._load_markdown_chunks("README.md", "README")
        self._load_markdown_chunks("docs/PROJECT_DOCUMENTATION.md", "Project Documentation")

        texts = [f"{title}\n{body}" for title, body in self.chunks]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=4000)
        self.matrix = self.vectorizer.fit_transform(texts).toarray()

    def _load_markdown_chunks(self, path: str, source_label: str) -> None:
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        sections = re.split(r"\n(?=#{2,3}\s+)", content)
        for sec in sections:
            sec = sec.strip()
            if len(sec) < 60:
                continue
            lines = sec.splitlines()
            heading = lines[0].lstrip("#").strip()
            body = "\n".join(lines[1:]).strip()
            # Keep concise chunks without huge tables/code dumps
            if body and len(body) <= 1800:
                self.chunks.append((f"{source_label}: {heading}", body[:900]))

    def query(
        self,
        question: str,
        top_k: int = 2,
        context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, List[str]]:
        mode = _detect_response_mode(question)
        matched_keys = _match_concept_keys(question)

        # Support follow-up style requests like "Explain like I'm a beginner" or "Give a simple example"
        if not matched_keys and mode != "balanced" and context and context.get("last_topic"):
            last_topic = str(context["last_topic"])
            if last_topic in CONCEPT_GUIDES:
                guide = CONCEPT_GUIDES[last_topic]
                return _format_concept_guide(last_topic, mode), [guide["title"]]

        if len(matched_keys) >= 2 and any(
            w in question.lower() for w in ["difference", "compare", "vs", "versus", "between"]
        ):
            if context is not None:
                context["last_topic"] = matched_keys[0]
            sources = [CONCEPT_GUIDES[k]["title"] for k in matched_keys[:2]]
            return _format_multi_concept_comparison(matched_keys, mode), _deduplicate_sources(sources)

        if matched_keys:
            concept_key = matched_keys[0]
            if context is not None:
                context["last_topic"] = concept_key
            guide = CONCEPT_GUIDES[concept_key]
            # Also retrieve 1 supporting doc source via TF-IDF without altering clarity
            q_vec = self.vectorizer.transform([question]).toarray()[0]
            sims = compute_cosine_similarity(q_vec, self.matrix)
            sources = [guide["title"]]
            for idx in np.argsort(sims)[::-1][:2]:
                if float(sims[idx]) >= 0.12:
                    sources.append(self.chunks[int(idx)][0])
            return _format_concept_guide(concept_key, mode), _deduplicate_sources(sources)

        if mode != "balanced" and len(question.split()) <= 8:
            return (
                "Which concept would you like me to explain? You can ask about **TF-IDF**, **Sentence-BERT**, "
                "**Cosine Similarity**, **Spearman/Pearson correlation**, **Top-K overlap**, "
                "**Logistic Regression**, **Decision Tree**, **Random Forest**, **Precision/Recall/F1**, or **ROC-AUC**.",
                ["Recruitment Assistant Guide"],
            )

        q_vec = self.vectorizer.transform([question]).toarray()[0]
        sims = compute_cosine_similarity(q_vec, self.matrix)
        best_idx = np.argsort(sims)[::-1][:top_k]
        best_score = float(sims[best_idx[0]]) if len(best_idx) > 0 else 0.0

        if best_score < 0.08:
            return (
                "I couldn't find a reliable answer to that in the project's documentation or live data. "
                "Try asking about Sentence-BERT, TF-IDF, cosine similarity, IDA analytics, date anomalies, "
                "offer prediction models, or live candidate/offer statistics.",
                [],
            )

        parts: List[str] = []
        sources: List[str] = []
        for idx in best_idx:
            if float(sims[idx]) >= 0.08:
                title, body = self.chunks[int(idx)]
                clean_body = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", body).strip()
                parts.append(f"**{title}**\n{clean_body}")
                sources.append(title)

        return "\n\n".join(parts), _deduplicate_sources(sources)
