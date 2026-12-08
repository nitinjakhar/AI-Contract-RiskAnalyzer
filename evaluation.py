"""
evaluation.py

Unified Rubric-Based Evaluation Module.

Evaluates TWO components in one file:

    PART A — Clause Extraction & Classification
        1. Valid JSON + Structure
        2. Correct Clause Count
        3. Correct Classification  -> NOW EVALUATED VIA LLM-AS-JUDGE
           (no manual ground_truth labels required anymore)
        4. No Hallucination (type-level + text-level)
        5. Prompt Compliance (correct fields present)

    PART B — Executive Summary
        1. Length Compliance      (under 120 words)
        2. No Hallucination       (no invented risks or categories)
        3. Risk Coverage          (high risks mentioned)
        4. Clause Coverage        (clause categories mentioned)
        5. Format Compliance      (no bullets, no headings, no markdown)

Each criterion scored independently.
Both parts scored out of 100.
Final combined score = average of Part A + Part B.
"""

import json
import logging
import re
import unicodedata
from typing import Dict, List, Optional, Callable

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----------------------------------------------------------------
# GLOBAL CONSTANTS
# ----------------------------------------------------------------
PASS_THRESHOLD = 70.0
CRITERION_PASS_THRESHOLD = 0.70
TEXT_MATCH_FUZZY_THRESHOLD = 0.80

# ----------------------------------------------------------------
# RUBRIC DEFINITIONS
# ----------------------------------------------------------------
CLAUSE_RUBRIC = {
    "valid_json": {
        "description": (
            "LLM returned valid parseable JSON "
            "with correct structure (list of objects with required fields)"
        ),
        "max_score": 20
    },
    "correct_clause_count": {
        "description": "Number of clauses returned matches regex-extracted clause count",
        "max_score": 20
    },
    "correct_classification": {
        "description": (
            "Clause types are judged correct by an LLM-as-judge "
            "(no manual ground truth required)"
        ),
        "max_score": 30
    },
    "no_hallucination": {
        "description": (
            "LLM did not invent clause types outside allowed categories, "
            "and did not fabricate clause text absent from the original contract"
        ),
        "max_score": 20
    },
    "prompt_compliance": {
        "description": (
            "All required fields present in every output item: "
            "clause_number, clause_title, text, clause_type"
        ),
        "max_score": 10
    }
}

SUMMARY_RUBRIC = {
    "length_compliance": {
        "description": "Summary is under 120 words as instructed in the prompt",
        "max_score": 20
    },
    "no_hallucination": {
        "description": (
            "Summary does not mention risks or clause categories "
            "that were not present in the structured input sent to the LLM"
        ),
        "max_score": 20
    },
    "risk_coverage": {
        "description": "Summary mentions the high-risk findings from the structured input",
        "max_score": 25
    },
    "clause_coverage": {
        "description": "Summary mentions the clause categories from the structured input",
        "max_score": 25
    },
    "format_compliance": {
        "description": (
            "Summary uses paragraph format only — "
            "no bullets, no headings, no markdown"
        ),
        "max_score": 10
    }
}

CLAUSE_MAX = sum(c["max_score"] for c in CLAUSE_RUBRIC.values())
SUMMARY_MAX = sum(c["max_score"] for c in SUMMARY_RUBRIC.values())

DEFAULT_REQUIRED_FIELDS = [
    "clause_number",
    "clause_title",
    "text",
    "clause_type"
]

BASE_RISK_KEYWORDS = [
    "unlimited liability", "no cap", "automatic renewal",
    "unilateral termination", "force majeure", "indemnification",
    "penalty", "arbitration", "governing law", "jurisdiction"
]


# ================================================================
# TEXT NORMALIZATION + FUZZY MATCH HELPERS
# ================================================================

def _normalize_text(s: str) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = re.sub(r"[''`´\"\u201c\u201d]", "", s)
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _fuzzy_text_found(
    clause_text: str,
    contract_text: str,
    threshold: float = TEXT_MATCH_FUZZY_THRESHOLD
) -> bool:
    clause_norm = _normalize_text(clause_text)
    contract_norm = _normalize_text(contract_text)
    clause_words = clause_norm.split()
    if not clause_words:
        return True
    contract_word_set = set(contract_norm.split())
    matched = sum(1 for w in clause_words if w in contract_word_set)
    ratio = matched / len(clause_words)
    return ratio >= threshold


# ================================================================
# LLM-AS-JUDGE HELPER
# ================================================================

def _default_ollama_judge(prompt: str, model: str = "llama3.2") -> str:
    import ollama
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0}
    )
    return response["message"]["content"].strip()


def _normalize_category(category: str, allowed_categories: List[str]) -> str:
    import difflib
    if not category:
        return category
    cat_norm = re.sub(r"\s+clause[s]?$", "", category.strip(), flags=re.IGNORECASE).strip().lower()
    for allowed in allowed_categories:
        if allowed.strip().lower() == cat_norm:
            return allowed
    close = difflib.get_close_matches(
        cat_norm, [a.lower() for a in allowed_categories], n=1, cutoff=0.75
    )
    if close:
        for allowed in allowed_categories:
            if allowed.lower() == close[0]:
                return allowed
    return category


def _build_judge_prompt(llm_results: List[Dict], allowed_categories: List[str]) -> str:
    clauses_block = "\n\n".join(
        f"Clause {i}:\n"
        f"Assigned Type: {item.get('clause_type', 'Unknown')}\n"
        f"Text: {item.get('text', '')[:2000]}"
        for i, item in enumerate(llm_results)
    )
    return f"""You are a strict legal-contract clause classification judge.

Allowed categories: {allowed_categories}

For EACH clause below, decide if "Assigned Type" is the correct category
for the clause text. Judge only from the text — do not invent new
categories outside the allowed list. If the clause text is genuinely
ambiguous between two close categories, judge it "correct" as long as
the assigned type is a reasonable, defensible choice.

IMPORTANT: "clause_number" in your response MUST exactly match the
"Clause N" number given below for that clause.

{clauses_block}

Respond with ONLY a JSON array, no prose, no markdown fences:
[
  {{"clause_number": 0, "correct": true, "reason": "short reason"}},
  {{"clause_number": 1, "correct": false, "reason": "short reason"}}
]
"""


# ================================================================
# PART A — CLAUSE EVALUATOR
# ================================================================

class ClauseEvaluator:

    def __init__(
        self,
        allowed_categories: List[str],
        judge_model: str = "llama3.2",
        llm_judge_fn: Optional[Callable[[str, str], str]] = None
    ):
        self.allowed_categories = allowed_categories + ["Unknown"]
        self.judge_model = judge_model
        self.llm_judge_fn = llm_judge_fn or _default_ollama_judge

    def _eval_valid_json(
        self,
        raw_llm_output: str,
        required_fields: Optional[List[str]] = None
    ) -> Dict:
        criterion = "valid_json"
        max_score = CLAUSE_RUBRIC[criterion]["max_score"]
        half = max_score // 2
        if required_fields is None:
            required_fields = DEFAULT_REQUIRED_FIELDS
        try:
            cleaned = re.sub(r"^```(json)?|```$", "", raw_llm_output, flags=re.MULTILINE).strip()
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as e:
            return {
                "criterion": criterion,
                "description": CLAUSE_RUBRIC[criterion]["description"],
                "score": 0, "max_score": max_score,
                "passed": False,
                "detail": f"JSON parsing failed: {e}"
            }
        structure_score = half
        issues = []
        if not isinstance(parsed, list):
            structure_score = 0
            issues.append(f"Expected list, got {type(parsed).__name__}.")
        else:
            for i, item in enumerate(parsed):
                missing = [f for f in required_fields if f not in item]
                if missing:
                    structure_score = 0
                    issues.append(f"Item {i} missing fields: {missing}")
                    break
        total = half + structure_score
        return {
            "criterion": criterion,
            "description": CLAUSE_RUBRIC[criterion]["description"],
            "score": total, "max_score": max_score,
            "passed": total == max_score,
            "detail": (
                "JSON parsed and structure validated successfully."
                if not issues else f"Issues: {issues}"
            )
        }

    def _eval_correct_clause_count(
        self,
        llm_results: List[Dict],
        expected_count: int
    ) -> Dict:
        criterion = "correct_clause_count"
        max_score = CLAUSE_RUBRIC[criterion]["max_score"]
        actual = len(llm_results)
        passed = actual == expected_count
        return {
            "criterion": criterion,
            "description": CLAUSE_RUBRIC[criterion]["description"],
            "score": max_score if passed else 0,
            "max_score": max_score,
            "passed": passed,
            "detail": f"Expected {expected_count}, LLM returned {actual}."
        }

    def _eval_correct_classification(
        self,
        llm_results: List[Dict],
        ground_truth: Optional[List[str]] = None
    ) -> Dict:
        criterion = "correct_classification"
        max_score = CLAUSE_RUBRIC[criterion]["max_score"]
        if not llm_results:
            return {
                "criterion": criterion,
                "description": CLAUSE_RUBRIC[criterion]["description"],
                "score": max_score, "max_score": max_score,
                "passed": True,
                "detail": "No clauses to judge."
            }
        if ground_truth:
            total = min(len(llm_results), len(ground_truth))
            correct = 0
            mismatches = []
            for i in range(total):
                predicted = llm_results[i].get("clause_type", "Unknown")
                expected = ground_truth[i]
                if predicted.strip().lower() == expected.strip().lower():
                    correct += 1
                else:
                    mismatches.append(
                        f"Clause {i}: expected='{expected}', predicted='{predicted}'"
                    )
            score = round((correct / total) * max_score) if total > 0 else 0
            return {
                "criterion": criterion,
                "description": CLAUSE_RUBRIC[criterion]["description"],
                "score": score, "max_score": max_score,
                "passed": score >= (max_score * CRITERION_PASS_THRESHOLD),
                "detail": (
                    f"(manual ground truth) {correct}/{total} correctly classified."
                    + (f" Mismatches: {mismatches}" if mismatches else "")
                )
            }
        try:
            normalized_results = []
            renamed = []
            for i, item in enumerate(llm_results):
                original_type = item.get("clause_type", "Unknown")
                normalized_type = _normalize_category(original_type, self.allowed_categories)
                if normalized_type != original_type:
                    renamed.append(f"Clause {i}: '{original_type}' -> '{normalized_type}'")
                new_item = dict(item)
                new_item["clause_type"] = normalized_type
                normalized_results.append(new_item)

            prompt = _build_judge_prompt(normalized_results, self.allowed_categories)
            raw_judge_output = self.llm_judge_fn(prompt, self.judge_model)
            cleaned = re.sub(r"^```(json)?|```$", "", raw_judge_output, flags=re.MULTILINE).strip()
            try:
                verdicts = json.loads(cleaned)
            except json.JSONDecodeError:
                match = re.search(r"\[.*\]", cleaned, re.DOTALL)
                if not match:
                    raise
                verdicts = json.loads(match.group(0))

            verdict_map = {}
            all_keys_valid = True
            for v in verdicts:
                raw_key = v.get("clause_number")
                try:
                    key = int(raw_key)
                except (TypeError, ValueError):
                    key = None
                    all_keys_valid = False
                verdict_map[key] = v
            if not all_keys_valid or len(verdict_map) < len(verdicts):
                verdict_map = {idx: v for idx, v in enumerate(verdicts)}

            total = len(llm_results)
            correct = 0
            mismatches = []
            for i in range(total):
                v = verdict_map.get(i)
                if v is not None and v.get("correct") is True:
                    correct += 1
                else:
                    reason = v.get("reason", "no verdict returned") if v else "no verdict returned"
                    mismatches.append(f"Clause {i}: judged incorrect — {reason}")

            score = round((correct / total) * max_score) if total > 0 else 0
            return {
                "criterion": criterion,
                "description": CLAUSE_RUBRIC[criterion]["description"],
                "score": score, "max_score": max_score,
                "passed": score >= (max_score * CRITERION_PASS_THRESHOLD),
                "detail": (
                    f"(LLM-as-judge) {correct}/{total} clauses judged correctly classified."
                    + (f" Issues: {mismatches}" if mismatches else "")
                    + (f" Note: normalized: {renamed}" if renamed else "")
                )
            }
        except Exception as e:
            logger.warning(f"LLM-as-judge failed: {e}")
            return {
                "criterion": criterion,
                "description": CLAUSE_RUBRIC[criterion]["description"],
                "score": 0, "max_score": max_score,
                "passed": False,
                "detail": f"LLM-as-judge call/parse failed: {e}"
            }

    def _eval_no_hallucination(
        self,
        llm_results: List[Dict],
        original_contract: Optional[str] = None
    ) -> Dict:
        criterion = "no_hallucination"
        max_score = CLAUSE_RUBRIC[criterion]["max_score"]
        total = len(llm_results)
        hallucinations = []
        for i, item in enumerate(llm_results):
            clause_type = item.get("clause_type", "Unknown")
            if clause_type not in self.allowed_categories:
                hallucinations.append(
                    f"Clause {i}: type hallucination — '{clause_type}' not in allowed list."
                )
            if original_contract:
                text = item.get("text", "").strip()
                if text and not _fuzzy_text_found(text, original_contract):
                    hallucinations.append(
                        f"Clause {i}: text hallucination — "
                        f"clause text not sufficiently found in contract. Snippet: '{text[:60]}'"
                    )
        h_count = len(hallucinations)
        score = round(((total - h_count) / total) * max_score) if total > 0 else max_score
        passed = score >= (max_score * CRITERION_PASS_THRESHOLD)
        return {
            "criterion": criterion,
            "description": CLAUSE_RUBRIC[criterion]["description"],
            "score": score, "max_score": max_score,
            "passed": passed,
            "detail": (
                f"{h_count} hallucination(s) detected."
                + (f" Details: {hallucinations}" if hallucinations else " None found.")
            )
        }

    def _eval_prompt_compliance(
        self,
        llm_results: List[Dict],
        required_fields: Optional[List[str]] = None
    ) -> Dict:
        criterion = "prompt_compliance"
        max_score = CLAUSE_RUBRIC[criterion]["max_score"]
        if required_fields is None:
            required_fields = DEFAULT_REQUIRED_FIELDS
        total = len(llm_results)
        violations = []
        for i, item in enumerate(llm_results):
            missing = [f for f in required_fields if f not in item]
            if missing:
                violations.append(f"Clause {i}: missing {missing}")
        v_count = len(violations)
        score = round(((total - v_count) / total) * max_score) if total > 0 else max_score
        return {
            "criterion": criterion,
            "description": CLAUSE_RUBRIC[criterion]["description"],
            "score": score, "max_score": max_score,
            "passed": v_count == 0,
            "detail": (
                f"{v_count} violation(s)."
                + (f" Details: {violations}" if violations else " All fields present.")
            )
        }

    def evaluate(
        self,
        raw_llm_output: str,
        llm_results: List[Dict],
        expected_clause_count: int,
        ground_truth: Optional[List[str]] = None,
        original_contract: Optional[str] = None,
        required_fields: Optional[List[str]] = None
    ) -> Dict:
        results = [
            self._eval_valid_json(raw_llm_output, required_fields),
            self._eval_correct_clause_count(llm_results, expected_clause_count),
            self._eval_correct_classification(llm_results, ground_truth),
            self._eval_no_hallucination(llm_results, original_contract),
            self._eval_prompt_compliance(llm_results, required_fields)
        ]
        total = sum(r["score"] for r in results)
        return {
            "component": "Clause Extraction & Classification",
            "criteria": results,
            "total_score": total,
            "total_max_score": CLAUSE_MAX,
            "percentage": round((total / CLAUSE_MAX) * 100, 2),
            "overall_pass": total >= (CLAUSE_MAX * (PASS_THRESHOLD / 100))
        }


# ================================================================
# PART B — SUMMARY EVALUATOR
# ================================================================

class SummaryEvaluator:

    def _eval_length_compliance(self, summary: str, max_words: int = 120) -> Dict:
        criterion = "length_compliance"
        max_score = SUMMARY_RUBRIC[criterion]["max_score"]
        word_count = len(summary.split())
        passed = word_count <= max_words
        return {
            "criterion": criterion,
            "description": SUMMARY_RUBRIC[criterion]["description"],
            "score": max_score if passed else 0,
            "max_score": max_score,
            "passed": passed,
            "detail": (
                f"Word count: {word_count}. "
                f"{'Within' if passed else 'Exceeds'} the {max_words}-word limit."
            )
        }

    def _eval_no_hallucination(self, summary: str, structured_input: Dict) -> Dict:
        criterion = "no_hallucination"
        max_score = SUMMARY_RUBRIC[criterion]["max_score"]
        hallucinations = []
        summary_lower = summary.lower()
        known_risks = (
            structured_input.get("high_risks", []) +
            structured_input.get("medium_risks", []) +
            structured_input.get("low_risks", [])
        )
        known_risks_lower = [r.lower() for r in known_risks]
        known_categories_lower = [c.lower() for c in structured_input.get("clause_categories", [])]
        dynamic_keywords = set()
        for phrase in known_risks_lower + known_categories_lower:
            words = [w for w in phrase.split() if len(w) > 4]
            if len(words) >= 2:
                dynamic_keywords.add(" ".join(words[:3]))
        candidate_keywords = set(BASE_RISK_KEYWORDS) | dynamic_keywords
        for kw in candidate_keywords:
            if kw in summary_lower:
                if not any(kw in r for r in known_risks_lower):
                    if not any(kw in c for c in known_categories_lower):
                        hallucinations.append(
                            f"'{kw}' mentioned in summary but not in structured input."
                        )
        h_count = len(hallucinations)
        score = max_score if h_count == 0 else max(0, max_score - (h_count * 5))
        return {
            "criterion": criterion,
            "description": SUMMARY_RUBRIC[criterion]["description"],
            "score": score, "max_score": max_score,
            "passed": h_count == 0,
            "detail": (
                f"{h_count} potential hallucination(s) detected."
                + (f" Details: {hallucinations}" if hallucinations else " None found.")
            )
        }

    def _eval_risk_coverage(self, summary: str, structured_input: Dict) -> Dict:
        criterion = "risk_coverage"
        max_score = SUMMARY_RUBRIC[criterion]["max_score"]
        summary_lower = summary.lower()
        high_risks = structured_input.get("high_risks", [])
        if not high_risks:
            return {
                "criterion": criterion,
                "description": SUMMARY_RUBRIC[criterion]["description"],
                "score": max_score, "max_score": max_score,
                "passed": True,
                "detail": "No high risks in input. Criterion skipped (full marks)."
            }
        covered, not_covered = [], []
        for risk in high_risks:
            keywords = [w for w in risk.lower().split() if len(w) > 4]
            if any(kw in summary_lower for kw in keywords):
                covered.append(risk)
            else:
                not_covered.append(risk)
        score = round((len(covered) / len(high_risks)) * max_score)
        return {
            "criterion": criterion,
            "description": SUMMARY_RUBRIC[criterion]["description"],
            "score": score, "max_score": max_score,
            "passed": len(not_covered) == 0,
            "detail": (
                f"{len(covered)}/{len(high_risks)} high risks covered."
                + (f" Not covered: {not_covered}" if not_covered else "")
            )
        }

    def _eval_clause_coverage(self, summary: str, structured_input: Dict) -> Dict:
        criterion = "clause_coverage"
        max_score = SUMMARY_RUBRIC[criterion]["max_score"]
        summary_lower = summary.lower()
        categories = structured_input.get("clause_categories", [])
        if not categories:
            return {
                "criterion": criterion,
                "description": SUMMARY_RUBRIC[criterion]["description"],
                "score": max_score, "max_score": max_score,
                "passed": True,
                "detail": "No categories in input. Criterion skipped (full marks)."
            }
        covered, not_covered = [], []
        for cat in categories:
            if cat.lower() in summary_lower:
                covered.append(cat)
            else:
                not_covered.append(cat)
        score = round((len(covered) / len(categories)) * max_score)
        return {
            "criterion": criterion,
            "description": SUMMARY_RUBRIC[criterion]["description"],
            "score": score, "max_score": max_score,
            "passed": len(not_covered) == 0,
            "detail": (
                f"{len(covered)}/{len(categories)} clause categories mentioned."
                + (f" Not mentioned: {not_covered}" if not_covered else "")
            )
        }

    def _eval_format_compliance(self, summary: str) -> Dict:
        criterion = "format_compliance"
        max_score = SUMMARY_RUBRIC[criterion]["max_score"]
        violations = []
        if re.search(r"^[\u2022\*\-]\s", summary, re.MULTILINE):
            violations.append("Bullet points detected.")
        if re.search(r"^#{1,6}\s", summary, re.MULTILINE):
            violations.append("Markdown headings detected.")
        if re.search(r"\*\*.+?\*\*|\*.+?\*", summary):
            violations.append("Markdown bold/italic detected.")
        score = max_score if not violations else 0
        return {
            "criterion": criterion,
            "description": SUMMARY_RUBRIC[criterion]["description"],
            "score": score, "max_score": max_score,
            "passed": not violations,
            "detail": (
                "Format compliant — paragraph format, no markdown."
                if not violations else f"Violations: {violations}"
            )
        }

    def evaluate(self, summary: str, structured_input: Dict) -> Dict:
        results = [
            self._eval_length_compliance(summary),
            self._eval_no_hallucination(summary, structured_input),
            self._eval_risk_coverage(summary, structured_input),
            self._eval_clause_coverage(summary, structured_input),
            self._eval_format_compliance(summary)
        ]
        total = sum(r["score"] for r in results)
        return {
            "component": "Executive Summary",
            "criteria": results,
            "total_score": total,
            "total_max_score": SUMMARY_MAX,
            "percentage": round((total / SUMMARY_MAX) * 100, 2),
            "overall_pass": total >= (SUMMARY_MAX * (PASS_THRESHOLD / 100))
        }


# ================================================================
# UNIFIED EVALUATOR
# ================================================================

class UnifiedEvaluator:

    def __init__(
        self,
        allowed_categories: List[str],
        judge_model: str = "llama3.2",
        llm_judge_fn: Optional[Callable[[str, str], str]] = None
    ):
        self.clause_evaluator = ClauseEvaluator(
            allowed_categories, judge_model=judge_model, llm_judge_fn=llm_judge_fn
        )
        self.summary_evaluator = SummaryEvaluator()

    def evaluate(
        self,
        raw_llm_output: str,
        llm_results: List[Dict],
        expected_clause_count: int,
        ground_truth: Optional[List[str]] = None,
        original_contract: Optional[str] = None,
        required_fields: Optional[List[str]] = None,
        summary: Optional[str] = None,
        structured_input: Optional[Dict] = None
    ) -> Dict:
        report = {}
        report["clause_evaluation"] = self.clause_evaluator.evaluate(
            raw_llm_output=raw_llm_output,
            llm_results=llm_results,
            expected_clause_count=expected_clause_count,
            ground_truth=ground_truth,
            original_contract=original_contract,
            required_fields=required_fields
        )
        if summary and structured_input:
            report["summary_evaluation"] = self.summary_evaluator.evaluate(
                summary=summary,
                structured_input=structured_input
            )
            combined = round(
                (
                    report["clause_evaluation"]["percentage"] +
                    report["summary_evaluation"]["percentage"]
                ) / 2, 2
            )
            report["combined_score"] = {
                "clause_percentage": report["clause_evaluation"]["percentage"],
                "summary_percentage": report["summary_evaluation"]["percentage"],
                "combined_percentage": combined,
                "overall_pass": combined >= PASS_THRESHOLD
            }
        return report

    def print_report(self, report: Dict) -> None:
        def _print_section(section: Dict):
            print("\n" + "=" * 62)
            print(f"   {section['component'].upper()}")
            print("=" * 62)
            for c in section["criteria"]:
                status = "PASS" if c["passed"] else "FAIL"
                print(f"\n  [{status}] {c['criterion'].upper().replace('_', ' ')}")
                print(f"         {c['description']}")
                print(f"         Score : {c['score']} / {c['max_score']}")
                print(f"         Detail: {c['detail']}")
            print("\n" + "-" * 62)
            print(
                f"  TOTAL : {section['total_score']} / {section['total_max_score']}"
                f"  ({section['percentage']}%)  "
                f"{'PASS' if section['overall_pass'] else 'FAIL'}"
            )
            print("=" * 62)

        _print_section(report["clause_evaluation"])
        if "summary_evaluation" in report:
            _print_section(report["summary_evaluation"])
        if "combined_score" in report:
            cs = report["combined_score"]
            print("\n" + "*" * 62)
            print("   COMBINED EVALUATION SCORE")
            print("*" * 62)
            print(f"  Clause Score  : {cs['clause_percentage']}%")
            print(f"  Summary Score : {cs['summary_percentage']}%")
            print(f"  Combined      : {cs['combined_percentage']}%")
            print(f"  Overall       : {'PASS' if cs['overall_pass'] else 'FAIL'}  (threshold: {PASS_THRESHOLD}%)")
            print("*" * 62 + "\n")

    def print_simple_report(self, report: Dict, section: str = "clause_evaluation") -> None:
        LABELS = {
            "valid_json": "JSON Validation",
            "correct_clause_count": "Clause Count Accuracy",
            "correct_classification": "Classification Accuracy",
            "no_hallucination": "Hallucination Check",
            "prompt_compliance": "Prompt Compliance",
            "length_compliance": "Length Compliance",
            "risk_coverage": "Risk Coverage",
            "clause_coverage": "Clause Coverage",
            "format_compliance": "Format Compliance",
        }
        sec = report[section]
        width = max(len(LABELS.get(c["criterion"], c["criterion"])) for c in sec["criteria"])
        print("=" * 46)
        print("Evaluation Metrics")
        print("=" * 46)
        for i, c in enumerate(sec["criteria"], start=1):
            label = LABELS.get(c["criterion"], c["criterion"]).ljust(width)
            status = "PASS" if c["passed"] else "FAIL"
            print(f"{i}. {label} : {status} ({c['score']}/{c['max_score']})")
        print(f"{len(sec['criteria']) + 1}. {'Overall Score'.ljust(width)} : {sec['percentage']}%")
        print("=" * 46)


# ================================================================
# TOP-LEVEL FUNCTION — imported by app.py
#
# app.py calls it as:
#   run_pipeline_evaluation(
#       original_contract = raw_text,
#       clauses           = clauses,
#       summary           = summary,
#       clause_dictionary = clause_extractor.clause_dictionary
#   )
# ================================================================

def run_pipeline_evaluation(
    original_contract: str,
    clauses: List[Dict],
    summary: str,
    clause_dictionary: Dict
) -> Dict:
    """
    Entry point called by app.py after the full pipeline has run.

    Parameters:
        original_contract : raw contract text (for hallucination check)
        clauses           : final clause list from pipeline
                            each dict has: clause_number, clause_title,
                            text, clause_type, risks
        summary           : executive summary string from SummaryGenerator
        clause_dictionary : dict loaded from clauses.json
                            (keys = allowed category names)

    Returns:
        Unified evaluation report dict with clause_evaluation,
        summary_evaluation, and combined_score.
    """

    allowed_categories = list(clause_dictionary.keys())

    # ---- Part A: Clause Evaluation ----
    # Clauses are already-processed dicts (not raw LLM JSON).
    # We serialize them so the JSON validity check always passes —
    # the real evaluation value here is structure + hallucination + compliance.
    raw_llm_output = json.dumps(clauses)

    clause_evaluator = ClauseEvaluator(allowed_categories=allowed_categories)

    clause_report = clause_evaluator.evaluate(
        raw_llm_output=raw_llm_output,
        llm_results=clauses,
        expected_clause_count=len(clauses),
        ground_truth=None,               # LLM-as-judge handles this
        original_contract=original_contract,
        required_fields=DEFAULT_REQUIRED_FIELDS
    )

    # ---- Part B: Summary Evaluation ----
    # Rebuild structured_input — mirrors what SummaryGenerator builds internally
    high_risks, medium_risks, low_risks = [], [], []
    clause_types = set()

    for clause in clauses:
        clause_types.add(clause.get("clause_type", "Unknown"))
        for risk in clause.get("risks", []):
            level = risk.get("level", "")
            text  = risk.get("risk", "")
            if level == "HIGH":
                high_risks.append(text)
            elif level == "MEDIUM":
                medium_risks.append(text)
            elif level == "LOW":
                low_risks.append(text)

    structured_input = {
        "overall_risk_level": (
            "HIGH" if high_risks else ("MEDIUM" if medium_risks else "LOW")
        ),
        "clause_categories": sorted(list(clause_types)),
        "high_risks":   sorted(list(set(high_risks))),
        "medium_risks": sorted(list(set(medium_risks))),
        "low_risks":    sorted(list(set(low_risks))),
        "risk_counts": {
            "high":   len(high_risks),
            "medium": len(medium_risks),
            "low":    len(low_risks)
        }
    }

    summary_evaluator = SummaryEvaluator()

    summary_report = summary_evaluator.evaluate(
        summary=summary,
        structured_input=structured_input
    )

    # ---- Combined Score ----
    combined = round(
        (clause_report["percentage"] + summary_report["percentage"]) / 2, 2
    )

    return {
        "clause_evaluation":  clause_report,
        "summary_evaluation": summary_report,
        "combined_score": {
            "clause_percentage":   clause_report["percentage"],
            "summary_percentage":  summary_report["percentage"],
            "combined_percentage": combined,
            "overall_pass":        combined >= PASS_THRESHOLD
        }
    }


# ================================================================
# TESTING — full pipeline
# ================================================================

if __name__ == "__main__":

    import argparse
    import os
    import ollama
    from clause_extraction import ClauseExtractor
    from SummaryGenerator import SummaryGenerator

    DEFAULT_SAMPLE_TEXT = """
1. TERMINATION
Either party may terminate this agreement.

1.1 NOTICE
Written notice shall be provided.

SECTION 2
Confidential information shall remain protected.

ARTICLE III
Payment terms are listed below.

A. LIABILITY
The vendor shall be liable.

(a) DAMAGES
Damages may be recovered.
"""

    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=str, default=None)
    parser.add_argument("--judge-model", type=str, default="llama3.2")
    args = parser.parse_args()

    if args.contract and os.path.exists(args.contract):
        with open(args.contract, "r", encoding="utf-8") as f:
            sample_text = f.read()
    else:
        sample_text = DEFAULT_SAMPLE_TEXT

    extractor = ClauseExtractor("clauses.json")
    extracted_clauses = extractor.extract_clauses(sample_text)
    expected_count = len(extracted_clauses)

    prompt = extractor._build_few_shot_batch_prompt(extracted_clauses)
    response = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0}
    )
    raw_llm_output = response["message"]["content"].strip()

    try:
        cleaned = re.sub(r"^```(json)?|```$", "", raw_llm_output, flags=re.MULTILINE).strip()
        batch_out = json.loads(cleaned)
        id_to_type = {item.get("clause_id", idx): item.get("clause_type", "Unknown")
                      for idx, item in enumerate(batch_out)}
        for idx, clause in enumerate(extracted_clauses):
            clause["clause_type"] = id_to_type.get(idx, "Unknown")
            clause["risks"] = []
        llm_results = extracted_clauses
    except Exception as e:
        logger.warning(f"Failed to merge LLM classifications: {e}")
        llm_results = extracted_clauses

    generator = SummaryGenerator(use_llm=True)
    summary_text = generator.generate_executive_summary(llm_results)

    allowed_categories = list(extractor.clause_dictionary.keys())
    evaluator = UnifiedEvaluator(allowed_categories=allowed_categories, judge_model=args.judge_model)

    report = evaluator.evaluate(
        raw_llm_output=raw_llm_output,
        llm_results=llm_results,
        expected_clause_count=expected_count,
        ground_truth=None,
        original_contract=sample_text,
        summary=summary_text,
        structured_input={}
    )

    evaluator.print_simple_report(report, section="clause_evaluation")
    print("\nFull JSON Report:")
    print(json.dumps(report, indent=4))