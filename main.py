# ==============================================================
# MiniDxO – Dynamic Diagnostic Assistant (Explainable + Adaptive)
# ==============================================================

import os, json, requests
from typing import List, Dict, Any

# --------------------------------------------------------------
# PubMed retrieval (unchanged, only tiny safety tweaks)
# --------------------------------------------------------------

def pubmed_search(query, api_key=None, max_results=5):
    if not query.strip():
        return []
    esearch = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {
        'db': 'pubmed',
        'term': f"{query} AND (\"2020\"[Date - Publication] : \"3000\"[Date - Publication])",
        'retmax': max_results,
        'retmode': 'json',
    }
    if api_key:
        params['api_key'] = api_key
    try:
        ids = requests.get(esearch, params=params, timeout=8).json()['esearchresult']['idlist']
    except Exception:
        ids = []
    if not ids:
        return []
    esummary = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
    params = {'db': 'pubmed', 'id': ','.join(ids), 'retmode': 'json'}
    if api_key:
        params['api_key'] = api_key
    try:
        data = requests.get(esummary, params=params, timeout=8).json()
        res = []
        for uid in ids:
            doc = data['result'].get(uid, {})
            if doc:
                txt = f"{doc.get('title','No title')} ({doc.get('source','PubMed')})"
                res.append({'text': txt, 'source': 'PubMed'})
        return res
    except Exception:
        return []

# --------------------------------------------------------------
# Initialization
# --------------------------------------------------------------

def init_state():
    return {
        "demographics": {},
        "user_entities": [],
        "current_beliefs": {"diagnoses": []},
        "asked_questions": set(),
        "num_questions": 0,
        "api_key": os.environ.get("NCBI_API_KEY"),
        "pending_test": None,          # NEW: remember which test we asked for
        "thinking_lines": []           # NEW: collect step‑by‑step reasoning
    }

# --------------------------------------------------------------
# Knowledge bases (unchanged)
# --------------------------------------------------------------

DEFAULT_PRIORS = {
    "Influenza (Flu)": 0.25,
    "Common Cold": 0.25,
    "Strep Throat": 0.2,
    "COVID-19": 0.15,
    "Bronchitis": 0.15,
}

SYMPTOM_KEYWORDS = {
    "Influenza (Flu)": ["fever", "chills", "body ache", "fatigue", "cough"],
    "Common Cold": ["runny nose", "sneezing", "sore throat", "cough"],
    "Strep Throat": ["sore throat", "white patches", "swallow", "fever"],
    "COVID-19": ["fever", "cough", "loss of smell", "fatigue"],
    "Bronchitis": ["cough", "phlegm", "chest pain", "fatigue"],
    "Pneumonia": ["fever", "shortness of breath", "chest pain", "cough"],
    "Sinusitis": ["facial pain", "nasal congestion", "headache"],
    "Allergic Rhinitis": ["sneezing", "itchy nose", "runny nose"],
}

SYMPTOM_TO_DISEASE = {kw: disease for disease, kws in SYMPTOM_KEYWORDS.items() for kw in kws}

# --------------------------------------------------------------
# Evidence retriever (unchanged)
# --------------------------------------------------------------

def evidence_retriever(state, k=3):
    query = " ".join(state["user_entities"])
    snippets = pubmed_search(query, state["api_key"], max_results=k)
    if not snippets:
        snippets = [{"text": f"Recent discussions mention {query} as common symptoms.", "source": "Fallback"}]
    return snippets

# --------------------------------------------------------------
# Belief expansion (adds/removes diseases) – unchanged
# --------------------------------------------------------------

def expand_beliefs(state, new_text):
    tokens = [t.lower() for t in new_text.split()]
    current = {d["name"] for d in state["current_beliefs"]["diagnoses"]}
    added, dropped = [], []

    for tok in tokens:
        if tok in SYMPTOM_TO_DISEASE:
            dis = SYMPTOM_TO_DISEASE[tok]
            if dis not in current:
                state["current_beliefs"]["diagnoses"].append({"name": dis, "prob": 0.05})
                added.append(dis)

    beliefs = []
    for d in state["current_beliefs"]["diagnoses"]:
        if d["prob"] >= 0.01:
            beliefs.append(d)
        else:
            dropped.append(d["name"])

    total = sum(d["prob"] for d in beliefs) or 1.0
    for d in beliefs:
        d["prob"] /= total

    state["current_beliefs"]["diagnoses"] = beliefs
    return added, dropped

# --------------------------------------------------------------
# Bayesian update – now also records reasoning lines
# --------------------------------------------------------------

def simple_bayesian_update(state, new_text, evidence):
    text = new_text.lower()
    beliefs = state["current_beliefs"]["diagnoses"]
    reasoning = []
    scores = {}

    for diag in beliefs:
        base = diag["prob"]
        mod = base
        kws = SYMPTOM_KEYWORDS.get(diag["name"], [])
        matched = []

        # symptom matches in user input
        for kw in kws:
            if kw in text:
                mod *= 1.6
                matched.append(kw)

        # evidence from PubMed
        for ev in evidence:
            ev_text = ev["text"].lower()
            for kw in kws:
                if kw in ev_text and kw not in matched:
                    mod *= 1.2
                    matched.append(kw)

        scores[diag["name"]] = mod
        if matched:
            reasoning.append(f"{diag['name']}: matched {matched}")
        else:
            reasoning.append(f"{diag['name']}: no direct match")

    total = sum(scores.values()) or 1.0
    updated = [{"name": n, "prob": scores[n]/total} for n in scores]
    state["current_beliefs"]["diagnoses"] = updated
    return updated, reasoning

# --------------------------------------------------------------
# Dynamic question / test recommendation (unchanged)
# --------------------------------------------------------------

def generate_dynamic_question(diag_name):
    if "throat" in diag_name.lower():
        return "Do you have pain when swallowing or see white patches?"
    elif "cold" in diag_name.lower():
        return "Are you experiencing a runny or stuffy nose?"
    elif "flu" in diag_name.lower():
        return "Have you recently had a fever or body aches?"
    elif "covid" in diag_name.lower():
        return "Have you lost your sense of smell or taste recently?"
    elif "pneumonia" in diag_name.lower():
        return "Are you experiencing shortness of breath or chest discomfort?"
    else:
        return f"Have you noticed any worsening symptoms related to {diag_name}?"

def recommend_test(diag_name):
    if "covid" in diag_name.lower():
        return "Consider taking a COVID-19 antigen or PCR test."
    elif "strep" in diag_name.lower():
        return "A throat swab test can confirm Streptococcus infection."
    elif "flu" in diag_name.lower():
        return "A nasal swab influenza test may help confirm this."
    elif "bronchitis" in diag_name.lower():
        return "A chest X-ray or sputum test may be useful."
    elif "pneumonia" in diag_name.lower():
        return "A chest X-ray is recommended to confirm pneumonia."
    return "Further physical examination may be recommended."

# --------------------------------------------------------------
# Decision engine – now returns top‑5 & handles test results
# --------------------------------------------------------------

TOP_K = 5   # <-- NEW: how many diseases to show

def natural_debate(state):
    beliefs = state["current_beliefs"]["diagnoses"]
    if not beliefs:
        return {"action": "ask", "question": "Please describe your symptoms.", "rationale": "No priors yet."}

    # sort for top‑k
    sorted_beliefs = sorted(beliefs, key=lambda d: d["prob"], reverse=True)
    top = sorted_beliefs[0]
    conf = top["prob"]

    # HIGH confidence → final diagnosis
    if conf >= 0.80:
        return {"action": "diagnose", "diag": top, "top5": sorted_beliefs[:TOP_K]}

    # MEDIUM confidence → suggest a test
    if 0.60 <= conf < 0.80:
        test_msg = recommend_test(top["name"])
        return {"action": "suggest_test", "diag": top, "test": test_msg,
                "top5": sorted_beliefs[:TOP_K]}

    # LOW confidence → ask a clarifying question
    question = generate_dynamic_question(top["name"])
    return {"action": "ask", "question": question,
            "rationale": f"Helps confirm {top['name']}.",
            "top5": sorted_beliefs[:TOP_K]}

# --------------------------------------------------------------
# Helper: incorporate test result into belief update
# --------------------------------------------------------------

def incorporate_test_result(state, test_desc: str, result_text: str):
    """Very simple rule‑based boost / penalty based on test description."""
    result_lower = result_text.lower()
    boost_diseases = []
    penalise_diseases = []

    # COVID
    if "covid" in test_desc.lower():
        if any(pos in result_lower for pos in ["positive", "detected", "reactive"]):
            boost_diseases.append("COVID-19")
        else:
            penalise_diseases.append("COVID-19")

    # Strep
    if "strep" in test_desc.lower() or "throat swab" in test_desc.lower():
        if any(pos in result_lower for pos in ["positive", "streptococcus"]):
            boost_diseases.append("Strep Throat")
        else:
            penalise_diseases.append("Strep Throat")

    # Flu
    if "flu" in test_desc.lower() or "influenza" in test_desc.lower():
        if any(pos in result_lower for pos in ["positive", "influenza a", "influenza b"]):
            boost_diseases.append("Influenza (Flu)")
        else:
            penalise_diseases.append("Influenza (Flu)")

    # Generic fallback
    for d in state["current_beliefs"]["diagnoses"]:
        name = d["name"]
        if name in boost_diseases:
            d["prob"] *= 3.0
        elif name in penalise_diseases:
            d["prob"] *= 0.1

    # renormalise
    total = sum(d["prob"] for d in state["current_beliefs"]["diagnoses"]) or 1.0
    for d in state["current_beliefs"]["diagnoses"]:
        d["prob"] /= total

    return boost_diseases, penalise_diseases

# --------------------------------------------------------------
# Orchestrator – now prints thinking + top‑5 + test handling
# --------------------------------------------------------------

def run_orchestrator(state, user_input):
    thinking = []                     # collect step‑by‑step reasoning
    state["thinking_lines"] = []      # reset per turn

    # ------------------------------------------------------------------
    # 1. Initialise priors if empty
    # ------------------------------------------------------------------
    if not state["current_beliefs"]["diagnoses"]:
        state["current_beliefs"]["diagnoses"] = [{"name": k, "prob": v} for k, v in DEFAULT_PRIORS.items()]
        thinking.append("Initialised default priors.")

    # ------------------------------------------------------------------
    # 2. Tokenise user input
    # ------------------------------------------------------------------
    state["user_entities"].extend([w.lower() for w in user_input.split() if w])
    thinking.append(f"User said: \"{user_input}\"")

    # ------------------------------------------------------------------
    # 3. Retrieve external evidence
    # ------------------------------------------------------------------
    evidence = evidence_retriever(state)
    thinking.append(f"Retrieved {len(evidence)} evidence snippet(s).")

    # ------------------------------------------------------------------
    # 4. Expand / prune belief set
    # ------------------------------------------------------------------
    added, dropped = expand_beliefs(state, user_input)
    if added:   thinking.append(f"Added: {', '.join(added)}")
    if dropped: thinking.append(f"Dropped: {', '.join(dropped)}")

    # ------------------------------------------------------------------
    # 5. Bayesian update (symptoms + evidence)
    # ------------------------------------------------------------------
    updated, reasoning = simple_bayesian_update(state, user_input, evidence)
    thinking.extend(reasoning)

    # ------------------------------------------------------------------
    # 6. Decision engine
    # ------------------------------------------------------------------
    decision = natural_debate(state)
    top5 = decision.get("top5", [])

    # ------------------------------------------------------------------
    # 7. Build output
    # ------------------------------------------------------------------
    lines = []
    lines.append("**Thinking:**")
    lines.extend([f" • {t}" for t in thinking])

    lines.append("\n**Evidence used:**")
    for e in evidence:
        lines.append(f" - {e['source']}: {e['text'][:120]}...")

    lines.append("\n**Top 5 possible diagnoses:**")
    for d in top5:
        lines.append(f" - **{d['name']}**: {d['prob']*100:5.1f}%")

    # ------------------------------------------------------------------
    # 8. Action handling
    # ------------------------------------------------------------------
    if decision["action"] == "diagnose":
        lines.append("\n**Final diagnosis (high confidence):**")
        lines.append(f"→ **{decision['diag']['name']}** ({decision['diag']['prob']*100:.1f}%)")
        lines.append("Please consult a clinician for confirmation and treatment.")
        state["pending_test"] = None
        return {"message": "\n".join(lines), "done": True}

    if decision["action"] == "suggest_test":
        lines.append("\n**Suggested test:**")
        lines.append(f"{decision['test']}")
        lines.append("Reasoning: Confidence moderate – a confirmatory test will resolve uncertainty.")
        state["pending_test"] = decision["test"]
        return {"message": "\n".join(lines), "done": False, "await_test": True}

    # default: ask a question
    lines.append("\n**Next question:**")
    lines.append(decision["question"])
    lines.append(decision["rationale"])
    return {"message": "\n".join(lines), "done": False, "await_test": False}

# --------------------------------------------------------------
# Console loop – now also handles test‑result input
# --------------------------------------------------------------

def run_console():
    print("=== MiniDxO – Adaptive Diagnostic Assistant ===")
    state = init_state()

    # Demographics
    age = input("Doctor: What is your age?\nYou: ").strip()
    gender = input("Doctor: What is your gender? (M/F/Other)\nYou: ").strip()
    state["demographics"] = {"age": age, "gender": gender}
    print("\nDoctor: Describe your main symptoms (e.g., 'fever, cough').\n")

    awaiting_test_result = False

    while True:
        prompt = "\nYou: " if not awaiting_test_result else "\nYou (test result): "
        user = input(prompt).strip()

        if user.lower() in {"exit", "quit", "bye"}:
            print("Doctor: Take care and seek medical advice if needed.")
            break

        # ------------------------------------------------------------------
        # TEST RESULT PATH
        # ------------------------------------------------------------------
        if awaiting_test_result:
            boost, penal = incorporate_test_result(state, state["pending_test"], user)
            print("\nDoctor: Test result processed.")
            if boost:   print(f"   Boosted: {', '.join(boost)}")
            if penal:   print(f"   Penalised: {', '.join(penal)}")
            awaiting_test_result = False
            state["pending_test"] = None
            # run a fresh orchestration with the updated beliefs
            res = run_orchestrator(state, "")   # empty string = no new symptoms
            print("\nDoctor:", res["message"], "\n")
            if res.get("await_test"):
                awaiting_test_result = True
            if res["done"]:
                break
            continue

        # ------------------------------------------------------------------
        # NORMAL SYMPTOM PATH
        # ------------------------------------------------------------------
        res = run_orchestrator(state, user)
        print("\nDoctor:", res["message"], "\n")

        if res.get("await_test"):
            awaiting_test_result = True

        if res["done"]:
            break

if __name__ == "__main__":
    run_console()