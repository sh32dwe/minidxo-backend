# ==============================================================
# MiniDxO – Dynamic Diagnostic Assistant (Claude-Powered + Explainable)
# ==============================================================

import os
import json
import requests
from anthropic import Anthropic, HUMAN_PROMPT, AI_PROMPT

# --------------------------------------------------------------
# Claude client (lazy init)
# --------------------------------------------------------------
def get_claude_client():
    api_key = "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"
    if not api_key:
        raise RuntimeError("Set ANTHROPIC_API_KEY in your environment to use Claude.")
    return Anthropic(api_key=api_key)

# --------------------------------------------------------------
# PubMed retrieval
# --------------------------------------------------------------
def pubmed_search(query, api_key="282d63d4068e2d4d4866a0f9357c3101a008", max_results=5):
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
        "pending_test": None,
        "thinking_lines": []
    }

# --------------------------------------------------------------
# Knowledge bases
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
# Evidence retriever
# --------------------------------------------------------------
def evidence_retriever(state, k=3):
    query = " ".join(state["user_entities"])
    snippets = pubmed_search(query, state["api_key"], max_results=k)
    if not snippets:
        snippets = [{"text": f"Recent discussions mention {query} as common symptoms.", "source": "Fallback"}]
    return snippets

# --------------------------------------------------------------
# Belief expansion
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
# Bayesian update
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

        for kw in kws:
            if kw in text:
                mod *= 1.6
                matched.append(kw)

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
# Rule-based question fallback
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

# --------------------------------------------------------------
# Claude-powered question generation
# --------------------------------------------------------------
def llm_generate_question(diag_name: str, symptom_history: str) -> str:
    client = get_claude_client()
    prompt = f"""{HUMAN_PROMPT}You are a concise medical assistant.
The patient has reported these symptoms so far: {symptom_history}.

The current most likely diagnosis is **{diag_name}**.

Ask **exactly one** short, clear yes/no or short-answer question to help confirm or rule out this diagnosis.
Do NOT explain. Just ask the question.{AI_PROMPT}"""

    try:
        resp = client.completions.create(
            model="claude-sonnet-4-20250514",
            max_tokens=40,
            temperature=0.3,
            prompt=prompt
        )
        q = resp.completion.strip()
        if q and q[-1] not in "?.":
            q += "?"
        return q
    except Exception as e:
        return generate_dynamic_question(diag_name)

# --------------------------------------------------------------
# Test recommendation
# --------------------------------------------------------------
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
# Decision engine (with top-5, test, and Claude questions)
# --------------------------------------------------------------
TOP_K = 5

def natural_debate(state):
    beliefs = state["current_beliefs"]["diagnoses"]
    if not beliefs:
        return {"action": "ask", "question": "Please describe your symptoms in more detail.", "rationale": "No priors yet.", "top5": []}

    sorted_beliefs = sorted(beliefs, key=lambda d: d["prob"], reverse=True)
    top = sorted_beliefs[0]
    conf = top["prob"]

    if conf >= 0.80:
        return {"action": "diagnose", "diag": top, "top5": sorted_beliefs[:TOP_K]}

    if 0.60 <= conf < 0.80:
        test_msg = recommend_test(top["name"])
        return {"action": "suggest_test", "diag": top, "test": test_msg, "top5": sorted_beliefs[:TOP_K]}

    symptom_str = " ".join(state["user_entities"])

    for cand in sorted_beliefs:
        q = llm_generate_question(cand["name"], symptom_str)
        if q not in state["asked_questions"]:
            state["asked_questions"].add(q)
            state["num_questions"] += 1
            return {"action": "ask", "question": q, "rationale": f"Helps confirm {cand['name']}.", "top5": sorted_beliefs[:TOP_K]}

    fallback = "Are there any other symptoms you haven’t mentioned yet?"
    state["asked_questions"].add(fallback)
    state["num_questions"] += 1
    return {"action": "ask", "question": fallback, "rationale": "Gathering any remaining information.", "top5": sorted_beliefs[:TOP_K]}

# --------------------------------------------------------------
# Test result processing
# --------------------------------------------------------------
def incorporate_test_result(state, test_desc: str, result_text: str):
    result_lower = result_text.lower()
    boost, penalise = [], []

    if "covid" in test_desc.lower():
        if any(p in result_lower for p in ["positive", "detected", "reactive"]):
            boost.append("COVID-19")
        else:
            penalise.append("COVID-19")
    if "strep" in test_desc.lower() or "throat swab" in test_desc.lower():
        if any(p in result_lower for p in ["positive", "streptococcus"]):
            boost.append("Strep Throat")
        else:
            penalise.append("Strep Throat")
    if "flu" in test_desc.lower() or "influenza" in test_desc.lower():
        if any(p in result_lower for p in ["positive", "influenza a", "influenza b"]):
            boost.append("Influenza (Flu)")
        else:
            penalise.append("Influenza (Flu)")

    for d in state["current_beliefs"]["diagnoses"]:
        name = d["name"]
        if name in boost:
            d["prob"] *= 3.0
        elif name in penalise:
            d["prob"] *= 0.1

    total = sum(d["prob"] for d in state["current_beliefs"]["diagnoses"]) or 1.0
    for d in state["current_beliefs"]["diagnoses"]:
        d["prob"] /= total

    return boost, penalise

# --------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------
def run_orchestrator(state, user_input):
    thinking = []
    state["thinking_lines"] = []

    if not state["current_beliefs"]["diagnoses"]:
        state["current_beliefs"]["diagnoses"] = [{"name": k, "prob": v} for k, v in DEFAULT_PRIORS.items()]
        thinking.append("Initialised default priors.")

    new_tokens = [w.lower() for w in user_input.split() if w]
    state["user_entities"].extend(new_tokens)
    thinking.append(f"User said: \"{user_input}\"")

    evidence = evidence_retriever(state)
    thinking.append(f"Retrieved {len(evidence)} evidence snippet(s).")

    added, dropped = expand_beliefs(state, user_input)
    if added:   thinking.append(f"Added: {', '.join(added)}")
    if dropped: thinking.append(f"Dropped: {', '.join(dropped)}")

    updated, reasoning = simple_bayesian_update(state, user_input, evidence)
    thinking.extend(reasoning)

    decision = natural_debate(state)
    top5 = decision.get("top5", [])

    lines = ["**Thinking:**"]
    lines.extend([f" • {t}" for t in thinking])

    lines.append("\n**Evidence used:**")
    for e in evidence:
        lines.append(f" - {e['source']}: {e['text'][:120]}...")

    lines.append("\n**Top 5 possible diagnoses:**")
    for d in top5:
        lines.append(f" - **{d['name']}**: {d['prob']*100:5.1f}%")

    if decision["action"] == "diagnose":
        lines.append("\n**Final diagnosis (high confidence):**")
        lines.append(f"→ **{decision['diag']['name']}** ({decision['diag']['prob']*100:.1f}%)")
        lines.append("Please consult a clinician for confirmation and treatment.")
        state["pending_test"] = None
        return {"message": "\n".join(lines), "done": True}

    if decision["action"] == "suggest_test":
        lines.append("\n**Suggested test:**")
        lines.append(decision["test"])
        lines.append("Reasoning: Confidence moderate – a confirmatory test will resolve uncertainty.")
        state["pending_test"] = decision["test"]
        return {"message": "\n".join(lines), "done": False, "await_test": True}

    lines.append("\n**Next question:**")
    lines.append(decision["question"])
    lines.append(decision["rationale"])
    return {"message": "\n".join(lines), "done": False, "await_test": False}

# --------------------------------------------------------------
# Console loop
# --------------------------------------------------------------
def run_console():
    print("=== MiniDxO – Adaptive Diagnostic Assistant (Claude-Powered) ===")
    state = init_state()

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

        if awaiting_test_result:
            boost, penal = incorporate_test_result(state, state["pending_test"], user)
            print("\nDoctor: Test result processed.")
            if boost:   print(f"   Boosted: {', '.join(boost)}")
            if penal:   print(f"   Penalised: {', '.join(penal)}")
            awaiting_test_result = False
            state["pending_test"] = None
            res = run_orchestrator(state, "")
            print("\nDoctor:", res["message"], "\n")
            if res.get("await_test"):
                awaiting_test_result = True
            if res["done"]:
                break
            continue

        res = run_orchestrator(state, user)
        print("\nDoctor:", res["message"], "\n")

        if res.get("await_test"):
            awaiting_test_result = True

        if res["done"]:
            break

if __name__ == "__main__":
    run_console()