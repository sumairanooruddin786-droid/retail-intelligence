"""Manager + Data Analyst, Classification, Knowledge, Recommendation agents."""
import os, re
from .core import analyze
from .rag import Store

DATA, STORE = analyze(), Store()
money = lambda v: f"PKR {v:,.0f}"

def llm(question, context):
    key = os.getenv("GROQ_API_KEY")
    if not key: return None
    try:
        from groq import Groq
        r = Groq(api_key=key).chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), temperature=0.1,
            messages=[{"role": "system", "content": "Answer only from the context. Cite sources as [file]. State conditions. If the context is insufficient, say so. Reply in the user's language."},
                      {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}])
        return r.choices[0].message.content
    except Exception:
        return None

def analyst(q):
    p, s = DATA["products"], DATA["summary"]
    if "month" in q or "trend" in q:
        return "Monthly net revenue:\n" + "\n".join(f"{m}: {money(v)}" for m, v in DATA["monthly"].items())
    if "city" in q or "cities" in q:
        return "Revenue by city:\n" + "\n".join(f"{c}: {money(v)}" for c, v in DATA["cities"].items())
    if "unit" in q:
        x = max(p, key=lambda x: x["units"]); return f"{x['product_name']} sold the most units ({x['units']:,})."
    top = p[0]
    return (f"{top['product_name']} generated the highest revenue: {money(top['revenue'])}.\n"
            f"Total net revenue {money(s['net'])} after {money(s['discount'])} in discounts (completed orders only).")

def classifier(q):
    d = sorted(DATA["products"], key=lambda x: -x["defects"])
    rate = max(DATA["products"], key=lambda x: x["defect_rate"])
    return (f"Most defect complaints: {d[0]['product_name']} ({d[0]['defects']:.0f}).\n"
            f"Highest defect rate: {rate['product_name']} ({rate['defect_rate']}% of non-cancelled orders).\n"
            "Review categories: " + ", ".join(f"{k} {v}" for k, v in DATA["categories"].items()))

def knowledge(q):
    hits = STORE.search(q)
    if not hits:
        return "The company documents do not contain enough information to answer this. Please check with the support team.", []
    days = re.search(r"(\d+|five|six|ten|three)\s*days?", q)
    note = ""
    if days and re.search(r"defect|replace|broken|faulty", q):
        n = {"three": 3, "five": 5, "six": 6, "ten": 10}.get(days[1]) or int(days[1])
        result = ("qualifies for replacement if it is a confirmed manufacturing defect" if n <= 7
                  else "does not qualify for replacement, but may qualify for repair during warranty")
        note = f"Reported on day {n}: the product {result}. Accidental damage is excluded. [Warranty_Policy.txt]"
        hits = [c for c in STORE.items if c["source"] == "Warranty_Policy.txt"]
    context = "\n".join(f"[{c['source']}] {c['text']}" for c in hits)
    return llm(q, context) or (note + "\n" if note else "") + context, hits

def recommender(q):
    p = DATA["products"]
    worst = sorted(p, key=lambda x: -x["defect_rate"])[:3]
    lines = ["Investigate first (ranked by defect rate):"]
    lines += [f"{i}. {x['product_name']}: {x['defect_rate']}% rate, {x['defects']:.0f} complaints, {money(x['revenue'])} revenue" for i, x in enumerate(worst, 1)]
    lines += ["\nRecommended actions:",
      "Inspect these batches; offer replacement within 7 days, repair afterwards. [Warranty_Policy.txt]",
      "Escalate delayed orders to the courier team and fix tracking updates. [Delivery_Policy.txt]",
      "Check order contents before dispatch; ask for order ID and photos within 48 hours. [Order_Fulfillment.txt]",
      "Audit duplicate charges and refunds against the 5-7 business day limit. [Billing_Policy.txt]"]
    cited = [c for c in STORE.items if c["source"] in ("Warranty_Policy.txt", "Delivery_Policy.txt", "Order_Fulfillment.txt", "Billing_Policy.txt")]
    return "\n".join(lines), cited

def manager(query):
    q = query.lower()
    has = lambda pattern: re.search(pattern, q)
    sources, trace = [], ["Manager"]
    if has(r"recommend|improve|investigate|priorit|should management"):
        trace += ["Data Analyst", "Classification", "Knowledge", "Recommendation"]
        text, sources = recommender(q)
        answer = analyst("") + "\n\n" + classifier(q) + "\n\n" + text
    elif has(r"complain|review|defect rate|most defect|categor"):
        trace.append("Classification"); answer = classifier(q)
    elif has(r"revenue|sales|sold|units|trend|top.*product|best.selling"):
        trace.append("Data Analyst"); answer = analyst(q)
    else:
        trace.append("Knowledge"); answer, sources = knowledge(q)
    return {"answer": answer, "agents": trace, "sources": sources}
