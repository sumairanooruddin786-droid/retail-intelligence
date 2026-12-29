"""Data cleaning, metrics, review classification, charts."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent.parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
KEYWORDS = {
 "Product Defect": ["crack", "broken", "switching off", "overheat", "stopped working", "defect", "faulty", "damaged"],
 "Billing": ["charged", "refund", "invoice", "discount was", "payment", "fee"],
 "Order Fulfillment": ["missing", "box was empty", "wrong product", "different colo", "incorrect item"],
 "Delivery": ["deliver", "courier", "parcel", "tracking", "late", "postponed"],
 "Positive Feedback": ["perfect", "great", "excellent", "satisfied", "purchase again", "good", "love"]}

def classify(text):
    t = str(text).lower()
    scores = {c: sum(k in t for k in ks) for c, ks in KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "Unclassified"

def load():
    raw = pd.read_csv(DATA / "orders.csv")
    orders = raw.drop_duplicates().copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"])
    orders = orders.merge(pd.read_csv(DATA / "products.csv"), on="product_id", how="left")
    orders["gross"] = orders.units * orders.price_pkr
    orders["net"] = orders.gross * (1 - orders.discount_pct / 100)
    reviews = pd.read_csv(DATA / "reviews.csv").drop_duplicates("review_id")
    reviews["category"] = reviews.review_text.map(classify)
    return raw, orders, reviews

def analyze():
    raw, orders, reviews = load()
    done = orders[orders.status == "Completed"]
    products = done.groupby("product_name").agg(units=("units", "sum"), revenue=("net", "sum"))
    r = reviews.merge(orders[["order_id", "product_name"]], on="order_id", how="left")
    products["orders"] = orders[orders.status != "Cancelled"].groupby("product_name").size()
    products["defects"] = r[r.category == "Product Defect"].groupby("product_name").size()
    products = products.fillna({"defects": 0})
    products["defect_rate"] = (100 * products.defects / products.orders).round(2)
    monthly = done.groupby(done.order_date.dt.strftime("%Y-%m")).net.sum().round()
    cats = reviews.category.value_counts()
    return {
     "summary": {"raw_rows": len(raw), "duplicates_removed": len(raw) - len(orders), "completed_orders": len(done),
                 "gross": round(done.gross.sum()), "discount": round((done.gross - done.net).sum()), "net": round(done.net.sum())},
     "products": products.round(2).sort_values("revenue", ascending=False).reset_index().to_dict("records"),
     "monthly": monthly.to_dict(), "categories": cats.to_dict(),
     "cities": done.groupby("city").net.sum().round().sort_values(ascending=False).to_dict()}

def export():
    OUT.mkdir(exist_ok=True)
    load()[2].to_csv(OUT / "classified_reviews.csv", index=False)
    a = analyze(); p = a["products"]
    charts = {
     "revenue_by_product": {x["product_name"]: x["revenue"] for x in p},
     "monthly_sales": a["monthly"], "complaint_categories": a["categories"], "revenue_by_city": a["cities"],
     "defect_rate": {x["product_name"]: x["defect_rate"] for x in sorted(p, key=lambda x: -x["defect_rate"])}}
    for name, d in charts.items():
        plt.figure(figsize=(9, 5))
        (plt.plot if name == "monthly_sales" else plt.bar)(list(d), list(d.values()), color="#0f5c5a")
        plt.title(name.replace("_", " ").title()); plt.xticks(rotation=40, ha="right")
        plt.ylabel("Percent" if name == "defect_rate" else "Reviews" if "complaint" in name else "PKR")
        plt.tight_layout(); plt.savefig(OUT / f"{name}.png", dpi=130); plt.close()
    return a

if __name__ == "__main__":
    print(export())
