import json
from rag import RAG

data = json.load(open("eval.json"))
K = 4
print(f"{'chunk':>6} {'overlap':>8} {'hit@'+str(K):>7} {'MRR':>6}")
for size, overlap in [(200, 40), (500, 100), (800, 150)]:
    rag = RAG("docs", size, overlap)
    hits_n, rr = 0, 0.0
    for item in data:
        res = rag.retrieve(item["question"], K)
        rank = next((i + 1 for i, (txt, _, _) in enumerate(res)
                     if item["keyword"].lower() in txt.lower()), None)
        if rank:
            hits_n += 1
            rr += 1 / rank
    print(f"{size:>6} {overlap:>8} {hits_n/len(data):>7.2f} {rr/len(data):>6.2f}")
