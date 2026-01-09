# ==========================================
# demo.py
# Run 2 answerable + 1 unanswerable query
# ==========================================

import requests, json, time

URL = "http://127.0.0.1:8000/answer"

queries = [
    "What is GEA goal for waste management and water management?",
    #"describe waste management and water management at GEA? ",
    "What is energy efficiency?",
    #"what is energy efficiency?",                    
    #"At BASF what is energy efficiency?",
    #"what is greenhouse gas emission plan at GEA and BASF?",     
    "Where is the capital of Germany?",                        # should trigger refusal
    #"What is energy supply at BASF?",
    #"How many employees does BASF have?",
    #"How many employees does BASF have in Europe?",           # should trigger refusal
    #"In Europe, how many employees does BASF have?"           # should trigger refusal
    #"What is GEA plan for 2040?",
    #"What is GEA measures for water management?",
    #"How many machines are connected to GEA cloud?",
    
]

for q in queries:
    print(f"\n Question: {q}")
    payload = {"question": q, "k": 4}
    start = time.time()
    r = requests.post(URL, json=payload)
    result = r.json()
    print(json.dumps(result, indent=2))
    print(f"  Round-trip latency: {round((time.time()-start)*1000,1)} ms")
