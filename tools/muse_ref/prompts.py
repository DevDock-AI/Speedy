# self-written test requests, three kinds
def T(name,desc,**p): return {'type':'function','function':{'name':name,'description':desc,'parameters':{'type':'object','properties':{k:{'type':'string','description':v} for k,v in p.items()},'required':list(p)}}}
TOOLS=[T('read_file','Read a text file',path='path of the file'),T('edit_file','Replace text in a file',path='path',old='text to replace',new='new text'),T('run','Run a shell command and return its output',command='the command'),T('search','Search the project for a pattern',pattern='regular expression',path='folder')]
u=lambda s:[{'role':'user','content':s}]
def call(n,i,**a): return {'id':i,'type':'function','function':{'name':n,'arguments':a}}
PY='''import time

class RateLimiter:
    def __init__(self, limit, window):
        self.limit = limit
        self.window = window
        self.hits = {}

    def allow(self, key):
        now = time.time()
        hits = self.hits.get(key, [])
        hits = [t for t in hits if now - t > self.window]
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        self.hits[key] = hits
        return True
'''
AG='You are a coding agent working in /work/shop. Use the tools. Make small, correct changes and run the tests.'
P=[('code','c1',u('Write a Python class LRUCache with get and put in O(1) without using OrderedDict, with a short test.'),None),
('code','c2',u('Find the bug in this code and give the corrected class:\n\n```python\n'+PY+'```'),None),
('code','c3',u('Write a TypeScript function `parseDuration(s: string): number` that turns strings like "1h30m", "45s" or "2d" into milliseconds and throws on invalid input. Add five test cases.'),None),
('code','c4',u('Write a C++17 function that merges overlapping intervals given as std::vector<std::pair<int,int>>. Explain the running time in one sentence.'),None),
('tool','t1',[{'role':'system','content':AG},*u('The tests for the rate limiter fail. Please find out why and fix it.')],TOOLS),
('tool','t2',[{'role':'system','content':AG},*u('The tests for the rate limiter fail. Please find out why and fix it.'),{'role':'assistant','reasoning_content':'Let me look for the limiter first.','tool_calls':[call('search','a1',pattern='class RateLimiter',path='/work/shop')]},{'role':'tool','tool_call_id':'a1','content':'/work/shop/limits.py:3:class RateLimiter:'},{'role':'assistant','tool_calls':[call('read_file','a2',path='/work/shop/limits.py')]},{'role':'tool','tool_call_id':'a2','content':PY}],TOOLS),
('tool','t3',[{'role':'system','content':AG},*u('Rename the function get_total to order_total everywhere and run the tests.'),{'role':'assistant','tool_calls':[call('search','b1',pattern='get_total',path='/work/shop')]},{'role':'tool','tool_call_id':'b1','content':'/work/shop/orders.py:12:def get_total(items):\n/work/shop/orders.py:31:    return {"total": get_total(order.items)}\n/work/shop/tests/test_orders.py:4:from orders import get_total\n/work/shop/tests/test_orders.py:9:    assert get_total([(2, 5)]) == 10'}],TOOLS),
('tool','t4',[{'role':'system','content':AG},*u('Add a --json flag to report.py that prints the result as JSON. Read the file first.'),{'role':'assistant','tool_calls':[call('read_file','d1',path='/work/shop/report.py')]},{'role':'tool','tool_call_id':'d1','content':'import argparse\nfrom orders import load, order_total\n\ndef main():\n    ap = argparse.ArgumentParser()\n    ap.add_argument("file")\n    args = ap.parse_args()\n    rows = load(args.file)\n    total = sum(order_total(r) for r in rows)\n    print(f"{len(rows)} orders, total {total:.2f}")\n\nif __name__ == "__main__":\n    main()\n'}],TOOLS),
('prose','p1',u('Explain to a hobby gardener why tomato leaves curl and what to do about it. About 250 words.'),None),
('prose','p2',u('Write the opening scene of a short story about a lighthouse keeper who receives a letter addressed to someone who died a century ago.'),None),
('prose','p3',u('Summarise the causes of the First World War for a school class in three paragraphs.'),None),
('prose','p4',u('Write a friendly e-mail to my neighbours announcing a street party on Saturday 14 June, with what to bring and a note about noise.'),None)]
Q=[('What is 17 * 23? Answer with the number only.','391'),('What is the capital of Australia? One word.','Canberra'),('Which planet is the largest in the solar system? One word.','Jupiter'),('Write the word "stream" backwards.','maerts'),('A train leaves at 14:35 and arrives at 17:10. How many minutes is the trip? Number only.','155'),('What does this print? print(sum(i*i for i in range(5)))','30'),('Who wrote Faust? Surname only.','Goethe'),('Translate "good morning" to French.','onjour')]
