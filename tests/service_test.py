"""Run against the local service; uploads test fixtures only."""
import json
import sys
import time
import urllib.request
from pipeline_test import fixture

base=sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:4175'
def request(path, data=None):
    req=urllib.request.Request(base+'/api/'+path, data=json.dumps(data).encode() if data else None,
                               headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.load(response)
assert request('health')['ready']
job=request('jobs',{'tables':fixture()})['id']
for _ in range(120):
    state=request('jobs/'+job)
    if state['stage']=='error':
        raise RuntimeError(state['error'])
    if state['stage']=='done':
        break
    time.sleep(1)
else:
    raise TimeoutError('Model job did not complete')
result=request('jobs/'+job+'/result')
assert len(result['predictions'])==27
assert result['audit']['lstm_epochs']==20
print('PASS: HTTP upload, asynchronous job status, actual three-model execution and result retrieval')
