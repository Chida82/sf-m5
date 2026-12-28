# The chat of the README: eight turns of 255 to 2,077 new tokens about the novel, answers of 64 tokens, greedy.
# From the root of this repository: python3 speed-bench/readme-20261228/chat.py [options for the server ...]
# For ds4: SERVER=<its folder>/ds4-server MODEL=<whole GGUF of Flash, see whole.py>
# Prints a hash of the texts, tokens/s up to the first token of every turn, and the mean tokens/s of the answers.
import hashlib, json, os, subprocess, sys, time, urllib.request
URL = 'http://127.0.0.1:8096/v1/'
MODEL = os.path.abspath(os.environ.get('MODEL', 'gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4-live.gguf'))
SERVER = os.path.abspath(os.environ.get('SERVER', 'sf-m5-server'))
text = open('speed-bench/promessi_sposi.txt').read()
server = subprocess.Popen([SERVER, '-m', MODEL, '--port', '8096', '--ctx', '32768', '--mtp', '--ssd-streaming',
                           '--ssd-streaming-cache-experts', '70GB'] + sys.argv[1:],
                          cwd=os.path.dirname(SERVER), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(90):
        try: urllib.request.urlopen(URL + 'models'); break
        except OSError: time.sleep(1)
    chat, at, turns, speeds, said = [], 0, [], [], ''
    for chars in (7600, 950, 1900, 3800) * 2:
        chat.append({'role': 'user', 'content': text[at:at + chars] + '\nReply in two sentences.'}); at += chars
        body = {'model': 'm', 'messages': chat, 'max_tokens': 64, 'temperature': 0, 'reasoning_effort': 'low',
                'stream': True, 'stream_options': {'include_usage': True}}
        request = urllib.request.Request(URL + 'chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        start, first, answer, thought, usage = time.time(), None, '', '', {}
        for line in urllib.request.urlopen(request, timeout=200):
            if not line.startswith(b'data: {'): continue
            event = json.loads(line[6:]); usage = event.get('usage') or usage
            for choice in event['choices']:
                a, b = choice['delta'].get('content') or '', choice['delta'].get('reasoning_content') or ''
                answer += a; thought += b
                if a or b: first = first or time.time()
        end = time.time(); new = usage['prompt_tokens'] - usage['prompt_tokens_details']['cached_tokens']
        chat.append({'role': 'assistant', 'content': answer, 'reasoning_content': thought}); said += thought + answer
        turns.append('%d:%.0f' % (new, new / (first - start))); speeds.append((usage['completion_tokens'] - 1) / (end - first))
    print(hashlib.md5(said.encode()).hexdigest()[:8], ' '.join(turns), '| answers %.1f' % (sum(speeds) / len(speeds)), flush=True)
finally:
    server.terminate(); server.wait()
