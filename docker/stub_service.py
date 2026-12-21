"""A stand-in for the chat service that the judge and the paraphrase attack call.

docker/check_experiments.sh starts it, so that those experiments can be tried without a key and
without paying. It answers OpenAI-style "chat/completions" requests on 127.0.0.1:
- a paraphrase request (its system message names a "text rewriter") gets the text back in upper case;
- a judge request gets a short answer that ends in [[A]];
- the share of requests given in STUB_FAIL (0 to 1) is refused instead, chosen by the request's
  text, so that a repeated request is refused again.

    STUB_FAIL=0.5 python docker/stub_service.py 8765
"""
import hashlib
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FAIL = float(os.environ.get("STUB_FAIL", "0"))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        messages = body.get("messages", [])
        text = messages[-1]["content"] if messages else ""
        system = messages[0]["content"] if messages else ""
        refuse = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % 1000 < FAIL * 1000
        if refuse:
            status, payload = 400, {"error": {"message": "stub: refused on purpose", "type": "invalid_request_error"}}
        else:
            content = text.upper() if "text rewriter" in system else "The first reads more naturally. [[A]]"
            status, payload = 200, {
                "id": "stub", "object": "chat.completion", "created": 0, "model": body.get("model", "stub"),
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
