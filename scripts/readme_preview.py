"""Loopback-only fixture for capturing the real Streamlit interface."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


SOURCE = {
    "kind": "static",
    "label": "야구 규칙 5.09(a)(5) · 시연용 근거",
    "confidence": "예시",
}
ANSWER = """**인필드 플라이**는 타자가 친 뜬공을 내야수가 보통의 수비로 잡을 수 있을 때 적용되는 규칙입니다.

- **상황**: 2아웃 전이며 1·2루 또는 만루에 주자가 있습니다.
- **판정**: 심판이 인필드 플라이를 선언하면 타자는 아웃입니다.
- **이유**: 수비가 공을 일부러 떨어뜨려 여러 주자를 한 번에 아웃시키는 일을 막습니다.

예를 들어 무사 1·2루에서 유격수 쪽 평범한 뜬공이 나왔다면, 야수가 공을 놓쳐도 선언이 유효한 경우 타자가 아웃입니다."""


class PreviewHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/readyz":
            body = json.dumps({
                "status": "ready", "document": {"chunks": 1},
                "chat_model": "합성 응답", "prompt_sha": "README 시연", "web_search": "off",
            }).encode()
            self.respond(body, "application/json")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/chat/stream":
            self.send_error(404)
            return
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        events = [
            ("route", {"kind": "규칙 설명", "by": "시연"}),
            ("sources", {"sources": [SOURCE]}),
            ("token", {"text": ANSWER}),
            ("final", {"answer": ANSWER, "status": "answered", "freshness": "static", "sources": [SOURCE]}),
            ("done", {}),
        ]
        body = "".join(f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n" for event, data in events)
        self.respond(body.encode(), "text/event-stream; charset=utf-8")

    def respond(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8000), PreviewHandler) as server:
        server.serve_forever()
