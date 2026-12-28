"""Optional loopback server. Only the built app and prediction endpoint are served."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse,parse_qs
import numpy as np
from .domain import mesh, SECONDS
from .export import load,predict


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/","/index.html"):
            body = self.server.html
            kind = "text/html; charset=utf-8"
        elif url.path == "/api/field":
            try:
                t = float(parse_qs(url.query)["seconds"][0])
                if not 0<=t<=SECONDS:
                    raise ValueError
            except (KeyError,ValueError):
                return self.send_error(400,"Expected seconds in [0,20]")
            v = predict(self.server.net,self.server.xyz,t)
            body = json.dumps(np.rint(v*10).astype(int).tolist()).encode()
            kind = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    with ThreadingHTTPServer(("127.0.0.1",8765),Handler) as server:
        server.html = Path("frontend/dist/index.html").read_bytes()
        server.xyz = mesh()[0]
        server.net = load()
        print("Open http://127.0.0.1:8765",flush=True)
        server.serve_forever()


if __name__=="__main__":
    main()
