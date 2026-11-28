"""Bounded loopback HTTP transport for approved sources and local image bytes."""
import argparse
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import secrets
import signal
import socketserver
import threading
import time
from urllib.parse import urlsplit
from dashboard.controller import Controller, ControlError

STATIC=Path(__file__).with_name('static')
ASSETS={'/':('index.html','text/html; charset=utf-8'),
        '/app.js':('app.js','text/javascript; charset=utf-8'),
        '/style.css':('style.css','text/css; charset=utf-8')}
FRAME=re.compile(r'^/api/frame/([0-9a-f]{32})/([1-9][0-9]{0,5})/(original\.png|heatmap\.png|overlay\.png|mask\.png|ground-truth\.png|error-map\.png|source-rgb\.png|map\.npy)$')
UPLOAD_LIMIT = 16 * 1024**2


class LocalServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads=False
    block_on_close=True
    request_queue_size=8
    allow_reuse_address=True

    def __init__(self, controller, categories, port=8765):
        self.controller=controller;self.categories=categories;self.token=secrets.token_hex(32)
        self.slots=threading.BoundedSemaphore(8)
        self.upload_slot = threading.Lock()
        self.assets={}
        for route,(name,mime) in ASSETS.items():
            path=STATIC/name
            if path.is_symlink() or not path.resolve().is_relative_to(STATIC.resolve()) or path.stat().st_size>131072:
                raise ValueError('Unsafe static asset')
            self.assets[route]=(path.read_bytes(),mime)
        super().__init__(('127.0.0.1',port),Handler)
        self.hosts={f'127.0.0.1:{self.server_port}',f'localhost:{self.server_port}'}
        self.origins={'http://'+x for x in self.hosts}

    def get_request(self):
        connection,address=super().get_request();connection.settimeout(3.);return connection,address

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            try:request.sendall(b'HTTP/1.0 503 Busy\r\nConnection: close\r\nContent-Length: 0\r\n\r\n')
            finally:self.shutdown_request(request)
            return
        try:super().process_request(request,client_address)
        except BaseException:self.slots.release();raise

    def process_request_thread(self, request, client_address):
        try:super().process_request_thread(request,client_address)
        finally:self.slots.release()

    def handle_error(self,request,client_address):
        # No request headers, session tokens or filesystem tracebacks in logs.
        print('HTTP connection ended with a transport error',flush=True)


class HeaderBudget:
    def __init__(self, stream):self.stream=stream;self.remaining=8192
    def readline(self, limit=-1):
        data=self.stream.readline(min(1025,self.remaining+1,limit if limit>=0 else 1025))
        self.remaining-=len(data)
        if len(data)>1024 or self.remaining<0:raise http.client.LineTooLong('local header budget')
        return data


class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.0'
    server_version='InspectionLocal/1'
    sys_version=''

    def log_message(self,*_):pass

    def parse_request(self):
        self.request_started = time.perf_counter()
        if len(self.raw_requestline)>2048:
            self.requestline='';self.request_version='HTTP/1.0';self.command=''
            self.send_error(414,'Request line too long');return False
        original=self.rfile
        try:
            self.rfile=HeaderBudget(original)
            valid=super().parse_request()
        finally:self.rfile=original
        if not valid:return False
        self.close_connection=True
        size=sum(len(k)+len(v)+4 for k,v in self.headers.items())
        if size>8192 or any(len(k)+len(v)>1024 for k,v in self.headers.items()):
            self.reply(431,{'error':'Header limit exceeded'});return False
        if (len(self.headers.get_all('Host',[]))!=1 or self.headers['Host'] not in self.server.hosts):
            self.reply(403,{'error':'Host must match the local dashboard endpoint'});return False
        if self.headers.get('Origin') is not None and self.headers['Origin'] not in self.server.origins:
            self.reply(403,{'error':'Origin rejected'});return False
        if self.headers.get('Sec-Fetch-Site') not in [None,'none','same-origin']:
            self.reply(403,{'error':'Cross-site requests are rejected'});return False
        if self.headers.get('Transfer-Encoding') is not None or len(self.headers.get_all('Content-Length',[]))>1:
            self.reply(400,{'error':'Ambiguous HTTP body framing'});return False
        if self.headers.get('Content-Length') is not None:
            value=self.headers['Content-Length']
            limit = UPLOAD_LIMIT if self.command == 'POST' and self.path == '/api/upload' else 4096
            if not re.fullmatch(r'[0-9]{1,8}',value) or int(value)>limit:
                self.reply(413,{'error':f'Body limit is {limit} bytes'});return False
        if self.command!='POST' and int(self.headers.get('Content-Length','0'))!=0:
            self.reply(400,{'error':'Unexpected request body'});return False
        target=urlsplit(self.path)
        if (len(self.path)>512 or not self.path.startswith('/') or target.scheme or target.netloc
                or target.query or target.fragment or '%' in self.path or '\\' in self.path
                or '..' in target.path.split('/')):
            self.reply(400,{'error':'Invalid local request target'});return False
        return True

    def reply(self, status, body, mime='application/json; charset=utf-8'):
        serialize_start = time.perf_counter()
        data=json.dumps(body,allow_nan=False,separators=(',',':')).encode() if isinstance(body,dict) else body
        serialized = time.perf_counter()
        self.send_response(status)
        self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)))
        self.send_header('Server-Timing', f'handler;dur={(serialize_start-self.request_started)*1000:.3f}, '
                                         f'json;dur={(serialized-serialize_start)*1000:.3f}')
        for name,value in {
            'Cache-Control':'no-store','Connection':'close','X-Content-Type-Options':'nosniff',
            'X-Frame-Options':'DENY','Referrer-Policy':'no-referrer','Cross-Origin-Resource-Policy':'same-origin',
            'Content-Security-Policy':"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
        }.items():self.send_header(name,value)
        self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError,TimeoutError):pass

    def do_GET(self):
        try:
            if self.path in self.server.assets:
                data,mime=self.server.assets[self.path];self.reply(200,data,mime)
            elif self.path=='/api/bootstrap':
                self.server.controller.touch()
                self.reply(200,{'token':self.server.token,'categories':self.server.categories,
                                'server_id':self.server.controller.server_id,
                                'project':getattr(self.server.controller.catalog,'project',None),
                                'upload_limit_bytes':UPLOAD_LIMIT})
            elif self.path=='/api/status':
                self.server.controller.touch();self.reply(200,self.server.controller.snapshot())
            elif match:=FRAME.fullmatch(self.path):
                sid,seq,name=match.groups();data=self.server.controller.asset(sid,int(seq),name)
                self.reply(200,data,'image/png' if name.endswith('.png') else 'application/octet-stream')
            elif self.path in ('/api/control','/api/upload'):self.reply(405,{'error':'Use POST for this endpoint'})
            else:self.reply(404,{'error':'Unknown local endpoint'})
        except ControlError as error:self.reply(error.status,{'error':str(error)})
        except Exception:self.reply(500,{'error':'Local request failed; inspect server terminal'})

    def do_POST(self):
        if self.path not in ('/api/control','/api/upload'):
            self.reply(405 if self.path in ['/api/status','/api/bootstrap',*ASSETS] else 404,{'error':'POST is only supported for controls'});return
        if self.headers.get('Origin') not in self.server.origins:
            self.reply(403,{'error':'Same-origin controls require an Origin header'});return
        token=self.headers.get('X-Session-Token','')
        if not token.isascii() or not hmac.compare_digest(token,self.server.token):
            self.reply(403,{'error':'Invalid local-session token; refresh the dashboard'});return
        upload = self.path == '/api/upload'
        content_type = 'application/octet-stream' if upload else 'application/json'
        if self.headers.get('Content-Type','').split(';')[0].strip() != content_type:
            self.reply(415,{'error':f'Endpoint requires {content_type}'});return
        if self.headers.get('Content-Length') is None:
            self.reply(411,{'error':'Content-Length required'});return
        if upload:
            self._upload(int(self.headers['Content-Length']))
            return
        try:
            raw=self.rfile.read(int(self.headers['Content-Length']))
            if len(raw)!=int(self.headers['Content-Length']):raise ValueError('Incomplete body')
            data=json.loads(raw,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
            self.reply(200,self.server.controller.command(data))
        except ControlError as error:self.reply(error.status,{'error':str(error)})
        except (ValueError,UnicodeError,RecursionError):self.reply(400,{'error':'Malformed JSON control body'})
        except TimeoutError:self.reply(408,{'error':'Request body timed out'})

    def _upload(self, length):
        sid = self.headers.get('X-Session-Id')
        category = self.headers.get('X-Category', '')
        diagnostics = self.headers.get('X-Quality-Diagnostics', '0')
        if ((sid != 'none' and not re.fullmatch(r'[0-9a-f]{32}', sid or ''))
                or category not in self.server.categories or diagnostics not in ('0', '1') or length < 1):
            self.reply(400, {'error': 'Invalid category, image length, diagnostics setting or session ID'})
            return
        if not self.server.upload_slot.acquire(blocking=False):
            self.reply(409, {'error': 'Another local image is being received'})
            return
        try:
            deadline = time.monotonic() + 10
            chunks = bytearray()
            while len(chunks) < length:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                self.connection.settimeout(min(3., remaining))
                chunk = self.rfile.read1(min(65536, length - len(chunks)))
                if not chunk:
                    raise ControlError('Incomplete image body', 400)
                chunks.extend(chunk)
            result = self.server.controller.upload(None if sid == 'none' else sid, category, chunks, diagnostics == '1')
            status = 200
        except ControlError as error:
            status, result = error.status, {'error': str(error)}
        except TimeoutError:
            status, result = 408, {'error': 'Image body timed out'}
        except (BrokenPipeError, ConnectionResetError):
            return
        finally:
            self.server.upload_slot.release()
        self.reply(status, result)

    def forbidden_method(self):self.reply(405,{'error':'Only GET and POST controls are supported'})
    do_HEAD=do_PUT=do_DELETE=do_PATCH=do_OPTIONS=do_TRACE=do_CONNECT=forbidden_method


def main():
    p=argparse.ArgumentParser(description='Local research dashboard; never binds a public interface')
    p.add_argument('--port',type=int,default=8765)
    args=p.parse_args()
    if not 1024<=args.port<=65535:p.error('port must be 1024..65535')
    from dashboard.catalog import Catalog
    controller=None;server=None
    try:
        catalog=Catalog();controller=Controller(catalog)
        server=LocalServer(controller,catalog.categories,args.port)
        signal.signal(signal.SIGTERM, stop_signal)
        print(f'Dashboard ready: http://127.0.0.1:{server.server_port}/ | Windows: http://localhost:{server.server_port}/',flush=True)
        print('Research demonstration — not a certified industrial inspection or safety system. Ctrl+C stops the server and releases the model.',flush=True)
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:print('Stopping dashboard; awaiting in-flight inference and resource release.',flush=True)
    except Exception as error:
        print(f'DASHBOARD ERROR: {type(error).__name__}: {error}',flush=True);return 1
    finally:
        try:
            if controller is not None:controller.close()
        finally:
            if server is not None:server.server_close()
    print('Dashboard stopped; inference worker joined.',flush=True)
    return 0


def stop_signal(_signum, _frame):
    raise KeyboardInterrupt
