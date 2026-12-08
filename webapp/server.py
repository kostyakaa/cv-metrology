"""Local FastAPI application; start with python scripts/metrology.py."""
import argparse
import asyncio
from collections import deque
from contextlib import asynccontextmanager
import copy
import json
import multiprocessing as mp
import os
import queue
import secrets
import threading
import time
from urllib.parse import urlsplit
import webbrowser

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import ROOT
from . import data
from .worker import entry, ACTIONS, DIRECTIONS


class Settings(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    camera: str = '0'
    port: str = Field('COM4', min_length=1, max_length=100)
    profile: str = 'calib/calib_cam0_1920x1080_pinhole.json'
    frame_file: str = 'calib/table_frame.json'
    plane_file: str = 'calib/table_plane.json'
    head_z_mm: float | None = None
    feed: float = Field(1500, ge=1, le=3000)
    slow_feed: float = Field(300, ge=1, le=600)
    span_x: float = Field(283, gt=0, le=1000)
    span_y: float = Field(93, gt=0, le=1000)
    area_mm: list[float] | None = None
    area_margin: float = Field(7, ge=0, le=50)
    below: float = Field(18, ge=0, le=100)
    grid: int = Field(5, ge=3, le=15)
    baseline: float = Field(16, gt=0, le=100)
    capture_only: bool = False
    focus_z_span: float | None = Field(None, gt=0, le=50)
    focus_z_step: float = Field(.25, ge=.01, le=5)
    z_up_sign: int | None = None
    z_limits: list[float] | None = None
    z_feed: float = Field(30, ge=1, le=120)
    focus: int = Field(185, ge=0, le=1023)
    square_mm: float | None = Field(None, gt=0, le=100)

    @model_validator(mode='after')
    def dimensions(self):
        import math
        if self.grid % 2 == 0:
            raise ValueError('Сетка должна быть нечётной')
        for values in (self.area_mm, self.z_limits):
            if values is not None and (len(values) != 2 or not all(math.isfinite(v) for v in values)):
                raise ValueError('Нужны два конечных числа')
        if self.area_mm is not None and not all(1 <= v <= 1000 for v in self.area_mm):
            raise ValueError('Размер области: от 1 до 1000 мм')
        if self.z_limits is not None and self.z_limits[0] >= self.z_limits[1]:
            raise ValueError('Нижняя граница Z должна быть меньше верхней')
        if self.z_up_sign not in (None, -1, 1):
            raise ValueError('Направление подъёма Z: -1 или +1')
        return self


class Start(BaseModel):
    mode: str = 'hardware'
    settings: Settings = Field(default_factory=Settings)


class Command(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    action: str
    direction: str | None = None
    step: float | None = None
    id: str | None = None
    pixel: list[int] | None = None
    area: list[float] | None = None

    @model_validator(mode='after')
    def parameters(self):
        if self.action not in {*ACTIONS, 'jog', 'goto_mosaic', 'roi', 'measure',
                               'calibration_capture', 'calibration_grid', 'calibration_finish'}:
            raise ValueError('Неизвестная операция')
        if self.action == 'jog' and (self.direction not in DIRECTIONS or self.step not in (.1, 1., 10.)):
            raise ValueError('Неверный шаг или направление')
        if self.action in ('goto_mosaic', 'measure') and (self.pixel is None or len(self.pixel) != 2 or min(self.pixel) < 0):
            raise ValueError('Нужна точка изображения')
        if self.action == 'goto_mosaic' and not self.id:
            raise ValueError('Выберите мозаику')
        if self.action == 'roi' and (self.area is None or len(self.area) != 2 or not all(1 <= v <= 1000 for v in self.area)):
            raise ValueError('Область должна быть от 1 до 1000 мм')
        return self


class Job(BaseModel):
    action: str
    id: str
    settings: Settings = Field(default_factory=Settings)


class Answer(BaseModel):
    id: str
    value: str


class Controller:
    def __init__(self):
        self.ctx = mp.get_context('spawn')
        self.lock = threading.RLock()
        self.process = None
        self.owner = None
        self.heartbeat = 0.
        self.token = secrets.token_urlsafe(32)
        self.logs = deque(maxlen=500)
        self.sequence = 0
        self.jpeg = None
        self.frame_at = 0.
        self.state = dict(mode='offline', busy=None, prompt=None, telemetry={}, result=None,
                          error=None, progress=None, calibration=None, measurement=None, local_scan=None)
        self.closing = threading.Event()
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()

    def log(self, message, level='info'):
        self.sequence += 1
        self.logs.append(dict(seq=self.sequence, time=time.strftime('%H:%M:%S'), level=level, message=message))

    def start(self, mode, config, client):
        with self.lock:
            if self.process and self.process.is_alive():
                raise HTTPException(409, 'Уже запущена сессия или расчёт')
            if self.process:
                self.process.join(timeout=0)
            self.commands, self.answers = self.ctx.Queue(2), self.ctx.Queue(2)
            self.events, self.frames = self.ctx.Queue(), self.ctx.Queue(2)
            self.cancel, self.shutdown = self.ctx.Event(), self.ctx.Event()
            self.epoch = self.ctx.Value('i', 0)
            self.owner, self.heartbeat = client, time.monotonic()
            self.state.update(mode=mode, busy='starting', prompt=None, telemetry={}, error=None,
                              progress=None, calibration=None, measurement=None, local_scan=None)
            self.jpeg, self.frame_at = None, 0.
            self.process = self.ctx.Process(target=entry, args=(mode, config, self.commands, self.answers,
                                           self.events, self.frames, self.cancel, self.shutdown, self.epoch), daemon=False)
            self.process.start()
            self.log('Запуск: ' + mode)

    def require_owner(self, client):
        if not self.process or not self.process.is_alive() or self.owner != client:
            raise HTTPException(409, 'Управление доступно только вкладке, запустившей эту сессию')
        if self.shutdown.is_set():
            raise HTTPException(409, 'Сессия закрывается')

    def command(self, command, client):
        with self.lock:
            self.require_owner(client)
            if self.state['busy'] or self.state['prompt']:
                raise HTTPException(409, 'Дождитесь завершения текущей операции')
            if self.state['mode'] == 'calibration' and not command['action'].startswith('calibration_'):
                raise HTTPException(409, 'Активна калибровка камеры')
            if self.state['mode'] != 'calibration' and command['action'].startswith('calibration_'):
                raise HTTPException(409, 'Сначала запустите калибровку')
            if self.state['mode'] not in ('hardware', 'calibration'):
                raise HTTPException(409, 'Оборудование не подключено')
            self.state['busy'] = command['action']
            self.commands.put_nowait(dict(command, epoch=self.epoch.value))

    def stop(self, client, disconnect=False):
        with self.lock:
            self.require_owner(client)
            self.cancel.set()
            with self.epoch.get_lock():
                self.epoch.value += 1
            if self.state['mode'] == 'job':
                # Archive jobs own no hardware. A killed replay may leave a new
                # incomplete bench folder but never changes source captures.
                self.process.terminate()
                self.state.update(busy=None, prompt=None)
            if disconnect:
                self.shutdown.set()
            # A queued operation must never start after Stop.
            while True:
                try:
                    self.commands.get_nowait()
                except queue.Empty:
                    break
            self.log('Запрошено завершение сессии' if disconnect else 'Запрошена остановка')

    def _pump(self):
        while not self.closing.wait(.04):
            with self.lock:
                if not self.process:
                    continue
                if (self.state['mode'] in ('hardware', 'calibration') and self.process.is_alive()
                        and time.monotonic() - self.heartbeat > 10 and not self.shutdown.is_set()):
                    self.cancel.set()
                    self.shutdown.set()
                    self.log('Потеряна связь с вкладкой оператора: остановка и закрытие сессии', 'error')
                for _ in range(100):
                    try:
                        kind, value = self.events.get_nowait()
                    except queue.Empty:
                        break
                    if kind == 'log':
                        self.log(value)
                    elif kind == 'error':
                        self.state['error'] = value
                        self.log(value, 'error')
                    elif kind == 'ready':
                        self.state.update(mode=value, busy=None)
                    elif kind == 'closed':
                        self.state.update(mode='offline', busy=None, prompt=None, progress=None, telemetry={}, local_scan=None)
                        self.owner = None
                    else:
                        self.state[kind] = value
                while True:
                    try:
                        self.jpeg = self.frames.get_nowait()
                        self.frame_at = time.monotonic()
                    except queue.Empty:
                        break
                if not self.process.is_alive() and self.owner is not None:
                    self.log('Процесс завершён', 'error' if self.process.exitcode else 'info')
                    self.owner = None
                    self.state.update(mode='offline', busy=None, prompt=None, telemetry={}, local_scan=None)

    def snapshot(self, client):
        with self.lock:
            return dict(copy.deepcopy(self.state), owner=self.owner == client,
                        frame_age=None if not self.frame_at else time.monotonic() - self.frame_at,
                        logs=list(self.logs))

    def close(self):
        if self.process and self.process.is_alive():
            self.cancel.set()
            self.shutdown.set()
            self.process.join(timeout=12)
            # Never kill the owner while it may be stopping a physical jog.
        self.closing.set()
        self.pump.join(timeout=1)


def create_app(demo_only=False, controller=None):
    holder = {'controller': controller}
    @asynccontextmanager
    async def lifespan(app):
        holder['controller'] = holder['controller'] or Controller()
        yield
        holder['controller'].close()
    app = FastAPI(title='CV Metrology', lifespan=lifespan)
    def ctl():
        if holder['controller'] is None:
            raise HTTPException(503, 'Сервер запускается')
        return holder['controller']
    def client(request):
        value = request.headers.get('x-client-id', '')
        if len(value) < 16 or len(value) > 100:
            raise HTTPException(400, 'Нет идентификатора вкладки')
        return value

    @app.middleware('http')
    async def local_access(request, call_next):
        # Hardware is local-only, including DNS-rebinding protection.
        host = (request.url.hostname or '').lower()
        if not demo_only and host not in {'127.0.0.1', 'localhost', '::1', 'testserver'}:
            return JSONResponse({'detail': 'Оборудование доступно только через localhost'}, status_code=403)
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            origin = request.headers.get('origin')
            if origin and urlsplit(origin).netloc != request.headers.get('host'):
                return JSONResponse({'detail': 'Недопустимый источник запроса'}, status_code=403)
            if not secrets.compare_digest(request.headers.get('x-operator-key', ''), ctl().token):
                return JSONResponse({'detail': 'Обновите страницу оператора'}, status_code=403)
        response = await call_next(request)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'same-origin'
        response.headers['Content-Security-Policy'] = "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'"
        if request.url.path.startswith('/api/'):
            response.headers['Cache-Control'] = 'no-store'
        return response

    @app.exception_handler(ValueError)
    @app.exception_handler(FileNotFoundError)
    def data_error(request, exc):
        return JSONResponse({'detail': str(exc)}, status_code=400)

    @app.get('/api/bootstrap')
    def bootstrap():
        profiles = []
        for p in sorted((ROOT / 'calib').glob('calib*.json')):
            try:
                info = data.read_json(p)
                profiles.append(dict(id=data.relative(p), reliable=info.get('reliable', True), rms=info.get('rms'),
                                     mode=info.get('mode'), size=info.get('image_size'), machine=info.get('machine_check'),
                                     per_view_rms=info.get('per_view_rms'), model=info.get('model'), notes=info.get('notes')))
            except (ValueError, OSError):
                continue
        defaults = Settings(camera='UC60 Video' if sys_platform_windows() else '0').model_dump()
        from metrology import active_setup, read_config
        setup = active_setup()
        config = read_config(setup)
        optical_path = setup / config['optics']
        optical = data.read_json(optical_path)
        defaults.update(profile=data.relative(optical_path), frame_file=data.relative(setup/'table_frame.json'),
                        plane_file=data.relative(setup/'table_plane.json'), focus=int(optical['mode']['focus']),
                        camera=config['camera_name'] if sys_platform_windows() else '0',
                        port=config['port'], head_z_mm=config['head_z_mm'], area_mm=config['area_mm'],
                        area_margin=config['area_margin'], below=config['below'],
                        span_x=config['spans_mm'][0], span_y=config['spans_mm'][1])
        profiles.append(dict(id=data.relative(optical_path), reliable=optical.get('reliable', True),
                             rms=optical.get('rms'), mode=optical.get('mode'), size=optical.get('image_size'),
                             machine=optical.get('machine_check'), per_view_rms=optical.get('per_view_rms'),
                             model=optical.get('model'), notes=optical.get('notes')))
        saved = ROOT / 'calib' / 'web_settings.json'
        if saved.exists():
            try:
                defaults = Settings.model_validate(data.read_json(saved)).model_dump()
            except ValueError:
                pass
        return data.clean(dict(key=ctl().token, demo_only=demo_only, settings=defaults, profiles=profiles,
                               archive=data.catalog()))

    @app.get('/api/state')
    def state(request: Request):
        return ctl().snapshot(request.headers.get('x-client-id', ''))

    @app.post('/api/heartbeat')
    def heartbeat(request: Request):
        if ctl().owner == client(request):
            ctl().heartbeat = time.monotonic()
        return {'ok': True}

    @app.post('/api/start')
    def start(body: Start, request: Request):
        if demo_only:
            raise HTTPException(403, 'Этот запуск предназначен для просмотра архивов')
        if body.mode not in ('hardware', 'calibration'):
            raise ValueError('Неверный режим')
        data.resolve(body.settings.profile)
        ctl().start(body.mode, body.settings.model_dump(), client(request))
        return {'ok': True}

    @app.post('/api/command')
    def command(body: Command, request: Request):
        if body.id:
            data.resolve(body.id)
        ctl().command(body.model_dump(), client(request))
        return {'ok': True}

    @app.post('/api/answer')
    def answer(body: Answer, request: Request):
        with ctl().lock:
            ctl().require_owner(client(request))
            prompt = ctl().state.get('prompt')
            if not prompt or prompt['id'] != body.id:
                raise HTTPException(409, 'Подтверждение уже неактуально')
            choices = {'yes', 'no'} if prompt['kind'] == 'confirm' else {*DIRECTIONS, 'no'}
            if body.value not in choices:
                raise ValueError('Неверный ответ')
            ctl().answers.put_nowait(body.model_dump())
            ctl().state['prompt'] = None
        return {'ok': True}

    @app.post('/api/stop')
    def stop(request: Request, disconnect: bool = False):
        ctl().stop(client(request), disconnect)
        return {'ok': True}

    @app.post('/api/job')
    def job(body: Job, request: Request):
        if body.action not in ('analyze', 'area', 'rebuild', 'preflight'):
            raise ValueError('Неизвестный расчёт')
        path = data.resolve(body.id)
        expected = 'mosaic.json' if body.action == 'rebuild' else 'scan.json'
        if body.action != 'preflight' and not (path / expected).is_file():
            raise ValueError('Выберите исходный скан подходящего типа')
        ctl().start('job', dict(action=body.action, id=body.id, settings=body.settings.model_dump()), client(request))
        return {'ok': True}

    @app.post('/api/settings')
    def settings(body: Settings):
        with ctl().lock:
            if ctl().process and ctl().process.is_alive():
                raise HTTPException(409, 'Перед изменением настроек завершите сессию')
            data.resolve(body.profile)
            target = ROOT / 'calib' / 'web_settings.json'
            tmp = target.with_suffix('.tmp')
            tmp.write_text(json.dumps(body.model_dump(), ensure_ascii=False, indent=2), encoding='utf-8')
            tmp.replace(target)
        return {'ok': True}

    @app.get('/api/archive')
    def archive():
        return data.catalog()

    @app.get('/api/result')
    def result(id: str, kind: str):
        return data.describe(id, kind)

    @app.get('/api/grid')
    def grid(id: str, part_only: bool = False):
        return data.grid_payload(data.resolve(id), part_only=part_only)

    @app.get('/api/point')
    def point(id: str, kind: str, x: int, y: int):
        path = data.resolve(id)
        if kind == 'area':
            return data.area_point(path, x, y)
        if kind == 'mosaic':
            xy, command_xy, pixel = data.select_mosaic(path, x, y)
            return data.clean(dict(xy=xy, command_xy=command_xy, pixel=pixel))
        raise ValueError('Выберите мозаику или карту области')

    @app.get('/api/measure')
    def measure(id: str, x1: int, y1: int, x2: int, y2: int):
        return data.measure_mosaic(data.resolve(id), (x1, y1), (x2, y2))

    @app.get('/api/file')
    def file(path: str, download: bool = False):
        target = data.resolve(path)
        if not target.is_file() or target.suffix.lower() not in {'.json', '.png', '.npz', '.stl', '.csv', '.jsonl'}:
            raise ValueError('Недоступный тип файла')
        return FileResponse(target, filename=target.name if download else None)

    @app.get('/api/export.csv')
    def export(id: str):
        return Response(data.area_csv(data.resolve(id)), media_type='text/csv; charset=utf-8',
                        headers={'Content-Disposition': 'attachment; filename="height-grid.csv"'})

    @app.get('/api/video')
    async def video():
        async def frames():
            while True:
                if ctl().jpeg:
                    content = ctl().jpeg
                    yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + content + b'\r\n'
                await asyncio.sleep(.12)
        return StreamingResponse(frames(), media_type='multipart/x-mixed-replace; boundary=frame')

    app.mount('/', StaticFiles(directory=ROOT / 'webapp' / 'static', html=True), name='interface')
    return app


def sys_platform_windows():
    import sys
    return sys.platform == 'win32'


def run(argv=None):
    import uvicorn
    parser = argparse.ArgumentParser(description='Веб-панель CV Metrology')
    parser.add_argument('--port', type=int, default=8765, help='HTTP-порт')
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--demo', action='store_true', help='Архивы и пересчёт без доступа к оборудованию')
    args = parser.parse_args(argv)
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(f'http://127.0.0.1:{args.port}')).start()
    uvicorn.run(create_app(demo_only=args.demo), host='0.0.0.0' if args.demo else '127.0.0.1', port=args.port)


if __name__ == '__main__':
    run()
