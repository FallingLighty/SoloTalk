#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SoloTalk 2.8 — 单机版听说模考编辑器
依赖安装：pip install PyQt5 pyttsx3 sounddevice vosk mpv numpy fastembed edge-tts
（edge-tts 为高质量神经语音，需联网；未安装或断网时自动回退系统 SAPI5 语音）
所有控制台输出（print / 异常栈 / 崩溃栈）都会同步写入 _solo_diag.log（打包后写用户主目录），方便无控制台环境排查。

运行组件（不随安装包分发，首次启动按需下载，可在「更多 → 模型检查」里查看/改目录/重装）：
  · Vosk 语音模型（约 39MB）  ：https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
  · BGE 语义模型（约 133MB）  ：https://hf-mirror.com/Xenova/bge-small-en-v1.5
  · mpv 播放组件（约 115MB）  ：https://github.com/zhongfly/mpv-winbuild/releases（mpv-dev-x86_64 通用版）
                               ❗只取通用版：x86_64-v3 需要 AVX2，老 CPU 加载即 0xC000001D 崩溃
均下载到「模型存放根目录」（默认程序同级，可改），已下载部分支持断点续传与失败重试。

如不使用此功能（或模型目录不存在），Part B 将回退到 Jaccard 相似度，Part C 回退到关键词匹配，不影响基本使用。
"""

import sys
import os
import json
import re
import hashlib
import weakref
import zipfile
import shutil
import subprocess
import tempfile
import wave
import datetime
import time
import threading
import ctypes
from pathlib import Path
import urllib.request
import urllib.parse
# 确保 mpv（libmpv-2.dll）可被找到（双击运行时工作目录可能不在脚本同级）
# 打包后支持 one-folder 与 one-file 两种模式：
#  - one-folder：exe 与 mpv_dll/ 并排，取 exe 所在目录
#  - one-file：PyInstaller 解压到临时 _MEIPASS，mpv_dll/ 被一并发到该目录
# 具体 dll 定位在下方 _init_mpv_backend() 里完成（必须在 `import mpv` 之前）。
if getattr(sys, "frozen", False):
    _BASE_DIR = os.path.dirname(sys.executable)        # one-folder
    if hasattr(sys, "_MEIPASS"):                        # one-file
        _BASE_DIR = sys._MEIPASS
    # PyInstaller 6.x 在部分环境下 sys.executable 可能指向 _internal 内部，
    # 导致 _BASE_DIR 多一层嵌套。检测并修正。
    if os.path.basename(_BASE_DIR) == "_internal":
        _BASE_DIR = os.path.dirname(_BASE_DIR)
else:
    _BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPT_DIR = _BASE_DIR
_INTERNAL_DIR = os.path.join(_BASE_DIR, "_internal")  # PyInstaller one-folder 数据目录

# ===== DLL 搜索路径（必须在任何第三方 import 之前注册）=====
# ===== 模块级 DLL 目录 cookie（防止 os.add_dll_directory 被 GC 移除）=====
_dll_dir_cookies = []

if sys.platform == "win32":
    try:
        ctypes.windll.kernel32.AddDllDirectory(_SCRIPT_DIR)
    except Exception:
        pass
    if getattr(sys, "frozen", False) and os.path.isdir(_INTERNAL_DIR):
        try:
            ctypes.windll.kernel32.AddDllDirectory(_INTERNAL_DIR)
        except Exception:
            pass
        # 注意：不将 _INTERNAL_DIR 加入 os.add_dll_directory！
        # _internal/ 包含大量其他包的 DLL（PyQt5、numpy），可能与 onnxruntime
        # 产生 CRT 版本冲突。只添加 onnxruntime 自己的目录。
        _ort_dll_dir = os.path.join(_INTERNAL_DIR, "onnxruntime", "capi")
        if os.path.isdir(_ort_dll_dir):
            try:
                ctypes.windll.kernel32.AddDllDirectory(_ort_dll_dir)
            except Exception:
                pass
            if hasattr(os, "add_dll_directory"):
                try:
                    _dll_dir_cookies.append(os.add_dll_directory(_ort_dll_dir))
                except Exception as e:
                    pass

# ══════════════ onnxruntime 必须最先加载（CRT 顺序铁律）══════════════
# ❗11-14 实测：只要 PyQt5 / libmpv / sounddevice 任一 DLL 先加载，
#   onnxruntime_pybind11_state 就会抛「DLL 初始化例程失败」(1114)。
#   所以 ORT 必须在任何第三方 DLL 之前 import：放在 AddDllDirectory 之后、
#   启动画面(Qt)之前。PyInstaller runtime hook 已把 ORT DLL 目录加入搜索路径。
#   fastembed 延后到 _get_bge_model() 才导入（那时 ORT 已在 sys.modules，安全）；
#   vosk 同样延后，实测运行时加载无冲突。
_ORT_VERSION = "—"
_ORT_IMPORT_ERROR = None
try:
    import onnxruntime as _ort_boot
    _ORT_VERSION = _ort_boot.__version__
except Exception as _e:
    _ORT_IMPORT_ERROR = str(_e)

# ══════════════ 启动画面（11-14 提速；同日按用户反馈重做视觉）══════════════
# 双击 exe 到主窗口出现之前，模块顶层还要加载 Qt / mpv 等一大批 DLL，
# 在机械硬盘上能到数秒，用户会以为程序没启动。这里在 ORT 之后、
# 其它重型第三方 import 之前建 QApplication 并显示一张纯绘制的启动卡，
# 后续用 _boot_tick() 逐段刷新状态，窗口出现后 finish()。
# ❗必须放在上面 AddDllDirectory 之后：打包版 Qt5*.dll 在 _internal/，提前导入会加载失败。
# ❗本函数在模块顶层（约 176 行）就会被调用，此时后面的 _resolve_resource_file() /
#   _svg_pixmap() / D_* 配色常量都还没定义 —— 只能自己拼路径找 xixi.ico、
#   颜色一律写字面量，不许引用后面定义的任何名字。
# 环境变量 SOLOTALK_NO_SPLASH=1 可一键关掉（出问题时的快速回退开关）。
_BOOT_SPLASH = None
_BOOT_APP = None


def _boot_icon(size):
    """取真·软件图标 xixi.ico（多尺寸 ICO，QIcon 会自动挑最合适的那一档）。

    启动画面执行得太早，不能用后面才定义的 _resolve_resource_file()；
    _BASE_DIR / _INTERNAL_DIR / _SCRIPT_DIR 在文件开头就算好了，直接用。
    """
    try:
        from PyQt5.QtGui import QIcon
        for base in (_BASE_DIR, _INTERNAL_DIR, _SCRIPT_DIR, os.getcwd()):
            p = os.path.join(base, "xixi.ico")
            if os.path.isfile(p):
                pm = QIcon(p).pixmap(size, size)
                if not pm.isNull():
                    return pm
    except Exception:
        pass
    return None


def _boot_bg_pixmap(w, h):
    """启动卡虚化背景（12-11 用户要求：apple 梗图当背景 + 虚化）。

    ❗11-14 启动提速：模糊 / 白纱全部在 tools/make_splash_bg.py 里离线烘焙成
      440×230 静态 JPG，这里只加载一次图片，运行时绝不做高斯模糊。
    图片随 material/ 目录由 SoloTalk.spec 打进包，源码运行时也在同级 material/。
    找不到素材就返回 None，调用方回退到原来的纯浅蓝渐变，启动绝不会因此失败。
    """
    try:
        from PyQt5.QtGui import QPixmap
        from PyQt5.QtCore import Qt
        for base in (_BASE_DIR, _INTERNAL_DIR, _SCRIPT_DIR, os.getcwd()):
            for rel in (os.path.join("material", "splash_bg.jpg"),
                        "splash_bg.jpg"):
                p = os.path.join(base, rel)
                if os.path.isfile(p):
                    pm = QPixmap(p)
                    if not pm.isNull():
                        return pm.scaled(w, h, Qt.IgnoreAspectRatio,
                                         Qt.SmoothTransformation)
    except Exception:
        pass
    return None


def _boot_init():
    global _BOOT_SPLASH, _BOOT_APP
    if os.environ.get("SOLOTALK_NO_SPLASH") == "1":
        return
    try:
        from PyQt5.QtWidgets import QApplication, QSplashScreen
        from PyQt5.QtGui import (QPixmap, QPainter, QColor, QFont,
                                 QLinearGradient, QBrush, QPen, QBitmap,
                                 QPainterPath)
        from PyQt5.QtCore import Qt
        app = QApplication.instance() or QApplication(sys.argv)
        _BOOT_APP = app
        w, h, r = 440, 230, 18
        pm = QPixmap(w, h)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        try:
            p.setRenderHint(QPainter.Antialiasing, True)
            # 圆角整体：与首页 / Fluent 弹窗同源的浅蓝渐变 + 细描边
            bg = QPainterPath()
            bg.addRoundedRect(0.5, 0.5, w - 1, h - 1, r, r)
            # 12-11 用户要求：apple 梗图虚化后当启动卡背景。
            # ❗模糊/白纱已离线烘焙成 440×230 JPG，这里只加载一次图片，
            #   运行时绝不做高斯模糊（守住 11-14 的启动提速）。
            _bg_pm = _boot_bg_pixmap(w, h)
            p.save()
            p.setClipPath(bg)
            if _bg_pm is not None:
                p.drawPixmap(0, 0, _bg_pm)
            else:
                # 素材缺失时退回原来的纯浅蓝渐变
                g = QLinearGradient(0, 0, 0, h)
                g.setColorAt(0.0, QColor("#F7FBFF"))
                g.setColorAt(1.0, QColor("#E6F4FC"))
                p.fillPath(bg, QBrush(g))
            p.restore()
            p.setPen(QPen(QColor("#D6E8F5"), 1))
            p.drawPath(bg)
            # 顶部 5px 主色带，裁在圆角内（别画出方角）
            p.save()
            p.setClipPath(bg)
            p.fillRect(0, 0, w, 5, QColor("#66CCFF"))
            p.restore()
            # 图标白卡：与全局卡片同一套（白底 + #E3ECF3 描边 + 大圆角）
            card = QPainterPath()
            card.addRoundedRect(36, 56, 78, 78, 18, 18)
            p.fillPath(card, QBrush(QColor("#FFFFFF")))
            p.setPen(QPen(QColor("#E3ECF3"), 1))
            p.drawPath(card)
            ico = _boot_icon(60)
            if ico is not None:
                p.drawPixmap(45, 65, ico)
            else:
                # 极少数机器读不了 ICO 时的兜底：单色线性文档，不再是实心蓝方块
                p.setPen(QPen(QColor("#0A9BE0"), 2))
                p.drawRoundedRect(58, 72, 34, 46, 6, 6)
                p.drawLine(66, 88, 84, 88)
                p.drawLine(66, 98, 84, 98)
                p.drawLine(66, 108, 78, 108)
            # 标题 / 副标题
            f = QFont("Microsoft YaHei UI", 20)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor("#1F4E6E"))
            p.drawText(132, 90, "SoloTalk")
            p.setFont(QFont("Microsoft YaHei UI", 10))
            p.setPen(QColor("#5B7B92"))
            p.drawText(134, 116, "单机版英语听说模考编辑器 · 断网可用")
            # 状态文字区上沿细线（文字由 _boot_tick → showMessage 画在下方）
            p.setPen(QPen(QColor("#DCEAF5"), 1))
            p.drawLine(36, 160, w - 36, 160)
        finally:
            p.end()
        sp = QSplashScreen(pm)
        # ❗不要置顶：首次启动若缺组件会弹 ModelSetupDialog 下载向导，
        #   置顶的启动画面会把它整个盖住，用户会以为程序卡死。
        # 圆角窗口：用 QBitmap 做 mask，四角真正透明而不是画出方角
        mask = QBitmap(w, h)
        mask.fill(Qt.color0)
        mp = QPainter(mask)
        try:
            mp.setRenderHint(QPainter.Antialiasing, True)
            mp.setBrush(Qt.color1)
            mp.setPen(Qt.NoPen)
            mp.drawRoundedRect(0, 0, w, h, r, r)
        finally:
            mp.end()
        sp.setMask(mask)
        sp.setFont(QFont("Microsoft YaHei UI", 10))
        sp.show()
        _BOOT_SPLASH = sp
        _boot_tick("正在启动 SoloTalk …")
    except Exception:
        # 启动画面只是体验优化，失败绝不能挡住程序启动
        _BOOT_SPLASH = None


def _boot_tick(text):
    sp = _BOOT_SPLASH
    if sp is None or _BOOT_APP is None:
        return
    try:
        from PyQt5.QtGui import QFont
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QLabel
        # ❗11-14 用户反馈「正在打开主界面…太靠下了」：QSplashScreen.showMessage
        #   只能 AlignBottom 贴底（离底边 0px）。改用子 QLabel 固定距底 48px，
        #   落在启动卡的下部留白里，不再顶着窗口边框。
        lb = getattr(sp, "_status_label", None)
        if lb is None:
            lb = QLabel(sp)
            lb.setAlignment(Qt.AlignHCenter)
            lb.setStyleSheet("background:transparent; color:#2B7FB8;")
            lb.setFont(QFont("Microsoft YaHei UI", 9))
            sp._status_label = lb
        lb.setText(text)
        lb.adjustSize()
        lb.move(max(0, (sp.width() - lb.width()) // 2), sp.height() - 48)
        lb.show()
        lb.raise_()
        _BOOT_APP.processEvents()
    except Exception:
        pass


# ❗只在真正运行时才显示；`import SoloTalk` 做检查/测试时不建 QApplication。
if __name__ == "__main__":
    _boot_init()


def _pick_log_path():
    """决定 _solo_diag.log 的位置：
    - 源码运行：脚本同级目录
    - 打包运行：exe 同级目录优先（用户期望日志就在 exe 旁边）；
      若 exe 所在目录不可写（如 Program Files），回退到用户主目录"""
    if not getattr(sys, "frozen", False):
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "_solo_diag.log")
    exe_log = os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "_solo_diag.log")
    try:
        with open(exe_log, "a", encoding="utf-8"):
            pass
        return exe_log
    except Exception:
        return os.path.join(os.path.expanduser("~"), "_solo_diag.log")


def _trim_log_file(path, keep_bytes=512 * 1024):
    """启动时把日志裁到保留最后 keep_bytes 字节，避免无限增长。
    只在文件明显超限时才动（找到换行边界再截，避免撕出半行）。"""
    try:
        if not os.path.isfile(path) or os.path.getsize(path) <= keep_bytes:
            return 0
        with open(path, "rb") as f:
            f.seek(-keep_bytes, os.SEEK_END)
            tail = f.read()
        i = tail.find(b"\n")
        if i < 0:
            return 0
        with open(path, "wb") as f:
            f.write("[日志已截断，仅保留最近内容]\n".encode("utf-8"))
            f.write(tail[i + 1:])
        return 1
    except Exception:
        return 0


# 日志路径：开发时脚本同级；打包后 exe 同级（不可写则回退用户主目录）
_diag_project_log = _pick_log_path()
# 原生崩溃栈（faulthandler 的多线程 C 栈 dump）单独放一个文件。
# ⚠️ 2026-10-17 实测：混在主日志里时，这些 dump 占了 58% 的行数（5768 行里 3358 行），
#    把真正有用的信息全淹了 → 分流。主日志只在启动/退出各留一行摘要。
_diag_native_log = os.path.splitext(_diag_project_log)[0] + "_native.log"
_trim_log_file(_diag_project_log)

# ---------- 控制台输出全量落盘：所有 print() 同时写入控制台和 _solo_diag.log ----------
# windowed 模式（无控制台，sys.stdout 为 None）下只写日志，控制台部分自动跳过。
# 行格式：`HH:MM:SS  类别   内容`
#   · 日期只在启动分隔块里出现一次，行首不再重复（省 31 字符/行的噪音）
#   · 类别自动取行首的 [XXX] 标签（MPV/UPDATE/FONT/ICON/UI/MORE/EXCEPTION…），
#     取不到就按 stdout/stderr 记为「信息」/「错误」——不用统一的 OUT/STDERR
import re as _re

_CAT_ZH = {
    "MPV": "播放", "UPDATE": "更新", "FONT": "字体", "ICON": "图标", "UI": "界面",
    "MORE": "更多", "EXCEPTION": "异常", "OUT": "信息", "STDERR": "错误",
    "Vosk": "语音", "BGE": "语义", "TTS": "语音", "SPECIAL": "专项", "EVAL": "批改",
    "PART": "考试", "NAV": "导航", "PKG": "题库", "REC": "录音",
}


class _ConsoleTee:
    """替换 sys.stdout/stderr：保留原控制台输出，同时把每一行写入日志文件。"""

    def __init__(self, stream, log_path, is_error=False):
        self._stream = stream          # 原始流，windowed 模式下为 None
        self._log_path = log_path
        self._is_error = is_error
        self._buf = []                 # 行缓冲：攒完整行再写日志，避免半行/时间戳错位
        self._lock = threading.Lock()

    def write(self, data):
        if not data:
            return
        try:
            if self._stream is not None:
                self._stream.write(data)
                self._stream.flush()
        except Exception:
            pass
        with self._lock:
            self._buf.append(data)
            joined = "".join(self._buf)
            parts = joined.split("\n")
            self._buf = [parts[-1]] if parts[-1] else []
            for line in parts[:-1]:
                self._flush_line(line)

    def flush(self):
        try:
            if self._stream is not None:
                self._stream.flush()
        except Exception:
            pass
        with self._lock:
            tail = "".join(self._buf)
            if tail:
                self._flush_line(tail)
            self._buf = []

    def _flush_line(self, line):
        if not line:
            return
        line = line.rstrip("\r")
        if not line:
            return
        # 纯装饰线（分隔块）原样写，不加时间戳/类别，保住视觉分块
        if len(line) >= 16 and not line.strip("═=-─━"):
            try:
                with open(self._log_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                pass
            return
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        cat = None
        m = _re.match(r"^\[([A-Za-z]{2,10})\]\s*", line)
        if m and m.group(1).upper() in _CAT_ZH:
            cat = _CAT_ZH[m.group(1).upper()]
            line = line[m.end():]
        if cat is None:
            cat = "错误" if self._is_error else "信息"
        try:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(f"{ts}  {cat:<4s}  {line}\n")
        except Exception:
            pass

    def isatty(self):
        return False

    @property
    def encoding(self):
        return getattr(self._stream, "encoding", "utf-8")

    def fileno(self):
        return -1

    def writable(self):
        return True


def _install_console_tee():
    sys.stdout = _ConsoleTee(sys.stdout, _diag_project_log)
    sys.stderr = _ConsoleTee(sys.stderr, _diag_project_log, is_error=True)


_install_console_tee()

# ---------- 全局异常钩子：把未捕获异常写入日志 ----------
# windowed 模式（console=False）下无控制台，异常直接静默闪退。
# 自定义 sys.excepthook 后，Python 异常（含 Qt 槽函数里的）都会落盘到 _solo_diag.log，
# 便于定位崩溃根因。
def _log_exception(exc_type, exc_value, exc_tb):
    try:
        import traceback
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    except Exception:
        tb_text = f"{exc_type}: {exc_value}"
    msg = f"\n[EXCEPTION] {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{tb_text}"
    for _p in ({os.path.join(_SCRIPT_DIR, '_solo_diag.log'), _diag_project_log}
               if getattr(sys, "frozen", False) else
               {os.path.join(_SCRIPT_DIR, '_solo_diag.log')}):
        try:
            with open(_p, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
        except Exception:
            pass
    # SystemExit 正常退出，不额外处理；其余异常走默认处理（windowed 下无输出，无害）
    if exc_type is not SystemExit:
        try:
            sys.__excepthook__(exc_type, exc_value, exc_tb)
        except Exception:
            pass

sys.excepthook = _log_exception

# faulthandler：捕获 C 层崩溃（如 mpv 原生库段错误/访问冲突）。
# ⚠️ 输出到**独立的 _solo_native.log**，不要写进主日志——否则一整页线程栈会把
#    有效信息淹掉（见上方 _diag_native_log 的说明）。
try:
    import faulthandler
    _fh_file = open(_diag_native_log, "a", encoding="utf-8", buffering=1)
    faulthandler.enable(file=_fh_file, all_threads=True)
    # 只在「上次崩过、留了残渣」时才提示；空文件不刷一行没用的日志
    _native_leftover = os.path.getsize(_diag_native_log)
except Exception:
    _native_leftover = 0
print(f"启动 SoloTalk | frozen={getattr(sys, 'frozen', False)} | {sys.executable}")
print(f"目录 _BASE_DIR={_BASE_DIR} | _INTERNAL_DIR={_INTERNAL_DIR}"
      f"{' (存在)' if os.path.isdir(_INTERNAL_DIR) else ' (不存在)'}")
# onnxruntime DLL 预加载由 pyi_rth_aaaa_preload_ort.py (runtime hook) 完成
# — 必须在任何 Python import 之前执行，否则 CRT 版本冲突导致 error 1114


def _resolve_model_dir(name):
    """查找模型/资源目录，按优先级返回第一个存在的路径。
    one-folder 打包时 PyInstaller 把 datas 放到 _internal/，源码运行时在脚本同级。
    优先级：① _BASE_DIR/name（exe 同级）② _INTERNAL_DIR/name（_internal 子目录）③ cwd/name"""
    for base in (_BASE_DIR, _INTERNAL_DIR, os.getcwd()):
        p = os.path.join(base, name)
        if os.path.isdir(p):
            return p
    return os.path.join(_BASE_DIR, name)  # 都不存在返回默认路径，让调用方自行处理


def _resolve_resource_file(name):
    """查找资源文件（图标等），与 _resolve_model_dir 同优先级。找不到返回 None。"""
    for base in (_BASE_DIR, _INTERNAL_DIR, os.getcwd()):
        p = os.path.join(base, name)
        if os.path.isfile(p):
            return p
    return None


# ------------------ UI 字体：HarmonyOS Sans SC（鸿蒙，免费可商用） ------------------
# ⚠️ 背景：PyQt5 的 Fusion 风格在 Windows 上默认解析出的字体是 **SimSun（宋体）9pt**，
#    整个程序所有中文都在用宋体渲染，观感很别扭 —— 必须显式覆盖全局字体。
# ⚠️ 字体文件缺失（比如没打进包）时静默回退到系统字体，绝不能因字体导致启动失败。
#    HarmonyOS Sans SC 版权：Copyright 2021 Huawei Device Co., Ltd. & 汉仪，免费可商用。
_FONT_FILES = {
    "regular": "fonts/HarmonyOS_Sans_SC_Regular.ttf",
    "medium":  "fonts/HarmonyOS_Sans_SC_Medium.ttf",
    "comic":   "fonts/Comic-Sans-MS-Regular-2.ttf",   # 245KB，随包内嵌
}
_FONT_FALLBACK = ["Segoe UI", "Microsoft YaHei", "PingFang SC"]

# 可在「更多 → 个性化」里切换的界面字体。value 是 Qt 字体族名，
# 只有内嵌鸿蒙用这个哨兵 key —— 不用 None，否则"用户显式选了鸿蒙"和"用户没设置过"
# 在 JSON 里都是 null，没法区分。
EMBEDDED_FONT_KEY = "__embedded_harmonyos__"
COMIC_FONT_KEY = "__embedded_comic__"
DEFAULT_FONT_CHOICE = COMIC_FONT_KEY            # 默认界面字体：随包内嵌的 Comic Sans MS（用户 11-14 指定）

FONT_CHOICES = [
    ("微软雅黑 UI", "Microsoft YaHei UI"),          # 系统字体备选
    ("鸿蒙 HarmonyOS Sans SC", EMBEDDED_FONT_KEY),  # 可选下载（不随安装包分发）
    ("Comic Sans MS", COMIC_FONT_KEY),              # 默认：随包内嵌（用户 11-14 指定）
    ("楷体", "楷体"),
    ("思源黑体 Noto Sans SC", "Noto Sans SC"),
    ("系统默认 Segoe UI", "Segoe UI"),
]
SETTINGS_FONT_KEY = "ui_font"

_UI_FONT = {"regular": None, "medium": None, "comic": None, "choice": None}

# 用 _bind_font() 登记过的控件：用户切换字体时统一刷新（弱引用，避免拦住控件回收）
_FONT_BOUND = []


# ---------- 鸿蒙字体：可选下载（不随安装包分发，省约 16MB） ----------
# 源：ClassIsland/ClassIsland 仓库 Assets/Fonts（含 LICENSE.txt，免费可商用）。
# 多源重试沿用组件下载的 _download_with_retry；全失败时设置页还有「本地导入」兜底。
_FONT_RAW = ("https://raw.githubusercontent.com/ClassIsland/ClassIsland/master/"
             "ClassIsland/Assets/Fonts/")
_FONT_CDN = ("https://cdn.jsdelivr.net/gh/ClassIsland/ClassIsland@master/"
             "ClassIsland/Assets/Fonts/")
_FONT_CDN2 = _FONT_CDN.replace("cdn.jsdelivr.net", "fastly.jsdelivr.net")
_FONT_SOURCES = {
    key: [base + name for base in (_FONT_RAW, _FONT_CDN, _FONT_CDN2)]
    for key, name in (("regular", "HarmonyOS_Sans_SC_Regular.ttf"),
                      ("medium", "HarmonyOS_Sans_SC_Medium.ttf"))
}


def font_user_dir():
    """下载/导入字体的落点：可写数据根下的 fonts/。"""
    return os.path.join(_DATA_DIR, "fonts")


def _font_file_path(key):
    """字体文件定位：先随包资源（源码目录 / _internal），再用户数据根（下载/导入的）。"""
    rel = _FONT_FILES.get(key)
    if not rel:
        return None
    p = _resolve_resource_file(rel)
    if p:
        return p
    p = os.path.join(font_user_dir(), os.path.basename(rel))
    return p if os.path.isfile(p) else None


def harmonyos_font_installed():
    return bool(_font_file_path("regular") and _font_file_path("medium"))


def _font_dl_progress(key):
    """字体下载进度回调：阶段提示全打，字节进度每 10% 打一次。

    _http_download 每 256KB 回调一次，逐块 print 会把控制台刷爆；
    done<0 表示「第 N 次尝试 · 某源」这类阶段信息，必须全打，卡住时能看出卡在哪。
    """
    last = [-1]

    def cb(done, total, label=""):
        try:
            if done is None or done < 0:
                print(f"[FONT] {label or key}")
                return
            if not total or total <= 0:
                return
            step = int(done * 10 / total)
            if step != last[0] and step < 10:
                last[0] = step
                print(f"[FONT] {key} 下载中 {done / 1048576:.1f} / "
                      f"{total / 1048576:.1f} MB（{int(done * 100 / total)}%）")
        except Exception:
            pass

    return cb


def install_harmonyos_fonts(progress=None, cancel=None):
    """下载 Regular + Medium 到 font_user_dir()，然后重新注册。返回 (ok, 说明)。

    可在工作线程调用：progress 只回字符串，不碰任何 UI。
    ❗11-14：全程打 [FONT] 日志（源、每次尝试、百分比、耗时、注册结果），
    点「下载鸿蒙字体」后控制台能直接看出卡在哪个源 / 哪一步。
    """
    d = font_user_dir()
    print(f"[FONT] 开始按需安装鸿蒙字体，落点: {d}")

    def _notify(msg):
        if progress:
            try:
                progress(msg)
            except Exception:
                pass

    try:
        os.makedirs(d, exist_ok=True)
    except Exception as e:
        print(f"[FONT] 无法创建字体目录: {e}")
        return False, f"无法创建字体目录：{e}"
    for key in ("regular", "medium"):
        dest = os.path.join(d, os.path.basename(_FONT_FILES[key]))
        if os.path.isfile(dest) and os.path.getsize(dest) > 1024 * 1024:
            print(f"[FONT] {key} 已存在（{os.path.getsize(dest)} B），跳过下载")
            continue
        print(f"[FONT] {key}: 开始下载 → {dest}")
        print(f"[FONT] {key} 候选源: " + " → ".join(_host_of(u) for u in _FONT_SOURCES[key]))
        _notify(f"{key} 开始下载")
        t0 = time.time()
        ok, err = _download_with_retry(
            _FONT_SOURCES[key], dest, progress=_font_dl_progress(key), cancel=cancel,
            attempts=2, label=f"鸿蒙字体 {key}", pick=False)
        if not ok:
            print(f"[FONT] {key} 下载失败（耗时 {time.time() - t0:.1f}s）: {err}")
            _notify(f"{key} 下载失败")
            return False, f"{key} 下载失败：{err}；可改用「本地导入」"
        sz = os.path.getsize(dest) if os.path.isfile(dest) else 0
        print(f"[FONT] {key}: 下载完成 {sz} B / 耗时 {time.time() - t0:.1f}s")
        _notify(f"{key} 下载完成")
    _load_app_fonts()
    print(f"[FONT] 重新注册字体: regular={_UI_FONT.get('regular')} "
          f"medium={_UI_FONT.get('medium')}")
    if not _UI_FONT.get("regular"):
        msg = "文件已下载但注册失败，重启程序再试"
        print(f"[FONT] {msg}")
        return False, msg
    msg = "鸿蒙字体已安装，在上方字体下拉里选择即可"
    print(f"[FONT] {msg}")
    return True, msg


def import_local_fonts(paths):
    """本地导入兜底：按文件名里的 Regular / Medium 归类，复制到 font_user_dir()。"""
    d = font_user_dir()
    print(f"[FONT] 本地导入 → {d}")
    try:
        os.makedirs(d, exist_ok=True)
    except Exception as e:
        print(f"[FONT] 无法创建字体目录: {e}")
        return False, f"无法创建字体目录：{e}"
    n = 0
    for src in paths or []:
        low = os.path.basename(src).lower()
        key = "medium" if "medium" in low else "regular"
        try:
            dst = os.path.join(d, os.path.basename(_FONT_FILES[key]))
            shutil.copy2(src, dst)
            print(f"[FONT] 已导入 {src} → {dst}（{key}）")
            n += 1
        except Exception as e:
            print(f"[FONT] 复制失败: {e}")
            return False, f"复制失败：{e}"
    if not n:
        return False, "没有选择文件"
    _load_app_fonts()
    print(f"[FONT] 本地导入完成，共 {n} 个文件")
    return True, f"已导入 {n} 个字体文件，重新在下拉里选择即可"


def _load_app_fonts():
    """把内嵌 / 已下载的字体注册进 QFontDatabase（必须在 QApplication 之后调用）。

    结果写进模块级 `_UI_FONT`：`{"regular": 族名或 None, "medium": 族名或 None}`，
    None 表示文件没找到/加载失败，此时调用方要用 `_FONT_FALLBACK`。
    """
    for key, rel in _FONT_FILES.items():
        try:
            p = _font_file_path(key)
            if not p:
                print(f"[FONT] 未找到字体文件，跳过: {rel}")
                continue
            fid = QFontDatabase.addApplicationFont(p)
            if fid < 0:
                print(f"[FONT] 加载失败: {rel}")
                continue
            names = QFontDatabase.applicationFontFamilies(fid)
            if names:
                _UI_FONT[key] = names[0]
                print(f"[FONT] 已加载 {rel} -> {names[0]}")
        except Exception as e:
            print(f"[FONT] 加载异常 {rel}: {e}")
    return _UI_FONT


def _available_font_choices():
    """列出本机可用的字体选项：[(显示名, 族名或 None)]，第一个永远是内嵌鸿蒙。"""
    try:
        installed = set(QFontDatabase().families())
    except Exception:
        installed = set()
    out = []
    for label, key in FONT_CHOICES:
        if key == EMBEDDED_FONT_KEY:
            # 鸿蒙未下载/未加载成功就不列出来，免得选了没反应
            if _UI_FONT.get("regular"):
                out.append((label, key))
        elif key == COMIC_FONT_KEY:
            if _UI_FONT.get("comic"):
                out.append((label, key))
        elif key in installed:
            out.append((label, key))
    return out


def _ui_font(size_px, medium=False, bold=False):
    """生成 UI 字体：用户选定字体 > 内嵌鸿蒙 > Segoe UI + 雅黑。

    size_px 用像素（样式表里写的也是 px，保持一致）；默认 12px = 9pt，
    与改版前同尺寸，避免撑破练习页等固定尺寸排版。
    medium=True 时优先用鸿蒙 Medium 字重（比合成粗体干净）；选了系统字体就用 QFont.Bold 模拟。
    """
    f = QFont()
    chosen = _UI_FONT.get("choice")
    fam_medium = _UI_FONT.get("medium")
    fam_regular = _UI_FONT.get("regular")
    if chosen == EMBEDDED_FONT_KEY:
        chosen = None          # 哨兵 → 走内嵌鸿蒙那条分支
    elif chosen == COMIC_FONT_KEY:
        chosen = _UI_FONT.get("comic") or None

    if chosen:
        f.setFamilies([chosen] + [x for x in _FONT_FALLBACK if x != chosen])
        f.setWeight(QFont.Bold if (medium or bold) else QFont.Normal)
    elif medium and fam_medium:
        # 鸿蒙 Medium 是独立族名，本身就是中黑体，不要再叠合成粗体
        f.setFamily(fam_medium)
        f.setWeight(QFont.Normal)
    elif fam_regular:
        f.setFamily(fam_regular)
        f.setWeight(QFont.Bold if bold else QFont.Normal)
    else:
        f.setFamilies(_FONT_FALLBACK)
        f.setWeight(QFont.Bold if (bold or medium) else QFont.Normal)
    f.setPixelSize(size_px)
    return f


def _bind_font(widget, size_px, medium=False, bold=False):
    """给控件设 UI 字体并登记，用户切换字体时能跟着一起变。返回该控件方便链式调用。"""
    try:
        widget.setFont(_ui_font(size_px, medium=medium, bold=bold))
        _FONT_BOUND.append((weakref.ref(widget), size_px, medium, bold))
    except Exception:
        pass
    return widget


def _refresh_bound_fonts():
    """字体切换后调用：把所有登记过的控件字体重设一遍（已销毁的自动剔除）。"""
    global _FONT_BOUND
    alive = []
    for ref, size_px, medium, bold in _FONT_BOUND:
        w = ref()
        if w is None:
            continue
        try:
            w.setFont(_ui_font(size_px, medium=medium, bold=bold))
            alive.append((ref, size_px, medium, bold))
        except RuntimeError:
            pass          # 底层 C++ 对象已被销毁（Qt 经典坑）
    _FONT_BOUND = alive


def _svg_pixmap(paths, color, size):
    """把一组 SVG path 渲成单色线性图标（Fluent 风格：描边、无填充）。

    ⚠️ QtSvg 缺失时返回空 pixmap（静默降级，不崩）。图标用 SVG 而不是图标字体，
    是因为 Win10 只有旧的 Segoe MDL2 Assets、码点和 Win11 的 Segoe Fluent Icons 不一致，
    分发给学生机不可控。
    """
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    if _QSvgRenderer is None:
        return pix
    body = "".join(f'<path d="{d}"/>' for d in paths)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}"'
           f' viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8"'
           f' stroke-linecap="round" stroke-linejoin="round">{body}</svg>')
    r = _QSvgRenderer(QByteArray(svg.encode("utf-8")))
    p = QPainter(pix)
    r.render(p)
    p.end()
    return pix


def _repolish_all(app=None):
    """强制所有控件重新套一遍样式表（返回处理了几个控件）。

    ⚠️ 这一步不能省。全程序有大量控件是靠 `setStyleSheet("font-size:14px")` 定字号的
    （`MorePage._sub()` / `_para()` 等），它们走 QStyleSheetStyle 那条路，Qt 会把解析出的
    字体**缓存**在样式里。只调 `QApplication.setFont()` 的话它们根本不跟着变 ——
    现象就是"换字体"后半页变了半页没变。unpolish + polish 一次把缓存冲掉即可。
    """
    app = app or QApplication.instance()
    if app is None:
        return 0
    n = 0
    for w in app.allWidgets():
        try:
            st = w.style()
            st.unpolish(w)
            st.polish(w)
            w.update()
            n += 1
        except RuntimeError:
            pass          # 底层 C++ 对象已销毁（Qt 经典坑）
    return n


def _set_ui_font_choice(family):
    """切换界面字体：立即应用到整个程序（含已登记控件 + QSS 定字号的控件）。返回是否成功。"""
    _UI_FONT["choice"] = family
    app = QApplication.instance()
    if app is None:
        return False
    app.setFont(_ui_font(12))
    _refresh_bound_fonts()
    n = _repolish_all(app)
    _shown = ("鸿蒙 HarmonyOS Sans SC" if family in (None, EMBEDDED_FONT_KEY)
              else "Comic Sans MS" if family == COMIC_FONT_KEY else family)
    print(f"[FONT] 界面字体已切换为: {_shown}（重刷 {n} 个控件）")
    return True


# 切换工作目录到脚本所在目录
if os.getcwd() != _SCRIPT_DIR:
    try:
        os.chdir(_SCRIPT_DIR)
    except Exception:
        pass

# 注：播放后端已改为 mpv（libmpv），不再需要 libvlc 的插件路径/注册表探测。
#     libmpv-2.dll 的定位与 `import mpv` 统一在下方 _init_mpv_backend() 里完成。

_boot_tick("正在加载音频组件…")
import pyttsx3
import sounddevice as sd
import numpy as np

# 注：录音写盘用标准库 wave（等价 scipy.io.wavfile.write），避免仅为这一个函数引入
#     scipy 及其 OpenBLAS 依赖（约 70MB 打包体积）。录音固定 int16 / 单声道 / 16kHz。

# ---------- BGE 嵌入模型（Part B/C 语义相似度） ----------
_BGE_MODEL_DIR = _resolve_model_dir("bge-small-en-v1.5")
_bge_embedder = None  # 延迟加载，首次使用时初始化

# ❗11-14 启动提速：fastembed 只在 Part B/C 语义评分时才用，顶层导入会连带
#   拉起 huggingface_hub / tokenizers / loguru / tqdm / PIL 一大串。onnxruntime
#   已在模块最顶部加载（见上方 CRT 顺序铁律），这里延后导入不会重新加载 ORT DLL。
#   可用性**乐观置 True**：PyInstaller 的 frozen importer 不保证 find_spec 可靠，
#   误判成 False 会让语义评分静默失效；真正失败由 _get_bge_model() 的
#   try/except 兜底并写日志，绝不影响启动。
_FASTEMBED_AVAILABLE = True
TextEmbedding = None


def _get_bge_model():
    """获取 BGE 嵌入模型实例（懒加载单例）。
    模型目录存在且 fastembed 已安装时返回 TextEmbedding 对象，
    否则返回 None（调用方应回退到原始评估方法）。
    完全离线运行：不连接 HuggingFace 或任何外部服务。"""
    global _bge_embedder, _ORT_VERSION
    if _bge_embedder is not None:
        # 不可用时用 [] 作哨兵；不依赖 TextEmbedding 类型，避免为了 isinstance 提前导入
        if not isinstance(_bge_embedder, list):
            print("[BGE] 返回已缓存的模型实例")
            return _bge_embedder
        else:
            print("[BGE] 已标记为不可用，跳过加载")
            return None

    print("[BGE] === 开始加载 BGE 嵌入模型 ===")
    # ❗按当前 model_root 现取（用户可在「模型检查」里改存放目录）
    bge_dir = component_dir("bge")
    print(f"[BGE] 解析到的模型目录: {bge_dir}")
    print(f"[BGE] 路径解析逻辑: _BASE_DIR={_BASE_DIR}, _INTERNAL_DIR={_INTERNAL_DIR}")
    print(f"[BGE] 目录存在: {os.path.isdir(bge_dir)}")
    print(f"[BGE] fastembed 可用: {_FASTEMBED_AVAILABLE}")

    if not _FASTEMBED_AVAILABLE:
        print("[BGE] ❌ fastembed 未安装，回退简单匹配")
        _bge_embedder = []
        return None
    if not os.path.isdir(bge_dir):
        print(f"[BGE] ❌ 模型目录不存在: {bge_dir}")
        # 列出可能的位置帮助排查
        for d in (bge_dir, _BASE_DIR, _INTERNAL_DIR, os.getcwd()):
            p = os.path.join(d, "bge-small-en-v1.5") if d != bge_dir else d
            print(f"[BGE]   检查 {p} → {'√ 存在' if os.path.isdir(p) else '✗ 不存在'}")
        _bge_embedder = []
        return None

    # 检查必需的 ONNX 模型文件；顺手把旧版重复的两份合并成一份（只留根目录）
    onnx_file = _bge_consolidate(bge_dir)
    print(f"[BGE] model_optimized.onnx: {'√' if onnx_file else '✗ 不存在'}")
    if not onnx_file:
        print(f"[BGE] ❌ ONNX 文件缺失: {os.path.join(bge_dir, 'model_optimized.onnx')}")
        _bge_embedder = []
        return None

    # ❗按需导入（11-14 启动提速）：fastembed 会连带拉起一大串依赖，只在真正评分时才加载
    try:
        from fastembed import TextEmbedding as _TE
        try:
            import onnxruntime as _ort_mod
            _ORT_VERSION = _ort_mod.__version__
        except Exception:
            pass
    except Exception as e:
        print(f"[BGE] fastembed 导入失败：{e}")
        _bge_embedder = []
        return None

    # 强制离线模式
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cache_dir = os.path.dirname(bge_dir)
    print(f"[BGE] fastembed cache_dir: {cache_dir}")
    print(f"[BGE] fastembed 将在此目录下查找 bge-small-en-v1.5/ 子目录")

    try:
        _bge_embedder = _TE(
            model_name="BAAI/bge-small-en-v1.5",
            cache_dir=cache_dir,
            local_files_only=True,
        )
        print("[BGE] TextEmbedding 创建成功，预热中...")
        list(_bge_embedder.embed(["warmup"]))
        print("[BGE] ✅ BGE 嵌入模型加载成功！Part B/C 使用语义相似度。")
        return _bge_embedder
    except Exception as e:
        print(f"[BGE] ❌ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        _bge_embedder = []
        return None


# ---------- 评分校准（2026-11-15） ----------
# BGE 英文句向量余弦实际约 [0.45, 1.0]，不是 [-1, 1]。
# 旧映射 (cos+1)/2 给所有输入兜 0.73 的底 → 乱说、占位串也拿 1.5/2 分。
# c0 = 判 0 分的余弦下限（防送分）；c1 = 判满分的余弦下限（防误杀）。
# 两者需用真人录音样本标定；改回旧分数只需把 _BGE_LEGACY_MAP 置 True。
_BGE_LEGACY_MAP = False
_BGE_C0, _BGE_C1 = 0.45, 0.90

def _bge_score(cos):
    if _BGE_LEGACY_MAP:
        return max(0.0, min(1.0, (cos + 1.0) / 2.0))
    return max(0.0, min(1.0, (cos - _BGE_C0) / (_BGE_C1 - _BGE_C0)))

_RE_FAILED_REC = re.compile(r"^\[[^\]]*\]$")
def _is_failed_recognition(text):
    """Vosk 占位串 / 空识别结果：整行方括号，绝非真实语音，必须记 0 分。"""
    if not isinstance(text, str) or not text.strip():
        return True
    return bool(_RE_FAILED_REC.match(text.strip()))

def _norm_words(text):
    """只归一化参考答案（Vosk 输出不带标点，hyp 不能动）。"""
    return re.sub(r"""[.,!?;:"']""", "", text.lower()).split()

# ── Part A 朗读比对专用归一化（11-27）──────────────────────────────
# 旧 levenshtein_wer 里 ref 走 _norm_words、hyp 只 lower().split()，两边规则不对称：
# 标点/大小写/连字符/数字词/缩写都会被算成错词；且分母固定 len(ref)，
# hyp 多吐几个词（重复读、结巴、Vosk 误插）时 wer>1 → 直接 clamp 成 0 分。
# 这里让原文与 Vosk 转写走同一套规则，只消除「书写差异」，不改词序、不动实词。
# ❗_norm_words 本身保持原样：Part B/C 的 Jaccard / 词袋 / 要点匹配都依赖它，不能动。
_A_NUM_WORDS = {}
for _i, _w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()):
    _A_NUM_WORDS[_w] = str(_i)
_A_NUM_WORDS.update({
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
    "hundred": "100", "thousand": "1000",
})

_A_CONTRACTIONS = {
    "it's": "it is", "that's": "that is", "there's": "there is",
    "he's": "he is", "she's": "she is", "what's": "what is",
    "who's": "who is", "where's": "where is", "how's": "how is",
    "let's": "let us", "i'm": "i am",
    "you're": "you are", "we're": "we are", "they're": "they are",
    "i've": "i have", "you've": "you have", "we've": "we have", "they've": "they have",
    "i'll": "i will", "you'll": "you will", "he'll": "he will",
    "she'll": "she will", "we'll": "we will", "they'll": "they will", "it'll": "it will",
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "can't": "can not", "cannot": "can not", "couldn't": "could not",
    "won't": "will not", "wouldn't": "would not", "shouldn't": "should not",
    "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
}

def _norm_words_for_a(text):
    """A 段朗读比对：原文与 Vosk 转写用同一套归一化。

    统一小写 → 各种连字符/破折号当空格 → 去掉其余标点 →
    缩写展开、英文数字词改阿拉伯数字；最后把残留撇号去掉。
    只消除书写差异，不做同义词替换、不删实词、不改词序。
    """
    if not isinstance(text, str):
        return []
    s = text.lower().replace("\u2019", "'")
    s = re.sub(r"[‐‑‒–—―-]", " ", s)
    s = re.sub(r"[^\w\s']", "", s)
    out = []
    for tok in s.split():
        if tok in _A_NUM_WORDS:
            out.append(_A_NUM_WORDS[tok])
            continue
        if tok in _A_CONTRACTIONS:
            out.extend(_A_CONTRACTIONS[tok].split())
            continue
        tok = tok.replace("'", "")
        if tok:
            out.append(tok)
    return out


def _embedding_cosine_similarity(text1, text2, embedder):
    """用 BGE 嵌入计算两句英文的余弦相似度，校准到 0.0~1.0 的得分。"""
    if not text1.strip() or not text2.strip():
        return 0.0
    embs = list(embedder.embed([text1, text2]))
    a, b = embs[0], embs[1]
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    sim = float(dot / (norm_a * norm_b))
    return _bge_score(sim)

# ❗11-14 启动提速：vosk 的 cffi 扩展首次导入约 1.8s，但只在批改录音时才用。
#   用 find_spec 判断包是否存在（不加载 DLL），实际用到时在下面两个函数里导入。
#   同样乐观置 True（见 BGE 段注释）：导入失败由 recognize_audio_file() /
#   load_vosk_model() 里的 try/except 兜底，不用 find_spec 猜。
VOSK_AVAILABLE = True
Model = None
KaldiRecognizer = None

_boot_tick("正在加载界面组件…")
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *

# 单色线性图标用内联 SVG 渲染（零体积、不依赖图标字体）。
# QtSvg 是 PyQt5 自带模块；万一缺失就降级成纯色圆点，绝不能因此启动失败。
try:
    from PyQt5.QtSvg import QSvgRenderer as _QSvgRenderer
except Exception:      # pragma: no cover
    _QSvgRenderer = None

# ------------------ Windows 键屏蔽（模考全屏锁定用）------------------
# Python 3.14 的 ctypes.wintypes 不再保证暴露 LRESULT/WPARAM/HHOOK 等别名，
# 这里用与平台位宽一致的基础类型自行定义，避免 AttributeError/OverflowError。
def _wintype(name, fallback):
    return getattr(ctypes.wintypes, name, fallback)

_LRESULT = _wintype("LRESULT", ctypes.c_ssize_t)
_WPARAM = _wintype("WPARAM", ctypes.c_size_t)
_LPARAM = _wintype("LPARAM", ctypes.c_ssize_t)
_HHOOK = _wintype("HHOOK", ctypes.c_void_p)
_HINSTANCE = _wintype("HINSTANCE", ctypes.c_void_p)
_DWORD = _wintype("DWORD", ctypes.c_uint32)
_BOOL = _wintype("BOOL", ctypes.c_int)
_ULONG_PTR = ctypes.c_size_t

# 永久保留已卸载的 ctypes 钩子回调对象（见 WindowsKeyBlocker.uninstall 注释）
_KEEPALIVE_HOOK_CALLBACKS = []


class WindowsKeyBlocker:
    """通过底层键盘钩子屏蔽系统级快捷键，仅用于模考模式锁定：
    - 左右 Windows 键（含 Win+L）
    - Alt 键（含 Alt+Tab / Alt+Esc / Alt+F4 / 菜单激活）
    - Tab 键（防止焦点跳出与 Alt+Tab 切换窗口）
    注意：钩子在安装它的线程（主线程）的消息循环中生效，屏蔽期间均不可触发，
    考试结束/退出时必须 uninstall。"""
    _VK_LWIN = 0x5B
    _VK_RWIN = 0x5C
    _VK_MENU = 0x12   # Alt
    _VK_TAB = 0x09    # Tab
    _WH_KEYBOARD_LL = 13
    _BLOCK_KEYS = (_VK_LWIN, _VK_RWIN, _VK_MENU, _VK_TAB)

    class KBDLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("vkCode", _DWORD),
            ("scanCode", _DWORD),
            ("flags", _DWORD),
            ("time", _DWORD),
            ("dwExtraInfo", ctypes.POINTER(_ULONG_PTR)),
        ]

    def __init__(self):
        self._user32 = ctypes.windll.user32
        # 显式声明 API 返回类型，避免 64 位下默认 c_int 截断导致 OverflowError
        self._user32.SetWindowsHookExW.restype = _HHOOK
        self._user32.UnhookWindowsHookEx.restype = _BOOL
        self._user32.UnhookWindowsHookEx.argtypes = [_HHOOK]
        self._user32.CallNextHookEx.restype = _LRESULT
        self._user32.CallNextHookEx.argtypes = [_HHOOK, ctypes.c_int, _WPARAM, _LPARAM]
        self._hook = None
        self._proc = None

    def _callback(self, nCode, wParam, lParam):
        try:
            if nCode == 0:
                kbd = ctypes.cast(lParam, ctypes.POINTER(self.KBDLLHOOKSTRUCT)).contents
                if kbd.vkCode in self._BLOCK_KEYS:
                    return 1  # 拦截，阻止系统响应
        except Exception:
            pass
        # hhk 参数在现代 Windows 上被忽略，传 None 避免 self._hook int 溢出
        return self._user32.CallNextHookEx(None, nCode, wParam, lParam)

    def install(self):
        if self._hook:
            return
        # 64 位下回调返回类型必须是 LRESULT（c_ssize_t），不能是 c_int
        self._proc = ctypes.WINFUNCTYPE(
            _LRESULT, ctypes.c_int, _WPARAM, _LPARAM
        )(self._callback)
        self._hook = self._user32.SetWindowsHookExW(self._WH_KEYBOARD_LL, self._proc, None, 0)
        if not self._hook:
            raise ctypes.WinError()

    def uninstall(self):
        if self._hook:
            self._user32.UnhookWindowsHookEx(self._hook)
            self._hook = None
            # ⚠️ 不要直接让 self._proc 被 GC。ctypes 回调对象就是交给 Windows 的函数指针，
            # 全局钩子（WH_KEYBOARD_LL）在「卸载」与「最后一次回调」之间存在竞态，
            # 一旦回调对象被释放后 Windows 再调用它 → 跳到已释放内存 → 直接闪退（无 traceback）。
            # 这里把引用永久留在模块级列表里，用一点点常驻内存换掉这一整类崩溃。
            if self._proc is not None:
                _KEEPALIVE_HOOK_CALLBACKS.append(self._proc)
                self._proc = None

# ------------------ 全局配置 ------------------
# ❗11-14 写入权限修复：用户可写数据（settings/history/recordings/题库下载）统一放在
#   「可写数据根」_DATA_DIR——程序目录可写（便携/自装 D 盘等）就地放（行为与旧版一致，
#   老数据无缝沿用）；装在 Program Files 等不可写位置时自动退 %LOCALAPPDATA%\SoloTalk，
#   并把旧目录里的历史数据一次性搬过去。普通权限用户从此批改/录音/存历史都不会再失败。
def _pick_data_root():
    try:
        os.makedirs(_BASE_DIR, exist_ok=True)
        probe = os.path.join(_BASE_DIR, ".solotalk_write_test")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("1")
        os.remove(probe)
        return _BASE_DIR
    except Exception:
        pass
    base = os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), "AppData", "Local")
    root = os.path.join(base, "SoloTalk")
    try:
        os.makedirs(root, exist_ok=True)
    except Exception:
        pass
    return root


_DATA_DIR = _pick_data_root()
print(f"[DATA] 可写数据根: {_DATA_DIR}"
      + ("" if _DATA_DIR == _BASE_DIR else "（程序目录不可写，已重定向）"))


def _migrate_legacy_data():
    """旧版把数据写在程序目录；本次若重定向到 LOCALAPPDATA，把旧数据一次性搬过去。"""
    if _DATA_DIR == _BASE_DIR:
        return
    import shutil
    for name in (SETTINGS_FILE, "history", "recordings", "题库下载"):
        src = os.path.join(_BASE_DIR, name)
        dst = os.path.join(_DATA_DIR, name)
        try:
            if not os.path.exists(src) or os.path.exists(dst):
                continue
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
            print(f"[DATA] 已迁移旧数据: {name} -> {_DATA_DIR}")
        except Exception as e:
            print(f"[DATA] 迁移 {name} 失败（不影响使用）: {e}")


MODEL_PATH = _resolve_model_dir("vosk-model-small-en-us-0.15")
RECORDINGS_DIR = os.path.join(_DATA_DIR, "recordings")   # ❗11-14 起为绝对路径
HISTORY_DIR = os.path.join(_DATA_DIR, "history")
# 创意工坊「题库」下载的题目包落盘目录（与 recordings/、history/ 同级，位于可写数据根）
WORKSHOP_DIR = os.path.join(_DATA_DIR, "题库下载")
SAMPLE_RATE = 16000
TTS_TIMEOUT = 30

# 用户偏好（是否在启动时自动检查更新）；存 JSON，失败一律静默降级为默认值
SETTINGS_FILE = "solotalk_settings.json"
_migrate_legacy_data()   # ❗必须在 SETTINGS_FILE 定义之后调用（迁移清单里有它）


def _settings_path():
    """偏好设置文件的落盘位置：跟随可写数据根（旧版是 exe 同级）。"""
    if getattr(sys, "frozen", False):
        return os.path.join(_DATA_DIR, SETTINGS_FILE)
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), SETTINGS_FILE)


def _load_settings():
    """读取偏好设置；文件不存在/损坏时返回 {}（调用方用默认值）。

    兼容旧版：新位置没有时，再试着读 exe 同级的旧文件（只读不写，迁移函数会搬）。
    """
    for path in (_settings_path(), _resolve_resource_file(SETTINGS_FILE)):
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception as e:
            print(f"[SETTINGS] 读取失败({path})，使用默认值: {e}")
    return {}


def _save_settings(data):
    """写入偏好设置（跟随可写数据根，Program Files 下也能写）；失败静默，不影响使用。"""
    try:
        with open(_settings_path(), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        print(f"[SETTINGS] 保存失败: {e}")
        return False

# ================== 模型/组件管理：存放路径 · 状态检查 · 按需下载 ==================
# 背景：vosk 模型(~39MB) + BGE 模型(~133MB) + mpv(libmpv-2.dll, ~115MB) 合计近 290MB，
#   以前随安装包一起分发（产物 ~900MB）。现在改为**首次启动按需下载**：
#   · 安装包只带程序本体；
#   · 三个组件共用一套「路径解析 → 状态检查 → 下载（进度/重试/断点续传）→ 安装校验」；
#   · UI 两处消费：首次启动向导 & 「更多 → 模型检查」。
# 存放根目录 model_root 默认 = 程序目录（与 recordings/history 同层）；程序目录不可写时
# （装在 Program Files 等）自动退到 %LOCALAPPDATA%\SoloTalk\models；用户可改成任意目录，
# 改完立即逐个校验。
MODEL_ROOT_KEY = "model_root"          # 设置项：模型存放根目录
MODEL_DIRS_KEY = "model_dirs"          # 设置项：单组件覆盖根目录 {key: root}（优先于 model_root）
COMPONENT_DIRS = {                     # 组件 → 在根目录下的子目录名
    "vosk": "vosk-model-small-en-us-0.15",
    "bge":  "bge-small-en-v1.5",
    "mpv":  "mpv_dll",
}
COMPONENT_ORDER = ("mpv", "vosk", "bge")
# 组件 → 下载项 label 的首词（_download_with_retry 的 label），用于按组件回显「最终下载源」
_COMPONENT_SRC_TOKEN = {"mpv": "libmpv", "vosk": "Vosk", "bge": "BGE"}
_MPV_PKG_DIRNAME = "mpv_pkg"              # 安装包内置的 mpv 压缩包目录（7z + 7zr.exe）
COMPONENT_META = {
    "mpv":  {"name": "mpv 播放组件",       "desc": "Part A 视频与全部音频播放（必需）",
             "required": True,  "size_hint": "约 115 MB", "home": "https://github.com/zhongfly/mpv-winbuild/releases"},
    "vosk": {"name": "Vosk 语音识别模型",  "desc": "录音转文字（离线 STT，批改必需）",
             "required": True,  "size_hint": "约 39 MB",
             "home": "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"},
    # ❗2026-10-31 起 required=False：**不挡启动**，进软件后后台静默下载（右下角小提示）。
    #   它只影响 Part B/C 的语义相似度打分，没装好会回退关键词匹配（能做题，只是分粗一点）；
    #   133MB 在慢网下要等几十秒，没必要让用户盯着进度条才能进软件。
    "bge":  {"name": "BGE 语义模型",       "desc": "Part B/C 语义相似度评分（后台自动下载）",
             "required": False, "size_hint": "约 133 MB", "home": "https://hf-mirror.com/Xenova/bge-small-en-v1.5"},
}


def _human_size(n):
    """字节数 → 易读文本（MB 为主，模型文件都在 MB 量级）。"""
    try:
        n = float(n)
    except Exception:
        return "—"
    if n >= 1024 * 1024 * 1024:
        return f"{n / 1073741824:.2f} GB"
    if n >= 1024 * 1024:
        return f"{n / 1048576:.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{int(n)} B"


_DIR_SIZE_CACHE = {}


def _dir_size(path):
    """目录总大小（任一文件读不到就跳过，不抛异常）。

    ❗11-14 启动提速：component_status() 启动期被调用 6~7 次，每次递归遍历
    68MB 的 vosk / 566MB 的 bge 目录在机械盘上很贵。进程内缓存结果，
    组件下载完会由 refresh_runtime_paths() 清空缓存再重算。
    """
    try:
        cached = _DIR_SIZE_CACHE.get(path)
        if cached is not None:
            return cached
    except Exception:
        pass
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except Exception:
                    pass
    except Exception:
        pass
    try:
        _DIR_SIZE_CACHE[path] = total
    except Exception:
        pass
    return total


def _is_writable_dir(path):
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".solotalk_write_test")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("1")
        os.remove(probe)
        return True
    except Exception:
        return False


def _localappdata_root():
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    return os.path.join(base, "SoloTalk", "models")


_MODEL_ROOT_CACHE = {"path": None}


def get_model_root(refresh=False):
    """模型存放根目录：① 用户设置 ② 程序目录 ③ %LOCALAPPDATA%\\SoloTalk\\models。"""
    if _MODEL_ROOT_CACHE["path"] and not refresh:
        return _MODEL_ROOT_CACHE["path"]
    saved = ""
    try:
        saved = str(_load_settings().get(MODEL_ROOT_KEY, "") or "").strip()
    except Exception as e:
        print(f"[MODEL] 读取存放路径设置失败：{e}")
    if saved and os.path.isdir(saved):
        root = saved
    elif _DATA_DIR == _BASE_DIR:
        root = _BASE_DIR      # 程序目录可写（与 history/recordings 同层，旧行为）
    else:
        root = _localappdata_root()   # Program Files 等 → %LOCALAPPDATA%\SoloTalk\models
        try:
            os.makedirs(root, exist_ok=True)
        except Exception:
            pass
    _MODEL_ROOT_CACHE["path"] = root
    return root


def set_model_root(path):
    """修改模型存放根目录 → 写设置 + 刷新运行时路径。返回 (是否成功, 说明)。"""
    path = (path or "").strip().strip('"')
    if not path:
        return False, "路径为空"
    if not os.path.isdir(path):
        return False, f"目录不存在：{path}"
    st = _load_settings()
    st[MODEL_ROOT_KEY] = path
    if not _save_settings(st):
        return False, "设置写入失败（程序目录可能不可写）"
    _MODEL_ROOT_CACHE["path"] = path
    refresh_runtime_paths()
    print(f"[MODEL] 模型存放根目录已改为: {path}")
    return True, f"已切换到 {path}（已重新校验）"


def _component_roots():
    """单组件覆盖根目录（key → root）。读不到就是空 dict。"""
    try:
        d = _load_settings().get(MODEL_DIRS_KEY) or {}
        return {str(k): str(v) for k, v in d.items() if isinstance(v, str) and v.strip()}
    except Exception as e:
        print(f"[MODEL] 读取单组件路径失败：{e}")
        return {}


def get_component_root(key):
    """该组件实际用的根目录：单组件设置优先，其次全局 model_root。"""
    try:
        p = _component_roots().get(key, "").strip()
        if p and os.path.isdir(p):
            return p
    except Exception:
        pass
    return get_model_root()


def set_component_root(key, path):
    """给单个组件单独指定存放位置（覆盖全局 model_root）。返回 (是否成功, 说明)。"""
    path = (path or "").strip().strip('"')
    if not path:
        return False, "路径为空"
    if not os.path.isdir(path):
        return False, f"目录不存在：{path}"
    # 用户直接选到了「模型目录本身」（目录名就是标准名 / 里面已经是该组件）→
    # 记它的**上一层**，这样 component_dir() 拼出来仍是用户选的那个目录
    norm = os.path.normpath(path)
    if os.path.basename(norm) == COMPONENT_DIRS[key] or _component_valid(key, norm):
        parent = os.path.dirname(norm)
        if parent and os.path.isdir(parent):
            path = parent
    st = _load_settings()
    dirs = st.get(MODEL_DIRS_KEY) or {}
    dirs[key] = path
    st[MODEL_DIRS_KEY] = dirs
    if not _save_settings(st):
        return False, "设置写入失败（程序目录可能不可写）"
    refresh_runtime_paths()
    print(f"[MODEL] 组件 {key} 存放位置已改为: {path} → {component_dir(key)}")
    return True, f"已切换到 {component_dir(key)}（已重新校验）"


def clear_component_root(key):
    """取消单组件覆盖，回到全局 model_root。"""
    st = _load_settings()
    dirs = st.get(MODEL_DIRS_KEY) or {}
    if key in dirs:
        dirs.pop(key)
        if dirs:
            st[MODEL_DIRS_KEY] = dirs
        else:
            st.pop(MODEL_DIRS_KEY, None)      # 全清完了就别留个空 dict
        _save_settings(st)
    refresh_runtime_paths()
    return True, f"{COMPONENT_META[key]['name']} 已恢复使用统一存放路径"


def component_dir(key):
    """组件目录（随 model_root / 单组件设置变化，调用方每次取，不要缓存）。"""
    return os.path.join(get_component_root(key), COMPONENT_DIRS[key])


def _component_valid(key, d):
    """目录里是否真有可用的组件（只查文件，不做加载）。"""
    try:
        if key == "vosk":
            return (os.path.isfile(os.path.join(d, "am", "final.mdl"))
                    and os.path.isdir(os.path.join(d, "graph")))
        if key == "bge":
            return (os.path.isfile(os.path.join(d, "model_optimized.onnx"))
                    or os.path.isfile(os.path.join(d, "onnx", "model.onnx")))
        if key == "mpv":
            p = os.path.join(d, "libmpv-2.dll")
            return os.path.isfile(p) and os.path.getsize(p) > 1024 * 1024
    except Exception:
        return False
    return False


def _bundled_candidates(key):
    """打包内置的候选目录（spec 的 datas 会把模型塞到 _internal 下，而 model_root 是 exe 目录）。"""
    name = COMPONENT_DIRS[key]
    out = []
    for b in (_INTERNAL_DIR, _BASE_DIR, _SCRIPT_DIR):
        if b:
            d = os.path.join(b, name)
            if d not in out:
                out.append(d)
    return out


def resolve_component_dir(key):
    """实际生效的目录：先看 model_root（用户指定 / 下载落点），再退回安装包内置的那一套。
    这样打包内置的 vosk 模型能被认出来，用户就不会被要求再下一遍。"""
    d = component_dir(key)
    if _component_valid(key, d):
        return d
    for alt in _bundled_candidates(key):
        if _component_valid(key, alt):
            return alt
    return d


def _mpv_search_dirs():
    """libmpv-2.dll 的候选目录（按优先级）：模型根目录 → 程序目录 → _internal → 脚本目录。"""
    bases, seen = [], set()
    # 单组件单独指定的位置优先（用户可能把 mpv 单独放到别的盘）
    for b in (get_component_root("mpv"), get_model_root(), _BASE_DIR, _INTERNAL_DIR, _SCRIPT_DIR):
        if b and b not in seen:
            seen.add(b)
            bases.append(b)
    out = []
    for b in bases:
        for sub in ("mpv_dll", "mpv"):
            d = os.path.join(b, sub)
            if d not in out:
                out.append(d)
    return out


# ---------------- mpv：Vulkan loader 随包分发 + 加载失败的真实原因 ----------------
# shinchiro 20260808 起的 libmpv-2.dll 把 vulkan-1.dll 改成**硬导入**（12 个 vk* 符号，
# delay-import 目录为空）。Vulkan loader 由显卡驱动 / Vulkan Runtime 提供，不是 Windows 自带：
# 用「Microsoft 基本显示适配器」或老驱动的机器，LoadLibrary 在 mpv 任何代码跑之前就拒绝
# （python-mpv 抛 OSError，__cause__ 里带 winerror=126），现象是「dll 明明在却加载不了」。
# python-mpv 用 LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR → 把 loader 放到 libmpv-2.dll 同目录即可。
_VULKAN_LOADER_NAME = "vulkan-1.dll"
_VULKAN_LOADER_MIN = 100 * 1024
_MPV_LOAD_ERROR = None    # 见 _init_mpv_backend()：{code,title,hint,advice,dll,kind,text}

# Windows 错误码 → (简短原因, 解释, 可操作建议)。126 是这次两台机器最常见的那个。
_MPV_WINERR = {
    126: ("缺少依赖 DLL",
          "libmpv-2.dll 依赖的系统组件没找齐。最常见是 vulkan-1.dll（显卡驱动 / Vulkan Runtime 才有），Win7/8.1 还会缺 UCRT / WinRT 接口集。",
          "请确认 mpv_dll 目录里有随包分发的 vulkan-1.dll；仍失败请安装或更新显卡驱动（或 LunarG Vulkan Runtime）后重启，并确认系统是 Win10/11 64 位。"),
    127: ("缺少 DLL 接口",
          "系统自带的 DLL 版本过旧，缺少 libmpv 需要的接口（常见于 Win7/8.1 或精简版系统）。",
          "升级到 Windows 10/11 64 位，或补齐最新 UCRT / 显卡驱动后重试。"),
    5: ("访问被拒绝",
        "Windows 或安全软件阻止加载 libmpv-2.dll（QQ / 微信传来的压缩包常带「网络来源」锁定标记）。",
        "右键 libmpv-2.dll → 属性 → 解除锁定；把整个 SoloTalk 文件夹加入 Defender / 杀软白名单；必要时用管理员身份运行，或移到 C 盘根目录（全英文、无空格）。"),
    193: ("DLL 位数不匹配或文件损坏",
          "libmpv-2.dll 不是有效的 64 位 DLL，或下载 / 解压不完整。",
          "到「更多 → 模型检查」重新下载一次 mpv 组件。"),
    1114: ("DLL 初始化失败",
           "libmpv 初始化被系统拒绝，多为安全软件拦截或显卡驱动异常。",
           "给 SoloTalk 文件夹加白名单并重启；仍失败请更新显卡驱动。"),
}


def _vulkan_loader_source():
    """随包的 vulkan-1.dll 在哪：mpv_pkg/（和 7z 同目录）→ 本机 System32（开发机兜底）。"""
    for d in _mpv_pkg_dirs():
        p = os.path.join(d, _VULKAN_LOADER_NAME)
        try:
            if os.path.isfile(p) and os.path.getsize(p) > _VULKAN_LOADER_MIN:
                return p
        except Exception:
            pass
    windir = os.environ.get("WINDIR") or "C:/Windows"
    p = os.path.join(windir, "System32", _VULKAN_LOADER_NAME)
    try:
        if os.path.isfile(p) and os.path.getsize(p) > _VULKAN_LOADER_MIN:
            return p
    except Exception:
        pass
    return None


def _ensure_vulkan_loader(dll_dir):
    """把 vulkan-1.dll 放到 libmpv-2.dll 同目录。

    ❗每次启动都跑：覆盖安装旧包的用户，mpv_dll 里已有 dll 但没 loader，靠这里自动补上，
    不需要手删 mpv_dll。拷贝失败只记日志，绝不阻断启动。
    """
    if sys.platform != "win32" or not dll_dir:
        return False
    dst = os.path.join(dll_dir, _VULKAN_LOADER_NAME)
    try:
        if os.path.isfile(dst) and os.path.getsize(dst) > _VULKAN_LOADER_MIN:
            return True
        src = _vulkan_loader_source()
        if not src:
            print(f"[MPV] 未找到 {_VULKAN_LOADER_NAME}（包里和 System32 都没有）"
                  f"→ 没显卡驱动的机器可能加载失败")
            return False
        shutil.copy2(src, dst)
        print(f"[MPV] 已补 Vulkan loader：{dst}  ←  {src}")
        return True
    except Exception as e:
        print(f"[MPV] 补 Vulkan loader 失败（不阻断启动）：{e}")
        return False


def _mpv_winerror(exc):
    """python-mpv 把 ctypes.CDLL 的原始 OSError 挂在 __cause__ 上，Windows 错误码在那里。"""
    e, n = exc, 0
    while e is not None and n < 6:
        code = getattr(e, "winerror", None)
        if code:
            return int(code)
        e = getattr(e, "__cause__", None) or getattr(e, "__context__", None)
        n += 1
    return None


def _mpv_dialog_message():
    """启动弹窗的一句话结论（不再说「找不到 libmpv」）。"""
    err = _MPV_LOAD_ERROR or {}
    if err.get("kind") == "missing":
        return "未找到可用的 libmpv-2.dll，播放功能无法启动。"
    code = err.get("code")
    if code:
        return (f"libmpv-2.dll 已找到，但 Windows 无法加载"
                f"（错误码 {code}：{err.get('title', '原因未知')}）。")
    return "libmpv-2.dll 已找到，但 Windows 无法加载（真实原因已写入诊断日志）。"


def _mpv_failure_text(include_head=True):
    """给启动弹窗 / PracticePage 的 RuntimeError 用的人话说明。"""
    err = _MPV_LOAD_ERROR or {}
    lines = []
    if include_head:
        lines.append(_mpv_dialog_message())
    for key in ("hint", "advice"):
        if err.get(key):
            lines.append((("处理建议：" + err[key]) if key == "advice" else err[key]))
    if err.get("dll"):
        lines.append("文件位置：" + str(err["dll"]).replace("\\", "/"))
    lines.append("诊断日志：" + str(_diag_project_log).replace("\\", "/"))
    return "\n".join(lines)


def _mpv_marker_path(d):
    """记录「这份 dll 来自哪个 7z」的小标记文件（用来识别老版本留下的 v3 dll）。"""
    return os.path.join(d, "_mpv_src.txt")


def _mpv_dll_stale(d):
    """这个 mpv_dll 目录里的 dll 该不该作废重装？

    - 标记写着 v2/v3 → 一律重装成通用版（老 CPU 加载 v3 会 0xC000001D 崩）；
    - 没有标记（2.5 及更早装的 / 用户自己放的）→ 只有确认 CPU 支持 AVX2 才敢留。
    """
    try:
        with open(_mpv_marker_path(d), "r", encoding="utf-8") as f:
            txt = f.read()
    except Exception:
        return not _cpu_supports_avx2()
    if "-v3-" in txt:                     # AVX2 版 → CPU 撑不住就换掉
        return not _cpu_supports_avx2()
    if "-v2-" in txt:                     # v2 要 SSE4.2，连 AVX 都没开的机器肯定不行
        return not _cpu_has_avx()
    return False


def _find_mpv_dll():
    """返回找到的 libmpv-2.dll 完整路径（含其所在目录），找不到返回 (None, None)。"""
    for d in _mpv_search_dirs():
        try:
            p = os.path.join(d, "libmpv-2.dll")
            if os.path.isfile(p) and os.path.getsize(p) > 1024 * 1024:
                if _mpv_dll_stale(d):
                    print(f"[MPV] 跳过 {d}：这份 libmpv 在当前 CPU 上可能加载不了"
                          f"（AVX2 版或没有版本标记）→ 重装通用版")
                    continue
                return p, d
        except Exception:
            continue
    return None, None


def _mpv_version_text():
    """mpv 版本信息：优先客户端 API 版本（major.minor），拿不到就退回文件大小。"""
    dll, _d = _find_mpv_dll()
    size_txt = _human_size(os.path.getsize(dll)) if dll and os.path.isfile(dll) else "—"
    ver = ""
    try:
        if MPV_AVAILABLE and mpv is not None:
            raw = int(getattr(mpv, "MPV_VERSION", 0) or 0)
            if raw:
                ver = f"libmpv API {raw >> 16}.{raw & 0xFFFF}"
    except Exception:
        ver = ""
    return (f"{ver} · {size_txt}" if ver else f"dll {size_txt}"), dll


def component_status(key):
    """统一状态查询：{"ok","name","path","version","detail","required","size_hint","home"}。"""
    meta = COMPONENT_META[key]
    st = {"key": key, "name": meta["name"], "desc": meta["desc"], "required": meta["required"],
          "size_hint": meta["size_hint"], "home": meta["home"],
          "ok": False, "path": "", "version": "—", "detail": ""}
    try:
        st["custom"] = bool(_component_roots().get(key, "").strip())
    except Exception:
        st["custom"] = False
    try:
        if key == "vosk":
            d = resolve_component_dir("vosk")
            st["path"] = d
            ok = (os.path.isfile(os.path.join(d, "am", "final.mdl"))
                  and os.path.isdir(os.path.join(d, "graph")))
            st["ok"] = ok
            st["version"] = "vosk-model-small-en-us-0.15"
            st["detail"] = (f"占用 {_human_size(_dir_size(d))}" if ok
                            else "缺少 am/final.mdl 或 graph/ → 无法转写录音")
            if ok and d != component_dir("vosk"):
                st["detail"] += "（安装包内置）"
            if not VOSK_AVAILABLE:
                st["detail"] = "Python 包 vosk 未安装（pip install vosk）"
        elif key == "bge":
            d = resolve_component_dir("bge")
            st["path"] = d
            # 启动时顺手去重：旧版 copy2 留下的重复原件会白占额外 126MB
            onnx = _bge_consolidate(d)
            # 只读安装目录（内置模型）合并会失败，此时仍按「有一份即可用」判定
            st["ok"] = bool(onnx) or os.path.isfile(os.path.join(d, "onnx", "model.onnx"))
            # 版本号只用于显示；不为它把 onnxruntime 拖进启动链路
            _ort = _ORT_VERSION
            st["version"] = f"bge-small-en-v1.5 · onnxruntime {_ort}"
            st["detail"] = (f"占用 {_human_size(_dir_size(d))}" if st["ok"]
                            else "缺少 model_optimized.onnx → Part B/C 回退关键词匹配")
            if st["ok"] and d != component_dir("bge"):
                st["detail"] += "（安装包内置）"
            if st["ok"] and not _FASTEMBED_AVAILABLE:
                st["detail"] += "（fastembed 不可用，语义评分不生效）"
        elif key == "mpv":
            dll, d = _find_mpv_dll()
            st["path"] = d or component_dir("mpv")
            st["ok"] = bool(dll)
            ver, _ = _mpv_version_text()
            st["version"] = ver
            st["detail"] = "可播放视频/音频" if st["ok"] else "缺少 libmpv-2.dll → 无法播放"
            if st["ok"] and not MPV_AVAILABLE and _MPV_LOAD_ERROR:
                # 文件在、但 Windows 加载失败：别再显示「可播放」误导用户
                st["detail"] = _mpv_dialog_message()
            if not st["ok"]:
                _bz = _find_bundled_mpv_7z()
                if _bz:
                    st["detail"] = ("安装包已带压缩包（首次启动本地解压，无需联网）"
                                    f"：{os.path.basename(_bz)}")
    except Exception as e:
        st["detail"] = f"检查失败：{e}"
    return st


def refresh_runtime_paths():
    """model_root 变化或组件装好后调用：刷新全局路径 + 重新探测 mpv + 丢弃 BGE 缓存实例。"""
    global MODEL_PATH, _BGE_MODEL_DIR, _bge_embedder
    _DIR_SIZE_CACHE.clear()      # 组件刚装好，目录大小要重算
    MODEL_PATH = resolve_component_dir("vosk")
    _BGE_MODEL_DIR = resolve_component_dir("bge")
    _bge_embedder = None          # 下次评分时按新目录重建
    refresh_mpv_backend()


def refresh_mpv_backend():
    """重新定位 libmpv-2.dll 并（必要时）导入 python-mpv。"""
    global _MPV_DLL_DIR
    _MPV_DLL_DIR = None
    _init_mpv_backend()
    # 注：mpv 模块已在 sys.modules 里时不会重新加载（dll 句柄沿用首次找到的那份），
    # 这在「已装好 mpv 后仅换存放目录」的极端场景下才可能出现，重启程序即可生效。
    print(f"[MODEL] 播放后端刷新：MPV_AVAILABLE={MPV_AVAILABLE} dir={_MPV_DLL_DIR}")


# ---------------------------- 下载（进度 / 重试 / 断点续传） ----------------------------
# 三个组件的下载地址集中在这里，日后换 CDN / 自建镜像只改这一块。
_DOWNLOAD_UA = "SoloTalk Desktop (Windows)"
VOSK_MODEL_ZIP_URLS = [
    "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
]
_BGE_HF_HOSTS = ["https://hf-mirror.com", "https://huggingface.co"]
_BGE_REPO = "Xenova/bge-small-en-v1.5"
_BGE_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json",
              "special_tokens_map.json", "vocab.txt", "quantize_config.json",
              "onnx/model.onnx"]


def _bge_consolidate(d):
    """BGE 模型在磁盘上只保留根目录一份 model_optimized.onnx（省 126MB）。

    旧版 _install_bge 用 shutil.copy2 把下载的 onnx/model.onnx 复制到根目录，
    两份字节完全相同（SHA256 一致）却各占 133MB。现在统一成一份：
      · 只有原件            → 移动为根目录那份（不再复制）
      · 两份都在            → 删掉原件，保留根目录那份
      · 根目录那份是空文件  → 用原件覆盖
    顺手收掉空的 onnx/ 目录。失败静默（只读安装目录等），不影响评分 / 启动。
    返回根目录模型路径；确实没有可用模型则返回 None。
    """
    if not d or not os.path.isdir(d):
        return None
    dst = os.path.join(d, "model_optimized.onnx")
    raw = os.path.join(d, "onnx", "model.onnx")
    try:
        if os.path.isfile(raw):
            if not os.path.isfile(dst) or os.path.getsize(dst) == 0:
                os.replace(raw, dst)     # 同盘移动 + 可覆盖，原子操作
                print("[BGE] 已把 onnx/model.onnx 移动为 model_optimized.onnx")
            else:
                os.remove(raw)
                print("[BGE] 已删除重复的 onnx/model.onnx（只保留根目录一份）")
        onnx_dir = os.path.dirname(raw)
        if os.path.isdir(onnx_dir) and not os.listdir(onnx_dir):
            os.rmdir(onnx_dir)
    except Exception as e:
        print(f"[BGE] 合并模型文件失败（不影响使用）: {e}")
    try:
        return dst if os.path.isfile(dst) and os.path.getsize(dst) > 0 else None
    except Exception:
        return None


_MPV_RELEASES_API = "https://api.github.com/repos/zhongfly/mpv-winbuild/releases?per_page=5"
# mpv 官方 Windows 构建同时托管在 SourceForge，且 **历史版本永久保留**（GitHub 的旧 release
# 会被清理，写死的 GitHub 直链过一阵就 404）。国内实测 SF 比 GitHub 直连稳得多 → 放在首位。
_MPV_SF_RSS = "https://sourceforge.net/projects/mpv-player-windows/rss?path=/libmpv"
_MPV_SF_DL = "https://downloads.sourceforge.net/project/mpv-player-windows/libmpv/{name}"
_MPV_VARIANT = "x86_64"      # ❗通用版：不带 -v2/-v3，任何 x64 CPU 都能跑
# 兜底：SF 上确认存在的一版（SF 不清旧文件，所以这条不会失效；同样取通用版）
_MPV_SF_FALLBACK_NAME = "mpv-dev-x86_64-20261030-git-8e5a96fc45.7z"
_MPV_SF_FALLBACK_NAME_V3 = "mpv-dev-x86_64-v3-20261018-git-01e2533f31.7z"
# GitHub 直连不通时的代理前缀（第三方，仅作备选）
_MPV_GH_PROXIES = ["https://gh-proxy.com/"]
_7Z_TOOL_URLS = ["https://www.7-zip.org/a/7zr.exe",
                 "https://downloads.sourceforge.net/project/sevenzip/7-Zip/24.09/7zr.exe"]


def _http_head_size(url, timeout=15):
    """取文件大小（用于进度显示与体积预估）；失败返回 0。"""
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": _DOWNLOAD_UA})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return int(r.headers.get("Content-Length") or 0)
    except Exception:
        return 0


def _finalize_download(tmp, dest):
    """.part → 正式文件。Windows 上杀软可能在刚写完的瞬间占用文件（WinError 32），
    所以先重试几次 os.replace，实在不行退化为「复制 + 删除」。"""
    for _i in range(6):
        try:
            os.replace(tmp, dest)
            return
        except Exception as e:
            print(f"[MODEL] 落盘重试 {_i + 1}/6：{e}")
            time.sleep(0.4)
    shutil.copy2(tmp, dest)
    try:
        os.remove(tmp)
    except Exception:
        pass


# 更新包分段并发下载：GitHub release 与部分加速代理会限制**单连接**速率
# （实测直连 0.1~0.3 MB/s），切 4 段各自 Range 后能叠加到 1 MB/s 以上。
# ❗只给更新包用：组件下载是「不同服务器各一个线程」，同一主机再分块反而更慢（见 ModelSetupWorker 注释）。
_UPDATE_PARTS = 4
_UPDATE_PART_MIN = 8 << 20      # < 8MB 不值得分段，握手/合并开销盖过收益
_UPDATE_PART_MAX = 8


def _range_probe(url, timeout=12):
    """探测 (总字节数, 是否支持 Range)。用 `Range: bytes=0-0` 而不是 HEAD：
    部分加速代理不实现 HEAD，但 Range 是断点续传的必备能力，探测结果更贴近实际。"""
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": _DOWNLOAD_UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            code = getattr(r, "status", 0)
            cr = str(r.headers.get("Content-Range") or "")
            if code == 206 and "/" in cr:
                try:
                    return int(cr.rsplit("/", 1)[1]), True
                except Exception:
                    return 0, False
            try:
                ln = int(r.headers.get("Content-Length") or 0)
            except Exception:
                ln = 0
            return ln, False
    except Exception as e:
        print(f"[DL] Range 探测失败 {urllib.parse.urlparse(url).netloc} → {type(e).__name__}: {e}")
        return 0, False


def _http_download_parts(url, dest, parts=None, progress=None, cancel=None, timeout=30):
    """同一个文件切 N 段并发下载（每段独立 Range 请求），下完顺序合并。

    返回 True = dest 已就绪；返回 False = **别走这条路**，调用方应回退单流
    `_http_download`。原则：并发只能更快，绝不能把「本来能下」变成「完全下不了」。

    段文件为 `dest.p{i}`：中途取消/断网后重跑会从各段末尾接着下，不会白下。
    """
    total, ranged = _range_probe(url)
    if not ranged or total < _UPDATE_PART_MIN:
        return False
    n = _UPDATE_PARTS if parts is None else int(parts)
    n = max(2, min(n, _UPDATE_PART_MAX))
    span = max(1 << 20, total // n)          # 每段至少 1MB
    segs = []
    for i in range(n):
        start = i * span
        if start >= total:
            break
        segs.append({"idx": i, "start": start,
                     "end": min(total - 1, start + span - 1),
                     "have": 0, "err": "", "no_range": False})
    if len(segs) < 2:
        return False
    for sg in segs:
        p = f"{dest}.p{sg['idx']}"
        sg["path"] = p
        have = os.path.getsize(p) if os.path.isfile(p) else 0
        need = sg["end"] - sg["start"] + 1
        if have > need:                       # 异常残留，丢掉重来
            try:
                os.remove(p)
            except Exception:
                pass
            have = 0
        sg["have"] = have
    lock = threading.Lock()
    abort = threading.Event()
    host = urllib.parse.urlparse(url).netloc
    print(f"[DL] 分段下载：{len(segs)} 段 · {total / 1048576:.1f} MB · {host}")

    def _worker(sg):
        try:
            pos = sg["start"] + sg["have"]
            if pos > sg["end"]:
                return
            req = urllib.request.Request(url, headers={
                "User-Agent": _DOWNLOAD_UA,
                "Range": f"bytes={pos}-{sg['end']}"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if getattr(r, "status", 0) != 206:
                    sg["err"] = f"源不支持分段（HTTP {getattr(r, 'status', '?')}）"
                    sg["no_range"] = True
                    abort.set()
                    return
                with open(sg["path"], "ab" if sg["have"] else "wb") as f:
                    while True:
                        if cancel is not None and cancel.is_set():
                            abort.set()
                            return
                        buf = r.read(65536)
                        if not buf:
                            break
                        f.write(buf)
                        with lock:
                            sg["have"] += len(buf)
                            done = sum(x["have"] for x in segs)
                        _emit_progress(progress, done, total, "")
        except Exception as e:
            sg["err"] = f"{type(e).__name__}: {e}"
            abort.set()

    ths = [threading.Thread(target=_worker, args=(sg,), daemon=True) for sg in segs]
    for t in ths:
        t.start()
    for t in ths:
        t.join()

    short = [sg for sg in segs if sg["have"] < sg["end"] - sg["start"] + 1]
    bad = [sg for sg in segs if sg["err"]]
    cancelled = cancel is not None and cancel.is_set()
    if abort.is_set() or short or bad:
        why = (bad[0]["err"] if bad else ("已取消" if cancelled else "分段未完成"))
        print(f"[DL] 分段下载中止（{why}）")
        # 只有「源根本不支持 Range」才丢段文件；网络中断/取消一律保留，便于下次续传
        if any(sg["no_range"] for sg in segs):
            for sg in segs:
                try:
                    os.remove(sg["path"])
                except Exception:
                    pass
        return False

    tmp = dest + ".part"
    try:
        with open(tmp, "wb") as out:
            for sg in sorted(segs, key=lambda x: x["idx"]):
                with open(sg["path"], "rb") as f:
                    shutil.copyfileobj(f, out, 1024 * 1024)
        _finalize_download(tmp, dest)
    except Exception as e:
        print(f"[DL] 分段合并失败: {type(e).__name__}: {e}")
        return False
    finally:
        for sg in segs:
            try:
                os.remove(sg["path"])
            except Exception:
                pass
    print(f"[DL] 分段下载完成并合并（{total / 1048576:.1f} MB，{len(segs)} 段）")
    return True


def _http_download(url, dest, progress=None, cancel=None, chunk=262144, timeout=30):
    """单文件下载：断点续传（.part 续写）+ 进度回调 progress(done, total)。"""
    tmp = dest + ".part"
    done = os.path.getsize(tmp) if os.path.isfile(tmp) else 0
    total_expected = _http_head_size(url)
    if done and total_expected:
        if done > total_expected:
            # 断点文件比远端还大（异常残留）→ 丢掉重来，别指望服务端一定回 416
            print("[MODEL] 断点文件异常（比远端大），丢弃重新下载")
            try:
                os.remove(tmp)
            except Exception:
                pass
            done = 0
        elif done >= total_expected:
            # 上次已经下完（只是落盘那一步失败）→ 直接收尾，别再发一次 Range 请求
            _finalize_download(tmp, dest)
            return True
    headers = {"User-Agent": _DOWNLOAD_UA}
    if done:
        headers["Range"] = f"bytes={done}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resumed = (getattr(r, "status", 200) == 206)
            if not resumed:          # 服务端忽略 Range → 从头写，旧 .part 作废
                done = 0
            try:
                total = int(r.headers.get("Content-Length") or 0)
            except Exception:
                total = 0
            if total and resumed:
                total += done
            mode = "ab" if resumed else "wb"
            os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
            with open(tmp, mode) as f:
                while True:
                    if cancel is not None and cancel.is_set():
                        f.flush()
                        raise RuntimeError("已取消")
                    buf = r.read(chunk)
                    if not buf:
                        break
                    f.write(buf)
                    done += len(buf)
                    if progress:
                        progress(done, total)
    except urllib.error.HTTPError as e:
        # 416/400/501：服务端不接受这个 Range（多半是 .part 比实际文件还大）
        # → 丢掉旧进度重来，否则会一直 416 卡死
        if getattr(e, "code", 0) in (400, 416, 501):
            print(f"[MODEL] 续传被拒（HTTP {e.code}），丢弃断点重新下载")
            try:
                os.remove(tmp)
            except Exception:
                pass
        raise
    if total_expected and done < total_expected:
        raise RuntimeError(f"下载不完整：{done}/{total_expected} 字节（下次会自动续传）")
    _finalize_download(tmp, dest)
    return True


def _dl_tag(label):
    """下载日志前缀：更新包打 [UPDATE]，其余（模型/组件）保持 [MODEL]，便于分开排查。"""
    return "UPDATE" if "更新" in str(label or "") else "MODEL"


def _emit_progress(progress, done, total, label=""):
    """进度回调适配器：兼容 3 参数 (done,total,label) 与 2 参数 (done,total) 两种回调。"""
    if not progress:
        return
    try:
        progress(done, total, label)
    except TypeError:
        try:
            progress(done, total)
        except Exception:
            pass
    except Exception:
        pass


_HOST_SPEED = {}      # host → 抽样速度（B/s），同一批安装里复用，别每个文件都测一遍
_HOST_SPEED_TS = 0.0
_HOST_SPEED_TTL = 600.0
# 下载项 label → (host, url)：记录**实际用上的**源，供日志/界面回显
#  （label 形如 "Vosk 模型" / "libmpv" / "BGE onnx/model.onnx"，同时按首词存一份便于按组件查）
_LAST_SOURCE = {}


def _host_of(url):
    try:
        return urllib.parse.urlparse(url).netloc.lower()
    except Exception:
        return url


def _pick_fastest(urls, sample=1536 << 10, timeout=7.0, progress=None, label="",
                  skip_head=False):
    """下载前先给候选源做一次 1MB 抽样测速，快的排前面（本机实测：GitHub 直连经常
    十几秒连不上，而 SF / 代理能到 1~3MB/s，选错源会白等好几分钟）。
    同一 host 10 分钟内复用上次结果；测速失败的源排最后但不会丢（可能只是不支持 Range）。

    skip_head=True：跳过 HEAD 探测（更新包体积已知且必然 >256KB，HEAD 在慢代理上
    本身就要等十几秒，纯属白耗时间）。"""
    global _HOST_SPEED_TS
    urls = [u for u in (urls or []) if u]
    if len(urls) <= 1:
        return urls
    tag = _dl_tag(label)
    now = time.time()
    if now - _HOST_SPEED_TS > _HOST_SPEED_TTL:
        _HOST_SPEED.clear()
        _HOST_SPEED_TS = now
    scored, todo = [], []
    for u in urls:
        sp = _HOST_SPEED.get(_host_of(u))
        scored.append((sp, u)) if sp is not None else todo.append(u)
    measured = False
    if todo:
        for i, u in enumerate(todo):
            _emit_progress(progress, -1, 0, f"{label}测速 {i + 1}/{len(todo)}")
            # 文件太小（<256KB）时一次 read 就 EOF，根本测不出速度 → 跳过，别把 -1 写进缓存
            # （否则下一个大文件会复用这个假的 -1，等于没测速，源就是随机挑的）
            sz = 0 if skip_head else _http_head_size(u)
            if sz and sz < 256 * 1024:
                print(f"[{tag}] 跳过测速（文件仅 {_human_size(sz)}，样本不足）  {_host_of(u)}")
                scored.append((0.0, u))
                continue
            t_start, t_first, got = time.time(), None, 0
            try:
                req = urllib.request.Request(
                    u, headers={"User-Agent": _DOWNLOAD_UA, "Range": f"bytes=0-{sample - 1}"})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    while True:
                        buf = r.read(65536)
                        if not buf:
                            break
                        # 计时从「收到第一个字节」开始：SF/GitHub 都有 302 跳镜像，
                        # 连接开销是一次性的，算进去会把所有源都误判成龟速
                        if t_first is None:
                            t_first = time.time()
                        got += len(buf)
                        if got >= sample or time.time() - t_first > timeout:
                            break
                sp = got / max(time.time() - t_first, 1e-6) if t_first else -1.0
                if t_first is None or got < 64 * 1024:
                    sp = -1.0
                if sp >= 0:
                    print(f"[{tag}] 测速 {sp / 1048576:.2f} MB/s  {_host_of(u)}")
                else:
                    print(f"[{tag}] 测速失败（未取到有效数据）  {_host_of(u)}")
            except Exception as e:
                sp = -1.0
                print(f"[{tag}] 测速失败 {_host_of(u)} → {type(e).__name__}: {e}")
            _HOST_SPEED[_host_of(u)] = sp
            scored.append((sp, u))
            measured = True
    scored.sort(key=lambda x: -x[0])
    order = [u for _s, u in scored]
    if measured and len(order) > 1:
        print(f"[{tag}] {label}源优先级：" + " → ".join(_host_of(u) for u in order))
    return order


def _download_with_retry(urls, dest, progress=None, cancel=None, attempts=3, label="",
                         pick=True, pick_skip_head=False, parts=1):
    """多源 + 多次重试：先按测速结果给源排序，每个源最多 attempts 次，指数退避 1/2/4 秒。
    parts>1 时先试分段并发，源不支持 Range 会自动回退单连接。
    返回 (ok, 最后错误)。"""
    urls = [u for u in (urls or []) if u]
    tag = _dl_tag(label)
    if pick and len(urls) > 1:
        urls = _pick_fastest(urls, progress=progress, label=label, skip_head=pick_skip_head)
    last = "无可用下载地址"
    for url in urls:
        for i in range(attempts):
            if cancel is not None and cancel.is_set():
                return False, "已取消"
            try:
                _emit_progress(progress, -1, 0, f"{label}第 {i + 1} 次尝试 · {_host_of(url)}")
                done_ok = False
                if parts and parts > 1:
                    done_ok = _http_download_parts(url, dest, parts=parts,
                                                   progress=progress, cancel=cancel)
                if not done_ok:
                    done_ok = _http_download(
                        url, dest,
                        lambda d, t, _l=label: _emit_progress(progress, d, t, _l),
                        cancel)
                if done_ok:
                    _LAST_SOURCE[label] = (_host_of(url), url)
                    _LAST_SOURCE[label.split(" ")[0]] = (_host_of(url), url)
                    print(f"[{tag}] 最终下载源 {_host_of(url)}  （{label}）")
                    return True, ""
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
                print(f"[{tag}] 下载失败（{i + 1}/{attempts}）{url} → {last}")
            try:
                time.sleep(min(2 ** i, 5))
            except Exception:
                pass
    return False, last


def _mpv_pkg_dirs():
    """安装包内置的 mpv 压缩包目录（`mpv_pkg/`）。

    打包时只塞 32MB 的 7z + 600KB 的 7zr.exe（而不是 119MB 的 dll），
    首次启动本地解压即可，既省体积又不用联网。"""
    out = []
    for b in (_INTERNAL_DIR, _BASE_DIR, _SCRIPT_DIR):
        if not b:
            continue
        d = os.path.join(b, _MPV_PKG_DIRNAME)
        if d not in out:
            out.append(d)
    return out


def _cpu_family_model():
    """读注册表拿 CPU 家族/型号（Windows 唯一靠谱且不装依赖的路子）。

    返回 (vendor, family, model)；读不到返回 ("", -1, -1)。
    注册表里的都是十进制，例如 "Intel64 Family 6 Model 60 Stepping 3"。
    """
    if sys.platform != "win32":
        return "", -1, -1
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            vendor = winreg.QueryValueEx(k, "VendorIdentifier")[0].strip()
            ident = winreg.QueryValueEx(k, "Identifier")[0]
        fam = int(re.search(r"Family\s+(\d+)", ident).group(1))
        m = re.search(r"Model\s+(\d+)", ident)
        model = int(m.group(1)) if m else -1
        return vendor, fam, model
    except Exception:
        return "", -1, -1


def _cpu_has_avx():
    """系统是否开启了 AVX 状态（XSTATE_AVX=4）。探不到就按「有」处理（别瞎作废 dll）。"""
    try:
        _x = ctypes.windll.kernel32.GetEnabledXStateFeatures()
        if _x is None:
            return True
        return bool(int(_x) & 4)
    except Exception:
        return True


def _cpu_supports_avx2():
    """这台机器能不能跑 x86_64-v3（AVX2）的 libmpv？

    ❗**判断不了时一律按「不支持」处理**：误判成"支持"会让老机器在 LoadLibrary 阶段
    直接 0xC000001D（非法指令）崩掉，连报错弹窗都来不及；而误判成"不支持"只是
    换个通用版 dll，功能完全一样。
    """
    try:
        vendor, fam, model = _cpu_family_model()
        # 系统根本没开 AVX（XSTATE_AVX=4）→ 必定早于 AVX2
        if not _cpu_has_avx():
            return False
        if not vendor or fam < 0:
            return False
        if "GenuineIntel" in vendor or "Intel" in vendor:
            # Haswell（Family 6 Model 60，2013）起才有 AVX2
            return (fam == 6 and model >= 60) or fam > 6
        if "AMD" in vendor or "AuthenticAMD" in vendor:
            # Zen（Family 0x17=23）以及 Excavator（Family 0x15=21 且 Model>=0x60=96）
            return fam >= 23 or (fam == 21 and model >= 96)
        return False
    except Exception:
        return False


def _mpv_variant_ok(name):
    """这个 7z 变体在当前 CPU 上能用吗？通用版（无 -v2/-v3）无条件可用。"""
    n = (name or "").lower()
    if "-v2-" in n or "-v3-" in n:
        return _cpu_supports_avx2()
    return True


def _find_bundled_mpv_7z():
    """在内置目录里找 mpv-dev-*.7z。

    ❗**只认通用版 x86_64**（不带 -v2/-v3）：v3 需要 AVX2，老 CPU 一加载就是
    0xC000001D 非法指令、进程直接死（2026-11-01 真机事故）。CPU 确认支持 AVX2
    时才允许用 v2/v3 兜底。
    """
    for d in _mpv_pkg_dirs():
        try:
            if not os.path.isdir(d):
                continue
            names = [f for f in sorted(os.listdir(d))
                     if f.startswith("mpv-dev-x86_64") and f.endswith(".7z")
                     and os.path.getsize(os.path.join(d, f)) > 5 * 1024 * 1024]
            for f in names:
                if "-v2-" not in f and "-v3-" not in f:
                    return os.path.join(d, f)
            # 只有 v2/v3 的旧包：CPU 撑得住才用，否则宁可联网下通用版
            for f in names:
                if _cpu_supports_avx2():
                    return os.path.join(d, f)
        except Exception:
            continue
    return None


def _find_7z_tool():
    for name in ("7z.exe", "7za.exe", "7zr.exe"):
        p = shutil.which(name)
        if p:
            return p
        # 程序目录 / 安装包内置目录里也可能直接带了一份
        for base in [_BASE_DIR] + _mpv_pkg_dirs():
            for cand in (os.path.join(base, name),
                         os.path.join(base, "_tools", name)):
                if os.path.isfile(cand):
                    return cand
    return None


def _ensure_7z_tool(progress=None, cancel=None):
    """解压 7z 需要外部工具：优先系统里的 7-Zip，没有就下一个独立版 7zr.exe（600KB）。"""
    tool = _find_7z_tool()
    if tool:
        return tool
    dest = os.path.join(get_model_root(), "_tools", "7zr.exe")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    ok, err = _download_with_retry(_7Z_TOOL_URLS, dest, progress, cancel, attempts=2,
                                   label="解压工具")
    if not ok:
        raise RuntimeError(f"无法获取 7z 解压工具（{err}）")
    return dest


def _mpv_sf_urls():
    """SourceForge（mpv 官方 Windows 构建）上最新的 mpv-dev 7z。

    RSS 里第一条就是最新文件名；拿不到就用写死的那一版（SF 不清历史文件，永远有效）。
    ❗只取**通用版 x86_64**（-v3 需要 AVX2，老 CPU 加载即 0xC000001D 崩溃）。
    """
    pat = r"(mpv-dev-" + _MPV_VARIANT + r"-\d{8}-git-[0-9a-f]+\.7z)"
    try:
        req = urllib.request.Request(_MPV_SF_RSS, headers={"User-Agent": _DOWNLOAD_UA})
        with urllib.request.urlopen(req, timeout=15) as r:
            txt = r.read().decode("utf-8", "ignore")
        m = re.search(pat, txt)
        if m:
            return [_MPV_SF_DL.format(name=m.group(1))]
    except Exception as e:
        print(f"[MODEL] 查询 SourceForge 最新版失败：{e}")
    return [_MPV_SF_DL.format(name=_MPV_SF_FALLBACK_NAME)]


def _mpv_asset_urls():
    """候选直链（顺序无所谓，下载前会按实测速度重排）：
    SourceForge 官方 → GitHub 代理 → GitHub 直连。"""
    urls = list(_mpv_sf_urls())
    gh = None
    try:
        req = urllib.request.Request(_MPV_RELEASES_API, headers={"User-Agent": _DOWNLOAD_UA})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8"))
        for rel in data:
            for a in rel.get("assets", []) or []:
                name = str(a.get("name", ""))
                if name.startswith("mpv-dev-" + _MPV_VARIANT + "-") and name.endswith(".7z"):
                    gh = a.get("browser_download_url")
                    break
            if gh:
                break
    except Exception as e:
        print(f"[MODEL] 查询 GitHub Release 失败：{e}")
    if gh:
        urls.append(gh)
        urls.extend(p + gh for p in _MPV_GH_PROXIES)
    # CPU 确认支持 AVX2 时，把 v3 版也列进候选（解码快一点，失败也不致命）
    if _cpu_supports_avx2() and _MPV_VARIANT == "x86_64":
        urls.append(_MPV_SF_DL.format(name=_MPV_SF_FALLBACK_NAME_V3))
    return urls


def _install_mpv(progress=None, cancel=None):
    root = get_model_root()
    work = os.path.join(root, "_dl_mpv")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    arch = os.path.join(work, "mpv-dev.7z")
    bundled = _find_bundled_mpv_7z()
    if bundled:
        # 安装包里带了压缩包 → 纯本地解压，不联网（32MB 的包 vs 119MB 的 dll，省体积）
        if progress:
            _emit_progress(progress, 1, 1, "使用安装包内置压缩包（无需联网）")
        print(f"[MODEL] 使用内置 mpv 压缩包：{bundled}")
        print(f"[MODEL] 最终下载源 安装包内置  （libmpv）")
        _LAST_SOURCE["libmpv"] = ("安装包内置", bundled)
        arch = bundled
    else:
        ok, err = _download_with_retry(_mpv_asset_urls(), arch, progress, cancel, label="libmpv")
        if not ok:
            raise RuntimeError(f"下载失败：{err}")
    if progress:
        _emit_progress(progress, -1, 0, "准备解压工具")
    tool = _ensure_7z_tool(progress, cancel)
    if progress:
        _emit_progress(progress, -1, 0, "解压 libmpv-2.dll")
    subprocess.run([tool, "x", "-bso0", "-bsp0", "-y", f"-o{work}", arch, "libmpv-2.dll"],
                   check=True, timeout=900,
                   creationflags=0x08000000 if sys.platform == "win32" else 0)
    found = None
    for r, _d, files in os.walk(work):
        if "libmpv-2.dll" in files:
            found = os.path.join(r, "libmpv-2.dll")
            break
    if not found or os.path.getsize(found) < 20 * 1024 * 1024:
        raise RuntimeError("解压后未找到有效的 libmpv-2.dll")
    target = component_dir("mpv")
    os.makedirs(target, exist_ok=True)
    shutil.copy2(found, os.path.join(target, "libmpv-2.dll"))
    # ❗Vulkan loader 必须和 libmpv-2.dll 同目录（20260808 起的构建硬导入 vulkan-1.dll）。
    #   联网下载 / 内置包两种安装路径都要补，否则没显卡驱动的机器装完照样加载失败。
    _ensure_vulkan_loader(target)
    # 记下来源变体：下次启动时据此判断这份 dll 会不会是「CPU 跑不了的 v2/v3」
    try:
        with open(_mpv_marker_path(target), "w", encoding="utf-8") as f:
            f.write(os.path.basename(arch))
    except Exception:
        pass
    shutil.rmtree(work, ignore_errors=True)
    print(f"[MODEL] mpv 安装完成：{os.path.join(target, 'libmpv-2.dll')}")


def _install_vosk(progress=None, cancel=None):
    root = get_model_root()
    work = os.path.join(root, "_dl_vosk")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    arch = os.path.join(work, "vosk.zip")
    ok, err = _download_with_retry(VOSK_MODEL_ZIP_URLS, arch, progress, cancel, label="Vosk 模型")
    if not ok:
        raise RuntimeError(f"下载失败：{err}")
    if progress:
        _emit_progress(progress, -1, 0, "解压模型")
    ex = os.path.join(work, "extracted")
    with zipfile.ZipFile(arch) as z:
        z.extractall(ex)
    src = None
    for r, _d, files in os.walk(ex):
        if "final.mdl" in files and os.path.basename(r) == "am":
            src = os.path.dirname(r)      # am/ 的上一层即模型根目录
            break
    if not src:
        raise RuntimeError("压缩包里没有找到模型（am/final.mdl）")
    target = component_dir("vosk")
    if os.path.isdir(target):
        shutil.rmtree(target, ignore_errors=True)
    shutil.move(src, target)
    shutil.rmtree(work, ignore_errors=True)
    print(f"[MODEL] Vosk 模型安装完成：{target}")


def _install_bge(progress=None, cancel=None):
    target = component_dir("bge")
    os.makedirs(target, exist_ok=True)
    # 先按首个可用源估总体积，让进度条有分母
    sizes = {}
    for rel in _BGE_FILES:
        sizes[rel] = _http_head_size(f"{_BGE_HF_HOSTS[0]}/{_BGE_REPO}/resolve/main/{rel}") or 0
    total = sum(sizes.values())
    done_base = 0
    for idx, rel in enumerate(_BGE_FILES):
        dest = os.path.join(target, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        urls = [f"{h}/{_BGE_REPO}/resolve/main/{rel}" for h in _BGE_HF_HOSTS]
        base = done_base
        cur = sizes.get(rel, 0)

        def cb(d, t, _rel=rel, _base=base, _cur=cur, _idx=idx):
            if not progress:
                return
            got = _base + (d if d > 0 else 0)
            if _cur:
                progress(got, total, f"BGE 模型 {_idx + 1}/{len(_BGE_FILES)}")
            else:
                progress(_base, total, f"BGE 模型 {_idx + 1}/{len(_BGE_FILES)}")

        ok, err = _download_with_retry(urls, dest, cb, cancel, label=f"BGE {rel}")
        if not ok:
            raise RuntimeError(f"下载 {rel} 失败：{err}")
        done_base += os.path.getsize(dest) if os.path.isfile(dest) else cur
    # ❗只保留一份：fastembed 认根目录的 model_optimized.onnx，
    #   把刚下载的 onnx/model.onnx 直接移动过去（旧版 copy2 会留下两份共 252MB）。
    if progress:
        _emit_progress(progress, -1, 0, "整理模型文件")
    _bge_consolidate(target)
    print(f"[MODEL] BGE 模型安装完成：{target}")


def install_component(key, progress=None, cancel=None):
    """下载并安装一个组件。progress(done,total,label)，done=-1 表示"阶段提示/无进度"。
    返回 (ok, 说明)。安装完立即做一次状态校验，校验不过视为失败。"""
    fn = {"vosk": _install_vosk, "bge": _install_bge, "mpv": _install_mpv}.get(key)
    if fn is None:
        return False, f"未知组件：{key}"
    before = dict(_LAST_SOURCE)          # 装完对比：这次新增了哪些源 → 回显给用户
    try:
        fn(progress, cancel)
        refresh_runtime_paths()
        st = component_status(key)
        if not st["ok"]:
            return False, "安装完成但校验未通过，可重试或手动放置"
        hosts = []
        for lb, (h, _u) in _LAST_SOURCE.items():
            if lb not in before and h not in hosts:
                hosts.append(h)
        if hosts:
            src = "、".join(hosts)
            print(f"[MODEL] {COMPONENT_META[key]['name']} 最终下载源：{src}")
            return True, f"安装完成（来源 {src}）"
        return True, "安装完成"
    except Exception as e:
        print(f"[MODEL] 组件 {key} 安装失败：{type(e).__name__}: {e}")
        return False, f"{type(e).__name__}: {e}"


# ------------------ TTS 工具（每次创建独立引擎）------------------
# 优先使用 edge-tts（微软神经网络语音，自然、有停顿、听得清）；
# 不可用（未安装 / 无网络）时回退 Windows 自带 SAPI5（pyttsx3）。
try:
    import edge_tts as _edge_tts
    EDGE_TTS_AVAILABLE = True
except Exception:
    EDGE_TTS_AVAILABLE = False

TTS_EDGE_VOICE = "en-US-JennyNeural"   # 英文女声，清晰自然
TTS_EDGE_DIR = os.path.join(tempfile.gettempdir(), "solotalk_tts")  # 生成音频的缓存目录


def tts_generate_audio(text, out_path):
    """用 edge-tts 把文本合成 mp3 到 out_path，成功返回 True。需联网。"""
    if not EDGE_TTS_AVAILABLE or not (text and text.strip()):
        return False
    try:
        import asyncio
        async def _gen():
            com = _edge_tts.Communicate(text.strip(), voice=TTS_EDGE_VOICE)
            await asyncio.wait_for(com.save(out_path), timeout=TTS_TIMEOUT)
        asyncio.run(_gen())
        return os.path.exists(out_path) and os.path.getsize(out_path) > 0
    except Exception as e:
        print(f"edge-tts 失败，回退系统语音: {e}")
        try:
            if os.path.exists(out_path):
                os.remove(out_path)
        except Exception:
            pass
        return False


def _tts_split_sentences(text):
    """按句子边界切分，逐句合成/朗读，避免整段含糊、无停顿。"""
    import re
    parts = re.split(r'(?<=[.!?;:])\s+', text.strip())
    return [p for p in parts if p.strip()]


def tts_speak_blocking(text, stop_event=None):
    """回退方案：Windows SAPI5（pyttsx3），优先英文语音，逐句朗读并加句间停顿。"""
    engine = None
    try:
        engine = pyttsx3.init()
        # 优先选英文语音（如果有）
        try:
            voices = engine.getProperty('voices')
            for v in voices:
                vid = str(getattr(v, 'id', '') or '')
                if 'en' in vid.lower():
                    engine.setProperty('voice', v.id)
                    break
        except Exception:
            pass
        engine.setProperty('rate', 140)
        engine.setProperty('volume', 1.0)
        if stop_event:
            def timeout_monitor():
                if stop_event.wait(TTS_TIMEOUT):
                    try:
                        engine.stop()
                    except:
                        pass
            threading.Thread(target=timeout_monitor, daemon=True).start()
        for sent in (_tts_split_sentences(text) or [text]):
            if stop_event and stop_event.is_set():
                break
            engine.say(sent)
            engine.runAndWait()
            if stop_event and stop_event.is_set():
                break
            time.sleep(0.18)  # 句间停顿，让朗读更自然
    except Exception as e:
        print(f"TTS error: {e}")
    finally:
        if engine:
            try:
                engine.stop()
                del engine
            except:
                pass

# ------------------ 工具函数 ------------------
def levenshtein_wer(ref, hyp):
    """A 段模仿朗读：词级 WER，原文与转写走同一套归一化（见 _norm_words_for_a）。

    denom = max(len(ref), len(hyp))：避免 hyp 多吐词（重复读、结巴、Vosk 误插）
    时 wer>1 被 clamp 成 0 分。识别失败 / 原文为空仍记 0 分。
    """
    ref_words = _norm_words_for_a(ref)
    hyp_words = _norm_words_for_a(hyp)
    m, k = len(ref_words), len(hyp_words)
    if m == 0:
        return 1.0, 0.0
    dp = [[0] * (k + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(k + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, k + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    denom = max(m, k)
    wer = dp[m][k] / denom
    return wer, max(0.0, min(1.0, 1.0 - wer))

def jaccard_similarity(text1, text2):
    set1 = set(_norm_words(text1))
    set2 = set(_norm_words(text2))
    if not set1 and not set2:
        return 1.0
    return len(set1 & set2) / len(set1 | set2)


def _cosine01(a, b):
    """两向量的余弦相似度 → 校准到 [0, 1]（见 _bge_score）。"""
    dot = np.dot(a, b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return _bge_score(dot / (na * nb))


def _partC_point_scores(recognized, key_points_str, embedder):
    """Part C 逐条要点评分（来自 _partC_semantic.md 算法）。

    对每一条要点 p：
      1. 词袋命中率 wb = 要点中去重词的命中数 / 总去重词数（识别文本里出现即命中）
      2. 语义相似度 sem = 要点向量 vs 识别文本各滑动窗口（40 词窗、步长 20）的 cosine 最大值
      3. 本条得分 = max(wb, sem)
    聚合：
      匹配度 = 各条得分的平均值
      覆盖   = 得分 >= 0.80 的要点条数

    返回 (每条得分列表, 是否使用了语义相似度)。
    无 embedder 时 sem 取 0，退化为纯词袋命中率。
    """
    points = [p.strip() for p in key_points_str.split(',') if p.strip()]
    if not points:
        return [], False
    if not recognized.strip() or _is_failed_recognition(recognized):
        return [0.0] * len(points), False
    hyp_words = recognized.lower().split()
    # 识别文本的滑动窗口（40 词窗、步长 20）
    windows = []
    for i in range(0, max(1, len(hyp_words)), 20):
        win = ' '.join(hyp_words[i:i + 40])
        if win.strip():
            windows.append(win)
    if not windows:
        windows = [recognized.lower()]

    use_sem = embedder is not None
    win_embs = None
    point_embs = None
    if use_sem:
        try:
            win_embs = list(embedder.embed(windows))
            point_embs = list(embedder.embed(points))
        except Exception:
            use_sem = False

    scores = []
    for idx, p in enumerate(points):
        pw = _norm_words(p)
        if not pw:
            scores.append(0.0)
            continue
        distinct = set(pw)
        hit = sum(1 for w in distinct if w in hyp_words)
        wb = hit / len(distinct)                 # 词袋命中率
        sem = 0.0
        if use_sem and win_embs is not None:
            pe = point_embs[idx]
            sims = [_cosine01(pe, we) for we in win_embs]
            sem = max(sims) if sims else 0.0      # 语义相似度（滑动窗口最大值）
        scores.append(max(wb, sem))              # 取较大值
    # 字数惩罚：防止只说 1~2 词就拿高分（阈值 20 词以上才满分）
    word_count = max(1, len(hyp_words))
    length_penalty = min(1.0, (word_count / 20.0) ** 2)
    if length_penalty < 1.0:
        scores = [s * length_penalty for s in scores]
    return scores, use_sem


def recognize_audio_file(filepath, model):
    if not model or not filepath or not isinstance(filepath, str) or not os.path.exists(filepath):
        return ""
    try:
        wf = wave.open(filepath, 'rb')
    except Exception:
        return ""
    try:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE:
            return "[格式不符]"
        try:
            from vosk import KaldiRecognizer as _KR
        except Exception as e:
            print(f"[VOSK] KaldiRecognizer 导入失败: {e}")
            return ""
        rec = _KR(model, SAMPLE_RATE)
        result_text = ""
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                res = json.loads(rec.Result())
                result_text += res.get("text", "") + " "
        res = json.loads(rec.FinalResult())
        result_text += res.get("text", "")
        return result_text.strip()
    except Exception:
        return "[识别失败]"
    finally:
        try:
            wf.close()
        except Exception:
            pass


def _partB_slots_as_ordered(partB_raw):
    """把 recordings.partB 统一成 (Q路径列表, A路径列表)，兼容 dict / list 两种存储。
    - dict（当前格式）：键为 PartB_Q1…/PartB_A1…，按实际键计数；
    - list（早期格式）：固定前 3 个为三问、其后为五答（与旧 reevaluate 行为一致）。"""
    if isinstance(partB_raw, dict):
        n3 = len([k for k in partB_raw if k.startswith("PartB_Q")])
        n5 = len([k for k in partB_raw if k.startswith("PartB_A")])
        b3 = [partB_raw.get(f"PartB_Q{i+1}") for i in range(n3)]
        b5 = [partB_raw.get(f"PartB_A{i+1}") for i in range(n5)]
    elif isinstance(partB_raw, list):
        b3 = partB_raw[:3]
        b5 = partB_raw[3:]
    else:
        b3, b5 = [], []
    return b3, b5


def _answer_refs(item):
    """取一题的「标准答案」列表（2026-11-06 起支持一题多个可接受答案）。

    新包：hidden_answers = [答案1, 答案2, ...]，同时仍写 hidden_answer = 答案1，
          这样旧版 SoloTalk / 手机端只读单条字段时也能正常批改。
    旧包：只有 hidden_answer 字符串 → 兜底成单元素列表。
    去重并保留顺序，空字符串直接丢掉。
    """
    if not isinstance(item, dict):
        return []
    refs = []
    extra = item.get("hidden_answers")
    if isinstance(extra, (list, tuple)):
        for x in extra:
            s = str(x or "").strip()
            if s and s not in refs:
                refs.append(s)
    elif isinstance(extra, str) and extra.strip():
        refs.append(extra.strip())
    legacy = str(item.get("hidden_answer") or "").strip()
    if legacy and legacy not in refs:
        refs.insert(0, legacy)
    return refs


def _answer_refs_text(item):
    """详情页展示用：单条原样，多条编号+换行。"""
    refs = _answer_refs(item)
    if len(refs) <= 1:
        return refs[0] if refs else ""
    return "\n".join(f"{i + 1}. {r}" for i, r in enumerate(refs))


def _answer_refs_html(item):
    """打印/导出 HTML 版：单条原样，多条编号 + <br>。"""
    refs = _answer_refs(item)
    if len(refs) <= 1:
        return _esc(refs[0] if refs else "")
    return "<br>".join(_esc(f"{i + 1}. {r}") for i, r in enumerate(refs))


def _partB_ref_similarity(refs, hyp, bge, has_rec):
    """多条标准答案 → 逐条算相似度取最大值（最贴近的那条算分）。"""
    if not has_rec or _is_failed_recognition(hyp):
        return 0.0
    if not refs:
        return jaccard_similarity("", hyp)
    best = 0.0
    for ref in refs:
        if bge and hyp.strip():
            s = _embedding_cosine_similarity(ref, hyp, bge)
        else:
            s = jaccard_similarity(ref, hyp)
        if s > best:
            best = s
    return best


def _resolve_rec_path(p):
    """历史里存的录音路径 → 现在的真实位置。

    旧版 history JSON 存的是相对路径（`recordings/<包名>/x.wav`），且相对的是
    程序目录；11-14 起数据根可能重定向到 %LOCALAPPDATA%（Program Files 安装），
    所以相对路径依次在 _DATA_DIR / _BASE_DIR 下找，找不到就返回 _DATA_DIR 下的
    预期位置（让报错信息里显示的是新规范路径）。绝对路径原样返回。
    """
    if not p or not isinstance(p, str) or os.path.isabs(p):
        return p
    for base in (_DATA_DIR, _BASE_DIR):
        q = os.path.join(base, p)
        if os.path.exists(q):
            return q
    return os.path.join(_DATA_DIR, p)


def _resolve_recs(recs):
    """对 recordings dict 做整树路径解析（str 递归 / dict 递归 / list 逐项）。"""
    if not isinstance(recs, dict):
        return recs or {}
    out = {}
    for k, v in recs.items():
        if isinstance(v, str):
            out[k] = _resolve_rec_path(v)
        elif isinstance(v, dict):
            out[k] = _resolve_recs(v)
        elif isinstance(v, list):
            out[k] = [_resolve_rec_path(x) if isinstance(x, str) else x for x in v]
        else:
            out[k] = v
    return out


def evaluate_recordings(recs, pkg, model, existing_eval=None, selection=None,
                        progress_cb=None):
    """对一份录音（recordings 字典）做离线批改，返回 eval_result。
    统一了「考试结束实时批改」与「历史记录重新批改」两条路径，避免逻辑分叉。
    Part B 跳过/未录音的空槽位记 0.0 相似度，不抛异常。
    当 BGE 嵌入模型可用时，Part B/C 使用语义余弦相似度；否则回退到 Jaccard/关键词匹配。

    参数：
      existing_eval: 历史重新批改时传入的旧评估结果，作为基础 dict，
                     只有被选中的槽位会被重新计算，其余保留原值，避免无谓的 Vosk 识别开销。
      selection: dict，指定要重新批改的槽位，格式：
                 {'partA': bool,
                  'partB_three': {0: bool, 1: bool, ...},   # 按题目序号
                  'partB_five':  {0: bool, ...},
                  'partC': bool}
                 为 None 时表示「全部重新批改」（实时批改场景）。
      progress_cb: 可选回调 progress_cb(step, total, label)，每处理一个槽位（Part/小题）前
                   调用一次，用于后台线程上报进度（step 从 1 起，total 为本次批改总槽位数）。
                   为 None 时退化为无进度上报。"""
    eval_result = dict(existing_eval) if existing_eval else {}
    recs = _resolve_recs(recs)   # ❗旧相对路径在重定向数据根下也能找到
    _all = (selection is None)

    # 槽位展开 + 进度统计（供后台批改线程上报；progress_cb=None 时退化为无进度）
    # ⚠️ 必须在第一个 _tick() 调用之前完成，否则会 UnboundLocalError。
    b3, b5 = _partB_slots_as_ordered(recs.get('partB', {}))
    n3 = len(pkg.partB_three_questions)
    n5 = len(pkg.partB_five_answers)
    sel3 = selection.get('partB_three') if selection else None
    sel5 = selection.get('partB_five') if selection else None
    _prog_step = 0
    if _all:
        _prog_total = 1 + len(b3) + len(b5) + 1      # A + 三问 + 五答 + C
    else:
        _prog_total = 0
        if selection.get('partA'):
            _prog_total += 1
        _prog_total += sum(1 for i in range(len(b3)) if (sel3 or {}).get(i))
        _prog_total += sum(1 for i in range(len(b5)) if (sel5 or {}).get(i))
        if selection.get('partC'):
            _prog_total += 1
    def _tick(label):
        nonlocal _prog_step
        _prog_step += 1
        if progress_cb:
            try:
                progress_cb(_prog_step, _prog_total, label)
            except Exception:
                pass

    # 尝试加载 BGE 嵌入模型（懒加载，仅首次调用时初始化）
    bge = _get_bge_model()
    if bge:
        print("[BGE] 评分将使用 BGE 语义余弦相似度")
    else:
        print("[BGE] 评分将回退到 Jaccard/关键词匹配")

    # ── Part A ──
    if _all or (selection.get('partA')):
        _tick("Part A 模仿朗读")
        if recs.get('partA'):
            hyp = recognize_audio_file(recs['partA'], model)
            if _is_failed_recognition(hyp):
                wer, acc = 1.0, 0.0
            else:
                wer, acc = levenshtein_wer(pkg.partA_hidden_text, hyp)
            eval_result['partA'] = {'recognized': hyp, 'wer': wer, 'accuracy': acc}
        else:
            eval_result['partA'] = {'recognized': '', 'wer': 1.0, 'accuracy': 0.0}
    elif 'partA' not in eval_result:
        eval_result['partA'] = {'recognized': '', 'wer': 1.0, 'accuracy': 0.0}

    # ── Part B 三问 ──
    old3 = eval_result.get('partB_three', [])
    new3 = []
    for i, rec in enumerate(b3):
        if _all or (sel3 and sel3.get(i)):
            _tick(f"Part B 三问 {i+1}")
            refs = _answer_refs(pkg.partB_three_questions[i]) if i < n3 else []
            hyp = recognize_audio_file(rec, model) if rec else ""
            sim = _partB_ref_similarity(refs, hyp, bge, bool(rec))
            new3.append({'recognized': hyp, 'similarity': sim})
        else:
            new3.append(old3[i] if i < len(old3) else {'recognized': '', 'similarity': 0.0})
    eval_result['partB_three'] = new3

    # ── Part B 五答 ──
    old5 = eval_result.get('partB_five', [])
    new5 = []
    for i, rec in enumerate(b5):
        if _all or (sel5 and sel5.get(i)):
            _tick(f"Part B 五答 {i+1}")
            refs = _answer_refs(pkg.partB_five_answers[i]) if i < n5 else []
            hyp = recognize_audio_file(rec, model) if rec else ""
            sim = _partB_ref_similarity(refs, hyp, bge, bool(rec))
            new5.append({'recognized': hyp, 'similarity': sim})
        else:
            new5.append(old5[i] if i < len(old5) else {'recognized': '', 'similarity': 0.0})
    eval_result['partB_five'] = new5

    # ── Part C ──
    if _all or (selection.get('partC')):
        _tick("Part C 故事复述")
        if recs.get('partC'):
            hyp = recognize_audio_file(recs['partC'], model)
            scores, use_sem = _partC_point_scores(hyp, pkg.partC_key_points, bge)
            total = len(scores)
            matched = sum(1 for s in scores if s >= 0.80)   # 得分 >= 0.80 的要点条数
            matching = (sum(scores) / total) if total else 0.0
            c_result = {
                'recognized': hyp,
                'coverage': f"{matched}/{total}",
                'semantic_sim': matching,        # 匹配度 = 各条得分平均（同时作为得分依据）
                'points': scores,
            }
            eval_result['partC'] = c_result
        else:
            eval_result['partC'] = {'recognized': '', 'coverage': '0/0', 'semantic_sim': 0.0}
    elif 'partC' not in eval_result:
        eval_result['partC'] = {'recognized': '', 'coverage': '0/0', 'semantic_sim': 0.0}

    return eval_result


# ------------------ 后台批改（进度环 + 进度条） ------------------
# 批改 = Vosk 离线识别 + BGE 语义相似度，纯 CPU 且按槽位串行，单份录音常需数秒。
# 原先同步跑会冻结 UI 且无任何反馈；改为 QThread 后台跑 + 模态进度框
#（旋转环动画 + 步进进度条），与 QuestionBankLoader / UpdateChecker 同套线程模式。
class GradingWorker(QThread):
    """后台执行 evaluate_recordings，逐槽位通过 progress 信号上报进度。"""
    progress = pyqtSignal(int, int, str)      # step, total, label
    finished = pyqtSignal(object)             # eval_result
    errored  = pyqtSignal(str)                # 异常信息

    def __init__(self, recs, pkg, model, existing_eval=None, selection=None, parent=None):
        super().__init__(parent)
        self._recs = recs
        self._pkg = pkg
        self._model = model
        self._existing_eval = existing_eval
        self._selection = selection

    def run(self):
        try:
            result = evaluate_recordings(
                self._recs, self._pkg, self._model,
                existing_eval=self._existing_eval, selection=self._selection,
                progress_cb=lambda s, t, l: self.progress.emit(s, t, l))
            self.finished.emit(result)
        except Exception as e:  # 批改异常不能静默吞掉
            import traceback
            traceback.print_exc()
            self.errored.emit(str(e))


class _SpinnerRing(QWidget):
    """单色线性旋转加载环（Fluent 风，无外部资源，靠 QPainter 画 300° 弧 + QTimer 旋转）。"""
    def __init__(self, color=None, size=46, parent=None):
        super().__init__(parent)
        self._color = QColor(color if color is not None else D_ACCENT_DEEP)
        self.setFixedSize(size, size)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._spin)

    def start(self):
        if not self._timer.isActive():
            self._timer.start(16)

    def stop(self):
        self._timer.stop()
        self.update()

    def _spin(self):
        self._angle = (self._angle + 12) % 360
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.translate(self.width() / 2, self.height() / 2)
        p.rotate(self._angle)
        r = min(self.width(), self.height()) // 2 - 4
        pen = QPen(self._color, 4, Qt.SolidLine, Qt.RoundCap)
        p.setPen(pen)
        p.drawArc(-r, -r, 2 * r, 2 * r, 30 * 16, 300 * 16)
        p.end()


class GradingProgressDialog(QDialog):
    """「离线批改中」模态进度框：旋转环动画 + 步进进度条 + 当前步骤文字。

    默认不可手动关闭；仅在用户主动点「放弃批改」并经确认后，通过
    `abandon_requested` 信号通知外部强制终止后台线程，随后 reject 退出。
    """
    abandon_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._running = True
        self._abandoned = False
        self.setWindowTitle("离线批改中")
        self.setModal(True)
        self.setFixedSize(380, 250)
        self.setWindowFlags(self.windowFlags()
                            & ~Qt.WindowCloseButtonHint
                            & ~Qt.WindowContextHelpButtonHint)
        self.setObjectName("gpRoot")
        self.setStyleSheet(
            f"#gpRoot {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f" stop:0 {D_BG_TOP}, stop:1 {D_BG_BOT}); }}")

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 22)
        root.setSpacing(18)

        top = QHBoxLayout()
        top.setSpacing(16)
        self._ring = _SpinnerRing()
        top.addWidget(self._ring, 0, Qt.AlignTop)
        rcol = QVBoxLayout()
        rcol.setSpacing(8)
        rcol.addWidget(_d_label("离线批改中…", 17, D_TEXT, medium=True, wrap=False))
        self._step = _d_label("正在准备…", 13, D_SUB, wrap=True)
        rcol.addWidget(self._step)
        rcol.addStretch(1)
        top.addLayout(rcol, 1)
        root.addLayout(top)

        self._bar = QProgressBar()
        self._bar.setRange(0, 1)
        self._bar.setValue(0)
        self._bar.setTextVisible(True)
        self._bar.setFormat("%v / %m")
        self._bar.setFixedHeight(16)
        self._bar.setStyleSheet(
            "QProgressBar{background:#E3ECF3;border:none;border-radius:8px;"
            "text-align:center;color:#5A6B7B;font-size:11px;}"
            "QProgressBar::chunk{background:%s;border-radius:8px;}" % D_ACCENT)
        root.addWidget(self._bar)

        # 放弃批改（危险样式，居中）—— 卡死时的唯一退出通道
        self._abandon_btn = QPushButton("放弃批改")
        self._abandon_btn.setFixedHeight(36)
        self._abandon_btn.setCursor(Qt.PointingHandCursor)
        self._abandon_btn.setStyleSheet(
            "QPushButton{background:transparent;border:1px solid #E6A6A6;"
            "border-radius:9px;color:#C0392B;font-size:13px;}"
            "QPushButton:hover{background:#FDECEA;}"
            "QPushButton:pressed{background:#F8D7D3;}")
        self._abandon_btn.clicked.connect(self._ask_abandon)
        root.addWidget(self._abandon_btn, 0, Qt.AlignHCenter)

        self._ring.start()

    def _ask_abandon(self):
        box = FluentMessageDialog(
            self, "放弃本次批改？",
            "批改程序正在后台运行，放弃后将强制停止并退出，本次评分不会被保存。",
            informative="已完成的批改进度会丢失，稍后可在历史记录中重新批改。",
            icon=D_ICON_WARN,
            buttons=(("取消", "secondary", "cancel"),
                     ("放弃批改", "danger", "abandon")),
            default_key="cancel")
        box.exec_()
        if box.clicked_key == "abandon":
            self._abandoned = True
            self._running = False
            self._ring.stop()
            self.abandon_requested.emit()
            self.reject()

    def on_progress(self, step, total, label):
        if total > 0 and self._bar.maximum() != total:
            self._bar.setRange(0, total)
        self._bar.setValue(step)
        self._step.setText(f"<span style='color:{D_SUB}'>{_esc(label)}</span>")
        self._step.update()

    def finish(self):
        self._running = False
        self._ring.stop()
        self.accept()

    def closeEvent(self, ev):
        if self._running:
            ev.ignore()
        else:
            super().closeEvent(ev)


def grade_with_progress(parent, recs, pkg, vosk_model,
                        existing_eval=None, selection=None):
    """后台线程跑 evaluate_recordings，期间弹「批改中」进度框（旋转环 + 进度条）。

    返回 eval_result；若批改过程抛异常，弹错误提示并返回 None。
    调用方负责在拿到结果后做存历史 / 写回文件等后续动作。
    """
    dlg = GradingProgressDialog(parent)
    worker = GradingWorker(recs, pkg, vosk_model,
                          existing_eval=existing_eval, selection=selection,
                          parent=parent)
    _result = {}
    _err = [None]

    def _on_abandon():
        # Vosk 的 recognize_audio_file 是阻塞式 C 调用，无法被 Python 信号 /
        # threading.Event 中断，唯一退出手段是强制结束线程。被放弃后应用仍要
        # 继续，故此处硬杀（可能使复用的 vosk_model 状态变脏，必要时重启程序
        # 即可；放弃本就是极端兜底通道）。
        worker.terminate()

    dlg.abandon_requested.connect(_on_abandon)
    worker.progress.connect(dlg.on_progress)
    worker.finished.connect(
        lambda ev: (_result.__setitem__('ev', ev), dlg.finish()))
    worker.errored.connect(
        lambda e: (_err.__setitem__(0, e), dlg.finish()))
    worker.start()
    dlg.exec_()

    if dlg._abandoned:
        # 用户放弃：确保后台线程已结束，返回 None（调用方按"无结果"处理）。
        worker.terminate()
        worker.wait(3000)
        return None

    worker.wait(5000)
    if _err[0] is not None:
        FluentMessageDialog.warning(parent, "批改失败",
                            f"批改过程出错：{_err[0]}\n录音已保存，稍后可重新批改。")
        return None
    return _result.get('ev')


# ------------------ 题目包读写（.solo 与 .zip 本质都是 zip） ------------------
def _open_package_zip(path):
    """读取题目包（data.json + 媒体文件），返回 (data, temp_dir, base_dir)。

    `.solo` 与 `.zip` 都是普通 zip 包，唯一硬性要求是里面含 `data.json`。
    兼容两种打包方式：① data.json 在压缩包根目录（本程序导出的标准包）；
    ② 整包被套进一层文件夹（用户用系统「压缩到 zip」压文件夹时很常见）。
    """
    temp_dir = tempfile.mkdtemp(prefix="solotalk_")
    with zipfile.ZipFile(path, 'r') as zf:
        cands = [n for n in zf.namelist()
                 if n == 'data.json' or n.endswith('/data.json')]
        if not cands:
            raise ValueError("压缩包里找不到 data.json，不是有效的题目包")
        target = min(cands, key=lambda n: n.count('/'))   # 取层级最浅的那个
        with zf.open(target) as f:
            data = json.load(f)
        zf.extractall(temp_dir)
    sub = os.path.dirname(target)
    base_dir = os.path.join(temp_dir, sub) if sub else temp_dir
    return data, temp_dir, base_dir


def _situation_image_arcname(path):
    """情景介绍图片在 .solo 包里的归档名（固定名，避免和音频/视频同名冲突）。

    to_dict() 与写包必须算同一个名字，否则打开包时按 basename 找不到文件。
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"):
        ext = ".png"
    return "situation_image" + ext


# ------------------ 数据模型 ------------------
class SoloPackage:
    def __init__(self):
        self.meta = {
            "name": "Untitled",
            "version": "2.8",
            "created": datetime.datetime.now().isoformat(),
            "author": "",
            "anonymous": False
        }
        self.partA_video_path = None
        self.partA_hidden_text = ""
        self.partB_situation = ""
        self.partB_situation_image = None  # 情景介绍图片（可选）：练习时优先显示图片
        self.partB_listening_text = ""
        self.partB_listening_audio = None   # 听力文本：可选音频文件（绝对路径）
        self.partB_three_questions = []
        self.partB_five_answers = []
        self.partC_summary = ""
        self.partC_keywords = ""
        # ❗2026-11-01 起新建题目包默认「上传音频文件」（用户习惯直接用现成录音），
        #   旧的 .solo 包按自身 source_type 读，不受影响（见 from_dict）。
        self.partC_source_type = "audio"
        self.partC_tts_text = ""
        self.partC_audio_path = None
        self.partC_key_points = ""

    def to_dict(self):
        return {
            "meta": self.meta,
            "partA": {
                "video": os.path.basename(self.partA_video_path) if self.partA_video_path else None,
                "hidden_text": self.partA_hidden_text
            },
            "partB": {
                "situation": self.partB_situation,
                "situation_image": (_situation_image_arcname(self.partB_situation_image)
                                    if self.partB_situation_image else None),
                "listening_text": self.partB_listening_text,
                "listening_audio": os.path.basename(self.partB_listening_audio) if self.partB_listening_audio else None,
                "three_questions": [
                    {**q, "en_audio": os.path.basename(q["en_audio"]) if q.get("en_audio") else None}
                    for q in self.partB_three_questions
                ],
                "five_answers": [
                    {**q, "q_audio": os.path.basename(q["q_audio"]) if q.get("q_audio") else None}
                    for q in self.partB_five_answers
                ]
            },
            "partC": {
                "summary": self.partC_summary,
                "keywords": self.partC_keywords,
                "source_type": self.partC_source_type,
                "tts_text": self.partC_tts_text,
                "audio": os.path.basename(self.partC_audio_path) if self.partC_audio_path else None,
                "key_points": self.partC_key_points
            }
        }

    def from_dict(self, data, base_dir=None):
        self.meta = data.get("meta", self.meta)
        pa = data.get("partA", {})
        self.partA_hidden_text = pa.get("hidden_text", "")
        if pa.get("video") and base_dir:
            self.partA_video_path = os.path.join(base_dir, pa["video"])
        pb = data.get("partB", {})
        self.partB_situation = pb.get("situation", "")
        _si = pb.get("situation_image")
        self.partB_situation_image = (
            os.path.join(base_dir, _si) if _si and base_dir else None)
        self.partB_listening_text = pb.get("listening_text", "")
        if pb.get("listening_audio") and base_dir:
            self.partB_listening_audio = os.path.join(base_dir, pb["listening_audio"])
        self.partB_three_questions = [
            {**q, "en_audio": os.path.join(base_dir, q["en_audio"]) if q.get("en_audio") and base_dir else q.get("en_audio")}
            for q in pb.get("three_questions", [])
        ]
        self.partB_five_answers = [
            {**q, "q_audio": os.path.join(base_dir, q["q_audio"]) if q.get("q_audio") and base_dir else q.get("q_audio")}
            for q in pb.get("five_answers", [])
        ]
        pc = data.get("partC", {})
        self.partC_summary = pc.get("summary", "")
        self.partC_keywords = pc.get("keywords", "")
        # 旧包可能没有 source_type 字段 → 按有没有 audio 推断，别一律当 tts
        self.partC_source_type = pc.get("source_type") or (
            "audio" if pc.get("audio") else "tts")
        self.partC_tts_text = pc.get("tts_text", "")
        if pc.get("audio") and base_dir:
            self.partC_audio_path = os.path.join(base_dir, pc["audio"])
        self.partC_key_points = pc.get("key_points", "")

    def keep_only_parts(self, parts):
        """专项训练：只保留选定篇目（A/B/C）的数据，清掉未选篇目，
        使后续解析/批改/历史都只围绕选定内容，彻底忽略未选篇目数据。"""
        if "A" not in parts:
            self.partA_video_path = None
            self.partA_hidden_text = ""
        if "B" not in parts:
            self.partB_situation = ""
            self.partB_situation_image = None
            self.partB_listening_text = ""
            self.partB_listening_audio = None
            self.partB_three_questions = []
            self.partB_five_answers = []
        if "C" not in parts:
            self.partC_summary = ""
            self.partC_keywords = ""
            self.partC_source_type = "audio"
            self.partC_tts_text = ""
            self.partC_audio_path = None
            self.partC_key_points = ""

class PracticeSession:
    def __init__(self, package_name):
        self.package_name = package_name
        self.timestamp = datetime.datetime.now()
        self.partA_recording = None
        self.partB_slots = {}      # 以 "PartB_Q1" / "PartB_A1" 为键，重录时覆盖而非追加
        self.partC_recording = None
        self.evaluation = {}

# ------------------ 主窗口 ------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"SoloTalk {APP_VERSION} - 单机版听说模考编辑器")
        # ❗11-14 用户反馈「主窗口能不能宽小一点」：实测各页面自然 sizeHint
        #   最大只有 774px，1024 的最小宽度完全是把窗口硬撑出来的，练习页
        #   视频区因此被拉得远宽于 16:9 → mpv 左右填黑。收到 960 并给默认尺寸。
        self.setMinimumSize(960, 700)

        # 窗口图标（打包后图标可能在 _internal/ 下）
        _icon_path = _resolve_resource_file("xixi.ico")
        if _icon_path:
            self.setWindowIcon(QIcon(_icon_path))
        else:
            print("[ICON] xixi.ico 未找到，跳过窗口图标设置")

        self.current_package = SoloPackage()
        self.current_session = None
        # 用户偏好（目前只有「启动时自动检查更新」）
        self.settings = _load_settings()

        self.central = QStackedWidget()
        self.setCentralWidget(self.central)

        self.home_page = HomePage(self)
        self.editor_page = EditorPage(self)
        self.practice_page = PracticePage(self)
        self.history_page = HistoryPage(self)
        self.bank_page = QuestionBankPage(self)
        self.more_page = MorePage(self)

        self.central.addWidget(self.home_page)
        self.central.addWidget(self.editor_page)
        self.central.addWidget(self.practice_page)
        self.central.addWidget(self.history_page)
        self.central.addWidget(self.bank_page)
        self.central.addWidget(self.more_page)
        self.central.setCurrentWidget(self.home_page)

        # 拖入 .solo / .zip：整窗给「松开即可添加」的动画回应（见 _DropHintOverlay）。
        # 真正收 drop 的是本窗口；蒙层只是视觉层，不参与命中测试。
        self.setAcceptDrops(True)
        self._drop_overlay = _DropHintOverlay(self)
        self._drop_overlay.setGeometry(self.rect())

        # 启动后静默检查更新（后台线程，不阻塞 UI）；发现新版才弹框，由用户决定是否更新
        # 可在「更多 → 更新&下载地址」取消勾选「启动时自动检查更新」
        # 顺手清掉已装完的旧安装包（包版本 <= 当前版本），保留「已下载未安装」的更高版本
        QTimer.singleShot(5000, _cleanup_old_update_pkgs)
        if self.settings.get("auto_check_update", True):
            QTimer.singleShot(1500, self._check_update)
        else:
            print("[UPDATE] 已按用户设置跳过启动自动检查更新")

        self.resize(960, 720)
        self.show()

    def set_ui_font(self, family):
        """切换界面字体（「更多 → 个性化」调用）：立即生效 + 记住选择。

        family 是 Qt 字体族名；内嵌鸿蒙用哨兵 EMBEDDED_FONT_KEY 表示。
        """
        try:
            _set_ui_font_choice(family)
        except Exception as e:
            print(f"[FONT] 切换失败: {e}")
            return False
        self.settings[SETTINGS_FONT_KEY] = family
        _save_settings(self.settings)
        return True

    def go_to(self, page):
        # 保险：离开练习页面前，先彻底停止视频并解绑嵌入窗口。
        # 否则承载 mpv 视频的原生窗口可能残留在其它页面之上，导致「未响应」/点击穿透。
        try:
            if page is not self.practice_page and self.central.currentWidget() is self.practice_page:
                self.practice_page._stop_video()
        except Exception:
            pass
        self.central.setCurrentWidget(page)

    # ---------------- 拖入题目包（.solo / .zip） ----------------
    _DROP_EXTS = (".solo", ".zip")
    _DROP_OK_TITLE = "松开即可添加题目包"
    _DROP_BAD_TITLE = "这里只收题目包"
    _DROP_BAD_SUB = "只支持 .solo / .zip 题目包，其它文件请用「练习 → 选择题目包」打开"

    @classmethod
    def _dropped_packages(cls, mime):
        """从拖放数据里挑出**真实存在**的题目包路径（多个全收，实际只开第一个）。"""
        out = []
        if mime is None or not mime.hasUrls():
            return out
        for u in mime.urls():
            try:
                p = u.toLocalFile()
            except Exception:
                continue
            if p and p.lower().endswith(cls._DROP_EXTS) and os.path.isfile(p):
                out.append(os.path.abspath(p))
        return out

    def _drop_block_reason(self):
        """当前状态不适合再开新包时返回原因；空串 = 可以放。"""
        try:
            if (self.central.currentWidget() is self.practice_page
                    and getattr(self.practice_page, "_exam_active", False)):
                return "正在练习 / 模考中，请先结束本次练习，再打开新的题目包。"
        except Exception:
            pass
        return ""

    def _drop_state(self, mime):
        """→ (包路径列表, 是否可投放, 提示三元组或 None)

        三种情况：可以放 / 拖的是题目包但现在不能放 / 拖的根本不是题目包。
        """
        pkgs = self._dropped_packages(mime)
        reason = self._drop_block_reason() if pkgs else ""
        if pkgs and not reason:
            # 副标题带上文件名：拖多个进来时也能确认"要打开的是哪一个"
            name = os.path.basename(pkgs[0])
            if len(name) > 40:
                name = name[:39] + "…"
            more = f"（另有 {len(pkgs) - 1} 个未处理）" if len(pkgs) > 1 else ""
            sub = f"{name}{more}\n松手后可选择练习、模考、专项训练或编辑"
            return pkgs, True, (True, self._DROP_OK_TITLE, sub)
        if reason:
            return pkgs, False, (False, "先结束当前练习", reason)
        if mime is not None and mime.hasUrls():
            return [], False, (False, self._DROP_BAD_TITLE, self._DROP_BAD_SUB)
        return [], False, None

    def dragEnterEvent(self, event):
        pkgs, ok, hint = self._drop_state(event.mimeData())
        if hint is None:
            event.ignore()
            return
        self._drop_overlay.show_hint(*hint)
        if ok:
            event.acceptProposedAction()
        else:
            # ❗不接受也要 accept()：否则 Qt 之后不再投递 dragMove / dragLeave，
            #   蒙层就永远收不到"移出"，卡在屏幕上。用 IgnoreAction 让光标保持"禁止"。
            event.accept()
            event.setDropAction(Qt.IgnoreAction)

    def dragMoveEvent(self, event):
        pkgs, ok, hint = self._drop_state(event.mimeData())
        if hint is None:
            event.ignore()
            return
        self._drop_overlay.show_hint(*hint)   # 幂等：状态没变不会重启动画
        if ok:
            event.acceptProposedAction()
        else:
            event.accept()
            event.setDropAction(Qt.IgnoreAction)

    def dragLeaveEvent(self, event):
        self._drop_overlay.hide_hint()
        event.accept()

    def dropEvent(self, event):
        pkgs, ok, hint = self._drop_state(event.mimeData())
        self._drop_overlay.hide_hint()
        if not ok:
            event.ignore()
            if hint is not None:
                FluentMessageDialog.warning(self, hint[1], hint[2].replace("\n", " "))
            return
        event.acceptProposedAction()
        path = pkgs[0]
        print(f"[DROP] 拖入题目包: {path}"
              + (f"（另有 {len(pkgs) - 1} 个未处理）" if len(pkgs) > 1 else ""))
        # 等蒙层淡完（130ms）再弹四选一，否则对话框会把淡出动画切成两半
        QTimer.singleShot(110, lambda p=path: self.open_package_from_path(p))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        ov = getattr(self, "_drop_overlay", None)
        if ov is not None:
            ov.setGeometry(self.rect())

    def open_package_from_path(self, path):
        """拖入 / 文件关联（双击 .solo）共用入口：四选一 → 分流。

        与 `main()` 里处理 `sys.argv` 的那段完全同一条链路，避免两处逻辑跑偏。
        """
        if not path or not os.path.isfile(path):
            FluentMessageDialog.warning(self, "打开失败", f"找不到题目包文件：\n{path}")
            return
        dlg = PackageOpenDialog(self, path)
        dlg.exec_()
        key = dlg.clicked_key
        if key == "practice":
            self.home_page.load_and_start("practice", path=path)
        elif key == "exam":
            self.home_page.load_and_start("exam", path=path)
        elif key == "special":
            # 专项：load_and_start 内部先弹 SpecialPartsDialog 选 A/B/C 篇目再裁剪
            self.home_page.load_and_start("special", path=path)
        elif key == "edit":
            self.go_to(self.editor_page)
            self.editor_page.open_package(path=path)
        # 取消 / 直接关窗 → 停在当前页，不加载题目包

    def closeEvent(self, event):
        # 如果当前在练习页面且考试中，需确认中途退出
        if self.central.currentWidget() == self.practice_page:
            if not self.practice_page.request_exit():
                event.ignore()
                return
        # 释放播放后端（mpv 需显式 stop + terminate + 置 None，否则进程退出可能卡住）
        try:
            self.practice_page.release_player()
        except Exception:
            pass
        # 详情页「原文回放」的独立 mpv 实例也要断开（stop + 断引用，不 terminate）
        try:
            _replay_shutdown()
        except Exception:
            pass
        # 时长探测用的独立 mpv 实例（不释放会占着 libmpv dll，安装包覆盖时被占用）
        try:
            _shutdown_mpv()
        except Exception:
            pass
        # ❗自动更新：必须在清理完播放器之后再拉起安装器 —— 它要覆盖 exe 和 mpv dll，
        #   而这段 cmd 会先等本进程退出，所以启动动作放在 accept() 前一刻最稳。
        pending = getattr(self, "_pending_install", "")
        if pending:
            self._pending_install = ""
            self._launch_installer(pending)
        event.accept()

    def _check_update(self, manual=False):
        """后台检查更新。发现新版本时弹框，由用户选「立即更新」（自动下载 → 打开安装向导）
        或「前往下载」（浏览器手动下）。

        manual=False：启动时自动检查 —— 仅「有新版」弹提示框，其余静默。
        manual=True ：用户点「检查更新」—— 无论结果（有新版本 / 已是最新 / 检查失败）
                      都给反馈，避免"点了没反应"。
        """
        if getattr(self, "_updater", None) and self._updater.isRunning():
            # 正在检查：手动点击则记下"要提示"，等这次结果回来一起给
            if manual:
                self._updater_manual = True
            return
        self._updater_manual = bool(manual)
        self._updater = UpdateChecker()
        self._updater.update_available.connect(self.show_update_dialog)
        self._updater.no_update.connect(self._on_update_none)
        self._updater.check_failed.connect(self._on_update_failed)
        self._updater.start()

    def _on_update_none(self):
        """检查完成：已是最新。启动自动检查时静默；手动点击时给提示。"""
        if not getattr(self, "_updater_manual", False):
            return
        self._updater_manual = False
        print("[UPDATE] 手动检查：已是最新，给出提示")
        FluentMessageDialog(
            self, "检查更新",
            f"当前已是最新版本 SoloTalk {APP_VERSION}。",
            informative="发现新版本时可直接点「立即更新」自动下载安装，也可以前往发布页手动下载。",
            icon=D_ICON_OK, icon_color="#4CAF50",
            buttons=(("好的", "primary", "ok"),)).exec_()

    def _on_update_failed(self, msg):
        """检查完成：无法获取更新信息。启动自动检查时静默；手动点击时给提示。"""
        if not getattr(self, "_updater_manual", False):
            return
        self._updater_manual = False
        print(f"[UPDATE] 手动检查：失败（{msg}），给出提示")
        FluentMessageDialog(
            self, "检查更新失败",
            "无法获取更新信息，请检查网络后重试。",
            informative=msg or "",
            icon=D_ICON_WARN,
            buttons=(("知道了", "primary", "ok"),)).exec_()

    def show_update_dialog(self, info):
        """展示「发现新版本」对话框。

        三种出路：稍后提醒 / 前往发布页手动下载 / **一键自动更新**（下载安装包 →
        校验 → 打开安装向导 → 装完自动重启）。自动更新只在打包版（frozen）且 version.json
        给了 `setup_url` 时出现；源码运行或老 version.json 自动退化成手动下载。
        """
        self._updater_manual = False   # 已有结果，清掉手动提示标志
        ver = str(info.get("version", ""))
        print(f"[UPDATE] 弹出更新提示对话框（新版本 {ver}）")
        has_setup = bool(str(info.get("setup_url", "") or "").strip())
        auto_ok = has_setup and bool(getattr(sys, "frozen", False))
        cached = _local_pkg_ready(info) if has_setup else ""
        dlg = QDialog(self)
        dlg.setWindowTitle("发现新版本")
        # 去掉标题栏右上角的 "?"（Qt 默认的上下文帮助按钮）
        dlg.setWindowFlags(dlg.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        dlg.setMinimumWidth(460)
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel(f"<b>发现新版本 SoloTalk {ver}</b>"))
        notes = info.get("notes", "")
        if notes:
            tb = QTextEdit(notes)
            tb.setReadOnly(True)
            tb.setMaximumHeight(180)
            layout.addWidget(tb)

        def _go():
            url = info.get("url", "")
            if url:
                print(f"[UPDATE] 用户点击「前往下载」，打开: {url}")
                QDesktopServices.openUrl(QUrl(url))
            dlg.accept()

        want_auto = {"v": False}

        def _auto():
            want_auto["v"] = True
            dlg.accept()

        box = QHBoxLayout()
        box.addStretch(1)
        btn_later = QPushButton("稍后提醒")
        btn_later.setCursor(Qt.PointingHandCursor)
        btn_later.setFixedHeight(38)
        btn_later.setMinimumWidth(104)
        _bind_font(btn_later, 13)
        btn_later.setStyleSheet(FluentMessageDialog._btn_qss("secondary"))
        btn_later.clicked.connect(
            lambda: (print("[UPDATE] 用户选择「稍后提醒」"), dlg.reject()))
        box.addWidget(btn_later)

        btn_open = QPushButton("前往下载")
        btn_open.setCursor(Qt.PointingHandCursor)
        btn_open.setFixedHeight(38)
        btn_open.setMinimumWidth(104)
        _bind_font(btn_open, 13, medium=not auto_ok)
        btn_open.setStyleSheet(
            FluentMessageDialog._btn_qss("secondary" if auto_ok else "primary"))
        btn_open.clicked.connect(_go)
        box.addWidget(btn_open)

        if auto_ok:
            btn_auto = QPushButton("安装更新" if cached else "立即更新")
            btn_auto.setCursor(Qt.PointingHandCursor)
            btn_auto.setFixedHeight(38)
            btn_auto.setMinimumWidth(104)
            _bind_font(btn_auto, 13, medium=True)
            btn_auto.setStyleSheet(FluentMessageDialog._btn_qss("primary"))
            btn_auto.setDefault(True)
            btn_auto.clicked.connect(_auto)
            box.addWidget(btn_auto)
            tip = QLabel("点「立即更新」会自动下载安装包，下好会弹出安装向导（进度看得见）；"
                         "安装时程序会关闭，装好自动重新打开，题包、录音和历史记录都会保留。")
            tip.setWordWrap(True)
            tip.setStyleSheet(f"color:{D_MUTED}; font-size:12px; background:transparent;")
            layout.addWidget(tip)
        layout.addLayout(box)
        dlg.exec_()
        if want_auto["v"]:
            if cached:
                print(f"[UPDATE] 本地已有安装包，直接进入安装确认：{cached}")
                self._offer_install(cached, info)
            else:
                self._start_update_download(info)

    # ---------- 自动更新：下载 → 校验 → 安装向导 → 自动重启 ----------
    def _start_update_download(self, info):
        """下载安装包（带进度）。下完再问一次是否安装，绝不偷偷装。"""
        if not str(info.get("setup_url", "") or "").strip():
            return
        dlg = UpdateDownloadDialog(self, info)
        dlg.exec_()
        if dlg.err:
            print(f"[UPDATE] 下载失败: {dlg.err}")
            FluentMessageDialog.warning(
                self, "更新失败",
                f"安装包下载失败：\n{dlg.err}\n\n"
                "可以稍后重试，或点「前往下载」到发布页手动下载安装。")
            return
        if not dlg.downloaded_path:
            print("[UPDATE] 用户取消下载")
            return
        self._offer_install(dlg.downloaded_path, info)

    def _offer_install(self, path, info):
        """二次确认后才真正安装（会关闭程序）。"""
        ver = str(info.get("version", ""))
        reply = FluentMessageDialog.question(
            self, "安装更新",
            f"SoloTalk {ver} 的安装包已就绪。\n\n"
            "现在安装吗？安装过程会关闭当前程序，装好后自动重新打开；"
            "题包、录音、历史记录都在用户数据目录里，不会被删除。",
            buttons=QMessageBox.Yes | QMessageBox.No,
            default=QMessageBox.Yes)
        if reply != QMessageBox.Yes:
            print("[UPDATE] 用户选择稍后安装")
            FluentMessageDialog.information(
                self, "稍后安装",
                f"安装包已保存到：\n{path}\n\n双击该文件即可安装。")
            return
        if not os.path.isfile(path):
            # ❗别只弹个「不存在」就结束：用户已经点了「是」，回首页等于白跑一趟。
            #   直接给一条「现在重新下载」的路，省得他自己回去再点一遍「立即更新」。
            retry = FluentMessageDialog.question(
                self, "安装包不存在",
                f"找不到安装包：\n{path}\n\n"
                "它可能已被清理，或被杀毒软件拦截删除。\n要现在重新下载吗？",
                buttons=QMessageBox.Yes | QMessageBox.No,
                default=QMessageBox.Yes)
            if retry == QMessageBox.Yes:
                print("[UPDATE] 安装包缺失，用户选择重新下载")
                self._start_update_download(info)
            return
        if not getattr(sys, "frozen", False):
            FluentMessageDialog.information(
                self, "源码运行模式",
                "当前是源码运行（非打包版），不会自动安装。\n"
                f"安装包已保存到：\n{path}\n\n双击即可安装。")
            return
        print("[UPDATE] 用户确认安装，准备退出并启动安装向导")
        # 关窗 → closeEvent 里先释放播放器，再拉起安装器（见 closeEvent 末尾）
        self._pending_install = path
        self.close()
        if getattr(self, "_pending_install", ""):
            # close() 被中途退出确认拦下了，用户没真的退出 → 取消本次安装
            self._pending_install = ""
            print("[UPDATE] 用户取消了退出，本次安装放弃")

    def _launch_installer(self, setup_path):
        """交给一段临时 .bat 完成「等主程序退出 → 显示安装向导 → 重新启动」。

        ❗为什么必须落成 .bat，而不是把整条命令塞给 `cmd /c`：
          subprocess 传 list 时 Windows 按 list2cmdline 把内层引号转义成 `\\"`，
          cmd 再解析一遍就乱了 —— 实测会弹「Windows 找不到 '\\' 文件」，
          安装根本没启动（用户 11:51 遇到的正是这个）。
          写进 .bat 由 cmd 自己按批处理语法解析，引号不会再被二次转义。

        ❗不再用 /SILENT：用户要求看得见安装过程。装完后 Inno 的 [Run] postinstall
          会拉起程序；这里再兜一层启动，但先检查「是否已在运行」，避免开两份。

        用 cmd 而不是直接 Popen 安装包：安装器要覆盖正在运行的 exe，必须等本进程
        完全退出，而本进程退出后就没人再拉起它了，所以要把整条链交给独立进程。
        PrivilegesRequired=lowest 装到 %LOCALAPPDATA%，不会弹 UAC。
        """
        if not getattr(sys, "frozen", False):
            print("[UPDATE] 源码运行模式：不执行安装，交给用户手动双击")
            return False
        setup_path = os.path.normpath(setup_path)
        exe = os.path.normpath(sys.executable)   # start 对正斜杠路径不可靠
        if not os.path.isfile(setup_path):
            print(f"[UPDATE] 安装包不存在: {setup_path}")
            return False
        bat = os.path.join(tempfile.gettempdir(), "solotalk_update.bat")
        # ❗所有系统命令都写全路径：PATH 里若有 Git/MSYS 的同名程序（find.exe 等），
        #   裸写 `find /i` 会被顶掉并报 "find: 非法选项"（实测踩过）。
        sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
        script = [
            "@echo off",
            "rem generated by SoloTalk, runs once per update",
            f'"{os.path.join(sys32, "ping.exe")}" -n 4 127.0.0.1 >nul',   # ≈3 秒等主程序释放资源
            f'start "" /wait "{setup_path}" /NORESTART /CLOSEAPPLICATIONS',
            f'"{os.path.join(sys32, "ping.exe")}" -n 4 127.0.0.1 >nul',
            # 向导装完 Inno 可能已经拉起程序，已在运行就不再开第二份
            f'"{os.path.join(sys32, "tasklist.exe")}" /fi "imagename eq SoloTalk.exe" /nh 2>nul'
            f' | "{os.path.join(sys32, "find.exe")}" /i "SoloTalk.exe" >nul && goto done',
            f'start "" "{exe}"',
            ":done",
        ]
        try:
            with open(bat, "w", encoding="mbcs", errors="replace", newline="\r\n") as f:
                f.write("\n".join(script) + "\n")
            subprocess.Popen(["cmd", "/c", bat], creationflags=0x08000000, close_fds=True)
            print(f"[UPDATE] 已交给批处理执行安装：{bat}")
            return True
        except Exception as e:
            print(f"[UPDATE] 启动安装程序失败: {type(e).__name__}: {e}")
            return False

class _SmoothScroll(QObject):
    """给 QAbstractScrollArea 加缓动滚动（微信 / SecRandom 那种跟手又顺滑的手感）。

    ⚠️ 只接管鼠标滚轮：把它换成对滚动条的 QPropertyAnimation。
       拖动滚动条、键盘 PgUp/PgDn、惯性触摸都不受影响。
    ⚠️ 这个类必须在 `from PyQt5.QtCore import *` 之后定义 —— 基类 QObject 是定义期就要求值的，
       放在文件顶部的字体工具区（Qt 导入之前）会直接 NameError。
    """

    DURATION_MS = 190     # 缓动时长（太长会显得"没反应"，190ms 仍有明显缓动）
    PX_PER_NOTCH = 100    # 滚轮一格 100px（原生只滚 3 行≈58px，长页面要滚到手酸）

    def __init__(self, area):
        super().__init__(area)
        self._v = area.verticalScrollBar()
        self._h = area.horizontalScrollBar()
        self._av = self._make_anim(self._v)
        self._ah = self._make_anim(self._h)
        area.viewport().installEventFilter(self)

    def _make_anim(self, bar):
        a = QPropertyAnimation(bar, b"value", self)
        a.setEasingCurve(QEasingCurve.OutCubic)
        a.setDuration(self.DURATION_MS)
        return a

    def _glide(self, anim, bar, delta_px):
        """把滚动条从当前位置缓动到目标位置；返回 False 表示这条轴滚不动。"""
        target = max(bar.minimum(), min(bar.maximum(), int(bar.value() + delta_px)))
        if target == bar.value():
            return False
        # 连滚时从「当前实际位置」续接，不排队、不卡顿
        anim.stop()
        anim.setStartValue(bar.value())
        anim.setEndValue(target)
        anim.start()
        return True

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Wheel:
            pd, ad = ev.pixelDelta(), ev.angleDelta()
            if pd.y() or pd.x():                 # 触摸板 / 高精度滚轮：按像素
                dy, dx = -pd.y(), -pd.x()
            else:                                # 普通滚轮：一格 120
                dy = -ad.y() / 120.0 * self.PX_PER_NOTCH
                dx = -ad.x() / 120.0 * self.PX_PER_NOTCH
            if dy and self._glide(self._av, self._v, dy):
                return True
            if dx and self._glide(self._ah, self._h, dx):
                return True
        return super().eventFilter(obj, ev)


def _install_smooth_scroll():
    """给当前已存在的所有 QScrollArea 装上缓动滚动（在 MainWindow 构造完之后调用）。"""
    n = 0
    for w in QApplication.allWidgets():
        if isinstance(w, QScrollArea):
            _SmoothScroll(w)
            n += 1
    print(f"[UI] 已为 {n} 个滚动区域启用缓动滚动")
    return n


# ══════════════════ 「练习详情」对话框的 Fluent 控件工厂 ══════════════════
# ❗ 为什么详情页必须用「真控件」而不是继续拼 HTML：
#   QTextBrowser 的富文本引擎**完全不支持 border-radius / box-shadow**（实测：圆角色块
#   角落像素是纯色 —— 即方角；色块上方也没有阴影渐变）。而 SecRandom / ClassIsland 那套
#   观感的核心恰恰是"大圆角卡片"，用 HTML 拼永远拼不出圆角，只能上真 QFrame + QSS。
#   旧的 HTML 版保留在 `_detail_html_legacy()` 里做异常兜底。

D_BG_TOP, D_BG_BOT = "#F7FBFF", "#EDF6FC"      # 页面渐变（与首页同源）
D_CARD, D_BD, D_LINE = "#FFFFFF", "#E3ECF3", "#EEF3F7"
D_TEXT, D_SUB, D_MUTED = "#1A2B3C", "#5A6B7B", "#9AA7B4"
# ❗表头列分隔线专用色：必须比 D_LINE(#EEF3F7) 明显。
#   原用 D_LINE 画表头 border-right，颜色 (238,243,247) 与表头灰底 (240,240,240)
#   几乎同亮度 → 用户完全看不到分隔线（"分隔线呢？"），也就找不到拖拽把手。
D_DIV = "#BCCFE0"
D_ACCENT, D_ACCENT_DEEP, D_ACCENT_SOFT = "#66CCFF", "#0A9BE0", "#E8F6FF"

# 单色线性图标（24×24 描边风格，与首页同一套视觉语言；Feather 风格路径，MIT）
D_ICON_PKG = [
    "M16.5 9.4l-9-5.19",
    "M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73"
    "l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z",
    "M3.27 6.96L12 12.01l8.73-5.05",
    "M12 22.08V12",
]
D_ICON_MIC = [
    "M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z",
    "M19 10v2a7 7 0 0 1-14 0v-2",
    "M12 19v4",
    "M8 23h8",
]
D_ICON_CHART = ["M18 20V10", "M12 20V4", "M6 20v-6"]
D_ICON_WARN = [   # 警示三角（Feather alert-triangle）：Fluent 弹窗用
    "M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z",
    "M12 9v4",
    "M12 17h.01",
]
D_ICON_DOC = [
    "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z",
    "M14 2v6h6",
    "M16 13H8",
    "M16 17H8",
    "M10 9H8",
]
D_ICON_CHAT = [     # 对话气泡（Feather message-circle）：Part B 角色扮演用
    "M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7"
    " 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8"
    " 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8z",
]
D_ICON_FOLDER = [   # 文件夹（Feather folder）：「打开录音文件夹」链接用
    "M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z",
    "M8 15h8",
]
D_ICON_EDIT = [     # 铅笔（Feather edit-3）：编辑模式标题 / 编辑页用
    "M12 20h9",
    "M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z",
]
D_ICON_UPLOAD = [   # 上传（Feather upload）：选择视频 / 选择音频按钮用
    "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4",
    "M17 8l-5-5-5 5",
    "M12 3v12",
]
D_ICON_IMAGE = [   # 图片（Feather image）：情景介绍配图用
    "M19 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V5a2 2 0 0 0-2-2z",
    "M8.5 10a1.5 1.5 0 1 0 0-3 1.5 1.5 0 0 0 0 3z",
    "M21 15l-5-5L5 21",
]
D_ICON_OK = [   # 对勾圆环（Feather check-circle）：确认 / 已是最新 提示用
    "M22 11.08V12a10 10 0 1 1-5.93-9.14",
    "M22 4L12 14.01l-3-3",
]
# 「更多」页左侧导航专用（2026-11-06 换掉彩色 emoji，统一单色线性图标）
D_ICON_SLIDERS = [   # 个性化
    "M4 21v-7", "M4 10V3", "M12 21v-9", "M12 8V3", "M20 21v-5", "M20 12V3",
    "M1 14h6", "M9 8h6", "M17 16h6",
]
D_ICON_TOOL = [      # 模型检查（Feather tool）
    "M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94"
    "l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z",
]
D_ICON_INFO = [      # 关于
    "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20z",
    "M12 16v-4", "M12 8h.01",
]
D_ICON_DOWNLOAD = [  # 更新&下载地址（Feather download）
    "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4",
    "M7 10l5 5 5-5", "M12 15V3",
]
D_ICON_PLUS = ["M12 5v14", "M5 12h14"]     # 增加一条标准答案
D_ICON_MINUS = ["M5 12h14"]                 # 删除一条标准答案


def _d_label(text, size_px=13, color=D_TEXT, medium=False, bold=False,
             wrap=True, selectable=False, parent=None):
    """详情页通用文字：走 _bind_font 登记，用户切全局字体时会一起变。

    ❗ 这里必须用 RichText + 转义，两个坑一起踩过：
      ① **尾部空白**：题目包里 `en_question` 结尾自带 `\\n\\n`，不 strip 掉就凭空多出两行
         空白（实测那一行从 54px 变成 88px，标题和答案之间裂开一道缝）。
      ② **PlainText 的行高算不准**：QLabel 纯文本 + wordWrap 算出的 sizeHint/heightForWidth
         对英文会虚高，多出来的高度被布局当成空闲分给文字 —— 整张「题目内容」卡凭空多出
         约 360px，到处是缝隙。改成富文本后走 QTextDocument 排版，高度才准。
      既然是富文本就必须转义（`&<>"`），并把 `\\n` 转成 `<br>`（否则换行会被折叠成空格）。
    """
    lb = QLabel(parent)
    lb.setTextFormat(Qt.RichText)
    lb.setText(f"<span style='color:{color}'>{_esc(str(text).strip())}</span>")
    lb.setWordWrap(wrap)
    if selectable:
        lb.setTextInteractionFlags(Qt.TextSelectableByMouse)
    _bind_font(lb, size_px, medium=medium, bold=bold)
    lb.setStyleSheet("background:transparent;")
    return lb


def _d_hline():
    ln = QFrame()
    ln.setObjectName("dLine")
    ln.setFixedHeight(1)
    ln.setStyleSheet(f"#dLine{{background:{D_LINE};border:none;}}")
    return ln


class _DropHintOverlay(QWidget):
    """拖入题目包时盖满主窗口的「松手即可添加」回应层。

    为什么要有它：以前把 .solo 拖到窗口上**毫无反应**（窗口根本没开 acceptDrops），
    用户不知道是「拖错了位置」还是「软件不支持」。现在按系统级拖放的一致做法给回应：

      拖入有效题目包 → 整窗淡入磨砂蒙层 + 边缘虚线缓慢流动 + 「松开即可添加题目包」
      拖到别的东西 / 正在练习 → 同一层切灰态，说明为什么不能放
      松手或移出窗口 → 快速淡出

    ❗纯视觉层：`WA_TransparentForMouseEvents` 让它不参与命中测试，拖放事件照旧落到
      MainWindow（真正 accept 的地方）。所以它既不会挡拖拽，也点不坏下面的按钮。
    ❗不用 QGraphicsOpacityEffect 做淡入：它会把子控件的自绘内容一起吃掉（画进度条
      时踩过），这里自己维护 alpha 属性 + QPropertyAnimation。
    """

    _PAD = 14            # 虚线框距窗口边缘
    _DASH_ON, _DASH_OFF = 7, 6
    _RING = 84           # 图标圆底直径（px）

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        # 不自己擦背景：蒙层要透出下面那张窗口快照，形成"磨砂"而不是一块死白板
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self._alpha = 0.0
        self._phase = 0.0
        self._valid = True
        self._title = ""
        self._sub = ""
        self._snap = None
        self._icon_ok = None
        self._icon_bad = None
        self._anim = QPropertyAnimation(self, b"alpha", self)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self._anim.finished.connect(self._on_fade_done)
        # 虚线流动 / 圆底呼吸：只在可见时跑
        self._march = QTimer(self)
        self._march.setInterval(50)
        self._march.timeout.connect(self._tick)
        self.hide()

    # ---------------- 动画属性 ----------------
    def _get_alpha(self):
        return self._alpha

    def _set_alpha(self, value):
        self._alpha = max(0.0, min(1.0, float(value)))
        self.update()

    alpha = pyqtProperty(float, _get_alpha, _set_alpha)

    def _tick(self):
        self._phase += 2.0
        self.update()

    def _fade_to(self, target):
        target = 1.0 if target >= 0.5 else 0.0
        if abs(self._alpha - target) < 0.01:
            if target <= 0.0 and self.isVisible():
                self._march.stop()
                self.hide()
            return
        self._anim.stop()
        self._anim.setStartValue(self._alpha)
        self._anim.setEndValue(target)
        # 淡出比淡入利落一点（松手后要马上看四选一，不该拖着）
        self._anim.setDuration(190 if target > self._alpha else 130)
        self._anim.start()

    def _on_fade_done(self):
        if self._alpha <= 0.001:
            self._march.stop()
            self.hide()

    # ---------------- 对外 ----------------
    def show_hint(self, valid, title, sub):
        """显示（或就地切换）提示。重复调用是幂等的 —— dragMove 会每帧来一次。"""
        self._valid = bool(valid)
        self._title = title
        self._sub = sub
        par = self.parentWidget()
        if not self.isVisible():
            # 只在"从隐藏到显示"这一下抓快照：抓完才 show，不会把自己也拍进去
            try:
                self._snap = par.grab() if par is not None else None
            except Exception:
                self._snap = None
            if par is not None:
                self.setGeometry(par.rect())
            self.raise_()
            self.show()
        if not self._march.isActive():
            self._march.start()
        self._fade_to(1.0)

    def hide_hint(self):
        if self.isVisible():
            self._fade_to(0.0)

    # ---------------- 绘制 ----------------
    def _icon(self, valid):
        attr = "_icon_ok" if valid else "_icon_bad"
        pm = getattr(self, attr)
        if pm is None:
            pm = _svg_pixmap(D_ICON_DOWNLOAD if valid else D_ICON_WARN,
                             D_ACCENT_DEEP if valid else "#8B98A6", 38)
            setattr(self, attr, pm)
        return pm

    def paintEvent(self, event):
        a = self._alpha
        if a <= 0.001:
            return
        r = self.rect()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.setOpacity(a)
        try:
            # ① 打底：窗口快照 + 冷白纱（≈91% 不透明，内容只剩轮廓，不抢字）
            if self._snap is not None and not self._snap.isNull():
                p.drawPixmap(r, self._snap)
                p.fillRect(r, QColor(246, 250, 254, 233))
            else:
                p.fillRect(r, QColor(246, 250, 254, 252))

            # ② 整窗边缘虚线圈：缓慢流动 = "这一整块都能放"
            pen = QPen(QColor(D_ACCENT_DEEP if self._valid else "#A3AFBB"), 2)
            pen.setDashPattern([self._DASH_ON, self._DASH_OFF])
            pen.setDashOffset(-(self._phase % (self._DASH_ON + self._DASH_OFF)))
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(
                QRectF(r).adjusted(self._PAD, self._PAD, -self._PAD, -self._PAD), 16, 16)

            # ③ 图标圆底（呼吸）+ 标题 + 说明；淡入过程中整体从下往上浮 10px
            rise = (1.0 - a) * 10.0
            cx = r.center().x()
            cy = r.center().y() - 12 + rise
            tri = (self._phase % 34.0) / 34.0
            pulse = 1.0 - abs(2.0 * tri - 1.0)
            d = float(self._RING)
            ring = QRectF(cx - d / 2, cy - d / 2, d, d)
            halo = QColor(D_ACCENT if self._valid else "#C6D0D9")
            halo.setAlpha(int(58 * (1.0 - pulse)))
            p.setPen(Qt.NoPen)
            p.setBrush(halo)
            pad = 6 + 10 * pulse
            p.drawEllipse(ring.adjusted(-pad, -pad, pad, pad))
            p.setBrush(QColor(D_ACCENT_SOFT if self._valid else "#F0F3F6"))
            p.drawEllipse(ring)
            ipm = self._icon(self._valid)
            if ipm is not None and not ipm.isNull():
                p.drawPixmap(int(round(cx - 19)), int(round(cy - 19)), ipm)

            top = ring.bottom() + 22
            p.setFont(_ui_font(19, medium=True))
            p.setPen(QColor(D_TEXT))
            p.drawText(QRectF(r.left() + 36, top, r.width() - 72, 30),
                       Qt.AlignHCenter | Qt.AlignVCenter, self._title)
            p.setFont(_ui_font(13))
            p.setPen(QColor(D_SUB))
            p.drawText(QRectF(r.left() + 36, top + 34, r.width() - 72, 62),
                       Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, self._sub)
        finally:
            p.end()


def _open_local_dir(path, parent=None):
    """在资源管理器里打开一个本地目录；不存在就逐级往上找最近的存在目录。"""
    d = os.path.abspath(path or "")
    while d and not os.path.isdir(d):
        _up = os.path.dirname(d)
        if _up == d:
            break
        d = _up
    if not os.path.isdir(d):
        try:
            FluentMessageDialog(parent, "目录不存在", f"目录不存在：{path}",
                                icon=D_ICON_WARN,
                                buttons=(("知道了", "primary", "ok"),)).exec_()
        except Exception:
            pass
        return False
    QDesktopServices.openUrl(QUrl.fromLocalFile(d))
    return True


def _recordings_root_dir(data=None):
    """「本次录音所在目录」→ 退到 exe/py 同级的 recordings/。

    录音存的是相对路径（`recordings/<题包名>/xxx.wav`），cwd 不一定是程序目录，
    所以统一用 `_BASE_DIR` 去拼；找不到就退到 recordings 根，再不行退程序目录。
    """
    def _abs(p):
        if os.path.isabs(p):
            return p
        for base in (_DATA_DIR, _BASE_DIR):   # ❗重定向后优先新数据根，旧数据仍在程序目录
            q = os.path.join(base, p)
            if os.path.exists(q):
                return q
        return os.path.join(_DATA_DIR, p)

    rec = (data or {}).get("recordings", {}) or {}
    cands = []
    for v in (rec.get("partA", ""), rec.get("partC", "")):
        if v:
            cands.append(v)
    pb = rec.get("partB", {})
    if isinstance(pb, dict):
        cands += [v for v in pb.values() if v]
    elif isinstance(pb, list):
        cands += [v for v in pb if v]
    for p in cands:
        d = os.path.dirname(_abs(p))
        if os.path.isdir(d):
            return d
    root = RECORDINGS_DIR   # 11-14 起已是绝对路径（跟随可写数据根）
    return root if os.path.isdir(root) else _BASE_DIR


def _d_card(title=None, icon_paths=None, plain=False):
    """Fluent 白卡片：圆角 14 + 1px 淡描边 + 标题行 + 细分割线。返回 (卡片, 内容布局)。

    plain=True：只保留标题行/分割线，去掉自己的白底和边框 —— 用于「标签页已经有一层
    面板」的编辑页，避免卡片套卡片。
    """
    f = QFrame()
    f.setObjectName("dCard")
    if plain:
        f.setStyleSheet("#dCard{background:transparent;border:none;border-radius:0;}")
    else:
        f.setStyleSheet(
            f"#dCard{{background:{D_CARD};border:1px solid {D_BD};border-radius:14px;}}")
    v = QVBoxLayout(f)
    if plain:
        v.setContentsMargins(0, 15, 0, 17)
    else:
        v.setContentsMargins(18, 15, 18, 17)
    v.setSpacing(11)
    if title:
        hd = QHBoxLayout()
        hd.setSpacing(8)
        if icon_paths:
            ic = QLabel()
            ic.setFixedSize(18, 18)
            ic.setStyleSheet("background:transparent;")
            ic.setPixmap(_svg_pixmap(icon_paths, D_ACCENT_DEEP, 18))
            hd.addWidget(ic)
        hd.addWidget(_d_label(title, 15, D_TEXT, medium=True, wrap=False))
        hd.addStretch(1)
        v.addLayout(hd)
        v.addWidget(_d_hline())
    return f, v


def _d_panel(bg, border, radius=10, margins=(14, 11, 14, 12), spacing=6):
    """带底色的圆角面板（真控件，QSS 的 border-radius 在 QFrame 上是真生效的）。"""
    f = QFrame()
    f.setObjectName("dPanel")
    f.setStyleSheet(
        f"#dPanel{{background:{bg};border:1px solid {border};border-radius:{radius}px;}}")
    v = QVBoxLayout(f)
    v.setContentsMargins(*margins)
    v.setSpacing(spacing)
    return f, v


def _d_chip(text, fit=False):
    """小标签：浅蓝底、圆角、可选中复制。

    fit=False（默认，录音文件名）/ 允许断行并填满所在列，长文件名不会撑爆列宽；
    fit=True（头部模式徽标）/ 按内容自适应宽度、不折行 —— 否则会被布局压到
    最小宽度（60px）后竖排换行，和右上角时间戳叠在一起。
    """
    lb = _d_label(text, 12, "#283593", wrap=not fit, selectable=True)
    lb.setObjectName("dChip")
    if fit:
        lb.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
    else:
        lb.setMinimumWidth(60)
        # 文件名很长且没有空格时，允许 QLabel 在任意位置断行，避免把列撑爆
        lb.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    lb.setStyleSheet(
        "#dChip{background:#F2F8FD;border:1px solid #DCE9F3;border-radius:8px;"
        "color:#283593;padding:6px 10px;}")
    return lb


def _d_score_row(lab, sim, pts, pts_color, per, bar_color):
    """三问/五答 的一行：白底 + 左侧彩色竖条。"""
    f = QFrame()
    f.setObjectName("dSRow")
    f.setStyleSheet(
        f"#dSRow{{background:#FFFFFF;border:none;border-left:4px solid {bar_color};"
        f"border-radius:6px;}}")
    h = QHBoxLayout(f)
    h.setContentsMargins(12, 7, 12, 7)
    h.setSpacing(0)
    h.addWidget(_d_label(f"{lab} 匹配度：{sim * 100:.1f}%", 13, "#2C3E50", wrap=False))
    h.addStretch(1)
    h.addWidget(_d_label("得分：", 13, D_SUB, wrap=False))
    h.addWidget(_d_label(f"{pts:.1f}", 15, pts_color, bold=True, wrap=False))
    h.addWidget(_d_label(f"/{per}", 12, D_MUTED, wrap=False))
    return f


def _d_part_block(title, score, max_score, score_color, note, bg, border, title_color):
    """左栏的「Part X 得分：n/m」小块（保留 A 蓝 / B 粉 / C 黄 的原有配色约定）。"""
    f, v = _d_panel(bg, border, margins=(14, 11, 14, 12), spacing=4)
    h = QHBoxLayout()
    h.setSpacing(6)
    h.addWidget(_d_label(title, 14, title_color, medium=True, wrap=False))
    h.addWidget(_d_label(f"{score:.1f}", 18, score_color, bold=True, wrap=False))
    h.addWidget(_d_label(f"/{max_score}", 13, D_SUB, wrap=False))
    h.addStretch(1)
    v.addLayout(h)
    if note:
        v.addWidget(_d_label(note, 12, D_SUB, wrap=True))
    return f


# ══════════════ 原文回放（详情页「题目内容」内嵌音频小播放器，2026-11-14）══════════════
# .solo/.zip 里的官方媒体（content.mp3 听原文 / content.mp4 Part A 视频 /
# contentB.mp3 Part C 独白 / ques1-3aswaudio.mp3 三问机答 / ques4+askaudio.mp3
# 五答问题）在题目内容卡对应位置右侧提供「原文回放」：
#   · 音频 → mpv 纯音频实例（vo=null，绝不出窗口）+ 可拖进度条；
#   · 视频 / mpv 不可用 / 文件缺失 → os.startfile 交给系统默认播放器。
_PKG_EXTRACT_CACHE = {}          # 包路径 → (temp_dir, base_dir)，懒解压缓存
_REPLAY_MPV = None
_REPLAY_LK = threading.RLock()
_REPLAY_ACTIVE = None            # 正在占用回放实例的那一行（切换前先复位旧的）


def _replay_player():
    """详情页回放专用的 mpv 纯音频实例（懒建、单例、与练习页实例互不干扰）。"""
    global _REPLAY_MPV
    with _REPLAY_LK:
        if _REPLAY_MPV is None and MPV_AVAILABLE:
            try:
                _REPLAY_MPV = mpv.MPV(
                    vo="null",                # 只出声不出画，绝不弹独立视频窗口
                    keep_open="always", idle=True, config=False,
                    input_default_bindings=False, input_vo_keyboard=False,
                    osc=False, terminal="no", really_quiet="yes",
                    volume=100)
            except Exception as e:
                print(f"[REPLAY] mpv 回放实例创建失败，将退回系统播放器: {e}")
                _REPLAY_MPV = None
        return _REPLAY_MPV


def _replay_shutdown():
    """退出收尾：断开详情页回放实例（故意不 terminate，与练习页同一套退出策略）。"""
    global _REPLAY_MPV
    global _REPLAY_ACTIVE
    with _REPLAY_LK:
        if _REPLAY_ACTIVE is not None:
            try:
                _REPLAY_ACTIVE.stop(quiet=True)
            except Exception:
                pass
        _REPLAY_ACTIVE = None
        _REPLAY_MPV = None


def _fmt_mmss(sec):
    try:
        sec = max(0, int(sec))
    except Exception:
        sec = 0
    return f"{sec // 60}:{sec % 60:02d}"


def _text_widget_has_selection(w):
    try:
        return bool(w.hasSelectedText())
    except Exception:
        try:
            return bool(w.textCursor().hasSelection())
        except Exception:
            return False


def _show_chinese_text_menu(w, global_pos):
    """输入框右键菜单：中文 + 全局浅色圆角卡片。

    Windows 深色模式下 Qt 原生编辑菜单是「黑底 + Undo/Redo/...」，与全局 UI 完全不搭；
    这里自己搭一份，样式沿用 FluentSelect 那套白卡 / #E8F6FF hover / #0A9BE0 高亮。
    文本里的 \\t 由 QMenu 画成右对齐快捷键列，不注册 QAction.shortcut（免得抢全局快捷键）。
    """
    try:
        ro = bool(w.isReadOnly())
    except Exception:
        ro = False
    menu = QMenu(w)
    # 与 FluentSelect 一致：关系统边框 + 半透明底，QSS 的圆角才画得出来
    menu.setWindowFlags(
        menu.windowFlags() | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
    menu.setAttribute(Qt.WA_TranslucentBackground, True)
    menu.setStyleSheet(
        "QMenu { background:#FFFFFF; border:1px solid #D7E0E8; border-radius:10px;"
        " padding:6px; }"
        "QMenu::item { padding:7px 26px 7px 14px; border-radius:6px;"
        " color:#22333F; font-size:13px; }"
        "QMenu::item:selected { background:#E8F6FF; color:#0A9BE0; }"
        "QMenu::item:disabled { color:#AEB8C4; }"
        "QMenu::separator { height:1px; background:#EDF2F6; margin:4px 8px; }")
    has_sel = _text_widget_has_selection(w)
    try:
        can_paste = (not ro) and bool(QApplication.clipboard().text())
    except Exception:
        can_paste = not ro

    def add(text, fn, enabled=True):
        act = QAction(text, menu)
        act.setEnabled(enabled)
        act.triggered.connect(lambda _c=False, f=fn: f())
        menu.addAction(act)

    add("撤销\tCtrl+Z", w.undo,
        (not ro) and bool(getattr(w, "isUndoAvailable", lambda: True)()))
    add("重做\tCtrl+Y", w.redo,
        (not ro) and bool(getattr(w, "isRedoAvailable", lambda: True)()))
    menu.addSeparator()
    add("剪切\tCtrl+X", w.cut, (not ro) and has_sel)
    add("复制\tCtrl+C", w.copy, has_sel)
    add("粘贴\tCtrl+V", w.paste, can_paste)

    def _delete_selection():
        try:
            if hasattr(w, "textCursor"):
                cur = w.textCursor()
                cur.removeSelectedText()
                w.setTextCursor(cur)
            else:
                w.backspace()
        except Exception:
            pass

    add("删除\tDelete", _delete_selection, (not ro) and has_sel)
    menu.addSeparator()
    add("全选\tCtrl+A", w.selectAll)
    menu.exec_(global_pos)


# ---------- 全局浅色悬停提示 ----------
# ❗实测（11-14 17:02 源码版截图）：Windows 深色模式下 Qt 平台 tooltip 会忽略
#   QToolTip 的 QSS background —— border-radius / color 生效了，背景仍是纯黑，
#   长路径提示就糊成「黑底深字」看不清。app.setPalette 也压不住（QTipLabel 用
#   QToolTip 自己的静态调色板）。与其跟平台插件较劲，这里直接接管
#   QEvent.ToolTip，用自绘白卡显示，样式与全局卡片完全一致、100% 可控。
class _TipBubble(QLabel):
    """单例悬停气泡：自绘白卡（阴影 + 圆角 + 蓝色 info 图标），鼠标穿透不抢焦点。

    ❗不用 QSS：顶层无边框 QLabel 上 QSS 的 border-radius 在真实 Windows 窗口里
      不生效（17:13 实机截图只剩「白底 + 一行文字」），所以整块自己画。
    """

    _inst = None
    _PAD_L, _PAD_R, _PAD_V = 32, 12, 7
    _SHADOW = 4

    @classmethod
    def instance(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.ToolTip | Qt.FramelessWindowHint |
                            Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)
        self._anchor = None

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        # 透明顶层窗口每帧先清干净，避免上一帧残影
        p.setCompositionMode(QPainter.CompositionMode_Clear)
        p.fillRect(self.rect(), Qt.transparent)
        p.setCompositionMode(QPainter.CompositionMode_SourceOver)
        s = self._SHADOW
        card = self.rect().adjusted(s, s, -s, -s - 2)
        for dy, alpha in ((3, 12), (2, 20), (1, 28)):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(30, 70, 105, alpha))
            p.drawRoundedRect(card.adjusted(0, dy, 0, dy), 9, 9)
        p.setBrush(QColor("#FFFFFF"))
        p.setPen(QPen(QColor("#BFDCEF"), 1))
        p.drawRoundedRect(card, 9, 9)
        # 左侧 info 图标：浅蓝圆 + 深蓝 i
        d = 16
        ir = QRect(card.left() + 9, card.center().y() - d // 2 + 1, d, d)
        p.setBrush(QColor("#E8F6FF"))
        p.setPen(QPen(QColor("#8FD3F4"), 1))
        p.drawEllipse(ir)
        cx = ir.center().x()
        p.setPen(QPen(QColor("#0A9BE0"), 1.6))
        p.drawLine(cx, ir.top() + 4, cx, ir.top() + 5)
        p.drawLine(cx, ir.top() + 8, cx, ir.bottom() - 4)
        # 文字
        tr = QRect(card.left() + self._PAD_L, card.top(),
                   card.width() - self._PAD_L - self._PAD_R, card.height())
        p.setPen(QColor("#22333F"))
        p.setFont(_ui_font(12))
        p.drawText(tr, Qt.AlignLeft | Qt.AlignVCenter, self.text())
        p.end()

    def popup(self, text, pos, anchor):
        text = str(text).replace("\n", " ")
        f = _ui_font(12)
        self.setFont(f)
        fm = QFontMetrics(f)
        screen = QApplication.primaryScreen()
        geom = screen.availableGeometry() if screen else None
        avail = int(geom.width() * 0.52) if geom else 620
        extra = self._PAD_L + self._PAD_R + 2 * self._SHADOW + 4
        inner = avail - extra
        if fm.boundingRect(text).width() > inner:
            text = fm.elidedText(text, Qt.ElideMiddle, inner)
        self.setText(text)
        self.setFixedSize(fm.boundingRect(text).width() + extra,
                          max(28, fm.height() + 2 * self._PAD_V + 2 * self._SHADOW + 4))
        x, y = pos.x() + 14, pos.y() + 18
        if geom:
            x = max(geom.left() + 4, min(x, geom.right() - self.width() - 6))
            y = max(geom.top() + 4, min(y, geom.bottom() - self.height() - 6))
        self.move(x, y)
        self._anchor = anchor
        self.show()
        self.raise_()
        self._hide_timer.start(4000)

    def dismiss(self):
        self._hide_timer.stop()
        self._anchor = None
        if self.isVisible():
            self.hide()


class _ShallowTooltipFilter(QObject):
    """装在 QApplication 上：所有 setToolTip 的控件都改走自绘白卡。"""

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QEvent.ToolTip:
            w, text = obj, ""
            for _ in range(6):
                if w is None:
                    break
                try:
                    text = w.toolTip() or ""
                except Exception:
                    text = ""
                if text:
                    break
                w = w.parent()
            bubble = _TipBubble.instance()
            if text:
                pos = ev.globalPos() if hasattr(ev, "globalPos") else QCursor.pos()
                bubble.popup(text, pos, obj)
            else:
                bubble.dismiss()
            QToolTip.hideText()      # 兜底：压住平台可能已排队的原生黑提示
            return True              # 吞掉事件，不再走 Qt 原生 tooltip
        if t == QEvent.MouseMove:
            b = _TipBubble.instance()
            a = b._anchor
            if b.isVisible() and isinstance(a, QWidget):
                r = a.rect()
                r.moveTo(a.mapToGlobal(QPoint(0, 0)))
                r.adjust(-8, -8, 8, 8)
                if not r.contains(QCursor.pos()):
                    b.dismiss()
        elif t in (QEvent.Leave, QEvent.MouseButtonPress, QEvent.MouseButtonRelease,
                   QEvent.Wheel, QEvent.WindowDeactivate, QEvent.Hide, QEvent.FocusOut):
            _TipBubble.instance().dismiss()
        return super().eventFilter(obj, ev)


class _ChineseContextMenuFilter(QObject):
    """装在 QApplication 上：一处覆盖所有 QTextEdit / QPlainTextEdit / QLineEdit。

    QTextEdit 的右键事件落在 viewport（可能还隔一层 qt_scrollarea_viewport），
    所以沿 parent 链往上找输入控件；其它控件一律放行，不影响原有交互。
    """

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.ContextMenu:
            w = obj
            for _ in range(5):
                if w is None or isinstance(w, (QTextEdit, QPlainTextEdit, QLineEdit)):
                    break
                w = w.parent()
            if isinstance(w, (QTextEdit, QPlainTextEdit, QLineEdit)):
                try:
                    pos = ev.globalPos() if hasattr(ev, "globalPos") else QCursor.pos()
                    _show_chinese_text_menu(w, pos)
                    return True
                except Exception as e:
                    print(f"[MENU] 中文右键菜单失败，回退原生菜单: {e}")
        return super().eventFilter(obj, ev)


def _hex_rgba(color, alpha):
    """'#RRGGBB' + 透明度 0~1 → QSS 的 rgba() 写法（回放条按板块色着色用）。"""
    h = (str(color or "#1565C0")).lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    try:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except Exception:
        r, g, b = 21, 101, 192
    return f"rgba({r},{g},{b},{alpha})"


class _AudioReplayWidget(QFrame):
    """「原文回放」一行：安静的图标文字按钮 +（播放中才出现的）纤细进度条 + 时间。

    2026-11-14 参考稿重做（用户嫌旧版大滑块丑）：
      · 平时只有一颗低存在感按钮——半透明浅底 + 同色细边 + 单色喇叭/播放图标，
        色调跟随所在板块（三问紫 / 五答绿 / 听原文蓝 / Part C 红），融入白卡；
        悬停加深、按下再深（参考稿的交互原则）。
      · 进度条只在播放中出现：4px 细轨 + 同色小圆钮，不再是大白框粗滑杆；
        播放结束/中断即收回，只留按钮。
    resolve 是调用方传的闭包：() -> 绝对路径或 None（详情记录里只有相对文件名，
    base_dir 可能要现场解压原题目包）。
    """

    _ICON_AUDIO = [           # Feather volume-2（喇叭+一道声波）
        "M11 5L6 9H2v6h4l5 4V5z",
        "M15.54 8.46a5 5 0 0 1 0 7.07",
    ]
    _ICON_VIDEO = [           # Feather play（实心播放三角：Part A「打开视频」）
        "M5 3l14 9-14 9V3z",
    ]

    def __init__(self, resolve, label="原文回放", width=252, external=False,
                 tint="#1565C0"):
        super().__init__()
        self._resolve = resolve
        self._path = None
        self._dragging = False
        self._dur = 0.0             # 最近一次读到的时长，拖动期间用它换算目标秒数
        self._drag_target = 0.0     # 拖到的目标秒数
        self._last_seek = 0.0       # 上次实时 seek 的单调时钟（节流用）
        self._seek_hold = 0.0       # seek 落地前的时间窗：期间不被 mpv 滞后的 time_pos 拉回旧值
        self._label = label
        self._external = external   # True = 视频等不内嵌的媒体，点击直接交系统打开
        self.setObjectName("replayRow")
        # 行本身透明：不再画白框描边（旧版被嫌丑），视觉只剩按钮本体
        self.setStyleSheet("#replayRow{background:transparent;border:none;}")
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(9)

        self.btn = QPushButton(label)
        self.btn.setCursor(Qt.PointingHandCursor)
        self.btn.setFixedHeight(30)
        _bind_font(self.btn, 11, medium=True)
        self.btn.setIcon(QIcon(_svg_pixmap(
            self._ICON_VIDEO if external else self._ICON_AUDIO, tint, 14)))
        self.btn.setIconSize(QSize(15, 15))
        # ❗clicked 会带 checked(bool) 位置参数，必须 lambda 吞掉
        self.btn.clicked.connect(lambda _c=False: self.toggle())
        self.btn.setStyleSheet(
            f"QPushButton {{ background:{_hex_rgba(tint, 0.07)};"
            f" border:1px solid {_hex_rgba(tint, 0.30)}; border-radius:8px;"
            f" padding:0 12px; color:{tint}; }}"
            f"QPushButton:hover {{ background:{_hex_rgba(tint, 0.13)};"
            f" border-color:{_hex_rgba(tint, 0.55)}; }}"
            f"QPushButton:pressed {{ background:{_hex_rgba(tint, 0.20)}; }}")
        h.addWidget(self.btn)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setValue(0)
        self.slider.setFixedHeight(16)
        self.slider.setStyleSheet(
            f"QSlider::groove:horizontal {{ background:{_hex_rgba(tint, 0.16)};"
            f" height:4px; border-radius:2px; }}"
            f"QSlider::sub-page:horizontal {{ background:{tint}; border-radius:2px; }}"
            f"QSlider::handle:horizontal {{ width:11px; height:11px; margin:-4px 0;"
            f" background:{tint}; border:2px solid #FFFFFF; border-radius:8px; }}")
        self.slider.sliderPressed.connect(self._on_drag_start)
        self.slider.sliderMoved.connect(self._on_drag_move)
        self.slider.sliderReleased.connect(self._on_drag_end)
        h.addWidget(self.slider, 1)

        self.time = QLabel("0:00 / 0:00")
        _bind_font(self.time, 11)
        self.time.setStyleSheet(f"background:transparent; color:{tint};")
        h.addWidget(self.time)
        # 未播放前先藏起进度条/时间（external 也一样），只留安静按钮
        self.slider.setVisible(False)
        self.time.setVisible(False)
        self.setFixedWidth(width)

        self._timer = QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._tick)
        self._playing = False

    # ---------- 状态 ----------
    def _reset_ui(self, tip=None):
        self._playing = False
        self._dragging = False
        self._seek_hold = 0.0
        self._drag_target = 0.0
        if self._timer.isActive():
            self._timer.stop()
        self.btn.setText(self._label)
        # 播放结束/中断后收回进度条与时间（external 模式本来就是隐藏的）
        self.slider.setVisible(False)
        self.time.setVisible(False)
        self.slider.blockSignals(True)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.time.setText(tip or "0:00 / 0:00")

    def _safe_resolve(self):
        if self._path is None:
            try:
                self._path = self._resolve()
            except Exception as e:
                print(f"[REPLAY] 解析媒体路径失败: {e}")
                self._path = False          # False = 解析过但失败，别反复试
        return self._path or None

    def _open_externally(self, tip="用系统播放器打开"):
        path = self._safe_resolve()
        if not path:
            # external 模式时间标签是藏起来的，失败提示只能落在按钮文字上
            self.btn.setText("找不到媒体")
            return
        try:
            os.startfile(path)              # noqa: S606 —— 用户主动点击，交给系统默认方式
        except Exception as e:
            print(f"[REPLAY] os.startfile 失败: {e}")
            self.btn.setText("无法打开")

    # ---------- 动作 ----------
    def toggle(self):
        if self._external:
            # 视频（Part A content.mp4）：详情页不内嵌画面，交给系统默认播放器
            self._open_externally()
            return
        p = _replay_player()
        if p is None:
            # mpv 不可用（缺 libmpv / 加载失败）→ 系统默认播放器兜底
            self._open_externally()
            return
        if _REPLAY_ACTIVE is not None and _REPLAY_ACTIVE is not self:
            _REPLAY_ACTIVE.stop(quiet=True)
        if not self._playing:
            self._start(p)
            return
        try:
            paused = bool(p.pause)
            p.pause = not paused
            self.btn.setText("暂停" if paused else "继续")
        except Exception as e:
            print(f"[REPLAY] 切换暂停失败: {e}")
            self._reset_ui()

    def _start(self, p):
        path = self._safe_resolve()
        if not path:
            self.btn.setText("找不到媒体")   # 时间标签播放前是隐藏的，提示上按钮
            return
        if not os.path.isfile(path):
            self.btn.setText("媒体不存在")
            return
        try:
            # ❗必须声明 global：不声明的话下面这句只赋值给局部变量，
            #   模块级 _REPLAY_ACTIVE 永远是 None → 切换行时旧的永远不被停、
            #   所有行的定时器同时读同一个 mpv → 「所有进度条一模一样」
            global _REPLAY_ACTIVE
            with _REPLAY_LK:
                _REPLAY_ACTIVE = self
            p.command_async("loadfile", path)
            # ❗loadfile 之后必须补 set pause no（练习页同款铁律），否则停在暂停帧
            p.command_async("set", "pause", "no")
        except Exception as e:
            print(f"[REPLAY] 内嵌播放失败，改用系统播放器: {e}")
            with _REPLAY_LK:
                if _REPLAY_ACTIVE is self:
                    _REPLAY_ACTIVE = None
            self._open_externally()
            return
        self._playing = True
        self._dragging = False
        self._drag_target = 0.0
        self._seek_hold = 0.0
        self._last_seek = 0.0
        self.btn.setText("暂停")
        # 播放真正开始后才显示进度条/时间
        self.slider.setVisible(True)
        self.time.setVisible(True)
        self._tick()
        self._timer.start()

    def stop(self, quiet=False):
        global _REPLAY_ACTIVE
        p = _replay_player()
        if p is not None and self._playing:
            try:
                p.command_async("stop")
            except Exception:
                pass
        self._reset_ui()
        with _REPLAY_LK:
            if _REPLAY_ACTIVE is self:
                _REPLAY_ACTIVE = None
        if not quiet:
            self.time.setText("0:00 / 0:00")

    # ---------- 进度 ----------
    def _do_seek(self, t, exact=False):
        """把播放位置挪到 t 秒。mpv 的 seek flags 必须用 '+' 连成单个参数。"""
        p = _replay_player()
        if p is None or not self._playing:
            return
        try:
            p.command_async("seek", float(t), "absolute+exact" if exact else "absolute")
            # 拖到末尾触发 eof 后 mpv 会停在暂停帧；本来在播放就补回 pause no，
            # 这样往回拖还能继续听（手动暂停时按钮是「继续」，不强制恢复播放）
            if self.btn.text() == "暂停":
                p.command_async("set", "pause", "no")
        except Exception as e:
            print(f"[REPLAY] 拖动进度失败: {e}")

    def _on_drag_start(self):
        self._dragging = True
        self._seek_hold = 0.0
        p = _replay_player()
        try:
            self._dur = float(p.duration or 0.0) if p is not None else 0.0
        except Exception:
            self._dur = 0.0
        self._drag_target = self.slider.value() / 1000.0 * self._dur
        self._last_seek = 0.0

    def _on_drag_move(self, value):
        """拖动过程中跟手：时间即时变化，并节流实时 seek（松手前声音就跟着走）。"""
        self._dragging = True
        if self._dur <= 0:
            return
        self._drag_target = max(0.0, min(self._dur, value / 1000.0 * self._dur))
        self.time.setText(f"{_fmt_mmss(self._drag_target)} / {_fmt_mmss(self._dur)}")
        now = time.monotonic()
        if now - self._last_seek >= 0.09:      # ~110ms 一次，别把 mpv 命令队列刷爆
            self._last_seek = now
            self._do_seek(self._drag_target)   # 拖动中用关键帧 seek，跟手更快

    def _on_drag_end(self):
        self._dragging = False
        if not self._playing or self._dur <= 0:
            return
        self._drag_target = max(0.0, min(self._dur, self.slider.value() / 1000.0 * self._dur))
        self._do_seek(self._drag_target, exact=True)   # 松手补一次精确落点
        # mpv 是异步 seek，time_pos 会滞后一小会儿；这段窗口内以拖动目标为准，
        # 否则定时器会拿旧 pos 把滑块/时间「弹回去」
        self._seek_hold = time.monotonic() + 0.5
        self.time.setText(f"{_fmt_mmss(self._drag_target)} / {_fmt_mmss(self._dur)}")

    def _tick(self):
        if not self._playing:
            return
        p = _replay_player()
        if p is None:
            self._reset_ui()
            return
        try:
            # 属性访问（time_pos / duration），不可用时按 0 处理，别让一轮 tick 抛异常
            pos = float(p.time_pos or 0.0)
        except Exception:
            pos = 0.0
        try:
            dur = float(p.duration or 0.0)
        except Exception:
            dur = 0.0
        if dur > 0:
            self._dur = dur
        if self._dragging or time.monotonic() < self._seek_hold:
            # 拖动中 / seek 刚落地：显示拖动目标，别用滞后的 time_pos 覆盖
            if self._dur > 0:
                if not self._dragging:
                    self.slider.blockSignals(True)
                    self.slider.setValue(int(self._drag_target / self._dur * 1000))
                    self.slider.blockSignals(False)
                self.time.setText(
                    f"{_fmt_mmss(self._drag_target)} / {_fmt_mmss(self._dur)}")
            return
        if dur > 0 and pos >= dur - 0.05:
            # 播完（keep_open=always 末尾会停在暂停帧）：复位按钮与进度条
            self.stop()
            return
        if dur > 0:
            self.slider.blockSignals(True)
            self.slider.setValue(int(pos / dur * 1000))
            self.slider.blockSignals(False)
        self.time.setText(f"{_fmt_mmss(pos)} / {_fmt_mmss(dur)}")

    def hideEvent(self, e):
        # 详情对话框关闭 / 切页时顺手停掉，别让声音一直放
        if self._playing:
            self.stop(quiet=True)
        super().hideEvent(e)


def _d_section(title, color, body_widget, size=13, trailing=None):
    """「▍标题 + 内容块」——与 MorePage._sub() 同一套小节语言。

    size：标题字号。详情页「题目内容」卡里 Part 级标题用 16、小节用 14，
    拉开两级层级（2026-11-14 用户反馈「ABC 各级标题字号调大」）；其余
    调用方不传 size 保持 13，观感不变。
    trailing：可选控件（如「原文回放」），放在标题行最右侧，垂直居中。
    """
    w = QWidget()
    w.setStyleSheet("background:transparent;")
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(7)
    head = QLabel(f"<span style='color:{color};'>▍</span>{title}")
    head.setTextFormat(Qt.RichText)
    _bind_font(head, size, medium=True)
    head.setStyleSheet("background:transparent;")
    if trailing is None:
        v.addWidget(head)
    else:
        hr = QHBoxLayout()
        hr.setContentsMargins(0, 0, 0, 0)
        hr.setSpacing(10)
        hr.addWidget(head)
        hr.addStretch(1)
        hr.addWidget(trailing, 0, Qt.AlignVCenter)
        v.addLayout(hr)
    v.addWidget(body_widget)
    return w


class FluentSelect(QPushButton):
    """Fluent/微信 风格下拉选择：白底圆角按钮（左文右箭头）+ 点开的干净菜单。

    为什么不用 QComboBox（这个坑实测过，别再回头）：
      · QSS 一旦覆盖 `::drop-down`，Fusion 就**再也不画下拉箭头**，框右边一片空白；
      · 不覆盖又带回原生边框，观感很脏；弹出列表更是 Windows 原生白底 + 黑框焦点块，
        跟整体风格完全打架（用户截图里"奇奇怪怪"的就是它）。
    自己拿 QMenu 搭反而干净可控，样式全集中在这一个类里。
    """

    changed = pyqtSignal(object)      # 参数 = 选中项的 data

    CHEVRON = ["M6.5 9.75L12 15.25l5.5-5.5"]

    def __init__(self, parent=None, min_width=280, height=38, font_px=14):
        super().__init__(parent)
        self._items = []
        self._index = 0
        self.setObjectName("fluentSelect")
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumWidth(min_width)
        self.setFixedHeight(height)
        # ⚠️ padding:0px 必须写：全局 QPushButton 的 padding 会挤进内部布局
        self.setStyleSheet(
            "QPushButton#fluentSelect { background:#ffffff; border:1px solid #d7e0e8;"
            " border-radius:8px; padding:0px; text-align:left; }"
            "QPushButton#fluentSelect:hover { border:1px solid #66CCFF; }"
            "QPushButton#fluentSelect:pressed { background:#F4FAFF; }"
        )

        row = QHBoxLayout(self)
        row.setContentsMargins(12, 0, 10, 0)
        row.setSpacing(8)
        self._label = QLabel("")
        self._label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._label.setStyleSheet("color:#2c3e50; background:transparent;")
        _bind_font(self._label, font_px)
        row.addWidget(self._label, 1)
        self._chev = QLabel()
        self._chev.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._chev.setFixedSize(16, 16)
        self._chev.setPixmap(_svg_pixmap(self.CHEVRON, "#8fa3b5", 16))
        row.addWidget(self._chev, 0, Qt.AlignVCenter)

        self._menu = QMenu(self)
        # 圆角：QMenu 在 Windows 上默认画成方角 + 系统阴影边框，QSS 的 border-radius 不会生效。
        # 必须关掉系统边框 + 开半透明背景，让 QSS 自己画那个圆角矩形（微信那种观感）。
        self._menu.setWindowFlags(
            self._menu.windowFlags() | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint
        )
        self._menu.setAttribute(Qt.WA_TranslucentBackground, True)
        self._menu.setStyleSheet(
            "QMenu { background:#ffffff; border:1px solid #e3eaf0; border-radius:10px;"
            " padding:6px; }"
            "QMenu::item { padding:8px 26px 8px 12px; border-radius:6px;"
            " color:#2c3e50; font-size:14px; }"
            "QMenu::item:selected { background:#E8F6FF; color:#0A9BE0; }"
            "QMenu::item:checked { color:#0A9BE0; font-weight:bold; }"
            "QMenu::indicator { width:0px; height:0px; }"   # 只要加粗高亮，不要勾选框
        )
        self.clicked.connect(self._open_menu)

    # ---- 数据 ----
    def clearItems(self):
        """清空所有选项（字体等下拉在下载/导入后重建用）。"""
        self._menu.clear()
        self._items = []
        self._index = 0
        self._label.setText("")

    def addItem(self, text, data=None):
        act = QAction(text, self._menu)
        act.setCheckable(True)
        act.setData(data)
        act.triggered.connect(lambda _=False, a=act: self._on_pick(a))
        self._menu.addAction(act)
        self._items.append(act)
        if len(self._items) == 1:
            self.setCurrentIndex(0)
        return act

    def currentData(self):
        if 0 <= self._index < len(self._items):
            return self._items[self._index].data()
        return None

    def currentText(self):
        if 0 <= self._index < len(self._items):
            return self._items[self._index].text()
        return ""

    def setCurrentIndex(self, idx, emit=False):
        """切换选中项；emit=True 时对外发 changed（构造期设初值用默认的 False）。"""
        if not (0 <= idx < len(self._items)):
            return
        self._index = idx
        for i, act in enumerate(self._items):
            act.setChecked(i == idx)
        self._label.setText(self._items[idx].text())
        if emit:
            self.changed.emit(self._items[idx].data())

    def _on_pick(self, act):
        self.setCurrentIndex(self._items.index(act), emit=True)

    def _open_menu(self):
        # 菜单贴左对齐按钮，宽度跟按钮一致，观感更像原生下拉
        self._menu.setMinimumWidth(self.width())
        pos = self.mapToGlobal(QPoint(0, self.height() + 4))
        self._menu.exec_(pos)


# ══════════════════ Fluent 风格提示 / 确认框 ══════════════════
# ❗为什么不用 QMessageBox：它的按钮交给**系统主题**绘制 —— 灰底、方角、老式描边，
#   和 App「天蓝渐变底 + 白色大圆角卡片 + 强调色按钮」完全不是一套语言
#   （用户截图里那"三个灰按钮"就是它）。这里用真控件自己拼，与首页同源。
# ❗禁用态：Qt 默认只把文字压灰，底色仍是原来的蓝/白 → 看着"能点"其实是死的。
#   统一改成「浅灰底 + 更浅描边 + 灰字」，且必须写在 :hover 之后（同权重后者生效），
#   否则鼠标移上去仍会亮起来。
_BTN_DISABLED_QSS = (
    "QPushButton:disabled { background:#F2F4F7; border:1px solid #E3E8ED;"
    " color:#9BA7B4; font-weight:normal; }"
    "QPushButton:disabled:hover { background:#F2F4F7; border:1px solid #E3E8ED;"
    " color:#9BA7B4; }")


class _DisabledCursorGuard(QObject):
    """鼠标移到**禁用**按钮上时光标变「禁止」。

    ❗禁用控件收不到鼠标事件（也不参与 cursor 传递），给它 setCursor 没用 ——
    只能在应用级按坐标判断：QApplication.widgetAt() 是纯几何命中，与 enabled 无关。
    """

    def __init__(self, app):
        super().__init__(app)
        self._on = False
        app.installEventFilter(self)

    def _restore(self):
        if self._on:
            try:
                QApplication.restoreOverrideCursor()
            except Exception:
                pass
            self._on = False

    def eventFilter(self, obj, ev):
        try:
            t = ev.type()
            if t == QEvent.MouseMove:
                w = QApplication.widgetAt(ev.globalPos())
                hit = isinstance(w, QAbstractButton) and not w.isEnabled()
                if hit and not self._on:
                    QApplication.setOverrideCursor(Qt.ForbiddenCursor)
                    self._on = True
                elif not hit:
                    self._restore()
            elif t == QEvent.Leave:
                self._restore()
        except Exception:
            pass
        return False


class FluentMessageDialog(QDialog):
    """与首页同源的 Fluent 提示/确认框：渐变底 + 单色线性图标 + 强调色圆角按钮。

    用法：
        dlg = FluentMessageDialog(
            parent, "建议重新下载", "正文…", informative="次要说明…",
            icon=D_ICON_WARN,
            buttons=(("重新下载", "primary", "re"),
                     ("无视风险，开始练习", "secondary", "ignore")))
        dlg.exec_()
        if dlg.clicked_key == "ignore":
            ...

    `buttons` 每项 = (按钮文字, 样式 kind, 回传 key)；kind ∈ primary / secondary / danger。
    `clicked_key` 为 None 表示用户直接关窗（未点任何按钮）。
    """

    def __init__(self, parent, title, message, informative="", icon=None,
                 buttons=(("确定", "primary", "ok"),), default_key="ok",
                 min_width=440, icon_color="#E6A23C"):
        super().__init__(parent)
        self.clicked_key = None
        self.setWindowTitle(title)
        self.setModal(True)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        # 与组件安装框保持一致：show 之前就把窗口图标挂上，标题栏不会闪系统默认图标
        _ico = _resolve_resource_file("xixi.ico")
        if _ico:
            self.setWindowIcon(QIcon(_ico))
        self.setMinimumWidth(min_width)
        self.setObjectName("fmRoot")
        self.setStyleSheet(
            f"#fmRoot {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f" stop:0 {D_BG_TOP}, stop:1 {D_BG_BOT}); }}")

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 18)
        root.setSpacing(0)

        top = QHBoxLayout()
        top.setSpacing(14)
        if icon:
            ic = QLabel()
            ic.setFixedSize(36, 36)
            ic.setAlignment(Qt.AlignCenter)
            ic.setPixmap(_svg_pixmap(icon, icon_color, 30))   # 默认琥珀色警示；可传 icon_color 覆盖
            ic.setStyleSheet("background:transparent;")
            top.addWidget(ic, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(7)
        col.addWidget(_d_label(title, 16, D_TEXT, medium=True, wrap=True))
        col.addWidget(_d_label(message, 13, D_SUB, wrap=True))
        if informative:
            col.addWidget(_d_label(informative, 12, D_MUTED, wrap=True))
        top.addLayout(col, 1)
        root.addLayout(top)
        root.addSpacing(20)

        foot = QHBoxLayout()
        foot.setSpacing(10)
        foot.addStretch(1)
        self._btns = {}
        for text, kind, key in buttons:
            b = QPushButton(text)
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(38)
            b.setMinimumWidth(104)
            _bind_font(b, 13, medium=(kind == "primary"))
            b.setStyleSheet(self._btn_qss(kind))
            b.clicked.connect(lambda _=False, k=key: self._choose(k))
            foot.addWidget(b)
            self._btns[key] = b
        root.addLayout(foot)
        b0 = self._btns.get(default_key)
        if b0 is not None:
            b0.setDefault(True)
            b0.setFocus()

    @staticmethod
    def _btn_qss(kind):
        """按钮样式与首页/题库页同源：主按钮=强调色实心，次按钮=白底描边，危险=红字。"""
        if kind == "primary":
            return (f"QPushButton {{ background:{D_ACCENT_DEEP}; border:none;"
                    f" border-radius:10px; padding:0 22px; color:#FFFFFF;"
                    f" font-weight:bold; }}"
                    f"QPushButton:hover {{ background:{D_ACCENT}; }}"
                    + _BTN_DISABLED_QSS)
        if kind == "danger":
            return (f"QPushButton {{ background:#FFFFFF; border:1px solid #F0D5D5;"
                    f" border-radius:10px; padding:0 22px; color:#C0392B; }}"
                    f"QPushButton:hover {{ background:#FDECEC; }}"
                    + _BTN_DISABLED_QSS)
        return (f"QPushButton {{ background:#FFFFFF; border:1px solid {D_BD};"
                f" border-radius:10px; padding:0 22px; color:{D_SUB}; }}"
                f"QPushButton:hover {{ background:{D_LINE}; }}"
                + _BTN_DISABLED_QSS)

    def _choose(self, key):
        self.clicked_key = key
        self.accept()

    # ── QMessageBox 兼容层 ──────────────────────────────────────────────
    # 全局 20+ 处原本直接调 QMessageBox.information/warning/critical/question，
    # 按钮交给系统主题绘制（灰底方角 + Yes/No + 自带黄三角/info 图标），
    # 与 App「天蓝渐变 + 白卡 + 单色线性图标 + 强调色圆角按钮」完全不是一套语言。
    # 这里给出同名静态方法：视觉走 FluentMessageDialog，返回值仍是
    # QMessageBox.StandardButton，调用处的 `reply == QMessageBox.Yes` 无需改动。
    @classmethod
    def _qbox(cls, parent, title, text, level, buttons, default):
        icon, color = {
            "info": (D_ICON_OK, "#0A9BE0"),
            "warn": (D_ICON_WARN, "#E6A23C"),
            "error": (D_ICON_WARN, "#C0392B"),
            "question": (D_ICON_INFO, "#0A9BE0"),
        }[level]
        items, mapping = [], []
        if buttons is None:
            items.append(("确定", "primary", "ok"))
            mapping.append(("ok", QMessageBox.Ok))
        else:
            for flag, label, kind, key, value in (
                (QMessageBox.Yes, "是", "primary", "yes", QMessageBox.Yes),
                (QMessageBox.No, "否", "secondary", "no", QMessageBox.No),
                (QMessageBox.Ok, "确定", "primary", "ok", QMessageBox.Ok),
                (QMessageBox.Cancel, "取消", "secondary", "cancel", QMessageBox.Cancel),
            ):
                if buttons & flag:
                    items.append((label, kind, key))
                    mapping.append((key, value))
            if not items:
                items.append(("确定", "primary", "ok"))
                mapping.append(("ok", QMessageBox.Ok))
        def_key = items[0][2]
        if default is not None:
            for key, value in mapping:
                if value == default:
                    def_key = key
                    break
        dlg = cls(parent, title, text, icon=icon, icon_color=color,
                  buttons=tuple(items), default_key=def_key)
        dlg.exec_()
        for key, value in mapping:
            if dlg.clicked_key == key:
                return value
        # 直接关窗（未点按钮）一律视为取消，绝不误判成「确认退出/删除」
        return QMessageBox.Cancel

    @classmethod
    def information(cls, parent, title, text, buttons=None, default=None):
        return cls._qbox(parent, title, text, "info", buttons, default)

    @classmethod
    def warning(cls, parent, title, text, buttons=None, default=None):
        return cls._qbox(parent, title, text, "warn", buttons, default)

    @classmethod
    def critical(cls, parent, title, text, buttons=None, default=None):
        return cls._qbox(parent, title, text, "error", buttons, default)

    @classmethod
    def question(cls, parent, title, text, buttons=None, default=None):
        return cls._qbox(parent, title, text, "question", buttons, default)


# ══════════════════ 双击 .solo 打开 · 三选一卡片 ══════════════════
class PackageOpenDialog(QDialog):
    """文件关联启动时的四选一卡片：练习 / 模考 / 专项 / 编辑。

    与 FluentMessageDialog / 首页同源：天蓝渐变底 + 白卡 + 单色线性图标 +
    强调色圆角按钮。直接关窗或点「取消」→ clicked_key 保持 None，调用方
    停在首页不做任何加载，避免误进模考。

    ❗11-14 用户要求「加专项、安排 4 个顺序、练习的 3 个和编辑区分一下」：
      顺序按「先作答、后制作」：练习 → 模考 → 专项（作答三项，按使用频率），
      编辑属于老师制作流程，单独一组放最后。视觉上用分组小标题 + 分隔线 +
      不同底色的横卡区分，编辑卡不再和作答卡混在同一排。
    """

    # (key, 标题, 描述, 图标, 图标底块浅色, 图标描边深色)
    _PLAY = (
        ("practice", "练习模式", "可跳过 / 上一步 · 免试音",
         D_ICON_MIC, "#E8F6FF", "#0A9BE0"),
        ("exam",     "模考模式", "不可跳过 · 含开场试音",
         D_ICON_DOC, "#FFF7E8", "#8A6D1F"),
        ("special",  "专项训练", "自选 A / B / C 篇目",
         D_ICON_SLIDERS, "#F6F0FB", "#7B1FA2"),
    )

    def __init__(self, parent, path):
        super().__init__(parent)
        self.clicked_key = None
        self.setWindowTitle("打开题目包")
        self.setModal(True)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        _ico = _resolve_resource_file("xixi.ico")
        if _ico:
            self.setWindowIcon(QIcon(_ico))
        self.setMinimumWidth(576)
        self.setObjectName("pkgOpenRoot")
        self.setStyleSheet(
            f"#pkgOpenRoot {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f" stop:0 {D_BG_TOP}, stop:1 {D_BG_BOT}); }}")

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 18)
        root.setSpacing(0)

        head = QHBoxLayout()
        head.setSpacing(14)
        ic = QLabel()
        ic.setFixedSize(36, 36)
        ic.setAlignment(Qt.AlignCenter)
        ic.setPixmap(_svg_pixmap(D_ICON_PKG, D_ACCENT_DEEP, 30))
        ic.setStyleSheet("background:transparent;")
        head.addWidget(ic, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(6)
        col.addWidget(_d_label("打开题目包", 16, D_TEXT, medium=True))
        col.addWidget(_d_label(
            f"要用哪种方式打开「{os.path.basename(path)}」？", 13, D_SUB))
        head.addLayout(col, 1)
        root.addLayout(head)
        root.addSpacing(18)

        root.addWidget(_d_label("▍ 开始作答", 12, D_SUB, medium=True, wrap=False))
        root.addSpacing(10)
        cards = QHBoxLayout()
        cards.setSpacing(12)
        for key, title, desc, icon, soft, deep in self._PLAY:
            cards.addWidget(self._play_card(key, title, desc, icon, soft, deep))
        root.addLayout(cards)

        root.addSpacing(16)
        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"QFrame{{background:{D_BD};border:none;}}")
        root.addWidget(sep)
        root.addSpacing(14)
        root.addWidget(_d_label("▍ 编辑与制作", 12, D_SUB, medium=True, wrap=False))
        root.addSpacing(10)
        root.addWidget(self._edit_card())
        root.addSpacing(18)

        foot = QHBoxLayout()
        foot.addStretch(1)
        cancel = QPushButton("取消")
        cancel.setCursor(Qt.PointingHandCursor)
        cancel.setFixedHeight(36)
        cancel.setMinimumWidth(104)
        _bind_font(cancel, 13)
        cancel.setStyleSheet(FluentMessageDialog._btn_qss("secondary"))
        cancel.clicked.connect(self.reject)
        foot.addWidget(cancel)
        root.addLayout(foot)

    def _play_card(self, key, title, desc, icon, soft, deep):
        """作答类竖卡（练习 / 模考 / 专项），用各自模式的淡色底块区分。"""
        b = QPushButton()
        b.setObjectName("pkgCard")
        b.setCursor(Qt.PointingHandCursor)
        b.setFixedHeight(124)
        b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        b.setStyleSheet(
            f"#pkgCard{{background:{D_CARD};border:1px solid {D_BD};"
            f"border-radius:14px;padding:0;text-align:left;}}"
            f"#pkgCard:hover{{border:1px solid {D_ACCENT};background:#F4FBFF;}}")
        inner = QWidget()
        # ❗同首页 _tile()：卡片里的 QLabel 必须整体透明掉鼠标事件，
        #    否则点在文字上不会触发按钮的 clicked。
        inner.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        inner.setStyleSheet("background:transparent;")
        v = QVBoxLayout(inner)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(8)
        box = QLabel()
        box.setFixedSize(34, 34)
        box.setAlignment(Qt.AlignCenter)
        box.setPixmap(_svg_pixmap(icon, deep, 20))
        box.setStyleSheet(
            f"background:{soft};border-radius:10px;border:none;")
        v.addWidget(box, 0, Qt.AlignLeft)
        v.addWidget(_d_label(title, 14, D_TEXT, medium=True, wrap=False))
        v.addWidget(_d_label(desc, 11, D_MUTED))
        v.addStretch(1)
        bl = QVBoxLayout(b)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(inner)
        b.clicked.connect(lambda _=False, k=key: self._choose(k))
        return b

    def _edit_card(self):
        """制作类横卡：中性灰底 + 横向排布，和上面三张作答卡一眼分得开。"""
        b = QPushButton()
        b.setObjectName("pkgEditCard")
        b.setCursor(Qt.PointingHandCursor)
        b.setFixedHeight(72)
        b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        b.setStyleSheet(
            f"#pkgEditCard{{background:#F5F7FA;border:1px solid {D_BD};"
            f"border-radius:14px;padding:0;text-align:left;}}"
            f"#pkgEditCard:hover{{border:1px solid {D_ACCENT};background:#EDF6FC;}}")
        inner = QWidget()
        inner.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        inner.setStyleSheet("background:transparent;")
        h = QHBoxLayout(inner)
        h.setContentsMargins(18, 14, 18, 14)
        h.setSpacing(14)
        box = QLabel()
        box.setFixedSize(38, 38)
        box.setAlignment(Qt.AlignCenter)
        box.setPixmap(_svg_pixmap(D_ICON_EDIT, "#5A6B7B", 21))
        box.setStyleSheet("background:#E7EDF3;border-radius:10px;border:none;")
        h.addWidget(box, 0, Qt.AlignVCenter)
        col = QVBoxLayout()
        col.setSpacing(4)
        col.addWidget(_d_label("编辑题目包", 14, D_TEXT, medium=True, wrap=False))
        col.addWidget(_d_label("打开并修改题目、音频与配图", 11, D_MUTED, wrap=False))
        h.addLayout(col, 1)
        h.addStretch(1)
        bl = QHBoxLayout(b)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(inner)
        b.clicked.connect(lambda _=False: self._choose("edit"))
        return b

    def _choose(self, key):
        self.clicked_key = key
        self.accept()


# ══════════════════ 专项训练 · 篇目选择对话框 ══════════════════
# 与首页/详情卡片同套 Fluent 配色：天蓝主色 + 大圆角白卡 + 单色线性图标。
# 三张可选卡片 = Part A 模仿朗读 / Part B 角色扮演 / Part C 故事复述，
# 缺内容的篇目自动禁用并标注；至少选 1 篇才允许开始。
_SPECIAL_PARTS = [
    {
        "key": "A", "phase": "partA", "letter": "A",
        "title": "Part A 模仿朗读",
        "desc": "观看视频并跟读，重点练语音语调节奏",
        "color": "#E3F2FD", "color_deep": "#1565C0",
    },
    {
        "key": "B", "phase": "partB", "letter": "B",
        "title": "Part B 角色扮演",
        "desc": "听对话后提问、听回答后作答，练听说转换",
        "color": "#F7DCDC", "color_deep": "#a04a4a",
    },
    {
        "key": "C", "phase": "partC", "letter": "C",
        "title": "Part C 故事复述",
        "desc": "听独白后用自己的话复述，练信息抓取与组织",
        "color": "#FFFDE7", "color_deep": "#8a6d1f",
    },
]
_SPECIAL_CHECK = ["M5 12l4 4 10-10"]   # 勾选标记


class SpecialPartsDialog(QDialog):
    def __init__(self, pkg, parent=None):
        super().__init__(parent)
        self.setWindowTitle("专项训练 · 选择篇目")
        self.setModal(True)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.setMinimumWidth(440)
        self.setMinimumHeight(420)
        self._cards = {}          # key -> QPushButton
        self._checks = {}         # key -> QLabel(勾选图)
        self._parts = []          # 题目包实际可用的篇目

        self.setObjectName("spRoot")
        self.setStyleSheet(
            f"#spRoot {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f" stop:0 {D_BG_TOP}, stop:1 {D_BG_BOT}); }}")

        root = QVBoxLayout(self)
        root.setContentsMargins(26, 22, 26, 18)
        root.setSpacing(0)

        title = QLabel("专项训练")
        title.setAlignment(Qt.AlignCenter)
        _bind_font(title, 26, medium=True)
        title.setStyleSheet(f"color:{D_TEXT}; background:transparent;")
        sub = QLabel("只练你选的篇目 · 免试音 · 进度独立记忆")
        sub.setAlignment(Qt.AlignCenter)
        _bind_font(sub, 13)
        sub.setStyleSheet(f"color:{D_SUB}; background:transparent;")
        root.addWidget(title)
        root.addWidget(sub)
        root.addSpacing(18)

        # 全选快捷按钮
        bar = QHBoxLayout()
        bar.addStretch(1)
        btn_all = QPushButton("全选")
        btn_none = QPushButton("清空")
        for b, slot in ((btn_all, self._select_all), (btn_none, self._clear_all)):
            b.setCursor(Qt.PointingHandCursor)
            _bind_font(b, 12)
            b.setStyleSheet(
                f"QPushButton {{ background:white; border:1px solid {D_BD};"
                f" border-radius:8px; padding:6px 14px; color:{D_ACCENT_DEEP}; }}"
                f"QPushButton:hover {{ background:{D_ACCENT_SOFT}; }}")
            b.clicked.connect(slot)
            bar.addWidget(b)
        root.addLayout(bar)
        root.addSpacing(12)

        body = QVBoxLayout()
        body.setSpacing(12)
        # 题目包各篇目可用性探测
        avail = self._availability(pkg)
        for p in _SPECIAL_PARTS:
            enabled = avail[p["phase"]]
            if enabled:
                self._parts.append(p["key"])
            card = self._make_card(p, enabled)
            body.addWidget(card)
        root.addLayout(body)
        root.addStretch(1)

        # 底部按钮行
        foot = QHBoxLayout()
        foot.setSpacing(10)
        btn_cancel = QPushButton("取消")
        btn_cancel.setCursor(Qt.PointingHandCursor)
        _bind_font(btn_cancel, 14)
        btn_cancel.setStyleSheet(
            f"QPushButton {{ background:white; border:1px solid {D_BD};"
            f" border-radius:10px; padding:10px 18px; color:{D_SUB}; }}"
            f"QPushButton:hover {{ background:{D_LINE}; }}")
        btn_cancel.clicked.connect(self.reject)
        self.btn_start = QPushButton("开始专项训练")
        self.btn_start.setCursor(Qt.PointingHandCursor)
        _bind_font(self.btn_start, 14, medium=True)
        self.btn_start.setStyleSheet(
            f"QPushButton {{ background:{D_ACCENT_DEEP}; border:none;"
            f" border-radius:10px; padding:10px 18px; color:white; font-weight:bold; }}"
            f"QPushButton:hover {{ background:{D_ACCENT}; }}"
            f"QPushButton:disabled {{ background:#F2F4F7; border:1px solid #E3E8ED;"
                  f" color:#9BA7B4; }}")
        self.btn_start.clicked.connect(self.accept)
        foot.addStretch(1)
        foot.addWidget(btn_cancel)
        foot.addWidget(self.btn_start)
        root.addSpacing(14)
        root.addLayout(foot)

        self._refresh_start_state()

    # ---- 内部 ----
    @staticmethod
    def _availability(pkg):
        return {
            "partA": bool(getattr(pkg, "partA_video_path", None)
                          and os.path.exists(pkg.partA_video_path)),
            "partB": bool((pkg.partB_three_questions if hasattr(pkg, "partB_three_questions") else [])
                          or (pkg.partB_five_answers if hasattr(pkg, "partB_five_answers") else [])
                          or (pkg.partB_listening_text if hasattr(pkg, "partB_listening_text") else "")),
            "partC": bool((pkg.partC_tts_text if hasattr(pkg, "partC_tts_text") else "")
                          or (pkg.partC_audio_path if hasattr(pkg, "partC_audio_path") else None)
                          or (pkg.partC_summary if hasattr(pkg, "partC_summary") else "")),
        }

    def _make_card(self, p, enabled):
        b = QPushButton()
        b.setObjectName("spCard")
        b.setCheckable(True)
        b.setEnabled(enabled)
        b.setFixedHeight(78)
        b.setCursor(Qt.PointingHandCursor if enabled else Qt.ArrowCursor)
        b.setStyleSheet(
            f"#spCard {{ background:{D_CARD}; border:1px solid {D_BD};"
            f" border-radius:14px; padding:0px; text-align:left; }}"
            f"#spCard:enabled:checked {{ background:{D_ACCENT_SOFT};"
            f" border:1.5px solid {D_ACCENT_DEEP}; }}"
            f"#spCard:disabled {{ background:#F2F5F8; border:1px dashed {D_BD}; }}"
            f"#spCard:hover:enabled {{ border:1px solid {D_ACCENT}; }}")
        lay = QHBoxLayout(b)
        lay.setContentsMargins(16, 0, 16, 0)
        lay.setSpacing(14)

        badge = QLabel(p["letter"])
        badge.setFixedSize(46, 46)
        badge.setAlignment(Qt.AlignCenter)
        _bind_font(badge, 22, medium=True)
        badge.setStyleSheet(
            f"background:{p['color']}; color:{p['color_deep']};"
            f" border-radius:23px; padding:0px;")
        lay.addWidget(badge)

        txt = QVBoxLayout()
        txt.setSpacing(4)
        t = QLabel(p["title"])
        _bind_font(t, 16, medium=True)
        t.setStyleSheet(f"color:{D_TEXT}; background:transparent;")
        d = QLabel(p["desc"] if enabled else p["desc"] + "（本题包暂无此篇内容）")
        _bind_font(d, 12)
        d.setStyleSheet(
            f"color:{D_SUB if enabled else D_MUTED}; background:transparent;")
        txt.addWidget(t)
        txt.addWidget(d)
        tw = QWidget()
        tw.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        tw.setLayout(txt)
        lay.addWidget(tw, 1)

        check = QLabel()
        check.setFixedSize(26, 26)
        check.setAlignment(Qt.AlignCenter)
        check.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        check.setPixmap(_svg_pixmap(_SPECIAL_CHECK, D_ACCENT_DEEP, 22))
        check.setVisible(False)
        lay.addWidget(check)

        b.setProperty("key", p["key"])
        b.toggled.connect(lambda on, k=p["key"]: self._on_toggle(k, on))
        self._cards[p["key"]] = b
        self._checks[p["key"]] = check
        return b

    def _on_toggle(self, key, on):
        self._checks[key].setVisible(on)
        self._refresh_start_state()

    def _refresh_start_state(self):
        sel = len(self.selected_parts())
        self.btn_start.setEnabled(sel > 0)
        self.btn_start.setText(f"开始专项训练（已选 {sel} 篇）" if sel else "开始专项训练")

    def _select_all(self):
        for k, card in self._cards.items():
            if card.isEnabled():
                card.setChecked(True)

    def _clear_all(self):
        for card in self._cards.values():
            card.setChecked(False)

    def selected_parts(self):
        return [k for k, card in self._cards.items() if card.isChecked()]


class BankModeDialog(QDialog):
    """题库导入成功后模式选择（练习 / 专项 / 模考，单选）。

    对齐首页三块磁贴的语义：练习=完整流程可跳过、专项=任选篇目免试音、
    模考=全流程不可跳过。用户在题库导入成功后必须显式选一个模式，
    选定后再按对应模式进入（专项则继续弹篇目多选）。
    """
    # 三种模式的展示信息：key / 标题 / 描述 / 图标(SVG path 列表，沿用首页磁贴)
    _MODES = [
        ("practice", "练习模式", "完整流程 · 可跳过 · 可回退",
         ["M4 15v-3a8 8 0 0 1 16 0v3", "M3.5 14.5h4v6h-4z", "M16.5 14.5h4v6h-4z"],
         ("#F2F8FD", "#283593")),
        ("special", "专项训练", "任选 A/B/C 篇目组合 · 免试音 · 进度独立",
         ["M12 3v3", "M12 18v3", "M3 12h3", "M18 12h3",
          "M12 12m-5.5 0a5.5 5.5 0 1 0 11 0a5.5 5.5 0 1 0-11 0"],
         ("#F6F0FB", "#7B1FA2")),
        ("exam", "模考模式", "全流程 · 不可跳过 · 计时严格",
         ["M6 3h9l4 4v14H6z", "M15 3v4h4", "M9 12h6", "M9 16h4"],
         ("#FFF7E8", "#8A6D1F")),
    ]

    def __init__(self, pkg=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("选择练习模式")
        self.setModal(True)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.setMinimumWidth(440)
        self.setMinimumHeight(360)
        self.selected_mode = None
        self._cards = {}

        self.setObjectName("bmRoot")
        self.setStyleSheet(
            f"#bmRoot {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f" stop:0 {D_BG_TOP}, stop:1 {D_BG_BOT}); }}")

        root = QVBoxLayout(self)
        root.setContentsMargins(26, 22, 26, 18)
        root.setSpacing(0)

        title = QLabel("选择练习模式")
        title.setAlignment(Qt.AlignCenter)
        _bind_font(title, 24, medium=True)
        title.setStyleSheet(f"color:{D_TEXT}; background:transparent;")
        sub = QLabel("本题库包导入成功，请选择要进行的模式")
        sub.setAlignment(Qt.AlignCenter)
        _bind_font(sub, 13)
        sub.setStyleSheet(f"color:{D_SUB}; background:transparent;")
        root.addWidget(title)
        root.addWidget(sub)
        root.addSpacing(18)

        body = QVBoxLayout()
        body.setSpacing(12)
        for mode, name, desc, icon, tone in self._MODES:
            body.addWidget(self._make_card(mode, name, desc, icon, tone))
        root.addLayout(body)
        root.addStretch(1)

        # 底部按钮
        foot = QHBoxLayout()
        foot.setSpacing(10)
        cancel = QPushButton("取消")
        cancel.setCursor(Qt.PointingHandCursor)
        _bind_font(cancel, 14)
        cancel.setStyleSheet(
            f"QPushButton {{ background:white; border:1px solid {D_BD};"
            f" border-radius:10px; padding:10px 18px; color:{D_SUB}; }}"
            f"QPushButton:hover {{ background:{D_LINE}; }}")
        cancel.clicked.connect(self.reject)
        self.btn_ok = QPushButton("开始")
        self.btn_ok.setCursor(Qt.PointingHandCursor)
        _bind_font(self.btn_ok, 14, medium=True)
        self.btn_ok.setStyleSheet(
            f"QPushButton {{ background:{D_ACCENT_DEEP}; border:none;"
            f" border-radius:10px; padding:10px 18px; color:white; font-weight:bold; }}"
            f"QPushButton:hover {{ background:{D_ACCENT}; }}"
            f"QPushButton:disabled {{ background:#F2F4F7; border:1px solid #E3E8ED;"
                  f" color:#9BA7B4; }}")
        self.btn_ok.setEnabled(False)
        self.btn_ok.clicked.connect(self.accept)
        foot.addStretch(1)
        foot.addWidget(cancel)
        foot.addWidget(self.btn_ok)
        root.addSpacing(14)
        root.addLayout(foot)

    def _make_card(self, mode, name, desc, icon, tone):
        b = QPushButton()
        b.setObjectName("bmCard")
        b.setCheckable(True)
        b.setAutoExclusive(True)   # 单选：同一时刻只亮一张（互斥）
        b.setFixedHeight(72)
        b.setCursor(Qt.PointingHandCursor)
        b.setStyleSheet(
            f"#bmCard {{ background:{D_CARD}; border:1px solid {D_BD};"
            f" border-radius:14px; padding:0px; text-align:left; }}"
            f"#bmCard:checked {{ background:{D_ACCENT_SOFT};"
            f" border:1.5px solid {D_ACCENT_DEEP}; }}"
            f"#bmCard:hover {{ border:1px solid {D_ACCENT}; }}")
        lay = QHBoxLayout(b)
        lay.setContentsMargins(16, 0, 16, 0)
        lay.setSpacing(14)
        ic = QLabel()
        ic.setFixedSize(36, 36)
        ic.setAlignment(Qt.AlignCenter)
        ic.setStyleSheet(f"background:{tone[0]}; border-radius:18px; border:none;")
        ic.setPixmap(_svg_pixmap(icon, tone[1], 20))
        lay.addWidget(ic)
        txt = QVBoxLayout()
        txt.setSpacing(4)
        t = QLabel(name)
        _bind_font(t, 16, medium=True)
        t.setStyleSheet(f"color:{D_TEXT}; background:transparent;")
        d = QLabel(desc)
        _bind_font(d, 12)
        d.setStyleSheet(f"color:{D_SUB}; background:transparent;")
        txt.addWidget(t)
        txt.addWidget(d)
        tw = QWidget()
        tw.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        tw.setLayout(txt)
        lay.addWidget(tw, 1)
        b.toggled.connect(lambda on, m=mode: self._on_toggle(m, on))
        self._cards[mode] = b
        return b

    def _on_toggle(self, mode, on):
        # 单选：只有「被点亮」的那张才记为当前选择（互斥切换时另一张会先发 False）
        if on:
            self.selected_mode = mode
            self.btn_ok.setEnabled(True)


class MicTestDialog(QDialog):
    """首页右上角「麦克风测试」：独立录 5 秒 → 自动回放 → 可反复手动回放 → 确认退出。

    2026-11-07：练习模式取消开场试音，麦克风测试改成用户主动触发的独立入口。
    ❗完全不依赖 PracticePage 的状态机（不碰 _current_phase / mpv / 进度文件）：
      录音直接走 sounddevice，回放用 Windows 自带 winsound 异步播临时 wav，
      不写 recordings 目录，也不和考试里的 libmpv 实例抢设备。
    """

    SECONDS = 5

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("麦克风测试")
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        _ico = _resolve_resource_file("xixi.ico")
        if _ico:
            self.setWindowIcon(QIcon(_ico))
        # ❗11-14 用户反馈「窗口默认拉长一点」：done 状态下四个 104px 按钮
        #   + 3×10 间距 + 左右 24px 边距 ≈ 542px，只给 500 会把「正常，完成」
        #   「再测一次」压到窗口右边缘甚至裁字。给 580px 并显式设默认宽度
        #   （QDialog 只靠 setMinimumWidth 时实际尺寸仍可能被 sizeHint 拽窄）。
        self.setMinimumWidth(580)
        self._frames = []
        self._stream = None
        self._wav_path = None
        self._recording = False
        self._left = 0
        self._tick = None
        self._duration_ms = 0

        # 与首页 / FluentMessageDialog 同源：天蓝渐变底 + 白色圆角卡 + 单色线性图标 + 强调色按钮
        self.setObjectName("micRoot")
        self.setStyleSheet(
            f"#micRoot {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f" stop:0 {D_BG_TOP}, stop:1 {D_BG_BOT}); }}")
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 22, 24, 18)
        v.setSpacing(0)

        # ── 头部：单色麦克风图标 + 标题 + 两行说明（与全局提示框同一套排版）──
        top = QHBoxLayout()
        top.setSpacing(14)
        ic = QLabel()
        ic.setFixedSize(36, 36)
        ic.setAlignment(Qt.AlignCenter)
        ic.setPixmap(_svg_pixmap(D_ICON_MIC, D_ACCENT_DEEP, 30))
        ic.setStyleSheet("background:transparent;")
        top.addWidget(ic, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(7)
        col.addWidget(_d_label("麦克风测试", 16, D_TEXT, medium=True, wrap=True))
        col.addWidget(_d_label("点击「开始测试」后正常朗读，录音 5 秒并自动回放。",
                               13, D_SUB, wrap=True))
        col.addWidget(_d_label("可反复点「回放录音」重听；听清后点「正常，完成」退出。",
                               12, D_MUTED, wrap=True))
        top.addLayout(col, 1)
        v.addLayout(top)
        v.addSpacing(18)

        # ── 状态白卡：全局 14px 圆角卡片，状态文字和进度条都收进卡里 ──
        card, cv = _d_card()
        cv.setContentsMargins(18, 18, 18, 18)
        cv.setSpacing(14)
        self.lb_state = QLabel("准备就绪")
        self.lb_state.setAlignment(Qt.AlignCenter)
        self.lb_state.setStyleSheet(f"background:transparent; border:none; color:{D_SUB};")
        _bind_font(self.lb_state, 14, medium=True)
        cv.addWidget(self.lb_state)

        self.bar = QProgressBar()
        self.bar.setRange(0, self.SECONDS)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.setStyleSheet(
            f"QProgressBar {{ background:{D_LINE}; border:none; border-radius:3px; }}"
            f"QProgressBar::chunk {{ background:{D_ACCENT}; border-radius:3px; }}")
        cv.addWidget(self.bar)
        v.addWidget(card)
        v.addSpacing(20)

        # ── 按钮直接复用全局 FluentMessageDialog 的 QSS：
        #    38px 高 / 10px 圆角 / 深蓝主按钮白字 / 白底描边次按钮 / 统一禁用态 ──
        normal = FluentMessageDialog._btn_qss("secondary")
        primary = FluentMessageDialog._btn_qss("primary")
        foot = QHBoxLayout()
        foot.setSpacing(10)
        foot.addStretch(1)
        self.btn_close = QPushButton("关闭")
        self.btn_replay = QPushButton("回放录音")
        self.btn_ok = QPushButton("正常，完成")
        self.btn_start = QPushButton("开始测试")
        for b in (self.btn_close, self.btn_replay, self.btn_ok, self.btn_start):
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(38)
            b.setMinimumWidth(104)
            _bind_font(b, 13, medium=(b is self.btn_ok))
            b.setStyleSheet(primary if b is self.btn_ok else normal)
        self.btn_close.clicked.connect(lambda _c=False: self.reject())
        self.btn_replay.clicked.connect(lambda _c=False: self._replay())
        self.btn_ok.clicked.connect(lambda _c=False: self._finish_ok())
        self.btn_start.clicked.connect(lambda _c=False: self._start())
        for b in (self.btn_close, self.btn_replay, self.btn_ok, self.btn_start):
            foot.addWidget(b)
        v.addLayout(foot)
        self._set_state("idle")
        self.resize(580, self.sizeHint().height())

    # ---------- 状态机：idle / rec / play / done ----------
    def _set_state(self, state):
        self._state = state
        self.btn_start.setEnabled(state in ("idle", "done"))
        self.btn_start.setText("再测一次" if state == "done" else "开始测试")
        self.btn_ok.setVisible(state == "done")
        # 录完才有录音可回放；回放中禁用，避免重复触发打断当前播放
        self.btn_replay.setVisible(state in ("play", "done"))
        self.btn_replay.setEnabled(state == "done")
        self.btn_replay.setText("回放中…" if state == "play" else "回放录音")
        if state == "idle":
            self.lb_state.setText("准备就绪")
        elif state == "done":
            self.lb_state.setText("能听清自己的声音吗？")

    def _start(self):
        self._cleanup()
        self._frames = []
        try:
            self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                                          dtype="int16", callback=self._on_audio)
            self._stream.start()
        except Exception as e:
            self.lb_state.setText(f"无法打开录音设备：{e}")
            return
        self._recording = True
        self._left = self.SECONDS
        self.bar.setValue(0)
        self._set_state("rec")
        self.lb_state.setText(f"录音中… 剩余 {self._left} 秒")
        if self._tick is None:
            self._tick = QTimer(self)
            self._tick.timeout.connect(self._on_tick)
        self._tick.start(1000)

    def _on_audio(self, indata, frames, time_info, status):
        if self._recording:
            self._frames.append(indata.copy())

    def _on_tick(self):
        self._left -= 1
        if self._left > 0:
            self.lb_state.setText(f"录音中… 剩余 {self._left} 秒")
            self.bar.setValue(self.SECONDS - self._left)
            return
        self._tick.stop()
        self._finish_recording()

    def _finish_recording(self):
        self._recording = False
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        except Exception:
            pass
        self._stream = None
        self.bar.setValue(self.SECONDS)
        if not self._frames:
            self._set_state("done")
            self.lb_state.setText("没有录到声音，请检查麦克风权限后重试。")
            return
        try:
            data = np.concatenate(self._frames)
            fd, path = tempfile.mkstemp(prefix="solo_mic_", suffix=".wav")
            os.close(fd)
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(data.astype(np.int16).tobytes())
            self._wav_path = path
            self._duration_ms = int(len(data) / SAMPLE_RATE * 1000)
            self._set_state("play")
            self.lb_state.setText("正在回放录音…")
            self._play(path)
            QTimer.singleShot(self._duration_ms + 400, self._after_play)
        except Exception as e:
            self._set_state("done")
            self.lb_state.setText(f"录音保存失败：{e}")

    @staticmethod
    def _play(path):
        """回放优先用 Windows 自带 winsound（不碰 mpv）；失败再退 sounddevice。"""
        try:
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            return
        except Exception:
            pass
        try:
            with wave.open(path, "rb") as wf:
                rate = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            sd.play(np.frombuffer(raw, dtype=np.int16), rate)
        except Exception:
            pass

    def _replay(self):
        """「回放录音」：反复重听本次录音，不重录、不重置进度。"""
        if not self._wav_path or not os.path.isfile(self._wav_path):
            self.lb_state.setText("录音已失效，请点「再测一次」重录。")
            return
        self._set_state("play")
        self.lb_state.setText("正在回放录音…")
        self._play(self._wav_path)
        QTimer.singleShot(self._duration_ms + 400, self._after_play)

    def _after_play(self):
        # 回放期间用户可能已关闭窗口：QTimer.singleShot 不随窗口销毁自动取消，
        # 这里先判可见性，避免打到已销毁的 Qt 对象。
        try:
            if not self.isVisible() or self._state != "play":
                return
            self._set_state("done")
        except Exception:
            pass

    def _finish_ok(self):
        """点「正常，完成」→ 停止回放、删临时录音、关闭弹窗。"""
        self._cleanup()
        self.accept()
        # accept() 对 exec_() 已足够；用 show() 打开时再兜一层，保证窗口立即消失
        if self.isVisible():
            self.hide()

    def _cleanup(self):
        self._recording = False
        try:
            if self._tick is not None:
                self._tick.stop()
        except Exception:
            pass
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        except Exception:
            pass
        self._stream = None
        try:
            import winsound
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass
        try:
            sd.stop()
        except Exception:
            pass
        if self._wav_path:
            try:
                os.remove(self._wav_path)
            except Exception:
                pass
            self._wav_path = None

    def reject(self):
        self._cleanup()
        super().reject()

    def closeEvent(self, e):
        self._cleanup()
        super().closeEvent(e)


class HomePage(QWidget):
    """首页：SecRandom 风格 —— 天蓝主色 + 2×2 宽磁贴卡 + 单色线性图标。

    ⚠️ 两个 QSS/事件坑（改这个页面必须知道）：
      1. 无选择器的样式表等价于 `*{}`，会把背景糊到所有子控件 → 一律 `#objectName` 限定；
         另外 `QFrame{...}` 会连 `QLabel`（QLabel 继承 QFrame）一起命中。
      2. 按钮里嵌的 QLabel 会吃掉鼠标事件，必须 `WA_TransparentForMouseEvents`，
         否则点在图标/文字上按钮不响应。
      3. 全局样式表给 QPushButton 设了 padding，自绘按钮必须显式 `padding:0px`。
    """

    # ---- 设计 token（改色只改这里）----
    ACCENT      = "#66CCFF"   # SecRandom 默认主题色（天依蓝）
    ACCENT_DEEP = "#0A9BE0"   # 图标/链接用的同色系深色，保证可读
    ACCENT_SOFT = "#E8F6FF"   # 图标圆底 / hover 底色
    BG_TOP      = "#F7FBFF"
    BG_BOT      = "#EDF6FC"
    CARD_BG     = "#FFFFFF"
    CARD_BD     = "#E3ECF3"
    TEXT        = "#1A2B3C"
    TEXT_SUB    = "#7A8A9A"

    # ---- 单色线性图标（24 viewBox 的 SVG path，stroke-only）----
    ICON_PRACTICE = ["M4 15v-3a8 8 0 0 1 16 0v3", "M3.5 14.5h4v6h-4z", "M16.5 14.5h4v6h-4z"]
    ICON_EXAM     = ["M6 3h9l4 4v14H6z", "M15 3v4h4", "M9 12h6", "M9 16h4"]
    ICON_EDITOR   = ["M4 20l4-1 11-11a2.3 2.3 0 0 0-3.3-3.3L4.7 15.7z", "M14.5 6.6l3.3 3.3"]
    ICON_HISTORY  = ["M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17z", "M12 7.5V12l3.2 2"]
    ICON_SPECIAL  = ["M12 3v3", "M12 18v3", "M3 12h3", "M18 12h3",
                     "M12 12m-5.5 0a5.5 5.5 0 1 0 11 0a5.5 5.5 0 1 0-11 0"]  # 准星/靶心：专项训练
    ICON_BANK     = ["M4 5h7v6H4z", "M13 5h7v6h-7z", "M4 13h7v6H4z", "M13 13h7v6h-7z"]  # 2×2 网格：题库/应用库
    ICON_MIC      = ["M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3z",
                     "M5 11a7 7 0 0 0 14 0", "M12 18v3", "M8 21h8"]  # 麦克风：右上角测试入口

    def __init__(self, main_window):
        super().__init__()
        self.main = main_window
        self.setObjectName("homeRoot")
        self.setStyleSheet(
            f"#homeRoot {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f" stop:0 {self.BG_TOP}, stop:1 {self.BG_BOT}); }}"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(40, 34, 40, 24)
        root.setSpacing(0)

        # 右上角：独立的麦克风测试入口（练习模式已取消开场试音，想测随时点）
        top_row = QHBoxLayout()
        top_row.addStretch(1)
        btn_mic = QPushButton("  麦克风测试")
        btn_mic.setIcon(QIcon(_svg_pixmap(self.ICON_MIC, self.ACCENT_DEEP, 18)))
        btn_mic.setCursor(Qt.PointingHandCursor)
        btn_mic.setToolTip("录 5 秒并回放，确认麦克风正常；不影响练习 / 模考进度")
        _bind_font(btn_mic, 13)
        btn_mic.setStyleSheet(
            f"QPushButton {{ background:{self.CARD_BG}; border:1px solid {self.CARD_BD};"
            f" border-radius:8px; padding:8px 14px; color:{self.ACCENT_DEEP}; }}"
            f"QPushButton:hover {{ background:{self.ACCENT_SOFT}; border-color:{self.ACCENT}; }}"
        )
        btn_mic.clicked.connect(lambda _c=False: MicTestDialog(self).exec_())
        top_row.addWidget(btn_mic)
        root.addLayout(top_row)

        root.addStretch(1)

        center = QVBoxLayout()
        center.setSpacing(0)

        title = QLabel("SoloTalk")
        title.setAlignment(Qt.AlignCenter)
        _bind_font(title, 40, medium=True)
        title.setStyleSheet(f"color:{self.TEXT}; background:transparent;")
        subtitle = QLabel("单机版英语听说模考编辑器 · 完全免费")
        subtitle.setAlignment(Qt.AlignCenter)
        _bind_font(subtitle, 14)
        subtitle.setStyleSheet(f"color:{self.TEXT_SUB}; background:transparent;")
        center.addWidget(title)
        center.addWidget(subtitle)
        center.addSpacing(28)

        grid = QGridLayout()
        grid.setSpacing(16)
        tile_practice = self._tile(self.ICON_PRACTICE, "练习模式", "可跳过 / 上一步 · 免试音")
        tile_practice.clicked.connect(lambda: self.load_and_start("practice"))
        tile_exam = self._tile(self.ICON_EXAM, "模考模式", "不可跳过 / 上一步，试音不能跳过")
        tile_exam.clicked.connect(lambda: self.load_and_start("exam"))
        tile_editor = self._tile(self.ICON_EDITOR, "编辑模式", "制作与导入题目包（.solo / .zip）")
        tile_editor.clicked.connect(lambda: self.main.go_to(self.main.editor_page))
        tile_history = self._tile(self.ICON_HISTORY, "历史记录", "查看往次成绩与录音回放")
        tile_history.clicked.connect(lambda: self.main.go_to(self.main.history_page))
        grid.addWidget(tile_practice, 0, 0)
        grid.addWidget(tile_exam, 0, 1)
        grid.addWidget(tile_editor, 1, 0)
        grid.addWidget(tile_history, 1, 1)
        # 专项训练：通栏磁贴（占满两列），与首页同风格，但视觉上独立成行强调
        tile_special = self._tile(self.ICON_SPECIAL, "专项训练", "任选 A / B / C 篇目组合 · 免试音 · 进度独立", wide=True)
        tile_special.clicked.connect(lambda: self.load_and_start("special"))
        grid.addWidget(tile_special, 2, 0, 1, 2)
        # 题库：通栏磁贴（占满两列），进入 WakuDemo 创意工坊共享题目库（更多题目请移步 QQ 群）
        tile_bank = self._tile(self.ICON_BANK, "题库", "创意工坊共享题目包 · 联网下载导入 · 更多请加QQ群", wide=True)
        tile_bank.clicked.connect(lambda: self.main.go_to(self.main.bank_page))
        grid.addWidget(tile_bank, 3, 0, 1, 2)

        grid_row = QHBoxLayout()
        grid_row.addStretch(1)
        grid_row.addLayout(grid)
        grid_row.addStretch(1)
        center.addLayout(grid_row)

        row = QHBoxLayout()
        row.addStretch(1)
        row.addLayout(center)
        row.addStretch(1)
        root.addLayout(row)
        root.addStretch(1)

        # 底部：左下「更多」，右下版本号
        bottom = QHBoxLayout()
        btn_more = QPushButton("更多")
        btn_more.setCursor(Qt.PointingHandCursor)
        btn_more.setToolTip("作者介绍 / 更新 / 意见反馈 / 版本信息")
        _bind_font(btn_more, 13)
        btn_more.setStyleSheet(
            f"QPushButton {{ background:transparent; border:none; border-radius:6px;"
            f" padding:8px 12px; color:{self.ACCENT_DEEP}; }}"
            f"QPushButton:hover {{ background:{self.ACCENT_SOFT}; }}"
        )
        btn_more.clicked.connect(lambda: self.main.go_to(self.main.more_page))
        bottom.addWidget(btn_more)
        bottom.addStretch(1)
        ver = QLabel(f"v{APP_VERSION}")
        _bind_font(ver, 12)
        ver.setStyleSheet(f"color:{self.TEXT_SUB};")
        bottom.addWidget(ver)
        root.addLayout(bottom)

    # ---------------- 组件 ----------------
    @classmethod
    def _icon_pixmap(cls, paths, size):
        """首页图标：统一走模块级 `_svg_pixmap`，颜色用强调色系。"""
        return _svg_pixmap(paths, cls.ACCENT_DEEP, size)

    @classmethod
    def _tile(cls, paths, name, desc, wide=False):
        """一张磁贴按钮（圆形图标 + 标题 + 说明）。
        wide=True 时占满两列（专项训练通栏用），高度略矮。"""
        b = QPushButton()
        b.setObjectName("homeTile")
        b.setFixedSize(676 if wide else 330, 88 if wide else 104)
        b.setCursor(Qt.PointingHandCursor)
        b.setStyleSheet(
            f"#homeTile {{ background:{cls.CARD_BG}; border:1px solid {cls.CARD_BD};"
            f" border-radius:14px; padding:0px; text-align:left; }}"
            f"#homeTile:hover {{ background:#FAFEFF; border:1px solid {cls.ACCENT}; }}"
            f"#homeTile:pressed {{ background:{cls.ACCENT_SOFT}; }}"
        )
        lay = QHBoxLayout(b)
        lay.setContentsMargins(18, 0, 18, 0)
        lay.setSpacing(14)

        ic = QLabel()
        ic.setObjectName("homeIconBox")
        ic.setFixedSize(40, 40)
        ic.setAlignment(Qt.AlignCenter)
        ic.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        ic.setStyleSheet(
            f"#homeIconBox {{ background:{cls.ACCENT_SOFT}; border-radius:20px; border:none; }}"
        )
        ic.setPixmap(cls._icon_pixmap(paths, 22))
        lay.addWidget(ic)

        txt = QVBoxLayout()
        txt.setSpacing(3)
        # ⚠️ 上下都要加 stretch：QLabel 默认垂直策略是 Preferred（可伸长），
        # 不夹住的话 QVBoxLayout 会把多余高度分给两个 label，文字各自顶到框顶端，
        # 于是标题和说明之间拉出一道很显眼的空行（用户截图里圈出来的就是这个）。
        txt.addStretch(1)
        t = QLabel(name)
        _bind_font(t, 16, medium=True)      # 内部已 setFont，别在外面再套一层
        t.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        t.setStyleSheet(f"color:{cls.TEXT}; background:transparent;")
        d = QLabel(desc)
        _bind_font(d, 12)
        d.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        d.setStyleSheet(f"color:{cls.TEXT_SUB}; background:transparent;")
        txt.addWidget(t)
        txt.addWidget(d)
        txt.addStretch(1)
        tw = QWidget()
        tw.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        tw.setLayout(txt)
        lay.addWidget(tw, 1)
        return b

    def load_and_start(self, mode, path=None):
        """打开题目包并进入练习/模考/专项。

        path 由文件关联（双击 .solo）传入时跳过 QFileDialog；其余行为不变。
        """
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "选择题目包", "",
                "全部题目包 (*.solo *.zip);;SoloTalk 题目包 (*.solo);;ZIP 压缩包 (*.zip)")
        if not path:
            return
        try:
            data, temp_dir, base_dir = _open_package_zip(path)
            self.main.current_package.from_dict(data, base_dir=base_dir)
            self.main.current_package.meta['temp_dir'] = temp_dir
            self.main.current_package.meta["package_file"] = os.path.abspath(path)
            # 专项训练：先让用户选篇目，再按选定篇目裁剪题目包数据
            if mode == "special":
                dlg = SpecialPartsDialog(self.main.current_package, self)
                if dlg.exec_() != QDialog.Accepted:
                    return
                parts = dlg.selected_parts()
                if not parts:
                    return
                self.main.current_package.keep_only_parts(parts)
            # 先把题目包交给练习页，确保进度文件路径能取到正确的包名
            self.main.practice_page.pkg = self.main.current_package
            self.main.practice_page.set_mode(mode, parts if mode == "special" else None)
            self.main.go_to(self.main.practice_page)
            # ❗弹恢复进度框之前先清空上一套题残留的文字/图片，避免对话框背后
            #   还显示「In this part, you are required to…」这类旧内容。
            self.main.practice_page.text_display.clear()
            self.main.practice_page.situation_text_view.setText("")
            self.main.practice_page._situation_img_loaded = None
            self.main.practice_page.display_stack.setCurrentWidget(
                self.main.practice_page.text_display)
            # 进入后先检查该模式 + 该题包是否有“一半”的进度，再让用户选择继续或重新开始
            self.main.practice_page._check_and_prompt_progress()
        except Exception as e:
            FluentMessageDialog.critical(self, "错误", f"加载失败：{str(e)}")

# ------------------ 更多（左侧导航 + 右侧单栏内容） ------------------
class MorePage(QWidget):
    """首页左下角「更多」入口对应的页面。

    布局参考常见设置页：左侧导航列出各板块，右侧**只显示当前选中的那一项**，
    右上角提供「返回主页」。避免所有内容堆在一页里。
    """

    # 外链集中在此，日后改地址只改这一处
    REPO_URL = "https://github.com/FallingLighty/SoloTalk"
    RELEASES_URL = "https://github.com/FallingLighty/SoloTalk/releases"
    BILIBILI_URL = "https://space.bilibili.com/1667914290"
    QQ_JOIN_URL = "https://qm.qq.com/q/o4Yfw2jsDm"
    DOWNLOAD_URL = "https://github.com/FallingLighty/SoloTalk/releases/latest"
    LABEL_W = 96   # 「下载地址：」这类行标签的固定宽度（保证冒号对齐）
    QQ_GROUP_NO = "1091799764"
    QR_FILENAME = "qq_group_qr.jpg"
    ICON_FILENAME = "xixi.ico"

    # ❗2026-11-06：原来是彩色 emoji（🎨🧩ℹ️⬆️💬📌），跟全站「单色线性 SVG 图标」
    #   不是一个体系 → 换成同一套 Feather 风格路径，选中项染主色、其余中性灰。
    NAV_ITEMS = [
        (D_ICON_SLIDERS, "个性化"),
        (D_ICON_TOOL, "模型检查"),
        (D_ICON_INFO, "关于"),
        (D_ICON_DOWNLOAD, "更新&下载地址"),
        (D_ICON_CHAT, "意见反馈"),
        (D_ICON_DOC, "使用须知&声明"),
    ]

    def __init__(self, main_window):
        super().__init__()
        self.main = main_window

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---------- 左侧：导航栏 + 底部版本信息 ----------
        left = QFrame()
        left.setObjectName("moreSide")
        left.setFixedWidth(188)
        left.setStyleSheet(
            "QFrame#moreSide { background:#f7f9fb; border:none;"
            " border-right:1px solid #e6ebef; }"
        )
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(0)

        self.nav = QListWidget()
        self.nav.setIconSize(QSize(16, 16))
        self.nav.setFrameShape(QFrame.NoFrame)
        self.nav.setStyleSheet(
            "QListWidget { background:transparent; border:none; outline:none; padding:10px 0; }"
            # ❗左内边距给图标留呼吸空间：默认图标贴着高亮块左沿（x≈14），
            #   看着像顶到窗口边；padding-left 只缩进图标/文字，高亮块位置不变。
            "QListWidget::item { height:44px; margin:2px 10px; padding-left:10px;"
            " border-radius:8px; color:#55606b; font-size:14px; }"
            "QListWidget::item:hover { background:#edf1f4; }"
            "QListWidget::item:selected { background:#e4eff9; color:#1f6fb2; }"
        )
        for paths, name in self.NAV_ITEMS:
            item = QListWidgetItem(f" {name}")
            item.setIcon(QIcon(_svg_pixmap(paths, "#8A99A8", 16)))
            item.setSizeHint(QSize(0, 44))
            self.nav.addItem(item)
        self.nav.currentRowChanged.connect(self._on_nav)
        lv.addWidget(self.nav, 1)

        # 底部分隔线 + 「返回主页」按钮（左下角，不再放右上角）
        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet("background:#e6ebef;")
        sep_row = QHBoxLayout()
        sep_row.setContentsMargins(18, 0, 18, 0)
        sep_row.addWidget(sep)
        lv.addLayout(sep_row)

        foot = QWidget()
        fv = QVBoxLayout(foot)
        fv.setContentsMargins(18, 12, 18, 16)
        fv.setSpacing(0)
        btn_back = QPushButton("返回主页")
        btn_back.setCursor(Qt.PointingHandCursor)
        btn_back.setStyleSheet(
            "QPushButton { font-size:13px; padding:7px 0; border:1px solid #cfd8dc;"
            " border-radius:8px; background:white; color:#55606b; }"
            "QPushButton:hover { background:#f4f7f9; color:#2c3e50; }"
        )
        btn_back.clicked.connect(lambda: self.main.go_to(self.main.home_page))
        fv.addWidget(btn_back)
        lv.addWidget(foot)

        root.addWidget(left)

        # ---------- 右侧：内容栈（返回按钮已移到左下角） ----------
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(26, 22, 26, 20)
        rv.setSpacing(10)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._scroll(self._page_personalize()))
        self.stack.addWidget(self._scroll(self._page_models()))
        self.stack.addWidget(self._scroll(self._page_about()))
        self.stack.addWidget(self._scroll(self._page_update()))
        self.stack.addWidget(self._scroll(self._page_feedback()))
        self.stack.addWidget(self._scroll(self._page_terms()))
        rv.addWidget(self.stack, 1)
        root.addWidget(right, 1)

        self.nav.setCurrentRow(0)
        self.setLayout(root)

    def _on_nav(self, row):
        """侧栏切换 → 右侧只显示对应板块；同时把选中项图标染成主色。"""
        if 0 <= row < self.stack.count():
            self.stack.setCurrentIndex(row)
        for i, (paths, _name) in enumerate(self.NAV_ITEMS):
            try:
                self.nav.item(i).setIcon(QIcon(_svg_pixmap(
                    paths, D_ACCENT_DEEP if i == row else "#8A99A8", 16)))
            except Exception:
                pass

    # ---------- 通用小组件 ----------
    def _page(self):
        """返回 (容器控件, 垂直布局)；内容顶部对齐。"""
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(2, 2, 2, 2)
        v.setSpacing(12)
        v.setAlignment(Qt.AlignTop)
        return w, v

    def _scroll(self, inner):
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        # ❗统一右侧内容区背景：滚动区与其视口一律透明 → 露出主窗口背景(#f5f6fa)，
        #   消除「视口默认灰 #efefef」与「rv 的 26px 外边距 #f5f6fa」之间那道竖向色差。
        sc.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        sc.viewport().setAutoFillBackground(False)
        sc.viewport().setStyleSheet("background: transparent;")
        sc.setWidget(inner)
        return sc

    def _heading(self, text, size=20):
        lb = QLabel(text)
        lb.setStyleSheet(f"font-size:{size}px; font-weight:bold; color:#2c3e50;")
        return lb

    def _sub(self, text, size=20):
        """小节标题（带左侧强调竖线），用于长文分块。

        字号与页面大标题一致（20px 加粗）——原来还有一级更大的页面标题压在上面，
        删掉之后小节就是最高层，所以统一到同一字号，各小节之间不再有大小差别。
        """
        lb = QLabel(f"<span style='color:#3498db;'>▍</span>{text}")
        lb.setWordWrap(True)
        lb.setTextFormat(Qt.RichText)
        lb.setStyleSheet(f"font-size:{size}px; font-weight:bold; color:#2c3e50;")
        return lb

    def _para(self, text, size=14, color="#4a5560"):
        lb = QLabel(text)
        lb.setWordWrap(True)
        lb.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lb.setStyleSheet(f"font-size:{size}px; color:{color};")
        return lb

    def _primary_btn(self, label, slot):
        btn = QPushButton(label)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setStyleSheet(
            "QPushButton { font-size:14px; padding:8px 22px; border:none; border-radius:8px;"
            " background:#3498db; color:white; font-weight:bold; }"
            "QPushButton:hover { background:#2980b9; }"
        )
        btn.clicked.connect(slot)
        return btn

    def _link_row(self, links, center=False):
        """一行「A · B · C」样式的文字链接。"""
        row = QHBoxLayout()
        row.setSpacing(4)
        if center:
            row.addStretch(1)
        for i, (label, url) in enumerate(links):
            if i:
                sep = QLabel("·")
                sep.setStyleSheet("color:#b8c2cc; font-size:14px;")
                row.addWidget(sep)
            btn = QPushButton(label)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFlat(True)
            btn.setStyleSheet(
                "QPushButton { border:none; background:transparent; color:#3498db;"
                " font-size:14px; padding:2px 6px; }"
                "QPushButton:hover { color:#2980b9; }"
            )
            btn.clicked.connect(lambda _=False, u=url: QDesktopServices.openUrl(QUrl(u)))
            row.addWidget(btn)
        if center:
            row.addStretch(1)
        return row

    def _info_value(self, value):
        """只读输入框：内容可选中复制，样式跟页面一致（无焦点框抢眼）。"""
        ed = QLineEdit(value)
        ed.setReadOnly(True)
        ed.setCursorPosition(0)
        ed.setStyleSheet(
            "QLineEdit { font-size:13px; color:#4a5560; background:#ffffff;"
            " border:1px solid #dfe5ea; border-radius:6px; padding:5px 10px;"
            " selection-background-color:#cfe6f7; selection-color:#2c3e50; }"
        )
        return ed

    def _secondary_btn(self, label, slot):
        """白底描边次要按钮（点击率高时用 _primary_btn）。"""
        btn = QPushButton(label)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setStyleSheet(
            "QPushButton { font-size:13px; padding:5px 16px; border:1px solid #cfd8dc;"
            " border-radius:6px; background:white; color:#55606b; }"
            "QPushButton:hover { background:#f4f7f9; color:#2c3e50; }"
        )
        if slot is not None:
            btn.clicked.connect(slot)
        return btn

    def _info_row(self, label, value=None, btn_label=None, slot=None,
                  box_width=None, stretch_box=False, primary_btn=False):
        """一行「标签：+ 只读内容框 / 按钮」。

        value      → 只读输入框（可选中复制）
        btn_label  → 按钮，primary_btn=True 时与「检查更新」同款（蓝色主按钮）
        两者可同时给：先内容框、再按钮。
        """
        row = QHBoxLayout()
        row.setSpacing(10)

        lb = QLabel(label)
        lb.setFixedWidth(self.LABEL_W)
        lb.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        lb.setStyleSheet("font-size:14px; color:#55606b;")
        row.addWidget(lb)

        if value is not None:
            ed = self._info_value(value)
            if box_width:
                ed.setFixedWidth(box_width)
            row.addWidget(ed, 1 if stretch_box else 0)

        if btn_label is not None:
            if primary_btn:
                row.addWidget(self._primary_btn(btn_label, slot))
            else:
                row.addWidget(self._secondary_btn(btn_label, slot))

        if not stretch_box:
            row.addStretch(1)
        return row

    # ---------- 各板块 ----------
    # ---------- 个性化 ----------
    def _page_personalize(self):
        """个性化设置：目前提供界面字体切换（立即生效 + 记住选择）。"""
        w, v = self._page()

        v.addWidget(self._sub("界面字体"))
        v.addWidget(self._para(
            "换一个你看着舒服的字体，改动立即生效，并会记到下次启动。", 13, "#6b7785"))

        card = QFrame()
        card.setObjectName("pfCard")
        card.setStyleSheet(
            "#pfCard { background:#ffffff; border:1px solid #e6ebef; border-radius:10px; }"
        )
        cv = QVBoxLayout(card)
        cv.setContentsMargins(20, 18, 20, 18)
        cv.setSpacing(12)

        row = QHBoxLayout()
        row.setSpacing(10)
        lb = QLabel("字体")
        lb.setStyleSheet("font-size:14px; color:#2c3e50;")
        # ❗不套 LABEL_W(96) 固定宽：只有两个字，右边会空出一大截（用户 11-14 指出），
        #    这里按文字自适应，只留 row 的 10px 间距；其他设置行仍保持冒号对齐。
        lb.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        row.addWidget(lb)

        self.cmb_font = FluentSelect(min_width=300)
        self._refresh_font_combo()
        # 先设好当前项再接信号，避免构造期就触发一次保存
        self.cmb_font.changed.connect(self._on_font_changed)
        row.addWidget(self.cmb_font)
        self.btn_font_dl = self._ghost_btn("下载鸿蒙字体", self._on_download_font)
        row.addWidget(self.btn_font_dl)
        row.addWidget(self._ghost_btn("本地导入…", self._on_import_font))
        row.addStretch(1)
        cv.addLayout(row)

        font_hint = QLabel("鸿蒙字体为可选下载（约 16MB，不随安装包分发）；下载不通时"
                           "可用「本地导入」选择已有的 .ttf 文件。")
        font_hint.setWordWrap(True)
        font_hint.setStyleSheet("font-size:12px; color:#8A98A6; background:transparent;")
        cv.addWidget(font_hint)

        pv = QLabel("预览")
        pv.setStyleSheet("font-size:13px; color:#6b7785;")
        cv.addWidget(pv)

        prev = QFrame()
        prev.setObjectName("pfPrev")
        prev.setStyleSheet(
            "#pfPrev { background:#f7f9fb; border:1px solid #eaf0f4; border-radius:8px; }"
        )
        pvv = QVBoxLayout(prev)
        pvv.setContentsMargins(16, 14, 16, 14)
        pvv.setSpacing(6)
        for text, size_px, medium, color in (
            ("SoloTalk 英语听说模考", 20, True, "#1a2b3c"),
            ("Part A Reading Aloud　模仿朗读", 14, False, "#2c3e50"),
            ("单机版英语听说模考编辑器 · 断网可用", 12, False, "#7a8a9a"),
        ):
            lb2 = QLabel(text)
            _bind_font(lb2, size_px, medium=medium)
            lb2.setStyleSheet(f"color:{color}; background:transparent;")
            pvv.addWidget(lb2)
        cv.addWidget(prev)

        v.addWidget(card)
        return w

    def _on_font_changed(self, fam):
        """字体下拉变更 → 立即应用 + 保存（失败时只打日志，不打断用户）。"""
        if not self.main.set_ui_font(fam):
            print("[FONT] ⚠️ 切换失败，字体保持原样")

    def _refresh_font_combo(self):
        """按当前已安装字体重建下拉（下载/导入后调用）。

        FluentSelect.setCurrentIndex 默认不 emit，重建过程不会误触发保存。
        """
        cur = _UI_FONT.get("choice")
        self.cmb_font.clearItems()
        sel = 0
        for i, (label, fam) in enumerate(_available_font_choices()):
            self.cmb_font.addItem(label, fam)
            if fam == cur:
                sel = i
        self.cmb_font.setCurrentIndex(sel)

    def _on_download_font(self):
        """鸿蒙字体按需下载：放后台线程，UI 只显示「下载中…」。"""
        print("[FONT] 用户点击「下载鸿蒙字体」")
        if harmonyos_font_installed():
            FluentMessageDialog(self, "字体", "鸿蒙字体已安装，直接在下拉里选择即可。").exec_()
            return
        self.btn_font_dl.setEnabled(False)
        self.btn_font_dl.setText("下载中…")

        state = {}

        def work():
            try:
                ok, msg = install_harmonyos_fonts()
            except Exception as e:
                ok, msg = False, f"{type(e).__name__}: {e}"
            state["result"] = (ok, msg)

        # ❗QTimer.singleShot 不能在工作线程里调：那个线程没有 Qt 事件循环，
        #    定时器永远不触发 → 下载完了按钮还卡「下载中…」、不弹提示、下拉不刷新
        #    （用户 17:38 截图实锤）。改成主线程创建并驱动的轮询，结果由 state 带回。
        poll = QTimer(self)
        poll.setInterval(150)

        def _check():
            if "result" not in state:
                return
            poll.stop()
            poll.deleteLater()
            ok, msg = state["result"]
            print(f"[FONT] 安装结果: ok={ok} msg={msg}")
            self._after_font_install(ok, msg)

        poll.timeout.connect(_check)
        poll.start()
        threading.Thread(target=work, daemon=True).start()

    def _on_import_font(self):
        """下载源不通时的兜底：从本地已有 .ttf 导入（用户手上通常就有）。"""
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择字体文件（可多选 Regular / Medium）", "",
            "字体文件 (*.ttf *.otf)")
        if paths:
            print(f"[FONT] 本地导入 {len(paths)} 个文件: {paths}")
            ok, msg = import_local_fonts(paths)
            self._after_font_install(ok, msg)

    def _after_font_install(self, ok, msg):
        if hasattr(self, "btn_font_dl"):
            self.btn_font_dl.setEnabled(True)
            self.btn_font_dl.setText("下载鸿蒙字体")
        # 下载线程里已注册过一次；这里在主线程补注册，确保 QFontDatabase 的
        # 调用发生在 GUI 线程，下拉也能立刻列出鸿蒙项。
        if ok:
            _load_app_fonts()
        self._refresh_font_combo()
        FluentMessageDialog(self, "字体", msg).exec_()

    # ------------------ 模型检查（vosk / bge / mpv） ------------------
    def _page_models(self):
        """组件状态 + 存放路径管理。

        三个组件都不随安装包分发，首次启动按需下载；这里可以查看各自是否装好、
        版本/体积、所在目录，改存放根目录（改完立即逐个校验），以及单独重装。
        """
        w, v = self._page()
        v.addWidget(self._heading("模型检查"))
        v.addWidget(self._para(
            "语音识别、语义评分、播放这三个组件不随安装包分发，首次启动时按需下载；"
            "下载一次即可离线使用。这里可查看状态与版本、更改存放目录、单独重装。",
            size=13, color="#7f8c8d"))

        # ---- 存放路径 ----
        v.addWidget(self._sub("存放路径"))
        row = QHBoxLayout()
        row.setSpacing(10)
        self.ed_model_root = QLineEdit()
        self.ed_model_root.setReadOnly(False)
        self.ed_model_root.setPlaceholderText("选择组件存放的根目录")
        self.ed_model_root.setStyleSheet(
            "QLineEdit { border:1px solid #d5dee6; border-radius:8px; padding:7px 10px;"
            " background:white; color:#2c3e50; font-size:13px; }"
            "QLineEdit:focus { border:1px solid #66CCFF; }")
        self.ed_model_root.setMinimumHeight(36)
        btn_browse = self._ghost_btn("浏览…", self._browse_model_root)
        btn_apply = self._ghost_btn("应用并校验", self._apply_model_root, primary=True)
        row.addWidget(self.ed_model_root, 1)
        row.addWidget(btn_browse)
        row.addWidget(btn_apply)
        v.addLayout(row)
        v.addWidget(self._para(
            "默认与程序同目录（和 recordings / history 同级）；程序目录不可写时自动改到"
            " %LOCALAPPDATA%\\SoloTalk\\models。改到新目录后会立即校验三个组件是否完好，"
            "缺失的可直接下载到新目录。"
            "想让某个组件单独放（比如 bge 放移动硬盘），用该组件卡片上的「更改路径」——"
            "单独指定的优先于上面的统一路径。", size=12, color="#7f8c8d"))
        self.lb_model_hint = self._para("", size=12, color="#7f8c8d")
        v.addWidget(self.lb_model_hint)

        # ---- 组件卡片（每次刷新重建）----
        v.addSpacing(4)
        self.box_model_cards = QVBoxLayout()
        self.box_model_cards.setSpacing(10)
        v.addLayout(self.box_model_cards)

        btn_refresh = self._ghost_btn("重新检测", self._refresh_model_page)
        rrow = QHBoxLayout()
        rrow.addStretch(1)
        rrow.addWidget(btn_refresh)
        v.addLayout(rrow)
        v.addStretch(1)

        self._refresh_model_page()
        return w

    def _ghost_btn(self, label, slot, primary=False):
        b = QPushButton(label)
        b.setCursor(Qt.PointingHandCursor)
        b.setFixedHeight(36)
        b.setMinimumWidth(116)   # 「浏览… / 打开目录 / 手动下载页」5 字按钮不能被压成省略号
        _bind_font(b, 13, medium=primary)
        b.setStyleSheet(FluentMessageDialog._btn_qss("primary" if primary else "secondary"))
        # ❗不能写 clicked.connect(slot)：PyQt 会把 clicked 的 checked(bool) 当作位置参数传进去，
        #   槽函数里那个"默认值参数"（如 _u=st["home"]）会被 False 顶掉 → 点了没反应。
        #   实测：def slot(_u="HOME") 接 clicked → 收到 False。必须用 lambda 吞掉这个 bool。
        b.clicked.connect(lambda _checked=False: slot())
        return b

    def _clear_layout(self, lay):
        while lay.count():
            it = lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
            else:
                sub = it.layout()
                if sub is not None:
                    self._clear_layout(sub)

    def _refresh_model_page(self):
        """重新读取三个组件状态并重建卡片（改路径 / 下载 / 手动检测后调用）。"""
        try:
            root = get_model_root()
        except Exception:
            root = ""
        if hasattr(self, "ed_model_root"):
            self.ed_model_root.setText(root)
        if not hasattr(self, "box_model_cards"):
            return
        self._clear_layout(self.box_model_cards)
        oks = []
        for key in COMPONENT_ORDER:
            try:
                st = component_status(key)
            except Exception as e:
                print(f"[MODEL] 状态检查失败 {key}: {e}")
                continue
            oks.append((COMPONENT_META[key]["name"], st["ok"]))
            self.box_model_cards.addWidget(self._model_card(st))
        if hasattr(self, "lb_model_hint"):
            if oks:
                good = sum(1 for _, ok in oks if ok)
                miss = "、".join(n for n, ok in oks if not ok)
                self.lb_model_hint.setText(
                    f"已校验：{good}/{len(oks)} 个组件就位"
                    + (f"；缺失 {miss}，可在下方点「下载」安装到当前目录。" if miss else "。"))
            else:
                self.lb_model_hint.setText("")

    def _model_card(self, st):
        card = QFrame()
        card.setObjectName("mcCard")
        card.setStyleSheet(
            f"QFrame#mcCard {{ background:{D_CARD}; border:1px solid {D_BD};"
            f" border-radius:12px; }}")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 12)
        lay.setSpacing(7)

        head = QHBoxLayout()
        head.setSpacing(10)
        head.addWidget(_d_label(st["name"], 15, D_TEXT, medium=True, wrap=False))
        head.addStretch(1)
        ok = bool(st["ok"])
        chip = QLabel("正常" if ok else "未安装")
        chip.setAlignment(Qt.AlignCenter)
        chip.setFixedSize(62, 24)
        _bind_font(chip, 12)
        bg, fg, bd = (("#E7F6EC", "#1E8449", "#B7E1C7") if ok
                      else ("#FDECEC", "#C0392B", "#F5C6C6"))
        chip.setStyleSheet(
            f"background:{bg}; color:{fg}; border:1px solid {bd}; border-radius:12px;")
        head.addWidget(chip)
        lay.addLayout(head)

        lay.addWidget(_d_label(st["desc"], 12, D_MUTED, wrap=True))
        # vosk / bge 的「体积」要真去扫目录（vosk 几千个小文件、bge 143MB），
        # 放在这里按需统计：component_status() 是每个组件都要跑的，加进去会拖慢启动自检。
        _ver = st["version"]
        if ok and st["key"] in ("vosk", "bge") and os.path.isdir(st["path"] or ""):
            _sz = _human_size(_dir_size(st["path"]))
            if _sz:
                _ver = f"{_ver} · {_sz}"
        lay.addWidget(_d_label(f"版本 / 体积：{_ver}", 12, D_SUB, wrap=True))
        path_lb = _d_label(f"路径：{st['path'] or '—'}"
                           f"{'（单独指定）' if st.get('custom') else ''}",
                           12, D_SUB, wrap=True)
        path_lb.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(path_lb)
        if not ok:
            lay.addWidget(_d_label(f"说明：{st['detail']}", 12, "#C0392B", wrap=True))

        brow = QHBoxLayout()
        brow.setSpacing(10)
        brow.addStretch(1)
        key = st["key"]

        def _download(_k=key):
            dlg = ModelSetupDialog([_k], self)
            dlg.exec_()
            self._refresh_model_page()

        def _open_dir(_p=st["path"]):
            d = _p if os.path.isdir(_p or "") else get_model_root()
            if not os.path.isdir(d):
                FluentMessageDialog(self, "目录不存在", f"目录不存在：{d}",
                                    buttons=(("知道了", "primary", "ok"),)).exec_()
                return
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))

        def _manual(_u=st["home"]):
            if _u:
                QDesktopServices.openUrl(QUrl(_u))

        def _pick_dir(_k=key):
            cur = st["path"] or get_component_root(_k)
            d = QFileDialog.getExistingDirectory(
                self, f"选择「{COMPONENT_META[_k]['name']}」的存放位置",
                cur if os.path.isdir(cur or "") else (get_model_root() or _BASE_DIR))
            if not d:
                return
            ok, msg = set_component_root(_k, d)
            self._refresh_model_page()
            if not ok:
                FluentMessageDialog(self, "切换失败", msg, icon=D_ICON_WARN,
                                    buttons=(("知道了", "primary", "ok"),)).exec_()

        def _reset_dir(_k=key):
            clear_component_root(_k)
            self._refresh_model_page()

        brow.addWidget(self._ghost_btn("下载" if not ok else "重新下载", _download,
                                       primary=not ok))
        brow.addWidget(self._ghost_btn("打开目录", _open_dir))
        brow.addWidget(self._ghost_btn("更改路径", _pick_dir))
        if st.get("custom"):
            brow.addWidget(self._ghost_btn("恢复默认", _reset_dir))
        # 已就绪的组件不需要「手动下载页」——留着只会让人以为它没装好（2026-10-31）
        if not ok:
            brow.addWidget(self._ghost_btn("手动下载页", _manual))
        lay.addLayout(brow)
        return card

    def _browse_model_root(self):
        cur = self.ed_model_root.text().strip() or _BASE_DIR
        d = QFileDialog.getExistingDirectory(self, "选择组件存放目录", cur)
        if not d:
            return
        self.ed_model_root.setText(d)
        self._apply_model_root()

    def _apply_model_root(self):
        path = self.ed_model_root.text().strip()
        ok, msg = set_model_root(path)
        self._refresh_model_page()
        if not ok:
            FluentMessageDialog(self, "切换失败", msg,
                                informative="请选择已存在且可写的目录。",
                                icon=D_ICON_WARN,
                                buttons=(("知道了", "primary", "ok"),)).exec_()
            return
        print(f"[MODEL] 用户修改组件存放目录：{msg}")

    def _page_about(self):
        w, v = self._page()

        icon_lb = QLabel()
        icon_lb.setAlignment(Qt.AlignCenter)
        _icon = _resolve_resource_file(self.ICON_FILENAME)
        if _icon:
            _pix = QIcon(_icon).pixmap(96, 96)
            if not _pix.isNull():
                icon_lb.setPixmap(_pix)
        v.addWidget(icon_lb)

        name = QLabel("SoloTalk")
        name.setAlignment(Qt.AlignCenter)
        name.setStyleSheet("font-size:26px; font-weight:bold; color:#2c3e50;")
        v.addWidget(name)

        ver = QLabel(f"v{APP_VERSION}")
        ver.setAlignment(Qt.AlignCenter)
        ver.setFixedWidth(66)
        ver.setStyleSheet(
            "font-size:13px; color:#55606b; background:#eef2f5;"
            " border-radius:11px; padding:4px 0;"
        )
        ver_row = QHBoxLayout()
        ver_row.addStretch(1)
        ver_row.addWidget(ver)
        ver_row.addStretch(1)
        v.addLayout(ver_row)

        desc = QLabel("单机版英语听说模考编辑器 · 完全免费 · 开源")
        desc.setAlignment(Qt.AlignCenter)
        desc.setStyleSheet("font-size:14px; color:#7f8c8d;")
        v.addWidget(desc)

        v.addLayout(self._link_row([
            ("源码仓库", self.REPO_URL),
            ("哔哩哔哩主页", self.BILIBILI_URL),
            ("Github 发布页", self.RELEASES_URL),
        ], center=True))

        v.addSpacing(4)
        v.addWidget(self._para("作者：晖落然（FallingLighty）、cheng、咸鱼", size=14))
        v.addWidget(self._para(
            "一款自制、免费、非商用、开源的英语听说软件，"
            "可在没有 E 听说 E 卡的情况下提前体验高考听说考试流程。",
            size=13, color="#7f8c8d"))

        v.addStretch(1)
        return w

    def _page_update(self):
        w, v = self._page()
        v.addWidget(self._heading("版本更新"))
        v.addWidget(self._para("发现新版本后可点「立即更新」自动下载并安装（装好后程序自动重新打开）；"
                               "也可以前往发布页手动下载。更新不会动你的题包、录音和历史记录。",
                               size=13, color="#7f8c8d"))

        # 平铺文字，不加卡片外框
        v.addWidget(self._para(f"当前版本：SoloTalk {APP_VERSION}", size=15))
        v.addWidget(self._para(
            f"运行平台：{'手机 / 安卓' if CHANNEL == 'mobile' else '电脑（Windows）'}", size=15))
        v.addWidget(self._para(
            "运行模式：模考（不可跳过 / 不可返回） / 练习（可跳过、可返回）", size=15))

        # 检查更新（手动）+ 启动时是否自动检查
        row = QHBoxLayout()
        row.setSpacing(14)
        row.addWidget(self._primary_btn(
            "检查更新", lambda: self.main._check_update(manual=True)))
        self.chk_auto_update = QCheckBox("启动时自动检查更新")
        self.chk_auto_update.setCursor(Qt.PointingHandCursor)
        self.chk_auto_update.setChecked(bool(self.main.settings.get("auto_check_update", True)))
        self.chk_auto_update.setStyleSheet("QCheckBox { font-size:13px; color:#55606b; }")
        self.chk_auto_update.toggled.connect(self._on_auto_update_toggled)
        row.addWidget(self.chk_auto_update)
        row.addStretch(1)
        v.addLayout(row)

        # ---- 下载地址：两种获取方式（进 QQ 群 / 发布页） ----
        v.addSpacing(10)
        v.addWidget(self._heading("下载地址"))
        v.addLayout(self._info_row(
            "QQ群：",
            btn_label=f"点击加入群聊(QQ：{self.QQ_GROUP_NO})",
            slot=lambda: QDesktopServices.openUrl(QUrl(self.QQ_JOIN_URL)),
            primary_btn=True))
        v.addLayout(self._info_row(
            "发布页：",
            btn_label="前往发布页",
            slot=lambda: QDesktopServices.openUrl(QUrl(self.RELEASES_URL)),
            primary_btn=True))

        v.addStretch(1)
        return w

    def _page_feedback(self):
        w, v = self._page()
        v.addWidget(self._heading("意见反馈"))
        v.addWidget(self._para("使用中遇到问题、或想提功能建议，欢迎进 QQ 群反馈。",
                               size=13, color="#7f8c8d"))

        v.addWidget(self._para("QQ 群：SoloTalkの创意工坊", size=15))
        v.addWidget(self._para(f"群号：{self.QQ_GROUP_NO}", size=15, color="#7f8c8d"))
        _join_row = QHBoxLayout()
        _join_row.addWidget(self._primary_btn(
            "点击加入群聊", lambda: QDesktopServices.openUrl(QUrl(self.QQ_JOIN_URL))))
        _join_row.addStretch(1)
        v.addLayout(_join_row)

        qr_row = QHBoxLayout()
        qr_row.addStretch(1)
        _qr = _resolve_resource_file(self.QR_FILENAME)
        if _qr:
            _qrpix = QPixmap(_qr)
            if not _qrpix.isNull():
                pic = QLabel()
                pic.setPixmap(_qrpix.scaledToWidth(210, Qt.SmoothTransformation))
                qr_row.addWidget(pic)
        else:
            print(f"[MORE] 二维码资源未找到：{self.QR_FILENAME}（跳过显示，不影响其它内容）")
        qr_row.addStretch(1)
        v.addLayout(qr_row)

        cap = QLabel(f"扫一扫，加入 QQ 交流群（群号 {self.QQ_GROUP_NO}）")
        cap.setAlignment(Qt.AlignCenter)
        cap.setStyleSheet("color:#95a5a6; font-size:13px;")
        v.addWidget(cap)

        v.addStretch(1)
        return w

    def _on_auto_update_toggled(self, checked):
        """记住「启动时自动检查更新」的选择。"""
        self.main.settings["auto_check_update"] = bool(checked)
        _save_settings(self.main.settings)
        print(f"[SETTINGS] 启动时自动检查更新 = {bool(checked)}")

    def _page_terms(self):
        """适用人群 / 使用须知 / 免责声明 三块合并在一页（侧栏只占一项）。

        没有页面级大标题——侧栏「使用须知&声明」已经说明了本页主题，
        正文直接由各小节标题（带左侧竖线）分段，层次更清楚。
        """
        w, v = self._page()

        # ---- 联网说明（原来在「更新&下载地址」页，移到这里） ----
        v.addWidget(self._sub("联网说明"))
        v.addWidget(self._para(
            "录音识别与批改全部在本地完成，断网也能完整考完；"
            "联网时会自动启用更自然的在线朗读语音，并在启动时检查一次新版本"
            "（可在「更新&下载地址」里关闭）。",
            size=14))

        # ---- 适用人群 ----
        v.addWidget(self._sub("适用人群"))
        for line in [
            "1、想提前体验高考听说，但学校还未购买 E 听说 E 卡的学生",
            "2、学校未强制，且用不上 E 听说复杂功能的学生",
            "3、真的买不起 E 听说 E 卡的学生",
        ]:
            v.addWidget(self._para(line, size=14))
        v.addWidget(self._para(
            "注：本软件面向刚上高中、学校尚未统一购买 E 听说 E 卡的学生，"
            "用于提前体验题型；不适合用于高三备考。",
            size=13, color="#7f8c8d"))

        # ---- 使用须知 ----
        v.addSpacing(10)
        v.addWidget(self._sub("使用须知"))
        for line in [
            "1、为保障题目原创权，题目署名一经保存不可更改，请慎重",
            "2、Part C 要点请用英文逗号隔开，否则无法识别",
            "3、手机版批改与历史记录功能尚不稳定，可能无法批改与回放录音，请做好预期",
            "4、Part A 上传的视频需附带字幕",
            "5、若手机麦克风无法识别，请自行在设置中开启软件麦克风使用权限",
            "6、电脑版使用时不要关闭黑色弹窗",
        ]:
            v.addWidget(self._para(line, size=14))

        # ---- 免责声明 ----
        v.addSpacing(10)
        v.addWidget(self._sub("免责声明"))
        blocks = [
            ("关于批改准确度",
             "有人认为该软件不够科学、甚至可能误人子弟。的确，软件制作匆忙、又没有充足的数据，"
             "批改可能存在不够准确的问题，但是还是可以参考的，体验一下流程。（可能A偏低，B偏高）"),
            ("关于适用人群",
             "因此本软件的使用人群可能限于刚上高中、学校还没购买会员、想体验一下高中题型的学生，"
             "不适合用于高三备考。这一点此前没有在视频里明说，在此向各位表示抱歉。"),
            ("关于题库",
             "很感谢大家的支持。目前确实存在题目不足的问题，因为我们确实做不到 E 听说那样丰富的题库（但其实现在的数量已经可以了），"
             "需要大家的共同创作——这也是QQ群建立的初衷。愿未来会有更加丰富的题库！"),
            ("关于软件&试题",
             "操作指南，软件和题目在群文件下载。"),
            ("关于软件更新和问题",
             "软件可能还有很多 bug，但 up 主本人就是一个即将上高三、也要考听说的学生，"
             "能挤出时间完成这个软件已实属不易。我知道这有卖惨的嫌疑，但仍望大家见谅吧。"),
        ]
        for title, body in blocks:
            v.addWidget(self._para(f"· {title}", size=14, color="#34495e"))
            v.addWidget(self._para(body, size=14))
            v.addSpacing(4)

        v.addStretch(1)
        return w


# ------------------ 编辑模式 ------------------
# ══════════════════ 编辑模式：Fluent 小工具（2026-11-01 重做 UI）══════════════════
# 原来是一整行挤满「名称/作者/匿名 + 四个原生按钮」，Part 用原生 QTabWidget、
# 表单用裸 QFormLayout —— 观感与首页那套白卡 + 天蓝主色完全不是一个体系。
# 这里统一成：圆形图标标题 + 白卡 + 「左标签右控件」对齐的表单行 + 分段切换。

def _ed_icon(paths=None, box=36, size=20, color=None):
    """圆形浅蓝底 + 单色线性图标（首页磁贴同款）。"""
    lb = QLabel()
    lb.setFixedSize(box, box)
    lb.setAlignment(Qt.AlignCenter)
    lb.setStyleSheet(f"background:{D_ACCENT_SOFT}; border-radius:{box // 2}px;")
    lb.setPixmap(_svg_pixmap(paths or D_ICON_EDIT, color or D_ACCENT_DEEP, size))
    return lb


def _ed_mini_btn(text, slot=None, icon=None, square=False):
    """白底描边小按钮。square=True → 32×32 纯图标方钮（+/- 增减标准答案），
    配色/圆角/描边/hover/disabled 与「选择音频」「清除」完全同一套。"""
    b = QPushButton(text)
    b.setCursor(Qt.PointingHandCursor)
    b.setFixedHeight(32)
    if square:
        b.setFixedWidth(32)
    if icon:
        try:
            b.setIcon(QIcon(_svg_pixmap(icon, D_ACCENT_DEEP, 15)))
            b.setIconSize(QSize(15, 15))
        except Exception:
            pass
    _bind_font(b, 12)
    pad = "padding:0;" if square else "padding:0 14px;"
    b.setStyleSheet(
        f"QPushButton {{ background:{D_CARD}; border:1px solid {D_BD}; border-radius:8px;"
        f" {pad} color:{D_SUB}; }}"
        f"QPushButton:hover {{ background:#F4F9FD; border-color:{D_ACCENT};"
        f" color:{D_ACCENT_DEEP}; }}"
        f"QPushButton:disabled {{ background:#F2F4F7; border-color:#E3E8ED;"
        f" color:{D_MUTED}; }}")
    if slot is not None:
        # ❗clicked 会带一个 checked(bool) 位置参数，必须 lambda 吞掉
        b.clicked.connect(lambda _c=False: slot())
    return b


def _ed_primary_btn(text, slot=None):
    b = QPushButton(text)
    b.setCursor(Qt.PointingHandCursor)
    # ❗跟旁边的「新建/打开 .solo/返回主页」一样高（32px）：以前是 38px，
    #   四个按钮一排时主按钮明显鼓出来一截（2026-11-06 截图反馈）。
    b.setFixedHeight(32)
    _bind_font(b, 12, medium=True)
    b.setStyleSheet(
        f"QPushButton {{ background:{D_ACCENT_DEEP}; border:none; border-radius:10px;"
        f" padding:0 22px; color:#FFFFFF; font-weight:bold; }}"
        f"QPushButton:hover {{ background:{D_ACCENT}; }}"
        f"QPushButton:disabled {{ background:#B9C6D2; }}")
    if slot is not None:
        b.clicked.connect(lambda _c=False: slot())
    return b


def _ed_form_row(label_text, field, label_w=110, top=False):
    """「左标签 + 右控件」一行 —— 标签定宽右对齐，控件统一左端对齐，整页一列到底。"""
    w = QWidget()
    w.setStyleSheet("background:transparent;")
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(14)
    lb = _d_label(label_text, 13, D_SUB, wrap=False)
    lb.setFixedWidth(label_w)
    lb.setAlignment((Qt.AlignRight | Qt.AlignTop) if top
                    else (Qt.AlignRight | Qt.AlignVCenter))
    h.addWidget(lb, 0)
    h.addWidget(field, 1)
    return w


# 编辑页输入控件统一外观（全局 QSS 那条 border:#bdc3c7 / radius:4px 太"原生"，这里覆盖掉）
_ED_FIELD_QSS = (
    f"QLineEdit, QTextEdit {{ background:#FFFFFF; border:1px solid {D_BD};"
    f" border-radius:8px; padding:5px 10px; color:{D_TEXT};"
    f" selection-background-color:{D_ACCENT}; }}"
    f"QLineEdit:hover, QTextEdit:hover {{ border-color:{D_ACCENT}; }}"
    f"QLineEdit:focus, QTextEdit:focus {{ border:1px solid {D_ACCENT_DEEP};"
    f" background:#FCFEFF; }}"
    f"QLineEdit:read-only, QTextEdit:read-only {{ background:#F6F8FA; color:{D_SUB}; }}"
)


def _ed_line_edit(text="", placeholder="", height=30):
    """单行输入：30px 高、白底 8px 圆角、聚焦变主色描边。"""
    e = QLineEdit(text)
    if placeholder:
        e.setPlaceholderText(placeholder)
    e.setFixedHeight(height)
    _bind_font(e, 13)
    e.setStyleSheet(_ED_FIELD_QSS)
    return e


class _PlainTextEdit(QTextEdit):
    """多行输入框：粘贴 / 拖进来的内容**一律只取纯文本**。

    为什么不能直接用 QTextEdit：它默认按「最丰富的可用类型」插入，从 Word、网页、
    微信里复制一段带格式的文字，会连带字体、字号、颜色、底色、行距一起进来，而且
    QTextEdit 会把它存成 HTML —— 保存进 .solo 就是一堆 `<span style="...">`，学生
    端显示出来花里胡哨，甚至出现浅色字看不见（2026-11-21 反馈「粘贴默认纯文本」）。

    这里只覆盖 insertFromMimeData：粘贴、拖放、中键选择都走这一条路径，统一取
    `mime.text()` 插入。纯图片之类没有文本的剪贴板内容直接忽略，免得塞进一个看不见
    的内嵌对象。
    """

    def insertFromMimeData(self, source):
        if source is None:
            return
        if source.hasText():
            self.insertPlainText(source.text())

    def canInsertFromMimeData(self, source):
        # 只认纯文本：paste 动作的可选状态、拖放的可接受提示都跟着这个走
        return bool(source is not None and source.hasText())


def _ed_text_edit(placeholder="", min_h=0):
    """多行输入：同上外观（QTextEdit 的 padding 会撑开内容，单独给一份）。"""
    t = _PlainTextEdit()
    if placeholder:
        t.setPlaceholderText(placeholder)
    if min_h:
        t.setMinimumHeight(min_h)
    _bind_font(t, 13)
    t.setStyleSheet(_ED_FIELD_QSS)
    return t


_ED_TICK_PATH = None


def _ed_tick_image(color="#FFFFFF", box=16):
    """勾选框里的白色对勾图片（运行时画一张 png 放临时目录，路径缓存复用）。

    ❗Qt 的坑：只要给 `QCheckBox::indicator` 设了 background/border，Qt 就**不再绘制**
    原生那支对勾 —— 结果是「勾选了却只剩一个实心蓝方块」（2026-11-01 编辑页实拍）。
    必须用 `image:` 自己贴；而 Qt 的 QSS 不支持 data URI，只能落到真实文件。
    """
    global _ED_TICK_PATH
    if _ED_TICK_PATH:
        return _ED_TICK_PATH
    try:
        p = os.path.join(tempfile.gettempdir(), "_solotalk_cb_tick.png").replace("\\", "/")
        pm = QPixmap(box, box)
        pm.fill(Qt.transparent)
        ptr = QPainter(pm)
        ptr.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(color))
        pen.setWidth(2)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        ptr.setPen(pen)
        ptr.drawLine(QPointF(3.5, 8.5), QPointF(6.5, 11.5))
        ptr.drawLine(QPointF(6.5, 11.5), QPointF(12.5, 4.5))
        ptr.end()
        pm.save(p)
        _ED_TICK_PATH = p if os.path.isfile(p) else ""
    except Exception:
        _ED_TICK_PATH = ""
    return _ED_TICK_PATH


def _ed_check(text, checked=False):
    """美化后的复选框（原生 QCheckBox 的方框 + 蓝块观感跟白卡不搭）。"""
    cb = QCheckBox(text)
    cb.setCursor(Qt.PointingHandCursor)
    _bind_font(cb, 13)
    cb.setChecked(checked)
    _tick = _ed_tick_image()
    _tick_qss = f' image:url("{_tick}");' if _tick else ""
    cb.setStyleSheet(
        f"QCheckBox {{ background:transparent; color:{D_SUB}; spacing:7px; }}"
        f"QCheckBox::indicator {{ width:16px; height:16px;"
        f" border:1px solid #C9D6E0; border-radius:4px; background:#FFFFFF; }}"
        f"QCheckBox::indicator:hover {{ border:1px solid {D_ACCENT}; }}"
        f"QCheckBox::indicator:checked {{ background:{D_ACCENT_DEEP};"
        f" border:1px solid {D_ACCENT_DEEP};{_tick_qss} }}"
        f"QCheckBox:disabled {{ color:{D_MUTED}; }}")
    return cb


def _ed_sub_title(text):
    """小节标题：蓝色 ▍ + 加粗文字（与「更多」页同一套）。"""
    lb = QLabel(f"<span style='color:{D_ACCENT_DEEP}'>▍</span>{_esc(text)}")
    lb.setTextFormat(Qt.RichText)
    _bind_font(lb, 13, medium=True)
    lb.setStyleSheet("background:transparent;")
    return lb


def _ed_audio_row(choose_slot=None, clear_slot=None, empty_text="未选择音频",
                  choose_text="选择音频", with_clear=True):
    """「文件名 + 选择音频 + 清除」一行。

    返回 **(行控件, 文件名标签, 选择按钮, 清除按钮)** —— 把按钮也交回去，
    是因为循环里要绑 `i`（`lambda i=i, lb=...` 作为参数传进来的话，
    `lb` 在实参求值时还没赋值 → UnboundLocalError）。
    """
    row = QWidget()
    row.setStyleSheet("background:transparent;")
    h = QHBoxLayout(row)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(8)
    lb = _d_label(empty_text, 12, D_MUTED, wrap=False)
    h.addWidget(lb, 1)
    btn_choose = _ed_mini_btn(choose_text, choose_slot, icon=D_ICON_UPLOAD)
    h.addWidget(btn_choose)
    btn_clear = None
    if with_clear:                      # Part C 不需要「清除」，传 with_clear=False
        btn_clear = _ed_mini_btn("清除", clear_slot)
        h.addWidget(btn_clear)
    return row, lb, btn_choose, btn_clear


class _AspectImageLabel(QLabel):
    """等比显示图片（不拉伸变形）：容器尺寸变化时自动重算缩放。

    编辑器预览和练习页「情景介绍」共用；空图时保持空白，由外层显示占位提示。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._src = QPixmap()
        self.setAlignment(Qt.AlignCenter)
        # ❗QLabel 的 sizeHint 默认等于 pixmap 原始尺寸 —— 不压住的话，
        #   QStackedWidget 会把「情景介绍」整行撑成 640×400（2026-11-07 实拍）。
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

    def sizeHint(self):
        return QSize(160, 100)

    def set_source(self, path):
        self._src = QPixmap(path) if path and os.path.isfile(path) else QPixmap()
        self._apply()

    def is_valid(self):
        return not self._src.isNull()

    def _apply(self):
        if self._src.isNull() or self.width() <= 12 or self.height() <= 12:
            self.setPixmap(QPixmap())
            return
        self.setPixmap(self._src.scaled(
            max(1, self.width() - 12), max(1, self.height() - 12),
            Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._apply()


class _EdImagePicker(QFrame):
    """情景介绍配图：预览 + 「选择图片 / 清除」。

    按钮走全局 `_ed_mini_btn`（32px、白底描边、单色 SVG 图标），
    和「选择音频」「清除」同一套；空态给一句说明，避免右侧看着像坏掉的空白框。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("edImagePicker")
        self._path = None
        self.setFixedWidth(250)
        self.setMinimumHeight(160)
        self.setStyleSheet(
            "#edImagePicker { background:#FFFFFF; border:1px dashed #C9D6E0;"
            " border-radius:10px; }")
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(8)

        self.stack = QStackedWidget()
        self.stack.setStyleSheet("background:transparent;")
        empty = QWidget()
        ev = QVBoxLayout(empty)
        ev.setContentsMargins(0, 0, 0, 0)
        ev.setSpacing(6)
        icon = QLabel()
        icon.setAlignment(Qt.AlignCenter)
        icon.setPixmap(_svg_pixmap(D_ICON_IMAGE, D_MUTED, 26))
        tip = QLabel("可添加情景介绍图片<br>练习时优先显示图片")
        tip.setTextFormat(Qt.RichText)
        tip.setAlignment(Qt.AlignCenter)
        _bind_font(tip, 12)
        tip.setStyleSheet(f"color:{D_SUB}; background:transparent;")
        ev.addStretch(1)
        ev.addWidget(icon)
        ev.addWidget(tip)
        ev.addStretch(1)
        self.image_view = _AspectImageLabel()
        self.image_view.setStyleSheet("background:transparent;")
        self.stack.addWidget(empty)
        self.stack.addWidget(self.image_view)
        v.addWidget(self.stack, 1)

        row = QWidget()
        row.setStyleSheet("background:transparent;")
        rh = QHBoxLayout(row)
        rh.setContentsMargins(0, 0, 0, 0)
        rh.setSpacing(8)
        self.btn_choose = _ed_mini_btn("选择图片", icon=D_ICON_IMAGE)
        self.btn_clear = _ed_mini_btn("清除")
        # ❗clicked 会把 checked(bool) 当位置参数传进来，一律先吞掉
        self.btn_choose.clicked.connect(lambda _c=False: self.choose())
        self.btn_clear.clicked.connect(lambda _c=False: self.clear())
        rh.addWidget(self.btn_choose, 1)
        rh.addWidget(self.btn_clear, 1)
        v.addWidget(row, 0)
        self.set_path(None)

    def showEvent(self, e):
        super().showEvent(e)
        self.image_view._apply()      # 首次显示时 label 才有真实尺寸

    def path(self):
        return self._path

    def set_path(self, path):
        self._path = path or None
        ok = bool(self._path and os.path.isfile(self._path))
        self.image_view.set_source(self._path if ok else None)
        ok = ok and self.image_view.is_valid()
        self.stack.setCurrentIndex(1 if ok else 0)
        self.btn_clear.setEnabled(bool(self._path))
        self.setToolTip(self._path or "")

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择情景介绍图片", "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.gif *.webp)")
        if not path:
            return None
        self.set_path(path)
        return path

    def clear(self):
        self.set_path(None)


class _EdAnswerList(QWidget):
    """一题的多条「标准答案」（2026-11-06）。

    每行右侧两个 32px 方钮（与全局小按钮同款样式）：
      +  在本行下面插入一条新的标准答案；
      -  删除本行（只剩一条时禁用，永远不会变成「没有答案输入框」）。
    第 1 行显示「标准答案」标签，后续行标签留空但占位，保证所有输入框左端对齐。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background:transparent;")
        self._v = QVBoxLayout(self)
        self._v.setContentsMargins(0, 0, 0, 0)
        self._v.setSpacing(8)
        self._rows = []          # [(行控件, 标签, 输入框, +钮, -钮)]
        self._insert(0, "", focus=False)

    def _insert(self, idx, text="", focus=True):
        edit = _ed_line_edit(text, placeholder="标准答案（隐藏，用于批改）")
        plus = _ed_mini_btn("", icon=D_ICON_PLUS, square=True)
        plus.setToolTip("在下面增加一条标准答案")
        minus = _ed_mini_btn("", icon=D_ICON_MINUS, square=True)
        minus.setToolTip("删除这条标准答案")
        field = QWidget()
        field.setStyleSheet("background:transparent;")
        h = QHBoxLayout(field)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        h.addWidget(edit, 1)
        h.addWidget(plus)
        h.addWidget(minus)
        row = _ed_form_row("", field)
        lab = row.findChild(QLabel)
        # ❗clicked 会把 checked(bool) 当位置参数传进来 → 一律先吞掉
        plus.clicked.connect(lambda _c=False, w=row: self._add_below(w))
        minus.clicked.connect(lambda _c=False, w=row: self._remove(w))
        self._v.insertWidget(idx, row)
        self._rows.insert(idx, (row, lab, edit, plus, minus))
        self._sync()
        if focus:
            edit.setFocus()

    def _idx_of(self, w):
        return next((k for k, r in enumerate(self._rows) if r[0] is w), -1)

    def _add_below(self, w):
        k = self._idx_of(w)
        if k >= 0:
            self._insert(k + 1, "")

    def _remove(self, w):
        k = self._idx_of(w)
        if k < 0 or len(self._rows) <= 1:
            return
        row = self._rows[k][0]
        self._v.removeWidget(row)
        row.setParent(None)
        row.deleteLater()
        self._rows.pop(k)
        self._sync()

    def _sync(self):
        n = len(self._rows)
        for k, (_row, lab, _edit, _plus, minus) in enumerate(self._rows):
            if lab is not None:
                lab.setText(f"<span style='color:{D_SUB}'>标准答案</span>" if k == 0 else "")
            minus.setEnabled(n > 1)

    def values(self):
        return [e.text().strip() for _r, _l, e, _p, _m in self._rows]

    def set_values(self, values):
        """刷新题目包时整组重建（老包只有 hidden_answer → 一条）。"""
        for row, *_ in self._rows:
            self._v.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self._rows.clear()
        vals = [str(v) for v in (values or [])] or [""]
        for i, v in enumerate(vals):
            self._insert(i, v, focus=False)


def _ed_scroll(body_layout_widget):
    """把内容塞进一个无边框滚动区（背景透明，跟着页面渐变）。"""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setStyleSheet("QScrollArea{background:transparent;border:none;}"
                         "QScrollArea>QWidget>QWidget{background:transparent;}")
    scroll.viewport().setStyleSheet("background:transparent;")
    scroll.setWidget(body_layout_widget)
    _SmoothScroll(scroll)          # 运行时新建的滚动区要手动挂缓动滚动
    return scroll


class _EdSegBar(QFrame):
    """Part 切换：贴在下方内容面板顶部的「文档标签页」。

    2026-11-06 改：原来是浮在渐变背景上的胶囊底槽，与下方白卡之间还隔了 14px，
    看着像两件不相干的东西；现在改成 QTabWidget 那种「标签长在卡片上」的观感 ——
    方底 + 圆上角，选中标签白底盖住分隔线，与下面的面板连成一体。
    """

    changed = pyqtSignal(int)

    def __init__(self, items, icons=None, parent=None):
        super().__init__(parent)
        self.setObjectName("edTabs")
        self._icons = list(icons) if icons else None
        self._btns = []
        self._idx = -1
        self.setStyleSheet(
            "#edTabs { background:transparent; border:none; }")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 0)
        lay.setSpacing(2)
        for i, text in enumerate(items):
            b = QPushButton(text)
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(32)
            b.setCheckable(True)
            _bind_font(b, 13)
            b.clicked.connect(lambda _c=False, i=i: self._pick(i))
            lay.addWidget(b)
            self._btns.append(b)
        # 分隔线由「每个标签自己的下边框 + 右侧补白的下边框」拼出来：
        # 选中标签的下边框是白色 → 线自然在它下面断开（QTabWidget 那种观感），
        # 比给整个容器画一条 border-bottom（会穿过选中标签）干净。
        rule = QFrame()
        rule.setObjectName("edTabRule")
        rule.setFixedHeight(32)
        rule.setStyleSheet(
            f"#edTabRule{{background:transparent;border:none;"
            f" border-bottom:1px solid {D_BD};}}")
        lay.addWidget(rule, 1)
        self.set_current(0)

    def _pick(self, i):
        if i == self._idx:
            return
        self.set_current(i)
        self.changed.emit(i)

    def set_current(self, i):
        if not (0 <= i < len(self._btns)):
            return
        self._idx = i
        for k, b in enumerate(self._btns):
            on = (k == i)
            b.setChecked(on)
            # 选中标签是白底 → 图标用主色（不能再用白色，会看不见）
            if self._icons and k < len(self._icons) and self._icons[k]:
                try:
                    b.setIcon(QIcon(_svg_pixmap(
                        self._icons[k],
                        D_ACCENT_DEEP if on else "#8A99A8", 15)))
                    b.setIconSize(QSize(15, 15))
                except Exception:
                    pass
            if on:
                b.setStyleSheet(
                    f"QPushButton {{ background:{D_CARD}; border:1px solid {D_BD};"
                    f" border-bottom:1px solid {D_CARD};"
                    f" border-top-left-radius:8px; border-top-right-radius:8px;"
                    f" padding:0 16px; color:{D_ACCENT_DEEP}; font-weight:bold; }}")
            else:
                b.setStyleSheet(
                    f"QPushButton {{ background:#F1F5F8; border:1px solid {D_BD};"
                    f" border-top-left-radius:8px; border-top-right-radius:8px;"
                    f" padding:0 16px; color:{D_SUB}; }}"
                    f"QPushButton:hover {{ background:#FFFFFF; color:{D_ACCENT_DEEP}; }}")


class EditorPage(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main = main_window
        self.pkg = self.main.current_package
        # 上次打开/保存题目包所在目录：保存对话框默认定位到这里，省得每次重新找文件夹
        self._last_dir = ""
        self.setup_ui()

    def setup_ui(self):
        self.setObjectName("edRoot")
        self.setStyleSheet(
            f"#edRoot {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f" stop:0 {D_BG_TOP}, stop:1 {D_BG_BOT}); }}")
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 18)
        root.setSpacing(14)

        # ── 顶部卡片：标题 + 操作按钮 ──
        head = QFrame()
        head.setObjectName("edHead")
        head.setStyleSheet(f"#edHead{{background:{D_CARD};border:1px solid {D_BD};"
                           f"border-radius:14px;}}")
        hv = QVBoxLayout(head)
        hv.setContentsMargins(18, 12, 18, 12)
        hv.setSpacing(9)

        title_row = QHBoxLayout()
        title_row.setSpacing(10)
        title_row.addWidget(_ed_icon(D_ICON_EDIT, 36, 20))
        title_row.addWidget(_d_label("编辑模式", 18, D_TEXT, medium=True, wrap=False))
        title_row.addStretch(1)
        title_row.addWidget(_ed_mini_btn("新建", self.new_package))
        title_row.addWidget(_ed_mini_btn("打开 .solo", self.open_package))
        title_row.addWidget(_ed_primary_btn("保存", self.save_package))
        title_row.addWidget(_ed_mini_btn(
            "返回主页", lambda: self.main.go_to(self.main.home_page)))
        hv.addLayout(title_row)
        hv.addWidget(_d_hline())

        # ── 元信息：名称 / 作者 / 匿名（一行排开，控件压到 30px，别把卡片顶高）──
        self.name_edit = _ed_line_edit(self.pkg.meta.get("name", ""), "题目包名称")
        self.author_edit = _ed_line_edit(self.pkg.meta.get("author", ""), "题目作者（可选匿名）")
        self.anonymous_check = _ed_check("匿名", self.pkg.meta.get("anonymous", False))
        if self.pkg.meta.get("author"):
            self.author_edit.setReadOnly(True)
            self.anonymous_check.setEnabled(False)
        meta = QHBoxLayout()
        meta.setSpacing(14)
        meta.addWidget(_ed_form_row("名称", self.name_edit, label_w=44))
        meta.addWidget(_ed_form_row("作者", self.author_edit, label_w=44), 1)
        meta.addWidget(self.anonymous_check, 0, Qt.AlignVCenter)
        hv.addLayout(meta)
        root.addWidget(head)

        # ── Part 分段 + 内容栈 ──
        self.partA_widget = PartAEditor(self.pkg)
        self.partB_widget = PartBEditor(self.pkg)
        self.partC_widget = PartCEditor(self.pkg)
        self.seg = _EdSegBar(["Part A 模仿朗读", "Part B 角色扮演", "Part C 故事复述"],
                             icons=[D_ICON_MIC, D_ICON_CHAT, D_ICON_DOC])
        self.stack = QStackedWidget()
        for w in (self.partA_widget, self.partB_widget, self.partC_widget):
            self.stack.addWidget(w)
        self.seg.changed.connect(self.stack.setCurrentIndex)
        # ── 标签 + 内容共用一个白色面板：标签贴着面板顶部，中间 0 间隙 ──
        #   原来标签是浮在渐变背景上的胶囊、下面再放一张独立的白卡，中间空 14px；
        #   现在由面板自己画边框/白底，各 Part 编辑器里那层卡片改成透明（plain=True）。
        pane = QFrame()
        pane.setObjectName("edPane")
        pane.setStyleSheet(
            f"#edPane{{background:{D_CARD};border:1px solid {D_BD};border-radius:14px;}}")
        pv = QVBoxLayout(pane)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.setSpacing(0)
        pv.addWidget(self.seg)
        pv.addWidget(self.stack, 1)
        root.addWidget(pane, 1)

    def new_package(self):
        self.main.current_package = SoloPackage()
        self.pkg = self.main.current_package
        self.name_edit.setText("")
        self.author_edit.setText("")
        self.anonymous_check.setChecked(False)
        self.author_edit.setReadOnly(False)
        self.anonymous_check.setEnabled(True)
        self.partA_widget.pkg = self.pkg
        self.partB_widget.pkg = self.pkg
        self.partC_widget.pkg = self.pkg
        self.partA_widget.refresh()
        self.partB_widget.refresh()
        self.partC_widget.refresh()

    def open_package(self, path=None):
        """打开题目包到编辑页；path 由文件关联传入时跳过文件对话框。"""
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "打开题目包", "",
                "全部题目包 (*.solo *.zip);;SoloTalk 题目包 (*.solo);;ZIP 压缩包 (*.zip)")
        if not path:
            return
        try:
            data, temp_dir, base_dir = _open_package_zip(path)
            self.pkg.from_dict(data, base_dir=base_dir)
            self.pkg.meta['temp_dir'] = temp_dir
            self.pkg.meta["package_file"] = os.path.abspath(path)
            self._last_dir = os.path.dirname(os.path.abspath(path))
            self.name_edit.setText(self.pkg.meta.get("name", ""))
            self.author_edit.setText(self.pkg.meta.get("author", ""))
            self.anonymous_check.setChecked(self.pkg.meta.get("anonymous", False))
            if self.pkg.meta.get("author"):
                self.author_edit.setReadOnly(True)
                self.anonymous_check.setEnabled(False)
            else:
                self.author_edit.setReadOnly(False)
                self.anonymous_check.setEnabled(True)
            self.partA_widget.refresh()
            self.partB_widget.refresh()
            self.partC_widget.refresh()
        except Exception as e:
            FluentMessageDialog(self, "打开失败", str(e), icon=D_ICON_WARN,
                                buttons=(("知道了", "primary", "ok"),)).exec_()

    def _default_dir(self):
        # 没打开/保存过任何包时用「文档」；之后一直沿用用户自己选的文件夹
        if self._last_dir and os.path.isdir(self._last_dir):
            return self._last_dir
        docs = os.path.join(os.path.expanduser("~"), "Documents")
        return docs if os.path.isdir(docs) else os.path.expanduser("~")

    @staticmethod
    def _safe_filename(text):
        """把编辑页「名称」转成可当文件名的文本（Windows 非法字符 / 保留设备名 / 长度）。"""
        name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", (text or "").strip())
        name = name.strip(" .") or "Untitled"
        _reserved = {"CON", "PRN", "AUX", "NUL"} | {
            f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)}
        if name.split(".")[0].upper() in _reserved:
            name = "_" + name
        return name[:100]

    def save_package(self):
        # ❗保存对话框自动填文件名 = 编辑页「名称」+ .solo，目录沿用上次打开/保存的文件夹；
        #   用户仍可在对话框里改名、换目录，想另存照样另存。
        suggested = os.path.abspath(os.path.join(
            self._default_dir(), self._safe_filename(self.name_edit.text()) + ".solo"))
        # ❗保存类型分两条、.solo 在前：第一条决定"用户没写扩展名时自动补的后缀" → 默认存 .solo
        path, sel_filter = QFileDialog.getSaveFileName(
            self, "保存题目包", suggested,
            "SoloTalk 题目包 (*.solo);;ZIP 压缩包 (*.zip)")
        if not path:
            return
        # 选 ZIP 时原生对话框可能在默认名后面再叠一个 .zip，这里统一收口成单个后缀
        _low = path.lower()
        if sel_filter.startswith("ZIP"):
            if _low.endswith(".solo.zip"):
                path = path[:-9] + ".zip"
            elif _low.endswith(".solo"):
                path = path[:-5] + ".zip"
        self.pkg.meta["name"] = self.name_edit.text() or "Untitled"
        self.pkg.meta["author"] = self.author_edit.text() if not self.anonymous_check.isChecked() else "匿名"
        self.pkg.meta["anonymous"] = self.anonymous_check.isChecked()
        self.partA_widget.save_to_pkg()
        self.partB_widget.save_to_pkg()
        self.partC_widget.save_to_pkg()
        try:
            with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as zf:
                zf.writestr('data.json', json.dumps(self.pkg.to_dict(), indent=2))
                if self.pkg.partA_video_path and os.path.exists(self.pkg.partA_video_path):
                    zf.write(self.pkg.partA_video_path, os.path.basename(self.pkg.partA_video_path))
                # 情景介绍图片：固定归档名，和 to_dict() 里的 situation_image 对齐
                _si = self.pkg.partB_situation_image
                if _si and os.path.exists(_si):
                    zf.write(_si, _situation_image_arcname(_si))
                # 收集 Part B/C 引用的音频（Part C 仅“上传音频”模式；Part B 9 处均可选），去重后写入
                audio_files, seen = [], set()
                def _add_audio(p):
                    if p and os.path.exists(p) and p not in seen:
                        seen.add(p)
                        audio_files.append(p)
                if self.pkg.partC_source_type == "audio":
                    _add_audio(self.pkg.partC_audio_path)
                _add_audio(self.pkg.partB_listening_audio)
                for q in self.pkg.partB_three_questions:
                    _add_audio(q.get("en_audio"))
                for a in self.pkg.partB_five_answers:
                    _add_audio(a.get("q_audio"))
                for ap in audio_files:
                    zf.write(ap, os.path.basename(ap))
            self._last_dir = os.path.dirname(os.path.abspath(path))
            FluentMessageDialog(
                self, "保存成功", f"题目包已保存至：{path}",
                icon=D_ICON_OK, icon_color="#4CAF50",
                buttons=(("知道了", "primary", "ok"),)).exec_()
        except Exception as e:
            FluentMessageDialog(self, "保存失败", str(e), icon=D_ICON_WARN,
                                buttons=(("知道了", "primary", "ok"),)).exec_()

class PartAEditor(QWidget):
    def __init__(self, pkg):
        super().__init__()
        self.pkg = pkg
        self.setup_ui()

    def setup_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        body = QWidget()
        body.setStyleSheet("background:transparent;")
        v = QVBoxLayout(body)
        v.setContentsMargins(18, 16, 18, 18)   # 面板内边距（标签下面还有 18px 呼吸）
        v.setSpacing(14)

        card, cv = _d_card("Part A · 视频与原文", D_ICON_MIC, plain=True)
        v_row, self.video_label, _v_btn, _v_clear = _ed_audio_row(
            choose_slot=self.upload_video, clear_slot=self.clear_video,
            empty_text="未选择视频", choose_text="选择视频")
        self.video_label.setText(
            os.path.basename(self.pkg.partA_video_path)
            if self.pkg.partA_video_path else "未选择视频")
        cv.addWidget(_ed_form_row("视频文件", v_row))
        self.hidden_edit = _ed_text_edit("输入 Part A 朗读原文（学生默读时可见）", min_h=140)
        cv.addWidget(_ed_form_row("原文文本", self.hidden_edit, top=True))
        # ❗这份文本并不隐藏：练习页「阅读文本」(60秒默读) 与「听录音」两步都会显示给学生，
        #   同时也是考后批改 levenshtein_wer 的参考文本、历史详情页「Part A 原文」的数据源。
        cv.addWidget(_d_label("原文会在「阅读文本」和「听录音」两步显示给学生，"
                              "并作为考后批改的评分依据，请勿留空。",
                              12, D_MUTED, wrap=True))
        v.addWidget(card)
        v.addStretch(1)

        outer.addWidget(_ed_scroll(body))

    def upload_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "", "视频文件 (*.mp4 *.avi *.mkv *.mov)")
        if path:
            self.pkg.partA_video_path = path
            self.video_label.setText(os.path.basename(path))

    def clear_video(self):
        self.pkg.partA_video_path = None
        self.video_label.setText("未选择视频")

    def save_to_pkg(self):
        self.pkg.partA_hidden_text = self.hidden_edit.toPlainText()

    def refresh(self):
        if self.pkg.partA_video_path:
            self.video_label.setText(os.path.basename(self.pkg.partA_video_path))
        else:
            self.video_label.setText("未选择视频")
        self.hidden_edit.setPlainText(self.pkg.partA_hidden_text)

class PartBEditor(QWidget):
    def __init__(self, pkg):
        super().__init__()
        self.pkg = pkg
        self._listening_audio_path = None
        self._listening_audio_label = None
        self._three_audio = []       # 每问"英文机答"的可选音频（绝对路径或 None）
        self._three_audio_labels = []
        self._five_audio = []        # 每答"英文问题"的可选音频
        self._five_audio_labels = []
        self.setup_ui()

    def _make_audio_row(self):
        """生成一行「文件名 + 选择音频 + 清除」，返回 (layout, label, btn_choose, btn_clear)。"""
        label = QLabel("未选择音频")
        label.setStyleSheet("color:#666;")
        btn_choose = QPushButton("选择音频")
        btn_clear = QPushButton("清除")
        row = QHBoxLayout()
        row.addWidget(label)
        row.addWidget(btn_choose)
        row.addWidget(btn_clear)
        return row, label, btn_choose, btn_clear

    def _choose_audio(self, label):
        path, _ = QFileDialog.getOpenFileName(self, "选择音频", "", "音频文件 (*.wav *.mp3 *.ogg *.m4a)")
        if path:
            label.setText(os.path.basename(path))
        return path

    def _clear_audio(self, label):
        label.setText("未选择音频")
        return None

    def setup_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        body = QWidget()
        body.setStyleSheet("background:transparent;")
        v = QVBoxLayout(body)
        v.setContentsMargins(18, 16, 18, 18)
        v.setSpacing(14)

        # ── 卡片 1：情景与听力 ──
        card1, c1 = _d_card("情景与听力", D_ICON_PKG)
        self.situation_edit = _ed_text_edit("情景介绍（学生自读）", min_h=84)
        # 右侧配图区：和左边文字框并排，宽 250px；保存进题目包后练习时优先显示图片
        self.situation_picker = _EdImagePicker()
        situation_field = QWidget()
        situation_field.setStyleSheet("background:transparent;")
        sh = QHBoxLayout(situation_field)
        sh.setContentsMargins(0, 0, 0, 0)
        sh.setSpacing(12)
        sh.addWidget(self.situation_edit, 1)
        sh.addWidget(self.situation_picker, 0)
        c1.addWidget(_ed_form_row("情景介绍", situation_field, top=True))
        c1.addWidget(_d_label(
            "可给情景介绍配一张图片：保存进题目包后，练习时优先展示图片；不添加则显示左侧文字。",
            12, D_MUTED, wrap=True))
        self.listen_edit = _ed_text_edit("三问前听力文本（电脑 TTS 朗读，也可上传音频）", min_h=84)
        c1.addWidget(_ed_form_row("听力文本", self.listen_edit, top=True))
        l_row, self._listening_audio_label, l_btn, l_clear = _ed_audio_row()
        l_btn.clicked.connect(
            lambda: self._set_listening_audio(self._choose_audio(self._listening_audio_label)))
        l_clear.clicked.connect(
            lambda: self._clear_listening_audio(self._clear_audio(self._listening_audio_label)))
        c1.addWidget(_ed_form_row("听力音频", l_row))
        c1.addWidget(_d_label("不上传音频时，听力文本由电脑 TTS 朗读。", 12, D_MUTED, wrap=True))
        v.addWidget(card1)

        # ── 卡片 2：三问 ──
        card2, c2 = _d_card("三问设置（学生提问，每题 2 分）", D_ICON_MIC)
        self.three_widgets = []
        self._three_audio = []
        self._three_audio_labels = []
        for i in range(3):
            c2.addWidget(_ed_sub_title(f"问题 {i + 1}"))
            cn = _ed_line_edit(placeholder="中文提示")
            en = _ed_line_edit(placeholder="英文机答 (TTS)")
            ans = _EdAnswerList()
            c2.addWidget(_ed_form_row("中文提示", cn))
            c2.addWidget(_ed_form_row("英文机答", en))
            a_row, a_label, a_btn, a_clear = _ed_audio_row()
            a_btn.clicked.connect(
                lambda _c=False, i=i, lb=a_label: self._set_three_audio(i, self._choose_audio(lb)))
            a_clear.clicked.connect(
                lambda _c=False, i=i, lb=a_label: self._clear_three_audio(i, self._clear_audio(lb)))
            c2.addWidget(_ed_form_row("机答音频", a_row))
            c2.addWidget(ans)
            c2.addWidget(_d_hline())
            self.three_widgets.append((cn, en, ans))
            self._three_audio.append(None)
            self._three_audio_labels.append(a_label)
        v.addWidget(card2)

        # ── 卡片 3：五答 ──
        card3, c3 = _d_card("五答设置（学生回答，每题 2 分）", D_ICON_MIC)
        self.five_widgets = []
        self._five_audio = []
        self._five_audio_labels = []
        for i in range(5):
            c3.addWidget(_ed_sub_title(f"回答 {i + 1}"))
            q = _ed_line_edit(placeholder="英文问题 (TTS)")
            ans = _EdAnswerList()
            c3.addWidget(_ed_form_row("英文问题", q))
            a_row, a_label, a_btn, a_clear = _ed_audio_row()
            a_btn.clicked.connect(
                lambda _c=False, i=i, lb=a_label: self._set_five_audio(i, self._choose_audio(lb)))
            a_clear.clicked.connect(
                lambda _c=False, i=i, lb=a_label: self._clear_five_audio(i, self._clear_audio(lb)))
            c3.addWidget(_ed_form_row("问题音频", a_row))
            c3.addWidget(ans)
            c3.addWidget(_d_hline())
            self.five_widgets.append((q, ans))
            self._five_audio.append(None)
            self._five_audio_labels.append(a_label)
        v.addWidget(card3)

        v.addStretch(1)
        outer.addWidget(_ed_scroll(body))

    # ---- 音频存取（绝对路径保存在内存，序列化时转 basename）----
    def _set_listening_audio(self, path):
        self._listening_audio_path = path

    def _clear_listening_audio(self, _):
        self._listening_audio_path = None

    def _set_three_audio(self, i, path):
        self._three_audio[i] = path

    def _clear_three_audio(self, i, _):
        self._three_audio[i] = None

    def _set_five_audio(self, i, path):
        self._five_audio[i] = path

    def _clear_five_audio(self, i, _):
        self._five_audio[i] = None

    @staticmethod
    def _refs_field(ans):
        """多条标准答案落盘：hidden_answer 仍写第 1 条（兼容旧版），
        超过 1 条时额外写 hidden_answers 列表；空行不保存。"""
        refs = [s for s in ans.values() if s]
        d = {"hidden_answer": refs[0] if refs else ""}
        if len(refs) > 1:
            d["hidden_answers"] = refs
        return d

    def save_to_pkg(self):
        self.pkg.partB_situation = self.situation_edit.toPlainText()
        self.pkg.partB_situation_image = self.situation_picker.path()
        self.pkg.partB_listening_text = self.listen_edit.toPlainText()
        self.pkg.partB_listening_audio = self._listening_audio_path
        self.pkg.partB_three_questions = []
        for i, (cn, en, ans) in enumerate(self.three_widgets):
            self.pkg.partB_three_questions.append({
                **self._refs_field(ans),
                "cn_prompt": cn.text(), "en_answer": en.text(),
                "en_audio": self._three_audio[i]
            })
        self.pkg.partB_five_answers = []
        for i, (q, ans) in enumerate(self.five_widgets):
            self.pkg.partB_five_answers.append({
                **self._refs_field(ans),
                "en_question": q.text(),
                "q_audio": self._five_audio[i]
            })

    def refresh(self):
        self.situation_edit.setPlainText(self.pkg.partB_situation)
        self.situation_picker.set_path(self.pkg.partB_situation_image)
        self.listen_edit.setPlainText(self.pkg.partB_listening_text)
        self._listening_audio_path = self.pkg.partB_listening_audio
        self._listening_audio_label.setText(os.path.basename(self.pkg.partB_listening_audio)
                                            if self.pkg.partB_listening_audio else "未选择音频")
        for i, (cn, en, ans) in enumerate(self.three_widgets):
            if i < len(self.pkg.partB_three_questions):
                q = self.pkg.partB_three_questions[i]
                cn.setText(q.get("cn_prompt", "")); en.setText(q.get("en_answer", ""))
                ans.set_values(_answer_refs(q))
                self._three_audio[i] = q.get("en_audio")
            else:
                cn.setText(""); en.setText(""); ans.set_values([])
                self._three_audio[i] = None
            self._three_audio_labels[i].setText(os.path.basename(self._three_audio[i]) if self._three_audio[i] else "未选择音频")
        for i, (q, ans) in enumerate(self.five_widgets):
            if i < len(self.pkg.partB_five_answers):
                a = self.pkg.partB_five_answers[i]
                q.setText(a.get("en_question", ""))
                ans.set_values(_answer_refs(a))
                self._five_audio[i] = a.get("q_audio")
            else:
                q.setText(""); ans.set_values([])
                self._five_audio[i] = None
            self._five_audio_labels[i].setText(os.path.basename(self._five_audio[i]) if self._five_audio[i] else "未选择音频")

class PartCEditor(QWidget):
    def __init__(self, pkg):
        super().__init__()
        self.pkg = pkg
        self.setup_ui()

    def setup_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        body = QWidget()
        body.setStyleSheet("background:transparent;")
        v = QVBoxLayout(body)
        v.setContentsMargins(18, 16, 18, 18)
        v.setSpacing(14)

        card, cv = _d_card("Part C · 故事复述", D_ICON_DOC, plain=True)
        self.summary_edit = _ed_text_edit("故事梗概（学生可见的提示）", min_h=90)
        cv.addWidget(_ed_form_row("故事梗概", self.summary_edit, top=True))
        self.keywords_edit = _ed_line_edit(placeholder="关键词提示（逗号分隔）")
        cv.addWidget(_ed_form_row("关键词", self.keywords_edit))

        # 音频来源：FluentSelect（白底圆角 + 干净菜单，比原生 QComboBox 观感统一）
        self.source_sel = FluentSelect(min_width=180, height=34)
        self.source_sel.addItem("电脑 TTS 朗读", "tts")
        self.source_sel.addItem("上传音频文件", "audio")
        # 默认跟 pkg 走（新建包 = audio，见 SoloPackage.__init__）；refresh() 也会再同步一次
        self.source_sel.setCurrentIndex(
            1 if self.pkg.partC_source_type == "audio" else 0)
        self.source_sel.changed.connect(lambda _d=None: self.toggle_source())
        cv.addWidget(_ed_form_row("音频来源", self.source_sel))

        self.tts_edit = _ed_text_edit(min_h=150)
        self.tts_label = _d_label("故事全文", 13, D_SUB, wrap=False)
        cv.addWidget(_ed_form_row("故事全文", self.tts_edit, top=True))

        a_row, self.audio_label, a_btn, _ = _ed_audio_row(with_clear=False)
        a_btn.clicked.connect(self.upload_audio)
        # ❗隐藏时要整行一起藏（含左侧「音频文件」标签）：只藏右侧控件会在
        #   「电脑 TTS 朗读」模式下剩一个孤零零的标签挂在故事全文下面。
        self.audio_row = _ed_form_row("音频文件", a_row)
        cv.addWidget(self.audio_row)

        self.key_points_edit = _ed_text_edit("答案要点（隐藏，用于批改）", min_h=110)
        cv.addWidget(_ed_form_row("答案要点", self.key_points_edit, top=True))
        v.addWidget(card)
        v.addStretch(1)

        outer.addWidget(_ed_scroll(body))
        self.toggle_source()

    def toggle_source(self):
        is_tts = self.source_sel.currentData() == "tts"
        self.audio_row.setVisible(not is_tts)
        # TTS 模式：故事全文必填；上传音频模式：故事全文选填（仅参考）
        if is_tts:
            self.tts_edit.setPlaceholderText("输入故事全文，电脑 TTS 朗读")
        else:
            self.tts_edit.setPlaceholderText("故事全文（选填，仅作参考，不用于播放）")

    def upload_audio(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择音频", "", "音频文件 (*.wav *.mp3 *.ogg)")
        if path:
            self.pkg.partC_audio_path = path
            self.audio_label.setText(os.path.basename(path))

    def save_to_pkg(self):
        self.pkg.partC_summary = self.summary_edit.toPlainText()
        self.pkg.partC_keywords = self.keywords_edit.text()
        self.pkg.partC_source_type = "tts" if self.source_sel.currentData() == "tts" else "audio"
        self.pkg.partC_tts_text = self.tts_edit.toPlainText()
        self.pkg.partC_key_points = self.key_points_edit.toPlainText()

    def refresh(self):
        self.summary_edit.setPlainText(self.pkg.partC_summary)
        self.keywords_edit.setText(self.pkg.partC_keywords)
        # ⚠️ 本项目的 FluentSelect 没有 setCurrentData，只能按 index 设（0=TTS / 1=音频）
        self.source_sel.setCurrentIndex(
            1 if self.pkg.partC_source_type == "audio" else 0)
        if self.pkg.partC_audio_path:
            self.audio_label.setText(os.path.basename(self.pkg.partC_audio_path))
        else:
            self.audio_label.setText("未选择音频")
        self.tts_edit.setPlainText(self.pkg.partC_tts_text)
        self.key_points_edit.setPlainText(self.pkg.partC_key_points)
        self.toggle_source()

# =============================================================================
# mpv 播放后端（2026-10-11 起；已彻底移除 python-vlc，不再加载 libvlc.dll）
# =============================================================================
# 【为什么换】
#   VLC 用 set_hwnd 嵌入 Qt 时，vout 线程会对 GUI 线程做**同步 SendMessage**；
#   而 GUI 线程可能正堵在 stop() 里等 vout 收尾 → 互锁 → 窗口「未响应」（1080p 必现）。
#   mpv(libmpv) 的 API 全部异步 + 线程安全，实例常驻复用（不像 VLC 每次播放重建 vout），
#   实测：loadfile 0.1~0.3ms、stop 0.1ms、实例创建 ~10ms、terminate ~5~50ms，
#   且「播完→立刻切页」主线程耗时 0.69ms（VLC 此处会卡死）。
#
# 【怎么接】
#   播放层对外仍是"类 VLC 的播放器对象"（历史沿用的方法名：set_media / play / stop /
#   set_hwnd / audio_set_volume / set_pause / get_state / event_manager().event_attach），
#   底层全部换成 mpv：
#       _MpvInstance   （原 vlc.Instance）
#       _MpvMedia      （原 vlc.Media，支持 add_option / parse_with_options / get_duration）
#       _MpvPlayer     （原 vlc.MediaPlayer，内部只发 mpv 的异步命令）
#   对外方法名保留是为了让上层调用点（起播/停止/音量/事件）不用大改；
#   常量枚举改用下面的 MPVC，彻底不再 import python-vlc。
#
# 【实测踩过的坑（务必保留这些处理）】
#   1. libmpv-2.dll 必须在 `import mpv` **之前**能被找到：mpv.py 在导入时就用
#      ctypes.util.find_library 找 dll（找不到直接抛 OSError）→ 先 add_dll_directory + 改 PATH。
#   2. 目录**不能**叫 mpv（会遮蔽 `import mpv` 模块）→ 用 mpv_dll。
#   3. 播完检测：用 `keep_open=always` + observe_property('eof-reached')。
#      （keep_open=no 时自然播完会发 `end-file` reason=EOF，但每次 loadfile 都会
#        销毁重建视频子窗口，高频切换下会偶发原生崩溃；stop/换文件只发 reason=2(ABORTED)，
#        绝不能被当成"播完"。）
#   4. 退出收尾：`terminate()` 后必须把引用置 None；保留引用会让进程卡住不退出。
#      （循环属性 loop-file 一律不要用，实测会卡住/段错误。）
#   5. mpv 会自己在我们给的 HWND 里建一个 class='mpv' 的子窗口（与 VLC 同构），
#      尺寸自动跟随父窗口缩放，无需手工同步。
mpv = None
MPV_AVAILABLE = False
_MPV_DLL_DIR = None


class MPVC:
    """mpv 后端使用的常量枚举（取代原 vlc.State / vlc.EventType / vlc.MediaParseFlag）。

    值本身无意义，只用于身份比较与事件分类，见 _MpvPlayer.get_state() /
    _MpvEventManager.event_attach()。
    """
    # 播放器状态
    PLAYING = "playing"
    PAUSED = "paused"
    STOPPED = "stopped"
    # 事件类型（注册回调时用）
    EVT_PLAYING = "evt-playing"
    EVT_ENDED = "evt-ended"
    # 媒体解析标志（_MpvMedia.parse_with_options 不使用，占位兼容）
    PARSE_LOCAL = 0


def _init_mpv_backend():
    """定位 libmpv-2.dll 并导入 python-mpv（顺序不能颠倒）。"""
    global mpv, MPV_AVAILABLE, _MPV_DLL_DIR, _MPV_LOAD_ERROR
    _MPV_LOAD_ERROR = None
    MPV_AVAILABLE = False       # 刷新时先复位，别沿用上一次探测成功的结果
    # 候选目录含「模型存放根目录」（可被用户在「模型检查」里改），见 _mpv_search_dirs()
    # ❗走 _find_mpv_dll() 而不是自己遍历：那份会顺手跳过「CPU 跑不了的 v2/v3 dll」
    dll, _MPV_DLL_DIR = _find_mpv_dll()
    if not dll:
        _MPV_DLL_DIR = None
        _MPV_LOAD_ERROR = {
            "kind": "missing", "code": None, "title": "未找到 libmpv-2.dll",
            "hint": "已搜索 mpv_dll / mpv 子目录，没有找到可用的 libmpv-2.dll。",
            "advice": "到「更多 → 模型检查」重新下载 mpv 组件。",
            "dll": "", "text": "",
        }
        print("[MPV] 未找到 libmpv-2.dll（已搜索 mpv_dll/ 与 mpv/ 子目录）→ 播放后端不可用")
        return
    # ❗必须在 import mpv 之前把 Vulkan loader 放到 dll 同目录：python-mpv 用
    #   LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR，只搜 exe 目录 / System32 / dll 同目录。
    _ensure_vulkan_loader(_MPV_DLL_DIR)
    if sys.platform == "win32":
        try:
            os.add_dll_directory(_MPV_DLL_DIR)
        except Exception:
            pass
        os.environ["PATH"] = _MPV_DLL_DIR + os.pathsep + os.environ.get("PATH", "")
    try:
        import mpv as _mpv_mod
        mpv = _mpv_mod
        MPV_AVAILABLE = True
        # ⚠️ 抑制 python-mpv 的 __del__（它会调 mpv_terminate_destroy）。
        #    实测：在进程退出阶段（解释器/Qt 收尾时）调用 terminate 会偶发原生崩溃
        #    0xC0000005；而不 terminate、让实例随进程一起消失则干净退出。
        #    SoloTalk 里 mpv 实例是**整程序一个**（练习页只创建一次），不存在反复创建，
        #    因此这个"泄漏"是有意为之、只影响退出那一瞬。
        try:
            _mpv_mod.MPV.__del__ = lambda self: None
        except Exception:
            pass
        print(f"[MPV] libmpv 就绪: {_MPV_DLL_DIR}")
    except Exception as _e:
        # ❗旧文案「找不到 libmpv」是误导：日志能写到这里就说明**文件找到了**，
        #   是 Windows 加载环节失败。python-mpv 把 ctypes.CDLL 的原始 OSError 挂在
        #   __cause__ 上，winerror 才是定位依据（126 缺依赖 / 127 缺接口 / 5 被拦截）。
        _code = _mpv_winerror(_e)
        _title, _hint, _advice = _MPV_WINERR.get(
            _code,
            ("未知原因", "libmpv-2.dll 存在但 Windows 拒绝加载，具体异常见诊断日志。",
             "到「更多 → 模型检查」重新下载一次 mpv 组件，并把诊断日志发给开发者。"))
        _MPV_LOAD_ERROR = {
            "kind": "load", "code": _code, "title": _title,
            "hint": _hint, "advice": _advice, "dll": dll, "text": str(_e),
        }
        print(f"[MPV] python-mpv 导入失败 → 播放后端不可用：{_e}")
        print(f"[MPV] Windows 错误码 = {_code}（{_title}）  dll = {dll}")
        print(f"[MPV] 原因：{_hint}")
        print(f"[MPV] 建议：{_advice}")
        print(f"[MPV] 底层异常：{getattr(_e, '__cause__', None) or _e}")
        _vk = os.path.join(_MPV_DLL_DIR or "", _VULKAN_LOADER_NAME)
        print(f"[MPV] 依赖检查：{_VULKAN_LOADER_NAME} "
              f"{'已就位' if os.path.isfile(_vk) else '缺失 → 需随包补件或安装显卡驱动'}"
              f"（{_vk}）")
        if not _cpu_supports_avx2():
            print("[MPV] 补充：本机 CPU 不支持 AVX2；若另见 0xC000001D 进程崩溃，"
                  "才是 CPU 指令集问题，请确认只使用通用版 mpv-dev-x86_64-*.7z")


# 最慢的一段（libmpv-2.dll 加载，机械盘上约 3s）：先把状态刷出来再加载
_boot_tick("正在加载播放组件…")
_init_mpv_backend()


class _MpvMedia:
    """模拟 vlc.Media 的最小接口（SoloTalk 只用到这三个方法）。"""

    def __init__(self, path_or_mrl):
        self.path = path_or_mrl
        self.duration_ms = -1
        self._parsed = False

    def add_option(self, opt):
        # ":avcodec-hw=none" —— mpv 侧已全局 hwdec=no，无需要处理（硬解同样是卡顿诱因）
        return 0

    def parse_with_options(self, flags=0, timeout_ms=5000):
        # 只发一条异步 loadfile（不阻塞、不建线程，见下方探测小节的说明）；
        # 时长由 _check_video_duration 每 200ms 轮询 get_duration() 时顺手读出。
        self._parsed = True
        _mpv_probe_duration_async(self.path, self)
        return 0

    def get_duration(self):
        if self.duration_ms <= 0 and self._parsed:
            _mpv_probe_read(self)
        return self.duration_ms


# ---------- 时长探测（独立无窗口实例，专门用于拿视频时长） ----------
# ⚠️ 这里**不用线程、不做阻塞等待**：
#   实测「后台线程里 loadfile + wait_for_property」在探测第二份文件时会崩（0xC0000005）。
#   改成：请求时只发一条**异步** loadfile；随后由调用方（app 的 200ms 轮询）调
#   get_duration() 时顺手读一次 mpv 的 duration 属性（mpv_get_property，极快）。
_mpv_probe_lk = threading.Lock()
_mpv_probe_player = None
_mpv_probe_path = None


def _mpv_probe_get_player():
    global _mpv_probe_player
    with _mpv_probe_lk:
        if _mpv_probe_player is None and MPV_AVAILABLE:
            try:
                _mpv_probe_player = mpv.MPV(
                    vo="null", ao="null", idle=True, config=False,
                    input_default_bindings=False, input_vo_keyboard=False,
                    audio_display="no", terminal="no", really_quiet="yes",
                )
                print("[MPV] 时长探测实例已就绪（无窗口/无声音）")
            except Exception as e:
                print(f"[MPV] 探测实例创建失败: {e}")
                _mpv_probe_player = None
        return _mpv_probe_player


def _mpv_probe_duration_async(path, media):
    """请求探测：只发一条异步 loadfile，不阻塞、不建线程。"""
    global _mpv_probe_path
    if not MPV_AVAILABLE:
        return
    p = _mpv_probe_get_player()
    if p is None:
        return
    _mpv_probe_path = path
    try:
        with _mpv_probe_lk:
            p.command_async("loadfile", path, "replace")
    except Exception:
        pass


def _mpv_probe_read(media):
    """（主线程）顺手读一次探测实例的 duration 属性；拿到就缓存到 media 上。"""
    if not MPV_AVAILABLE:
        return
    p = _mpv_probe_player
    if p is None or _mpv_probe_path != getattr(media, "path", None):
        return
    try:
        with _mpv_probe_lk:
            # 必须确认 mpv 真的已经切到这份文件，否则会读到**上一份**的时长
            try:
                if p.path != media.path:
                    return
            except Exception:
                return
            dur = p.duration
        if dur and float(dur) > 0:
            media.duration_ms = int(float(dur) * 1000)
    except Exception:
        pass


class _MpvEventManager:
    """事件注册（对应原 vlc.EventManager，SoloTalk 只用到 event_attach）。"""

    def __init__(self, player):
        self._player = player

    def event_attach(self, evt_type, cb, *args, **kwargs):
        try:
            if evt_type == MPVC.EVT_ENDED:
                self._player.on_ended = cb
            else:
                self._player.on_playing = cb
        except Exception:
            self._player.on_playing = cb
        return True


class _MpvPlayer:
    """模拟 vlc.MediaPlayer 的最小接口。

    ⚠️ 所有方法都只做非阻塞操作：libmpv 的 command / loadfile / property 都异步且
    线程安全，所以**任何线程**调用都不会像 VLC 那样持播放器锁去等 vout。
    """

    def __init__(self, inst):
        self._inst = inst
        self._mpv = None
        self._media = None
        self._wid = inst.video_hwnd
        self._applied_wid = None
        self._volume = 100
        self._paused = False
        self._state = "stopped"
        self._ended_fired = True
        self.on_playing = None
        self.on_ended = None
        self._evt = _MpvEventManager(self)
        # ⚠️ 所有对 libmpv 句柄的调用都必须串行（可重入锁）。
        #    实测：把「停 + 切媒体」在同一个事件循环回合里连发 12 次（约 24 个后台线程
        #    同时打同一个句柄）会触发**原生段错误 0xC0000005**；加锁串行后即消失。
        #    正常点击不会这么密集，但用户狂点「跳过/上一步」时线程会堆叠，所以必须加。
        self._lk = threading.RLock()

    # ---------------- 内部 ----------------
    def event_manager(self):
        return self._evt

    def prewarm(self):
        """提前把 mpv 实例建好（主线程调用，避免首次播放时在后台线程里建窗口）。"""
        return self._ensure()

    def _ensure(self):
        with self._lk:
            if self._mpv is not None or not MPV_AVAILABLE:
                return self._mpv
            _vo = os.environ.get("SOLOTALK_MPV_VO", "gpu")
            opts = dict(
                vo=_vo,                   # D3D11 输出（Windows 默认走 gpu→d3d11）
                hwdec="no",               # 禁硬解：对齐 VLC 铁律，硬解是嵌入窗口卡死诱因
                # ⚠️ keep_open=always：文件播完**不关闭**，视频窗口只在首次播放时建一次。
                #    实测 keep_open=no 时每次 loadfile 都会销毁/重建视频子窗口，
                #    高频切换（狂点跳过）下会偶发原生崩溃 0xC0000005；
                #    代价是播完不发 end-file 事件 → 播完改用 observe_property('eof-reached') 判定。
                keep_open="always",
                idle=True,                # 实例常驻复用（"秒切"的关键）
                config=False,             # 不读用户 mpv.conf，行为确定
                input_default_bindings=False,   # 不接管鼠标/键盘
                input_vo_keyboard=False,
                osc=False,                # 不画进度条控件（避免它接管鼠标）
                cursor_autohide="no",
                osd_level=0,
                volume=int(self._volume),
                terminal="no",
                really_quiet="yes",
                # force_window=yes：即使播纯音频也让**视频输出窗口常驻**。
                # ⚠️ 2026-10-17 起默认改为 yes：实测"音频→视频"切换时 mpv 会销毁再重建
                #    视频输出窗口，重建期间会停在 pause 状态（真机表现为 Part A 录音时视频定格），
                #    且这套销毁/重建还是高频切换下原生崩溃的诱因之一。
                #    需要旧行为可设环境变量 SOLOTALK_MPV_FORCEWIN=no 关掉。
                force_window="no" if os.environ.get("SOLOTALK_MPV_FORCEWIN", "").lower()
                in ("0", "no", "false", "off") else "yes",
            )
            if self._wid and _vo != "null":
                # 必须给嵌入句柄：不给的话 mpv 播视频会自己开一个**独立顶层窗口**
                opts["wid"] = int(self._wid)
            t0 = time.time()
            self._mpv = mpv.MPV(**opts)
            # 非 16:9 素材仍会 letterbox：把 mpv 的填充色也改成浅色，双保险
            # 保证任何留白都不是黑框。老版本 libmpv 可能没有该选项，静默跳过，
            # 绝不能因为纯视觉设置影响播放器启动。
            try:
                self._mpv["background-color"] = "#FBFDFF"
            except Exception:
                pass
            self._applied_wid = self._wid
            self._mpv.event_callback("file-loaded")(self._on_file_loaded)
            self._mpv.event_callback("end-file")(self._on_end_file)
            self._mpv.observe_property("eof-reached", self._on_eof_reached)
            print(f"[MPV] 实例就绪 {1000 * (time.time() - t0):.0f}ms wid={self._wid}")
            return self._mpv

    # ---------------- mpv 事件（跑在 python-mpv 事件线程） ----------------
    # ⚠️ 这里绝对不能碰 Qt 对象，只能触发已被转成 pyqtSignal 的回调（与 VLC 回调同一条铁律）
    def _on_file_loaded(self, event):
        self._ended_fired = False
        self._state = "playing"
        cb = self.on_playing
        if cb:
            try:
                cb(None)
            except Exception:
                pass

    def _on_end_file(self, event):
        try:
            reason = getattr(event.data, "reason", -1)
        except Exception:
            reason = -1
        self._state = "stopped"
        if reason != 0:
            # 0 = EOF（自然播完）；2 = ABORTED（stop / 换文件）→ 绝不能当成"播完"
            return
        self._fire_ended()

    def _on_eof_reached(self, name, value):
        """（python-mpv 事件线程）keep_open=always 时靠这个判定"播完"。

        实测：keep_open=always 下自然播完**不发** end-file 事件，但 eof-reached 会翻成 True；
        而 stop / 换文件只会把它变回 None/False，不会误触发。
        """
        if not value:
            return
        self._state = "stopped"
        self._fire_ended()

    def _fire_ended(self):
        if self._ended_fired:
            return
        self._ended_fired = True
        cb = self.on_ended
        if cb:
            try:
                cb(None)
            except Exception:
                pass

    # ---------------- vlc.MediaPlayer 接口 ----------------
    def set_hwnd(self, hwnd):
        """指定视频嵌入窗口（可随时改）。只在句柄真的变了时才写 wid 属性。"""
        try:
            hwnd = int(hwnd) if hwnd else 0
        except Exception:
            hwnd = 0
        self._wid = hwnd or None
        with self._lk:
            if self._mpv is not None and self._wid and self._wid != self._applied_wid:
                try:
                    self._mpv.wid = int(self._wid)
                    self._applied_wid = self._wid
                except Exception:
                    pass
        return 0

    def set_media(self, media):
        self._media = media
        return 0

    def play(self):
        with self._lk:
            p = self._ensure()
            if p is None:
                return -1
            path = getattr(self._media, "path", None) if self._media else None
            if not path:
                return -1
            try:
                # ⚠️ 必须显式解除暂停（这是 2026-10-17 的真机 bug）：
                #    keep_open=always 下文件播完 mpv 会**自动 pause=yes**（停在最后一帧），
                #    而 loadfile **不会**把这个 pause 清掉 → 新文件"加载成功但卡在暂停"，
                #    表现为没画面/没声音。实测：Part A 录音时视频定格 + Part B/C 全程无声，
                #    日志回读 pause=True、t=0.0。
                #    用 command_async("set") 而不是 p.pause=False：走同一条命令队列，
                #    保证排在 loadfile **之后**执行。
                p.command_async("loadfile", path, "replace")
                p.command_async("set", "pause", "no")
                self._state = "playing"
            except Exception as e:
                print(f"[MPV] loadfile 失败: {e}")
                return -1
            return 0

    def stop(self):
        with self._lk:
            p = self._mpv
            if p is None:
                return 0
            try:
                p.command_async("stop")     # 异步：不等回复，主线程零等待
            except Exception:
                pass
            self._state = "stopped"
            return 0

    def set_pause(self, v):
        self._paused = bool(v)
        with self._lk:
            if self._mpv is not None:
                try:
                    self._mpv.pause = bool(v)
                except Exception:
                    pass
        return 0

    def audio_set_volume(self, v):
        try:
            self._volume = int(v)
        except Exception:
            self._volume = 100
        with self._lk:
            if self._mpv is not None:
                try:
                    self._mpv.volume = self._volume
                except Exception:
                    pass
        return 0

    def get_state(self):
        try:
            if self._state == "playing":
                return MPVC.PAUSED if self._paused else MPVC.PLAYING
            return MPVC.STOPPED
        except Exception:
            return MPVC.STOPPED

    def release(self):
        """退出时收尾：停播 + 断开引用。

        ⚠️ **故意不调 terminate()**：实测在进程退出阶段调 terminate 会偶发原生崩溃
        （0xC0000005），而"让它随进程一起消失"（配合上面抑制 __del__）退出干净。
        """
        with self._lk:
            p, self._mpv = self._mpv, None
            if p is None:
                return
            try:
                p.command_async("stop")
            except Exception:
                pass


class _MpvInstance:
    """模拟 vlc.Instance 的最小接口。"""

    def __init__(self, *args, **kwargs):
        self.video_hwnd = None
        self._player = None

    def media_new(self, path_or_mrl):
        return _MpvMedia(path_or_mrl)

    def media_player_new(self):
        self._player = _MpvPlayer(self)
        return self._player


def _shutdown_mpv():
    """退出收尾：断开会话探测实例（同样不 terminate，理由见 _MpvPlayer.release）。"""
    global _mpv_probe_player
    try:
        _mpv_probe_player = None
    except Exception:
        pass


class _CountdownBar(QWidget):
    """ClassIsland 风细倒计时条（自绘）：**剩余部分贴左端，随时间右端向左退**。

    ❗方向定义（用户 2026-11-20 23:53 再次确认）：
      红色填充从左边起、宽度 = 剩余比例，时间流逝时**右端向左缩**，
      即轨道右侧的浅粉空段越来越长 —— 这才是「从右往左减小」。

    ❗不能用 QProgressBar + QSS：一旦给 chunk 写了自定义样式，
      setInvertedAppearance() 就不再生效（实测条方向不受控）。
      自绘才能保证方向，也方便做平滑和入场动画。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._frac = 1.0            # 1.0 = 满（刚开始录音），0.0 = 空
        self.setFixedHeight(6)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        # 入场动画：0 → 当前比例，视觉上从左侧铺开成满条
        self._intro = QPropertyAnimation(self, b"frac", self)
        self._intro.setDuration(320)
        self._intro.setEasingCurve(QEasingCurve.OutCubic)

    def _get_frac(self):
        return self._frac

    def _set_frac(self, value):
        self._frac = max(0.0, min(1.0, float(value)))
        self.update()

    frac = pyqtProperty(float, _get_frac, _set_frac)

    def play_intro(self, to_frac=1.0):
        """从 0 长到 to_frac（铺满整条），之后交给实时刷新往左缩。"""
        self._intro.stop()
        self._intro.setStartValue(0.0)
        self._intro.setEndValue(max(0.0, min(1.0, float(to_frac))))
        self._intro.start()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = self.rect()
        radius = r.height() / 2.0
        # 轨道
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#F7DCDC"))
        p.drawRoundedRect(r, radius, radius)
        # 剩余部分：始终贴左端，宽度 = frac × 全宽；frac 变小 → 右端往左退
        w = int(round(r.width() * self._frac))
        if w > 0:
            chunk = QRect(r.left(), r.top(), w, r.height())
            p.setBrush(QColor("#E5524A"))
            p.drawRoundedRect(chunk, radius, radius)
        p.end()


# ------------------ 练习 / 模考 模式 ------------------
# 练习模式：可跳过 / 上一步，免试音（2026-11-07 起，麦克风测试移到首页右上角）
# 模考模式：跳过 / 上一步 均禁用，试音也不能跳过（唯一保留开场试音的模式）
class PracticePage(QWidget):
    signal_update_display = pyqtSignal(str, str)
    signal_tts_ready = pyqtSignal()
    signal_tts_next = pyqtSignal()
    signal_tts_file_ready = pyqtSignal(str)   # edge-tts 生成的音频文件就绪（主线程播放）
    signal_finished = pyqtSignal()
    # mpv（python-mpv）的事件回调运行在它自己的事件线程里，**绝不能**在那里直接碰 Qt 对象
    # （QTimer / QWidget 都只能在主线程用）。用信号转发回主线程再处理。
    signal_player_playing = pyqtSignal()
    signal_player_ended = pyqtSignal()

    # ---- 模式与专项训练 ----
    # special（专项训练）：与 practice 一样可用跳过/上一步，但【免试音】、只跑选定篇目，
    # 进度/历史与 练习/模考 完全隔离（进度文件名含篇目键，历史记录带 mode+parts）。
    _MODE_TEXT = {"practice": "练习", "exam": "模考", "special": "专项训练"}
    # 模式色与历史页徽标 / 首页磁贴 / 模式选择弹窗共用一套：练习蓝、模考琥珀、专项紫
    _MODE_CHIP = {
        "practice": ("练习",     "#F2F8FD", "#DCE9F3", "#283593"),
        "exam":     ("模考",     "#FFF7E8", "#F0E3B8", "#8A6D1F"),
        "special":  ("专项训练", "#F6F0FB", "#E6D3F0", "#7B1FA2"),
    }
    _PART_ORDER = ("partA", "partB", "partC")
    _PART_LETTER = {"partA": "A", "partB": "B", "partC": "C"}

    def __init__(self, main_window):
        super().__init__()
        self.main = main_window
        self.pkg = None
        self.session = None
        # 播放后端 = mpv（libmpv）。已彻底移除 python-vlc：不再加载 libvlc.dll。
        # 实例参数（禁硬解 / 关输入接管 / 常驻复用等）见下方 mpv 小节 `_MpvPlayer._ensure()`。
        if not MPV_AVAILABLE:
            # ❗文案由 _init_mpv_backend() 结构化生成：文件在但加载不了时要说清
            #   Windows 错误码和真实原因，不能再笼统写「找不到 libmpv」。
            raise RuntimeError(_mpv_failure_text())
        self.player_backend = _MpvInstance()
        self.player = self.player_backend.media_player_new()
        self.timer = QTimer()
        self.timer.timeout.connect(self._on_tick)
        self._current_phase = None
        self._phase_end_time = 0
        self._timer_callback = None
        # ⚠️ 必须在 __init__ 里初始化：_reset_page_state() 只在退出/进入页面时调用，
        #    而 mpv 的「播放结束」事件可能在开考前（如残留媒体自然播完）就触发
        #    _on_player_ended → 读 self._audio_callback → AttributeError。
        self._audio_callback = None
        self._teardown_done = False  # 守卫标志：teardown 后所有延迟回调应跳过
        self._audio_frames = []
        self._stream = None
        self._is_recording = False
        self._tts_stop_event = None
        self._tts_thread = None
        self._tts_next_callback = None
        self._navigating = False
        self._exam_active = False
        self._resume_cp = None  # 练习模式恢复进度时，mic 测试通过后跳到的重进点
        self.mode = "practice"
        self.selected_parts = {"A", "B", "C"}  # 专项训练选定的篇目；练习/模考恒为全部
        self._b_moments = []
        self._win_key_blocker = None
        self._fullscreen = False
        # mpv 视频嵌入到 Qt 的 video_frame（wid）；mpv 的输入接管已在实例参数里关掉，
        # 所以不需要任何 Win32 的"禁用子窗口输入"把戏。
        # ⚠️ 这两个事件的回调跑在 python-mpv 的**事件线程**里：只能 emit 信号（线程安全），
        #    由 Qt 队列回主线程执行真正的处理 —— 直接在回调里碰 Qt 会闪退。
        self.signal_player_playing.connect(self._on_player_playing)
        self.signal_player_ended.connect(self._on_player_ended)
        self.player.event_manager().event_attach(
            MPVC.EVT_PLAYING, lambda e: self.signal_player_playing.emit())
        self.player.event_manager().event_attach(
            MPVC.EVT_ENDED, lambda e: self.signal_player_ended.emit())

        self.setup_ui()
        # 提前把 video_frame 的句柄交给播放器并预热实例（都在主线程做），
        # 避免首次播放时才创建实例/视频窗口带来不确定性。约 10~20ms，一次性成本。
        try:
            self.player.set_hwnd(int(self.video_frame.winId()))
            self.player.prewarm()
        except Exception as _e:
            print(f"[MPV] 预热失败（不影响正常播放）: {_e}")
        self.signal_update_display.connect(self._update_display)
        self.signal_tts_ready.connect(self._prepare_tts_done)
        self.signal_tts_next.connect(self._on_tts_next)
        self.signal_tts_file_ready.connect(self._on_tts_file_ready)
        self.signal_finished.connect(self._on_exam_finished)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_video_frame()

    def eventFilter(self, obj, ev):
        if (obj is getattr(self, "video_container", None)
                and ev.type() == QEvent.Resize):
            self._fit_video_frame()
        return super().eventFilter(obj, ev)

    def _fit_video_frame(self):
        """把 mpv 画布锁成 16:9 并居中，消除窗口过宽时左右两条黑边。

        mpv 保持视频比例渲染：画布比 16:9 宽，多出来的两侧就由 mpv 填黑
        （pillarbox）。把画布本身裁到 16:9，视频正好铺满，没有可填黑的区域；
        容器/画布底色也已换成与文字页一致的浅色，非 16:9 素材的留白不再是黑框。
        """
        vf = getattr(self, "video_frame", None)
        vc = getattr(self, "video_container", None)
        if vf is None or vc is None:
            return
        cw, ch = vc.width(), vc.height()
        if cw < 120 or ch < 120:
            return
        w = min(cw, int(ch * 16 / 9))
        h = min(ch, int(w * 9 / 16))
        # 尺寸没变就别再 setFixedSize，避免 resize ↔ 布局来回抖动
        if vf.width() != w or vf.height() != h:
            vf.setFixedSize(w, h)

    def setup_ui(self):
        # 与首页 / 弹窗同源：渐变底 + 白色圆角卡 + 单色线性图标 + 全局按钮。
        # ❗只改视觉：控件名、显示栈、mpv 视频句柄、按钮信号全部保持原样。
        self.setObjectName("practiceRoot")
        self.setStyleSheet(
            f"#practiceRoot {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f" stop:0 {D_BG_TOP}, stop:1 {D_BG_BOT}); }}")
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 20, 28, 18)
        root.setSpacing(14)

        # ── 顶部头卡：模式徽标 + 步骤标题/说明 + 倒计时胶囊 ──
        head = QFrame()
        head.setObjectName("prHead")
        head.setStyleSheet(
            f"#prHead{{background:{D_CARD};border:1px solid {D_BD};border-radius:14px;}}")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(18, 13, 18, 13)
        hl.setSpacing(14)
        self.mode_chip = QLabel("练习")
        self.mode_chip.setAlignment(Qt.AlignCenter)
        self.mode_chip.setFixedHeight(28)
        _bind_font(self.mode_chip, 13, medium=True)
        hl.addWidget(self.mode_chip, 0, Qt.AlignTop)
        tcol = QVBoxLayout()
        tcol.setSpacing(5)
        self.main_label = QLabel("准备开始练习")
        self.main_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.main_label.setWordWrap(True)
        _bind_font(self.main_label, 20, medium=True)
        self.main_label.setStyleSheet(f"color:{D_TEXT}; background:transparent;")
        self.sub_label = QLabel("")
        self.sub_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.sub_label.setWordWrap(True)
        _bind_font(self.sub_label, 13)
        self.sub_label.setStyleSheet(f"color:{D_SUB}; background:transparent;")
        tcol.addWidget(self.main_label)
        tcol.addWidget(self.sub_label)
        hl.addLayout(tcol, 1)
        self.countdown_label = QLabel("")
        self.countdown_label.setAlignment(Qt.AlignCenter)
        _bind_font(self.countdown_label, 14, medium=True)
        self.countdown_label.setStyleSheet(
            "background:#FFF7E8; border:1px solid #F0E3B8; border-radius:16px;"
            " padding:6px 16px; color:#8A6D1F;")
        self.countdown_label.hide()
        hl.addWidget(self.countdown_label, 0, Qt.AlignTop | Qt.AlignRight)
        root.addWidget(head)
        self._apply_mode_chip()

        # ── 内容卡：视频 / 文本 / 情景配图三层都收进同一张白卡 ──
        stage = QFrame()
        stage.setObjectName("prStage")
        stage.setStyleSheet(
            f"#prStage{{background:{D_CARD};border:1px solid {D_BD};border-radius:14px;}}")
        sl = QVBoxLayout(stage)
        sl.setContentsMargins(12, 12, 12, 12)
        sl.setSpacing(0)

        # 视频区：video_frame 作为 mpv 的嵌入画布（set_hwnd/wid 把视频渲染到这个原生窗口）。
        # 点击已被 mpv 实例参数（input_default_bindings=no / input_vo_keyboard=no）关闭。
        self.video_container = QFrame()
        # ❗11-14：底色改成与文字页一致的浅色（原来 #111820 深色，
        #   mpv 保持比例留白时会显成左右两条黑框）。
        self.video_container.setStyleSheet("background:#FBFDFF; border-radius:8px;")
        _grid = QGridLayout(self.video_container)
        _grid.setContentsMargins(0, 0, 0, 0)
        self.video_frame = QFrame()
        self.video_frame.setStyleSheet("background:#FBFDFF;")
        # ⚠️ 让 Qt 一开始就把 video_frame 建成原生窗口：普通 QFrame 的 winId() 是隐式创建的，
        #    reparent / 显示隐藏 / 全屏切换都可能把它销毁重建 → 句柄变了 → mpv 要重新绑定 wid。
        #    WA_DontCreateNativeAncestors：别把祖先也变成原生窗口，减少句柄变动面。
        self.video_frame.setAttribute(Qt.WA_NativeWindow, True)
        self.video_frame.setAttribute(Qt.WA_DontCreateNativeAncestors, True)
        # ❗画布按 16:9 居中（见 _fit_video_frame）：窗口再宽也不会多出
        #   「可填黑」的区域，从根上消掉 pillarbox。
        _grid.addWidget(self.video_frame, 0, 0, Qt.AlignCenter)
        # 切页时 QStackedWidget 给隐藏页的是旧 640×480 几何，只靠
        # currentChanged + singleShot(0) 会把画布锁小；监听容器真实的
        # Resize 事件，几何一确定就按最终尺寸重算。
        self.video_container.installEventFilter(self)
        self.text_display = QTextEdit()
        self.text_display.setReadOnly(True)
        _bind_font(self.text_display, 18)
        self.text_display.setStyleSheet(
            f"QTextEdit {{ background:#FBFDFF; border:1px solid {D_LINE};"
            f" border-radius:8px; padding:18px 22px; color:{D_TEXT}; }}")
        self.display_stack = QStackedWidget()
        self.display_stack.addWidget(self.video_container)
        self.display_stack.addWidget(self.text_display)
        # 切到视频页时容器几何才最终确定，延一帧再按 16:9 重算画布
        self.display_stack.currentChanged.connect(
            lambda _i: QTimer.singleShot(0, self._fit_video_frame))
        # 情景介绍配图页：题目包里带图片时优先展示图片（2026-11-07）
        self.situation_display = QWidget()
        sd = QVBoxLayout(self.situation_display)
        sd.setContentsMargins(24, 10, 24, 10)
        sd.setSpacing(10)
        self.situation_image_view = _AspectImageLabel()
        self.situation_image_view.setStyleSheet(
            f"background:#FBFDFF; border:1px solid {D_LINE}; border-radius:10px;")
        sd.addWidget(self.situation_image_view, 1)
        self.situation_text_view = QLabel("")
        self.situation_text_view.setWordWrap(True)
        self.situation_text_view.setAlignment(Qt.AlignCenter)
        _bind_font(self.situation_text_view, 15)
        self.situation_text_view.setStyleSheet(f"color:{D_SUB}; background:transparent;")
        sd.addWidget(self.situation_text_view, 0)
        self.display_stack.addWidget(self.situation_display)
        self._situation_img_loaded = None  # 缓存已载入的图片路径，避免每步重复解码
        sl.addWidget(self.display_stack, 1)
        root.addWidget(stage, 1)

        # ❗视频上的「录音中」胶囊已按用户要求移除（2026-11-20）：
        #   录音状态只靠底部倒计时条 + 「结束录音」按钮表达，画面不再叠任何浮层。

        # ── 底部按钮：返回主页靠左，上一步 / 跳过靠右 ──
        # 布局：[返回主页] ———stretch——— [开始练习][上一步][跳过]
        # 录音时隐藏返回主页/开始练习/上一步，进度条插在「跳过（→结束录音）」前面占满整行。
        # ❗「结束录音」就是 skip_btn 原地换字换色，不再另开按钮。
        foot = QHBoxLayout()
        foot.setSpacing(10)
        secondary = FluentMessageDialog._btn_qss("secondary")
        primary = FluentMessageDialog._btn_qss("primary")
        def _nav(text):
            b = QPushButton(text)
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(38)
            b.setMinimumWidth(104)
            _bind_font(b, 13)
            b.setStyleSheet(secondary)
            return b
        # 左：返回主页
        self.back_btn = _nav("返回主页")
        self.back_btn.clicked.connect(self._request_back)
        foot.addWidget(self.back_btn)
        # 中部弹性空白：把右侧三个按钮推到右端
        self._foot_stretch = QSpacerItem(0, 0, QSizePolicy.Expanding, QSizePolicy.Minimum)
        foot.addItem(self._foot_stretch)

        self.start_btn = QPushButton("开始练习")
        self.start_btn.setCursor(Qt.PointingHandCursor)
        self.start_btn.setFixedHeight(38)
        self.start_btn.setMinimumWidth(120)
        _bind_font(self.start_btn, 13, medium=True)
        self.start_btn.setStyleSheet(primary)
        self.start_btn.clicked.connect(self.start_exam)
        foot.addWidget(self.start_btn)

        # 录音倒计时条（录音时插在这里 → [进度条][结束录音]，其余按钮已隐藏）
        self.rec_slot = QWidget()
        self.rec_slot.setMinimumHeight(0)
        self.rec_slot.setMaximumHeight(0)   # 默认收起，录音时动画展开到 26
        rs = QHBoxLayout(self.rec_slot)
        rs.setContentsMargins(0, 0, 0, 0)
        rs.setSpacing(10)
        self.rec_progress = _CountdownBar()
        rs.addWidget(self.rec_progress, 1)
        self.rec_time_label = QLabel("剩余 0 秒")
        _bind_font(self.rec_time_label, 13, medium=True)
        self.rec_time_label.setMinimumWidth(78)
        self.rec_time_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.rec_time_label.setStyleSheet("color:#E5524A; background:transparent;")
        rs.addWidget(self.rec_time_label, 0)
        foot.addWidget(self.rec_slot, 1)
        self.rec_slot.hide()   # 非录音时彻底不占宽度

        self.prev_btn = _nav("上一步")
        self.prev_btn.setStyleSheet(self._step_qss())
        _bind_font(self.prev_btn, 13, medium=True)   # 只加字重，不改尺寸
        self.prev_btn.setEnabled(False)
        self.prev_btn.clicked.connect(self._prev_current)
        foot.addWidget(self.prev_btn)

        self.skip_btn = _nav("跳过")
        self.skip_btn.setStyleSheet(self._skip_qss(False))
        _bind_font(self.skip_btn, 13, medium=True)   # 只加字重，不改尺寸
        self.skip_btn.setEnabled(False)
        self.skip_btn.clicked.connect(self._skip_current)
        foot.addWidget(self.skip_btn)

        self._foot_host = QWidget()
        self._foot_host.setFixedHeight(56)
        self._foot_host.setLayout(foot)
        # 高度动画：0 → 26 展开 / 26 → 0 收起（不影响其它按钮位置）
        self._rec_anim = QParallelAnimationGroup(self)
        for _prop in (b"minimumHeight", b"maximumHeight"):
            a = QPropertyAnimation(self.rec_slot, _prop, self)
            a.setDuration(260)
            a.setEasingCurve(QEasingCurve.OutCubic)
            self._rec_anim.addAnimation(a)
        self._rec_anim.finished.connect(self._on_rec_anim_done)
        # 40ms 独立刷新进度条：用浮点剩余秒数，逐帧平滑，不按整秒跳格
        self._rec_prog_timer = QTimer(self)
        self._rec_prog_timer.setInterval(40)
        self._rec_prog_timer.timeout.connect(self._update_rec_progress)
        self._foot_rec_active = False
        self._rec_total = 0.0
        root.addWidget(self._foot_host)
        self.video_container.resizeEvent = self._resize_video

    def _apply_mode_chip(self):
        """顶栏模式徽标：与首页磁贴 / 模式选择弹窗 / 历史徽标共用一套模式色。"""
        name, bg, bd, fg = self._MODE_CHIP.get(
            getattr(self, "mode", "practice"), self._MODE_CHIP["practice"])
        self.mode_chip.setText(name)
        self.mode_chip.setStyleSheet(
            f"background:{bg}; border:1px solid {bd}; border-radius:14px;"
            f" padding:4px 14px; color:{fg};")

    @staticmethod
    def _step_qss():
        """「上一步」按钮：淡蓝底 + 蓝色描边 + 深蓝字，比默认次按钮（白底灰字）显眼。

        ❗用户要求「显眼但不要加大」——只提高对比度和字重，尺寸仍是 104×38。
        """
        return ("QPushButton { background:#EAF4FD; border:1px solid #A8D4F0;"
                " border-radius:10px; padding:0 22px; color:#12628F; }"
                "QPushButton:hover { background:#DDEEFB; border-color:#7BBFE8; }"
                + _BTN_DISABLED_QSS)

    @staticmethod
    def _skip_qss(recording=False):
        """跳过按钮两种状态：非录音=琥珀底深字，录音中=红底白字「结束录音」。
        ❗_update_skip_label() 会动态重设样式，必须和 setup_ui 用同一套 QSS。"""
        if recording:
            return ("QPushButton { background:#E5524A; border:none; border-radius:10px;"
                    " padding:0 22px; color:#FFFFFF; font-weight:bold; }"
                    "QPushButton:hover { background:#D2433B; }"
                    + _BTN_DISABLED_QSS)
        return ("QPushButton { background:#FFF4DF; border:1px solid #E4BE6A;"
                " border-radius:10px; padding:0 22px; color:#8A5A00; }"
                "QPushButton:hover { background:#FFECCE; border-color:#D9AC4E; }"
                + _BTN_DISABLED_QSS)

    def _remaining_secs(self):
        """倒计时统一口径：**向上取整**（不足 1 秒也算 1 秒），时间到才是 0。

        ❗顶部「剩余时间：N 秒」胶囊与底部录音进度条必须共用这一个函数。
        以前顶部 `int()` 向下取整（40.6→40）、底部 `int(+0.999)` 向上取整（40.6→41），
        同一时刻两个数字差 1 秒，用户会以为是 bug。
        """
        return max(0, int(self._phase_end_time - time.time() + 0.999))

    def _update_rec_progress(self):
        """40ms 平滑刷新进度条；文字按整秒显示（1s1s 跳），不再带小数。

        ❗分母 `_rec_total` 由 _set_timer() 写入；_start_recording() 之后、_set_timer()
        之前的那一两帧还是 0，此时直接按满条画，避免除出天量值或跳到中间。
        """
        if not getattr(self, "_foot_rec_active", False):
            return
        left = self._phase_end_time - time.time()
        sec = self._remaining_secs()       # 与顶部胶囊同一口径
        total = getattr(self, "_rec_total", 0.0)
        if total <= 0:
            self.rec_progress.frac = 1.0
            self.rec_time_label.setText(f"剩余 {sec} 秒")
            return
        ratio = max(0.0, min(1.0, left / total))
        self.rec_progress.frac = ratio      # 自绘条：剩余贴左，右端随时间往左退
        self.rec_time_label.setText(f"剩余 {sec} 秒")

    def _set_recording_foot(self, active):
        """录音开始 → 隐藏其余按钮，进度条独占整行并从右往左展开；结束 → 还原按钮。"""
        if getattr(self, "_foot_rec_active", False) == active:
            return
        self._foot_rec_active = active
        # ❗录音时隐藏「返回主页 / 上一步 / 开始」，只留进度条 + 结束录音按钮；
        #   进度条 rec_slot 的 stretch=1 会占满被让出的空间。
        self.back_btn.setVisible(not active)
        self.prev_btn.setVisible(not active and getattr(self, "_exam_active", False))
        self._rec_anim.stop()
        sec = self._remaining_secs()
        self.rec_time_label.setText(f"剩余 {sec} 秒")
        a_min, a_max = self._rec_anim.animationAt(0), self._rec_anim.animationAt(1)
        if active:
            self.rec_slot.show()
            self._foot_stretch.changeSize(0, 0)   # 让进度条吃掉整行剩余宽度
            # 结束录音不要跟着撑满，固定常规宽度，把空间让给进度条
            self.skip_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            self.skip_btn.setFixedWidth(118)
            self.rec_progress.frac = 0.0
            a_min.setStartValue(0);  a_min.setEndValue(26)
            a_max.setStartValue(0);  a_max.setEndValue(26)
            # 入场动画：细条从右端往左"刷"满（320ms），随后交给 40ms 实时刷新
            self.rec_progress.play_intro(1.0)
            self._rec_prog_timer.start()
        else:
            self._rec_prog_timer.stop()
            self._foot_stretch.changeSize(0, 0, QSizePolicy.Expanding, QSizePolicy.Minimum)
            self.skip_btn.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
            self.skip_btn.setMinimumWidth(104)
            self.skip_btn.setMaximumWidth(16777215)
            self.rec_progress.frac = 0.0
            a_min.setStartValue(self.rec_slot.minimumHeight()); a_min.setEndValue(0)
            a_max.setStartValue(self.rec_slot.maximumHeight()); a_max.setEndValue(0)
        self._rec_anim.start()

    def _on_rec_anim_done(self):
        """收起动画结束后才真正隐藏 rec_slot，避免布局抖动。"""
        if not self._foot_rec_active:
            self.rec_slot.hide()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_video_frame()

    def _resize_video(self, event):
        """video_container 尺寸变化时的回调（当前无浮层需要重排，保留钩子）。"""
        pass

    # ---------- 退出 / 收尾 ----------
    def _request_back(self):
        """返回主页按钮：考试中需确认，确认后结束并回家（不记录历史）。"""
        if self.request_exit():
            self.main.go_to(self.main.home_page)

    def _confirm_abort(self):
        """考试中途退出的确认提示。返回 True 表示确认退出。"""
        reply = FluentMessageDialog.warning(
            self, "确认退出",
            "中途退出将保存当前进度与已录制音频，下次可从本次位置继续。\n确定要退出吗？",
            QMessageBox.Yes | QMessageBox.No)
        return reply == QMessageBox.Yes

    def request_exit(self):
        """返回 True 表示允许退出（已确认或无需确认）。

        ⚠️ 这里**不要**额外做「解绑嵌入窗口」来"帮助"停止：
        实测 Windows 上把 VLC 的 set_hwnd(0) 不解绑，反而把视频窗口重挂到桌面、
        销毁并重建整个 vout，stop() 直接慢 3 倍；mpv 同理（wid 换 0 会重建渲染上下文）。
        停止一律交给 `_stop_video()`——mpv 侧是主线程同步发一条异步 stop 命令，
        实测 0.4~0.7ms，完全不拖慢退出流程。"""
        if self._exam_active:
            if not self._confirm_abort():
                return False
        self._teardown_exam()
        return True

    def _teardown_exam(self):
        """停止一切声画/计时/录音，保存当前进度与正在录的音，然后回到开考前初始界面。
        中途退出调用；正常结束不经过这里。"""
        self._teardown_done = True  # 先设标志，让所有 pending 回调立即跳过
        self.timer.stop()
        # 强制停止 TTS 线程
        self._cancel_tts()
        if self._tts_thread and self._tts_thread.is_alive():
            self._tts_thread.join(timeout=0.5)
        # 停止播放（mpv：主线程同步发异步 stop，实测 <1ms，不会拖住退出流程）
        self._stop_video()
        self.player.audio_set_volume(100)
        # 先把正在录的音保存下来，再把进度写入文件
        self._finalize_current_recording()
        if self._exam_active and self._current_phase:
            self._save_progress()
        self.stop_recording()
        self._reset_page_state()

    def _reset_page_state(self):
        """放弃当前考试全部内容，回到开考前/练习前的初始界面。
        中途退出、正常结束后再次进入都靠它恢复成“刚打开”的状态。"""
        self._exam_active = False
        self._teardown_done = False
        self._navigating = False
        self._resume_cp = None
        self._current_phase = None
        self._step_index = 0
        self._b_step = 0
        self._c_step = 0
        self._b_moments = []
        self._timer_callback = None
        self._tts_next_callback = None
        self._audio_callback = None
        self._is_recording = False
        self._audio_frames = []
        self.countdown_label.hide()
        self._stop_video()
        # ❗重进时必须把内容区清空：否则恢复进度弹窗背后还挂着上一套题的
        #   Part A/情景介绍文字（用户截图「重进时后面还是原来的内容」）。
        self.text_display.clear()
        self.situation_text_view.setText("")
        self._situation_img_loaded = None
        self.display_stack.setCurrentWidget(self.text_display)
        self.main_label.setText("准备开始" + self._mode_text())
        self.sub_label.setText("")
        self._stop_parse_timer()
        self._parse_media = None
        self.start_btn.setEnabled(True)
        self._update_nav_buttons()
        self._restore_window()
        self._unblock_windows_key()

    def abort_exam(self):
        """兼容旧调用（如关闭窗口时）。等同 _request_back 的收尾逻辑。"""
        self._teardown_exam()

    def _block_windows_key(self):
        """模考模式：安装底层键盘钩子屏蔽 Windows 键。"""
        if sys.platform != "win32":
            return
        try:
            if self._win_key_blocker is None:
                self._win_key_blocker = WindowsKeyBlocker()
            self._win_key_blocker.install()
        except Exception as e:
            print("Windows 键屏蔽安装失败：", e)
            self._win_key_blocker = None

    def _unblock_windows_key(self):
        """卸载 Windows 键屏蔽（考试结束/退出时调用）。"""
        if self._win_key_blocker is not None:
            try:
                self._win_key_blocker.uninstall()
            except Exception:
                pass
            self._win_key_blocker = None

    # ---------- 进度保存 / 恢复 ----------
    def _progress_file_path(self):
        """返回当前模式 + 当前题目包对应的进度文件路径。
        模式与题目包分别编码进文件名，练习/模考/专项进度天然隔离、不会混用。
        专项训练还会把选定篇目编码进文件名（如 progress_special_AB_包名.json），
        使 A-only / B-only / AB 等组合的进度互不干扰。"""
        pkg = self.pkg or getattr(self.main, "current_package", None)
        pkg_name = pkg.meta.get("name", "untitled") if pkg else "untitled"
        safe = "".join(c for c in pkg_name if c.isalnum() or c in (" ", "-", "_")).rstrip().replace(" ", "_")
        if not safe:
            safe = "untitled"
        if self.mode == "special":
            return os.path.join(HISTORY_DIR, f"progress_special_{self._parts_key()}_{safe}.json")
        return os.path.join(HISTORY_DIR, f"progress_{self.mode}_{safe}.json")

    def _save_progress(self):
        """把当前考试/练习进度写入文件，包含已保存的录音路径与当前检查点。
        中途退出时调用，以便下次从该检查点继续。"""
        if not self.pkg or not self.session:
            return
        try:
            data = {
                "mode": self.mode,
                "package": self.pkg.meta.get("name", ""),
                "phase": self._current_phase,
                "step_index": getattr(self, "_step_index", 0),
                "b_step": getattr(self, "_b_step", 0),
                "b_moments": getattr(self, "_b_moments", []),
                "c_step": getattr(self, "_c_step", 0),
                "mic_test_active": self._current_phase == "mic" and getattr(self, "_is_recording", False),
                "prepare_text": getattr(self, "_prepare_text", ""),
                "video_duration": getattr(self, "video_duration", 60),
                "parts": sorted(self.selected_parts),
                "recordings": {
                    "partA": self.session.partA_recording,
                    "partB": self.session.partB_slots,
                    "partC": self.session.partC_recording,
                },
                "timestamp": datetime.datetime.now().isoformat(),
            }
            os.makedirs(HISTORY_DIR, exist_ok=True)
            with open(self._progress_file_path(), "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        except Exception as e:
            print("保存进度失败：", e)

    def _load_progress(self):
        """读取当前模式 + 当前题目包的进度文件。不存在或损坏时返回 None。"""
        path = self._progress_file_path()
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print("读取进度失败：", e)
            return None

    def _clear_progress(self, delete_recordings=False):
        """删除进度文件（正常完成或用户选择重新开考）。
        delete_recordings=True 时（用户主动“重新开始”），会先删除进度中记录的全部已录音
        WAV 文件，避免废弃音频残留占用磁盘；正常完成考试时调用不带此参数，保留录音用于
        线下批改与历史。"""
        if delete_recordings:
            try:
                data = self._load_progress()
            except Exception:
                data = None
            if data:
                recs = data.get("recordings", {}) or {}
                paths = []
                if recs.get("partA"):
                    paths.append(recs["partA"])
                if recs.get("partC"):
                    paths.append(recs["partC"])
                for v in (recs.get("partB") or {}).values():
                    if v:
                        paths.append(v)
                for p in paths:
                    try:
                        if p and os.path.exists(p):
                            os.remove(p)
                            print("已删除录音：", p)
                    except Exception as e:
                        print("删除录音失败：", e)
        path = self._progress_file_path()
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception as e:
                print("清理进度文件失败：", e)

    def _describe_progress(self, data):
        """把进度数据转成给用户看的简短摘要（用于恢复对话框）。"""
        mode_text = self._MODE_TEXT.get(data.get("mode"), "练习")
        phase_map = {"mic": "试音阶段", "partA": "A 篇", "partB": "B 篇", "partC": "C 篇"}
        phase = phase_map.get(data.get("phase", ""), data.get("phase", "未知"))
        ts = data.get("timestamp", "")
        ts_show = ts[:19].replace("T", " ") if ts else "未知"
        recs = data.get("recordings", {}) or {}
        n = 0
        if recs.get("partA"):
            n += 1
        if recs.get("partC"):
            n += 1
        n += len([v for v in (recs.get("partB") or {}).values() if v])
        parts = data.get("parts")
        part_line = ""
        if data.get("mode") == "special" and parts:
            part_line = "训练篇目：" + "、".join(f"Part {p}" for p in parts) + "\n"
        return (f"模式：{mode_text}\n{part_line}当前位置：{phase}\n"
                f"已录音：{n} 段\n保存时间：{ts_show}")

    def _check_and_prompt_progress(self):
        """进入练习/模考页面后调用：先检查当前模式 + 当前题目包是否有“一半”的进度。
        有则弹窗显示进度摘要，让用户选择【继续】还是【重新开始】；没有则什么都不做，
        等待用户点“开始”。练习与模考进度分文件保存，互不干扰。"""
        saved = self._load_progress()
        if not saved:
            return
        mode_text = self._mode_text()
        desc = self._describe_progress(saved)
        dlg = FluentMessageDialog(
            self, "恢复进度",
            f"检测到未完成的{mode_text}进度：\n\n{desc}\n\n是否继续？",
            icon=D_ICON_INFO, icon_color="#0A9BE0",
            buttons=(("继续" + mode_text, "primary", "continue"),
                     ("重新开始", "secondary", "restart")),
            default_key="continue", min_width=520)
        dlg.exec_()
        clicked = dlg.clicked_key
        if clicked == "continue":
            self._restore_progress(saved)
        elif clicked == "restart":
            # 重新开始：清除进度文件与已录制音频，回到开考前初始状态
            self._clear_progress(delete_recordings=True)
            self.start_btn.setText("开始" + self._mode_text())
            self._update_nav_buttons()
        # 若用户直接关闭对话框（未选择），保持当前初始状态，进度文件保留供下次处理

    def _restore_progress(self, data):
        """根据保存的进度数据恢复 session、录音路径与当前检查点，并继续考试。

        重进规则（彻底抛弃前面的精确恢复）：
        - Part A: 未到录音结束(idx<7) → 从 A 开场白(idx=0, PartA-Intro) 开始
        - Part B: 未到第1个录音点 → 从 B 开头(PartB-Intro) 开始；
                   已到录音点区域 → 从该录音点的准备点（prep_q / 请听问题）开始
        - Part C: 始终从 C 开头(PartC-Intro) 开始
        """
        self.pkg = self.main.current_package
        self.session = PracticeSession(self.pkg.meta.get("name", "练习"))
        recs = data.get("recordings", {})
        self.session.partA_recording = recs.get("partA")
        self.session.partB_slots = recs.get("partB", {}) or {}
        self.session.partC_recording = recs.get("partC")

        # 专项训练：先还原「上次选定的篇目」，重进目标才能正确按篇目过滤
        if self.mode == "special":
            saved_parts = data.get("parts")
            if saved_parts:
                self.selected_parts = set(saved_parts)

        self._exam_active = True
        self.start_btn.setEnabled(False)
        self._update_nav_buttons()
        if self.mode == "exam":
            self._enter_fullscreen()
            self._block_windows_key()

        phase = data.get("phase")
        # 试音阶段：仅模考会写这个 phase；练习/专项已免试音，
        # 这里命中说明是旧进度文件，直接转进首个篇目。
        if phase == "mic":
            # 练习模式已免试音：旧进度文件若停在 mic 阶段，直接进首篇
            if self.mode != "exam":
                self._start_first_selected_part()
                return
            self._prepare_text = data.get("prepare_text", "")
            if data.get("mic_test_active"):
                self._mic_test()
            else:
                self._prepare_phase()
            return

        self._b_moments = data.get("b_moments", [])
        self._step_index = data.get("step_index", 0)
        self._b_step = data.get("b_step", 0)
        self._c_step = data.get("c_step", 0)
        self.video_duration = data.get("video_duration", 60)

        # 统一用 G 列（_REENTRY_CHECKPOINTS）算出重进目标
        if phase == "partA":
            cp = self._find_reentry_checkpoint(self._REENTRY_CHECKPOINTS, "partA", self._step_index)
            target = cp if cp else ("partA", 0)
        elif phase == "partB":
            first_rec = self._first_b_record_index()
            if self._b_step < first_rec:
                target = ("partB", 0)          # 没到第1个录音点，从 B 开头开始
            else:
                cp = self._find_reentry_checkpoint(self._REENTRY_CHECKPOINTS, "partB", self._b_step)
                target = cp if cp else ("partB", 0)
        elif phase == "partC":
            target = ("partC", 0)              # 始终从 C 开头开始
        else:
            target = ("partA", 0)
        # 兜底：若重进目标篇目不在本次选定范围内（数据异常），退回首个选定篇目
        if not self._phase_selected(target[0]):
            first = self._first_selected_part()
            target = (first, 0) if first else ("partA", 0)

        # 直接跳到重进点（练习/模考/专项统一，专项不重复 mic 测试）
        self._go_to_checkpoint(target, replay=True)

    # ---------- 检查点表（来自页面清单 Excel 列 G / 列 H） ----------
    #
    # 列 G「重进落点」：_restore_progress 用（重进/断点续传时的起始页）
    # 列 H「上一步落点」：_prev_checkpoint 使用（按"上一步"按钮时跳到的目标）
    #
    # 规则：↑ 表示当前页的 上一步/重进 目标 = 往上找最近的 ● 标记页
    #       无   表示录音中，不可上一步（按钮置灰）
    #
    # 两套表的差异：
    #   - H 表多了 A-recordPrep（step=6），G 表没有
    #   - G 表有 B-intro（b_step=0），H 表没有（B-intro 的 ↑ 跳到 A-recordPrep）
    #

    # H 列：上一步目标（_prev_checkpoint 使用）
    _PREV_CHECKPOINTS = [
        ("partA", 0,  "A-intro"),         # R2
        ("partA", 6,  "A-recordPrep"),    # R8  ← 比 G 多此行！
        ("partB", 4,  "B-prepQ1"),        # R14 (b_step=4,  prep_q idx=0)
        ("partB", 9,  "B-prepQ2"),        # R17 (b_step=9,  prep_q idx=1)
        ("partB", 14, "B-prepQ3"),        # R20 (b_step=14, prep_q idx=2)
        ("partB", 20, "B-hearQ1"),        # R24 (b_step=20, hear_q idx=0)
        ("partB", 24, "B-hearQ2"),        # R28 (b_step=24, hear_q idx=1)
        ("partB", 28, "B-hearQ3"),        # R32 (b_step=28, hear_q idx=2)
        ("partB", 32, "B-hearQ4"),        # R36 (b_step=32, hear_q idx=3)
        ("partB", 36, "B-hearQ5"),        # R40 (b_step=36, hear_q idx=4)
        ("partC", 0,  "C-intro"),         # R44
    ]

    # G 列：重进目标（_restore_progress 使用）
    _REENTRY_CHECKPOINTS = [
        ("partA", 0,  "A-intro"),         # R2
        ("partB", 0,  "B-intro"),          # R10 ← H 表没有此行（B-intro 的 ↑ 跳到 A-recordPrep）
        ("partB", 4,  "B-prepQ1"),        # R14
        ("partB", 9,  "B-prepQ2"),        # R17
        ("partB", 14, "B-prepQ3"),        # R20
        ("partB", 20, "B-hearQ1"),        # R24
        ("partB", 24, "B-hearQ2"),        # R28
        ("partB", 28, "B-hearQ3"),        # R32
        ("partB", 32, "B-hearQ4"),        # R36
        ("partB", 36, "B-hearQ5"),        # R40
        ("partC", 0,  "C-intro"),         # R44
    ]

    # I 列：跳过 / 结束录音落点（_skip_advance 使用，来源于 Excel 第 9 列「跳过/结束录音」）
    #   非录音页：跳过 = 前进到下一页；
    #   录音页  ：结束录音 = 先保存当前录音，再前进到箭头指向的页；
    #   C-record：结束录音批改 = 保存后进入批改（signal_finished）。
    # 值与 Excel 行严格对应：A 0-7 / B 0-33 / C 0-7。
    _SKIP_NEXT = {
        # ---- Part A ----
        ("partA", 0): ("partA", 1),   # A-intro     -> A-video
        ("partA", 1): ("partA", 2),   # A-video     -> A-prep
        ("partA", 2): ("partA", 3),   # A-prep      -> A-read
        ("partA", 3): ("partA", 4),   # A-read      -> A-preListen
        ("partA", 4): ("partA", 5),   # A-preListen -> A-listen
        ("partA", 5): ("partA", 6),   # A-listen    -> A-recordPrep
        ("partA", 6): ("partA", 7),   # A-recordPrep-> A-record
        ("partA", 7): ("partB", 0),   # A-record    -> 结束录音跳B-intro
        # ---- Part B ----
        ("partB", 0): ("partB", 1),   # B-intro       -> B-situation
        ("partB", 1): ("partB", 2),   # B-situation  -> B-listen
        ("partB", 2): ("partB", 3),   # B-listen     -> B-askGuide
        ("partB", 3): ("partB", 4),   # B-askGuide   -> B-prepQ1
        ("partB", 4): ("partB", 5),   # B-prepQ1     -> B-recQ1
        ("partB", 5): ("partB", 6),   # B-recQ1      -> 结束录音跳B-ans1(播)
        ("partB", 6): ("partB", 7),   # B-ans1(播)   -> B-ans1(gap)
        ("partB", 7): ("partB", 8),   # B-ans1(gap)  -> B-ans1(重播)
        ("partB", 8): ("partB", 9),   # B-ans1(重播) -> B-prepQ2
        ("partB", 9): ("partB", 10),  # B-prepQ2     -> B-recQ2
        ("partB", 10): ("partB", 11), # B-recQ2      -> 结束录音跳B-ans2(播)
        ("partB", 11): ("partB", 12), # B-ans2(播)   -> B-ans2(gap)
        ("partB", 12): ("partB", 13), # B-ans2(gap)  -> B-ans2(重播)
        ("partB", 13): ("partB", 14), # B-ans2(重播) -> B-prepQ3
        ("partB", 14): ("partB", 15), # B-prepQ3     -> B-recQ3
        ("partB", 15): ("partB", 16), # B-recQ3      -> 结束录音跳B-ans3(播)
        ("partB", 16): ("partB", 17), # B-ans3(播)   -> B-ans3(gap)
        ("partB", 17): ("partB", 18), # B-ans3(gap)  -> B-ans3(重播)
        ("partB", 18): ("partB", 19), # B-ans3(重播) -> B-ansGuide
        ("partB", 19): ("partB", 20), # B-ansGuide   -> B-hearQ1(听1)
        ("partB", 20): ("partB", 21), # B-hearQ1(听1)-> B-hearQ1(听2)
        ("partB", 21): ("partB", 22), # B-hearQ1(听2)-> B-hearQ1(计时)
        ("partB", 22): ("partB", 23), # B-hearQ1(计时)-> B-recA1
        ("partB", 23): ("partB", 24), # B-recA1      -> 结束录音跳B-hearQ2(听1)
        ("partB", 24): ("partB", 25), # B-hearQ2(听1)-> B-hearQ2(听2)
        ("partB", 25): ("partB", 26), # B-hearQ2(听2)-> B-hearQ2(计时)
        ("partB", 26): ("partB", 27), # B-hearQ2(计时)-> B-recA2
        ("partB", 27): ("partB", 28), # B-recA2      -> 结束录音跳B-hearQ3(听1)
        ("partB", 28): ("partB", 29), # B-hearQ3(听1)-> B-hearQ3(听2)
        ("partB", 29): ("partB", 30), # B-hearQ3(听2)-> B-hearQ3(计时)
        ("partB", 30): ("partB", 31), # B-hearQ3(计时)-> B-recA3
        ("partB", 31): ("partB", 32), # B-recA3      -> 结束录音跳B-hearQ4(听1)
        ("partB", 32): ("partB", 33), # B-hearQ4(听1)-> B-hearQ4(听2)
        ("partB", 33): ("partB", 34), # B-hearQ4(听2)-> B-hearQ4(计时)
        ("partB", 34): ("partB", 35), # B-hearQ4(计时)-> B-recA4
        ("partB", 35): ("partB", 36), # B-recA4      -> 结束录音跳B-hearQ5(听1)
        ("partB", 36): ("partB", 37), # B-hearQ5(听1)-> B-hearQ5(听2)
        ("partB", 37): ("partB", 38), # B-hearQ5(听2)-> B-hearQ5(计时)
        ("partB", 38): ("partB", 39), # B-hearQ5(计时)-> B-recA5
        ("partB", 39): ("partC", 0),  # B-recA5      -> 结束录音跳C-intro
        # ---- Part C ----
        ("partC", 0): ("partC", 1),   # C-intro     -> C-keywords
        ("partC", 1): ("partC", 2),   # C-keywords  -> C-monologue1
        ("partC", 2): ("partC", 3),   # C-monologue1-> C-gap
        ("partC", 3): ("partC", 4),   # C-gap       -> C-monologue2
        ("partC", 4): ("partC", 5),   # C-monologue2-> C-prepRetell
        ("partC", 5): ("partC", 6),   # C-prepRetell-> C-recordPrep
        ("partC", 6): ("partC", 7),   # C-recordPrep-> C-record
        ("partC", 7): "FINISH",       # C-record    -> 结束录音批改
    }

    @staticmethod
    def _find_prev_checkpoint(checkpoints, phase, step):
        """在 checkpoints 表中，找同 phase 内 step < 当前 step 的最后一个 ●。

        找不到则回退到上一个 phase 的最后一个 ●。
        """
        prev_cp = None
        found_phase = False
        for cp_phase, cp_step, _cp_name in checkpoints:
            if cp_phase == phase:
                found_phase = True
                if cp_step < step:
                    prev_cp = (cp_phase, cp_step)
                else:
                    break  # 已超过当前 step，停止
            elif found_phase:
                break  # 已离开当前 phase
        if prev_cp:
            return prev_cp
        # 当前 phase 没有更早的 ● → 回到上一个 phase 最后一个 ●
        last_of_prev = None
        for cp_phase, cp_step, _cp_name in checkpoints:
            if cp_phase == phase:
                break
            last_of_prev = (cp_phase, cp_step)
        return last_of_prev

    @staticmethod
    def _find_reentry_checkpoint(checkpoints, phase, step):
        """在 checkpoints 表中，找同 phase 内 step <= 当前 step 的最后一个 ●。

        用于 _restore_progress：从保存位置往前找到最近的重进起点。
        """
        best_cp = None
        for cp_phase, cp_step, _cp_name in checkpoints:
            if cp_phase == phase:
                if cp_step <= step:
                    best_cp = (cp_phase, cp_step)
                else:
                    break
            elif best_cp is not None:
                break
        # 如果当前 phase 没有 ≤ step 的 ●（比如 partA step≥7 且 G 表只有 step=0），
        # 返回该 phase 第一个 ●（即从头开始）
        if best_cp is None:
            for cp_phase, cp_step, _cp_name in checkpoints:
                if cp_phase == phase:
                    best_cp = (cp_phase, cp_step)
                    break
        return best_cp

    def _first_b_record_index(self):
        """返回 Part B moments 中第一个录音点(record_q/record_a)的索引。"""
        moments = getattr(self, "_b_moments", [])
        for i, m in enumerate(moments):
            if m["t"] in ("record_q", "record_a"):
                return i
        return len(moments)

    def _enter_fullscreen(self):
        if sys.platform == "win32":
            self.main.showFullScreen()
        else:
            self.main.showMaximized()
        self._fullscreen = True

    def _restore_window(self):
        if self._fullscreen:
            self.main.showNormal()
            self._fullscreen = False

    def _update_skip_label(self):
        """根据是否正在录音，切换跳过按钮的文案与样式：
        - 录音中：显示「结束录音」（红色停止样式），点它 = 结束当前录音并前进到下一个点；
        - 非录音：显示「跳过」（橙色），点它 = 跳到下一个机读/录音点。
        仍是同一个按钮，不另开一个；模考模式该按钮隐藏，无需切换。"""
        if self.mode == "exam":
            return
        if getattr(self, "_is_recording", False):
            self.skip_btn.setText("结束录音")
            self.skip_btn.setStyleSheet(self._skip_qss(True))
        else:
            self.skip_btn.setText("跳过")
            self.skip_btn.setStyleSheet(self._skip_qss(False))

    def _update_nav_buttons(self):
        """根据模式与考试状态更新跳过/上一步按钮：
        - 模考模式：直接隐藏（用不了）；
        - 练习模式：始终显示，考试中启用、未考试时禁用。
        上一步按钮（练习模式）仅在以下 3 种情况禁用：
          1. 试音/准备阶段（mic phase）
          2. A-intro（Part A 开头介绍，step=0）
          3. 录音中
        其余所有页面（A 段其余步骤、B 段全部、C 段全部）上一步均可点。"""
        active = getattr(self, "_exam_active", False)
        rec = getattr(self, "_is_recording", False)
        # ❗开考后「开始练习/模考」按钮已无用（点了也不会重启），直接隐藏而不是置灰；
        #   回到未开考状态再显示。模考模式同样适用。
        self.start_btn.setVisible(not active)
        # 录音中：返回主页被进度条覆盖，只留「结束录音」按钮（模考也要走这一步，
        # 否则模考录音结束后返回主页会一直隐藏）
        self.back_btn.setVisible(not rec)
        if self.mode == "exam":
            self.skip_btn.setVisible(False)
            self.prev_btn.setVisible(False)
            return
        self.skip_btn.setVisible(True)
        # 录音中：上一步被进度条覆盖
        self.prev_btn.setVisible(not rec)
        # 跳过按钮：考试中始终可用；录音中它化身「结束录音」（见 _update_skip_label）
        self.skip_btn.setEnabled(active)
        # 上一步按钮：仅在 试音开头 / 首篇开头 / 录音中 禁用
        can_prev = active and not rec
        if can_prev:
            phase = getattr(self, "_current_phase", "")
            if phase == "mic":
                can_prev = False                      # 1. 试音/准备阶段
            elif phase == "partA" and self._cur_step() == 0 and self.mode != "special":
                can_prev = False                      # 2. A-intro 开头介绍
            elif self._prev_allowed_target(phase, self._cur_step()) is None:
                can_prev = False                      # 3. 已是首个选定篇目的开头（专项关键路径）
        self.prev_btn.setEnabled(can_prev)
        self._update_skip_label()

    def _mode_text(self):
        """当前模式的中文名（练习 / 模考 / 专项训练）。"""
        return self._MODE_TEXT.get(self.mode, "练习")

    def set_mode(self, mode, parts=None):
        """设置模式：
        - 'practice' 练习模式：可跳过 / 上一步，免试音（麦克风测试在首页右上角）；
        - 'exam'    模考模式：跳过 / 上一步 均禁用且隐藏，试音也不能跳过；
        - 'special' 专项训练：可跳过 / 上一步，免试音，只跑 parts 选定的篇目。"""
        self.mode = mode
        if mode == "special":
            if parts:
                self.selected_parts = set(parts)
        else:
            self.selected_parts = {"A", "B", "C"}   # 练习/模考永远是完整流程
        self.start_btn.setText("开始" + self._mode_text())
        self._apply_mode_chip()
        self._reset_page_state()

    # ---- 专项训练：篇目选择与流转 ----
    def _parts_key(self):
        """选定篇目的紧凑键（如 'AB' / 'C'），用于进度文件名区分不同组合。"""
        return "".join(sorted(self.selected_parts)) or "none"

    def _phase_selected(self, phase):
        """该阶段（partA/partB/partC）是否在本次训练范围内。非专项模式恒为 True。"""
        if self.mode != "special":
            return True
        return self._PART_LETTER.get(phase, "") in self.selected_parts

    def _first_selected_part(self):
        for ph in self._PART_ORDER:
            if self._phase_selected(ph):
                return ph
        return None

    def _next_selected_part_after(self, phase):
        """按 A→B→C 顺序，返回 phase 之后第一个被选定的篇目；没有则 None。"""
        seen = False
        for ph in self._PART_ORDER:
            if ph == phase:
                seen = True
                continue
            if seen and self._phase_selected(ph):
                return ph
        return None

    def _start_part_phase(self, phase):
        if phase == "partA":
            self._run_part_a()
        elif phase == "partB":
            self._run_part_b()
        elif phase == "partC":
            self._run_part_c()

    def _start_first_selected_part(self):
        """进入第一个选定篇目（专项模式开考入口；练习/模考等价于 Part A）。"""
        first = self._first_selected_part()
        if first is None:
            self._reset_page_state()
            FluentMessageDialog.warning(self, "专项训练", "请先选择要训练的篇目（A / B / C）")
            return
        self._start_part_phase(first)

    def _advance_after_part(self, phase):
        """某篇目正常走完后的去向：下一选定篇目，或结束考试。"""
        nxt = self._next_selected_part_after(phase)
        if nxt:
            self._start_part_phase(nxt)
        else:
            self.signal_finished.emit()

    def _prev_allowed_target(self, phase, step):
        """「上一步」目标（按选定篇目过滤）：目标篇目未选时继续向上找，
        找不到（已是首个选定篇目的开头）返回 None —— 按钮应置灰。"""
        prev = self._find_prev_checkpoint(self._PREV_CHECKPOINTS, phase, step)
        for _ in range(16):     # 表只有 11 行，16 次足够兜底防死循环
            if prev is None or self._phase_selected(prev[0]):
                return prev
            prev = self._find_prev_checkpoint(self._PREV_CHECKPOINTS, prev[0], prev[1])
        return None

    def start_exam(self):
        """从“开始”按钮触发：以全新状态开考（进度检查/恢复已在进入页面时处理）。"""
        self.pkg = self.main.current_package
        self.session = PracticeSession(self.pkg.meta.get("name", "练习"))
        self.start_btn.setEnabled(False)
        self._exam_active = True
        self._update_nav_buttons()
        if self.mode == "exam":
            self._enter_fullscreen()
            self._block_windows_key()
        if self.mode in ("special", "practice"):
            # 专项训练 / 练习：免试音，直接进入第一个选定篇目
            # （麦克风测试已移到首页右上角的独立入口，不再占开场流程）
            self._start_first_selected_part()
        else:
            # 仅模考保留「准备阶段 + 麦克风测试」
            self._prepare_phase()

    def _prepare_phase(self):
        self._current_phase = "mic"   # 开头试音阶段（准备 + 麦克风测试）
        author = self.pkg.meta.get("author", "")
        author_text = f"题目作者：{author}" if author else "题目作者：未知"
        self._prepare_text = f"{author_text}\n\n生活就像海洋，只有意志坚强的人才能到达彼岸。\nThis is an apple, I like apples, apples are good for our health."
        self.signal_update_display.emit("准备阶段", self._prepare_text)
        # 准备阶段朗读用原来的系统 SAPI5（中英混合文本，edge-tts 英文语音读不好中文）
        self._start_tts(
            "生活就像海洋，只有意志坚强的人才能到达彼岸。 This is an apple, I like apples, apples are good for our health.",
            self.signal_tts_ready,
            force_fallback=True
        )

    # ---- 麦克风测试 ----
    def _prepare_tts_done(self):
        self._mic_test()

    def _mic_test(self):
        test_text = self._prepare_text + "\n\n请说话，录音10秒..."
        self.signal_update_display.emit("麦克风测试", test_text)
        self._start_recording()
        self._set_timer(10, self._mic_test_playback)

    def _mic_test_playback(self):
        # 守卫：若已被跳过/导航离开 mic 阶段（_current_phase 不再是 "mic"），静默返回不弹窗
        if self._current_phase != "mic":
            return
        self._stop_recording()
        test_path = self._save_recording("mic_test")
        if os.path.exists(test_path):
            # 练习/模考统一：播放录音 → 弹窗确认 → 进入 Part A
            self._play_media_async(self._make_media(test_path), 100)
            reply = FluentMessageDialog.question(self, "麦克风测试", "录音回放中，麦克风是否正常？",
                                         QMessageBox.Yes | QMessageBox.No)
            self._stop_video()
            if reply == QMessageBox.Yes:
                try:
                    os.remove(test_path)
                except:
                    pass
                self.signal_update_display.emit("准备开始", "即将开始" + self._mode_text())
                self._set_timer(3, self._start_first_selected_part)
            else:
                try:
                    os.remove(test_path)
                except:
                    pass
                self._mic_test()
        else:
            FluentMessageDialog.warning(self, "错误", "录音失败，请检查设备")
            self._mic_test()

    def _play_media_async(self, media, volume=100):
        """起播一个媒体（统一走 mpv 同步快路径 `_mpv_sync_apply`）。

        方法名沿用了旧称（原来是为了"把装媒体/起播丢到后台线程"才叫 async）；
        mpv 下所有命令本来就是异步且亚毫秒返回的，主线程直接调用即可，
        实测套后台线程反而会在「视频→音频」切换时偶发原生崩溃（见 _mpv_sync_apply 注释）。
        """
        if self._teardown_done:
            return
        self._mpv_sync_apply(media, volume, None)

    def _player_play_then(self, media_path, callback):
        """回放音频，结束后回调（自动清理临时文件）。"""
        media = self._make_media(media_path)
        duration = 0
        try:
            duration = media.get_duration()
        except Exception:
            duration = 0
        # 至少给一个最短回放时间，避免 0 时长直接跳过
        wait_ms = max(1500, int(duration) + 300) if duration and duration > 0 else 3000
        self._play_media_async(media, 100)
        self._set_timer(wait_ms / 1000.0, lambda: self._on_playback_done(media_path, callback))

    def _on_playback_done(self, media_path, callback):
        self._stop_video()
        try:
            os.remove(media_path)
        except Exception:
            pass
        self.signal_update_display.emit("准备开始", "即将开始练习")
        callback()

    # ---- TTS 管理 ----
    def _start_tts(self, text, signal=None, force_fallback=False):
        """开始 TTS 朗读。force_fallback=True 时跳过 edge-tts，直接走系统 SAPI5。"""
        self._cancel_tts()
        self._tts_stop_event = threading.Event()
        self._tts_thread = threading.Thread(target=self._tts_runner, args=(text, signal, force_fallback))
        self._tts_thread.daemon = True
        self._tts_thread.start()

    def _keep_audio_display(self):
        """播音频前选显示页：已在「情景配图页」就保持不动（图片 + 文字继续挂着），
        其它情况照旧停在文本区。

        ❗Part B「听对话」播原文时原先会被强制切回 text_display，导致上一步
        「情景介绍」的图片突然消失（2026-11-07 录屏反馈）。这里改成只在
        「当前不是配图页」时才切，配图页由 _update_display() 统一管理。"""
        if self.display_stack.currentWidget() is not self.situation_display:
            self.display_stack.setCurrentWidget(self.text_display)

    def _speak_or_play_audio(self, text, audio_path, callback):
        """优先播放音频文件，否则用 TTS 朗读文本；播放/朗读结束后触发 callback。

        Part B / Part C 共用：有音频且文件存在 → mpv 播放（结束回调 _on_player_ended）；
        否则 → TTS 朗读（结束回调 _on_tts_next）。"""
        if audio_path and os.path.exists(audio_path):
            self._audio_callback = callback
            self._keep_audio_display()
            self._play_media_async(self._make_media(audio_path), 100)
        else:
            if audio_path:
                FluentMessageDialog.warning(self, "警告", "音频文件不存在，改用 TTS 朗读")
            self._set_tts_callback(callback)
            self._start_tts(text, self.signal_tts_next)

    # ---- 官方提示音播放 ----
    def _play_prompt_audio(self, name, callback):
        """播放 material/ 下的官方提示音 mp3，播完触发 callback。
        文件不存在时静默跳过直接 callback（不弹窗）。"""
        path = os.path.join("material", f"{name}.mp3")
        resolved = _resolve_resource_file(path)
        if resolved and os.path.isfile(resolved):
            self._audio_callback = callback
            self._keep_audio_display()
            self._play_media_async(self._make_media(resolved), 100)
        else:
            # 文件缺失时直接回调（不阻塞流程）
            callback()

    def _play_beep(self, callback):
        """播放滴声 di.mp3，结束后触发 callback。文件不存在则直接 callback。

        注意：滴声是「过场提示音」，播放时**不强制切换画面**——
        这样 Part A 模仿跟读在滴声期间仍能保持视频画面，
        Part B/C 也能保留滴声前已显示的录音准备界面。

        触发机制：用 di.mp3 的 duration 定时器直接触发 callback（di.mp3 只有
        约 470ms，播放器对这种极短音频的结束事件经常不发/延迟，
        纯靠事件会卡住，所以改用纯定时器 100% 兜底）。"""
        path = os.path.join("material", "di.mp3")
        resolved = _resolve_resource_file(path)
        if resolved and os.path.isfile(resolved):
            # 防重入：callback 只触发一次
            fired = [False]
            def fire_once():
                if not fired[0]:
                    fired[0] = True
                    callback()
            media = self._make_media(resolved)
            # 用 duration + 缓冲 定时器触发回调（不依赖 EndReached 事件）
            # 注：media 未解析时 get_duration() 通常返回 -1 → 走 1000ms 兜底（与原逻辑一致）
            try:
                duration_ms = media.get_duration()
            except Exception:
                duration_ms = 0
            self._play_media_async(media, 100)
            if duration_ms and duration_ms > 0:
                wait_ms = max(800, int(duration_ms) + 300)
            else:
                wait_ms = 1000  # 拿不到时长时给 1s 兜底
            QTimer.singleShot(wait_ms, fire_once)
        else:
            callback()

    def _tts_runner(self, text, signal, force_fallback=False):
        # 优先 edge-tts（神经网络语音）：生成 mp3 后回主线程用 mpv 播放，播完再触发 signal
        if not force_fallback and EDGE_TTS_AVAILABLE and text and text.strip():
            try:
                os.makedirs(TTS_EDGE_DIR, exist_ok=True)
            except Exception:
                pass
            out = os.path.join(TTS_EDGE_DIR, f"tts_{int(time.time()*1000)}_{threading.get_ident()}.mp3")
            if tts_generate_audio(text, out):
                self._tts_done_signal = signal
                self._tts_tmp_file = out
                self.signal_tts_file_ready.emit(out)
                return
        # 回退：系统 SAPI5 逐句朗读
        tts_speak_blocking(text, self._tts_stop_event)
        if signal:
            signal.emit()

    def _on_tts_file_ready(self, path):
        """主线程：播放 edge-tts 生成的音频，播完由 _on_player_ended 触发 _tts_file_done。"""
        if self._teardown_done:
            return
        if not path or not os.path.exists(path):
            # 文件异常，直接触发原信号继续流程
            sig = getattr(self, "_tts_done_signal", None)
            self._tts_done_signal = None
            if sig:
                sig.emit()
            return
        self._audio_callback = self._tts_file_done
        self._keep_audio_display()
        self._play_media_async(self._make_media(path), 100)

    def _tts_file_done(self):
        """edge-tts 音频播放完毕：清理临时文件，触发原 signal 继续流程。"""
        sig = getattr(self, "_tts_done_signal", None)
        self._tts_done_signal = None
        tmp = getattr(self, "_tts_tmp_file", None)
        self._tts_tmp_file = None
        if tmp:
            try:
                os.remove(tmp)
            except Exception:
                pass
        if sig:
            sig.emit()

    def _cancel_tts(self):
        if self._tts_stop_event:
            self._tts_stop_event.set()
            self._tts_stop_event = None

    def _set_tts_callback(self, callback):
        self._tts_next_callback = callback
        try:
            self.signal_tts_next.disconnect()
        except:
            pass
        self.signal_tts_next.connect(self._on_tts_next)

    def _on_tts_next(self):
        if self._teardown_done:
            return
        if self._tts_next_callback:
            cb = self._tts_next_callback
            self._tts_next_callback = None
            cb()

    # ---------- Part A ----------
    def _run_part_a(self):
        self._current_phase = "partA"
        self._step_index = 0
        video_path = self.pkg.partA_video_path
        if not video_path or not os.path.exists(video_path):
            FluentMessageDialog.critical(self, "错误", "Part A 视频文件不存在")
            self.abort_exam()
            return
        # 先给一个兜底时长，避免解析卡住时界面无响应
        self.video_duration = 60
        self._parse_media = self._make_media(video_path)
        # 异步解析，不阻塞主线程消息循环
        self._parse_media.parse_with_options(MPVC.PARSE_LOCAL, 5000)
        self.signal_update_display.emit("加载视频", "正在解析视频时长...")
        self._parse_attempts = 0
        self._parse_timer = QTimer(self)
        self._parse_timer.timeout.connect(self._check_video_duration)
        self._parse_timer.start(200)

    def _check_video_duration(self):
        if self._teardown_done:
            self._stop_parse_timer()
            return
        self._parse_attempts += 1
        dur_ms = -1
        try:
            dur_ms = self._parse_media.get_duration()
        except Exception:
            pass
        if dur_ms > 0 or self._parse_attempts >= 25:  # 解析成功或 5 秒超时
            if dur_ms > 0:
                dur_sec = dur_ms / 1000.0
                self.video_duration = int(dur_sec) if dur_sec == int(dur_sec) else int(dur_sec) + 1
            self._stop_parse_timer()
            self._parse_media = None
            self._exec_partA_step()

    def _stop_parse_timer(self):
        if getattr(self, "_parse_timer", None):
            self._parse_timer.stop()
            try:
                self._parse_timer.deleteLater()
            except Exception:
                pass
            self._parse_timer = None

    def _exec_partA_step(self):
        self._update_nav_buttons()  # 每步切换时刷新导航按钮（上一步/跳过可用态）
        idx = self._step_index
        # 进入非视频步骤时，确保视频已停并隐藏（修复离开视频步骤视频仍残留的问题）
        if idx not in (1, 7):
            self._stop_video()
        if idx == 0:
            # 开头介绍：播放官方录音（含中英双语）
            self.signal_update_display.emit("Part A Reading Aloud",
                "In this part, you are required to watch a video clip and read after the speaker.")
            self._play_prompt_audio("PartA-Intro", self._next_partA_step)
        elif idx == 1:
            self.signal_update_display.emit("观看视频", "请观看视频并注意发音")
            self._play_video_full()
            self._set_timer(self.video_duration)
        elif idx == 2:
            # 准备时问：播放官方录音（含中文"现在你有一分钟的准备时间..."）
            self.signal_update_display.emit("练习提示", "Now you have one minute to practice reading")
            self._play_prompt_audio("PartA-2", self._next_partA_step)
        elif idx == 3:
            self.signal_update_display.emit("阅读文本", "请默读准备 (60秒)")
            self._show_text(self.pkg.partA_hidden_text or "(无原文)")
            self._set_timer(60)
        elif idx == 4:
            # 听原文前提示：播放官方录音（"下面听原文，再听一遍录音..."）
            # 只显示提示文字，不提前展示原文（原文在下一步 idx=5 才出现）
            self.signal_update_display.emit("听原文前提示", "下面听原文，再听一遍录音。\nNow listen to the speaker once again...")
            self._play_prompt_audio("PartA-3", self._next_partA_step)
        elif idx == 5:
            self.signal_update_display.emit("听录音", "听视频原声，可看文本")
            self._show_text(self.pkg.partA_hidden_text or "(无原文)")
            self._play_video_audio_only()
            self._set_timer(self.video_duration)
        elif idx == 6:
            # 录音前提示：播放官方录音（含中文"现在开始录音"+英文）
            self.signal_update_display.emit("录音准备", "Now read as the speaker in the video")
            self._play_prompt_audio("PartA-4", self._next_partA_step)
        elif idx == 7:
            # 录音：先播滴声再开始录音
            self.signal_update_display.emit("模仿朗读", "请看着视频和字幕跟读")
            self._play_beep(lambda: self._begin_partA_record())
        else:
            self._stop_video()
            self._stop_recording()
            self.session.partA_recording = self._save_recording("PartA")
            self._advance_after_part("partA")

    def _begin_partA_record(self):
        """Part A 开始录音（滴声结束后调用）。"""
        self._play_video_silent()
        self._start_recording()
        self._set_timer(self.video_duration)

    def _next_partA_step(self):
        self._step_index += 1
        self._exec_partA_step()

    # ---------- Part B ----------
    def _run_part_b(self):
        self._current_phase = "partB"
        self._b_step = 0
        self._audio_callback = None
        # 把整个 Part B 拆成一系列「机读 / 录音 / 准备」小点，
        # 每个点都是一次「跳过 / 上一步」的目标，保证只前进/后退一步。
        self._b_moments = []
        # 0: 开头介绍 — 播放官方录音（完整文本，中英双语）
        self._b_moments.append({"t": "prompt", "main": "Part B Role Play",
                                "sub": "In this part, you are required to act as a role and complete the following tasks.",
                                "audio": "PartB-Intro"})
        self._b_moments.append({"t": "timer", "sec": 30, "main": "情景介绍", "sub": self.pkg.partB_situation or "(无)"})
        self._b_moments.append({"t": "tts", "main": "听对话", "sub": self.pkg.partB_situation or "(情景)",
                                "text": self.pkg.partB_listening_text,
                                "audio": self.pkg.partB_listening_audio})
        # 提问引导 — 播放官方录音（"下面你用英语提出三个问题..."）
        self._b_moments.append({"t": "prompt", "main": "提问引导",
                                "sub": "下面你用英语提出三个问题。\nPlease get ready to ask three questions in English.",
                                "audio": "PartB-1"})
        for idx, q in enumerate(self.pkg.partB_three_questions):
            self._b_moments.append({"t": "prep_q", "idx": idx, "main": f"准备提问 {idx+1}", "sub": q['cn_prompt']})
            # 提问录音：先播滴声再开始录音
            self._b_moments.append({"t": "record_q", "idx": idx, "main": f"请提问 {idx+1}", "sub": q['cn_prompt']})
            # 电脑回答：仿 C 拆成「播→过渡gap(5s)→重播」三页（与 C-monologue1/gap/monologue2 一致）
            self._b_moments.append({"t": "tts", "main": "电脑回答", "sub": "",
                                    "text": q['en_answer'], "audio": q.get('en_audio')})
            self._b_moments.append({"t": "timer", "sec": 5, "main": "电脑回答", "sub": ""})  # 静音gap：显示保持与上一页(电脑回答)一致，不显示(过渡)
            self._b_moments.append({"t": "tts", "main": "电脑回答", "sub": "",
                                    "text": q['en_answer'], "audio": q.get('en_audio')})
        # 回答引导 — 播放官方录音（对整段回答的总引导）
        self._b_moments.append({"t": "prompt", "main": "回答引导",
                                "sub": "下面你用英语回答五个问题。\nPlease get ready to answer five questions in English.",
                                "audio": "PartB-2"})
        for idx, a in enumerate(self.pkg.partB_five_answers):
            self._b_moments.append({"t": "tts", "main": f"请听第{idx+1}个问题",
                                    "sub": f"现在请准备回答第{idx+1}个问题。\nPlease get ready to answer question {idx+1}.",
                                    "text": a['en_question'], "audio": a.get('q_audio')})
            self._b_moments.append({"t": "tts", "main": f"请听第{idx+1}个问题",
                                    "sub": f"现在请准备回答第{idx+1}个问题。\nPlease get ready to answer question {idx+1}.",
                                    "text": a['en_question'], "audio": a.get('q_audio')})
            self._b_moments.append({"t": "timer", "sec": 10, "main": f"请听第{idx+1}个问题",
                                    "sub": f"现在请准备回答第{idx+1}个问题。\nPlease get ready to answer question {idx+1}."})
            # 回答录音：先播滴声再开始录音
            self._b_moments.append({"t": "record_a", "idx": idx,
                                    "main": f"请回答第{idx+1}个问题",
                                    "sub": f"现在请回答第{idx+1}个问题。\nPlease get ready to answer question {idx+1}."})
        self._exec_partB_step()

    def _exec_partB_step(self, replay=False):
        self._update_nav_buttons()  # 每步切换时刷新导航按钮
        if self._b_step >= len(self._b_moments):
            self._advance_after_part("partB")
            return
        self._exec_b_moment(self._b_moments[self._b_step], replay)

    def _exec_b_moment(self, m, replay=False):
        t = m["t"]
        if t == "prompt":
            # 播放官方提示音 mp3（PartB-Intro / PartB-1 / PartB-2）
            self.signal_update_display.emit(m["main"], m.get("sub", ""))
            self._play_prompt_audio(m["audio"], self._next_partB_step)
        elif t == "tts":
            self.signal_update_display.emit(m["main"], m.get("sub", ""))
            self._speak_or_play_audio(m.get("text", ""), m.get("audio"), self._next_partB_step)
        elif t == "timer":
            self.signal_update_display.emit(m["main"], m.get("sub", ""))
            self._set_timer(m["sec"], callback=self._next_partB_step)
        elif t == "prep_q":
            self.signal_update_display.emit(m["main"], m["sub"])
            self._set_timer(20, callback=self._next_partB_step)
        elif t == "record_q":
            idx = m["idx"]
            if replay:
                # 重进 / 上一步 落到提问录音点：先重播题目（准备提示），再滴声→录音
                self.signal_update_display.emit(f"准备提问 {idx+1}", m["sub"])
                self._set_timer(20, callback=lambda i=idx: self._play_beep(lambda ii=i: self._begin_b_record_now(ii, "q")))
            else:
                # 正常流程：先切到「请提问」录音界面，再播滴声→开始录音
                self.signal_update_display.emit(m["main"], m["sub"])
                self._play_beep(lambda i=idx: self._begin_b_record_now(i, "q"))
        elif t == "record_a":
            idx = m["idx"]
            if replay:
                # 先重播问题（请听第n个问题 + 重复提问），再滴声→录音
                self.signal_update_display.emit(f"请听第{idx+1}个问题",
                                                f"现在请准备回答第{idx+1}个问题。\nPlease get ready to answer question {idx+1}.")
                self._speak_or_play_audio(
                    self.pkg.partB_five_answers[idx]['en_question'],
                    self.pkg.partB_five_answers[idx].get('q_audio'),
                    lambda i=idx: self._replay_question_then_record(i))
            else:
                # 正常流程：先切到「请回答第n个问题」录音界面，再播滴声→开始录音
                self.signal_update_display.emit(m["main"], m["sub"])
                self._play_beep(lambda i=idx: self._begin_b_record_now(i, "a"))

    def _finish_b_record(self, idx, kind):
        self._stop_recording()
        if kind == "q":
            self.session.partB_slots[f"PartB_Q{idx+1}"] = self._save_recording(f"PartB_Q{idx+1}")
        else:
            self.session.partB_slots[f"PartB_A{idx+1}"] = self._save_recording(f"PartB_A{idx+1}")
        self._next_partB_step()

    def _begin_b_record_now(self, idx, kind):
        """Part B 滴声结束后实际开始录音（开始录音并计时 10 秒）。"""
        if kind == "q":
            self.signal_update_display.emit(f"请提问 {idx+1}", self.pkg.partB_three_questions[idx]['cn_prompt'])
        else:
            self.signal_update_display.emit(f"请回答第{idx+1}个问题",
                                            f"现在请回答第{idx+1}个问题。\nPlease get ready to answer question {idx+1}.")
        self._start_recording()
        self._set_timer(10, callback=lambda i=idx, k=kind: self._finish_b_record(i, k))

    def _begin_b_record(self, idx, kind):
        """兼容入口：直接开始录音（无滴声）。内部流程仍走 _begin_b_record_now。"""
        self._begin_b_record_now(idx, kind)

    def _replay_question_then_record(self, idx):
        """重播问题第二段（重复提问），结束后开始录音。"""
        self.signal_update_display.emit(f"请听第{idx+1}个问题",
                                        f"现在请准备回答第{idx+1}个问题。\nPlease get ready to answer question {idx+1}.")
        self._speak_or_play_audio(
            self.pkg.partB_five_answers[idx]['en_question'],
            self.pkg.partB_five_answers[idx].get('q_audio'),
            lambda i=idx: self._begin_b_record(i, "a"))

    def _next_partB_step(self):
        self._b_step += 1
        self._exec_partB_step()

    # ---------- Part C ----------
    def _run_part_c(self):
        self._current_phase = "partC"
        self._c_step = 0
        self._audio_callback = None
        self._exec_partC_step()

    def _exec_partC_step(self, replay=False):
        self._update_nav_buttons()  # 每步切换时刷新导航按钮
        s = self._c_step
        # 离开“听独白”步骤时停掉播放器，避免残留视频
        if s not in (2, 4):
            self._stop_video()
        if s == 0:
            # 开头介绍：播放官方录音（中英双语）
            self.signal_update_display.emit("Part C Retelling",
                "In this part, you are required to listen to a monologue and retell what you have heard.")
            self._play_prompt_audio("PartC-Intro", self._next_partC_step)
        elif s == 1:
            text = f"梗概：{self.pkg.partC_summary}\n关键词：{self.pkg.partC_keywords}"
            self.signal_update_display.emit("阅读梗概和关键词", text)
            self._set_timer(15)
        elif s == 2 or s == 4:
            text = f"梗概：{self.pkg.partC_summary}\n关键词：{self.pkg.partC_keywords}"
            self.signal_update_display.emit("听独白", text)
            if self.pkg.partC_source_type == "tts":
                self._set_tts_callback(self._next_partC_step)
                self._start_tts(self.pkg.partC_tts_text, self.signal_tts_next)
            else:
                if self.pkg.partC_audio_path and os.path.exists(self.pkg.partC_audio_path):
                    self._audio_callback = self._next_partC_step
                    self._keep_audio_display()
                    self._play_media_async(self._make_media(self.pkg.partC_audio_path), 100)
                elif (self.pkg.partC_tts_text or "").strip():
                    # 选了「上传音频」却没选文件、但填了故事全文 → 退回 TTS，别直接弹警告
                    self._set_tts_callback(self._next_partC_step)
                    self._start_tts(self.pkg.partC_tts_text, self.signal_tts_next)
                else:
                    FluentMessageDialog.warning(self, "警告", "Part C 音频文件不存在")
                    self._next_partC_step()
        elif s == 3:
            self._set_timer(5, self._next_partC_step)
        elif s == 5:
            self.signal_update_display.emit("准备复述 (60秒)", "")
            self._set_timer(60)
        elif s == 6:
            # 复述前提示：播"现在开始复述"官方录音（pre 页）
            self.signal_update_display.emit("录音准备",
                "请用你自己的话复述刚才听到的故事。\nRetell the story in your own words.")
            self._play_prompt_audio("PartC", self._next_partC_step)
        elif s == 7:
            # 复述录音：滴声 → 开始录音（record 页，截图2）
            self.signal_update_display.emit("请复述故事", "")
            self._play_beep(self._begin_c_record_now)
        else:
            self._stop_recording()
            self.session.partC_recording = self._save_recording("PartC")
            self.signal_finished.emit()

    def _on_player_playing(self):
        """（主线程）mpv 已加载并起播（file-loaded 事件）。

        ⚠️ 这是 `signal_player_playing` 的槽，**必须**跑在主线程：
        mpv 的 file-loaded 事件由 python-mpv 的事件线程发出，回调里不能直接碰 Qt。
        目前这里不需要做任何事（输入接管已在实例参数里关掉），保留钩子便于将来扩展。"""
        return

    def _on_player_ended(self):
        """（主线程）mpv 播放自然结束。

        ⚠️ 由 `signal_player_ended` 从 mpv 事件线程转发过来（靠 `eof-reached` 判定，
        见 _MpvPlayer._on_eof_reached）。绝不能在事件线程里直接 `QTimer.singleShot` ——
        那会创建"挂在 mpv 线程上的定时器"（该线程没有 Qt 事件循环），既刷
        `QObject::startTimer ...` 警告，又可能让后续步骤在错误线程操作界面而闪退。
        """
        if self._teardown_done:
            return
        # 避免在准备阶段等非视频阶段触发异常回调
        if not self._exam_active:
            return
        # Part B 机读音频 / Part C 独白音频 / edge-tts 朗读音频 播放完毕 → 触发下一步
        # （_audio_callback 仅在“只播音频”的路径被设置，视频播放结束不会误触发）
        if self._audio_callback:
            cb = self._audio_callback
            self._audio_callback = None
            QTimer.singleShot(0, cb)

    def _next_partC_step(self):
        self._c_step += 1
        self._exec_partC_step()

    def _begin_c_record_now(self):
        """Part C 滴声结束后实际开始复述录音（120 秒）。"""
        self.signal_update_display.emit("请复述故事", "")
        self._start_recording()
        self._set_timer(120)

    def _begin_c_record(self):
        """兼容入口：直接开始 Part C 复述录音（无提示音/滴声）。"""
        self._begin_c_record_now()

    # ---------- 计时器 ----------
    def _set_timer(self, seconds, callback=None):
        self._phase_end_time = time.time() + seconds
        # 录音阶段的分母从这里取真实秒数（_start_recording 会提前把 _rec_total 清零）。
        # 只在还没定过分母时写，避免阶段中途重设 timer 造成进度条跳动。
        if getattr(self, "_is_recording", False) and getattr(self, "_rec_total", 0.0) <= 0:
            self._rec_total = max(1.0, float(seconds))
        self._timer_callback = callback
        self.countdown_label.show()
        self.timer.start(100)

    def _on_tick(self):
        if self._teardown_done:
            return
        remaining = self._remaining_secs()   # 与底部录音进度条同一取整口径，避免相差 1 秒
        self.countdown_label.setText(f"剩余时间：{remaining} 秒")
        # 进度条由 40ms 独立定时器平滑刷新（见 _update_rec_progress），这里不再按整秒刷
        if time.time() >= self._phase_end_time:
            self.timer.stop()
            self.countdown_label.hide()
            if self._timer_callback:
                cb = self._timer_callback
                self._timer_callback = None
                cb()
            else:
                self._next_step_default()

    def _next_step_default(self):
        if self._current_phase == "partA":
            self._next_partA_step()
        elif self._current_phase == "partB":
            self._next_partB_step()
        elif self._current_phase == "partC":
            self._next_partC_step()

    # ---------- 录音点导航（跳过 / 上一步） ----------
    def _cur_step(self):
        if self._current_phase == "partA":
            return self._step_index
        if self._current_phase == "partB":
            return self._b_step
        if self._current_phase == "partC":
            return self._c_step
        return -1

    def _next_checkpoint(self, phase, step):
        """返回下一个「机读 / 录音 / 环节」点——只前进一步，绝不跳过多段。"""
        if phase == "partA":
            if step < 6:
                return ("partA", step + 1)
            return ("partB", 0)
        if phase == "partB":
            moments = getattr(self, "_b_moments", [])
            if step < len(moments) - 1:
                return ("partB", step + 1)
            return ("partC", 0)
        if phase == "partC":
            if step < 7:
                return ("partC", step + 1)
            return None
        return None

    def _prev_checkpoint(self, phase, step):
        """返回上一个检查点——用 H 列（_PREV_CHECKPOINTS）往上找最近的 ●。

        规则（来自 Excel 列 H「上一步落点」）：
          ↑ = 跳到往上最近的 ● 标记页
          无 = 录音中，不可上一步
        """
        return self._find_prev_checkpoint(self._PREV_CHECKPOINTS, phase, step)

    def _go_to_checkpoint(self, cp, replay=False):
        phase, step = cp
        if phase == "partA":
            self._current_phase = "partA"
            self._step_index = step
            self._exec_partA_step()
        elif phase == "partB":
            if step == 0 and self._current_phase != "partB":
                self._run_part_b()
            else:
                self._current_phase = "partB"
                self._b_step = step
                self._exec_partB_step(replay)
        else:
            if step == 0 and self._current_phase != "partC":
                self._run_part_c()
            else:
                self._current_phase = "partC"
                self._c_step = step
                self._exec_partC_step(replay)

    def _finalize_current_recording(self):
        """若当前正在录音，则保存（不丢弃），以便 跳过/上一步 不丢失已录内容。"""
        if not self._is_recording:
            return
        self._stop_recording()
        phase = self._current_phase
        if phase == "partA":
            self.session.partA_recording = self._save_recording("PartA")
        elif phase == "partB":
            moments = getattr(self, "_b_moments", [])
            if 0 <= self._b_step < len(moments):
                m = moments[self._b_step]
                if m["t"] == "record_q":
                    self.session.partB_slots[f"PartB_Q{m['idx']+1}"] = self._save_recording(f"PartB_Q{m['idx']+1}")
                elif m["t"] == "record_a":
                    self.session.partB_slots[f"PartB_A{m['idx']+1}"] = self._save_recording(f"PartB_A{m['idx']+1}")
        elif phase == "partC":
            self.session.partC_recording = self._save_recording("PartC")

    def _cleanup_for_nav(self):
        """跳转换段前，立即清理当前声画/计时/录音（不显示缓冲）。"""
        self.timer.stop()
        self.countdown_label.hide()
        self._timer_callback = None
        self._cancel_tts()
        self._tts_next_callback = None
        try:
            self.signal_tts_next.disconnect()
        except Exception:
            pass
        self._finalize_current_recording()
        self._stop_video()
        self._audio_callback = None
        # 清理未播完的 edge-tts 临时音频
        self._tts_done_signal = None
        tmp = getattr(self, "_tts_tmp_file", None)
        self._tts_tmp_file = None
        if tmp:
            try:
                os.remove(tmp)
            except Exception:
                pass

    def _skip_current(self):
        """跳过：跳到下一个录音点（0.4s 缓冲，不显示）。练习/专项可用。

        注：开场试音现在只有模考会走，而模考禁用跳过；mic 分支留作旧进度兜底。
        """
        if self.mode == "exam":
            return
        if self._current_phase not in ("mic", "partA", "partB", "partC"):
            return
        if self._navigating:
            return
        self._navigating = True
        self._cleanup_for_nav()
        QTimer.singleShot(400, self._skip_advance)

    def _skip_advance(self):
        try:
            if self._teardown_done or not self._exam_active:
                return
            if self._current_phase == "mic":
                # 练习/专项：跳过开头试音，直接进入首个选定篇目
                self._stop_recording()
                self._stop_video()
                self._start_first_selected_part()
                return
            # 按 Excel 第 9 列「跳过/结束录音」落点表前进
            target = self._SKIP_NEXT.get((self._current_phase, self._cur_step()))
            if target is None:
                # 兜底：沿用旧逻辑前进一步
                target = self._next_checkpoint(self._current_phase, self._cur_step())
            # 专项训练：跳过目标若落在未选篇目上，顺延到下一个选定篇目，或结束
            if isinstance(target, tuple) and not self._phase_selected(target[0]):
                nxt = self._next_selected_part_after(target[0])
                target = (nxt, 0) if nxt else "FINISH"
            if target is None or target == "FINISH":
                # 已是最后一页（C-record 结束录音批改），结束考试
                # 当前录音已在 _cleanup_for_nav 中保存
                self.signal_finished.emit()
                return
            self._go_to_checkpoint(target)
        finally:
            self._navigating = False

    def _prev_current(self):
        """上一步：跳到上一个检查点重新开始。练习/专项可用。
        准备阶段/录音中不可用（按钮已置灰，此处为守卫）。"""
        if self.mode == "exam":
            return
        if self._current_phase not in ("partA", "partB", "partC"):
            return
        if getattr(self, "_is_recording", False):
            return
        if self._navigating:
            return
        self._navigating = True
        self._cleanup_for_nav()
        QTimer.singleShot(400, self._prev_advance)

    def _prev_advance(self):
        try:
            if self._teardown_done or not self._exam_active:
                return
            prev = self._prev_allowed_target(self._current_phase, self._cur_step())
            if prev is None:
                return          # 已是首个选定篇目的开头，无法回退
            self._go_to_checkpoint(prev, replay=True)
        finally:
            self._navigating = False

    @pyqtSlot(str, str)
    def _update_display(self, main, sub):
        self.main_label.setText(main)
        self.sub_label.setText(sub)
        # 「情景介绍」(30s 自读) 与「听对话」(播放原文) 两步：题目包带了图片就
        # 「优先选择图片」——图片占主体、文字退到下方作补充，两步排版完全一致。
        # ❗只认这两个标题：三问 / 五答 / 提问引导等步骤要显示中文提示与问题，
        #   仍然走原来的大文本框（保持原样）。要扩范围往这个元组里加标题即可。
        # 图片无效 / 没配图时什么都不做，照旧走原来的文本页（老题目包零影响）。
        if main in ("情景介绍", "听对话"):
            img = getattr(self.pkg, "partB_situation_image", None)
            if img and os.path.isfile(img):
                if (getattr(self, "_situation_img_loaded", None) != img
                        or not self.situation_image_view.is_valid()):
                    self.situation_image_view.set_source(img)
                    self._situation_img_loaded = img
                if self.situation_image_view.is_valid():
                    self.display_stack.setCurrentWidget(self.situation_display)
                    self.situation_text_view.setText(
                        "" if sub in ("", "(无)", "(情景)") else sub)
                    self.sub_label.setText("")
                    return
        if "观看视频" in main or "模仿朗读" in main:
            self.display_stack.setCurrentWidget(self.video_container)
        else:
            self.display_stack.setCurrentWidget(self.text_display)
            self.text_display.setPlainText(sub if sub else main)

    # ---------- 视频控制（mpv 嵌入 Qt 的 video_frame）----------
    def _make_media(self, path_or_mrl):
        """创建 mpv 媒体对象（对应原 vlc.Media）。

        硬解已在 mpv 实例参数里全局关闭（`hwdec=no`，见 _MpvPlayer._ensure），
        所以这里不需要再逐媒体加 `:avcodec-hw=none`；保留 add_option 的调用是为了
        兼容既有写法（mpv 侧为空实现）。
        """
        m = self.player_backend.media_new(path_or_mrl)
        try:
            m.add_option(":avcodec-hw=none")
        except Exception:
            pass
        return m

    def _start_playback(self, media, silent=False, show_window=True):
        """统一播放入口（原 _start_vlc_playback，已随 VLC 一并改名）。

        show_window=True 时切换到视频区显示；False 时只播声音、停留在文本区。
        真正的动作都在 `_mpv_sync_apply()`：主线程同步完成「停旧 → 绑窗口 → 装新 → 起播」。
        mpv 的输入接管已在实例参数里关闭（input_default_bindings/input_vo_keyboard），
        所以不再需要任何"禁用视频子窗口输入"的 Win32 操作。"""
        if self._teardown_done:
            return
        self._mpv_sync_apply(media, 0 if silent else 100, show_window)

    def _delayed_set_volume(self, vol):
        """播放后延迟再设一次音量（teardown 守卫），防止被 mpv 起播流程覆盖。"""
        if self._teardown_done:
            return
        try:
            self.player.audio_set_volume(vol)
        except Exception:
            pass

    def _play_video_full(self):
        media = self._make_media(self.pkg.partA_video_path)
        self._start_playback(media, silent=False, show_window=True)

    def _play_video_audio_only(self):
        media = self._make_media(self.pkg.partA_video_path)
        self._start_playback(media, silent=False, show_window=False)
        self.display_stack.setCurrentWidget(self.text_display)

    def _play_video_silent(self):
        media = self._make_media(self.pkg.partA_video_path)
        self._start_playback(media, silent=True, show_window=True)

    # ---------- mpv 快路径：主线程同步完成「停旧 → 装新 → 起播」 ----------
    # ⚠️ 为什么 mpv 不走后台线程（这是本后端的关键设计）
    #   VLC 那套「停在一个线程、装媒体在另一个线程、主线程只等 50ms」是为了绕开
    #   libvlc 的阻塞/死锁；而 libmpv 的 loadfile / stop 都是**异步命令**，
    #   实测主线程耗时 0.1~1ms —— 再套线程反而出事：
    #   实测把 app 原来的双线程编排用于 mpv（一个线程 stop、另一个线程 loadfile）
    #   在「视频 → 音频」切换时会偶发原生崩溃 0xC0000005；
    #   改为主线程同步后连跑压测 0 崩溃（主线程最大间隔 74.9ms，>100ms 次数 0）。
    #   所以 mpv 后端统一走同步快路径。
    def _mpv_sync_apply(self, media=None, volume=100, show_window=None):
        """（mpv 专用，主线程）停旧 → 绑窗口 → 装新媒体 → 起播。media=None 即只停。"""
        if self._teardown_done:
            return
        p = self.player
        if show_window and self.display_stack.currentWidget() is not self.video_container:
            self.display_stack.setCurrentWidget(self.video_container)
        # 始终绑定 video_frame（即使该控件当前被隐藏）：mpv 手里有嵌入句柄，就绝不会另开独立窗口
        try:
            hwnd = int(self.video_frame.winId())
            if hwnd:
                p.set_hwnd(hwnd)
        except Exception:
            pass
        try:
            if p.get_state() in (MPVC.PLAYING, MPVC.PAUSED):
                p.audio_set_volume(0)
                p.stop()
                p.set_media(None)
        except Exception:
            pass
        if media is None:
            try:
                p.audio_set_volume(100)
            except Exception:
                pass
            return
        try:
            p.set_media(media)
            p.play()
            p.audio_set_volume(volume)
        except Exception as e:
            print(f"[MPV] 起播失败: {e}")
        # 起播后再补设一次音量（防被 mpv 起播流程覆盖）
        QTimer.singleShot(80, lambda v=volume: self._delayed_set_volume(v))

    def _stop_video(self):
        """停止播放（返回主页 / 上一步 / 跳过 都会走这里）。

        实际动作在 `_mpv_sync_apply(None)`：主线程同步「静音 → stop → 卸掉媒体 → 恢复音量」。

        ⚠️ 历史教训（保留以便将来别走回头路）：
          · mpv 的 stop 是**异步命令**，0.1~1ms 返回，主线程直接调用即可；
          · 曾经为 VLC 准备的「后台线程 stop + 主线程 done.wait(0.05)」在 mpv 上**有害** ——
            高频点击时 12 次 50ms 等待会把主线程累计拖到 410ms；
          · 更不能套用 VLC 那套「一个线程 stop、另一个线程 loadfile」的双线程编排，
            在「视频→音频」切换时会偶发原生崩溃 0xC0000005。
        """
        self._mpv_sync_apply(None)

    def release_player(self):
        """程序退出时释放播放后端。

        ⚠️ mpv 收尾规矩（实测）：terminate() 之后**必须**把引用置 None —— 保留引用会让
        进程卡在退出阶段不结束；另外不要用 mpv 的 loop-file（会导致卡住/段错误）。
        """
        try:
            self.player.release()
        except Exception:
            pass
        try:
            _shutdown_mpv()
        except Exception:
            pass

    def _show_text(self, text):
        self.text_display.setPlainText(text)
        self.display_stack.setCurrentWidget(self.text_display)

    # ---------- 录音控制 ----------
    def _start_recording(self):
        self._audio_frames = []
        self._is_recording = True
        # ❗分母不能在这里算：全项目所有 _start_recording() 都写在 _set_timer() 之前，
        #   此刻 self._phase_end_time 还是【上一阶段】的旧值（例如上一段 20s 的电脑回答），
        #   用它当分母会让本条进度条一起手就停在中间（10s 题看着像从 50% 开始）。
        #   这里先清零，交给紧随其后的 _set_timer() 用真实秒数填。
        self._rec_total = 0.0
        self._set_recording_foot(True)   # 底部按钮栏 → 倒计时进度条 + 结束录音（带过渡动画）
        self._update_skip_label()  # 录音开始：跳过按钮变为「结束录音」
        self._update_nav_buttons()  # 刷新可用态：录音中跳过按钮=结束录音，需可点
        def callback(indata, frames, time_info, status):
            if self._is_recording:
                self._audio_frames.append(indata.copy())
        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16', callback=callback)
        self._stream.start()
        if self.display_stack.currentWidget() != self.video_container:
            self.display_stack.setCurrentWidget(self.text_display)
            self.sub_label.setText("● 录音中…")
            self.sub_label.setStyleSheet("color:#C0392B; background:transparent;")

    def _stop_recording(self):
        self._is_recording = False
        self._set_recording_foot(False)  # 底部栏淡出进度条、淡入普通按钮栏
        self._update_skip_label()  # 录音结束：按钮恢复为「跳过」
        self._update_nav_buttons()  # 刷新可用态
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self.display_stack.currentWidget() == self.text_display:
            self.sub_label.setText("")
            self.sub_label.setStyleSheet(f"color:{D_SUB}; background:transparent;")

    def stop_recording(self):
        # 公开的停止入口（用于中途退出收尾），统一复用 _stop_recording 的实现
        self._stop_recording()

    def _save_recording(self, label):
        package_name = self.pkg.meta.get('name', 'unknown')
        safe_name = "".join(c for c in package_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
        if not safe_name:
            safe_name = "untitled"
        base_dir = os.path.join(RECORDINGS_DIR, safe_name)
        os.makedirs(base_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"{safe_name}_{label}_{ts}.wav"
        path = os.path.join(base_dir, fname)
        if self._audio_frames:
            data = np.concatenate(self._audio_frames)
            # 标准库 wave 写 PCM int16，等价于原 scipy.io.wavfile.write(path, RATE, int16_arr)
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)          # int16 = 2 字节
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(data.astype(np.int16).tobytes())
            return path
        return None

    # ---------- 考试结束与批改 ----------
    def _on_exam_finished(self):
        self._exam_active = False
        self.start_btn.setEnabled(True)
        self._stop_video()
        self._update_nav_buttons()
        # 正常结束也需退出全屏并解除 Windows 键屏蔽
        self._restore_window()
        self._unblock_windows_key()
        # 考试正常完成，清理进度文件
        self._clear_progress()
        if self.mode == "exam":
            FluentMessageDialog.information(self, "模考完成", "模考结束，即将进行离线批改。")
        else:
            FluentMessageDialog.information(self, self._mode_text() + "完成",
                                   self._mode_text() + "结束，即将进行离线批改。")
        self.run_evaluation()

    def run_evaluation(self):
        vosk_model = load_vosk_model()
        if not vosk_model:
            FluentMessageDialog.warning(self, "批改", "Vosk 模型不可用，录音已保存，稍后可重新批改。")
            self._save_history()
            return
        recs = {
            "partA": self.session.partA_recording,
            "partB": self.session.partB_slots,
            "partC": self.session.partC_recording,
        }
        selection = None
        if self.mode == "special":
            sel = self.selected_parts
            selection = {
                'partA': 'A' in sel,
                'partB_three': {i: ('B' in sel) for i in range(len(self.pkg.partB_three_questions))},
                'partB_five': {i: ('B' in sel) for i in range(len(self.pkg.partB_five_answers))},
                'partC': 'C' in sel,
            }
        ev = grade_with_progress(self, recs, self.pkg, vosk_model, selection=selection)
        if ev is None:
            # 批改异常：录音已落盘，存一次无评分历史，稍后可重批
            self._save_history()
            return
        self.session.evaluation = ev
        if self.mode == "special":
            # 剥离未训练篇目的占位结果，详情页/总分只反映本次训练的篇目
            if 'A' not in self.selected_parts:
                ev.pop('partA', None)
            if 'B' not in self.selected_parts:
                ev.pop('partB_three', None)
                ev.pop('partB_five', None)
            if 'C' not in self.selected_parts:
                ev.pop('partC', None)
        self._save_history()
        FluentMessageDialog.information(self, "批改完成", "练习记录与参考批改已保存至历史记录。")

    def _save_history(self):
        os.makedirs(HISTORY_DIR, exist_ok=True)
        history = {
            "package": self.pkg.meta.get("name", ""),
            # 原包路径：详情页「原文回放」在 temp_dir 已失效（重启程序）后，
            # 靠它懒解压重新定位包内媒体（找不到时回放行会提示）
            "package_file": str(self.pkg.meta.get("package_file") or ""),
            "mode": self.mode,
            "parts": sorted(self.selected_parts) if self.mode == "special" else ["A", "B", "C"],
            "timestamp": self.session.timestamp.isoformat(),
            "recordings": {
                "partA": self.session.partA_recording,
                "partB": self.session.partB_slots,
                "partC": self.session.partC_recording
            },
            "evaluation": self.session.evaluation,
            "package_data": self.pkg.to_dict()
        }
        fname = f"history_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(os.path.join(HISTORY_DIR, fname), 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2, ensure_ascii=False, default=str)

# ------------------ 题目库（WakuDemo 创意工坊「对外只读接口」） ------------------
# ⚠️ 共用只读账号 KEY：WakuDemo 创意工坊对外只读接口凭证，所有用户共享同一把（单号）。
#    只用于拉列表 / 取下载直链，无任何写权限；接口只返回 state=Approved 的作品。
WS_API_BASE = "https://wakudemo.cn/api/v1/external/workshop"
WS_GAME_ID  = "101818"
WS_KEY      = "waku_ws_c88eb836f7010edcd18886956b38d4c0d96f4670a3095ada4072fe54ca50f2df"
WS_PAGE_SIZE = 20   # 列表接口单页条数（题库页按「加载更多」翻页，避免一次拉满）


def _workshop_zip_path(title):
    """题库下载目录中，某题目（按标题）对应的本地 .zip 完整路径。

    下载落盘与「是否已下载」检测共用同一套命名规则，保证一致。
    """
    safe = re.sub(r'[\\/:*?"<>|\r\n]+', '_', title or "package").strip() or "package"
    return os.path.join(WORKSHOP_DIR, f"{safe}.zip")


class QuestionBankLoader(QThread):
    """后台拉取创意工坊题目列表 / 下载题目包。

    沿用 UpdateChecker 的「QThread + urllib.request」后台网络线程模式（App 内未用 requests）。
    只读接口必须带 `X-Workshop-Key` 请求头；下载直链（COS 上海签名 url）有效期 300s，拿直链后 GET 不再需要 key。
    """
    got_list = pyqtSignal(list, int)          # items, total
    list_failed = pyqtSignal(str)
    got_download = pyqtSignal(str)            # 落盘后的本地 .zip 路径
    download_failed = pyqtSignal(str)
    download_progress = pyqtSignal(int, int)  # 已下载字节, 总字节(0=未知)

    def __init__(self, mode, item=None, page=1, parent=None):
        super().__init__(parent)
        self.mode = mode                      # "list" | "download"
        self.item = item or {}
        self.page = page                      # list 模式：要拉的页码（1 起）

    def _get_json(self, url, with_key=True):
        headers = {"User-Agent": f"SoloTalk/{APP_VERSION}"}
        if with_key:
            headers["X-Workshop-Key"] = WS_KEY
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_bytes_to_file(self, url, out_dir):
        """流式下载到 out_dir 下的 .part 临时文件，边下边算 sha256，返回 (tmp_path, sha256_hex)。

        ⚠️ .part 必须落在**目标目录内**（与最终 .zip 同盘），否则 `os.replace` 会报
        WinError 17「系统无法将文件移到不同的磁盘驱动器」（%TEMP% 在 C:，题库目录可能在 G:）。
        """
        req = urllib.request.Request(url, headers={"User-Agent": f"SoloTalk/{APP_VERSION}"})
        total = 0
        h = hashlib.sha256()
        tmp = os.path.join(
            out_dir,
            f".solotalk_dl_{os.getpid()}_{int(time.time() * 1000)}.part",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                try:
                    total = int(resp.headers.get("Content-Length", "0") or "0")
                except ValueError:
                    total = 0
                downloaded = 0
                with open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
                        h.update(chunk)
                        downloaded += len(chunk)
                        self.download_progress.emit(downloaded, total)
        except Exception:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            raise
        return tmp, h.hexdigest()

    def run(self):
        try:
            if self.mode == "list":
                url = (f"{WS_API_BASE}/games/{WS_GAME_ID}/items"
                       f"?page={self.page}&size={WS_PAGE_SIZE}")
                data = self._get_json(url)
                items = data.get("items", [])
                total = data.get("total", len(items))
                self.got_list.emit(items, total)
            elif self.mode == "download":
                item_id = self.item["id"]
                url = f"{WS_API_BASE}/games/{WS_GAME_ID}/items/{item_id}/download"
                info = self._get_json(url)
                dl_url = info.get("url")
                if not dl_url:
                    raise ValueError("接口未返回下载直链")
                expected_sha = (info.get("sha256") or "").strip().lower()
                # 目标目录先建好，.part 直接下到该目录内 → 同盘，os.replace 不会跨盘失败
                out_dir = WORKSHOP_DIR
                os.makedirs(out_dir, exist_ok=True)
                path = _workshop_zip_path(self.item.get("title"))
                tmp, actual_sha = self._get_bytes_to_file(dl_url, out_dir)
                if expected_sha and actual_sha != expected_sha:
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
                    raise ValueError("下载文件 sha256 校验失败（可能被篡改或下载不完整）")
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except OSError:
                    pass
                os.replace(tmp, path)
                self.got_download.emit(path)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if self.mode == "list":
                self.list_failed.emit(msg)
            else:
                self.download_failed.emit(msg)


class _FadeTextButton(QWidget):
    """自定义按钮：常态显示 base_text，悬停时**平滑交叉淡化**切换为 hover_text，点击触发回调。

    用于题库页「已下载」按钮：悬停文字平滑切换为「重新下载」。
    实现：自绘 `paintEvent` + 自定义 `fade` 属性(0→1) + `QPropertyAnimation`。
    ⚠️ 刻意**不用 QGraphicsOpacityEffect** —— 它在 QScrollArea 中滚出再滚回会整块消失
       （Qt 已知的重绘 bug，用户实测「触发动画后滚动回去按钮不见了」）。
    """

    def __init__(self, base_text, hover_text, bg, border, text_color, on_click, parent=None):
        super().__init__(parent)
        self._base_text = base_text
        self._hover_text = hover_text
        self._bg = QColor(bg)
        self._bd = QColor(border)
        self._fg = QColor(text_color)
        self._fade = 0.0            # 0 = 显示 base，1 = 显示 hover
        self._on_click = on_click
        self.setCursor(Qt.PointingHandCursor)
        _bind_font(self, 13)        # 让 self.font() 就是 13px 界面字体，供 paintEvent 用
        self._anim = QPropertyAnimation(self, b"fade", self)
        self._anim.setDuration(180)
        self._anim.setEasingCurve(QEasingCurve.InOutQuad)

    # 自定义动画属性：改值即触发重绘
    def _get_fade(self):
        return self._fade

    def _set_fade(self, value):
        self._fade = float(value)
        self.update()

    fade = pyqtProperty(float, _get_fade, _set_fade)

    def _animate(self, to_hover):
        self._anim.stop()
        self._anim.setStartValue(self._fade)
        self._anim.setEndValue(1.0 if to_hover else 0.0)
        self._anim.start()

    def enterEvent(self, event):
        self._animate(True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._animate(False)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._on_click:
            self._on_click()
        super().mousePressEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = self.rect().adjusted(1, 1, -1, -1)
        p.setPen(QPen(self._bd, 1))
        p.setBrush(self._bg)
        p.drawRoundedRect(rect, 8, 8)
        p.setFont(self.font())
        p.setPen(self._fg)
        p.setOpacity(1.0 - self._fade)
        p.drawText(self.rect(), Qt.AlignCenter, self._base_text)
        p.setOpacity(self._fade)
        p.drawText(self.rect(), Qt.AlignCenter, self._hover_text)
        p.end()


def _natural_sort_key(text):
    """自然排序键：标题里的数字段按【数值】比较（「套题3」排在「套题27」前），而非字典序。

    做法：把标题按「连续数字」切成交替的 文本/数字 段（奇数为数字段），数字段转 int
    参与比较、文本段转小写。返回 (flag, num, low_text) 三元组列表，flag 保证文本段与
    数字段不会跨类型比较崩溃（同一字符串内文本/数字严格交替且以文本开头）。
    """
    parts = re.split(r'([0-9]+)', str(text or ""))
    key = []
    for i, seg in enumerate(parts):
        if i % 2 == 1:          # 数字段（re.split 捕获组落在奇数位）
            key.append((1, int(seg), ""))
        else:                   # 文本段
            key.append((0, 0, seg.lower()))
    return key


class QuestionBankPage(QWidget):
    """题目库页：拉取 WakuDemo 创意工坊共享题目包列表，点击即可下载并导入本地练习。

    只读接口拉不到自己私有的未审核作品（只回传 state=Approved），符合「共享题库」定位。
    顶部横幅 + 底部说明均提示「更多题目请移步 QQ 群」。
    """

    # 设计 token（与 HomePage 同源配色）
    ACCENT      = "#66CCFF"
    ACCENT_DEEP = "#0A9BE0"
    ACCENT_SOFT = "#E8F6FF"
    BG_TOP      = "#F7FBFF"
    BG_BOT      = "#EDF6FC"
    CARD_BG     = "#FFFFFF"
    CARD_BD     = "#E3ECF3"
    TEXT        = "#1A2B3C"
    TEXT_SUB    = "#7A8A9A"
    # 2×2 网格图标 = 「题库 / 应用库」语义
    ICON_BANK   = ["M4 5h7v6H4z", "M13 5h7v6h-7z", "M4 13h7v6H4z", "M13 13h7v6h-7z"]

    def __init__(self, main_window):
        super().__init__()
        self.main = main_window
        self.setObjectName("bankRoot")
        self.setStyleSheet(
            f"#bankRoot {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f" stop:0 {self.BG_TOP}, stop:1 {self.BG_BOT}); }}")
        # QWidget 子类默认不绘制 QSS 背景 → 渐变被主窗口 #f5f6fa 透出；开启后才能正确画出页面渐变
        self.setAttribute(Qt.WA_StyledBackground, True)
        self._items = []
        self._loaded = False
        self._page = 0            # 已加载到第几页
        self._total = 0           # 接口报告的总条数
        self._more_btn = None     # 「加载更多」按钮
        self.sort_by_title = False  # 题库列表是否按标题排序（操作条切换）

        root = QVBoxLayout(self)
        root.setContentsMargins(32, 24, 32, 20)
        root.setSpacing(14)

        # ── 标题行（左：标题 + 副标题；右上角：返回主页）──
        head = QHBoxLayout()
        head.setSpacing(12)
        head_left = QVBoxLayout()
        head_left.setSpacing(2)
        title = QLabel("题目库")
        _bind_font(title, 22, medium=True)
        title.setStyleSheet(f"color:{self.TEXT}; background:transparent;")
        sub = QLabel("来自 WakuDemo 创意工坊的共享题目包 · 联网即可下载导入")
        _bind_font(sub, 13)
        sub.setStyleSheet(f"color:{self.TEXT_SUB}; background:transparent;")
        head_left.addWidget(title)
        head_left.addWidget(sub)
        head.addLayout(head_left, 1)
        self.back_btn = QPushButton("返回主页")
        self.back_btn.setCursor(Qt.PointingHandCursor)
        _bind_font(self.back_btn, 13)
        self.back_btn.setStyleSheet(
            f"QPushButton {{ background:{self.CARD_BG}; border:1px solid {self.CARD_BD};"
            f" border-radius:8px; padding:8px 16px; color:{self.TEXT}; }}"
            f"QPushButton:hover {{ background:{self.ACCENT_SOFT}; color:{self.ACCENT_DEEP}; }}")
        self.back_btn.clicked.connect(lambda: self.main.go_to(self.main.home_page))
        head.addWidget(self.back_btn, 0, Qt.AlignTop)
        root.addLayout(head)

        # ── 操作条 ──
        bar = QHBoxLayout()
        bar.setSpacing(10)
        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.setCursor(Qt.PointingHandCursor)
        _bind_font(self.refresh_btn, 13)
        self.refresh_btn.setStyleSheet(
            f"QPushButton {{ background:{self.CARD_BG}; border:1px solid {self.CARD_BD};"
            f" border-radius:8px; padding:8px 16px; color:{self.ACCENT_DEEP}; }}"
            f"QPushButton:hover {{ background:{self.ACCENT_SOFT}; }}")
        self.refresh_btn.clicked.connect(self.load_list)
        bar.addWidget(self.refresh_btn)
        self.status_lbl = QLabel("")
        _bind_font(self.status_lbl, 12)
        self.status_lbl.setStyleSheet(f"color:{self.TEXT_SUB}; background:transparent;")
        bar.addWidget(self.status_lbl)
        bar.addStretch(1)
        # 按标题排序开关：默认按接口顺序，点击后按标题升序重排（再点恢复）
        self.sort_btn = QPushButton("按标题排序")
        self.sort_btn.setCursor(Qt.PointingHandCursor)
        _bind_font(self.sort_btn, 13)
        self.sort_btn.setStyleSheet(
            f"QPushButton {{ background:{self.CARD_BG}; border:1px solid {self.CARD_BD};"
            f" border-radius:8px; padding:8px 16px; color:{self.ACCENT_DEEP}; }}"
            f"QPushButton:hover {{ background:{self.ACCENT_SOFT}; }}")
        self.sort_btn.clicked.connect(self._toggle_sort)
        bar.addWidget(self.sort_btn)
        root.addLayout(bar)

        # ── QQ 群提示横幅 ──
        root.addWidget(self._make_qq_banner())

        # ── 列表区（可滚动）──
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("QScrollArea { background:transparent; border:none; }")
        # 视口默认是 Fusion 的 #EFEFEF 灰，会盖在页面渐变之上形成色差 —— 必须一并透明
        scroll.viewport().setStyleSheet("background:transparent;")
        self.list_widget = QWidget()
        self.list_lay = QVBoxLayout(self.list_widget)
        self.list_lay.setContentsMargins(0, 0, 0, 0)
        self.list_lay.setSpacing(12)
        self.list_lay.addStretch(1)
        scroll.setWidget(self.list_widget)
        root.addWidget(scroll, 1)

        # ── 底部说明 ──
        foot = QLabel("更多题目请移步 QQ 群（群号 1091799764）。题库内容由创作者上传，"
                      "下载后请自行核对题目质量；导入后即进入练习模式。")
        _bind_font(foot, 12)
        foot.setStyleSheet(f"color:{self.TEXT_SUB}; background:transparent;")
        foot.setWordWrap(True)
        root.addWidget(foot)

        # ── 后台线程（懒创建，避免重复实例）──
        self.loader = None

    # ---------------- 组件 ----------------
    def _make_qq_banner(self):
        banner = QFrame()
        banner.setObjectName("bankQqBanner")
        banner.setStyleSheet(
            f"#bankQqBanner {{ background:{self.ACCENT_SOFT}; border:1px solid {self.ACCENT};"
            f" border-radius:10px; padding:6px 8px; }}")
        lay = QHBoxLayout(banner)
        lay.setContentsMargins(12, 6, 12, 6)
        lay.setSpacing(10)
        icon = QLabel()
        icon.setPixmap(_svg_pixmap(self.ICON_BANK, self.ACCENT_DEEP, 22))
        icon.setFixedSize(24, 24)
        icon.setStyleSheet("background:transparent;")
        lay.addWidget(icon)
        txt = QLabel()
        _bind_font(txt, 13, medium=True)
        txt.setOpenExternalLinks(True)
        txt.setTextFormat(Qt.RichText)
        txt.setText(
            '更多题目或想上传题目，请进 QQ 群（群号 1091799764）<br>'
            '上传也可登录 <a href="https://wakudemo.cn/creator/workshop" '
            'style="color:#0A9BE0; text-decoration:underline;">waku 平台</a> '
            '在“创意工坊”处上传'
        )
        txt.setStyleSheet(f"color:{self.ACCENT_DEEP}; background:transparent;")
        lay.addWidget(txt)
        link = QPushButton("加入 QQ 群")
        link.setCursor(Qt.PointingHandCursor)
        _bind_font(link, 13)
        link.setStyleSheet(
            f"QPushButton {{ background:{self.ACCENT_DEEP}; border:none; border-radius:8px;"
            f" padding:7px 14px; color:#FFFFFF; }}"
            f"QPushButton:hover {{ background:#0b8bc9; }}")
        link.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(MorePage.QQ_JOIN_URL)))
        lay.addWidget(link)
        lay.addStretch(1)
        return banner

    def _fmt_size(self, n):
        try:
            n = int(n)
        except (TypeError, ValueError):
            return "未知大小"
        if n < 1024:
            return f"{n} B"
        if n < 1024 * 1024:
            return f"{n / 1024:.1f} KB"
        return f"{n / 1024 / 1024:.1f} MB"

    def _fmt_date(self, s):
        if not s:
            return ""
        # 接口返回 ISO 时间串，尽量截到「日期 时间」
        s = s.replace("T", " ").replace("Z", "")
        return s[:19] if len(s) >= 19 else s

    def _check_local(self, item):
        """仅按**文件名**判断本地下载状态（不在这里做哈希校验）。

        返回 ("downloaded"|"missing", path)。
        哈希校验的时机见 `import_local`：只在用户从「已下载」项点「开始练习」进入时才校验，
        校验失败提示重新下载；而文件名检测只是决定按钮显示「已下载」还是「下载并导入」。
        """
        path = _workshop_zip_path(item.get("title"))
        return ("downloaded", path) if os.path.isfile(path) else ("missing", path)

    # ---------------- 数据加载 ----------------
    def load_list(self):
        """整表刷新：清空并从第 1 页重新拉取。"""
        self._items = []
        self._page = 0
        self._total = 0
        self.status_lbl.setText("正在拉取题目库…")
        self.refresh_btn.setEnabled(False)
        self._clear_list()
        self._fetch_page(1, append=False)

    def load_more(self):
        """加载下一页，追加到列表末尾。"""
        self.refresh_btn.setEnabled(False)
        self.status_lbl.setText("正在加载更多…")
        self._fetch_page(self._page + 1, append=True)

    def _fetch_page(self, page, append):
        loader = QuestionBankLoader("list", page=page)
        loader.got_list.connect(
            lambda items, total, p=page, a=append: self._on_list(items, total, p, a))
        loader.list_failed.connect(
            lambda msg, p=page, a=append: self._on_list_error(msg, p, a))
        loader.finished.connect(lambda: self.refresh_btn.setEnabled(True))
        loader.start()
        self.loader = loader

    def _on_list(self, items, total, page, append):
        self._loaded = True
        self._total = total
        self._page = page
        if append:
            self._items.extend(items)
        else:
            self._items = list(items)
        self._render_items()

    def _toggle_sort(self):
        """切换「按标题排序」：开→按标题升序重排，关→恢复接口原始顺序。"""
        self.sort_by_title = not self.sort_by_title
        if self.sort_by_title:
            self.sort_btn.setText("取消标题排序")
            self.sort_btn.setStyleSheet(
                f"QPushButton {{ background:{self.ACCENT_DEEP}; border:none;"
                f" border-radius:8px; padding:8px 16px; color:#FFFFFF; }}"
                f"QPushButton:hover {{ background:#0b8bc9; }}")
        else:
            self.sort_btn.setText("按标题排序")
            self.sort_btn.setStyleSheet(
                f"QPushButton {{ background:{self.CARD_BG}; border:1px solid {self.CARD_BD};"
                f" border-radius:8px; padding:8px 16px; color:{self.ACCENT_DEEP}; }}"
                f"QPushButton:hover {{ background:{self.ACCENT_SOFT}; }}")
        self._render_items()

    def _render_items(self):
        """按 self._items 重建整张列表，并**重新检测**每条的本地下载状态。

        每次进入题库页 / 刷新都会走到这里：卡片按钮由「下载并导入」变为「已下载」，
        退出练习再回来状态即可自动更新（不联网，纯本地文件检测）。
        开启「按标题排序」时，仅渲染顺序按标题升序排列（不动 self._items 原始数据）。
        """
        self._clear_list()
        self._remove_more_btn()
        items = sorted(self._items, key=lambda it: _natural_sort_key(it.get("title"))) \
            if self.sort_by_title else self._items
        if not items:
            self.status_lbl.setText("题库暂无可下载题目（需联网且审核通过后才会出现在此）")
            self._add_empty_hint()
            return
        # 每条只检测一次（避免重复算 sha256），结果同时用于按钮态与统计
        checks = [self._check_local(it) for it in items]
        for it, (state, _p) in zip(items, checks):
            self._add_card(it, state)
        done = sum(1 for s, _ in checks if s == "downloaded")
        extra = f" · 已下载 {done} 个" if done else ""
        self.status_lbl.setText(
            f"共 {self._total} 个题目包（已显示 {len(items)} 个{extra}）")
        if len(self._items) < self._total:
            self._add_more_btn(self._total - len(self._items))

    def _on_list_error(self, msg, page=1, append=False):
        # 401 / 超时 / 断网 等
        self.status_lbl.setText("")
        if append:
            # 已加载的卡片保留，只提示这次翻页失败
            FluentMessageDialog.warning(self, "加载失败", f"加载更多失败：\n{msg}")
        else:
            self._add_error_hint(msg)

    # ---------------- 列表渲染 ----------------
    def _clear_list(self):
        # stretch 是最后一个（index = count-1），其余 widget 全部移除并销毁
        while self.list_lay.count() > 1:
            w = self.list_lay.takeAt(0).widget()
            if w:
                w.deleteLater()
        self._more_btn = None

    def _add_more_btn(self, remaining):
        btn = QPushButton(f"加载更多（还有 {remaining} 个）")
        btn.setCursor(Qt.PointingHandCursor)
        _bind_font(btn, 13)
        btn.setStyleSheet(
            f"QPushButton {{ background:{self.CARD_BG}; border:1px solid {self.CARD_BD};"
            f" border-radius:8px; padding:10px 16px; color:{self.ACCENT_DEEP}; }}"
            f"QPushButton:hover {{ background:{self.ACCENT_SOFT}; }}")
        btn.clicked.connect(self.load_more)
        self.list_lay.insertWidget(self.list_lay.count() - 1, btn)
        self._more_btn = btn

    def _remove_more_btn(self):
        btn = getattr(self, "_more_btn", None)
        if btn is not None:
            try:
                self.list_lay.removeWidget(btn)
                btn.deleteLater()
            except RuntimeError:
                pass
            self._more_btn = None

    def _add_empty_hint(self):
        hint = QLabel("暂无题目。可在 WakuDemo 创意工坊上传自己的题目包，审核通过后即会出现在这里。")
        _bind_font(hint, 13)
        hint.setStyleSheet(f"color:{self.TEXT_SUB}; background:transparent;")
        hint.setWordWrap(True)
        self.list_lay.insertWidget(0, hint)

    def _add_error_hint(self, msg):
        box = QFrame()
        box.setObjectName("bankErr")
        box.setStyleSheet(
            f"#bankErr {{ background:#FFF1F0; border:1px solid #FFCCC7; border-radius:10px;"
            f" padding:14px 16px; }}")
        lay = QVBoxLayout(box)
        lay.setSpacing(6)
        t = QLabel("拉取题目库失败")
        _bind_font(t, 14, medium=True)
        t.setStyleSheet("color:#cf1322; background:transparent;")
        m = QLabel(msg)
        _bind_font(m, 12)
        m.setStyleSheet("color:#7a3b38; background:transparent;")
        m.setWordWrap(True)
        h = QLabel("请检查网络后点「刷新」重试。只读接口需联网，且服务器偶发超时属正常现象。")
        _bind_font(h, 12)
        h.setStyleSheet("color:#7a3b38; background:transparent;")
        h.setWordWrap(True)
        lay.addWidget(t)
        lay.addWidget(m)
        lay.addWidget(h)
        self.list_lay.insertWidget(0, box)

    def _add_card(self, item, state=None):
        if state is None:
            state, _p = self._check_local(item)
        card = QFrame()
        card.setObjectName("bankCard")
        card.setStyleSheet(
            f"#bankCard {{ background:{self.CARD_BG}; border:1px solid {self.CARD_BD};"
            f" border-radius:12px; padding:14px 16px; }}")
        row = QHBoxLayout(card)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(14)

        # 左：图标
        ic = QLabel()
        ic.setFixedSize(40, 40)
        ic.setAlignment(Qt.AlignCenter)
        ic.setStyleSheet(
            f"background:{self.ACCENT_SOFT}; border-radius:20px; border:none;")
        ic.setPixmap(_svg_pixmap(self.ICON_BANK, self.ACCENT_DEEP, 22))
        row.addWidget(ic)

        # 中：标题 + 元信息
        mid = QVBoxLayout()
        mid.setSpacing(4)
        name = QLabel(item.get("title") or "(无标题)")
        _bind_font(name, 15, medium=True)
        name.setStyleSheet(f"color:{self.TEXT}; background:transparent;")
        meta = QLabel(
            f"作者：{item.get('creatorName') or '匿名'}　|　"
            f"{self._fmt_size(item.get('fileSize'))}　|　"
            f"{self._fmt_date(item.get('createdAt'))}"
        )
        _bind_font(meta, 12)
        meta.setStyleSheet(f"color:{self.TEXT_SUB}; background:transparent;")
        mid.addWidget(name)
        mid.addWidget(meta)
        row.addLayout(mid, 1)

        # 右：按钮区（按是否已下载分两种布局）
        #  · 已下载：左侧「已下载」淡入淡出按钮（悬停→「重新下载」，点击触发重新下载）
        #           + 右侧「开始练习」按钮（点击进入练习，此时才做 sha256 校验）。
        #  · 未下载：单个「下载并导入」按钮。
        state, _path = self._check_local(item)
        if state == "downloaded":
            btn_area = QHBoxLayout()
            btn_area.setSpacing(10)
            BTN_W, BTN_H = 104, 38   # 两个按钮统一尺寸，视觉对齐
            # 「已下载」淡入淡出按钮：悬停平滑切换为「重新下载」，点击重新下载
            fade = _FadeTextButton(
                "已下载", "重新下载",
                "#EAF7EE", "#B7E0C4", "#2E7D46",
                lambda it=item: self.download_and_import(it),
            )
            fade.setFixedSize(BTN_W, BTN_H)
            fade.setToolTip("点击重新下载本题库包")
            # 「开始练习」按钮（置于「已下载」右侧，尺寸与「已下载」一致）
            start = QPushButton("开始练习")
            start.setCursor(Qt.PointingHandCursor)
            _bind_font(start, 13)
            start.setFixedSize(BTN_W, BTN_H)
            start.setStyleSheet(
                f"QPushButton {{ background:{self.ACCENT_DEEP}; border:none; border-radius:8px;"
                f" padding:0px; color:#FFFFFF; }}"
                f"QPushButton:hover {{ background:#0b8bc9; }}")
            start.clicked.connect(lambda _=False, it=item: self.import_local(it))
            btn_area.addWidget(fade)
            btn_area.addWidget(start)
            row.addLayout(btn_area)
        else:
            btn = QPushButton("下载并导入")
            btn.setCursor(Qt.PointingHandCursor)
            _bind_font(btn, 13)
            btn.setStyleSheet(
                f"QPushButton {{ background:{self.ACCENT_DEEP}; border:none; border-radius:8px;"
                f" padding:9px 16px; color:#FFFFFF; }}"
                f"QPushButton:hover {{ background:#0b8bc9; }}"
                f"QPushButton:disabled {{ background:#F2F4F7; border:1px solid #E3E8ED;"
                f" color:#9BA7B4; }}")
            btn.clicked.connect(lambda _=False, it=item: self.download_and_import(it))
            row.addWidget(btn)
        self.list_lay.insertWidget(self.list_lay.count() - 1, card)

    # ---------------- 下载 + 导入 ----------------
    def download_and_import(self, item):
        btn = self.sender()
        if btn:
            btn.setEnabled(False)
            btn.setText("下载中…")
        self.status_lbl.setText(f"正在下载「{item.get('title') or ''}」…")
        loader = QuestionBankLoader("download", item=item)
        loader.got_download.connect(lambda p: self._on_downloaded(p, item))
        loader.download_failed.connect(lambda m: self._on_download_error(m, item))
        loader.download_progress.connect(lambda d, t: self._on_progress(d, t, item))
        loader.finished.connect(lambda: None)
        loader.start()
        # 记到本地便于出错时定位（不阻塞）
        self._active_loader = loader

    def _on_progress(self, done, total, item):
        if total and total > 0:
            pct = int(done / total * 100)
            self.status_lbl.setText(f"正在下载「{item.get('title') or ''}」… {pct}%")
        else:
            self.status_lbl.setText(f"正在下载「{item.get('title') or ''}」… {done // 1024} KB")

    def _on_downloaded(self, path, item):
        self.status_lbl.setText("下载完成，正在导入…")
        self._do_import(path, item)

    def import_local(self, item):
        """从「已下载」项点「开始练习」→ 导入本地题目包并进入练习。

        ⚠️ 哈希校验**只在这里做**（用户从已下载题库进入练习时）：比对本地文件实算 sha256
        与接口 `sha256` 字段，不一致说明本地文件损坏/被改 → 弹「建议重新下载」Fluent 弹窗，
        可选「重新下载」（重新拉一份）或「无视风险，开始练习」（忽略校验直接进入）。
        """
        path = _workshop_zip_path(item.get("title"))
        if not os.path.isfile(path):
            FluentMessageDialog(
                self, "文件不存在",
                "本地题目包已不存在，请点「刷新」后重新下载。",
                icon=D_ICON_WARN,
                buttons=(("知道了", "primary", "ok"),),
            ).exec_()
            self._render_items()
            return
        expected = (item.get("sha256") or "").strip().lower()
        if expected:
            try:
                h = hashlib.sha256()
                with open(path, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        h.update(chunk)
                if h.hexdigest().lower() != expected:
                    dlg = FluentMessageDialog(
                        self, "建议重新下载",
                        "本地题目包与线上版本不一致（可能已损坏）。\n"
                        "建议重新下载后再开始练习。",
                        informative="你也可以无视风险，直接开始练习（题目可能不完整或异常）。",
                        icon=D_ICON_WARN,
                        buttons=(
                            ("重新下载", "primary", "redownload"),
                            ("无视风险，开始练习", "secondary", "ignore"),
                        ),
                        default_key="redownload",
                    )
                    dlg.exec_()
                    if dlg.clicked_key == "redownload":
                        self.download_and_import(item)   # 重新拉一份覆盖本地
                    elif dlg.clicked_key == "ignore":
                        self._do_import(path, item)      # 忽略校验、直接进入练习
                    return
            except OSError:
                FluentMessageDialog(
                    self, "读取失败",
                    "本地题目包读取失败，请点「已下载」按钮重新下载。",
                    icon=D_ICON_WARN,
                    buttons=(("知道了", "primary", "ok"),),
                ).exec_()
                return
        self._do_import(path, item)

    def _do_import(self, path, item):
        try:
            data, temp_dir, base_dir = _open_package_zip(path)
            self.main.current_package = SoloPackage()
            self.main.current_package.from_dict(data, base_dir=base_dir)
            self.main.current_package.meta['temp_dir'] = temp_dir
            self.main.current_package.meta["package_file"] = os.path.abspath(path)
            self.main.practice_page.pkg = self.main.current_package
            # 导入成功后弹出模式选择（练习 / 专项 / 模考，单选），对齐首页三块磁贴语义
            mode_dlg = BankModeDialog(self.main.current_package, self)
            if mode_dlg.exec_() != QDialog.Accepted:
                self.status_lbl.setText("")
                return
            mode = mode_dlg.selected_mode
            parts = None
            if mode == "special":
                # 专项训练：先让用户选篇目，再按选定篇目裁剪题目包数据
                sp_dlg = SpecialPartsDialog(self.main.current_package, self)
                if sp_dlg.exec_() != QDialog.Accepted:
                    self.status_lbl.setText("")
                    return
                parts = sp_dlg.selected_parts()
                if not parts:
                    self.status_lbl.setText("")
                    return
                self.main.current_package.keep_only_parts(parts)
            self.main.practice_page.set_mode(mode, parts)
            self.main.go_to(self.main.practice_page)
            self.main.practice_page._check_and_prompt_progress()
            self.status_lbl.setText("")
        except Exception as e:
            FluentMessageDialog.critical(self, "导入失败",
                                 f"题目包「{item.get('title') or ''}」导入失败：\n{str(e)}")
            self.status_lbl.setText("")

    def _on_download_error(self, msg, item):
        FluentMessageDialog.critical(self, "下载失败",
                             f"题目包「{item.get('title') or ''}」下载失败：\n{msg}")
        self.status_lbl.setText("")
        self._render_items()  # 重建卡片，按钮复位（保留已加载的分页）

    # ---------------- 生命周期 ----------------
    def showEvent(self, event):
        # 首次进入：联网拉一次列表；之后每次进入（如退出练习再回来）：重建卡片并重算
        # 「已下载」状态（纯本地 sha256 校验，不联网），保证状态及时更新。
        if not self._loaded:
            self.load_list()
        elif self._items:
            self._render_items()
        super().showEvent(event)


# ------------------ 历史记录页面 ------------------
# ------------------ 历史记录：总分列辅助 ------------------
def _eval_total_score(ev):
    """从 evaluation dict 算总分，返回 (score, max)。

    与详情页 `HistoryPage._detail_eval_card` 同一套算法：
      Part A = accuracy*20；Part B 每题 2 分（相似度*2）；Part C = semantic_sim*24；
      分母按实际出现的篇目动态求和（专项训练只算选定篇目，避免 x.x/60 误导）。
    无任何可评分内容时返回 (None, 0)。
    """
    if not ev:
        return None, 0
    PART_A_MAX, PART_B_PER_ITEM, PART_C_MAX = 20, 2, 24
    score, maxv = 0.0, 0
    if 'partA' in ev:
        try:
            score += float(ev['partA'].get('accuracy', 0) or 0) * PART_A_MAX
        except (TypeError, ValueError):
            pass
        maxv += PART_A_MAX
    nb = 0
    for key in ('partB_three', 'partB_five'):
        for t in (ev.get(key) or []):
            sim = t.get('similarity', 0) if isinstance(t, dict) else 0
            try:
                score += float(sim or 0) * PART_B_PER_ITEM
            except (TypeError, ValueError):
                pass
            nb += 1
    maxv += nb * PART_B_PER_ITEM
    if 'partC' in ev:
        sem = ev['partC'].get('semantic_sim')
        try:
            sem = float(sem) if sem is not None else None
        except (TypeError, ValueError):
            sem = None
        if sem is not None:
            score += sem * PART_C_MAX
        maxv += PART_C_MAX
    return (score, maxv) if maxv else (None, 0)


class _HistRow(QTreeWidgetItem):
    """历史列表行：让「总分」列（第 1 列）按**数值**排序，其余列沿用默认（DisplayRole 文本）。

    默认 QTreeWidgetItem 对 "52.3/60" 这类文本按字典序排（"9.0/60" 会排在 "52.3/60" 前），
    故需按存储的数值比较。
    """
    SCORE_ROLE = Qt.UserRole + 1

    def __lt__(self, other):
        tw = self.treeWidget()
        if tw is not None and tw.sortColumn() == 1:
            a = self.data(1, self.SCORE_ROLE)
            b = other.data(1, self.SCORE_ROLE)
            try:
                return float(a) < float(b)
            except (TypeError, ValueError):
                return str(a) < str(b)
        return QTreeWidgetItem.__lt__(self, other)


class HistoryPage(QWidget):
    # 分类徽标配色（与详情页 _d_chip 同一体系：浅底 + 细描边 + 深字）
    _MODE_STYLES = {
        "practice": ("练习",     "#F2F8FD", "#DCE9F3", "#283593"),
        "exam":     ("模考",     "#FFF7E8", "#F0E3B8", "#8a6d1f"),
        "special":  ("专项训练", "#F6F0FB", "#E6D3F0", "#7B1FA2"),
    }

    def __init__(self, main_window):
        super().__init__()
        self.main = main_window
        self.setObjectName("hsRoot")
        self.setStyleSheet(
            f"#hsRoot {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f" stop:0 #FAFBFC, stop:1 #F2F4F7); }}")

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 18)
        root.setSpacing(12)

        # ── 标题 ──（右侧挂「模型就绪」小条：重批要用到 Vosk/BGE，只在这一页露脸）
        title = QLabel("练习历史记录")
        _bind_font(title, 20, medium=True)
        title.setStyleSheet(f"color:{D_TEXT}; background:transparent;")
        sub = QLabel("双击查看详情 · 选中后可重新批改或删除")
        _bind_font(sub, 13)
        sub.setStyleSheet(f"color:{D_SUB}; background:transparent;")
        self.model_chip = None
        _head = QHBoxLayout()
        _head.setContentsMargins(0, 0, 0, 0)
        _head.setSpacing(10)
        _head.addWidget(title, 0, Qt.AlignVCenter)
        _head.addStretch(1)
        try:
            self.model_chip = _ModelStatusChip(self, main_window, floating=False)
            _head.addWidget(self.model_chip, 0, Qt.AlignVCenter)
        except Exception as _e:
            print(f"[MODEL] 历史页模型状态条创建失败：{_e}")
        root.addLayout(_head)
        root.addWidget(sub)

        # ── 白卡 + 三列结构化列表（标题 | 分类 | 时间）──
        card = QFrame()
        card.setObjectName("hsCard")
        card.setStyleSheet(
            f"#hsCard {{ background:{D_CARD}; border:1px solid {D_BD};"
            f" border-radius:14px; }}")
        cv = QVBoxLayout(card)
        cv.setContentsMargins(4, 6, 4, 6)
        cv.setSpacing(0)

        self.list_widget = QTreeWidget()
        self.list_widget.setObjectName("hsTree")
        self.list_widget.setColumnCount(4)
        self.list_widget.setHeaderLabels(["标题", "总分", "分类", "时间"])
        self.list_widget.setRootIsDecorated(False)
        self.list_widget.setUniformRowHeights(True)
        self.list_widget.setAllColumnsShowFocus(True)
        self.list_widget.setIndentation(0)
        self.list_widget.setFrameShape(QFrame.NoFrame)
        self.list_widget.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list_widget.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.list_widget.itemDoubleClicked.connect(
            lambda it, _col: self.view_detail(it))
        _bind_font(self.list_widget, 14)
        _SmoothScroll(self.list_widget)   # 运行时新建的滚动区要手动挂缓动滚动

        hh = self.list_widget.header()
        hh.setSectionsMovable(False)
        hh.setStretchLastSection(False)
        # ❗列宽规则（2026-10-02 调整：在 标题 与 分类 之间新增「总分」列）：
        #  · 标题(0)=Stretch 占满左侧剩余宽度；总分(1)、分类(2)、时间(3)=Fixed 固定宽、贴最右。
        #  · 拖拽能力删除：固定列都是 Fixed → 分隔线都拖不动（用户："拉动就删了"）。
        #    标题是 Stretch 也没法拖 —— 它本就是自适应撑满。整体"列宽不可手动调"。
        #  · 排序照旧保留（setSortingEnabled + sortByColumn；总分列按数值排）。
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.Fixed)
        hh.setSectionResizeMode(2, QHeaderView.Fixed)
        hh.setSectionResizeMode(3, QHeaderView.Fixed)
        hh.resizeSection(1, 96)     # 总分
        hh.resizeSection(2, 132)    # 分类
        hh.resizeSection(3, 178)    # 时间
        hh.setMinimumSectionSize(56)
        # 表头文字与「标题」列保持一致**全部靠左**（2026-10-17 用户反馈：总分/分类两列
        # 原来是右对齐/默认样式，跟标题列不一致很别扭）。
        # 只有「时间」列保持右对齐：时间戳等长，右对齐更容易纵向对齐比较。
        self.list_widget.headerItem().setTextAlignment(
            1, Qt.AlignLeft | Qt.AlignVCenter)    # 总分
        self.list_widget.headerItem().setTextAlignment(
            2, Qt.AlignLeft | Qt.AlignVCenter)    # 分类
        self.list_widget.headerItem().setTextAlignment(
            3, Qt.AlignRight | Qt.AlignVCenter)   # 时间

        # ⚠️ QFrame 选择器会命中 QLabel，全部用 #objectName 限定
        # ❗padding-right 必须留够（26px）：排序指示箭头由 style 画在 section 右端，
        #   而 QSS 的 padding 决定文字位置，两者互不知情。padding-right 太小(8px)时，
        #   右对齐的"时间"表头文字会正好压在箭头上 —— 用户截图里箭头糊在"间"字上。
        #   留 26px 后文字右边缘 (~805) 与箭头 (~816) 之间隔开约 11px。
        self.list_widget.setStyleSheet(f"""
            #hsTree {{ background:transparent; border:none; outline:none; }}
            #hsTree::item {{ height:46px; padding-left:12px; border:none;
                             border-bottom:1px solid #F1F5F8; }}
            #hsTree::item:hover {{ background:#F4FAFE; }}
            #hsTree::item:selected {{ background:#DDEFFB; color:{D_TEXT};
                                      border-bottom:1px solid #BFE1F5; }}
            QHeaderView::section {{
                background:#F7FAFC; border:none;
                border-bottom:1px solid #D8E6F0;
                border-right:1px solid {D_LINE};
                padding:8px 26px 8px 12px; font-size:12px; color:{D_SUB};
            }}
            QHeaderView::section:last {{ border-right:none; }}
        """)
        cv.addWidget(self.list_widget)
        root.addWidget(card, 1)

        # ── 底部操作（与详情页按钮同一套样式；删除用红色系提示危险）──
        btns = QHBoxLayout()
        btns.setSpacing(10)

        def _btn(text, slot, danger=False, primary=False):
            b = QPushButton(text)
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(40)
            _bind_font(b, 13, medium=primary)
            if primary:
                fg, bd, hv, bg = D_ACCENT_DEEP, "#9FD4F2", "#D3ECFB", D_ACCENT_SOFT
            elif danger:
                fg, bd, hv, bg = "#c0392b", "#F0D5D5", "#FDECEC", D_CARD
            else:
                fg, bd, hv, bg = D_SUB, D_BD, D_LINE, D_CARD
            b.setStyleSheet(
                f"QPushButton {{ background:{bg}; border:1px solid {bd};"
                f" border-radius:10px; padding:0 22px; color:{fg}; }}"
                f"QPushButton:hover {{ background:{hv}; }}")
            b.clicked.connect(slot)
            return b

        btns.addWidget(_btn("重新批改选中记录", self.reevaluate_selected, primary=True))
        btns.addWidget(_btn("删除选中记录", self.delete_selected, danger=True))
        btns.addStretch(1)
        btns.addWidget(_btn("返回主页",
                            lambda: self.main.go_to(self.main.home_page)))
        root.addLayout(btns)

    def showEvent(self, event):
        self.load_history()
        super().showEvent(event)

    def load_history(self):
        self.list_widget.clear()
        if not os.path.exists(HISTORY_DIR):
            return
        files = sorted(Path(HISTORY_DIR).glob("history_*.json"), reverse=True)
        for f in files:
            try:
                with open(f, 'r', encoding='utf-8') as fh:
                    data = json.load(fh)
                # 结构化四列：标题 | 总分 | 分类 | 时间。
                # 分类是带配色的徽标（练习/模考/专项训练·篇目）；旧记录无 mode 字段 → 按「练习」回退（与详情徽标一致）
                mode = data.get('mode', '') or 'practice'
                label, bg, bd, fg = self._MODE_STYLES.get(
                    mode, self._MODE_STYLES["practice"])
                if mode == "special":
                    parts = data.get('parts') or []
                    if parts:
                        label += f"·{''.join(parts)}"
                # 「时间」列 = 最近批改时间（重批过用 graded_at），从未重批则回退练习时间 timestamp
                ts = str(data.get('graded_at') or data.get('timestamp', ''))
                ts_clean = ts.split('.')[0].replace('T', ' ') if ts else ''

                # 总分列（标题与分类之间）：与详情页同一算法；无评分显示「—」
                tscore, tmax = _eval_total_score(data.get('evaluation') or {})
                if tscore is None:
                    score_txt, score_color, score_key = "—", D_MUTED, -1.0
                else:
                    ratio = tscore / tmax if tmax else 0
                    score_color = ('#c0392b' if ratio < 0.6 else
                                   '#e67e22' if ratio < 0.8 else '#27ae60')
                    score_txt = f"{tscore:.1f}/{tmax}"
                    score_key = tscore

                it = _HistRow([str(data.get('package', '?')), score_txt, label, ts_clean])
                it.setData(0, Qt.UserRole, str(f))
                it.setData(1, _HistRow.SCORE_ROLE, score_key)   # 供「总分」列数值排序
                it.setTextAlignment(1, Qt.AlignLeft | Qt.AlignVCenter)
                it.setForeground(1, QBrush(QColor(score_color)))
                it.setTextAlignment(3, Qt.AlignRight | Qt.AlignVCenter)
                it.setForeground(3, QBrush(QColor(D_SUB)))
                # ❗分类列(2)的文字只为「点表头能按分类排序」而存在（排序用 DisplayRole 文本）。
                #   必须设成全透明：否则 delegate 会把黑字画在 chip 底下，chip 盖不住的
                #   左边缘 1~2px 就露出 ClearType 亚像素边缘 —— 用户看到的那个"小黑点"。
                it.setForeground(2, QBrush(Qt.transparent))
                self.list_widget.addTopLevelItem(it)

                # 分类列放彩色徽标（setItemWidget 会铺满单元格，外面套一层留边）
                wrap = QWidget()
                wrap.setStyleSheet("background:transparent;")
                wl = QHBoxLayout(wrap)
                wl.setContentsMargins(4, 5, 4, 5)
                chip = QLabel(label)
                chip.setObjectName("hsChip")
                chip.setAlignment(Qt.AlignCenter)
                chip.setFixedHeight(26)
                chip.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
                _bind_font(chip, 12)
                chip.setStyleSheet(
                    f"#hsChip{{background:{bg};border:1px solid {bd};"
                    f"border-radius:9px;color:{fg};}}")
                wl.addWidget(chip)
                self.list_widget.setItemWidget(it, 2, wrap)
            except:
                pass
        if self.list_widget.topLevelItemCount() == 0:
            empty = QTreeWidgetItem(["（暂无练习记录）", "", "", ""])
            empty.setDisabled(True)
            empty.setForeground(0, QBrush(QColor(D_MUTED)))
            self.list_widget.addTopLevelItem(empty)
            return

        # 启用排序（点表头即排），默认按时间降序（最新在前）。
        # 时间列文本为 "YYYY-MM-DD HH:MM:SS"，零填充，字典序==时间序。
        self.list_widget.setSortingEnabled(True)
        self.list_widget.sortByColumn(3, Qt.DescendingOrder)   # 时间列（现为第 3 列）
        # 列宽规则：标题=Stretch 占满左侧，分类/时间=Fixed 固定贴右（不参与排序箭头布局）。
        # 排序照旧保留：点表头即排，默认按时间降序。

    def delete_selected(self):
        current_item = self.list_widget.currentItem()
        if not current_item:
            FluentMessageDialog.information(self, "提示", "请先选择一条记录")
            return
        path = current_item.data(0, Qt.UserRole)
        if not path or not os.path.exists(path):
            return
        reply = FluentMessageDialog.question(self, "确认删除", "确定要删除该历史记录吗？",
                                     QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            try:
                os.remove(path)
                self.load_history()
            except Exception as e:
                FluentMessageDialog.critical(self, "错误", f"删除失败：{str(e)}")

    def reevaluate_selected(self):
        current_item = self.list_widget.currentItem()
        if not current_item:
            FluentMessageDialog.information(self, "提示", "请先选择一条记录")
            return
        path = current_item.data(0, Qt.UserRole)
        if not path or not os.path.exists(path):
            return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except:
            FluentMessageDialog(self, "文件损坏",
                                "历史记录文件损坏，无法打开。",
                                buttons=(("知道了", "primary", "ok"),)).exec_()
            return
        recs = data.get('recordings', {})
        pkg_dict = data.get('package_data', {})
        temp_pkg = SoloPackage()
        temp_pkg.from_dict(pkg_dict)

        # ── 收集该记录实际存在的录音槽位 ──
        b3, b5 = _partB_slots_as_ordered(recs.get('partB', {}))
        n3 = len(temp_pkg.partB_three_questions)
        n5 = len(temp_pkg.partB_five_answers)

        # ── 弹出多选对话框（Fluent 卡片版：扁平 + 胶囊徽标 + 清晰层级，与首页/详情同源）──
        dlg = QDialog(self)
        dlg.setWindowTitle("选择重新批改的部分")
        dlg.setWindowFlags(dlg.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        dlg.setObjectName("rgRoot")
        dlg.setStyleSheet(
            f"#rgRoot {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f" stop:0 {D_BG_TOP}, stop:1 {D_BG_BOT}); }}")
        dlg.setMinimumWidth(420)

        root = QVBoxLayout(dlg)
        root.setContentsMargins(24, 22, 24, 18)
        root.setSpacing(14)

        # 标题行：图标 + 标题 + 说明
        head = QHBoxLayout()
        head.setSpacing(12)
        ic = QLabel()
        ic.setFixedSize(34, 34)
        ic.setAlignment(Qt.AlignCenter)
        ic.setPixmap(_svg_pixmap(D_ICON_CHART, D_ACCENT_DEEP, 26))
        ic.setStyleSheet("background:transparent;")
        head.addWidget(ic, 0, Qt.AlignTop)
        hcol = QVBoxLayout()
        hcol.setSpacing(5)
        hcol.addWidget(_d_label("选择重新批改的部分", 16, D_TEXT, medium=True, wrap=False))
        hcol.addWidget(_d_label("勾选要重新批改的部分，未勾选的保持原评分。", 12, D_MUTED, wrap=True))
        head.addLayout(hcol, 1)
        root.addLayout(head)

        checks = []  # (selection键, 字母, 卡片按钮)

        def _add_row(key, letter, badge_bg, badge_fg, text):
            card = QPushButton()
            card.setObjectName("rgCard")
            card.setCheckable(True)
            card.setChecked(True)
            card.setFixedHeight(54)
            card.setCursor(Qt.PointingHandCursor)
            card.setStyleSheet(
                f"#rgCard {{ background:{D_CARD}; border:1px solid {D_BD};"
                f" border-radius:12px; padding:0px; text-align:left; }}"
                f"#rgCard:checked {{ background:{D_ACCENT_SOFT};"
                f" border:1.5px solid {D_ACCENT_DEEP}; }}"
                f"#rgCard:hover {{ border:1px solid {D_ACCENT}; }}")
            lay = QHBoxLayout(card)
            lay.setContentsMargins(14, 0, 14, 0)
            lay.setSpacing(12)
            bd = QLabel(letter)
            bd.setFixedSize(30, 30)
            bd.setAlignment(Qt.AlignCenter)
            _bind_font(bd, 15, medium=True)
            bd.setStyleSheet(
                f"background:{badge_bg}; color:{badge_fg};"
                f" border-radius:15px; padding:0px;")
            bd.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            lay.addWidget(bd)
            tx = _d_label(text, 14, D_TEXT, wrap=False)
            tx.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            lay.addWidget(tx, 1)
            ck = QLabel()
            ck.setFixedSize(20, 20)
            ck.setAlignment(Qt.AlignCenter)
            ck.setPixmap(_svg_pixmap(_SPECIAL_CHECK, D_ACCENT_DEEP, 18))
            ck.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            lay.addWidget(ck)
            card.toggled.connect(lambda on, c=ck: c.setVisible(on))
            root.addWidget(card)
            checks.append((key, letter, card))

        if recs.get('partA'):
            _add_row('partA', 'A', "#E3F2FD", "#1565C0", "Part A  模仿朗读")
        has_b3 = any(b3[i] for i in range(min(len(b3), n3)))
        if has_b3:
            _add_row('partB_three', 'B', "#F7DCDC", "#C0392B", "Part B  三问")
        has_b5 = any(b5[i] for i in range(min(len(b5), n5)))
        if has_b5:
            _add_row('partB_five', 'B', "#F7DCDC", "#C0392B", "Part B  五答")
        if recs.get('partC'):
            _add_row('partC', 'C', "#FFFDE7", "#9E7B00", "Part C  故事复述")

        if not checks:
            FluentMessageDialog(self, "无可批改内容",
                                "该记录没有可重新批改的录音。",
                                buttons=(("知道了", "primary", "ok"),)).exec_()
            return

        root.addSpacing(2)
        foot = QHBoxLayout()
        foot.setSpacing(10)
        foot.addStretch(1)
        btn_cancel = QPushButton("取消")
        btn_cancel.setCursor(Qt.PointingHandCursor)
        btn_cancel.setFixedHeight(38)
        btn_cancel.setMinimumWidth(96)
        _bind_font(btn_cancel, 13)
        btn_cancel.setStyleSheet(FluentMessageDialog._btn_qss("secondary"))
        btn_cancel.clicked.connect(dlg.reject)
        btn_ok = QPushButton("确定")
        btn_ok.setCursor(Qt.PointingHandCursor)
        btn_ok.setFixedHeight(38)
        btn_ok.setMinimumWidth(96)
        _bind_font(btn_ok, 13, medium=True)
        btn_ok.setStyleSheet(FluentMessageDialog._btn_qss("primary"))
        btn_ok.clicked.connect(dlg.accept)
        btn_ok.setDefault(True)
        foot.addWidget(btn_cancel)
        foot.addWidget(btn_ok)
        root.addLayout(foot)

        if dlg.exec_() != QDialog.Accepted:
            return

        # ── 构建 selection（勾选的 Part → 其下所有子项全选）──
        selection = {}
        for key, letter, card in checks:
            if card.isChecked():
                if key in ('partA', 'partC'):
                    selection[key] = True
                elif key == 'partB_three':
                    selection[key] = {i: True for i in range(n3) if i < len(b3) and b3[i]}
                elif key == 'partB_five':
                    selection[key] = {i: True for i in range(n5) if i < len(b5) and b5[i]}
        if not selection:
            FluentMessageDialog(self, "未选择任何题目",
                                "未选择任何题目，已取消重新批改。",
                                buttons=(("知道了", "primary", "ok"),)).exec_()
            return

        vosk_model = load_vosk_model()
        if not vosk_model:
            FluentMessageDialog(self, "无法重新批改",
                                "Vosk 模型不可用，无法重新批改。",
                                buttons=(("知道了", "primary", "ok"),)).exec_()
            return

        existing_eval = data.get('evaluation') or {}
        eval_result = grade_with_progress(self, recs, temp_pkg, vosk_model,
                                          existing_eval=existing_eval, selection=selection)
        if eval_result is None:
            return
        data['evaluation'] = eval_result
        # 记录最近批改时间：历史列表「时间」列优先显示/按它排序（原 timestamp 保持为练习时间）
        data['graded_at'] = datetime.datetime.now().isoformat()
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        cnt = sum(1 for _, _, card in checks if card.isChecked())
        FluentMessageDialog(self, "重新批改完成",
                            f"已重新批改 {cnt} 个题目。",
                            buttons=(("知道了", "primary", "ok"),)).exec_()
        self.load_history()

    # ═══════════════════════ 练习详情（Fluent 卡片版）═══════════════════════
    def view_detail(self, item):
        """打开「练习详情」。优先用真控件渲染（有真圆角卡片），异常时回退旧 HTML 版。"""
        path = item.data(0, Qt.UserRole)
        if not path or not os.path.exists(path):
            return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"[DETAIL] 读取记录失败: {e}")
            return
        try:
            body = self._detail_body(data)
        except Exception as e:                      # 兜底：别让详情页打不开
            print(f"[DETAIL] ⚠️ 控件版详情渲染失败，回退 HTML 版: {e}")
            import traceback as _tb
            _tb.print_exc()
            self._detail_html_legacy(item)
            return
        self._detail_dialog(body)

    def _detail_body(self, data):
        """把一条记录拼成整页内容（若干张 Fluent 卡片）。"""
        holder = QWidget()
        holder.setObjectName("dBody")
        holder.setStyleSheet("#dBody{background:transparent;}")
        v = QVBoxLayout(holder)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(14)

        v.addWidget(self._detail_head_card(data))
        for card in (self._detail_recordings_card(data),
                     self._detail_eval_card(data),
                     self._detail_pkg_card(data)):
            if card is not None:
                v.addWidget(card)

        note = _d_label("⚠ 批改结果基于离线语音识别，仅供参考。", 11, D_MUTED)
        note.setAlignment(Qt.AlignCenter)
        v.addWidget(note)
        return holder

    def _detail_head_card(self, data):
        """顶部：题目包名 + 考试时间。"""
        pkg_name = str(data.get('package', '') or '—')
        ts = str(data.get('timestamp', '') or '')
        ts_clean = ts.split('.')[0].replace('T', ' ') if ts else ''

        f = QFrame()
        f.setObjectName("dHead")
        f.setStyleSheet(
            "#dHead{background:qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            "stop:0 #EAF6FE,stop:1 #F6FBFF);"
            "border:1px solid #D8EAF7;border-radius:14px;}")
        v = QVBoxLayout(f)
        v.setContentsMargins(18, 13, 18, 14)
        v.setSpacing(3)

        top = QHBoxLayout()
        top.setSpacing(8)
        ic = QLabel()
        ic.setFixedSize(18, 18)
        ic.setStyleSheet("background:transparent;")
        ic.setPixmap(_svg_pixmap(D_ICON_PKG, D_ACCENT_DEEP, 18))
        top.addWidget(ic)
        top.addWidget(_d_label("题目包", 12, D_SUB, wrap=False))
        top.addStretch(1)
        # 模式 + 篇目标签（与历史列表一致：模考/练习/专项 区分；专项额外标篇目）
        # 练习/模考记录同样显示徽标；旧记录没有 mode 字段 → 按「练习」回退（早期版本不记录模式）
        mode = data.get('mode', '') or 'practice'
        mode_text = {"practice": "练习", "exam": "模考", "special": "专项训练"}.get(mode, mode)
        if mode == "special" and data.get('parts'):
            mode_text += "（" + "、".join("Part " + p for p in data['parts']) + "）"
        top.addWidget(_d_chip(mode_text, fit=True))
        if ts_clean:
            top.addWidget(_d_label(ts_clean, 12, D_SUB, wrap=False))
        v.addLayout(top)
        v.addWidget(_d_label(pkg_name, 15, D_TEXT, medium=True, wrap=True))
        return f

    def _detail_recordings_card(self, data):
        """录音文件卡片：左列 = Part A + 三问 + Part C，右列 = 五答。"""
        rec = data.get('recordings', {}) or {}
        left, right = [], []

        pa = rec.get('partA', '')
        if pa:
            left.append(('Part A', os.path.basename(pa)))

        pb = rec.get('partB', {})
        if isinstance(pb, dict):
            for k in ('PartB_Q1', 'PartB_Q2', 'PartB_Q3'):
                val = pb.get(k)
                if val:
                    left.append((k.replace('PartB_', ''), os.path.basename(val)))
            for k in ('PartB_A1', 'PartB_A2', 'PartB_A3', 'PartB_A4', 'PartB_A5'):
                val = pb.get(k)
                if val:
                    right.append((k.replace('PartB_', ''), os.path.basename(val)))
        elif isinstance(pb, list):
            # 旧格式 list：前 3 个是三问，后 5 个是五答
            for i, r in enumerate(pb):
                it = (f'B{i + 1}', os.path.basename(r) if r else '')
                (left if i < 3 else right).append(it)

        pc = rec.get('partC', '')
        if pc:
            left.append(('Part C', os.path.basename(pc)))

        if not (left or right):
            return None

        card, cv = _d_card('录音文件', D_ICON_MIC)
        cols = QHBoxLayout()
        cols.setSpacing(14)
        for items in (left, right):
            col = QVBoxLayout()
            col.setSpacing(6)
            for lab, fname in items:
                col.addWidget(_d_chip(f'{lab}: {fname or "(无)"}'))
            col.addStretch(1)
            box = QWidget()
            box.setStyleSheet("background:transparent;")
            box.setLayout(col)
            cols.addWidget(box, 1)
        cv.addLayout(cols)
        # 打开录音文件夹（优先本次录音所在目录，找不到就退到 exe/py 同级的 recordings/）
        # ❗图标走内联 SVG 单色描边，跟页面其他图标同一套；彩色 emoji 在这里很跳。
        _rdir = _recordings_root_dir(data)
        btn_open = QPushButton("打开录音文件夹")
        btn_open.setCursor(Qt.PointingHandCursor)
        btn_open.setToolTip(_rdir)
        try:
            btn_open.setIcon(QIcon(_svg_pixmap(D_ICON_FOLDER, D_ACCENT_DEEP, 16)))
            btn_open.setIconSize(QSize(16, 16))
        except Exception as _e:
            print(f"[UI] 文件夹图标渲染失败：{_e}")
        _bind_font(btn_open, 12)
        btn_open.setStyleSheet(
            f"QPushButton {{ background:transparent; border:none; color:{D_ACCENT_DEEP};"
            f" padding:0px; text-align:left; }}"
            f"QPushButton:hover {{ color:#0882BC; text-decoration:underline; }}"
            f"QPushButton:pressed {{ color:#066B9B; }}"
            f"QPushButton:disabled {{ color:{D_MUTED}; }}")
        btn_open.clicked.connect(lambda _c=False, d=_rdir: _open_local_dir(d, self))
        cv.addWidget(btn_open, 0, Qt.AlignLeft)
        return card

    def _detail_eval_card(self, data):
        """批改结果卡片：总分横幅 + 左栏(A/B/C 得分) + 右栏(三问/五答逐题)。"""
        ev = data.get('evaluation', {}) or {}
        if not ev:
            return None

        PART_A_MAX, PART_B_PER_ITEM, PART_C_MAX = 20, 2, 24

        acc_val = wer_val = acc_score = None
        acc_color = D_SUB
        if 'partA' in ev:
            a = ev['partA']
            acc_val = a.get('accuracy', 0) * 100
            acc_score = a.get('accuracy', 0) * PART_A_MAX
            wer_val = a.get('wer', 0)
            acc_color = ('#c0392b' if acc_val < 60 else
                         '#e67e22' if acc_val < 80 else '#27ae60')

        def _mk_rows(key, prefix):
            out = []
            for i, t in enumerate(ev.get(key, []) or []):
                sim = t.get('similarity', 0) if isinstance(t, dict) else 0
                c = ('#c0392b' if sim < 0.6 else
                     '#e67e22' if sim < 0.8 else '#27ae60')
                out.append((f'{prefix}{i + 1}', sim, sim * PART_B_PER_ITEM, c))
            return out

        rows_three = _mk_rows('partB_three', '三问')
        rows_five = _mk_rows('partB_five', '五答')
        partB_max = (len(rows_three) + len(rows_five)) * PART_B_PER_ITEM
        partB_score = (sum(p for _, _, p, _ in rows_three)
                       + sum(p for _, _, p, _ in rows_five))

        has_partC = 'partC' in ev
        partC_score = partC_sim_pct = None
        partC_color = D_SUB
        if has_partC:
            sem_sim = ev['partC'].get('semantic_sim')
            if sem_sim is not None:
                try:                       # 旧记录可能存成字符串
                    sem_sim = float(sem_sim)
                except (TypeError, ValueError):
                    sem_sim = None
            if sem_sim is not None:
                partC_sim_pct = sem_sim * 100
                partC_score = sem_sim * PART_C_MAX
                partC_color = ('#4caf50' if sem_sim >= 0.8 else
                               '#ff9800' if sem_sim >= 0.6 else '#f44336')

        # 总分分母按实际训练篇目动态计算：专项训练只算选定篇目，避免 x.x/60 误导
        TOTAL_MAX = ((PART_A_MAX if acc_score is not None else 0)
                     + partB_max
                     + (PART_C_MAX if has_partC else 0))
        total_score = (acc_score or 0) + partB_score + (partC_score or 0)
        total_ratio = total_score / TOTAL_MAX if TOTAL_MAX else 0
        total_color = ('#c0392b' if total_ratio < 0.6 else
                       '#e67e22' if total_ratio < 0.8 else '#27ae60')

        card, cv = _d_card('批改结果', D_ICON_CHART)

        # ── 总分横幅 ──
        banner, bv = _d_panel('#F7FBFF', D_BD, radius=10,
                              margins=(16, 12, 16, 12), spacing=0)
        total_txt = (f'<span style="color:{D_SUB};font-size:15px">总分：</span>'
                     f'<b style="font-size:24px;color:{total_color}">{total_score:.1f}</b>'
                     f'<span style="color:{D_MUTED};font-size:14px">/{TOTAL_MAX}</span>')
        lb_total = QLabel(total_txt)
        lb_total.setTextFormat(Qt.RichText)
        lb_total.setAlignment(Qt.AlignCenter)
        lb_total.setStyleSheet("background:transparent;")
        _bind_font(lb_total, 15)
        bv.addWidget(lb_total)
        cv.addWidget(banner)

        # ── 左右双栏 ──
        cols = QHBoxLayout()
        cols.setSpacing(14)

        # 左栏：Part A / Part B 总分 / Part C
        lcol = QVBoxLayout()
        lcol.setSpacing(9)
        if acc_score is not None:
            lcol.addWidget(_d_part_block(
                'Part A 得分', acc_score, PART_A_MAX, acc_color,
                f'准确率 {acc_val:.1f}%　WER: {wer_val:.2f}',
                '#E3F2FD', '#C7E2F8', '#1565C0'))
        if rows_three or rows_five:
            lcol.addWidget(_d_part_block(
                'Part B 总分', partB_score, partB_max, '#c06262',
                f'{len(rows_three)} 问 + {len(rows_five)} 答，每题 {PART_B_PER_ITEM} 分',
                '#F7DCDC', '#E8C4C4', '#a04a4a'))
        if has_partC and partC_score is not None:
            lcol.addWidget(_d_part_block(
                'Part C 得分', partC_score, PART_C_MAX, partC_color,
                f'匹配度 {partC_sim_pct:.1f}%　要点覆盖: '
                f'{ev["partC"].get("coverage", "")}',
                '#FFFDE7', '#EADFB0', '#8a6d1f'))
        lcol.addStretch(1)
        lbox = QWidget()
        lbox.setStyleSheet("background:transparent;")
        lbox.setLayout(lcol)
        cols.addWidget(lbox, 1)

        # 右栏：三问组 / 五答组
        rcol = QVBoxLayout()
        rcol.setSpacing(9)
        for rows, bg, bd, bar in ((rows_three, '#FAF3FD', '#E6D3F0', '#9C27B0'),
                                  (rows_five, '#F1F9F2', '#CDE8D2', '#4CAF50')):
            if not rows:
                continue
            grp, gv = _d_panel(bg, bd, radius=10, margins=(8, 8, 8, 8), spacing=4)
            for lab, sim, pts, c in rows:
                gv.addWidget(_d_score_row(lab, sim, pts, c,
                                          PART_B_PER_ITEM, bar))
            rcol.addWidget(grp)
        rcol.addStretch(1)
        rbox = QWidget()
        rbox.setStyleSheet("background:transparent;")
        rbox.setLayout(rcol)
        cols.addWidget(rbox, 1)

        cv.addLayout(cols)
        return card

    def _resolve_pkg_media(self, rel, data):
        """题目内容卡里的相对媒体名 → 实际文件路径（原文回放用）。

        ① meta['temp_dir']：本次运行解压出来的目录，练习完马上看详情必然有效；
        ② 历史记录里的 package_file（保存历史时记录的原包路径）→ 懒解压一次，
           结果缓存在模块级 _PKG_EXTRACT_CACHE，程序退出随临时目录一起清；
        ③ 兜底：11-14 之前的旧历史记录没存 package_file（当时的临时目录重启
           已被清掉，无法恢复）——按包名到「题库下载」目录找同名原包再懒解压。
        找不到返回 None（回放行会显示「找不到原题目包媒体」）。
        """
        if not rel:
            return None
        if os.path.isabs(rel):
            return rel if os.path.isfile(rel) else None
        meta = ((data.get('package_data') or {}).get('meta') or {})
        td = str(meta.get('temp_dir') or '')
        if td and os.path.isdir(td):
            cand = os.path.join(td, rel)
            if os.path.isfile(cand):
                return cand
        pf = str(data.get('package_file') or '')
        if pf and os.path.isfile(pf):
            found = self._find_in_extracted(pf, rel)
            if found:
                return found
        # 旧记录兜底：按包名在「题库下载」里碰同名原包（题库下载的包都按题目命名）
        name = str(meta.get('name') or data.get('package') or '').strip()
        if name and os.path.isdir(WORKSHOP_DIR):
            for ext in ('.solo', '.zip'):
                cand = os.path.join(WORKSHOP_DIR, name + ext)
                if os.path.isfile(cand):
                    found = self._find_in_extracted(cand, rel)
                    if found:
                        return found
        return None

    @staticmethod
    def _find_in_extracted(pkg_path, rel):
        """懒解压一个题目包（带缓存），在其 base_dir / 根目录里找 rel。"""
        hit = _PKG_EXTRACT_CACHE.get(pkg_path)
        if hit is None:
            try:
                _d, tdir, bdir = _open_package_zip(pkg_path)
                hit = (tdir, bdir)
                _PKG_EXTRACT_CACHE[pkg_path] = hit
            except Exception as e:
                print(f"[REPLAY] 解压原题目包失败: {e}")
                return None
        tdir, bdir = hit
        for base in (bdir, tdir):
            cand = os.path.join(base, rel)
            if os.path.isfile(cand):
                return cand
        return None

    def _detail_pkg_card(self, data):
        """题目内容卡片：Part A 原文 / Part B 情景对话 / Part C 故事复述。

        专项训练记录：只渲染本次选定的篇目 —— 未选篇目即便题目包里还有内容
        （`to_dict()` 会输出空的 partB/partC 子字典，`if pb:` 判真就会画出空卡片），
        一律不显示。非专项记录（练习/模考）不受影响，照旧全显示。
        """
        pkg = data.get('package_data', {}) or {}
        if not pkg:
            return None
        card, cv = _d_card('题目内容', D_ICON_DOC)

        # 专项训练：按记录的 parts 过滤；练习/模考 = None（不过滤）
        _sel = (set(data.get('parts') or []) if data.get('mode') == 'special' else None)

        def _on(letter):
            return _sel is None or letter in _sel

        # ── Part A 原文 ──
        pa = pkg.get('partA', {}) or {}
        if pa and _on('A'):
            body, bv = _d_panel('#F4F9FE', '#D8E8F6', margins=(14, 12, 14, 13))
            bv.addWidget(_d_label(str(pa.get('hidden_text', '无')),
                                  13, '#22333F', wrap=True, selectable=True))
            # Part A 的原文媒体是视频（包内 content.mp4）：详情页不内嵌画面，
            # 点「打开视频」交给系统默认播放器（用户指定的降级路径）。
            _pa_vid = str(pa.get('video') or '')
            trail = None
            if _pa_vid:
                trail = _AudioReplayWidget(
                    lambda n=_pa_vid: self._resolve_pkg_media(n, data),
                    label="打开视频", width=148, external=True,
                    tint="#1565C0")
            cv.addWidget(_d_section('Part A 原文', '#1565C0', body,
                                    size=16, trailing=trail))

        # ── Part B 情景对话 ──
        pb = pkg.get('partB', {}) or {}
        if pb and _on('B'):
            wrap = QWidget()
            wrap.setStyleSheet("background:transparent;")
            wv = QVBoxLayout(wrap)
            wv.setContentsMargins(0, 0, 0, 0)
            wv.setSpacing(10)

            sit, sv = _d_panel('#FFF9E8', '#F0E3B8', margins=(13, 10, 13, 11))
            sv.addWidget(_d_label(str(pb.get('situation', '无')),
                                  13, '#4A3C12', wrap=True, selectable=True))
            wv.addWidget(_d_section('情景', '#B8860B', sit, size=14))

            lt = pb.get('listening_text', '')
            if lt:
                ltp, lv = _d_panel('#F1F7FC', '#D5E5F2', margins=(13, 10, 13, 11))
                lv.addWidget(_d_label(str(lt), 13, '#22333F',
                                      wrap=True, selectable=True))
                # 包内的听原文官方录音（如 content.mp3）→ 标题右侧「原文回放」
                _lt_audio = str(pb.get('listening_audio') or '')
                trail = None
                if _lt_audio:
                    trail = _AudioReplayWidget(
                        lambda n=_lt_audio: self._resolve_pkg_media(n, data),
                        tint="#1565C0")
                wv.addWidget(_d_section('听原文', '#1565C0', ltp, size=14,
                                        trailing=trail))

            three_q = pb.get('three_questions', []) or []
            if three_q:
                p, pv = _d_panel('#FAF3FD', '#E6D3F0', margins=(10, 9, 10, 10), spacing=4)
                for i, q in enumerate(three_q):
                    pv.addWidget(self._detail_qa_row(
                        f'Q{i + 1}', q.get('cn_prompt', ''), _answer_refs_text(q),
                        '#9C27B0',
                        audio=q.get('en_audio'),
                        # ❗11-14 用户要求：三问答案附上「原文回答」（英文机答文本）
                        reply=str(q.get('en_answer') or ''),
                        data=data))
                wv.addWidget(_d_section('三问', '#8E44AD', p, size=14))

            five_a = pb.get('five_answers', []) or []
            if five_a:
                p, pv = _d_panel('#F1F9F2', '#CDE8D2', margins=(10, 9, 10, 10), spacing=4)
                for i, a in enumerate(five_a):
                    pv.addWidget(self._detail_qa_row(
                        f'A{i + 1}', a.get('en_question', ''), _answer_refs_text(a),
                        '#4CAF50',
                        audio=a.get('q_audio'), data=data))
                wv.addWidget(_d_section('五答', '#16A085', p, size=14))

            cv.addWidget(_d_section('Part B 情景对话', '#B26A00', wrap, size=16))

        # ── Part C 故事复述 ──
        pc = pkg.get('partC', {}) or {}
        if pc and _on('C'):
            body, bv = _d_panel('#FBFCFD', '#E5EBF1',
                                margins=(14, 12, 14, 13), spacing=8)
            rows = [('梗概', pc.get('summary', '无'), '#F7F9FB'),
                    ('关键词', pc.get('keywords', '无'), '#F7F9FB')]
            story = pc.get('tts_text', '')
            if story:
                rows.append(('故事全文', story, '#F7F9FB'))
            kp = pc.get('key_points', '')
            if kp:
                rows.append(('答案要点', kp, '#FFFDE7'))
            for lab, val, bg in rows:
                r = QHBoxLayout()
                r.setSpacing(10)
                lb_lab = _d_label(lab, 12, D_SUB, wrap=False)
                lb_lab.setFixedWidth(62)
                lb_lab.setAlignment(Qt.AlignLeft | Qt.AlignTop)
                r.addWidget(lb_lab)
                vp, vv = _d_panel(bg, '#E9EEF3', radius=8,
                                  margins=(11, 8, 11, 9), spacing=0)
                vv.addWidget(_d_label(str(val), 13, '#22333F',
                                      wrap=True, selectable=True))
                r.addWidget(vp, 1)
                bv.addLayout(r)
            # Part C 独白官方录音（包内如 contentB.mp3）→ 标题右侧「原文回放」
            _pc_audio = str(pc.get('audio') or '')
            trail = None
            if _pc_audio:
                trail = _AudioReplayWidget(
                    lambda n=_pc_audio: self._resolve_pkg_media(n, data),
                    tint="#C0392B")
            cv.addWidget(_d_section('Part C 故事复述', '#C0392B', body,
                                    size=16, trailing=trail))

        # 三个 Part 一个都没有 → 这张卡没必要出现
        if cv.count() <= 2:          # 2 = 标题行 + 分割线
            card.deleteLater()
            return None
        return card

    def _detail_qa_row(self, tag, prompt, answer, color,
                       audio=None, reply="", data=None):
        """题目内容里的「Q1 中文提示 → 隐藏答案」一行。

        2026-11-14 扩展：
        · audio：包内的官方音频相对文件名（三问机答 en_audio / 五答问题
          q_audio）→ 行右侧加「原文回放」内嵌小播放器；
        · reply：三问的「英文机答」（en_answer）—— 原文回答文本，
          附在参考问句下面一起展示。
        """
        f = QFrame()
        f.setObjectName("dQA")
        f.setStyleSheet(f"#dQA{{background:#FFFFFF;border:none;"
                        f"border-left:4px solid {color};border-radius:6px;}}")
        h = QHBoxLayout(f)
        h.setContentsMargins(12, 8, 12, 8)
        h.setSpacing(12)

        head = QLabel(f"<b style='color:{color}'>{tag}</b>")
        head.setTextFormat(Qt.RichText)
        _bind_font(head, 12)
        head.setStyleSheet("background:transparent;")
        head.setFixedWidth(88)
        head.setWordWrap(True)
        head.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        h.addWidget(head)

        col = QVBoxLayout()
        col.setSpacing(2)
        if prompt:
            col.addWidget(_d_label(str(prompt), 12, D_SUB, wrap=True, selectable=True))
        col.addWidget(_d_label(str(answer), 13, '#22333F',
                               wrap=True, selectable=True))
        if reply:
            rv = QHBoxLayout()
            rv.setSpacing(6)
            rtag = _d_label("原文回答", 11, '#9C27B0', wrap=False)
            rtag.setStyleSheet("background:transparent;")
            rv.addWidget(rtag)
            rv.addWidget(_d_label(str(reply), 12, '#4A3C56',
                                  wrap=True, selectable=True), 1)
            col.addLayout(rv)
        h.addLayout(col, 1)

        if audio:
            h.addWidget(_AudioReplayWidget(
                lambda n=str(audio), d=data or {}: self._resolve_pkg_media(n, d),
                width=236, tint=color), 0, Qt.AlignVCenter)
        return f

    def _detail_dialog(self, body):
        """详情对话框外壳：渐变底 + 缓动滚动 + Fluent 滚动条 + 主色关闭按钮。"""
        dialog = QDialog(self)
        dialog.setWindowTitle("练习详情")
        dialog.setWindowFlags(dialog.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        dialog.resize(920, 740)
        dialog.setMinimumSize(640, 470)

        root = QWidget(dialog)
        root.setObjectName("dtRoot")
        root.setStyleSheet(
            f"#dtRoot{{background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f"stop:0 {D_BG_TOP},stop:1 {D_BG_BOT});}}")
        rv = QVBoxLayout(root)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)

        area = QScrollArea(root)
        area.setObjectName("dtScroll")
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        area.setStyleSheet("#dtScroll{background:transparent;border:none;}")
        area.viewport().setStyleSheet("background:transparent;")   # 视口才是真正露底的地方

        holder = QWidget()
        holder.setObjectName("dtHolder")
        holder.setStyleSheet("#dtHolder{background:transparent;}")
        hv = QVBoxLayout(holder)
        hv.setContentsMargins(16, 15, 16, 16)      # 底部留够，滚到最后一行不会被按钮压住
        hv.setSpacing(14)
        hv.addWidget(body)
        hv.addStretch(1)
        area.setWidget(holder)
        _SmoothScroll(area)          # 对话框是运行时新建的，要手动挂缓动滚动
        rv.addWidget(area, 1)

        # 底部工具条：白底 + 顶部一根细线。用 QFrame 而不是 QWidget ——
        # ⚠️ QWidget 的 QSS 只认 background/background-clip，**border 不生效**。
        foot = QFrame()
        foot.setObjectName("dtFoot")
        foot.setStyleSheet(
            f"#dtFoot{{background:{D_CARD};border:none;"
            f"border-top:1px solid {D_LINE};}}")
        fv = QVBoxLayout(foot)
        fv.setContentsMargins(16, 12, 16, 14)      # 上 12 / 下 14：按钮不再贴着内容
        btn_close = QPushButton("关闭")
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.setFixedHeight(38)
        btn_close.setMinimumWidth(132)
        _bind_font(btn_close, 14, medium=True)
        btn_close.setStyleSheet(
            f"QPushButton{{background:{D_ACCENT_DEEP};color:#fff;border:none;"
            f"border-radius:10px;padding:0 26px;}}"
            f"QPushButton:hover{{background:#0A8AD0;}}"
            f"QPushButton:pressed{{background:#0979B8;}}")
        btn_close.clicked.connect(dialog.close)
        fv.addWidget(btn_close, alignment=Qt.AlignCenter)
        rv.addWidget(foot)

        outer = QVBoxLayout(dialog)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(root)
        dialog.exec_()

    # ── 旧版 HTML 渲染（QTextBrowser 不支持圆角，仅作异常兜底保留）──
    def _detail_html_legacy(self, item):
        path = item.data(0, Qt.UserRole)
        if not path or not os.path.exists(path):
            return
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # ---- 构建 HTML 详情 ----
        # ⚠ QTextBrowser (Qt WebKit) 仅支持基础 CSS：
        #   ✅ solid background-color / border / border-radius / padding / margin
        #   ✅ font-size / color / font-weight / text-align
        #   ✅ table 布局
        #   ❌ linear-gradient / display:flex / flex-wrap / rgba / opacity / gap
        h = []

        # ═══════════════ 头部 ═══════════════
        pkg_name = _esc(data.get('package', ''))
        ts = _esc(data.get('timestamp', ''))
        # 去除时间戳中的毫秒等无关内容，仅保留「年-月-日 时:分:秒」
        ts_clean = ts.split('.')[0].replace('T', ' ') if ts else ''
        h.append('<table width="100%" cellpadding="0" cellspacing="0"'
                 ' style="background:#5b4fcf;border-radius:8px;margin-bottom:12px">'
                 '<tr><td style="padding:14px 18px;color:#fff">'
                 f'<span style="font-size:16px;font-weight:bold">📋 题目包：{pkg_name}</span>'
                 f'<span style="font-size:12px;color:#d0c8ff;margin-left:12px"> {ts_clean}</span>'
                 '</td></tr></table>')

        # ═══════════════ 录音文件 — 左右双栏（左=A+3Q+C，右=五答） ═══════════════
        rec = data.get('recordings', {})
        # 分两组：左边 = Part A + 三问(Q1-Q3) + Part C，右边 = 五答(A1-A5)
        left_items = []   # Part A, Q1-Q3, Part C
        right_items = []  # A1-A5

        pa = rec.get('partA', '')
        if pa:
            left_items.append(('Part A', os.path.basename(pa)))

        partB_raw = rec.get('partB', {})
        if isinstance(partB_raw, dict):
            for k in ['PartB_Q1','PartB_Q2','PartB_Q3']:
                v = partB_raw.get(k)
                if v is not None:
                    left_items.append((k.replace('PartB_', ''), os.path.basename(v)))
            for k in ['PartB_A1','PartB_A2','PartB_A3','PartB_A4','PartB_A5']:
                v = partB_raw.get(k)
                if v is not None:
                    right_items.append((k.replace('PartB_', ''), os.path.basename(v)))
        elif isinstance(partB_raw, list):
            # list 格式：前 3 个归左(三问)，后 5 个归右(五答)
            for i, r in enumerate(partB_raw):
                item = (f'B{i+1}', os.path.basename(r) if r else '')
                if i < 3:
                    left_items.append(item)
                else:
                    right_items.append(item)

        pc_rec = rec.get('partC', '')
        if pc_rec:
            left_items.append(('Part C', os.path.basename(pc_rec)))

        all_rec = left_items + right_items
        if all_rec:
            # ═══ 录音文件 — 独立卡片，左右双栏（左=A+Q+C，右=五答） ═══
            h.append('<table width="100%" cellpadding="0" cellspacing="0"'
                     ' style="background:#fff;border:2px solid #bbb;border-radius:8px;margin-bottom:16px">'
                     '<tr><td style="background:#e8eaef;padding:10px 14px;'
                     'border-bottom:2px solid #bbb;border-radius:8px 8px 0 0">'
                     '<span style="font-size:15px;font-weight:bold;color:#222">🎙 录音文件</span>'
                     '</td></tr>'
                     '<tr><td style="padding:12px 14px">')

            # 左右双栏（不强制均分，按内容自适应）
            h.append('<table width="100%" cellpadding="0" cellspacing="0"><tr>')

            # ── 左栏：Part A + Q1-Q3 + Part C ──
            h.append('<td valign="top" style="padding-right:10px">')
            h.append('<table cellpadding="4" cellspacing="3" style="font-size:12px">')
            for lab, fname in left_items:
                display = fname if fname else '(无)'
                h.append(f'<tr><td style="background:#eef2ff;border:1px solid #b0bec5;'
                         f'border-radius:4px;padding:5px 9px;color:#283593;word-break:break-all">'
                         f'<b>{lab}</b>: {_esc(display)}</td></tr>')
            h.append('</table></td>')

            # ── 右栏：A1-A5 ──
            h.append('<td valign="top" style="padding-left:10px">')
            h.append('<table cellpadding="4" cellspacing="3" style="font-size:12px">')
            for lab, fname in right_items:
                display = fname if fname else '(无)'
                h.append(f'<tr><td style="background:#eef2ff;border:1px solid #b0bec5;'
                         f'border-radius:4px;padding:5px 9px;color:#283593;word-break:break-all">'
                         f'<b>{lab}</b>: {_esc(display)}</td></tr>')
            h.append('</table></td>')

            h.append('</tr></table></td></tr></table>')

        # ═══════════════ 批改结果 — 左右双栏布局 ═══════════════
        ev = data.get('evaluation', {})
        if ev:
            # ---- 外层容器 ----
            h.append('<table width="100%" cellpadding="0" cellspacing="0"'
                     ' style="background:#fff;border:2px solid #bbb;border-radius:8px;margin-bottom:16px">'
                     '<tr><td style="background:#e8eaef;padding:10px 14px;'
                     'border-bottom:2px solid #bbb;border-radius:8px 8px 0 0">'
                     '<span style="font-size:15px;font-weight:bold;color:#222">📊 批改结果</span>'
                     '</td></tr>'
                     '<tr><td style="padding:14px 16px">')

            # ── 收集数据（满分制：A=20, B每题=2/B总=16, C=24）──
            PART_A_MAX = 20
            PART_B_PER_ITEM = 2
            PART_C_MAX = 24

            acc_val, wer_val, acc_score, acc_color, acc_bg = None, None, None, '#999', '#f5f5f5'
            if 'partA' in ev:
                a = ev['partA']
                acc_val = a.get('accuracy', 0) * 100          # 百分比
                acc_score = a.get('accuracy', 0) * PART_A_MAX   # 满分制得分
                wer_val = a.get('wer', 0)
                acc_color = '#c0392b' if acc_val < 60 else '#e67e22' if acc_val < 80 else '#27ae60'
                acc_bg = '#fce4ec' if acc_val < 60 else '#fff3e0' if acc_val < 80 else '#e8f5e9'

            # Part B：每项存 (标签, 相似度, 得分, 颜色)
            rows_three = []
            if 'partB_three' in ev:
                for i, t in enumerate(ev['partB_three']):
                    sim = t.get('similarity', 0)
                    pts = sim * PART_B_PER_ITEM
                    c = '#c0392b' if sim < 0.6 else '#e67e22' if sim < 0.8 else '#27ae60'
                    rows_three.append((f'三问{i+1}', sim, pts, c))
            rows_five = []
            if 'partB_five' in ev:
                for i, fv in enumerate(ev['partB_five']):
                    sim = fv.get('similarity', 0)
                    pts = sim * PART_B_PER_ITEM
                    c = '#c0392b' if sim < 0.6 else '#e67e22' if sim < 0.8 else '#27ae60'
                    rows_five.append((f'五答{i+1}', sim, pts, c))
            partB_total_items = len(rows_three) + len(rows_five)
            partB_max = partB_total_items * PART_B_PER_ITEM       # 标准 16
            partB_score = (sum(p for _, _, p, _ in rows_three)
                           + sum(p for _, _, p, _ in rows_five))

            has_partC = 'partC' in ev
            partC_score = None
            partC_sim_pct = None
            partC_color = '#999'
            if has_partC:
                sem_sim = ev["partC"].get("semantic_sim")
                if sem_sim is not None:
                    # 兼容旧记录（可能为字符串）和新格式（float 0~1）
                    try:
                        sem_sim = float(sem_sim)
                    except (TypeError, ValueError):
                        sem_sim = None
                if sem_sim is not None:
                    partC_sim_pct = sem_sim * 100
                    partC_score = sem_sim * PART_C_MAX
                    partC_color = "#4caf50" if sem_sim >= 0.8 else ("#ff9800" if sem_sim >= 0.6 else "#f44336")

            # ── 总分横幅（跨全宽，放在左右双栏上方）──
            TOTAL_MAX = PART_A_MAX + partB_max + PART_C_MAX   # 标准 60
            total_score = 0.0
            if acc_score is not None:
                total_score += acc_score
            total_score += partB_score
            if partC_score is not None:
                total_score += partC_score
            total_ratio = total_score / TOTAL_MAX if TOTAL_MAX else 0
            total_color = '#c0392b' if total_ratio < 0.6 else '#e67e22' if total_ratio < 0.8 else '#27ae60'

            h.append(f'<table width="100%" cellpadding="0" cellspacing="0"'
                     f' style="border:1.5px solid #9FA8DA;border-radius:8px;background:#E8EAF6;margin-bottom:10px"><tr>'
                     f'<td style="padding:12px 18px;font-size:15px;color:#333;font-weight:bold;white-space:nowrap;text-align:center">'
                     f'总分：<b style="font-size:20px;color:{total_color}">{total_score:.1f}/{TOTAL_MAX}</b>'
                     f'</td></tr></table>')

            # ── 左右双栏（强制 50/50）：左=A+B总分+C，右=3Q+5A ──
            h.append('<table width="100%" cellpadding="0" cellspacing="0"'
                     ' style="table-layout:fixed">')

            # ═══ 左栏 (50%)：Part A → Part B 总分 → Part C ═══
            h.append('<tr><td valign="top" style="width:50%;padding-right:10px">')

            # --- Part A 得分（蓝底）---
            if acc_score is not None:
                h.append(f'<table width="100%" cellpadding="0" cellspacing="0"'
                         f' style="border:1.5px solid #ccc;border-radius:6px;background:#e3f2fd;margin-bottom:8px"><tr>'
                         f'<td style="padding:10px 14px;font-size:14px;color:#333;font-weight:bold;vertical-align:middle;white-space:nowrap">'
                         f'Part A 得分：<b style="font-size:18px;color:{acc_color}">{acc_score:.1f}/{PART_A_MAX}</b>'
                         f'</td></tr><tr>'
                         f'<td colspan="2" style="padding:4px 14px 10px;font-size:12px;color:#666;border-top:1px solid rgba(0,0,0,.08)">'
                         f'准确率 {acc_val:.1f}% &nbsp;&nbsp; WER: {wer_val:.2f}'
                         f'</td></tr></table>')

            # --- Part B 总分（固定浅粉底）---
            if rows_three or rows_five:
                partB_accent = '#c06262'
                h.append(f'<table width="100%" cellpadding="0" cellspacing="0"'
                         f' style="border:1.5px solid #e8c4c4;border-radius:6px;background:#F5D5D5;margin-bottom:10px"><tr>'
                         f'<td style="padding:10px 14px;font-size:14px;color:#333;font-weight:bold;vertical-align:middle">'
                         f'Part B 总分：<b style="font-size:18px;color:{partB_accent}">{partB_score:.1f}/{partB_max}</b>'
                         f'</td></tr><tr>'
                         f'<td style="padding:4px 14px 10px;font-size:12px;color:#666;border-top:1px solid rgba(0,0,0,.08)">'
                         f'{len(rows_three)} 问 + {len(rows_five)} 答，每题 {PART_B_PER_ITEM} 分'
                         f'</td></tr></table>')

            # --- Part C（黄底；上面得分，下面匹配度+要点覆盖）---
            if has_partC and partC_score is not None:
                cov = _esc(ev["partC"].get("coverage", ""))
                h.append(f'<table width="100%" cellpadding="0" cellspacing="0"'
                         f' style="border:1.5px solid #ccc;border-radius:6px;background:#fffde7;margin-bottom:8px"><tr>'
                         f'<td style="padding:10px 14px;font-size:14px;color:#333;font-weight:bold;vertical-align:middle">'
                         f'Part C 得分：<b style="font-size:18px;color:{partC_color}">{partC_score:.1f}/{PART_C_MAX}</b>'
                         f'</td></tr><tr>'
                         f'<td style="padding:4px 14px 10px;font-size:12px;color:#666;border-top:1px solid rgba(0,0,0,.08)">'
                         f'匹配度 {partC_sim_pct:.1f}% &nbsp;&nbsp; 要点覆盖: {cov}'
                         f'</td></tr></table>')

            h.append('</td>')  # 关闭左栏

            # ═══ 右栏 (50%)：三问 → 五答 ═══
            h.append('<td valign="top" style="width:50%;padding-left:10px">')

            # --- 三问（匹配度 + 得分）---
            if rows_three:
                h.append('<table width="100%" cellpadding="0" cellspacing="0"'
                         ' style="border:1.5px solid #e1bee7;border-radius:6px;background:#fdf2ff;margin-bottom:8px">')
                for lab, sim, pts, c in rows_three:
                    h.append(f'<tr><td style="background:#fdf2ff;border-left:5px solid #9c27b0;'
                             f'padding:7px 12px;font-size:13px">'
                             f'{lab} 匹配度：<b>{sim*100:.1f}%</b>'
                             f' &nbsp;得分：<b style="color:{c};font-size:15px">{pts:.1f}/{PART_B_PER_ITEM}</b>'
                             f'</td></tr>')
                h.append('</table>')

            # --- 五答 ---
            if rows_five:
                h.append('<table width="100%" cellpadding="0" cellspacing="0"'
                         ' style="border:1.5px solid #a5d6a7;border-radius:6px;background:#e8f5e9">')
                for lab, sim, pts, c in rows_five:
                    h.append(f'<tr><td style="background:#e8f5e9;border-left:5px solid #4caf50;'
                             f'padding:7px 12px;font-size:13px">'
                             f'{lab} 匹配度：<b>{sim*100:.1f}%</b>'
                             f' &nbsp;得分：<b style="color:{c};font-size:15px">{pts:.1f}/{PART_B_PER_ITEM}</b>'
                             f'</td></tr>')
                h.append('</table>')

            h.append('</td></tr>')  # 关闭右栏 + 行
            h.append('</table>')  # 关闭左右双栏

            h.append('</td></tr></table>')  # 关闭外层容器

        # ═══════════════ 题目内容 — 粗边框卡片 ═══════════════
        pkg = data.get('package_data', {})
        if pkg:
            h.append('<table width="100%" cellpadding="0" cellspacing="0"'
                     ' style="background:#fff;border:2px solid #bbb;border-radius:8px;margin-bottom:14px">'
                     '<tr><td style="background:#e8eaef;padding:10px 14px;'
                     'border-bottom:2px solid #bbb;border-radius:8px 8px 0 0">'
                     '<span style="font-size:15px;font-weight:bold;color:#222">📝 题目内容</span>'
                     '</td></tr>'
                     '<tr><td style="padding:14px 16px">')

            pa = pkg.get('partA', {})
            if pa:
                # ═══ Part A 独立卡片 ═══
                h.append('<table width="100%" cellpadding="0" cellspacing="0"'
                         ' style="border:2px solid #3498db;border-radius:6px;margin-bottom:12px">'
                         '<tr><td style="background:#3498db;padding:7px 14px;'
                         'border-radius:4px 4px 0 0">'
                         '<span style="font-size:14px;font-weight:bold;color:#fff">📘 Part A 原文</span>'
                         '</td></tr><tr><td style="padding:10px 14px;background:#f4f8fb;'
                         'font-size:13px;line-height:1.6;white-space:pre-wrap;word-break:break-all">'
                         f'{_esc(pa.get("hidden_text", "无"))}'
                         '</td></tr></table>')

            pb = pkg.get('partB', {})
            if pb:
                # ═══ Part B 独立卡片 ═══
                h.append('<table width="100%" cellpadding="0" cellspacing="0"'
                         ' style="border:2px solid #f39c12;border-radius:6px;margin-bottom:12px">'
                         '<tr><td style="background:#f39c12;padding:7px 14px;'
                         'border-radius:4px 4px 0 0">'
                         '<span style="font-size:14px;font-weight:bold;color:#fff">📙 Part B 情景对话</span>'
                         '</td></tr><tr><td style="padding:10px 14px">')

                h.append(f'<div style="background:#fef9e7;border-left:4px solid #f1c40f;'
                         f'padding:8px 12px;margin-bottom:8px;font-size:13px;line-height:1.6">'
                         f'{_esc(pb.get("situation", "无"))}</div>')

                lt = pb.get('listening_text', '')
                if lt:
                    h.append(f'<div style="background:#eaf2f8;border-left:4px solid #3498db;'
                             f'padding:8px 12px;margin-bottom:8px;font-size:13px;line-height:1.5;white-space:pre-wrap;word-break:break-all">'
                             f'{_esc(lt)}</div>')

                three_q = pb.get('three_questions', [])
                if three_q:
                    h.append('<div style="margin-bottom:6px;font-size:13px;font-weight:bold;color:#8e44ad">三问</div>')
                    h.append('<table width="100%" cellpadding="0" cellspacing="3"'
                             ' style="background:#fdf2ff;border:1px solid #e1bee7;border-radius:4px;margin-bottom:8px">')
                    for i, q in enumerate(three_q):
                        prompt = q.get('cn_prompt', '')
                        answer = _answer_refs_html(q)
                        h.append(f'<tr>'
                                 f'<td style="padding:5px 10px;white-space:nowrap;color:#8e44ad;font-size:12px;width:35%">'
                                 f'<b>Q{i+1}</b> {_esc(prompt)}</td>'
                                 f'<td style="padding:5px 10px;font-size:12px;line-height:1.6;border-top:1px solid #f3e5f5">'
                                 f'{answer}</td></tr>')
                    h.append('</table>')

                five_a = pb.get('five_answers', [])
                if five_a:
                    h.append('<div style="margin-bottom:6px;font-size:13px;font-weight:bold;color:#16a085">五答</div>')
                    h.append('<table width="100%" cellpadding="0" cellspacing="3"'
                             ' style="background:#e8f5e9;border:1px solid #a5d6a7;border-radius:4px">')
                    for i, a in enumerate(five_a):
                        question = a.get('en_question', '')
                        answer = _answer_refs_html(a)
                        h.append(f'<tr>'
                                 f'<td style="padding:5px 10px;white-space:nowrap;color:#16a085;font-size:12px;width:35%">'
                                 f'<b>A{i+1}</b> {_esc(question)}</td>'
                                 f'<td style="padding:5px 10px;font-size:12px;line-height:1.6;border-top:1px solid #c8e6c9">'
                                 f'{answer}</td></tr>')
                    h.append('</table>')

                h.append('</td></tr></table>')

            pc = pkg.get('partC', {})
            if pc:
                # ═══ Part C 独立卡片 ═══
                h.append('<table width="100%" cellpadding="0" cellspacing="0"'
                         ' style="border:2px solid #e74c3c;border-radius:6px;margin-bottom:8px">'
                         '<tr><td style="background:#e74c3c;padding:7px 14px;'
                         'border-radius:4px 4px 0 0">'
                         '<span style="font-size:14px;font-weight:bold;color:#fff">📕 Part C 故事复述</span>'
                         '</td></tr><tr><td style="padding:10px 14px">')
                h.append('<table width="100%" cellpadding="4" cellspacing="2">')
                h.append(f'<tr><td width="70" style="color:#666;font-size:13px">梗概</td>'
                         f'<td style="background:#f8f9fa;border-radius:4px;padding:6px 10px;'
                         f'font-size:13px;line-height:1.5">{_esc(pc.get("summary", "无"))}</td></tr>')
                h.append(f'<tr><td style="color:#666;font-size:13px">关键词</td>'
                         f'<td style="background:#f8f9fa;border-radius:4px;padding:6px 10px;'
                         f'font-size:13px;line-height:1.5">{_esc(pc.get("keywords", "无"))}</td></tr>')
                story = pc.get('tts_text', '')
                if story:
                    h.append(f'<tr><td style="vertical-align:top;color:#666;font-size:13px">故事全文</td>'
                             f'<td style="background:#f8f9fa;border-radius:4px;padding:8px 12px;'
                             f'font-size:13px;line-height:1.5;white-space:pre-wrap;word-break:break-all">'
                             f'{_esc(story)}</td></tr>')
                kp = pc.get('key_points', '')
                if kp:
                    h.append(f'<tr><td style="vertical-align:top;color:#666;font-size:13px">答案要点</td>'
                             f'<td style="background:#fffde7;border-radius:4px;padding:8px 12px;'
                             f'font-size:13px;line-height:1.6">{_esc(kp)}</td></tr>')
                h.append('</table>')
                h.append('</td></tr></table>')

            h.append('</td></tr></table>')

        h.append('<div style="margin-top:14px;text-align:center;font-size:11px;color:#aaa;padding-bottom:4px">'
                 '⚠ 批改结果基于离线语音识别，仅供参考。')

        self._show_detail_dialog('\n'.join(h), is_html=True)

    def _show_detail_dialog(self, content, is_html=False):
        dialog = QDialog(self)
        dialog.setWindowTitle("练习详情")
        dialog.setWindowFlags(dialog.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        dialog.resize(880, 720)
        dialog.setMinimumSize(600, 440)

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(0, 0, 0, 0)
        # 浅灰外框
        outer = QWidget()
        outer.setStyleSheet("background:#f5f6fa")
        outer_layout = QVBoxLayout(outer)
        outer_layout.setContentsMargins(14, 12, 14, 8)

        browser = QTextBrowser(outer)
        browser.setFont(QFont("Microsoft YaHei", 11))
        if is_html:
            browser.setHtml(content)
        else:
            browser.setPlainText(content)
        browser.setOpenExternalLinks(False)
        browser.setStyleSheet("QTextBrowser { background:transparent; border:none; }")

        outer_layout.addWidget(browser)

        btn_close = QPushButton("  关闭  ", outer)
        btn_close.setFont(QFont("Microsoft YaHei", 11))
        btn_close.setMinimumHeight(36)
        btn_close.clicked.connect(dialog.close)
        btn_close.setStyleSheet("""
            QPushButton {
                background: #5b4fcf;
                color: white;
                border: none;
                border-radius: 6px;
                font-weight: bold;
                font-size: 13px;
                padding: 6px 28px;
            }
            QPushButton:hover { background: #4a3eb8; }
            QPushButton:pressed { background: #3d32a0; }
        """)
        outer_layout.addWidget(btn_close, alignment=Qt.AlignCenter)

        layout.addWidget(outer)
        dialog.setLayout(layout)
        dialog.exec_()


def _esc(s):
    """HTML 转义，防止 XSS 和排版破坏"""
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')\
                  .replace('"', '&quot;').replace('\n', '<br>')


def _vosk_model_ansi(path):
    """用 ANSI 代码页重试加载 vosk 模型 —— 兼容含中文等非 ASCII 字符的路径。

    ❗根因（2026-10-01 实测定位）：`vosk.Model(path)` 内部只是
    `_c.vosk_model_new(path.encode("utf-8"))`，真正解析路径的是 **libvosk.dll
    (C++/Kaldi) 里的原生文件 API** —— Windows 上它按「ANSI 代码页」(简中=GBK)
    解释路径字节，拿到 UTF-8 字节串就乱码 → 找不到目录 → 返回 NULL →
    `raise Exception("Failed to create a model")`。
    实测（中文目录 + 同一份完整模型）：
        vosk_model_new(path.encode("utf-8")) -> NULL
        vosk_model_new(path.encode("mbcs"))  -> 句柄有效
    推论：① 路径用 `os.path` 还是 `pathlib` 拼**完全无关**，瓶颈在 C 库编码；
          ② 路径只要含中文，标准调用必失败（哪怕模型目录存在、路径合法）。
    这里跳过 vosk 封装，直接用 cffi 接口传 ANSI 编码路径。
    """
    try:
        import vosk as _v
    except Exception:
        return None
    for enc in ("mbcs", "cp936"):
        try:
            h = _v._c.vosk_model_new(path.encode(enc))
        except Exception:
            continue
        if h != _v._ffi.NULL:
            m = _v.Model.__new__(_v.Model)
            m._handle = h        # 交给 Model.__del__ 正常释放
            return m
    return None


def load_vosk_model():
    if not VOSK_AVAILABLE:
        return None
    # ❗11-14 修复「默认路径报 Vosk 模型不可用，手动指定别的路径就正常，
    #   再指回原本的路径也正常」：component_dir() 只拼 model_root/标准名，
    #   而安装包内置的 vosk 模型在 _internal/ 下，两者根目录不同 → 默认路径
    #   根本不存在。component_status() / refresh_runtime_paths() 走的都是
    #   resolve_component_dir()（带内置候选回退），所以自检显示「√ 可用」、
    #   重新批改却加载失败。用户在设置里手动指定路径会写 model_dirs 覆盖
    #   root，令 component_dir() 恰好指到真实模型目录 —— 于是换路径好、
    #   换回原路径也好，跟模型文件本身、下载、缓存都无关。
    model_path = resolve_component_dir("vosk")
    if not _component_valid("vosk", model_path):
        return None
    try:
        from vosk import Model as _VoskModel
    except Exception as e:
        print(f"[VOSK] vosk 导入失败: {e}")
        return None
    try:
        return _VoskModel(model_path)
    except Exception as e:
        # 中文路径兜底：改用 ANSI 编码重试（详见 _vosk_model_ansi 注释）
        m = _vosk_model_ansi(model_path)
        if m is not None:
            print(f"[VOSK] 路径含非 ASCII 字符，已用 ANSI 兼容模式加载模型: {model_path}")
            return m
        print(f"[VOSK] 模型加载失败: {type(e).__name__}: {e}")
        return None

# ===== 更新检查（提示 + 一键自动更新：下载安装包→安装向导→自动重启）=====
APP_VERSION = "2.8"   # 当前版本号；发布新版本时只改这一处
# version.json 放在 GitHub 仓库根目录。更新源顺序：
#   1) GitHub API：读实时文件、无 CDN 缓存，改完立即生效（优先）；
#   2) jsDelivr：国内直连快，但有缓存，作兜底；
#   3) raw.githubusercontent：常被墙，最后兜底。
# 按顺序取第一个返回合法 version.json 的源（全部失败则跳过本次检查，不影响使用）。
UPDATE_INFO_URLS = [
    "https://api.github.com/repos/FallingLighty/SoloTalk/contents/version.json?ref=main",
    "https://cdn.jsdelivr.net/gh/FallingLighty/SoloTalk@main/version.json",
    "https://fastly.jsdelivr.net/gh/FallingLighty/SoloTalk@main/version.json",
    "https://raw.githubusercontent.com/FallingLighty/SoloTalk/main/version.json",
]
UPDATE_INFO_URL = UPDATE_INFO_URLS[0]   # 兼容旧引用/日志展示
# 平台通道：桌面版读 desktop；手机/安卓版打包时把该值改为 "mobile"
CHANNEL = "mobile" if hasattr(sys, "getandroidapilevel") else "desktop"


class UpdateChecker(QThread):
    update_available = pyqtSignal(dict)   # {version, notes, url}
    no_update = pyqtSignal()              # 检查完成：已是最新（供手动检查给提示）
    check_failed = pyqtSignal(str)        # 检查完成：无法获取更新信息（网络/源不可用/解析失败）

    def run(self):
        print(f"[UPDATE] 开始检查更新（通道={CHANNEL}，本机版本={APP_VERSION}）")
        data = None
        for url in UPDATE_INFO_URLS:
            try:
                # 加时间戳绕开 CDN 缓存，尽量读到最新提交（对 GitHub API 无害）
                _sep = "&" if "?" in url else "?"
                _url = f"{url}{_sep}t={int(time.time())}"
                req = urllib.request.Request(
                    _url,
                    headers={"User-Agent": f"SoloTalk/{APP_VERSION}"},
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    text = resp.read().decode("utf-8")
                parsed = json.loads(text)
                # GitHub API 返回的是包装结构：{content: base64, encoding: "base64", ...}
                if isinstance(parsed, dict) and parsed.get("encoding") == "base64" and "content" in parsed:
                    import base64
                    parsed = json.loads(base64.b64decode(parsed["content"]).decode("utf-8"))
                # 校验是否为合法的 version.json（必须含 desktop / mobile 通道）
                if not (isinstance(parsed, dict) and ("desktop" in parsed or "mobile" in parsed)):
                    raise ValueError("version.json 结构异常")
                data = parsed
                print(f"[UPDATE] version.json 读取成功（来源: {url}）")
                break
            except Exception as e:
                print(f"[UPDATE] 该源不可用，换下一个: {url}  ({type(e).__name__}: {e})")
        if data is None:
            print("[UPDATE] 所有更新源均不可用（已忽略，不影响使用）")
            self.check_failed.emit("无法连接更新服务器（所有更新源均不可用）")
            return
        try:
            info = data.get(CHANNEL, data.get("desktop", {}))
            if not info:
                print(f"[UPDATE] version.json 缺少 {CHANNEL} 通道信息，跳过")
                self.check_failed.emit(f"更新信息缺少 {CHANNEL} 通道")
                return
            latest = str(info.get("version", ""))
            if latest and self._is_newer(latest, APP_VERSION):
                # setup_url / setup_size / setup_sha256 是「自动更新」用的安装包直链与新字段；
                # 老版本客户端只认 url，忽略多出来的字段，所以向下兼容。
                _setup_url = str(info.get("setup_url", "") or "").strip()
                _setup_size = 0
                try:
                    _setup_size = int(info.get("setup_size", 0) or 0)
                except Exception:
                    _setup_size = 0
                print(f"[UPDATE] 发现新版本 {latest}（本机 {APP_VERSION}），"
                      f"安装包: {_setup_url or '(未提供直链)'}")
                self.update_available.emit({
                    "version": latest,
                    "notes": info.get("notes", ""),
                    "url": info.get("url", ""),
                    "setup_url": _setup_url,
                    "setup_size": _setup_size,
                    "setup_sha256": str(info.get("setup_sha256", "") or "").strip(),
                })
            else:
                print(f"[UPDATE] 已是最新（本机 {APP_VERSION} >= 远端 {latest}），无需更新")
                self.no_update.emit()
        except Exception as e:
            print(f"[UPDATE] 解析失败（已忽略）: {e}")
            self.check_failed.emit(f"解析更新信息失败：{e}")

    @staticmethod
    def _is_newer(latest, current):
        def _t(v):
            return tuple(int(x) for x in str(v).split(".") if x.strip().isdigit())
        try:
            return _t(latest) > _t(current)
        except Exception:
            return False


# ---------------------------- 自动更新：下载安装包 ----------------------------
UPDATE_DIRNAME = "updates"

# 更新包下载源：GitHub release 直连在国内实测常只有 0.1 MB/s（135MB 要 20 分钟以上），
# 下面几个是「在原始 URL 前直接拼前缀」的通用加速代理，下载前先测速再挑最快的；
# 直连永远留在候选里（代理全挂时仍能下）。
_UPDATE_GH_PROXIES = [
    "https://gh-proxy.com/",
    "https://ghproxy.net/",
    "https://ghfast.top/",
]


def _update_urls(setup_url):
    """安装包候选源：GitHub 直连 + 加速前缀。非 GitHub 地址原样返回（只有它自己）。"""
    u = str(setup_url or "").strip()
    if not u:
        return []
    cands = [u]
    if "github.com/" in u:
        for pre in _UPDATE_GH_PROXIES:
            cand = pre + u
            if cand not in cands:
                cands.append(cand)
    return cands


def _update_dir():
    """安装包落地目录（挂在可写数据根下，`{localappdata}\\SoloTalk\\updates`）。"""
    d = os.path.join(_DATA_DIR, UPDATE_DIRNAME)
    try:
        os.makedirs(d, exist_ok=True)
    except Exception:
        pass
    return d


def _update_pkg_path(url, version=""):
    """安装包本地路径：优先用 URL 里的文件名，取不到就用版本号拼。"""
    name = ""
    try:
        name = os.path.basename(urllib.parse.urlparse(url).path)
        name = urllib.parse.unquote(name)
    except Exception:
        name = ""
    if not name.lower().endswith(".exe"):
        name = f"SoloTalk_Setup_{version or 'new'}.exe"
    # 文件名里不许出现路径分隔符
    name = name.replace("\\", "_").replace("/", "_")
    return os.path.join(_update_dir(), name)


def _local_pkg_ready(info):
    """本地是否已经存在与 info 匹配的安装包（大小一致才算），有则返回路径。

    用途：用户上次「稍后安装」后不用重新下 142MB。
    """
    url = str((info or {}).get("setup_url", "") or "")
    if not url:
        return ""
    p = _update_pkg_path(url, str((info or {}).get("version", "")))
    if not os.path.isfile(p):
        return ""
    try:
        size = os.path.getsize(p)
    except Exception:
        return ""
    expect = int((info or {}).get("setup_size", 0) or 0)
    if expect and size != expect:
        return ""
    if size < 1024 * 1024:      # 太小的必然是坏包/错误页
        return ""
    return p


def _cleanup_old_update_pkgs(max_age_days=14):
    """清理 updates 里确实用不上的安装包。

    只删两种：
      ① 文件名版本 **正好等于** 当前程序版本 —— 就是刚装完的那个，留着没意义；
      ② 下载后放了超过 max_age_days 天还没用 —— 早过期了，白占 135MB。

    ❗绝不能按「版本号 <= 当前版本」判断（旧实现就是这么写的，踩了两次）：
      它会把「已下载、还没装」的包一起删掉。实测日志 11:56:17：
        「本地已有安装包，直接进入安装确认：…\\SoloTalk_Setup_2.7.exe」
        「已清理 1 个过期安装包」
      弹框说「包已就绪」的同一秒，包被删了，用户点「是」自然装不上，
      还得从头再下 135MB。凡是「已就绪」的包都必须在磁盘上活到装完为止。
    """
    d = _update_dir()
    try:
        names = os.listdir(d)
    except Exception:
        return

    def _ver_key(v):
        return tuple(int(x) for x in str(v).split(".") if x.strip().isdigit())

    now = time.time()
    removed = 0
    for name in names:
        if not name.lower().endswith(".exe"):
            continue
        path = os.path.join(d, name)
        m = re.search(r"(\d+(?:\.\d+)+)", name)
        same_as_installed = False
        if m:
            try:
                same_as_installed = _ver_key(m.group(1)) == _ver_key(APP_VERSION)
            except Exception:
                same_as_installed = False
        try:
            too_old = (now - os.path.getmtime(path)) > max_age_days * 86400
        except Exception:
            too_old = False
        if not (same_as_installed or too_old):
            continue
        try:
            os.remove(path)
            removed += 1
            print(f"[UPDATE] 清理安装包 {name}"
                  f"（{'与当前版本相同，已装完' if same_as_installed else '超过 %d 天' % max_age_days}）")
        except Exception as e:
            print(f"[UPDATE] 清理旧安装包失败 {name}: {e}")
    if removed:
        print(f"[UPDATE] 已清理 {removed} 个过期安装包")


class UpdateDownloader(QThread):
    """下载新版安装包：复用 `_download_with_retry`（多源测速 + 断点续传 + 重试）。

    体积约 140MB，GitHub 直链在国内实测常只有 0.1 MB/s（要 20 分钟以上），所以：
    ① 先对 GitHub 直连 + 若干加速前缀做抽样测速，从最快的源开始下；
    ② 保留 .part 断点，用户中途取消/失败后重来能接着下；
    ③ 下完必须校验大小，再（可选）校验 SHA256。
    """

    sig_progress = pyqtSignal(int, int, float)   # done, total, MB/s
    sig_status = pyqtSignal(str)                 # 阶段说明（测速 / 换源 / 重试）
    sig_done = pyqtSignal(str)                   # 本地安装包路径
    sig_fail = pyqtSignal(str)

    def __init__(self, urls, dest, expected_size=0, expect_sha256="", parent=None):
        super().__init__(parent)
        # urls 可以是单个 URL，也可以是候选源列表（多于一个时会先测速排序）
        self.urls = [urls] if isinstance(urls, str) else [u for u in (urls or []) if u]
        self.url = self.urls[0] if self.urls else ""
        self.dest = dest
        self.expected_size = int(expected_size or 0)
        self.expect_sha256 = (expect_sha256 or "").strip().lower()
        self._cancel = threading.Event()
        self._last_t = 0.0
        self._last_done = 0
        self._speed = 0.0

    def cancel(self):
        self._cancel.set()

    def _on_progress(self, done, total, label=""):
        if done < 0:      # -1 是「正在测速/换源/重试」的心跳，不是真实字节数
            self.sig_status.emit(str(label or ""))
            return
        now = time.time()
        if not self._last_t:
            self._last_t, self._last_done = now, done
        elif now - self._last_t >= 0.4:
            dt = max(0.001, now - self._last_t)
            self._speed = max(0.0, (done - self._last_done) / dt / (1024 * 1024))
            self._last_t, self._last_done = now, done
        self.sig_progress.emit(int(done), int(total or self.expected_size), self._speed)

    def run(self):
        try:
            os.makedirs(os.path.dirname(self.dest) or ".", exist_ok=True)
            print(f"[UPDATE] 候选下载源 {len(self.urls)} 个："
                  + "、".join(_host_of(u) for u in self.urls))
            ok, err = _download_with_retry(
                self.urls, self.dest, progress=self._on_progress,
                cancel=self._cancel, attempts=2, label="更新包",
                pick=True, pick_skip_head=True, parts=_UPDATE_PARTS)
            if not ok:
                self.sig_fail.emit(err or "下载失败（网络中断或更新源不可用）")
                return
            size = os.path.getsize(self.dest)
            if self.expected_size and size != self.expected_size:
                try:
                    os.remove(self.dest)
                except Exception:
                    pass
                self.sig_fail.emit(
                    f"安装包不完整（{size} / 应为 {self.expected_size} 字节），已删除，请重试")
                return
            if self.expect_sha256:
                h = hashlib.sha256()
                with open(self.dest, "rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(chunk)
                if h.hexdigest().lower() != self.expect_sha256:
                    try:
                        os.remove(self.dest)
                    except Exception:
                        pass
                    self.sig_fail.emit("安装包校验失败（SHA256 不符），已删除，请重试")
                    return
            print(f"[UPDATE] 安装包下载完成：{self.dest}（{size} 字节）")
            self.sig_done.emit(self.dest)
        except Exception as e:
            print(f"[UPDATE] 下载异常: {type(e).__name__}: {e}")
            self.sig_fail.emit(f"{type(e).__name__}: {e}")


class UpdateDownloadDialog(QDialog):
    """下载进度框：进度条 + 速度 + 取消。

    下载成功 accept 并把路径写进 `downloaded_path`；
    用户取消 → reject（`err` 为空、路径为空，调用方直接静默返回）；
    下载失败 → reject 并填 `err`。
    """

    def __init__(self, parent, info):
        super().__init__(parent)
        self.info = info or {}
        self.downloaded_path = ""
        self.err = ""
        self._dl = None
        ver = str(self.info.get("version", ""))
        url = str(self.info.get("setup_url", "") or "")
        self.dest = _update_pkg_path(url, ver)

        self.setWindowTitle("下载更新")
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.setMinimumWidth(470)
        self.setModal(True)
        self.setStyleSheet(f"QDialog {{ background:{D_CARD}; }}")
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 18)
        root.setSpacing(12)
        root.addWidget(_d_label(f"正在下载 SoloTalk {ver}", 16, D_TEXT, medium=True))
        self.hint = _d_label("正在连接更新服务器…", 12, D_MUTED)
        root.addWidget(self.hint)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.bar.setFixedHeight(10)
        self.bar.setTextVisible(False)
        self.bar.setStyleSheet(
            "QProgressBar { background:#EAF0F5; border:none; border-radius:5px; }"
            f"QProgressBar::chunk {{ background:{D_ACCENT_DEEP}; border-radius:5px; }}")
        root.addWidget(self.bar)
        self.detail = _d_label("", 12, D_SUB)
        root.addWidget(self.detail)
        foot = QHBoxLayout()
        foot.addStretch(1)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setCursor(Qt.PointingHandCursor)
        self.btn_cancel.setFixedHeight(38)
        self.btn_cancel.setMinimumWidth(104)
        _bind_font(self.btn_cancel, 13)
        self.btn_cancel.setStyleSheet(FluentMessageDialog._btn_qss("secondary"))
        self.btn_cancel.clicked.connect(self._on_cancel)
        foot.addWidget(self.btn_cancel)
        root.addLayout(foot)

        self._dl = UpdateDownloader(
            _update_urls(url) or [url], self.dest,
            expected_size=self.info.get("setup_size", 0),
            expect_sha256=self.info.get("setup_sha256", ""),
            parent=self)
        self._dl.sig_progress.connect(self._on_progress)
        self._dl.sig_status.connect(self._on_status)
        self._dl.sig_done.connect(self._on_done)
        self._dl.sig_fail.connect(self._on_fail)
        QTimer.singleShot(0, self._dl.start)

    def _on_status(self, text):
        """测速 / 换源 / 重试阶段的心跳：进度条还没动，得让用户看到没卡死。"""
        t = str(text or "").strip()
        if t:
            self.hint.setText(f"{t}…")

    def _on_progress(self, done, total, speed):
        if not getattr(self, "_started_shown", False):
            self._started_shown = True
            self.hint.setText("下载中…可以点「取消」暂停，下次会接着下（断点续传）")
        if total > 0:
            self.bar.setValue(int(min(1000, done * 1000.0 / total)))
            self.detail.setText(
                f"{done / 1048576:.1f} / {total / 1048576:.1f} MB"
                + (f"    {speed:.1f} MB/s" if speed > 0.05 else ""))
        else:
            self.bar.setValue(0)
            self.detail.setText(f"{done / 1048576:.1f} MB" +
                                (f"    {speed:.1f} MB/s" if speed > 0.05 else ""))

    def _on_done(self, path):
        self.downloaded_path = path
        self.accept()

    def _on_fail(self, msg):
        self.err = msg or "下载失败"
        self.reject()

    def _on_cancel(self):
        if self._dl is not None:
            self._dl.cancel()
        self.reject()

    def closeEvent(self, event):
        if self._dl is not None and self._dl.isRunning():
            self._dl.cancel()
        super().closeEvent(event)


# ================== 组件下载/安装对话框（首次启动向导 & 模型检查页共用） ==================
class ModelSetupWorker(QThread):
    """后台下载并安装组件：进度/单项结果/总结果都通过信号回 UI 线程。

    三个组件来自**不同服务器**（vosk=alphacephei / bge=hf-mirror / mpv=SourceForge-GitHub），
    各自限速互不干扰，所以并行下是真的更快：慢的 vosk（40~90KB/s）在后台慢慢跑，
    bge（5.7MB/s）不会被它堵住。实测同一主机多线程分块反而更慢，所以这里是
    「每组件一个线程」，不是「同一文件分块并发」。
    """
    sig_progress = pyqtSignal(float, str)     # 0~1 总进度, 说明文字
    sig_item = pyqtSignal(str, bool, str)     # key, 是否成功, 说明
    sig_done = pyqtSignal(dict)               # {key: (ok, msg)}

    def __init__(self, keys, parent=None, parallel=True):
        super().__init__(parent)
        self.keys = [k for k in COMPONENT_ORDER if k in keys]
        self.parallel = bool(parallel) and len(self.keys) > 1
        self._cancel = threading.Event()
        self._prog = {}                       # key -> (done, total, label)
        self._lock = threading.Lock()
        self._results = {}

    def cancel(self):
        self._cancel.set()

    # ---------- 子线程侧 ----------
    def _set_prog(self, key, done, total, label):
        with self._lock:
            self._prog[key] = (max(done, 0), total or 0, label or "")

    def _run_one(self, key):
        def _cb(done, total, label=""):
            self._set_prog(key, done, total, label)
        ok, msg = install_component(key, _cb, self._cancel)
        with self._lock:
            self._results[key] = (ok, msg)
        self.sig_item.emit(key, ok, msg)

    # ---------- 汇总 ----------
    def _emit_progress(self):
        with self._lock:
            snap = dict(self._prog)
        n = max(len(self.keys), 1)
        frac, parts = 0.0, []
        for key in self.keys:
            done, total, label = snap.get(key, (0, 0, ""))
            frac += (min(1.0, done / float(total)) if total else 0.0) / n
            short = COMPONENT_META[key]["name"].split()[0]
            parts.append(f"{short} {_human_size(done)}/{_human_size(total)}" if total
                         else f"{short} {label or '准备中…'}")
        head = "并行下载：" if self.parallel else "下载："
        self.sig_progress.emit(min(1.0, max(0.0, frac)), head + " · ".join(parts))

    def run(self):
        if not self.parallel:                 # 单组件：沿用原来的同步路径
            key = self.keys[0]
            self.sig_item.emit(key, False, "准备中…")
            self._prog[key] = (0, 0, "准备中…")

            def _cb(done, total, label=""):
                self._set_prog(key, done, total, label)
                self._emit_progress()
            ok, msg = install_component(key, _cb, self._cancel)
            self._results[key] = (ok, msg)
            self.sig_item.emit(key, ok, msg)
            self.sig_done.emit(dict(self._results))
            return

        threads = []
        for key in self.keys:
            self._prog[key] = (0, 0, "准备中…")
            self.sig_item.emit(key, False, "准备中…")
            t = threading.Thread(target=self._run_one, args=(key,), daemon=True)
            threads.append(t)
            t.start()
        # 主线程汇总：每 200ms 刷新一次进度条，等所有子线程收工
        while True:
            self._emit_progress()
            if not any(t.is_alive() for t in threads):
                break
            if self._cancel.is_set() and all(
                    not t.is_alive() for t in threads):
                break
            time.sleep(0.2)
        for t in threads:
            t.join()
        self._emit_progress()
        with self._lock:
            self.sig_done.emit(dict(self._results))


class ModelSetupDialog(QDialog):
    """下载/安装 vosk / bge / mpv 的对话框。

    first_run=True 时作为首次启动向导：自动开始下载，mpv 缺失时不允许跳过
    （没有播放组件练习页无法创建，程序起不来）。
    """

    def __init__(self, keys, parent=None, first_run=False):
        super().__init__(parent)
        self.keys = [k for k in COMPONENT_ORDER if k in keys]
        self.first_run = first_run
        self.results = {}
        self.worker = None
        self._rows = {}
        self.setWindowTitle("SoloTalk 组件安装" if first_run else "下载组件")
        self.setModal(True)
        # 标题栏：去掉帮助按钮，补上最小化（下载几十 MB 时用户想把它收起来干别的）
        self.setWindowFlags((self.windowFlags() | Qt.WindowMinimizeButtonHint)
                            & ~Qt.WindowContextHelpButtonHint)
        # 窗口图标要在 show 之前设好：模态框不会自动继承应用图标，
        # 晚一步标题栏就会先闪一下系统默认图标
        _ico = _resolve_resource_file("xixi.ico")
        if _ico:
            self.setWindowIcon(QIcon(_ico))
        self.setMinimumWidth(600)
        self.setObjectName("mdRoot")
        self.setStyleSheet(
            f"#mdRoot {{ background:qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            f" stop:0 {D_BG_TOP}, stop:1 {D_BG_BOT}); }}")

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 18)
        root.setSpacing(14)

        head = QHBoxLayout()
        head.setSpacing(12)
        ic = QLabel()
        ic.setFixedSize(34, 34)
        ic.setAlignment(Qt.AlignCenter)
        ic.setPixmap(_svg_pixmap(D_ICON_PKG, D_ACCENT_DEEP, 26))
        ic.setStyleSheet("background:transparent;")
        head.addWidget(ic, 0, Qt.AlignTop)
        hcol = QVBoxLayout()
        hcol.setSpacing(5)
        _t = _d_label("首次使用，需要下载运行组件" if first_run else "下载运行组件",
                      16, D_TEXT, medium=True, wrap=False)
        _s = _d_label(
            "以下组件不随安装包分发，下载一次即可离线使用；各组件并行下载，"
            "进度可中断，下次启动会继续（已下载部分自动续传）。",
            12, D_MUTED, wrap=True)
        hcol.addWidget(_t)
        hcol.addWidget(_s)
        head.addLayout(hcol, 1)
        # 头几十 MB 常常「进度条不动、数字不涨」（测速 + 建连 + 解压），
        # 把话先说在前面，免得用户以为卡死直接关掉 —— 首次启动最容易死在这一步。
        self.lb_tip = _d_label("刚开始可能会慢，请耐心等待", 12, "#B26A00",
                               medium=True, wrap=False)
        self.lb_tip.setStyleSheet(
            "background:#FFF7E8; border:1px solid #FFDDA6; border-radius:9px;"
            " padding:5px 10px; color:#B26A00;")
        self.lb_tip.setToolTip("首次下载要先测速选源、建连，前一会儿进度可能几乎不动，属正常现象")
        head.addWidget(self.lb_tip, 0, Qt.AlignTop | Qt.AlignRight)
        root.addLayout(head)

        # 下载到哪儿：让用户一开始就看见落盘位置（可在「更多 → 模型检查」里改）
        _root = ""
        try:
            _root = get_model_root()
        except Exception:
            pass
        _free = ""
        try:
            _free = f"（剩余空间 {_human_size(shutil.disk_usage(_root or _BASE_DIR).free)}）"
        except Exception:
            pass
        root.addWidget(_d_label(f"下载到：{_root}  {_free}", 12, D_SUB, wrap=True))

        # 实际用上的下载源（多源自动测速择优后才定下来，所以这里是动态回显）
        self._src_txt = "下载源：待下载开始时自动测速择优"
        self.lb_src = _d_label(self._src_txt, 12, D_SUB, wrap=True)
        root.addWidget(self.lb_src)

        # 组件清单
        for key in self.keys:
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(12, 8, 12, 8)
            rl.setSpacing(10)
            name = _d_label(f"{COMPONENT_META[key]['name']}", 14, D_TEXT, wrap=False)
            size = _d_label(COMPONENT_META[key]["size_hint"], 12, D_MUTED, wrap=False)
            state = _d_label("待下载", 12, D_SUB, wrap=False)
            rl.addWidget(name, 1)
            rl.addWidget(size)
            rl.addWidget(state)
            row.setStyleSheet(
                f"background:{D_CARD}; border:1px solid {D_BD}; border-radius:10px;")
            self._rows[key] = state
            root.addWidget(row)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.bar.setStyleSheet(
            f"QProgressBar {{ background:#E8EEF4; border:none; border-radius:4px; }}"
            f"QProgressBar::chunk {{ background:{D_ACCENT_DEEP}; border-radius:4px; }}")
        root.addWidget(self.bar)

        self.lb_status = _d_label("准备就绪", 12, D_SUB, wrap=True)
        root.addWidget(self.lb_status)

        foot = QHBoxLayout()
        foot.setSpacing(10)
        foot.addStretch(1)
        self.btn_skip = QPushButton("以后再说")
        self.btn_start = QPushButton("开始下载")
        self.btn_cancel = QPushButton("取消下载")
        self.btn_manual = QPushButton("手动下载页")
        self.btn_close = QPushButton("完成")
        for b, kind in ((self.btn_skip, "secondary"), (self.btn_start, "primary"),
                        (self.btn_cancel, "secondary"), (self.btn_manual, "secondary"),
                        (self.btn_close, "primary")):
            b.setCursor(Qt.PointingHandCursor)
            b.setFixedHeight(38)
            b.setMinimumWidth(104)
            _bind_font(b, 13, medium=(kind == "primary"))
            b.setStyleSheet(FluentMessageDialog._btn_qss(kind))
        self.btn_cancel.setVisible(False)   # 只在下载进行中出现
        self.btn_manual.setVisible(False)   # 只在有失败项时出现
        self.btn_close.setVisible(False)
        self.btn_start.clicked.connect(self._start)
        self.btn_cancel.clicked.connect(self._cancel)
        self.btn_manual.clicked.connect(self._open_manual)
        self.btn_close.clicked.connect(self.accept)
        # 缺任一必需组件就不允许跳过：mpv 缺了练习页创建会直接失败，
        # vosk/bge 缺了批改会静默退化（Part B/C 只按关键词给分），都会让用户以为软件坏了
        _req_missing = any(COMPONENT_META[k].get("required") for k in self.keys)
        self.btn_skip.setVisible(bool(first_run) and not _req_missing)
        self.btn_skip.clicked.connect(self.reject)
        foot.addWidget(self.btn_skip)
        foot.addWidget(self.btn_start)
        foot.addWidget(self.btn_cancel)
        foot.addWidget(self.btn_manual)
        foot.addWidget(self.btn_close)
        root.addLayout(foot)

        if first_run:
            QTimer.singleShot(300, self._start)

    # ---------- 下载流程 ----------
    def _refresh_source_line(self):
        """把每个组件**实际用上的**源回显出来（多源是下载前测速择优的，不回显用户看不见）。"""
        parts = []
        for k in self.keys:
            hit = None
            for lb, (h, _u) in _LAST_SOURCE.items():
                if lb.split(" ")[0] == _COMPONENT_SRC_TOKEN.get(k, k) and h:
                    hit = h
                    break
            if hit:
                parts.append(f"{COMPONENT_META[k]['name']} → {hit}")
        txt = "下载源：" + "；".join(parts) if parts else "下载源：正在测速择优…"
        if txt != self._src_txt:
            self._src_txt = txt
            self.lb_src.setText(txt)

    def _fit_status(self):
        """状态文字变长后手动把窗口撑高。

        ❗顶层窗口**不会**因为 QLabel 换行变长就自动长高（布局只会在现有高度里挤），
        结果就是失败提示那一长串目录路径的最后一行被直接裁掉（"文字显示不全"）。
        按当前宽度算出标签真正需要的高度（heightForWidth），差多少补多少。
        用「文字 + 宽度」做缓存 —— 进度每 200ms 刷一次，重复计算会让标签反复抖。
        """
        try:
            lb = self.lb_status
            # 「文字 + 当前宽度」一起做缓存键：宽度变了（用户拉窗口）也要重新量
            key = (lb.text(), lb.width())
            if key == getattr(self, "_fitted_key", None):
                return
            self._fitted_key = key
            lb.setMinimumHeight(0)          # 先复位，否则拿到的还是上一次撑出来的高度
            self.layout().activate()
            need = lb.heightForWidth(lb.width())
            if need <= lb.height():
                return
            lb.setMinimumHeight(need)       # 定住下限，保证布局把这段高度给它
            try:                            # 别撑出屏幕（进度提示/失败提示都可能很长）
                _scr = QApplication.primaryScreen()
                _max_h = (_scr.availableGeometry().height() - 40) if _scr else 100000
            except Exception:
                _max_h = 100000
            self.resize(self.width(), min(self.height() + (need - lb.height()), _max_h))
        except Exception as e:
            print(f"[MODEL] 状态区自适应高度失败：{e}")

    def showEvent(self, e):
        """显示后宽度才最终确定 —— 这时再量一次（构造阶段 width 还是 0，量不准）。"""
        super().showEvent(e)
        QTimer.singleShot(0, self._fit_status)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        QTimer.singleShot(0, self._fit_status)   # 拉宽/拉窄后重新按新宽度算

    def _start(self):
        if self.worker and self.worker.isRunning():
            return
        # 「重试」只重跑还没成功的那几项，别把已装好的再下一遍（bge 有 133MB）
        pending = [k for k in self.keys if not (self.results.get(k) or (False, ""))[0]]
        self._src_txt = ""
        self.lb_src.setText("下载源：正在测速择优…")
        self.worker = ModelSetupWorker(pending or self.keys, self)
        self.worker.sig_progress.connect(self._on_progress)
        self.worker.sig_item.connect(self._on_item)
        self.worker.sig_done.connect(self._on_done)
        self.btn_start.setEnabled(False)
        self.btn_cancel.setVisible(True)
        self.btn_cancel.setEnabled(True)
        self.btn_manual.setVisible(False)
        self.btn_skip.setEnabled(False)
        self.worker.start()

    def _on_progress(self, frac, text):
        self.bar.setValue(int(max(0.0, min(1.0, float(frac))) * 100))
        if text:
            self.lb_status.setText(text)
            self._fit_status()
        self._refresh_source_line()

    def _on_item(self, key, ok, msg):
        lb = self._rows.get(key)
        if lb is None:
            return
        self._refresh_source_line()
        lb.setToolTip(msg or "")
        if ok:
            lb.setText("已安装")
            lb.setStyleSheet(f"color:#27ae60; font-size:12px;")
        elif msg == "准备中…":
            lb.setText("下载中…")
            lb.setStyleSheet(f"color:{D_ACCENT_DEEP}; font-size:12px;")
        elif msg and "取消" in msg:
            lb.setText("已取消")
            lb.setStyleSheet("color:#c0392b; font-size:12px;")
        else:
            lb.setText("失败")
            lb.setStyleSheet("color:#c0392b; font-size:12px;")

    def _on_done(self, results):
        merged = dict(self.results)          # 多次「重试」的结果要累加，不能覆盖
        merged.update(results or {})
        self.results = merged
        self._refresh_source_line()
        # 结束态（成功 / 失败 / 已取消）「取消下载」就没用了 → 直接收起来，别灰着占地方
        self.btn_cancel.setVisible(False)
        self.btn_cancel.setEnabled(False)
        refresh_runtime_paths()
        failed = [k for k, v in self.results.items() if not v[0]]
        if not failed:
            self.btn_manual.setVisible(False)
            self.bar.setValue(100)
            self.lb_status.setText("全部安装完成，正在进入程序…")
            self.btn_close.setVisible(True)
            self.btn_close.setEnabled(True)
            if self.first_run:
                QTimer.singleShot(600, self.accept)
            return
        names = "、".join(COMPONENT_META[k]["name"] for k in failed)
        self._failed = list(failed)
        dirs = []
        for _k in failed:
            try:
                _d = component_dir(_k)
                if _d not in dirs:
                    dirs.append(_d)
            except Exception:
                continue
        # ❶ 多个目录就一行一个（挤在一行里既读不全也容易看错）
        # ❷ lb_status 是 RichText 标签，直接 setText 的 \n 会被当空白折叠 → 必须走 _esc 转 <br>
        # ❸ 允许鼠标选中复制，长路径好粘到资源管理器里
        tip = ("\n".join(f"· {d}" for d in dirs)
               if len(dirs) > 1 else (dirs[0] if dirs else get_model_root()))
        self.lb_status.setText(_esc(
            f"以下组件安装失败：{names}。\n"
            f"可点「重试」继续（已下载部分会自动续传），或点「手动下载页」下载后解压，"
            f"把内容放到：\n{tip}"))
        self.lb_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._fit_status()
        self.btn_start.setText("重试")
        self.btn_start.setEnabled(True)
        self.btn_manual.setVisible(True)
        self.btn_close.setVisible(True)
        self.btn_close.setEnabled(True)

    def _open_manual(self):
        """打开失败组件的官方下载页（多个失败就开第一个）。"""
        keys = getattr(self, "_failed", None) or [k for k, v in (self.results or {}).items()
                                                  if not v[0]]
        for k in keys:
            url = COMPONENT_META.get(k, {}).get("home")
            if url:
                try:
                    QDesktopServices.openUrl(QUrl(url))
                    return
                except Exception as e:
                    print(f"[MODEL] 打开下载页失败：{e}")

    def _cancel(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.btn_cancel.setEnabled(False)
            self.lb_status.setText("正在取消…（已下载的部分会保留，下次自动续传）")
            self._fit_status()

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(4000)
        super().closeEvent(event)


def ensure_components_at_startup():
    """首次启动：缺什么下载什么。返回 **(能否启动, 进软件后要后台补下的组件)**。在主窗口创建**之前**调用。

    ❗分流（2026-10-31）：mpv 缺了练习页创建直接失败、vosk 缺了录不了音 → 必须在进主窗口前装好，
    走首次启动向导（模态、有进度、可重试）；BGE 只影响 Part B/C 语义评分 → 不挡启动，
    进软件后由 `_BackgroundComponentTask` 后台静默下载 + 右下角小提示。
    """
    try:
        missing = [k for k in COMPONENT_ORDER if not component_status(k)["ok"]]
    except Exception as e:
        print(f"[MODEL] 组件检查失败（跳过自动下载）：{e}")
        return True, []
    if not missing:
        return True, []
    blocking = [k for k in missing if COMPONENT_META[k].get("required")]
    deferred = [k for k in missing if not COMPONENT_META[k].get("required")]
    if deferred:
        print(f"[MODEL] 后台补下（不挡启动）：{deferred}")
    if not blocking:
        return True, deferred
    print(f"[MODEL] 缺失组件：{blocking} → 弹出首次启动下载向导")
    dlg = ModelSetupDialog(blocking, first_run=True)
    dlg.exec_()
    refresh_runtime_paths()
    still = [k for k in COMPONENT_ORDER
             if COMPONENT_META[k]["required"] and not component_status(k)["ok"]]
    if still:
        print(f"[MODEL] 必需组件仍缺失：{still}")
        return False, []
    # 装完 mpv/vosk 后模型根目录可能变过（用户改过路径）→ 重判一次谁还没好
    deferred = [k for k in deferred if not component_status(k)["ok"]]
    return True, deferred


class _ModelStatusChip(QFrame):
    """右上角常驻的「模型就绪」小条：Vosk / BGE 到底装没装好，一眼看见。

    ❗为什么要有它：BGE 改成「进软件后后台下载」之后，用户在做题 / 看历史时无从知道它好没好；
    而 BGE 没就绪时 Part B/C 会**静默**退化成关键词匹配 —— 分数看着不对却不知道为啥。
    点一下直接跳到「更多 → 模型检查」（那里能重下 / 改路径）。

    ❗位置（2026-10-31）：只放在「历史记录」页标题行右侧（`floating=False`，由宿主布局摆放）。
    重批要用到 BGE/Vosk，所以只有在这一页才有意义；其他页面上一律不出现。
    """

    _LABEL = {"vosk": "Vosk", "bge": "BGE"}
    OK_C, WAIT_C, BAD_C = "#1E8449", D_ACCENT_DEEP, "#C0392B"

    def __init__(self, host, main_window=None, floating=False):
        super().__init__(host)
        self.host = host
        self.mw = main_window
        self.floating = floating        # True=浮在宿主右上角；False=交给宿主布局（历史页标题行）
        self._dl = {}                      # key -> 0~1；有值说明正在后台下
        self.setObjectName("mstChip")
        self.setStyleSheet(
            f"QFrame#mstChip {{ background:{D_CARD}; border:1px solid {D_BD};"
            f" border-radius:12px; }}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 6, 12, 6)
        lay.setSpacing(0)
        self.lb = QLabel()
        self.lb.setTextFormat(Qt.RichText)
        self.lb.setStyleSheet("background:transparent;")
        _bind_font(self.lb, 12)
        lay.addWidget(self.lb)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("点击打开「更多 → 模型检查」（可重新下载 / 更改存放路径）")
        self.refresh()
        if self.floating:
            host.installEventFilter(self)
            self._place()
            self.show()
            self.raise_()
        else:
            self.show()

    # ---------- 位置：宿主右上角 ----------
    def _place(self):
        try:
            self.move(self.host.width() - self.width() - 18, 18)
            self.raise_()
        except Exception:
            pass

    def eventFilter(self, obj, e):
        if obj is self.host and e.type() in (QEvent.Resize, QEvent.Show):
            self._place()
        return False

    def mousePressEvent(self, e):
        try:
            if self.mw is not None:
                self.mw.central.setCurrentWidget(self.mw.more_page)
                self.mw.more_page.nav.setCurrentRow(1)     # 1 = 模型检查
        except Exception:
            pass
        super().mousePressEvent(e)

    # ---------- 状态 ----------
    def set_downloading(self, key, frac):
        self._dl[key] = max(0.0, min(1.0, float(frac)))
        self.refresh()

    def refresh(self):
        parts = []
        for key in ("vosk", "bge"):
            try:
                ok = component_status(key)["ok"]
            except Exception:
                ok = False
            if ok:
                self._dl.pop(key, None)
                color, txt = self.OK_C, "就绪"
            elif key in self._dl:
                color, txt = self.WAIT_C, f"下载中 {int(self._dl[key] * 100)}%"
            else:
                color, txt = self.BAD_C, "未就绪"
            parts.append(f"{self._LABEL[key]} <span style='color:{color}'>{txt}</span>")
        self.lb.setText("模型 " + " · ".join(parts))
        self.adjustSize()
        self._place()


class _BackgroundComponentTask(QObject):
    """进软件后后台补下的组件（目前只有 BGE）：静默下载 + 右下角一条小提示。

    ❗不弹模态框：用户已经进到软件里了，做题/编辑都不该被打断；只在右下角给个
    「在下载 + 进度」，下完自己消失。失败也不吵，只提示去「更多 → 模型检查」重试。
    """

    def __init__(self, keys, window, chip=None):
        super().__init__(window)
        self.keys = list(keys)
        self.win = window
        self.chip = chip                   # 右上角「模型就绪」条，跟着进度一起刷新
        # QMainWindow 的子控件要挂到 centralWidget 上（直接挂窗口上有可能被它的布局挤掉）
        self.host = window
        try:
            _cw = window.centralWidget() if hasattr(window, "centralWidget") else None
            if _cw is not None:
                self.host = _cw
        except Exception:
            pass
        self.card = QFrame(self.host)
        self.card.setObjectName("bgTaskCard")
        self.card.setStyleSheet(
            f"QFrame#bgTaskCard {{ background:{D_CARD}; border:1px solid {D_BD};"
            f" border-radius:10px; }}")
        lay = QVBoxLayout(self.card)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(6)
        _names = "、".join(COMPONENT_META[k]["name"] for k in self.keys)
        self.lb = _d_label(f"{_names} 下载中…", 12, D_TEXT, wrap=False)
        self.sub = _d_label("正在测速选源…", 11, D_MUTED, wrap=False)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(4)
        self.bar.setStyleSheet(
            f"QProgressBar {{ background:#E8EEF4; border:none; border-radius:2px; }}"
            f"QProgressBar::chunk {{ background:{D_ACCENT_DEEP}; border-radius:2px; }}")
        lay.addWidget(self.lb)
        lay.addWidget(self.sub)
        lay.addWidget(self.bar)
        self.card.setFixedWidth(286)
        self.card.adjustSize()
        window.installEventFilter(self)          # 窗口缩放时重新贴到右下角
        if self.host is not window:
            self.host.installEventFilter(self)
        # 只在主页露脸：进了练习/编辑/历史等页面就收起来，回主页再冒出来
        self.stack = getattr(window, "central", None)
        self.home = getattr(window, "home_page", None)
        self._closed = False
        self._pending_hide = 0
        self._hide_started = False
        try:
            if isinstance(self.stack, QStackedWidget):
                self.stack.currentChanged.connect(self._sync_visibility)
        except Exception:
            pass
        self._place()
        self._sync_visibility()
        self.worker = ModelSetupWorker(self.keys, None)
        self.worker.sig_progress.connect(self._on_progress)
        self.worker.sig_done.connect(self._on_done)
        self.worker.start()
        print(f"[MODEL] 后台补下任务已启动：{self.keys}")

    # ---------- 位置 ----------
    def _place(self):
        try:
            _h = self.host
            self.card.move(_h.width() - self.card.width() - 18,
                           _h.height() - self.card.height() - 18)
            self.card.raise_()
        except Exception:
            pass

    def eventFilter(self, obj, e):
        if e.type() in (QEvent.Resize, QEvent.Show) and obj in (self.win, self.host):
            self._place()
        return False

    def _on_home(self):
        """当前是不是停在主页（拿不到页面栈时按「是」处理，不至于把自己藏没了）。"""
        try:
            if isinstance(self.stack, QStackedWidget) and self.home is not None:
                return self.stack.currentWidget() is self.home
        except Exception:
            pass
        return True

    def _sync_visibility(self):
        """❗只在主页显示：做题/编辑页面右下角本来就有按钮，别在人家眼前挡着。"""
        if self._closed:
            self.card.hide()
            return
        try:
            vis = bool(self._on_home())
            self.card.setVisible(vis)
            if not vis:
                return
            self.card.raise_()
            self._place()
            # 「已就绪/失败」的倒计时只在真正露出来之后才开始跑，
            # 否则用户当时不在主页，回来时提示已经自己消失了。
            if self._pending_hide and not self._hide_started:
                self._hide_started = True
                QTimer.singleShot(self._pending_hide, self._hide)
        except Exception:
            pass

    # ---------- 进度 ----------
    def _on_progress(self, frac, text):
        try:
            self.bar.setValue(int(max(0.0, min(1.0, float(frac))) * 100))
            if self.chip is not None:
                for _k in self.keys:
                    self.chip.set_downloading(_k, frac)
            if text:
                # 单组件下载时文字是「下载：BGE 41.7 MB/127.8 MB」，前缀在这里是废话
                self.sub.setText(text.replace("下载：", "").replace("并行下载：", "").strip())
                self.card.adjustSize()
                self._place()
        except Exception:
            pass

    def _on_done(self, results):
        print(f"[MODEL] 后台补下结束：{results}")
        try:
            self.win.removeEventFilter(self)
        except Exception:
            pass
        refresh_runtime_paths()          # 让 BGE 立刻可用，不用重启
        if self.chip is not None:
            try:
                self.chip.refresh()      # 下完把「下载中 42%」刷成「就绪」
            except Exception:
                pass
        failed = [k for k, v in (results or {}).items() if not v[0]]
        self.bar.hide()
        if failed:
            _names = "、".join(COMPONENT_META[k]["name"] for k in failed)
            self.lb.setText(f"{_names} 下载未完成")
            self.sub.setText("不影响做题；可到「更多 → 模型检查」重试")
            self._pending_hide = 10000
        else:
            _names = "、".join(COMPONENT_META[k]["name"] for k in self.keys)
            self.lb.setText(f"{_names} 已就绪")
            self.sub.setText("Part B/C 语义评分已启用")
            self._pending_hide = 3000
        self.card.adjustSize()
        self._sync_visibility()          # 倒计时由它按「是否在主页」来起

    def _hide(self):
        self._closed = True
        try:
            self.card.hide()
            self.card.deleteLater()
        except Exception:
            pass


if __name__ == "__main__":
    # 启动资源自检（已自动写入诊断日志）
    _sep = "═" * 66
    print(_sep)
    print(f" SoloTalk {APP_VERSION} · 启动自检    "
          f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(_sep)
    print(f" 运行方式   {'打包版' if getattr(sys, 'frozen', False) else '源码版'}"
          f"    工作目录 {_BASE_DIR}")
    print(f" 模型目录   {get_model_root()}")
    try:
        for _k in COMPONENT_ORDER:
            _st = component_status(_k)
            print(f" {COMPONENT_META[_k]['name']:<14}{'√  ' if _st['ok'] else '✗  '}"
                  f"{_st['version']} · {_st['path']}")
            if not _st["ok"]:
                print(f"                ⚠ {_st['detail']}")
    except Exception as _e:
        # 自检只是打印，绝不能因为状态检查异常挡住启动
        print(f" 组件自检   跳过（{_e}）")
        print(f" 播放后端   {('√  mpv(libmpv)      ' + str(_MPV_DLL_DIR)) if MPV_AVAILABLE else '✗  未找到 libmpv-2.dll → 无法播放视频/音频'}")
    print(f" TTS        {('√  edge-tts  ' + TTS_EDGE_VOICE) if EDGE_TTS_AVAILABLE else '✗  未安装/不可用（将用系统 SAPI5，音质较差）'}")
    try:
        if not component_status("bge")["ok"]:
            print("            ⚠ BGE 语义模型未就绪 → 进软件后后台下载（不挡启动）")
        elif not _FASTEMBED_AVAILABLE:
            print("            ⚠ fastembed 不可用，Part B/C 将回退简单匹配")
    except Exception:
        pass
    # 原生崩溃栈单独放 _solo_diag_native.log；只有真崩过（有残留）才提示
    if _native_leftover > 0:
        print(f" ⚠ 原生崩溃   {os.path.basename(_diag_native_log)} 有 {_native_leftover} 字节残留"
              f"（上次崩过，完整栈在里面）")
    print(_sep)

    _boot_tick("正在检查运行组件…")
    # 启动画面已在模块早期建过 QApplication；这里复用，不能重复创建（Qt 只允许一个实例）
    app = QApplication.instance() or QApplication(sys.argv)
    # 应用级图标：主窗口、所有对话框统一使用
    _app_icon = _resolve_resource_file("xixi.ico")
    if _app_icon:
        app.setWindowIcon(QIcon(_app_icon))
    app.setStyle("Fusion")
    # ⚠️ Fusion 默认会解析成 SimSun（宋体），必须显式换成 DEFAULT_FONT_CHOICE
    #    （现为随包内嵌的 Comic Sans MS）；字体缺失时 _ui_font() 会自动回退 _FONT_FALLBACK
    _load_app_fonts()
    # 用户上次在「更多 → 个性化」里选的字体
    try:
        _saved_font = _load_settings().get(SETTINGS_FONT_KEY)
    except Exception:
        _saved_font = None
    if _saved_font:
        _UI_FONT["choice"] = _saved_font
        print(f"[FONT] 按用户偏好使用界面字体: {_saved_font}")
    else:
        _UI_FONT["choice"] = DEFAULT_FONT_CHOICE
        print(f"[FONT] 未设置过界面字体，使用默认: {DEFAULT_FONT_CHOICE}")
    app.setFont(_ui_font(12))
    app.setStyleSheet("""
        QMainWindow { background: #f5f6fa; }
        QLabel { color: #2c3e50; }
        QPushButton { font-size:16px; padding:10px 20px; border-radius:6px; background:#ecf0f1; border:1px solid #bdc3c7; }
        QPushButton:hover { background:#dcdde1; }
        QPushButton:disabled { background:#f2f4f7; border:1px solid #e3e8ed; color:#aeb8c4; }
        QPushButton:disabled:hover { background:#f2f4f7; border:1px solid #e3e8ed; color:#aeb8c4; }
        QTextEdit, QLineEdit { border:1px solid #bdc3c7; border-radius:4px; padding:6px; }

        /* ---------- 滚动条：Fluent 风格（细、圆角、无箭头、透明底） ---------- */
        QScrollBar:vertical {
            background: transparent; width: 12px; margin: 2px 2px 2px 0; border: none;
        }
        QScrollBar::handle:vertical {
            background: #c9d4e0; min-height: 40px; border-radius: 4px; margin: 0 3px;
        }
        QScrollBar::handle:vertical:hover   { background: #a9bacb; }
        QScrollBar::handle:vertical:pressed { background: #93a7bb; }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
            height: 0px; background: transparent; border: none;
        }
        QScrollBar::up-arrow:vertical, QScrollBar::down-arrow:vertical { height: 0px; width: 0px; }
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }

        QScrollBar:horizontal {
            background: transparent; height: 12px; margin: 0 2px 2px 2px; border: none;
        }
        QScrollBar::handle:horizontal {
            background: #c9d4e0; min-width: 40px; border-radius: 4px; margin: 3px 0;
        }
        QScrollBar::handle:horizontal:hover   { background: #a9bacb; }
        QScrollBar::handle:horizontal:pressed { background: #93a7bb; }
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
            width: 0px; background: transparent; border: none;
        }
        QScrollBar::left-arrow:horizontal, QScrollBar::right-arrow:horizontal { height: 0px; width: 0px; }
        QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; }

        QScrollArea { border: none; background: transparent; }

        /* ---------- 悬停提示：Windows 深色模式下原生是黑块，统一改成全局浅色卡片 ---------- */
        QToolTip { background:#FFFFFF; color:#22333F;
                   border:1px solid #D7E0E8; border-radius:8px;
                   padding:6px 9px; font-size:12px; }
    """)
    # 双保险：Windows 深色模式下原生 tooltip 取的是调色板颜色，个别 Qt 平台插件
    # 会忽略 QToolTip 的 QSS；这里把 ToolTipBase / ToolTipText 也固定成白底深字，
    # 保证「打开录音文件夹」那条路径提示不会再糊成黑块（只改这两个角色，不影响其它控件）。
    _tip_pal = app.palette()
    _tip_pal.setColor(QPalette.ToolTipBase, QColor("#FFFFFF"))
    _tip_pal.setColor(QPalette.ToolTipText, QColor("#22333F"))
    app.setPalette(_tip_pal)
    QToolTip.setPalette(_tip_pal)   # QTipLabel 用 QToolTip 自己的静态调色板，单独设
    # ❗兜底之上再加接管：平台 tooltip 在深色模式仍可能画黑底，直接换成自绘白卡
    _tip_filter = _ShallowTooltipFilter(app)
    app.installEventFilter(_tip_filter)
    app._tip_filter = _tip_filter  # 挂住引用，防被 GC 回收
    # 输入框原生右键菜单（黑底英文 Undo/Redo/...）→ 中文 + 浅色卡片
    _cn_menu_filter = _ChineseContextMenuFilter(app)
    app.installEventFilter(_cn_menu_filter)
    app._cn_menu_filter = _cn_menu_filter   # 挂住引用，防被 GC 回收
    # 禁用按钮 hover → 「禁止」光标（禁用控件自己收不到事件，守卫装在 app 上按坐标判断）
    _cursor_guard = _DisabledCursorGuard(app)
    # 首次启动：缺组件就先下载（必须在 MainWindow 之前 —— 缺 mpv 时练习页创建会失败）
    _ready, _deferred = ensure_components_at_startup()
    if not _ready:
        _still_info = "可重新运行程序重试下载，或手动下载后放到「模型检查」里显示的目录。"
        if _MPV_LOAD_ERROR and _MPV_LOAD_ERROR.get("kind") == "load":
            _still_info += "\n" + _mpv_dialog_message()
        FluentMessageDialog(
            None, "无法启动",
            "必需的组件（mpv 播放组件 / Vosk 语音模型 / BGE 语义模型）仍未安装，程序无法启动。",
            informative=_still_info,
            icon=D_ICON_WARN,
            buttons=(("退出", "primary", "quit"),)).exec_()
        sys.exit(1)
    _boot_tick("正在打开主界面…")
    try:
        window = MainWindow()
    except RuntimeError as _e:
        print(f"[MODEL] 主窗口创建失败: {_e}")
        # ❗mpv 加载失败要讲真实原因 + Windows 错误码，不再是「找不到 libmpv」
        _mpv_failed = _MPV_LOAD_ERROR is not None
        FluentMessageDialog(
            None,
            "播放组件加载失败" if _mpv_failed else "组件未就绪",
            _mpv_dialog_message() if _mpv_failed else "必需的组件未就绪，程序无法启动。",
            informative=(_mpv_failure_text(include_head=False) if _mpv_failed else str(_e)),
            icon=D_ICON_WARN,
            min_width=520 if _mpv_failed else 440,
            buttons=(("退出", "primary", "quit"),)).exec_()
        sys.exit(1)
    # 主窗口已出现，收掉启动画面
    if _BOOT_SPLASH is not None:
        try:
            _BOOT_SPLASH.finish(window)
            _BOOT_SPLASH = None
        except Exception:
            pass
    # 所有页面都建好之后再统一挂缓动滚动（QScrollArea 在构造期就存在，这里是唯一时机）
    _install_smooth_scroll()

    # ── 文件关联：双击 .solo / .zip 启动时弹卡选「编辑 / 练习 / 模考」 ──
    # 注册表由安装包写入（HKCU\Software\Classes\.solo → SoloTalk.Package），
    # 命令形如 "<exe>" "%1"，这里只需吃 sys.argv 里的第一个包路径。
    # 用 QTimer 延到窗口 show 之后再弹，避免构造期切页 / 弹窗抢焦点。
    _cli_pkg = None
    for _a in sys.argv[1:]:
        if _a.lower().endswith((".solo", ".zip")):
            _cli_pkg = os.path.abspath(_a)
            break

    def _open_cli_package():
        # 与拖入题目包共用同一条链路（四选一卡片 → 练习 / 模考 / 专项 / 编辑）
        window.open_package_from_path(_cli_pkg)

    if _cli_pkg:
        QTimer.singleShot(260, _open_cli_package)

    # 「模型就绪」条：已嵌在历史记录页标题行右侧（floating=False），这里只把引用取出来
    # 交给后台下载任务刷新进度 —— 它不会在其他页面出现，所以主页/练习页看不到它。
    _mst_chip = getattr(getattr(window, "history_page", None), "model_chip", None)
    # 进软件后再补的组件（目前是 BGE）：后台静默下载 + 右下角小提示，不打断做题
    # ❗11-14 提速：延后 3s 再开始，错开启动时的磁盘 IO 高峰，避免刚进界面就卡。
    #   用列表持有 task 对象，防止被 GC 回收导致下载中断。
    _bg_holder = []
    if _deferred:
        def _start_bg_download():
            try:
                _bg_holder.append(
                    _BackgroundComponentTask(_deferred, window, chip=_mst_chip))
            except Exception as _e:
                print(f"[MODEL] 后台补下任务启动失败：{_e}")
        QTimer.singleShot(3000, _start_bg_download)
    sys.exit(app.exec_())
