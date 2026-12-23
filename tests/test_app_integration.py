# -*- coding: utf-8 -*-
"""主界面组装测试：用 stub 顶掉 cv2 / optoMDC / 摄像头 / 振镜，验证陀螺仪面板已挂载。"""

import sys
import time
import types

import os

import pytest

tk = pytest.importorskip("tkinter")


def _install_stubs(monkeypatch):
    """安装最小可用替身，避免依赖真实相机与振镜硬件。"""
    cv2 = types.ModuleType("cv2")
    cv2.CAP_ANY = 0
    cv2.CAP_PROP_FRAME_WIDTH = 3
    cv2.CAP_PROP_FRAME_HEIGHT = 4

    class _Capture:
        def __init__(self, *args, **kwargs):
            pass

        def set(self, *args):
            pass

        def isOpened(self):
            return True

        def read(self):
            return False, None

        def release(self):
            pass

    cv2.VideoCapture = _Capture
    cv2.imwrite = lambda *args, **kwargs: True
    # 真实 cv2.waitKey(500) 会阻塞 500ms，这里用等量睡眠模拟，避免测试线程空转
    cv2.waitKey = lambda *args, **kwargs: time.sleep(0.05)
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "optoMDC", types.ModuleType("optoMDC"))


class _FakeMirror:
    """振镜替身：不需要 optoMDC SDK。"""

    def setxy(self, x, y):
        pass

    def setzero(self):
        pass

    def getxy(self):
        return 0.0, 0.0


@pytest.fixture
def root():
    """Tk 根窗口：同一进程里反复创建/销毁偶尔会失败，重试几次再跳过。"""
    r = None
    for _ in range(3):
        try:
            r = tk.Tk()
            break
        except tk.TclError:
            time.sleep(0.2)
    if r is None:
        pytest.skip("无图形环境")
    r.withdraw()
    yield r
    try:
        r.destroy()
    except tk.TclError:
        pass


def test_app_builds_gyro_panel(root, monkeypatch):
    _install_stubs(monkeypatch)
    import optotunecontrol

    monkeypatch.setattr(optotunecontrol, "optotune", _FakeMirror)

    from sWATGUI import App

    app = App(root, "sWAT system")
    try:
        assert app.gyro_panel is not None
        assert app.gyro_panel.winfo_exists()
        assert app.gyro_panel.winfo_manager() == "grid"
        # 陀螺仪面板横跨“光学参数/模式操作/振镜”三列，位于它们下方（第 1 行）
        assert app.gyro_panel.grid_info()["row"] == 1
        # 面板初始状态：未连接 + 占位符
        app.gyro_panel.refresh()
        assert app.gyro_panel.var_theta.get() == "--"
        assert app.gyro_panel.var_status.get().endswith("未连接")
    finally:
        app.gyro_service.stop()


class _RampMirror(_FakeMirror):
    """getxy() 固定返回两路不同读数，便于验证界面的取值映射。"""

    def getxy(self):
        return 1.0, 2.0


class _EchoMirror(_FakeMirror):
    """模拟实机：setxy 写进去的两路读数会被 getxy 原样读回。"""

    def __init__(self):
        self.channels = (0.0, 0.0)

    def setxy(self, x, y):
        self.channels = (x, y)

    def setzero(self):
        self.channels = (0.0, 0.0)

    def getxy(self):
        return self.channels


def test_getx_gety_mapping(root, monkeypatch):
    """GETX 显示 getxy() 第一路读数、GETY 显示第二路读数（直通，不换轴不取反）。"""
    _install_stubs(monkeypatch)
    import optotunecontrol

    monkeypatch.setattr(optotunecontrol, "optotune", _RampMirror)

    from sWATGUI import App

    app = App(root, "sWAT system")
    try:
        app.update_mirror()
        assert app.getx_value.get() == "1.0°"
        assert app.gety_value.get() == "2.0°"
    finally:
        app.gyro_service.stop()


def test_scan_coordinates_fill_setx_sety(root, monkeypatch):
    """THETA/ALPHA 变了，SETX/SETY 预览自动跟着变；点“确认”把目标角下发给振镜。"""
    _install_stubs(monkeypatch)
    import optotunecontrol

    monkeypatch.setattr(optotunecontrol, "optotune", _EchoMirror)

    from sWATGUI import App

    app = App(root, "sWAT system")
    try:
        # 扇形扫描 (THETA, ALPHA) = (45, 6)：
        # 视场点 = (6cos45, 6sin45) = (4.2426, 4.2426)，β = (1.0394, 1.0394)
        # -> SETX = -βy = -1.0394, SETY = +βx = +1.0394
        app._App__var_theta.set(45.0)
        app._App__var_alpha.set(6.0)

        assert app.setx_value.get() == "-1.04°"
        assert app.sety_value.get() == "1.04°"
        assert app.target_hint.get() == ""

        # 预览不动硬件；点“确认”才下发（振镜替身把下发值原样读回）
        app.mir.setzero()
        app.update_mirror()
        assert app.getx_value.get() == "0.0°"

        app.setmirrortarget()
        app.update_mirror()
        # 振镜替身把下发值原样读回（度数带“°”）
        assert float(app.getx_value.get().rstrip("°")) == pytest.approx(-1.0394, abs=1e-3)
        assert float(app.gety_value.get().rstrip("°")) == pytest.approx(1.0394, abs=1e-3)
    finally:
        app.gyro_service.stop()


def test_scan_coordinates_out_of_field_is_clipped(root, monkeypatch):
    """视场超 ±18° 时按边界取值并给出提示；非法输入时 SETX/SETY 显示 --。"""
    _install_stubs(monkeypatch)
    import optotunecontrol

    monkeypatch.setattr(optotunecontrol, "optotune", _FakeMirror)

    from sWATGUI import App

    app = App(root, "sWAT system")
    try:
        # THETA=0°、ALPHA=20 -> 视场 (20, 0)，超出 ±18° 被裁剪到 (18, 0)
        app._App__var_theta.set(0.0)
        app._App__var_alpha.set(20.0)

        # 裁剪到 (18, 0)：SETX = -0.0（显示成 0.00，不出现负零）, SETY = 4.5105
        assert app.setx_value.get() == "0.00°"
        assert app.sety_value.get() == "4.51°"
        assert "18" in app.target_hint.get()

        app._App__var_theta.set("")  # 空输入 -> 无法确定目标角
        app.update_target()
        assert app.setx_value.get() == "--"
        assert app.sety_value.get() == "--"
    finally:
        app.gyro_service.stop()


def test_image_size_follows_panel_and_keeps_aspect(root, monkeypatch):
    """点阵图片宽度跟随“点阵图片”面板，高度始终按 4:3（不拉伸画面）。"""
    _install_stubs(monkeypatch)
    import optotunecontrol

    monkeypatch.setattr(optotunecontrol, "optotune", _FakeMirror)

    from sWATGUI import App, IMAGE_ASPECT_H, IMAGE_ASPECT_W, IMAGE_MIN_WIDTH

    app = App(root, "sWAT system")
    try:
        app._img_max_h = None  # 布局阶段可能已按屏幕高度设过上限，这里先清掉
        widths = []
        for panel in (500, 900, 1200):
            width, height = app._image_size_for_panel(panel)
            assert height * IMAGE_ASPECT_W == width * IMAGE_ASPECT_H  # 严格 4:3
            assert width % IMAGE_ASPECT_W == 0
            widths.append(width)
        assert widths[0] < widths[1] < widths[2]  # 面板越宽，图片越宽

        # 面板比最小宽度还窄时不再缩
        width, height = app._image_size_for_panel(120)
        assert width >= IMAGE_MIN_WIDTH - IMAGE_ASPECT_W
        assert height * IMAGE_ASPECT_W == width * IMAGE_ASPECT_H

        # 屏幕高度不够时按上限压高度，宽度由高度反推，4:3 不能破
        app._img_max_h = 300
        width, height = app._image_size_for_panel(1200)
        assert height <= 300
        assert height * IMAGE_ASPECT_W == width * IMAGE_ASPECT_H
        assert width < 1200
    finally:
        app.gyro_service.stop()


def test_saveframe_filename_uses_theta_alpha_names(root, monkeypatch, tmp_path):
    """保存图像的文件名要跟界面一致：THETA / ALPHA，不再叫 x / y。"""
    _install_stubs(monkeypatch)
    import optotunecontrol

    monkeypatch.setattr(optotunecontrol, "optotune", _FakeMirror)

    written = {}
    monkeypatch.chdir(tmp_path)

    from sWATGUI import App
    import sWATGUI

    # 注意：sWATGUI 里 import 的是本模块首次导入时那个 stub，patched 的 sys.modules["cv2"]
    # 可能已经被前一个用例的 monkeypatch 还原，所以直接补在 sWATGUI.cv2 上。
    monkeypatch.setattr(sWATGUI.cv2, "imwrite",
                        lambda path, image: written.setdefault("path", path))

    app = App(root, "sWAT system")
    try:
        # viewy=ALPHA=6、viewx=THETA=45
        app.para.setconfigparameters(2.0, 1.64, 6.0, 45.0, [1.0, 0.5, 10.0])
        app.currentframe = object()  # 占位帧，不需要真实图像
        app.saveframe()
        name = os.path.basename(written["path"])
    finally:
        app.gyro_service.stop()

    assert "_theta45.0" in name
    assert "_alpha6.0" in name
    assert "_x" not in name
    assert "_y" not in name


def test_saveframe_without_frame_is_noop(root, monkeypatch, tmp_path):
    """没有相机（currentframe 为 None）时点“保存图像”只提示，不能抛 AttributeError。"""
    _install_stubs(monkeypatch)
    import optotunecontrol

    monkeypatch.setattr(optotunecontrol, "optotune", _FakeMirror)

    written = {}
    monkeypatch.chdir(tmp_path)

    from sWATGUI import App
    import sWATGUI

    monkeypatch.setattr(sWATGUI.cv2, "imwrite",
                        lambda path, image: written.setdefault("path", path))

    app = App(root, "sWAT system")
    try:
        app.saveframe()
    finally:
        app.gyro_service.stop()

    assert written == {}
    assert not (tmp_path / "res").exists()
