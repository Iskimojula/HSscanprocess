import cv2
import threading
import queue
import time
from PIL import Image, ImageTk
import tkinter as tk
import configpara
import capprocess
from collections import deque
import os
import optotunecontrol as mirctl
import mirror_target
from services.gyro_service import GyroService
from views.gyro_panel import GyroPanel
from utils.resources import resource_path

# 界面上点阵图片的显示尺寸：宽度跟随“点阵图片”面板（与“实验数据”同宽），
# 高度按 4:3 算（与相机 1600x1200 一致）；下面是布局完成前的初始尺寸
IMAGE_WIDTH = 520
IMAGE_HEIGHT = 390
IMAGE_ASPECT_W = 4
IMAGE_ASPECT_H = 3
IMAGE_PAD_X = 8        # framelabel 的左右 padding，见 __init__
IMAGE_MIN_WIDTH = 240  # 面板再窄也不小于这个宽度
# 结果队列只用于“保存数据”和 SaveFlag，不再显示在界面上
RESULT_POLL_MS = 500
# 窗口最小尺寸；内容更大时由 _fit_window() 按实际需求放大
MIN_WINDOW_WIDTH = 480
MIN_WINDOW_HEIGHT = 560


def _fmt_deg(value):
    """把角度格式化成两位小数；把 -0.00 归一成 0.00，避免界面上出现负零。"""
    text = "{:.2f}".format(value)
    return "0.00" if text == "-0.00" else text


class App:
    def __init__(self,window,window_title,video_source = 0):
        #信号灯
        self.openflag = False
        self.saveflag = False
        #新建Frame
        self.root = window
        self.root.title(window_title)
        #窗口尺寸先给一个下限，__init__ 末尾再按内容自适应（见 _fit_window）
        self.root.geometry("{}x{}".format(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT))
        self.root.resizable(False,False)
        #关闭窗口时释放陀螺仪串口（关闭动作在子线程执行，主线程不卡顿）
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        #统一外边距：三块面板左右对齐，窗口边缘留白一致
        self.container = tk.Frame(self.root)
        self.container.pack(fill="both",expand=True,padx=12,pady=10)

        self.fr_configpara = tk.LabelFrame(self.container,text="实验数据",relief="solid",bd = 2)
        self.fr_configpara.pack(fill="x")

        #面板内部三列：光学参数 / 模式与操作 / 振镜，下面再横跨一整行放陀螺仪
        self.box_grid = tk.Frame(self.fr_configpara)
        self.box_grid.pack(fill="x",padx=10,pady=(6,8))
        #三栏均分整个面板宽度，避免右半边大片留白
        for col in (0,1,2):
            self.box_grid.columnconfigure(col,weight=1,uniform="groups")
        self.box_optics = tk.Frame(self.box_grid)
        self.box_optics.grid(row=0,column=0,sticky="nw")
        self.box_actions = tk.Frame(self.box_grid)
        self.box_actions.grid(row=0,column=1,sticky="nw",padx=(16,16))
        self.box_mirror = tk.Frame(self.box_grid)
        self.box_mirror.grid(row=0,column=2,sticky="nw")

        self.fr_image = tk.LabelFrame(self.container,text="点阵图片",relief="solid",bd = 2)
        #横向撑满：与上面“实验数据”面板同宽；图片在内部按 4:3 缩放（见 _sync_image_size）
        self.fr_image.pack(fill="x",pady=(10,0))
        self.framelabel = tk.Label(self.fr_image)
        self.framelabel.pack(padx=IMAGE_PAD_X,pady=8)

        #图片显示尺寸（像素），布局完成后由 _sync_image_size() 按面板宽度重算
        self._img_w = IMAGE_WIDTH
        self._img_h = IMAGE_HEIGHT
        #屏幕高度不够时给图片高度设上限，避免窗口超出屏幕
        self._img_max_h = None
        #占位图缓存：尺寸不变就不重复解码/缩放
        self._placeholder_key = None
        self._placeholder_imgtk = None
        #面板宽度变化（窗口尺寸 / DPI 改变）时，图片按 4:3 跟着缩放
        self.fr_image.bind("<Configure>",self._sync_image_size)

        #共享参数与线程控制
        self.para = configpara.configparameters()

        self.frame_queue = queue.Queue(maxsize=1)
        self.result_queue = queue.Queue(maxsize=1)
        self.para_queue = queue.Queue(maxsize=1)

        #存储管理
        self.resfifo = deque(maxlen = 10)
        #最近一帧画面：没有相机时保持 None，“保存图像”会据此提示而不是抛异常
        self.currentframe = None
        #振镜初始化
        self.mir = mirctl.optotune()
        #打开摄像头
        self.capture = cv2.VideoCapture(video_source, cv2.CAP_ANY)  # 打开内置摄像头
        target_width = 1600  # 目标图像宽度
        target_height = 1200  # 目标图像高度
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height)
        #相机打不开不再让程序直接崩掉：界面照常起来（参数、陀螺仪面板可用），
        #图像区保持"no frame!"，方便在没有相机的机器上调试界面。
        self.camera_available = bool(self.capture.isOpened())
        if not self.camera_available:
            print("[相机] 未检测到可用相机（索引 %s）：图像采集不会更新，其余功能正常。"
                  % video_source)

        #启动数据处理线程

        self.thread = threading.Thread(
            target=capprocess.captureprocess,
            args=(self.capture,self.frame_queue,self.result_queue,self.para_queue),
            daemon=True
        )

        self.thread.start()

        #实验参数控制
        self.configGUI()

        #实验模式与操作按钮
        self.stateGUI()

        #振镜控制显示
        self.mirrorGUI()

        #状态显示（保存指示灯）
        self.flagGUI()

        #陀螺仪角度与转动角 theta 面板（设备访问/计算都在 services/ 里，按钮回调不阻塞）
        self.gyro_service = GyroService()
        self.gyro_panel = GyroPanel(self.box_grid, self.gyro_service)
        self.gyro_panel.grid(row=1,column=0,columnspan=3,sticky="we",pady=(8,0))

        #实验图像显示
        self.update_frame()

        #后台结果只入队（供“保存数据”与 SaveFlag 使用），不显示在界面上
        self._poll_results()

        #按内容自适应窗口尺寸：不同 DPI/字体下不会把控件裁掉
        self._fit_window()



    def getinputparameters(self):
        ri = float(self.__ent_ri.get())
        ro = float(self.__ent_ro.get())
        #界面上的“THETA / ALPHA”（扇形扫描极坐标）存进配置的 viewx / viewy：
        #viewx = THETA（方位角，度），viewy = ALPHA（半径，度）
        viewx = float(self.__ent_theta.get()) #THETA ->x
        viewy = float(self.__ent_alpha.get()) #ALPHA ->y
        sph = float(self.__ent_inputsph.get())
        cyl = float(self.__ent_inputcyl.get())
        axis = float(self.__ent_inputaxis.get())
        lens = [sph,cyl,axis]
        self.para.setconfigparameters(ri,ro,viewy,viewx,lens)
        self.para.printpara()
        self.openflag = True
        try:
            self.para_queue.put_nowait(self.para)
        except queue.Full:
            # 丢弃旧帧
            try:
                self.para_queue.get_nowait()
            except queue.Empty:
                pass
            self.para_queue.put_nowait(self.para)

    def saveresults(self):
        savefolder = "res"
        timestamp = time.strftime("%Y-%m-%d %H-%M-%S")

        if not os.path.exists(savefolder):
                os.makedirs(savefolder)

        savepath = os.path.join(savefolder,timestamp)


        if len(self.resfifo) == self.resfifo.maxlen :
            for res in self.resfifo:
                res.save(savepath)
            self.resfifo.clear()
            self.saveflag = False
            print("结果已保存！")
        else :
            print("数据量不足，不能保存！")



    def saveframe(self):
        if self.currentframe is None:
            print("没有可用画面，不能保存图像！")
            return

        savefolder = "res"
        if not os.path.exists(savefolder):
            os.makedirs(savefolder)

        #文件名与界面一致：THETA（内部 viewx）、ALPHA（内部 viewy）
        #例：image_theta45.0_alpha6.0_input 1.00 0.50 10.00.jpg
        name = "image_theta{}_alpha{}_input {} {} {}.jpg".format(
            self.para.viewx,self.para.viewy,
            self.para.inputsph,self.para.inputcyl,self.para.inputaxis)
        savepath = os.path.join(savefolder,name)
        cv2.imwrite(savepath,self.currentframe)
    def cleardataqueue(self):
        self.resfifo.clear()
        self.saveflag = False


    def _scan_coordinates(self):
        """读界面“THETA / ALPHA”输入框，返回 (theta, alpha)；输入非法时返回 None。"""
        try:
            return float(self.__var_theta.get()),float(self.__var_alpha.get())
        except (tk.TclError,ValueError):
            return None

    def update_target(self):
        """按“THETA / ALPHA”刷新 SETX/SETY 预览（只改显示，不下发振镜）。"""
        coords = self._scan_coordinates()
        if coords is None:
            self.setx_value.set("--")
            self.sety_value.set("--")
            self.target_hint.set("")
            return

        setx,sety = mirror_target.get_mirror_target_polar(*coords)
        #带单位一起显示，才能与 GETX/GETY 的“xx.x°”在同一列对齐
        self.setx_value.set(_fmt_deg(setx) + "°")
        self.sety_value.set(_fmt_deg(sety) + "°")

        #越界判断按视场坐标（方形视场 ±18°）算，而不是直接卡 ALPHA
        x,y = mirror_target.theta_alpha_to_field(*coords)
        _,_,clipped = mirror_target.clip_coordinates(x,y)
        self.target_hint.set("视场超出 ±18°，按边界取值" if clipped else "")

    def setmirrortarget(self):
        """确认：按“THETA / ALPHA”查标定表得到 SETX/SETY 并下发振镜。"""
        coords = self._scan_coordinates()
        if coords is None:
            print("THETA / ALPHA 不是有效数字，无法确定振镜目标角！")
            return

        setx,sety = mirror_target.get_mirror_target_polar(*coords)
        self.mir.setxy(setx,sety)
        print("THETA {:.2f}°, ALPHA {:.2f}° -> SETX {:.4f}°, SETY {:.4f}°".format(
            coords[0],coords[1],setx,sety))

    def setmirrorzero(self):
        self.mir.setzero()

    def configGUI(self):
        """光学参数列：入瞳/出瞳半径、扇形扫描 THETA/ALPHA、试镜片 sph/cyl/axis。"""
        ent_w = 6

        def add_row(row,text,var,unit=None):
            tk.Label(self.box_optics,text=text,anchor="w").grid(
                row=row,column=0,sticky="w",pady=3)
            entry = tk.Entry(self.box_optics,textvariable=var,width=ent_w,justify="right")
            entry.grid(row=row,column=1,sticky="w",pady=3)
            if unit:
                tk.Label(self.box_optics,text=unit,anchor="w").grid(
                    row=row,column=2,sticky="w",padx=(6,0))
            return entry

        self.__var_ri = tk.DoubleVar(value=self.para.ri)
        self.__ent_ri = add_row(0,"入瞳半径：",self.__var_ri,"mm")

        self.__var_ro = tk.DoubleVar(value=self.para.ro)
        self.__ent_ro = add_row(1,"出瞳半径：",self.__var_ro,"mm")

        #扇形扫描极坐标：THETA = 方位角（度），ALPHA = 半径（度）。
        #内部仍按 viewx / viewy 两个槽保存（viewx=THETA、viewy=ALPHA）
        self.__var_theta = tk.DoubleVar(value=self.para.viewx)
        self.__ent_theta = add_row(2,"THETA：",self.__var_theta,"deg")

        self.__var_alpha = tk.DoubleVar(value=self.para.viewy)
        self.__ent_alpha = add_row(3,"ALPHA：",self.__var_alpha,"deg")

        self.__var_inputsph = tk.DoubleVar(value=self.para.inputsph)
        self.__ent_inputsph = add_row(4,"sph(D)：",self.__var_inputsph)

        #cyl 与 axis 同一行：两个输入框
        tk.Label(self.box_optics,text="cyl(D),axis(°)：",anchor="w").grid(
            row=5,column=0,sticky="w",pady=2)
        self.__var_inputcyl = tk.DoubleVar(value=self.para.inputcyl)
        self.__ent_inputcyl = tk.Entry(
            self.box_optics,textvariable=self.__var_inputcyl,width=5,justify="right")
        self.__ent_inputcyl.grid(row=5,column=1,sticky="w",pady=2)
        self.__var_inputaxis = tk.DoubleVar(value=self.para.inputaxis)
        self.__ent_inputaxis = tk.Entry(
            self.box_optics,textvariable=self.__var_inputaxis,width=5,justify="right")
        self.__ent_inputaxis.grid(row=5,column=2,sticky="w",padx=(4,0),pady=2)

    def stateGUI(self):
        """四个操作按钮（模式单选钮已移除）。"""
        tk.Button(self.box_actions,text="写入参数",command=self.getinputparameters,
                  width=10).grid(row=0,column=0,sticky="w",pady=(0,3))
        tk.Button(self.box_actions,text="保存数据",command=self.saveresults,
                  width=10).grid(row=1,column=0,sticky="w",pady=3)
        tk.Button(self.box_actions,text="保存图像",command=self.saveframe,
                  width=10).grid(row=2,column=0,sticky="w",pady=3)
        tk.Button(self.box_actions,text="清空数据",command=self.cleardataqueue,
                  width=10).grid(row=3,column=0,sticky="w",pady=3)

    def mirrorGUI(self):
        """振镜列：按 THETA/ALPHA 查表得到的 SETX/SETY、确认/置零、GETX/GETY 读数。

        SETX/SETY 不再是输入框：它们由“THETA/ALPHA”（扇形扫描极坐标）查标定表
        ``mirror_beta_table.json`` 得到（SETX = -βy，SETY = +βx），随坐标输入
        实时刷新；点“确认”才真正下发振镜。
        """
        m = self.box_mirror

        #目标角（查表）与振镜读数共用同一套网格：标签列 + 右对齐数值列 + 按钮列。
        #数值统一带单位“°”并右对齐到同一列，SET 与 GET 的数字就落在一条竖线上。
        self.setx_value = tk.StringVar(value="--")
        self.sety_value = tk.StringVar(value="--")
        self.getx_value = tk.StringVar(value="--")
        self.gety_value = tk.StringVar(value="--")

        tk.Label(m,text="SETX：",anchor="w").grid(row=0,column=0,sticky="w",pady=3)
        tk.Label(m,textvariable=self.setx_value,anchor="e",width=7).grid(
            row=0,column=1,sticky="w",pady=3)
        tk.Button(m,text="确认",command=self.setmirrortarget,width=8).grid(
            row=0,column=2,sticky="w",padx=(12,0),pady=3)

        tk.Label(m,text="SETY：",anchor="w").grid(row=1,column=0,sticky="w",pady=3)
        tk.Label(m,textvariable=self.sety_value,anchor="e",width=7).grid(
            row=1,column=1,sticky="w",pady=3)
        tk.Button(m,text="置零",command=self.setmirrorzero,width=8).grid(
            row=1,column=2,sticky="w",padx=(12,0),pady=3)

        #读振镜读数：GETX / GETY 的取值见 update_mirror()（与界面上的“THETA/ALPHA”不是同一套量）
        tk.Frame(m,height=1,bg="#c8c8c8").grid(
            row=2,column=0,sticky="we",columnspan=3,pady=(8,4))
        tk.Label(m,text="GETX：",anchor="w").grid(row=3,column=0,sticky="w",pady=3)
        tk.Label(m,textvariable=self.getx_value,anchor="e",width=7).grid(
            row=3,column=1,sticky="w",pady=3)
        tk.Label(m,text="GETY：",anchor="w").grid(row=4,column=0,sticky="w",pady=3)
        tk.Label(m,textvariable=self.gety_value,anchor="e",width=7).grid(
            row=4,column=1,sticky="w",pady=3)

        #坐标超出标定表定义域时的提示；固定占一行高度，出现/消失都不会抖动版面
        self.target_hint = tk.StringVar(value="")
        tk.Label(m,textvariable=self.target_hint,anchor="w",fg="#b00020",height=1).grid(
            row=5,column=0,sticky="w",columnspan=3,pady=(4,0))

        #“THETA / ALPHA”一变就刷新 SETX/SETY 预览
        for var in (self.__var_theta,self.__var_alpha):
            var.trace_add("write",lambda *_: self.update_target())
        self.update_target()
        self.update_mirror()

    def flagGUI(self):
        """保存指示灯：攒够 10 组结果后变绿。"""
        tk.Label(self.box_mirror,text="SaveFlag：",anchor="w").grid(
            row=6,column=0,sticky="w",pady=(10,2))
        self.indicator = tk.Label(self.box_mirror,text="●",font=("Arial",14),fg="red",
                                  anchor="w")
        self.indicator.grid(row=6,column=1,sticky="w",columnspan=2,pady=(10,2))

        self.update_flag()

    def _draw_frame(self,frame):
        """把一帧相机画面按当前显示尺寸画到图片区（保持 4:3）。"""
        img = Image.fromarray(frame)
        img = img.resize((self._img_w,self._img_h),Image.Resampling.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=img)

        self.framelabel.imgtk = imgtk
        self.framelabel.config(image=imgtk)

    def _draw_placeholder(self):
        """没有可用画面时显示“no frame!”占位图；尺寸不变就不重复解码。"""
        key = (self._img_w,self._img_h)
        if self._placeholder_key != key:
            #用动态资源路径，兼容 PyInstaller 打包（sys._MEIPASS）
            img = Image.open(resource_path("no frame.png")).convert("L")  # 关键：convert("L")
            img = img.resize(key,Image.Resampling.LANCZOS)
            self._placeholder_imgtk = ImageTk.PhotoImage(image=img)
            self._placeholder_key = key

        self.framelabel.imgtk = self._placeholder_imgtk
        self.framelabel.config(image=self._placeholder_imgtk)

    def _image_size_for_panel(self,panel_width):
        """由“点阵图片”面板宽度推图片显示尺寸：宽随面板，高保持 4:3。

        屏幕高度不够时按 ``_img_max_h`` 先定高度，再由高度反推宽度，
        所以任何情况下都不会把画面拉扁。
        """
        avail = panel_width - 2*int(self.fr_image.cget("bd")) - 2*IMAGE_PAD_X
        width = max(IMAGE_MIN_WIDTH,avail)
        width -= width % IMAGE_ASPECT_W          # 取 4 的倍数，高度才是整数
        height = width * IMAGE_ASPECT_H // IMAGE_ASPECT_W
        if self._img_max_h and height > self._img_max_h:
            width = (self._img_max_h * IMAGE_ASPECT_W) // IMAGE_ASPECT_H
            width -= width % IMAGE_ASPECT_W
            width = max(width,IMAGE_MIN_WIDTH)
            height = width * IMAGE_ASPECT_H // IMAGE_ASPECT_W
        return width,height

    def _target_image_size(self):
        """按“点阵图片”面板当前宽度算显示尺寸（面板还没布局时保持原值）。"""
        panel = self.fr_image.winfo_width()
        if panel <= 1:
            return self._img_w,self._img_h
        return self._image_size_for_panel(panel)

    def _redraw_image(self):
        """按当前尺寸重画图片区（相机帧优先，没有就画占位图）。"""
        if self.openflag and self.currentframe is not None:
            self._draw_frame(self.currentframe)
        else:
            self._draw_placeholder()

    def _sync_image_size(self,event=None):
        """面板宽度变了就重算图片尺寸并立即重画（不重启 30ms 的刷新循环）。"""
        width,height = self._target_image_size()
        if (width,height) == (self._img_w,self._img_h):
            return

        self._img_w,self._img_h = width,height
        self._redraw_image()

    def update_frame(self):

        try:
            self.currentframe = self.frame_queue.get_nowait()
        except queue.Empty:
            pass

        if self.openflag and self.currentframe is not None:
            self._draw_frame(self.currentframe)
        else:
            self._draw_placeholder()

        self.root.after(30, self.update_frame)
        # 30ms 约 33 fps


    def _poll_results(self):
        """后台结果只入队到 resfifo（供“保存数据”用）与 SaveFlag，界面上不再显示。"""
        try:
            while True:
                result = self.result_queue.get_nowait()
                self.resfifo.append(result)
                if len(self.resfifo) == self.resfifo.maxlen:
                    self.saveflag = True
        except queue.Empty:
            pass
        self.root.after(RESULT_POLL_MS, self._poll_results)

    def update_mirror(self):
        #读数直通显示：GETX = getxy() 第一路（即 SETX），GETY = 第二路（即 SETY），
        #也就是界面上的 setx=getx、sety=gety。
        mirror_ch0,mirror_ch1 = self.mir.getxy()

        self.getx_value.set(f"{mirror_ch0}°")
        self.gety_value.set(f"{mirror_ch1}°")

        self.root.after(50,self.update_mirror)

    def update_flag(self):
        if self.saveflag :
            self.indicator.config(fg="green")
        else:
            self.indicator.config(fg = "red")

        self.root.after(50, self.update_flag)

    def on_close(self):
        """关闭窗口：先让服务在子线程释放串口，再销毁窗口，避免卡顿与句柄残留。"""
        try:
            self.gyro_service.stop()
        except Exception:
            pass
        self.root.destroy()

    def _place_window(self,width,height):
        """按指定尺寸放置窗口，并让它在屏幕上居中。"""
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        x = max(0, (screen_w - width) // 2)
        y = max(0, (screen_h - height) // 3)
        self.root.geometry("{}x{}+{}+{}".format(width, height, x, y))

    def _fit_window(self):
        """按内容定窗口尺寸并居中：上面的三栏定宽，图片按 4:3 铺满同一宽度。

        图片高度会影响窗口高度，所以先把“按目标宽度算出的图片尺寸”画上，
        再取一次 reqheight，避免窗口按旧尺寸定死、图像被裁。
        """
        try:
            self.root.update_idletasks()
            #窗口还没映射时 geometry 会被布局覆盖，先让它真正出现一次
            self.root.update()
            #上部面板（参数/按钮/振镜三栏）的自然宽度决定窗口宽度
            width = max(MIN_WINDOW_WIDTH, self.root.winfo_reqwidth())

            #图片按目标宽度铺满（4:3），先画出来，reqheight 才反映真实高度
            self._img_w, self._img_h = self._image_size_for_panel(width)
            self._redraw_image()
            self.root.update_idletasks()

            height = max(MIN_WINDOW_HEIGHT, self.root.winfo_reqheight())

            #屏幕放不下时优先压缩图片高度（保持 4:3），其余面板不动
            avail = self.root.winfo_screenheight() - 140
            if height > avail:
                self._img_max_h = max(IMAGE_MIN_WIDTH * IMAGE_ASPECT_H // IMAGE_ASPECT_W,
                                      self._img_h - (height - avail))
                self._img_w, self._img_h = self._image_size_for_panel(width)
                self._redraw_image()
                self.root.update_idletasks()
                height = max(MIN_WINDOW_HEIGHT, self.root.winfo_reqheight())

            self._place_window(width, height)
        except Exception:
            pass
