"""MuJoCo rendering in a Tk window; avoids Windows native-viewer white screens."""
from contextlib import nullcontext
import time
import tkinter as tk
from PIL import Image, ImageTk
import mujoco
import numpy as np

RENDER_FPS = 30


def render_dimensions(canvas_width, canvas_height, supersample=1.25):
    """Choose a sharper render target while preserving a sane GPU pixel budget."""
    width = max(2, int(canvas_width))
    height = max(2, int(canvas_height))
    scale = max(
        float(supersample),
        1600.0 / width,
        900.0 / height,
    )
    scale = min(scale, 2560.0 / width, 1600.0 / height)
    return max(2, round(width * scale)), max(2, round(height * scale))


def fit_image_size(source_width, source_height, width, height):
    """Fit both down and UP to the canvas; thumbnail() only shrinks images."""
    scale=min(max(1,width)/source_width,max(1,height)/source_height)
    return max(1,round(source_width*scale)),max(1,round(source_height*scale))


def keyboard_code(event):
    aliases={'Up':87,'Down':83,'Left':65,'Right':68,'space':32}
    if event.keysym in aliases:return aliases[event.keysym]
    # Windows physical virtual-key codes also work when an IME is enabled.
    if event.keycode in (*range(48,58),*range(65,91)):return event.keycode
    return ord(event.char.upper()) if len(event.char)==1 and event.char.isascii() else -1


def global_hotkey_code(event):
    """Route workbench hotkeys from the panel too, while preserving text entry."""
    widget=getattr(event,'widget',None)
    try:widget_class=widget.winfo_class()
    except Exception:widget_class=''
    if widget_class in {'Entry','TEntry','Text','TSpinbox','Spinbox','TCombobox'}:
        return None
    code=keyboard_code(event)
    return code if code in {32,70,79,80,82,88,87,83,65,68,81,69,91,93,*range(49,58)} else None


def format_v11_6d(features):
    """Format the exact six actor inputs as two signed [B, H, D] riser rows."""
    values=np.asarray(features,dtype=float).reshape(-1)
    if values.shape!=(6,) or not np.isfinite(values).all():
        raise ValueError('V11 perception overlay requires six finite values')
    rows=values.reshape(2,3)
    return ('V11 地形感知 6D（Actor 输入）\n'
            f"第1组  B={rows[0,0]:.0f}  H={rows[0,1]:+.3f} m  D={rows[0,2]:+.3f} m\n"
            f"第2组  B={rows[1,0]:.0f}  H={rows[1,1]:+.3f} m  D={rows[1,2]:+.3f} m\n"
            'B=边缘有效  H=有符号高差（正上/负下）  D=边缘前向距离')


class DesktopView:
    def __init__(self,root,model,data,key_callback):
        self.model,self.data=model,data
        self.window=tk.Toplevel(root);self.window.title('MuJoCo · M20 多地形场景')
        self.window.geometry('1440x900+20+40');self.window.minsize(800,560)
        self.window.state('zoomed')
        self.canvas=tk.Canvas(self.window,bg='#17212c',highlightthickness=0)
        self.canvas.pack(fill='both',expand=True)
        self.help=tk.Label(self.window,text='先 P 启用策略 | W/S 或 ↑↓ 调前后速度 · A/D 或 ←→ 调转向 · Q/E 调侧移 · X 停止\n'
                           '1–9 区域 · R 重置 · F 跟随 · O 鸟瞰 · 空格暂停 · F11 全屏 | 鼠标左旋转、右平移、滚轮缩放',
                           bg='#17212c',fg='#e9eef3',pady=8,font=('Microsoft YaHei UI',10))
        self.help.pack(fill='x')
        self.window.update_idletasks()
        self.cam=mujoco.MjvCamera();self.opt=mujoco.MjvOption()
        render_width,render_height=render_dimensions(
            self.canvas.winfo_width(),self.canvas.winfo_height())
        # Renderer targets may exceed MuJoCo's 1920x1080 XML defaults.
        model.vis.global_.offwidth=max(model.vis.global_.offwidth,render_width)
        model.vis.global_.offheight=max(model.vis.global_.offheight,render_height)
        self.renderer=mujoco.Renderer(model,height=render_height,width=render_width)
        self.v11_6d=np.zeros(6,dtype=np.float32)
        self.running=True;self.last_frame=0.;self.drag=None
        self.frame_image=None;self.overlay_rect=None;self.overlay_text=None
        self.window.protocol('WM_DELETE_WINDOW',self.close)
        self.fullscreen=False
        def on_key(event):
            if event.keysym=='F11':
                self.fullscreen=not self.fullscreen;self.window.attributes('-fullscreen',self.fullscreen)
            elif event.keysym=='Escape':
                self.fullscreen=False;self.window.attributes('-fullscreen',False);key_callback(88)
            else:key_callback(keyboard_code(event))
            return 'break'
        self.window.bind('<KeyPress>',on_key)
        self.canvas.bind('<ButtonPress-1>',lambda e:self.begin_drag(e,1))
        self.canvas.bind('<ButtonPress-3>',lambda e:self.begin_drag(e,3))
        self.canvas.bind('<B1-Motion>',self.move);self.canvas.bind('<B3-Motion>',self.move)
        self.canvas.bind('<MouseWheel>',self.zoom)

    def lock(self):return nullcontext()
    def is_running(self):return self.running

    def begin_drag(self,event,button):
        self.canvas.focus_set();self.drag=(event.x,event.y,button)

    def move(self,event):
        if self.drag is None:return
        x,y,button=self.drag;dx,dy=event.x-x,event.y-y;self.drag=(event.x,event.y,button)
        if button==1:
            self.cam.azimuth-=dx*.35;self.cam.elevation=float(np.clip(self.cam.elevation-dy*.25,-89,0))
        else:
            angle=np.deg2rad(self.cam.azimuth);scale=self.cam.distance*.0015
            self.cam.lookat[0]+=scale*(dx*np.sin(angle)+dy*np.cos(angle))
            self.cam.lookat[1]+=scale*(-dx*np.cos(angle)+dy*np.sin(angle))

    def zoom(self,event):self.cam.distance=float(np.clip(self.cam.distance*np.exp(-event.delta/120*.12),.6,80))

    def set_v11_6d(self,features):
        values=np.asarray(features,dtype=np.float32).reshape(-1)
        if values.shape!=(6,) or not np.isfinite(values).all():
            raise ValueError('V11 6D features must contain six finite values')
        self.v11_6d[:]=values

    def sync(self):
        if not self.running or time.perf_counter()-self.last_frame<1/RENDER_FPS:return
        self.last_frame=time.perf_counter()
        self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt)
        pixels=self.renderer.render()
        width=max(2,self.canvas.winfo_width());height=max(2,self.canvas.winfo_height())
        picture=Image.fromarray(pixels)
        picture=picture.resize(fit_image_size(picture.width,picture.height,width,height),Image.Resampling.LANCZOS)
        self.image=ImageTk.PhotoImage(picture,master=self.window)
        if self.frame_image is None:
            self.frame_image=self.canvas.create_image(width//2,height//2,image=self.image,anchor='center',tags='frame')
        else:
            self.canvas.coords(self.frame_image,width//2,height//2)
            self.canvas.itemconfigure(self.frame_image,image=self.image)
        text=format_v11_6d(self.v11_6d)
        if self.overlay_rect is None:
            self.overlay_rect=self.canvas.create_rectangle(18,18,840,148,fill='#101820',outline='#58c4dd',width=2,tags='v11_6d')
            self.overlay_text=self.canvas.create_text(32,29,text=text,anchor='nw',fill='#f2f6fa',
                                font=('Consolas',14,'bold'),tags='v11_6d')
        else:
            self.canvas.itemconfigure(self.overlay_text,text=text)
        self.canvas.tag_raise('v11_6d')

    def close(self):
        if not self.running:return
        self.running=False;self.renderer.close();self.window.destroy()
