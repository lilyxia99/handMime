"""
Phantom Ball — MediaPipe + OpenGL
用 MediaPipe 手部检测 world_landmarks（米级 3D 坐标）驱动粒子系统。
world_landmarks 自带真实深度，无需像 ml5.js 那样用 palm-size 估算距离。

依赖：
    pip install mediapipe opencv-python PyOpenGL PyOpenGL_accelerate glfw numpy

控制：
    鼠标左键拖拽  —— 旋转视角
    鼠标滚轮      —— 缩放
    R             —— 复位视角（正面）
    A             —— 切换自动旋转
    S             —— 切换显示骨骼
    F             —— 切换粒子消散
    C             —— 清除所有粒子
    1             —— 正视图
    2             —— 左视图
    3             —— 俯视图
    +/-           —— 调整球大小
    ESC / Q       —— 退出
"""

import cv2
import mediapipe as mp
import numpy as np
import glfw
from OpenGL.GL import *
from OpenGL.GLU import *
import math
import time
import random as pyrandom

# ============================================================
# 配置
# ============================================================
WIN_W, WIN_H = 960, 720
CAM_W, CAM_H = 640, 480

TIP_IDX = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky
TIP_HUE = [0.0, 0.15, 0.33, 0.55, 0.76]  # normalised hue [0,1]

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

# 场景映射比例——world_landmarks 单位是米，这里乘以一个系数映射到 GL 空间
WORLD_SCALE = 800.0

# ============================================================
# 粒子类
# ============================================================
class Particle:
    __slots__ = ('x', 'y', 'z', 'hue', 'r', 'alpha', 'decay')

    def __init__(self, x, y, z, hue, radius):
        self.x = x
        self.y = y
        self.z = z
        self.hue = hue
        self.r = radius
        self.alpha = 0.9
        self.decay = pyrandom.uniform(0.006, 0.018)

    def update(self, fade_enabled):
        if fade_enabled:
            self.alpha -= self.decay

    def dead(self):
        return self.alpha <= 0


# ============================================================
# HSB → RGB（用于 OpenGL 颜色）
# ============================================================
def hsb_to_rgb(h, s, b):
    """h, s, b 都在 [0, 1]"""
    import colorsys
    r, g, bb = colorsys.hsv_to_rgb(h % 1.0, s, b)
    return (r, g, bb)


# ============================================================
# 画 3D 球体（用 GLU quadric）
# ============================================================
_quadric = None


def draw_sphere(x, y, z, radius, color, alpha):
    global _quadric
    if _quadric is None:
        _quadric = gluNewQuadric()
        gluQuadricNormals(_quadric, GLU_SMOOTH)
    glPushMatrix()
    glTranslatef(x, y, z)
    glColor4f(*color, alpha)
    gluSphere(_quadric, radius, 10, 10)
    glPopMatrix()


# ============================================================
# 画粒子（带光晕）
# ============================================================
def draw_particle(p: Particle):
    r, g, b = hsb_to_rgb(p.hue, 0.65, 1.0)
    # 光晕层
    for i in range(3, 0, -1):
        draw_sphere(p.x, p.y, p.z, p.r * (1 + i * 0.8),
                    (r, g, b), p.alpha * 0.07 * i)
    # 核心
    draw_sphere(p.x, p.y, p.z, p.r, (r, g, b), p.alpha)


# ============================================================
# 画网格地板
# ============================================================
def draw_grid():
    glColor4f(0.15, 0.15, 0.15, 0.25)
    glLineWidth(0.5)
    s, step = 300, 60
    glBegin(GL_LINES)
    for x in range(-s, s + 1, step):
        glVertex3f(x, -s, -180)
        glVertex3f(x, s, -180)
    for y in range(-s, s + 1, step):
        glVertex3f(-s, y, -180)
        glVertex3f(s, y, -180)
    glEnd()


# ============================================================
# 画骨骼
# ============================================================
def draw_skeleton(landmarks_3d, show_joints=True):
    """landmarks_3d: list of (x, y, z) already in scene space"""
    if len(landmarks_3d) < 21:
        return
    # 连线
    glColor4f(0.45, 0.35, 1.0, 0.25)
    glLineWidth(1.5)
    glBegin(GL_LINES)
    for a, b in CONNECTIONS:
        glVertex3f(*landmarks_3d[a])
        glVertex3f(*landmarks_3d[b])
    glEnd()
    # 关节球
    if show_joints:
        for pt in landmarks_3d:
            draw_sphere(*pt, 1.8, (0.6, 0.4, 1.0), 0.35)


# ============================================================
# world_landmarks → scene 坐标
# ============================================================
def world_to_scene(wl):
    """
    MediaPipe world_landmarks 坐标系:
      - x: 向右为正（米）
      - y: 向下为正（米）
      - z: 从手掌向摄像头为负（米）
    映射到 GL 场景:
      - X: 向右（翻转因为镜像摄像头）
      - Y: 向上
      - Z: 向观察者（正值靠近）
    """
    sx = -wl.x * WORLD_SCALE   # 翻转 x（摄像头镜像）
    sy = -wl.y * WORLD_SCALE   # y 翻转（向上为正）
    sz = -wl.z * WORLD_SCALE   # z 翻转（向观察者为正）
    return (sx, sy, sz)


# ============================================================
# 在 OpenGL 窗口里绘制摄像头画面（作为背景 HUD）
# ============================================================
_cam_tex = None


def draw_camera_bg(frame_bgr):
    """在 3D 场景角落绘制摄像头画面作为参考"""
    global _cam_tex
    h, w = frame_bgr.shape[:2]
    frame_rgb = cv2.cvtColor(cv2.flip(frame_bgr, 0), cv2.COLOR_BGR2RGB)

    if _cam_tex is None:
        _cam_tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, _cam_tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, frame_rgb)

    # 切换到 2D 正交投影在左下角画小窗
    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    glOrtho(0, WIN_W, 0, WIN_H, -1, 1)
    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()

    glEnable(GL_TEXTURE_2D)
    glDisable(GL_DEPTH_TEST)
    glDisable(GL_LIGHTING)

    # 小窗大小和位置
    pw, ph = 192, 144
    px, py = 10, 10
    glColor4f(1, 1, 1, 0.8)
    glBegin(GL_QUADS)
    glTexCoord2f(0, 0); glVertex2f(px, py)
    glTexCoord2f(1, 0); glVertex2f(px + pw, py)
    glTexCoord2f(1, 1); glVertex2f(px + pw, py + ph)
    glTexCoord2f(0, 1); glVertex2f(px, py + ph)
    glEnd()

    # 边框
    glDisable(GL_TEXTURE_2D)
    glColor4f(0.3, 0.3, 0.3, 0.6)
    glLineWidth(1)
    glBegin(GL_LINE_LOOP)
    glVertex2f(px, py)
    glVertex2f(px + pw, py)
    glVertex2f(px + pw, py + ph)
    glVertex2f(px, py + ph)
    glEnd()

    glEnable(GL_DEPTH_TEST)
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)
    glPopMatrix()


# ============================================================
# 在窗口顶部绘制 HUD 文字信息
# ============================================================
def draw_hud_text(text_lines):
    """简单用 2D 正交投影绘制状态文字（用 bitmap font）"""
    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    glOrtho(0, WIN_W, 0, WIN_H, -1, 1)
    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()

    glDisable(GL_DEPTH_TEST)
    glDisable(GL_LIGHTING)
    glDisable(GL_TEXTURE_2D)

    glColor4f(0.6, 0.6, 0.6, 0.9)
    y = WIN_H - 18
    for line in text_lines:
        glRasterPos2f(10, y)
        for ch in line:
            code = ord(ch)
            if code < 128:
                from OpenGL.GLUT import glutBitmapCharacter, GLUT_BITMAP_HELVETICA_12
                try:
                    glutBitmapCharacter(GLUT_BITMAP_HELVETICA_12, code)
                except Exception:
                    pass  # GLUT 未初始化则跳过
        y -= 16

    glEnable(GL_DEPTH_TEST)
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)
    glPopMatrix()


# ============================================================
# 主程序
# ============================================================
def main():
    # ---- MediaPipe 初始化 ----
    mp_hands = mp.solutions.hands
    hands_detector = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
        model_complexity=1,
    )

    # ---- 摄像头 ----
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    if not cap.isOpened():
        print("无法打开摄像头！")
        return

    # ---- GLFW 窗口 ----
    if not glfw.init():
        print("GLFW 初始化失败！")
        return

    glfw.window_hint(glfw.SAMPLES, 4)
    window = glfw.create_window(WIN_W, WIN_H, "Phantom Ball — MediaPipe", None, None)
    if not window:
        glfw.terminate()
        print("无法创建窗口！")
        return
    glfw.make_context_current(window)

    # 尝试初始化 GLUT（用于文字绘制）
    try:
        from OpenGL.GLUT import glutInit
        glutInit()
        glut_available = True
    except Exception:
        glut_available = False

    # ---- 状态变量 ----
    rot_x = 0.25
    rot_y = math.pi       # 正视图（与 JS 版一致）
    view_scale = 1.0
    dragging = False
    last_mx, last_my = 0, 0

    auto_spin = False
    show_skeleton = True
    fade_enabled = True
    ball_radius = 3.0

    particles = []
    frame_bgr = None
    hands_count = 0

    # ---- GLFW 回调 ----
    def on_mouse_button(win, button, action, mods):
        nonlocal dragging, last_mx, last_my
        if button == glfw.MOUSE_BUTTON_LEFT:
            if action == glfw.PRESS:
                dragging = True
                last_mx, last_my = glfw.get_cursor_pos(win)
            else:
                dragging = False

    def on_cursor_pos(win, xpos, ypos):
        nonlocal rot_x, rot_y, last_mx, last_my
        if not dragging:
            return
        dx = xpos - last_mx
        dy = ypos - last_my
        last_mx, last_my = xpos, ypos
        rot_y += dx * 0.007
        rot_x += dy * 0.007
        rot_x = max(-1.2, min(1.2, rot_x))

    def on_scroll(win, xoff, yoff):
        nonlocal view_scale
        if yoff > 0:
            view_scale *= 1.07
        else:
            view_scale *= 0.93
        view_scale = max(0.3, min(5.0, view_scale))

    def on_key(win, key, scancode, action, mods):
        nonlocal rot_x, rot_y, view_scale, auto_spin, show_skeleton, fade_enabled
        nonlocal ball_radius, particles
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE or key == glfw.KEY_Q:
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_R:
            rot_x, rot_y, view_scale = 0.25, math.pi, 1.0
        elif key == glfw.KEY_A:
            auto_spin = not auto_spin
        elif key == glfw.KEY_S:
            show_skeleton = not show_skeleton
        elif key == glfw.KEY_F:
            fade_enabled = not fade_enabled
        elif key == glfw.KEY_C:
            particles = []
        elif key == glfw.KEY_1:
            rot_x, rot_y, view_scale = 0, math.pi, 1.0
        elif key == glfw.KEY_2:
            rot_x, rot_y, view_scale = 0, math.pi - math.pi / 2, 1.0
        elif key == glfw.KEY_3:
            rot_x, rot_y, view_scale = -math.pi / 2, math.pi, 1.0
        elif key == glfw.KEY_EQUAL or key == glfw.KEY_KP_ADD:
            ball_radius = min(14, ball_radius + 0.5)
        elif key == glfw.KEY_MINUS or key == glfw.KEY_KP_SUBTRACT:
            ball_radius = max(1, ball_radius - 0.5)

    glfw.set_mouse_button_callback(window, on_mouse_button)
    glfw.set_cursor_pos_callback(window, on_cursor_pos)
    glfw.set_scroll_callback(window, on_scroll)
    glfw.set_key_callback(window, on_key)

    # ---- OpenGL 初始化 ----
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_MULTISAMPLE)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)  # additive blending
    glClearColor(0.03, 0.03, 0.03, 1.0)

    # 简单光照
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glLightfv(GL_LIGHT0, GL_POSITION, [0, 100, 300, 1])
    glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.7, 0.5, 1.0, 1.0])
    glLightfv(GL_LIGHT0, GL_AMBIENT, [0.15, 0.15, 0.15, 1.0])
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

    print("=" * 50)
    print("Phantom Ball — MediaPipe (Python)")
    print("=" * 50)
    print("  鼠标拖拽  旋转视角")
    print("  滚轮      缩放")
    print("  R         复位视角")
    print("  A         自动旋转")
    print("  S         骨骼显示/隐藏")
    print("  F         粒子消散开关")
    print("  C         清除粒子")
    print("  1/2/3     正/左/俯视图")
    print("  +/-       调整球大小")
    print("  Q/ESC     退出")
    print("=" * 50)

    # ---- 主循环 ----
    prev_time = time.time()

    while not glfw.window_should_close(window):
        glfw.poll_events()

        # ---- 读取摄像头 ----
        ret, frame_bgr = cap.read()
        if not ret:
            continue
        # MediaPipe 需要 RGB
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb = cv2.flip(frame_rgb, 1)  # 镜像翻转
        results = hands_detector.process(frame_rgb)

        # ---- 处理手部数据 ----
        all_scene_landmarks = []  # list of list of (x,y,z)
        hands_count = 0
        if results.multi_hand_world_landmarks:
            hands_count = len(results.multi_hand_world_landmarks)
            for hand_wl in results.multi_hand_world_landmarks:
                scene_pts = []
                for lm in hand_wl.landmark:
                    scene_pts.append(world_to_scene(lm))
                all_scene_landmarks.append(scene_pts)

                # 生成粒子（指尖位置）
                for ti, idx in enumerate(TIP_IDX):
                    pt = scene_pts[idx]
                    if pyrandom.random() < 0.55:
                        particles.append(Particle(pt[0], pt[1], pt[2],
                                                  TIP_HUE[ti], ball_radius))

        # ---- 更新粒子 ----
        alive = []
        for p in particles:
            p.update(fade_enabled)
            if not p.dead():
                alive.append(p)
        particles = alive

        # 限制粒子总数防止卡顿
        MAX_PARTICLES = 6000
        if len(particles) > MAX_PARTICLES:
            particles = particles[-MAX_PARTICLES:]

        # ---- 自动旋转 ----
        if auto_spin:
            rot_y += 0.008

        # ---- 渲染 ----
        fb_w, fb_h = glfw.get_framebuffer_size(window)
        glViewport(0, 0, fb_w, fb_h)

        # 先用 normal blend 清屏
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # 投影
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        aspect = fb_w / max(fb_h, 1)
        gluPerspective(50, aspect, 1, 5000)

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glTranslatef(0, 0, -600)
        glScalef(view_scale, view_scale, view_scale)
        glRotatef(math.degrees(rot_x), 1, 0, 0)
        glRotatef(math.degrees(rot_y), 0, 1, 0)

        # 网格
        glDisable(GL_LIGHTING)
        draw_grid()

        # 切换到 additive blending 画粒子和骨骼
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)

        # 骨骼
        if show_skeleton:
            for scene_pts in all_scene_landmarks:
                draw_skeleton(scene_pts)

        # 粒子
        glEnable(GL_LIGHTING)
        for p in particles:
            draw_particle(p)

        # ---- HUD：摄像头小窗 ----
        glDisable(GL_LIGHTING)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        if frame_bgr is not None:
            draw_camera_bg(cv2.flip(frame_rgb, 1))  # 传原始未镜像帧

        # ---- HUD 文字 ----
        if glut_available:
            now = time.time()
            fps = 1.0 / max(now - prev_time, 0.001)
            prev_time = now
            hud = [
                f"FPS: {fps:.0f}  |  Hands: {hands_count}  |  Particles: {len(particles)}  |  Radius: {ball_radius:.1f}",
                f"Spin: {'ON' if auto_spin else 'OFF'}  |  Skeleton: {'ON' if show_skeleton else 'OFF'}  |  Fade: {'ON' if fade_enabled else 'OFF'}",
                "Drag=Rotate  Scroll=Zoom  R=Reset  A=Spin  S=Skel  F=Fade  C=Clear  +/-=Size  Q=Quit",
            ]
            draw_hud_text(hud)

        glfw.swap_buffers(window)

    # ---- 清理 ----
    cap.release()
    hands_detector.close()
    glfw.terminate()
    print("退出。")


if __name__ == '__main__':
    main()
