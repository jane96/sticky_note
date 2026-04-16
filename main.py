import cv2
import numpy as np
import pygame
import pymunk
import json
import os
import random
from ultralytics import YOLO


# --- 全局配置 ---
VIEW_W, VIEW_H = 1280, 720
CAMERA_INDEX = 0
SAVE_FILE = "calibration.json"

# --- 物理参数 ---
RADIUS = 5
BALL_LIMIT = 600
SPAWN_INTERVAL = 2
SPAWN_X_RANGE = (1150, 1250)
CONFIDENCE = 0.2
ELASTICITY = 0.95
FRICTION = 0.05

# --- 优化参数 ---
OBSTACLE_TTL = 20


class App方案A:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((VIEW_W, VIEW_H), pygame.NOFRAME)
        pygame.display.set_caption("投影主画面")

        self.clock = pygame.time.Clock()
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.raw_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.raw_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.model = YOLO('./best_yolo26s.pt')

        self.M = None
        self.clicked_points = []
        self.is_calibrating = False
        self.show_bg = False
        self.lock_obstacles = False
        self.show_debug_info = True

        # 新增：无投影模式（纯摄像头模式，不需要标定）
        self.no_projector_mode = False  # False=需要投影标定，True=直接用摄像头画面

        self.space = pymunk.Space()
        self.space.gravity = (0, 1500)
        self.balls = []

        self.obstacle_dict = {}
        self.obstacle_id_counter = 0

        self.load_calibration()

    def load_calibration(self):
        if os.path.exists(SAVE_FILE):
            try:
                with open(SAVE_FILE, 'r') as f:
                    self.clicked_points = json.load(f)
                if len(self.clicked_points) == 4:
                    src = np.float32(self.clicked_points)
                    dst = np.float32([[0, 0], [VIEW_W, 0], [VIEW_W, VIEW_H], [0, VIEW_H]])
                    self.M = cv2.getPerspectiveTransform(src, dst)
            except:
                pass

    def create_ball(self, pos):
        body = pymunk.Body(1, pymunk.moment_for_circle(1, 0, RADIUS))
        body.position = pos

        vx = -200
        vy = 200
        body.velocity = (vx, vy)

        shape = pymunk.Circle(body, RADIUS)
        shape.elasticity = ELASTICITY
        shape.friction = FRICTION
        self.space.add(body, shape)
        return shape

    def run(self):
        print("--- 操作指南 ---")
        print("[L] 锁定/解锁位置 | [D] 显示/隐藏识别框")
        print("[S] 切换背景 | [C] 标定 | [R] 重置定位 | [Q] 退出")
        print("[P] 切换投影模式/纯摄像头模式")  # 新增提示

        while True:
            ret, frame_raw = self.cap.read()
            if not ret: continue

            for event in pygame.event.get():
                if event.type == pygame.QUIT: return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q: return
                    if event.key == pygame.K_s: self.show_bg = not self.show_bg
                    if event.key == pygame.K_d: self.show_debug_info = not self.show_debug_info
                    if event.key == pygame.K_l: self.lock_obstacles = not self.lock_obstacles

                    # 新增：切换无投影模式
                    if event.key == pygame.K_p:
                        self.no_projector_mode = not self.no_projector_mode
                        if self.no_projector_mode:
                            print("已切换到【纯摄像头模式】- 不需要投影仪和标定")
                            # 清空标定矩阵，直接使用摄像头画面
                            self.M = None
                        else:
                            print("已切换到【投影模式】- 需要先按C标定")

                    if event.key == pygame.K_r:
                        self.M = None
                        self.clicked_points = []
                        self.is_calibrating = True
                        self.no_projector_mode = False  # 重置时关闭无投影模式

                        for obs in self.obstacle_dict.values():
                            self.space.remove(obs["shape"])
                        self.obstacle_dict = {}
                        self.obstacle_id_counter = 0

                        for ball in self.balls:
                            self.space.remove(ball, ball.body)
                        self.balls = []

                        if os.path.exists(SAVE_FILE): os.remove(SAVE_FILE)
                        print("标定已彻底重置，物理世界已清空")
                    if event.key == pygame.K_c:
                        self.is_calibrating = True
                        self.clicked_points = []
                        self.no_projector_mode = False  # 进入标定时退出无投影模式

            # --- 核心绘制逻辑 ---

            # 新增：无投影模式 - 直接用摄像头原始画面，不需要标定
            if self.no_projector_mode:
                # 把摄像头画面缩放到窗口大小
                frame_display = cv2.resize(frame_raw, (VIEW_W, VIEW_H))
                debug_frame = frame_display.copy()

                # 直接在这个画面上做物理识别（不需要透视变换）
                if not self.lock_obstacles:
                    self.process_physics_no_calibration(frame_display, debug_frame)
                else:
                    cv2.putText(debug_frame, "LOCKED", (VIEW_W - 150, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                    if self.show_debug_info:
                        for obs in self.obstacle_dict.values():
                            pts = np.array(obs["rect_pts"], dtype=np.int32)
                            cv2.polylines(debug_frame, [pts], True, (255, 255, 0), 2)

                # 显示画面
                self.screen.fill((0, 0, 0))
                if self.show_bg:
                    self.draw_frame(frame_display)

            elif self.M is not None:
                # 原有逻辑：投影模式（需要标定）
                frame_corr = cv2.warpPerspective(frame_raw, self.M, (VIEW_W, VIEW_H))
                debug_frame = frame_corr.copy()

                if not self.lock_obstacles:
                    self.process_physics(frame_corr, debug_frame)
                else:
                    cv2.putText(debug_frame, "LOCKED", (VIEW_W - 150, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                    if self.show_debug_info:
                        for obs in self.obstacle_dict.values():
                            pts = np.array(obs["rect_pts"], dtype=np.int32)
                            cv2.polylines(debug_frame, [pts], True, (255, 255, 0), 2)

                self.screen.fill((0, 0, 0))
                if self.show_bg:
                    self.draw_frame(frame_corr)
            else:
                # 未标定状态
                debug_frame = cv2.resize(frame_raw, (VIEW_W, VIEW_H))
                self.screen.fill((30, 30, 30))
                self.draw_frame(debug_frame)
                self.is_calibrating = True

            # 渲染小球
            for ball in self.balls[:]:
                pos = ball.body.position
                if pos.y > VIEW_H + 50:
                    self.space.remove(ball, ball.body)
                    self.balls.remove(ball)
                    continue
                pygame.draw.circle(self.screen, (255, 255, 255), (int(pos.x), int(pos.y)), RADIUS)

            # 标定逻辑（只在非无投影模式下执行）
            if self.is_calibrating and not self.no_projector_mode:
                self.handle_calibration(frame_raw, debug_frame)
                for pt in self.clicked_points:
                    px = int(pt[0] * (VIEW_W / self.raw_w))
                    py = int(pt[1] * (VIEW_H / self.raw_h))
                    pygame.draw.circle(self.screen, (255, 0, 0), (px, py), 8)

            # 显示当前模式
            if self.no_projector_mode:
                cv2.putText(debug_frame, "CAMERA MODE (No Projector)", (50, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow('Debug_Monitor', debug_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

            pygame.display.flip()
            self.clock.tick(30)

    def process_physics_no_calibration(self, frame, debug_frame):
        """无投影模式的物理处理 - 直接使用摄像头画面坐标"""
        inference_frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=10)
        results = self.model(inference_frame, conf=CONFIDENCE, imgsz=640, device='mps', verbose=False)

        for obs_id in self.obstacle_dict:
            self.obstacle_dict[obs_id]["updated"] = False

        if len(results) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                conf_val = confs[i]

                if (x2 - x1) * (y2 - y1) < 500:
                    continue

                roi = frame[max(0, y1 - 5):min(VIEW_H, y2 + 5), max(0, x1 - 5):min(VIEW_W, x2 + 5)]
                if roi.size > 0:
                    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    if contours:
                        c = max(contours, key=cv2.contourArea)
                        rect = cv2.minAreaRect(c)
                        box_pts = cv2.boxPoints(rect)

                        box_pts[:, 0] += max(0, x1 - 5)
                        box_pts[:, 1] += max(0, y1 - 5)

                        rect_pts = [(float(p[0]), float(p[1])) for p in box_pts]
                        center_new = np.mean(rect_pts, axis=0)

                        matched_id = None
                        for obs_id, info in self.obstacle_dict.items():
                            center_old = np.mean(info["rect_pts"], axis=0)
                            if np.linalg.norm(center_new - center_old) < 50:
                                matched_id = obs_id
                                break

                        if matched_id is not None:
                            old_rect_pts = self.obstacle_dict[matched_id]["rect_pts"]
                            dist = np.linalg.norm(center_new - np.mean(old_rect_pts, axis=0))

                            if dist > 10:
                                self.space.remove(self.obstacle_dict[matched_id]["shape"])
                                new_shape = pymunk.Poly(self.space.static_body, rect_pts, radius=2)
                                new_shape.elasticity, new_shape.friction = ELASTICITY, FRICTION
                                self.space.add(new_shape)
                                self.obstacle_dict[matched_id]["shape"] = new_shape
                                self.obstacle_dict[matched_id]["rect_pts"] = rect_pts

                            self.obstacle_dict[matched_id]["ttl"] = OBSTACLE_TTL
                            self.obstacle_dict[matched_id]["updated"] = True
                        else:
                            shape = pymunk.Poly(self.space.static_body, rect_pts, radius=2)
                            shape.elasticity, shape.friction = ELASTICITY, FRICTION
                            self.space.add(shape)

                            new_id = self.obstacle_id_counter
                            self.obstacle_dict[new_id] = {
                                "shape": shape,
                                "ttl": OBSTACLE_TTL,
                                "rect_pts": rect_pts,
                                "updated": True
                            }
                            self.obstacle_id_counter += 1

                        if self.show_debug_info:
                            display_pts = box_pts.astype(np.int32)
                            cv2.polylines(debug_frame, [display_pts], True, (0, 255, 0), 2)
                            target_id = matched_id if matched_id is not None else new_id
                            debug_text = f"ID:{target_id}  {conf_val:.2f}"
                            cv2.putText(debug_frame, debug_text,
                                        (int(box_pts[0][0]), int(box_pts[0][1]) - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        to_delete = []
        for obs_id, info in self.obstacle_dict.items():
            if not info["updated"]:
                info["ttl"] -= 2
            if info["ttl"] <= 0:
                self.space.remove(info["shape"])
                to_delete.append(obs_id)
        for obs_id in to_delete:
            del self.obstacle_dict[obs_id]

        if len(self.balls) < BALL_LIMIT and pygame.time.get_ticks() % SPAWN_INTERVAL == 0:
            self.balls.append(self.create_ball((random.randint(*SPAWN_X_RANGE), -20)))

        sub_steps = 20
        dt = (1.0 / 30.0) / sub_steps
        for _ in range(sub_steps):
            self.space.step(dt)

    def process_physics(self, frame, debug_frame):
        # 原有的投影模式物理处理（代码不变）
        inference_frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=10)
        results = self.model(inference_frame, conf=CONFIDENCE, imgsz=640, device='mps', verbose=False)

        for obs_id in self.obstacle_dict:
            self.obstacle_dict[obs_id]["updated"] = False

        if len(results) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                conf_val = confs[i]

                if (x2 - x1) * (y2 - y1) < 500:
                    continue

                roi = frame[max(0, y1 - 5):min(720, y2 + 5), max(0, x1 - 5):min(1280, x2 + 5)]
                if roi.size > 0:
                    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    if contours:
                        c = max(contours, key=cv2.contourArea)
                        rect = cv2.minAreaRect(c)
                        box_pts = cv2.boxPoints(rect)

                        box_pts[:, 0] += max(0, x1 - 5)
                        box_pts[:, 1] += max(0, y1 - 5)

                        rect_pts = [(float(p[0]), float(p[1])) for p in box_pts]
                        center_new = np.mean(rect_pts, axis=0)

                        matched_id = None
                        for obs_id, info in self.obstacle_dict.items():
                            center_old = np.mean(info["rect_pts"], axis=0)
                            if np.linalg.norm(center_new - center_old) < 50:
                                matched_id = obs_id
                                break

                        if matched_id is not None:
                            old_rect_pts = self.obstacle_dict[matched_id]["rect_pts"]
                            dist = np.linalg.norm(center_new - np.mean(old_rect_pts, axis=0))

                            if dist > 10:
                                self.space.remove(self.obstacle_dict[matched_id]["shape"])
                                new_shape = pymunk.Poly(self.space.static_body, rect_pts, radius=2)
                                new_shape.elasticity, new_shape.friction = ELASTICITY, FRICTION
                                self.space.add(new_shape)
                                self.obstacle_dict[matched_id]["shape"] = new_shape
                                self.obstacle_dict[matched_id]["rect_pts"] = rect_pts

                            self.obstacle_dict[matched_id]["ttl"] = OBSTACLE_TTL
                            self.obstacle_dict[matched_id]["updated"] = True
                        else:
                            shape = pymunk.Poly(self.space.static_body, rect_pts, radius=2)
                            shape.elasticity, shape.friction = ELASTICITY, FRICTION
                            self.space.add(shape)

                            new_id = self.obstacle_id_counter
                            self.obstacle_dict[new_id] = {
                                "shape": shape,
                                "ttl": OBSTACLE_TTL,
                                "rect_pts": rect_pts,
                                "updated": True
                            }
                            self.obstacle_id_counter += 1

                        if self.show_debug_info:
                            display_pts = box_pts.astype(np.int32)
                            cv2.polylines(debug_frame, [display_pts], True, (0, 255, 0), 2)
                            target_id = matched_id if matched_id is not None else new_id
                            debug_text = f"ID:{target_id}  {conf_val:.2f}"
                            cv2.putText(debug_frame, debug_text,
                                        (int(box_pts[0][0]), int(box_pts[0][1]) - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        to_delete = []
        for obs_id, info in self.obstacle_dict.items():
            if not info["updated"]:
                info["ttl"] -= 2
            if info["ttl"] <= 0:
                self.space.remove(info["shape"])
                to_delete.append(obs_id)
        for obs_id in to_delete:
            del self.obstacle_dict[obs_id]

        if len(self.balls) < BALL_LIMIT and pygame.time.get_ticks() % SPAWN_INTERVAL == 0:
            self.balls.append(self.create_ball((random.randint(*SPAWN_X_RANGE), -20)))

        sub_steps = 20
        dt = (1.0 / 30.0) / sub_steps
        for _ in range(sub_steps):
            self.space.step(dt)

    def handle_calibration(self, frame_raw, debug_frame):
        # 原有的标定逻辑（不变）
        for i, pt in enumerate(self.clicked_points):
            display_x = int(pt[0] * (VIEW_W / self.raw_w))
            display_y = int(pt[1] * (VIEW_H / self.raw_h))
            cv2.circle(debug_frame, (display_x, display_y), 5, (0, 0, 255), -1)
            cv2.putText(debug_frame, str(i + 1), (display_x + 10, display_y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(debug_frame, f"POINTS: {len(self.clicked_points)}/4. Click Corner {len(self.clicked_points) + 1}",
                    (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        mx, my = pygame.mouse.get_pos()
        if pygame.mouse.get_pressed()[0]:
            curr_pos = [float(mx * (self.raw_w / VIEW_W)), float(my * (self.raw_h / VIEW_H))]

            if not self.clicked_points or np.linalg.norm(np.array(curr_pos) - np.array(self.clicked_points[-1])) > 30:
                self.clicked_points.append(curr_pos)
                print(f"点 {len(self.clicked_points)} 已记录: {curr_pos}")
                pygame.time.delay(300)

            if len(self.clicked_points) == 4:
                src = np.float32(self.clicked_points)
                dst = np.float32([[0, 0], [VIEW_W, 0], [VIEW_W, VIEW_H], [0, VIEW_H]])
                self.M = cv2.getPerspectiveTransform(src, dst)
                self.is_calibrating = False
                with open(SAVE_FILE, 'w') as f:
                    json.dump(self.clicked_points, f)
                print("标定完成！")

    def draw_frame(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        surf = pygame.image.frombuffer(frame_rgb.tobytes(), (VIEW_W, VIEW_H), 'RGB')
        self.screen.blit(surf, (0, 0))


if __name__ == "__main__":
    App方案A().run()