"""
Bi-AM-RRT* + PyBullet (Safe mode)
- Lebih tahan banting: deteksi headless, fallback ke DIRECT/tiny renderer.
- Batasi jumlah debug lines agar tidak menumpuk.
- Tangani error saat inisialisasi GUI / video writer.
- Non-aktifkan rekaman default (set record_planning=False, record_robot=False).
- Cetak informasi diagnostik jika terjadi exception.

Pasang dependency:
    pip install pybullet numpy scipy pillow imageio imageio-ffmpeg

Jalankan:
    python bi_am_rrt3d_pybullet_safe.py
"""
import os
import sys
import math
import time
import random
import traceback
from collections import deque

import numpy as np
from scipy.ndimage import distance_transform_edt
from PIL import Image
import imageio
import pybullet as p
import pybullet_data

# ---------- Planner (sama logika tapi default max_iter kecil untuk debugging) ----------
class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None
        self.path_x = []
        self.path_y = []

class BiAmRRTStarDiffusion:
    def __init__(self, start, goal, obstacle_list, rand_area,
                 expand_dis=5.0, goal_sample_rate=0.002, max_iter=800,
                 connect_circle_dist=30.0, safe_margin=1.0, map_resolution=1.0):
        self.start = Node(start[0], start[1])
        self.goal = Node(goal[0], goal[1])
        self.min_rand = rand_area[0]
        self.max_rand = rand_area[1]
        self.expand_dis = expand_dis
        self.goal_sample_rate = goal_sample_rate
        self.max_iter = max_iter
        self.obstacle_list = obstacle_list
        self.connect_circle_dist = connect_circle_dist
        self.safe_margin = safe_margin
        self.map_resolution = map_resolution

        print("Memproses diffusion map...")
        self.cost_map, self.x_inds, self.y_inds = self.generate_diffusion_map()
        print("Diffusion map siap.")

        self.node_list_f = [self.start]
        self.node_list_r = [self.goal]

    def generate_diffusion_map(self):
        width = int((self.max_rand - self.min_rand) / self.map_resolution)
        height = int((self.max_rand - self.min_rand) / self.map_resolution)
        grid = np.zeros((width, height))
        for (ox, oy, w, h) in self.obstacle_list:
            ix_min = int((ox - self.min_rand - self.safe_margin) / self.map_resolution)
            ix_max = int((ox + w - self.min_rand + self.safe_margin) / self.map_resolution)
            iy_min = int((oy - self.min_rand - self.safe_margin) / self.map_resolution)
            iy_max = int((oy + h - self.min_rand + self.safe_margin) / self.map_resolution)
            ix_min = max(0, ix_min); ix_max = min(width, ix_max)
            iy_min = max(0, iy_min); iy_max = min(height, iy_max)
            grid[ix_min:ix_max, iy_min:iy_max] = 1.0
        dist_grid = distance_transform_edt(1.0 - grid)
        max_dist = np.max(dist_grid)
        cost_map = (max_dist - dist_grid) / max_dist if max_dist > 0 else dist_grid
        x_inds = np.arange(self.min_rand, self.max_rand, self.map_resolution)
        y_inds = np.arange(self.min_rand, self.max_rand, self.map_resolution)
        return cost_map, x_inds, y_inds

    def get_cost_from_map(self, x, y):
        ix = int((x - self.min_rand) / self.map_resolution)
        iy = int((y - self.min_rand) / self.map_resolution)
        ix = max(0, min(len(self.x_inds)-1, ix))
        iy = max(0, min(len(self.y_inds)-1, iy))
        return self.cost_map[ix][iy]

    def get_diffusion_metric(self, node_a, node_b):
        euclidean = math.hypot(node_a.x - node_b.x, node_a.y - node_b.y)
        cost_a = self.get_cost_from_map(node_a.x, node_a.y)
        cost_b = self.get_cost_from_map(node_b.x, node_b.y)
        avg_cost = (cost_a + cost_b) / 2.0
        return euclidean * (1.0 + 10.0 * avg_cost)

    def steer(self, from_node, to_node, extend_length=float("inf")):
        new_node = Node(from_node.x, from_node.y)
        dx = to_node.x - from_node.x
        dy = to_node.y - from_node.y
        d = math.hypot(dx, dy)
        theta = math.atan2(dy, dx) if d != 0 else 0.0
        new_node.path_x = [new_node.x]; new_node.path_y = [new_node.y]
        if extend_length > d: extend_length = d
        n_expand = math.floor(extend_length / self.map_resolution)
        for _ in range(int(n_expand)):
            new_node.x += self.map_resolution * math.cos(theta)
            new_node.y += self.map_resolution * math.sin(theta)
            new_node.path_x.append(new_node.x); new_node.path_y.append(new_node.y)
        d_remain = extend_length - (n_expand * self.map_resolution)
        if d_remain > 0:
            new_node.x += d_remain * math.cos(theta)
            new_node.y += d_remain * math.sin(theta)
            new_node.path_x.append(new_node.x); new_node.path_y.append(new_node.y)
        new_node.parent = from_node
        return new_node

    def get_nearest_node_index_diffusion(self, node_list, rnd_node):
        dlist = [self.get_diffusion_metric(node, rnd_node) for node in node_list]
        return dlist.index(min(dlist))

    def get_nearest_node_index_euclidean(self, node_list, rnd_node):
        dlist = [(node.x - rnd_node.x)**2 + (node.y - rnd_node.y)**2 for node in node_list]
        return dlist.index(min(dlist))

    def get_random_node(self, target_node):
        if random.random() > self.goal_sample_rate:
            return Node(random.uniform(self.min_rand, self.max_rand),
                        random.uniform(self.min_rand, self.max_rand))
        else:
            return Node(target_node.x, target_node.y)

    def check_collision(self, node):
        if node is None: return False
        for (ox, oy, w, h) in self.obstacle_list:
            x_min = ox - self.safe_margin
            x_max = ox + w + self.safe_margin
            y_min = oy - self.safe_margin
            y_max = oy + h + self.safe_margin
            for x, y in zip(node.path_x, node.path_y):
                if x_min <= x <= x_max and y_min <= y <= y_max:
                    return False
        return True

    def generate_path(self, idx_f, idx_r):
        path = []
        node = self.node_list_f[idx_f]
        while node.parent is not None:
            path.append([node.x, node.y]); node = node.parent
        path.append([node.x, node.y]); path = path[::-1]
        node = self.node_list_r[idx_r]
        while node.parent is not None:
            path.append([node.x, node.y]); node = node.parent
        path.append([node.x, node.y])
        # ensure order
        if len(path) > 0:
            start_dist = (path[0][0] - self.start.x)**2 + (path[0][1] - self.start.y)**2
            goal_dist = (path[0][0] - self.goal.x)**2 + (path[0][1] - self.goal.y)**2
            if start_dist > goal_dist: path = path[::-1]
        return path

    def planning(self, on_new_node=None, on_connect=None, viz_skip=3):
        self.node_list_f = [self.start]; self.node_list_r = [self.goal]
        for i in range(self.max_iter):
            rnd = self.get_random_node(self.goal)
            nearest_ind = self.get_nearest_node_index_diffusion(self.node_list_f, rnd)
            nearest_node = self.node_list_f[nearest_ind]
            new_node = self.steer(nearest_node, rnd, self.expand_dis)
            if self.check_collision(new_node):
                self.node_list_f.append(new_node)
                if on_new_node and (i % viz_skip == 0):
                    on_new_node(new_node, 0, nearest_node)
            curr_node = self.node_list_f[-1]
            nearest_ind_r = self.get_nearest_node_index_euclidean(self.node_list_r, curr_node)
            nearest_node_r = self.node_list_r[nearest_ind_r]
            d = math.hypot(curr_node.x - nearest_node_r.x, curr_node.y - nearest_node_r.y)
            if d < self.connect_circle_dist:
                connect_node = self.steer(curr_node, nearest_node_r, d)
                if self.check_collision(connect_node):
                    if on_connect:
                        path = self.generate_path(len(self.node_list_f) - 1, nearest_ind_r)
                        on_connect(path)
                    return self.generate_path(len(self.node_list_f) - 1, nearest_ind_r)
            # swap roles
            self.node_list_f, self.node_list_r = self.node_list_r, self.node_list_f
        return None

# ---------- PyBullet visualizer (safe) ----------
class PyBulletVisualizerSafe:
    def __init__(self, obstacle_list, use_gui=True, max_debug_lines=1500, camera_params=None):
        self.obstacle_list = obstacle_list
        self.max_debug_lines = max_debug_lines
        self.debug_ids = deque()
        self.renderer = None

        # detect if headless (no DISPLAY on Unix)
        headless = False
        if sys.platform != "win32" and os.environ.get("DISPLAY", "") == "":
            headless = True

        # determine connection mode
        desired_gui = use_gui and not headless
        try:
            if desired_gui:
                self.cid = p.connect(p.GUI)
                self.renderer = p.ER_BULLET_HARDWARE_OPENGL
                print("Connected to PyBullet GUI.")
            else:
                self.cid = p.connect(p.DIRECT)
                # tiny renderer recommended for offscreen DIRECT
                self.renderer = p.ER_TINY_RENDERER
                print("Connected to PyBullet DIRECT (headless/safe mode).")
        except Exception as e:
            print("Gagal connect PyBullet dengan GUI/DIRECT:", e)
            print("Mencoba fallback DIRECT...")
            try:
                self.cid = p.connect(p.DIRECT)
                self.renderer = p.ER_TINY_RENDERER
            except Exception as e2:
                print("Tidak dapat menghubungkan PyBullet sama sekali:", e2)
                raise

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)

        # create plane and obstacles
        _ = p.loadURDF("plane.urdf", [0,0,0])
        self._create_obstacles()

        # camera defaults
        if camera_params is None:
            camera_params = {'distance':120.0, 'yaw':-45.0, 'pitch':-60.0, 'target':[50,50,0]}
        self.camera_distance = camera_params['distance']
        self.cam_yaw = camera_params['yaw']
        self.cam_pitch = camera_params['pitch']
        self.cam_target = camera_params['target']
        self._update_view_proj()

    def _update_view_proj(self):
        try:
            self.view_matrix = p.computeViewMatrixFromYawPitchRoll(cameraTargetPosition=self.cam_target,
                                                                   distance=self.camera_distance,
                                                                   yaw=self.cam_yaw,
                                                                   pitch=self.cam_pitch,
                                                                   roll=0, upAxisIndex=2)
            self.proj_matrix = p.computeProjectionMatrixFOV(fov=60, aspect=16/9, nearVal=0.1, farVal=500)
        except Exception as e:
            print("Warning: computeViewMatrix failed:", e)
            # create fallback matrices manually (still try)
            self.view_matrix = p.computeViewMatrix([0, -self.camera_distance, 40], self.cam_target, [0,0,1])
            self.proj_matrix = p.computeProjectionMatrixFOV(fov=60, aspect=16/9, nearVal=0.1, farVal=500)

    def _create_obstacles(self):
        for (ox, oy, w, h) in self.obstacle_list:
            cx = ox + w/2.0; cy = oy + h/2.0; cz = 1.5
            half_x = max(0.01, w/2.0); half_y = max(0.01, h/2.0); half_z = 1.5
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half_x, half_y, half_z])
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[half_x, half_y, half_z],
                                      rgbaColor=[0,0,0,1])
            _ = p.createMultiBody(baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=[cx,cy,cz])

    def add_tree_edge(self, from_xy, to_xy, color=[0,1,0]):
        start = [from_xy[0], from_xy[1], 0.4]; end = [to_xy[0], to_xy[1], 0.4]
        line_id = p.addUserDebugLine(start, end, lineColorRGB=color, lineWidth=1.0, lifeTime=0)
        self.debug_ids.append(line_id)
        # enforce limit
        if len(self.debug_ids) > self.max_debug_lines:
            old = self.debug_ids.popleft()
            try:
                p.removeUserDebugItem(old)
            except Exception:
                pass
        return line_id

    def add_path_line(self, path, color=[1,0,0], width=3.0):
        for i in range(len(path)-1):
            s = [path[i][0], path[i][1], 0.6]; e = [path[i+1][0], path[i+1][1], 0.6]
            p.addUserDebugLine(s, e, lineColorRGB=color, lineWidth=width, lifeTime=0)

    def add_sphere_marker(self, xy, color=[1,0,0], radius=1.0):
        visual = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=[color[0],color[1],color[2],1.0])
        body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=visual,
                                 basePosition=[xy[0], xy[1], 0.6])
        return body

    def capture_image(self, width=960, height=540):
        # safe capture: use chosen renderer (tiny or hardware). Return RGB uint8
        img = p.getCameraImage(width, height, self.view_matrix, self.proj_matrix, renderer=self.renderer)
        rgba = np.reshape(img[2], (height, width, 4))
        rgb = rgba[:, :, :3]
        return rgb.astype(np.uint8)

    def set_follow_camera(self, target_pos, distance=None, yaw=None, pitch=None):
        tgt = [target_pos[0], target_pos[1], 0.6] if len(target_pos) == 2 else list(target_pos)
        if distance is not None: self.camera_distance = distance
        if yaw is not None: self.cam_yaw = yaw
        if pitch is not None: self.cam_pitch = pitch
        self.cam_target = tgt
        self._update_view_proj()

    def disconnect(self):
        try:
            p.disconnect()
        except Exception:
            pass

# ---------- tiny utility ----------
def make_imageio_writer_safe(filename, fps=20.0):
    try:
        writer = imageio.get_writer(filename, fps=fps, codec='libx264', ffmpeg_params=['-pix_fmt', 'yuv420p'])
        return writer
    except Exception as e:
        print("Warning: Gagal membuat writer imageio:", e)
        return None

# ---------- scenario ----------
def create_block_maze():
    obstacle_list = []
    t = 2
    obstacle_list.append((0, 0, 100, t)); obstacle_list.append((0, 100-t, 100, t))
    obstacle_list.append((0, 0, t, 100)); obstacle_list.append((100-t, 0, t, 100))
    obstacle_list.append((0, 20, 20, t)); obstacle_list.append((40, 20, 20, t))
    obstacle_list.append((0, 40, 42, t)); obstacle_list.append((60, 40, 40, t))
    obstacle_list.append((20, 60, 42, t)); obstacle_list.append((60, 80, 22, t))
    obstacle_list.append((20, 80, t, 20)); obstacle_list.append((40, 60, t, 20))
    obstacle_list.append((40, 20, t, 20)); obstacle_list.append((80, 20, t, 20))
    obstacle_list.append((80, 60, t, 20)); obstacle_list.append((60, 80, t, 20))
    obstacle_list.append((60, 40, t, 20))
    obstacle_list.append((50, 50, 5, 5)); obstacle_list.append((50, 70, 5, 5))
    obstacle_list.append((15, 50, 5, 5))
    start = [10, 10]; goal = [90, 90]; rand_area = [0, 100]
    return start, goal, obstacle_list, rand_area

# ---------- main ----------
def main(gui=True, record_planning=False, record_robot=False):
    try:
        start, goal, obstacle_list, rand_area = create_block_maze()
        planner = BiAmRRTStarDiffusion(start, goal, obstacle_list, rand_area,
                                       expand_dis=5.0, connect_circle_dist=30.0,
                                       max_iter=1500, safe_margin=1.5, map_resolution=1.0)
        vis = PyBulletVisualizerSafe(obstacle_list, use_gui=gui, max_debug_lines=2000,
                                     camera_params={'distance':120,'yaw':-45,'pitch':-60,'target':[50,50,0]})
        _ = vis.add_sphere_marker(start, color=[1,0,0], radius=1.2)
        _ = vis.add_sphere_marker(goal, color=[0,0,1], radius=1.2)

        planning_writer = None
        if record_planning:
            planning_writer = make_imageio_writer_safe("planning_safe.mp4", fps=15.0)

        # callbacks
        def on_new_node(node, tree_id, parent_node):
            color = [0,0.6,0] if tree_id==0 else [0,0,0.8]
            if parent_node is not None:
                vis.add_tree_edge((parent_node.x, parent_node.y), (node.x, node.y), color=color)
            # capture only occasionally
            if planning_writer and random.random() < 0.02:
                frame = vis.capture_image(960,540)
                planning_writer.append_data(frame)
            p.stepSimulation()
            time.sleep(0.001)

        path_container = {'path': None}
        def on_connect(path):
            print("Path found length:", len(path))
            path_container['path'] = path
            vis.add_path_line(path, color=[1,0,0], width=4.0)
            if planning_writer:
                for _ in range(10):
                    planning_writer.append_data(vis.capture_image(960,540))

        print("Start planning...")
        path = planner.planning(on_new_node=on_new_node, on_connect=on_connect, viz_skip=5)

        if planning_writer:
            planning_writer.close(); print("Saved planning video (if writer created).")
        if path is None:
            print("Gagal menemukan jalur.")
            vis.disconnect(); return

        # robot animasi (camera third-person follow)
        robot_vis = p.createVisualShape(p.GEOM_SPHERE, radius=1.2, rgbaColor=[0.2,0.6,1,1])
        robot_id = p.createMultiBody(baseMass=1.0, baseCollisionShapeIndex=-1,
                                     baseVisualShapeIndex=robot_vis, basePosition=[path[0][0], path[0][1], 0.6])
        if record_robot:
            robot_writer = make_imageio_writer_safe("robot_safe.mp4", fps=20.0)
        else:
            robot_writer = None

        follow_distance = 18.0; follow_yaw = -45.0; follow_pitch = -30.0
        step_size = 1.5
        for i in range(len(path)-1):
            sx, sy = path[i]; ex, ey = path[i+1]
            dist = math.hypot(ex-sx, ey-sy)
            if dist == 0: continue
            steps = int(dist/step_size)+1
            dx = (ex-sx)/steps; dy = (ey-sy)/steps
            for _ in range(steps):
                pos, orn = p.getBasePositionAndOrientation(robot_id)
                new_pos = [pos[0]+dx, pos[1]+dy, pos[2]]
                p.resetBasePositionAndOrientation(robot_id, new_pos, orn)
                vis.set_follow_camera([new_pos[0], new_pos[1], 0.6], distance=follow_distance, yaw=follow_yaw, pitch=follow_pitch)
                p.stepSimulation()
                time.sleep(0.01)
                if robot_writer and (random.random() < 0.7):
                    robot_writer.append_data(vis.capture_image(960,540))
        if robot_writer:
            robot_writer.close()

        print("Selesai. Tutup window PyBullet untuk keluar.")
    except Exception as e:
        print("Exception terjadi selama eksekusi:")
        traceback.print_exc()
    finally:
        try:
            vis.disconnect()
        except Exception:
            pass

if __name__ == "__main__":
    # jalankan dalam safe mode: GUI kalau tersedia, tapi non-rekam secara default
    main(gui=True, record_planning=False, record_robot=False)
