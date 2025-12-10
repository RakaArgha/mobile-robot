import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
import io
from PIL import Image 
import cv2 # Library OpenCV untuk menyimpan Video MP4

# --- Konfigurasi ---
show_animation = True

class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None
        self.cost = 0.0

class BiAmRRTStarDiffusion:
    """
    Implementasi Bi-AM-RRT* dengan Obstacle Kotak (Block Maze)
    Fitur:
    - Simpan Video MP4 (menggunakan OpenCV)
    """
    def __init__(self, start, goal, obstacle_list, rand_area,
                 expand_dis=5.0, goal_sample_rate=0.002, max_iter=3000, connect_circle_dist=30.0, safe_margin=1.0):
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
        
        print("Memproses Diffusion Map (Cost Map)...")
        self.map_resolution = 0.5 
        self.cost_map, self.x_inds, self.y_inds = self.generate_diffusion_map()
        print("Map Processing Selesai.")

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
        if max_dist > 0:
            cost_map = (max_dist - dist_grid) / max_dist 
        else:
            cost_map = dist_grid 
        
        return cost_map, np.arange(self.min_rand, self.max_rand, self.map_resolution), np.arange(self.min_rand, self.max_rand, self.map_resolution)

    def get_diffusion_metric(self, node_a, node_b):
        euclidean = math.hypot(node_a.x - node_b.x, node_a.y - node_b.y)
        cost_a = self.get_cost_from_map(node_a.x, node_a.y)
        cost_b = self.get_cost_from_map(node_b.x, node_b.y)
        avg_cost = (cost_a + cost_b) / 2.0
        return euclidean * (1.0 + 10.0 * avg_cost)

    def get_cost_from_map(self, x, y):
        ix = int((x - self.min_rand) / self.map_resolution)
        iy = int((y - self.min_rand) / self.map_resolution)
        ix = max(0, min(len(self.x_inds)-1, ix))
        iy = max(0, min(len(self.y_inds)-1, iy))
        return self.cost_map[ix][iy]

    def _save_frame_to_video(self, writer):
        """Helper untuk mengambil frame saat ini dan menulisnya ke video writer"""
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=80) # DPI dikunci agar ukuran konsisten
        buf.seek(0)
        img_pil = Image.open(buf)
        img_np = np.array(img_pil)
        
        # Konversi Warna: Matplotlib (RGBA) -> OpenCV (BGR)
        if img_np.shape[2] == 4:
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGBA2BGR)
        else:
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            
        writer.write(img_bgr)
        return writer

    def _init_video_writer(self, filename, sample_frame_buf):
        """Inisialisasi OpenCV Video Writer berdasarkan ukuran frame pertama"""
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=80)
        buf.seek(0)
        img_pil = Image.open(buf)
        width, height = img_pil.size
        
        # Codec mp4v cocok untuk Ubuntu/Linux
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
        fps = 20.0
        return cv2.VideoWriter(filename, fourcc, fps, (width, height))

    def planning(self, animation_video_name=None):
        """
        Melakukan path planning.
        Jika animation_video_name diisi, proses akan direkam ke VIDEO MP4.
        """
        self.node_list_f = [self.start]
        self.node_list_r = [self.goal]
        
        video_writer = None
        
        # Inisialisasi writer jika nama file diberikan
        if animation_video_name:
            print(f"Mempersiapkan perekaman planning ke {animation_video_name}...")
            # Kita perlu satu kali draw untuk dapat ukuran frame
            self.draw_graph() 
            video_writer = self._init_video_writer(animation_video_name, None)

        for i in range(self.max_iter):
            rnd = self.get_random_node(self.goal)
            nearest_ind = self.get_nearest_node_index_diffusion(self.node_list_f, rnd) 
            nearest_node = self.node_list_f[nearest_ind]
            new_node = self.steer(nearest_node, rnd, self.expand_dis)
            
            if self.check_collision(new_node, self.obstacle_list):
                self.node_list_f.append(new_node)

            curr_node = self.node_list_f[-1]
            nearest_ind_r = self.get_nearest_node_index_euclidean(self.node_list_r, curr_node)
            nearest_node_r = self.node_list_r[nearest_ind_r]
            
            d = math.hypot(curr_node.x - nearest_node_r.x, curr_node.y - nearest_node_r.y)

            if d < self.connect_circle_dist:
                connect_node = self.steer(curr_node, nearest_node_r, d)
                if self.check_collision(connect_node, self.obstacle_list):
                    print(f"Target dicapai di iterasi {i}!")
                    
                    # Rekam frame terakhir (koneksi)
                    if video_writer:
                        self.draw_graph()
                        # Tahan frame terakhir selama beberapa detik (duplikasi frame)
                        for _ in range(20): 
                            self._save_frame_to_video(video_writer)
                        video_writer.release()
                        print("Video Path Planning berhasil disimpan.")

                    return self.generate_path(len(self.node_list_f) - 1, nearest_ind_r)

            self.node_list_f, self.node_list_r = self.node_list_r, self.node_list_f

            if show_animation and i % 50 == 0:
                self.draw_graph()
                if video_writer:
                    self._save_frame_to_video(video_writer)

        if video_writer: video_writer.release()
        return None

    def steer(self, from_node, to_node, extend_length=float("inf")):
        new_node = Node(from_node.x, from_node.y)
        d, theta = self.calc_distance_and_angle(new_node, to_node)
        new_node.path_x = [new_node.x]
        new_node.path_y = [new_node.y]

        if extend_length > d: extend_length = d

        n_expand = math.floor(extend_length / self.map_resolution)
        for _ in range(int(n_expand)):
            new_node.x += self.map_resolution * math.cos(theta)
            new_node.y += self.map_resolution * math.sin(theta)
            new_node.path_x.append(new_node.x)
            new_node.path_y.append(new_node.y)

        d_remain = extend_length - (n_expand * self.map_resolution)
        if d_remain > 0:
            new_node.x += d_remain * math.cos(theta)
            new_node.y += d_remain * math.sin(theta)
            new_node.path_x.append(new_node.x)
            new_node.path_y.append(new_node.y)
            
        new_node.parent = from_node
        return new_node

    def get_nearest_node_index_diffusion(self, node_list, rnd_node):
        dlist = [self.get_diffusion_metric(node, rnd_node) for node in node_list]
        minind = dlist.index(min(dlist))
        return minind
    
    def get_nearest_node_index_euclidean(self, node_list, rnd_node):
        dlist = [(node.x - rnd_node.x)**2 + (node.y - rnd_node.y)**2 for node in node_list]
        minind = dlist.index(min(dlist))
        return minind

    def get_random_node(self, target_node):
        if random.randint(0, 100) > self.goal_sample_rate:
            rnd = Node(random.uniform(self.min_rand, self.max_rand),
                       random.uniform(self.min_rand, self.max_rand))
        else:  
            rnd = Node(target_node.x, target_node.y)
        return rnd

    def check_collision(self, node, obstacle_list):
        if node is None: return False
        for (ox, oy, w, h) in obstacle_list:
            x_min = ox - self.safe_margin
            x_max = ox + w + self.safe_margin
            y_min = oy - self.safe_margin
            y_max = oy + h + self.safe_margin
            for x, y in zip(node.path_x, node.path_y):
                if x_min <= x <= x_max and y_min <= y <= y_max:
                    return False 
        return True

    def calc_distance_and_angle(self, from_node, to_node):
        dx = to_node.x - from_node.x
        dy = to_node.y - from_node.y
        return math.hypot(dx, dy), math.atan2(dy, dx)

    def generate_path(self, idx_f, idx_r):
        path = []
        node = self.node_list_f[idx_f]
        while node.parent is not None:
            path.append([node.x, node.y])
            node = node.parent
        path.append([node.x, node.y])
        path = path[::-1]

        node = self.node_list_r[idx_r]
        while node.parent is not None:
            path.append([node.x, node.y])
            node = node.parent
        path.append([node.x, node.y])
        
        if len(path) > 0:
            start_dist = (path[0][0] - self.start.x)**2 + (path[0][1] - self.start.y)**2
            goal_dist = (path[0][0] - self.goal.x)**2 + (path[0][1] - self.goal.y)**2
            if start_dist > goal_dist:
                path = path[::-1]
        return path

    def draw_graph(self, path=None):
        plt.clf()
        plt.title("Bi-AM-RRT* (Block Maze)")
        ax = plt.gca()
        
        plt.pcolormesh(self.x_inds, self.y_inds, self.cost_map.T, cmap='Greys', shading='auto', alpha=0.2, vmin=0, vmax=1.0)

        for (ox, oy, w, h) in self.obstacle_list:
            rect = patches.Rectangle((ox, oy), w, h, linewidth=1, edgecolor='black', facecolor='black')
            ax.add_patch(rect)
            rect_safe = patches.Rectangle((ox - self.safe_margin, oy - self.safe_margin), 
                                          w + 2*self.safe_margin, h + 2*self.safe_margin, 
                                          linewidth=0.5, edgecolor='black', linestyle='--', fill=False, alpha=0.5)
            ax.add_patch(rect_safe)

        plt.plot(self.start.x, self.start.y, "xr", label="Start", markersize=10)
        plt.plot(self.goal.x, self.goal.y, "xb", label="Goal", markersize=10)
        
        for node in self.node_list_f:
            if node.parent: plt.plot([node.x, node.parent.x], [node.y, node.parent.y], "-g", alpha=0.3)
        for node in self.node_list_r:
            if node.parent: plt.plot([node.x, node.parent.x], [node.y, node.parent.y], "-b", alpha=0.3)
        if path is not None:
            plt.plot([x for (x, y) in path], [y for (x, y) in path], '-r', linewidth=2.5)
            
        plt.axis([self.min_rand, self.max_rand, self.min_rand, self.max_rand])
        plt.grid(True)
        plt.pause(0.01)

    # --- FITUR TAMPILKAN ARENA POLOS ---
    def show_static_map(self):
        plt.figure(figsize=(8, 8))
        plt.title("Problem Description (Start, Goal, & Obstacles)")
        ax = plt.gca()
        
        plt.pcolormesh(self.x_inds, self.y_inds, self.cost_map.T, cmap='Greys', shading='auto', alpha=0.2, vmin=0, vmax=1.0)

        for (ox, oy, w, h) in self.obstacle_list:
            rect = patches.Rectangle((ox, oy), w, h, linewidth=1, edgecolor='black', facecolor='black')
            ax.add_patch(rect)
            rect_safe = patches.Rectangle((ox - self.safe_margin, oy - self.safe_margin), 
                                          w + 2*self.safe_margin, h + 2*self.safe_margin, 
                                          linewidth=0.5, edgecolor='black', linestyle='--', fill=False, alpha=0.5)
            ax.add_patch(rect_safe)

        plt.plot(self.start.x, self.start.y, "xr", label="Start", markersize=10)
        plt.plot(self.goal.x, self.goal.y, "xb", label="Goal", markersize=10)
        
        plt.axis([self.min_rand, self.max_rand, self.min_rand, self.max_rand])
        plt.grid(True)
        plt.legend()
        print("Menampilkan Peta Statis. Tutup jendela gambar untuk melanjutkan simulasi...")
        plt.show() 

    # --- FITUR ANIMASI VIDEO MP4 ---
    def run_robot_animation(self, path, save_video=False, video_name="robot_mission.mp4"):
        print("Menjalankan Animasi Robot...")
        
        self.draw_graph(path)
        
        robot_radius = 1.5 
        robot_patch = plt.Circle((path[0][0], path[0][1]), robot_radius, color='blue', ec='black', linewidth=1.5, zorder=100)
        plt.gca().add_patch(robot_patch)
        
        video_writer = None
        if save_video:
            print(f"Merekam animasi robot ke {video_name}...")
            video_writer = self._init_video_writer(video_name, None)
        
        step_size = 2.0
        
        for i in range(len(path) - 1):
            start_pt = path[i]; end_pt = path[i+1]
            dist = math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1])
            if dist == 0: continue
            steps = int(dist / step_size) + 1
            dx = (end_pt[0] - start_pt[0]) / steps
            dy = (end_pt[1] - start_pt[1]) / steps
            
            for _ in range(steps):
                new_x = robot_patch.center[0] + dx
                new_y = robot_patch.center[1] + dy
                robot_patch.center = (new_x, new_y)
                
                plt.pause(0.001)
                
                if video_writer:
                    self._save_frame_to_video(video_writer)
        
        if video_writer:
            video_writer.release()
            print("Video Robot berhasil disimpan!")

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

    start = [10, 10]
    goal = [90, 90]
    rand_area = [0, 100]
    
    return start, goal, obstacle_list, rand_area

if __name__ == '__main__':
    start, goal, obstacle_list, rand_area = create_block_maze()
    
    rrt_diffusion = BiAmRRTStarDiffusion(
        start, goal, obstacle_list, 
        rand_area=rand_area,
        expand_dis=5.0,           
        connect_circle_dist=30.0, 
        max_iter=3000,           
        safe_margin=1.5
    )
    
    # 1. Tampilkan Arena Polos
    rrt_diffusion.show_static_map()
    
    # 2. Jalankan Planning + Simpan Video MP4
    print("\n--- TAHAP 1: PATH PLANNING ---")
    path = rrt_diffusion.planning(animation_video_name="planning_process.mp4")
    
    if path:
        print("\n--- TAHAP 2: ROBOT SIMULATION ---")
        # 3. Jalankan Animasi Robot + Simpan Video MP4
        rrt_diffusion.run_robot_animation(path, save_video=True, video_name="robot_mission.mp4")
        plt.show()
    else:
        print("Gagal menemukan jalur.")
