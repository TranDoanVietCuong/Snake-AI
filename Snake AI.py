import os
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import random
import time
import urllib.request
import math
import numpy as np

# --- 1. BIẾN TOÀN CỤC CHỨA KẾT QUẢ AI ---
# Đây là "hòm thư" để luồng AI ngầm gửi kết quả về cho luồng Game chính
detection_result = None

def update_result(result: vision.HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global detection_result
    detection_result = result

# --- 2. CẤU HÌNH MEDIA PIPE (CHẾ ĐỘ LIVE_STREAM SIÊU MƯỢT) ---
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Đang tải file AI model (khoảng 30MB)...")
    urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", model_path)
    print("Tải xong! Đang bật Camera...")

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.LIVE_STREAM, # Kích hoạt chạy ngầm
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
    result_callback=update_result # Gắn hàm nhận kết quả
)
detector = vision.HandLandmarker.create_from_options(options)

# --- 3. CAMERA & NỀN VŨ TRỤ ---
cap = cv2.VideoCapture(0)
width, height = 1280, 720  
cap.set(3, width)
cap.set(4, height)

def create_space_background(w, h):
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        color_val = int(30 * (1 - y/h)) 
        bg[y, :] = (color_val + 20, 10, color_val + 10) 
    for _ in range(400):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)
        brightness = random.randint(150, 255)
        bg[y, x] = (brightness, brightness, brightness)
        if random.random() < 0.1:
            cv2.circle(bg, (x, y), 1, (200, 200, 255), -1)
    return bg

space_background = create_space_background(width, height)

# --- 4. BIẾN GAME ---
snake_block = 30 
snake_list = [[width//2, height//2]]
snake_length = 1

def generate_food_pos(sl):
    while True:
        fx = round(random.randrange(0, width - snake_block) / snake_block) * snake_block
        fy = round(random.randrange(0, height - snake_block) / snake_block) * snake_block
        if [fx, fy] not in sl:
            return fx, fy

food_x, food_y = generate_food_pos(snake_list)
direction = 'RIGHT'
score = 0
game_over = False

frame_counter = 0
base_speed_delay = 5 # Vì game mượt hơn nên ta có thể để delay nhỏ hơn một chút
last_timestamp_ms = 0
tongue_counter = 0 
current_pose = 'UNKNOWN' # Biến lưu tư thế hiện tại

def reset_game():
    global snake_list, snake_length, food_x, food_y, direction, score, game_over, detection_result, current_pose
    snake_list = [[width//2, height//2]]
    snake_length = 1
    food_x, food_y = generate_food_pos(snake_list)
    direction = 'RIGHT'
    score = 0
    game_over = False
    current_pose = 'UNKNOWN'
    # Không reset detection_result để tránh lỗi luồng ngầm

def detect_pose(landmarks):
    root_palm = landmarks[0]
    index_tip = landmarks[8]
    root_index = landmarks[5]
    
    dx = index_tip.x - root_palm.x
    dy = index_tip.y - root_palm.y
    
    deadzone = 0.15 
    if abs(dx) < deadzone and abs(dy) < deadzone:
        return 'UNKNOWN'

    if abs(dx) > abs(dy): 
        if dx > 0: return 'POINTER_RIGHT'
        else: return 'POINTER_LEFT'
    else: 
        if dy > 0: return 'POINTER_DOWN'
        else: return 'POINTER_UP'

# ==========================================
# GAME LOOP (SIÊU MƯỢT)
# ==========================================
while True:
    success, img_original = cap.read()
    if not success: break
    img_original = cv2.flip(img_original, 1)
    img_input = cv2.resize(img_original, (width, height))
    
    game_frame = space_background.copy()
    pip_w, pip_h = 320, 180 
    cam_pip = cv2.resize(img_original, (pip_w, pip_h))
    
    # Ép thời gian tăng liên tục
    timestamp_ms = int(time.time() * 1000)
    if timestamp_ms <= last_timestamp_ms: timestamp_ms = last_timestamp_ms + 1
    last_timestamp_ms = timestamp_ms

    # Gửi ảnh cho AI xử lý NGẦM (Hàm này không làm đứng game nữa)
    rgb_image = cv2.cvtColor(img_input, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    detector.detect_async(mp_image, timestamp_ms)
    
    # --- ĐỌC KẾT QUẢ TỪ LUỒNG AI NGẦM ---
    if detection_result and detection_result.hand_landmarks and not game_over:
        hand_landmarks = detection_result.hand_landmarks[0]
        current_pose = detect_pose(hand_landmarks)
        
        # Vẽ xương tay lên PiP
        connections = [(0,1), (1,2), (2,3), (3,4), (0,5), (5,6), (6,7), (7,8), (0,17), (17,18), (18,19), (19,20), (5,9), (9,10), (10,11), (11,12), (9,13), (13,14), (14,15), (15,16), (13,17)]
        for conn in connections:
            x1 = int(hand_landmarks[conn[0]].x * pip_w)
            y1 = int(hand_landmarks[conn[0]].y * pip_h)
            x2 = int(hand_landmarks[conn[1]].x * pip_w)
            y2 = int(hand_landmarks[conn[1]].y * pip_h)
            cv2.line(cam_pip, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Chốt hướng đi
        if current_pose == 'POINTER_UP' and direction != 'DOWN': direction = 'UP'
        elif current_pose == 'POINTER_DOWN' and direction != 'UP': direction = 'DOWN'
        elif current_pose == 'POINTER_LEFT' and direction != 'RIGHT': direction = 'LEFT'
        elif current_pose == 'POINTER_RIGHT' and direction != 'LEFT': direction = 'RIGHT'

    # Dán PiP đã có hình xương tay lên góc màn hình chính
    game_frame[0:pip_h, (width-pip_w):width] = cam_pip

    # --- LOGIC RẮN DI CHUYỂN ---
    if not game_over:
        current_speed_delay = max(2, base_speed_delay - (score // 100))
        level = (base_speed_delay - current_speed_delay) + 1
        
        frame_counter += 1
        tongue_counter += 1 

        if frame_counter % current_speed_delay == 0:
            head_x, head_y = snake_list[-1]
            
            if direction == 'UP': head_y -= snake_block
            if direction == 'DOWN': head_y += snake_block
            if direction == 'LEFT': head_x -= snake_block
            if direction == 'RIGHT': head_x += snake_block
            
            # Xuyên tường
            if head_x < 0: head_x = width - snake_block
            elif head_x >= width: head_x = 0
            if head_y < 0: head_y = height - snake_block
            elif head_y >= height: head_y = 0
            
            if [head_x, head_y] in snake_list:
                game_over = True
            
            snake_list.append([head_x, head_y])
            
            if abs(head_x - food_x) < snake_block and abs(head_y - food_y) < snake_block:
                food_x, food_y = generate_food_pos(snake_list)
                score += 10
                snake_length += 5 
                
            if len(snake_list) > snake_length:
                del snake_list[0]
    else:
        current_speed_delay = max(2, base_speed_delay - (score // 100))
        level = (base_speed_delay - current_speed_delay) + 1

    # ==========================================
    # --- ĐỒ HỌA MƯỢT MÀ ---
    # ==========================================
    
    apple_cx, apple_cy = food_x + snake_block // 2, food_y + snake_block // 2
    cv2.circle(game_frame, (apple_cx, apple_cy), snake_block // 2 + 5, (0, 0, 100), -1) 
    cv2.circle(game_frame, (apple_cx, apple_cy), snake_block // 2 - 2, (0, 0, 255), -1) 

    points = [(seg[0] + snake_block//2, seg[1] + snake_block//2) for seg in snake_list]
    thickness_glow = snake_block - 4
    thickness_core = thickness_glow - 6
    
    if len(points) > 0:
        for i in range(1, len(points)):
            pt1, pt2 = points[i-1], points[i]
            if abs(pt1[0] - pt2[0]) <= snake_block and abs(pt1[1] - pt2[1]) <= snake_block:
                cv2.line(game_frame, pt1, pt2, (255, 255, 100), thickness_glow, lineType=cv2.LINE_AA)
                cv2.line(game_frame, pt1, pt2, (255, 255, 200), thickness_core, lineType=cv2.LINE_AA)
        
        for pt in points:
            cv2.circle(game_frame, pt, thickness_glow // 2, (255, 255, 100), -1, lineType=cv2.LINE_AA)
            cv2.circle(game_frame, pt, thickness_core // 2, (255, 255, 200), -1, lineType=cv2.LINE_AA)

    head_pos = snake_list[-1]
    head_cx, head_cy = head_pos[0] + snake_block // 2, head_pos[1] + snake_block // 2
    cv2.circle(game_frame, (head_cx, head_cy), snake_block // 2, (0, 200, 0), -1)
    
    eye_color, pupil_color = (255, 255, 255), (0, 0, 0)
    eye_blink = (tongue_counter // 5) % 2 == 0 
    
    if not eye_blink and direction != 'DOWN':
        offset = 8
        if direction == 'RIGHT': e1, e2 = (head_cx+offset, head_cy-offset), (head_cx+offset, head_cy+offset)
        elif direction == 'LEFT': e1, e2 = (head_cx-offset, head_cy-offset), (head_cx-offset, head_cy+offset)
        elif direction == 'UP': e1, e2 = (head_cx-offset, head_cy-offset), (head_cx+offset, head_cy-offset)
        
        cv2.circle(game_frame, e1, 5, eye_color, -1); cv2.circle(game_frame, e2, 5, eye_color, -1)
        
        if direction == 'RIGHT': p1, p2 = (e1[0]+2, e1[1]), (e2[0]+2, e2[1])
        elif direction == 'LEFT': p1, p2 = (e1[0]-2, e1[1]), (e2[0]-2, e2[1])
        elif direction == 'UP': p1, p2 = (e1[0], e1[1]-2), (e2[0], e2[1]-2)
        
        cv2.circle(game_frame, p1, 2, pupil_color, -1); cv2.circle(game_frame, p2, 2, pupil_color, -1)

    tongue_extended = (tongue_counter // 10) % 2 == 0 
    if tongue_extended and not game_over:
        tc = (0, 0, 255) 
        if direction == 'UP':
            cv2.line(game_frame, (head_cx, head_cy-15), (head_cx, head_cy-25), tc, 2)
            cv2.line(game_frame, (head_cx, head_cy-25), (head_cx-5, head_cy-30), tc, 2); cv2.line(game_frame, (head_cx, head_cy-25), (head_cx+5, head_cy-30), tc, 2)
        elif direction == 'DOWN':
            cv2.line(game_frame, (head_cx, head_cy+15), (head_cx, head_cy+25), tc, 2)
            cv2.line(game_frame, (head_cx, head_cy+25), (head_cx-5, head_cy+30), tc, 2); cv2.line(game_frame, (head_cx, head_cy+25), (head_cx+5, head_cy+30), tc, 2)
        elif direction == 'LEFT':
            cv2.line(game_frame, (head_cx-15, head_cy), (head_cx-25, head_cy), tc, 2)
            cv2.line(game_frame, (head_cx-25, head_cy), (head_cx-30, head_cy-5), tc, 2); cv2.line(game_frame, (head_cx-25, head_cy), (head_cx-30, head_cy+5), tc, 2)
        elif direction == 'RIGHT':
            cv2.line(game_frame, (head_cx+15, head_cy), (head_cx+25, head_cy), tc, 2)
            cv2.line(game_frame, (head_cx+25, head_cy), (head_cx+30, head_cy-5), tc, 2); cv2.line(game_frame, (head_cx+25, head_cy), (head_cx+30, head_cy+5), tc, 2)

    if game_over:
        cv2.circle(game_frame, (head_cx, head_cy), snake_block // 2, (0, 0, 255), -1)
        cv2.putText(game_frame, "GAME OVER", (width//2 - 200, height//2 - 40), cv2.FONT_HERSHEY_DUPLEX, 2.5, (0, 0, 0), 10, lineType=cv2.LINE_AA)
        cv2.putText(game_frame, "GAME OVER", (width//2 - 200, height//2 - 40), cv2.FONT_HERSHEY_DUPLEX, 2.5, (0, 0, 255), 4, lineType=cv2.LINE_AA)
        cv2.putText(game_frame, f"Final Score: {score} (Level {level})", (width//2 - 150, height//2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        cv2.putText(game_frame, "Press 'R' to Restart", (width//2 - 130, height//2 + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, lineType=cv2.LINE_AA)
    else:
        cv2.putText(game_frame, f'POSE: {current_pose} | Lvl: {level}', (10, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, lineType=cv2.LINE_AA)
        
    cv2.putText(game_frame, f'Score: {score}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, lineType=cv2.LINE_AA)

    cv2.imshow("Snake AI - Ultra Smooth Edition", game_frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'): break
    if key == ord('r') and game_over: reset_game()

cap.release()
cv2.destroyAllWindows()
